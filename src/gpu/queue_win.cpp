#include "larp/gpu/queue.h"
#include "larp/gpu/submit_ahead.h"

#include <windows.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <format>
#include <memory>
#include <mutex>
#include <stdexcept>

#include "larp/core/log.h"
#include "larp/core/platform.h"
#include "larp/core/prof.h"
#include "larp/gpu/device.h"
#include "larp/gpu/fence.h"
#include "larp/gpu/perf_flags.h"
#include "larp/gpu/pix.h"
#include "larp/gpu/query.h"

namespace larp::gpu::queue {
namespace {

using Clock = std::chrono::steady_clock;

// One PIX operation a waiting queue holds back.
struct PixOp {
  enum class What : u8 { SetMarker, BeginEvent, EndEvent } what = What::EndEvent;
  std::string name;
};

// One thing a waiting queue holds back.
struct Held {
  enum class What : u8 {
    // The queue waits for the fence to reach the value.
    Wait,
    // A list of the next submission waits for a memory value.
    Value,
    // A submission: the lists' host sides, taken from the title's lists
    // (which it may reset meanwhile), and the order they run in; and per
    // host queue (queues.rs) the fence value from which the card has run
    // what came before the bottom-of-pipe write that met a wait before it
    // (value_met; 0: none).
    Run,
    // A signal of the queue's, due after what it holds before it.
    Signal,
    // A PIX marker or event, in its place behind the waits and submissions held.
    Pix,
  };
  What what;
  // The fence of a wait or a signal: a reference of the queue's, so that the
  // fence is there until the entry has run or the queue is freed, also once
  // the title has let its own go.
  fence::FenceRef fence{};
  u64 value = 0;
  ValueWait wait{};
  Taken taken{};
  std::array<u64, 2> behind{};
  PixOp pix{};
};

std::atomic<u64> g_next_pix_owner{1};

// The title reads the list type right after the header.
struct Queue {
  object::Object header;
  u32 kind;
  Desc desc;
  // What the queue was given after a wait for a fence that had not been
  // reached, in order; it runs when the fence gets there.
  std::mutex mu;
  std::vector<Held> held;
  // This title queue's number, by which the host queue it shares with others
  // of its kind unwinds and reopens their event scopes when BeginEvent and
  // EndEvent interleave and when a queue goes.
  u64 pix_owner;
  // Set once the host queue's stack of events holds a scope (or an overflow
  // count) of this queue's.
  std::atomic<bool> pix_active{false};

  Queue(const object::Fn* table, const Desc& d)
      : header(table), kind(d.kind), desc(d), pix_owner(g_next_pix_owner.fetch_add(1, std::memory_order_relaxed)) {}
  Queue(const Queue&) = delete;
  Queue& operator=(const Queue&) = delete;
  // What the queue left open on its host queue is closed, where there is a
  // host (the hook makes none).
  ~Queue();
};
static_assert(offsetof(Queue, kind) == 0x10);

struct State {
  // The queues that hold something (their addresses). A queue is taken off
  // it and freed with this lock and `releasing` held (release): who reads a
  // queue through it holds one of the two.
  std::mutex waiting_mu;
  std::vector<uptr> waiting;
  // One pass of release_held at a time. A queue's own submissions keep
  // their order without it: a pass holds the queue's lock from taking a
  // submission off its front until the submission is sent, so a second pass
  // cannot send the one behind it first. What it orders is the pass's last
  // word, `stands`: each pass says whether a queue is left standing at an
  // unmet memory value, and with two passes at once an older pass's "no"
  // could land after a newer pass's "yes", and the watcher would sleep
  // while a queue stands at the gate. It is held for the whole pass, waits
  // for the card included. It also keeps a queue from being freed while a
  // pass reads it from its copy of `waiting` (release).
  std::mutex releasing;
  // Set when a pass that need not run (release_held(false) of a queue call,
  // the helper or the watcher) found `releasing` taken and came back without
  // waiting; who holds it looks again after its pass.
  std::atomic<bool> recheck{false};
  // Whether a queue stands at a wait for a memory value that is not met
  // (release_held says so each time it has looked), and the word for the
  // thread that watches such memory (watch_values).
  std::mutex stands_mu;
  bool stands = false;
  std::condition_variable stands_word;
};
// Never destroyed: the watcher reads it until the process ends.
State& state() {
  static State* const s = new State;
  return *s;
}

// Since the last frame-rate line: microseconds spent waiting to take
// `releasing`, by Releaser.
std::atomic<u64> g_release_waited[5];

// Frames presented so far.
std::atomic<u64> g_frames{0};
// What runs after each present.
std::atomic<void (*)()> g_on_present{nullptr};
std::atomic<u64> g_watcher_looks{0};

// The table in use. A replaced one is kept: a call under way may read it.
std::atomic<const QueueHooks*> g_hooks{nullptr};
const QueueHooks& hooks() noexcept {
  static const QueueHooks none{};
  const QueueHooks* const h = g_hooks.load(std::memory_order_acquire);
  return h != nullptr ? *h : none;
}

bool host_there() {
  const auto f = hooks().host;
  return f != nullptr && f();
}
bool host_late() {
  const auto f = hooks().host_late;
  return f != nullptr && f();
}
bool host_late_signal(This fence, u64 value) {
  const auto f = hooks().host_late_signal;
  return f != nullptr && f(fence, value);
}

Queue::~Queue() {
  if (!pix_active.exchange(false, std::memory_order_acq_rel)) return;
  if (const auto f = hooks().host_queue_pix_drop_owner) f(kind, pix_owner);
}

// framewaits::call: the title's call, timed until this goes.
class Timed {
 public:
  explicit Timed(Call what) : what_(what) {
    const auto f = hooks().framewaits_call;
    on_ = f != nullptr && f(what);
  }
  ~Timed() {
    if (!on_) return;
    if (const auto f = hooks().framewaits_called) f(what_);
  }
  Timed(const Timed&) = delete;
  Timed& operator=(const Timed&) = delete;

 private:
  Call what_;
  bool on_;
};

// `releasing`, taken for `by`, its wait counted.
std::unique_lock<std::mutex> releasing(Releaser by) {
  const auto waiting = Clock::now();
  std::unique_lock one(state().releasing);
  const auto waited = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - waiting).count();
  g_release_waited[static_cast<usize>(by)].fetch_add(static_cast<u64>(waited), std::memory_order_relaxed);
  return one;
}

// How often the memory of a value wait a queue stands at is read.
constexpr std::chrono::microseconds kValueWatch{100};

// Sleeps as the Rust's thread::sleep does on Windows: a high-resolution
// timer where the system has one, else Sleep with the time rounded up.
void sleep_for(std::chrono::microseconds time) {
  // CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
  const HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, 0x2, TIMER_ALL_ACCESS);
  if (timer != nullptr) {
    LARGE_INTEGER due;
    due.QuadPart = -static_cast<LONGLONG>(time.count() * 10);
    const bool slept =
        SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE) != 0 && WaitForSingleObject(timer, INFINITE) == WAIT_OBJECT_0;
    CloseHandle(timer);
    if (slept) return;
  }
  Sleep(static_cast<DWORD>((time.count() + 999) / 1000));
}

// The thread that reads the memory value a queue stands at, while one does,
// and has the queues looked at once it is met.
//
// A queue's wait for a memory value is the card's on the console: the card
// goes on when the value is there, whoever stored it. The title stores one
// such value with its CPU, with no call of ours behind the store: its CPU
// gate word, by a job that nothing on its CPU waits for. Everything else
// that looks at the queues is a call of the title's or a landing of ours
// (release_held's callers), and the title need not make one: its render
// thread, in a synchronous texture read-back, submits and then spins on its
// fence's memory, the signal of which the queue holds behind the gate's wait.
DWORD WINAPI watch_values(void*) {
  thread::set_name("larp-value-wait");
  if (const auto f = hooks().host_frame_thread) f();
  State& s = state();
  for (;;) {
    {
      std::unique_lock stands(s.stands_mu);
      while (!s.stands) {
        const auto idle = hooks().stall_idle;
        if (idle != nullptr) idle(true);
        s.stands_word.wait(stands);
        if (idle != nullptr) idle(false);
      }
    }
    sleep_for(kValueWatch);
    // Without a wait for a lock a looker holds: it looks itself.
    bool met = false;
    if (std::unique_lock waiting(s.waiting_mu, std::try_to_lock); waiting.owns_lock()) {
      for (const uptr q : s.waiting) {
        // A live queue: one is freed and taken off the list with the list locked (release).
        Queue& that = *reinterpret_cast<Queue*>(q);
        std::unique_lock held(that.mu, std::try_to_lock);
        if (held.owns_lock() && !that.held.empty() && that.held.front().what == Held::What::Value &&
            that.held.front().wait.met()) {
          met = true;
          break;
        }
      }
    }
    if (met) {
      const u64 seen = g_watcher_looks.fetch_add(1, std::memory_order_relaxed) + 1;
      if (seen <= 4 || std::has_single_bit(seen))
        LARP_LOG_RATE(Debug, 1, 0, "gpu",
                      "queues: a memory value a queue stood at was stored with no call behind it; the queues are "
                      "looked at",
                      log_arg("times", seen));
      release_held(false, Releaser::Watcher);
    }
  }
}

// Says whether a queue stands at an unmet wait for a memory value, and
// starts the thread that watches for it.
void stands_at_value(bool stands) {
  State& s = state();
  {
    std::lock_guard now(s.stands_mu);
    if (s.stands == stands) return;
    s.stands = stands;
  }
  if (stands) {
    static std::once_flag watcher;
    std::call_once(watcher, [] {
      const HANDLE watcher_thread = CreateThread(nullptr, 0, &watch_values, nullptr, 0, nullptr);
      if (watcher_thread == nullptr) {
        LARP_LOG(Warn, "gpu", "queues: no thread to watch the memory values they wait for",
                 log_arg("error", static_cast<u32>(GetLastError())));
        return;
      }
      CloseHandle(watcher_thread);
    });
    s.stands_word.notify_one();
  }
}

Queue& queue_of(This self) { return *reinterpret_cast<Queue*>(const_cast<object::Object*>(self)); }

// The queue on the list of those that hold something.
void waits(This self) {
  State& s = state();
  std::lock_guard waiting(s.waiting_mu);
  const uptr q = reinterpret_cast<uptr>(self);
  if (std::ranges::find(s.waiting, q) == s.waiting.end()) s.waiting.push_back(q);
}

// Whether a queue may pass `wait`: memory holds the value, or, with
// submissions sent to the card without a wait (host::late), it will once
// those in the air have run. If it may, per host queue the fence value from
// which the card has run what came before the bottom-of-pipe write that
// meets it (0: none), which the part behind the wait goes behind.
std::optional<std::array<u64, 2>> value_met(const ValueWait& stood_at) {
  if (stood_at.met()) return std::array<u64, 2>{};
  if (!host_late()) return std::nullopt;
  const auto f = hooks().host_late_met;
  return f != nullptr ? f(stood_at) : std::nullopt;
}

template <class What>
bool hold(This self, What&& what);

// A submission to a queue whose lists are cut at their waits. The lists
// before the first one that waits run at once if the queue holds nothing;
// the rest goes behind what the queue holds, part by part
// (list::detach_parts): the waits of a part, then its host lists.
// release_held runs the queue's line as far as the values are there, now and
// whenever a submission has run.
void submit_cut(This self, std::span<const This> lists) {
  if (!host_there()) return;
  const QueueHooks& h = hooks();
  Queue& that = queue_of(self);
  usize first = 0;
  bool holds_nothing;
  {
    std::lock_guard held(that.mu);
    holds_nothing = that.held.empty();
  }
  if (holds_nothing) {
    first = lists.size();
    for (usize i = 0; i < lists.size(); ++i)
      if (h.list_cut != nullptr && h.list_cut(lists[i])) {
        first = i;
        break;
      }
  }
  // Opt-in async submission: detach on the title thread and run on the
  // submit_ahead FIFO worker for wait-free and ValueWait-cut direct batches
  // that have no borrowed CPU-side deferred inputs (e.g. FillRoot, defer_copy,
  // defer_refresh). Batches with borrowed inputs stay synchronous so title
  // writes immediately after ExecuteCommandLists cannot race deferred reads.
  // Pending DLSS-FG inputs are taken on the caller thread and published on the
  // worker in strict FIFO order so frame N+1 never overwrites frame N's inputs
  // before frame N's queued Present consumes them.
  const bool no_borrowed = h.list_has_borrowed_inputs != nullptr && !h.list_has_borrowed_inputs(lists);
  if (submit_ahead::enabled() && first > 0 && host_late() &&
      submit_ahead::detail::eligible(that.kind, holds_nothing, h.list_cut && first == lists.size(),
                                     h.list_detach != nullptr, h.host_execute_late != nullptr, no_borrowed) &&
      submit_ahead::ready()) {
    Taken work = h.list_detach(lists);
    std::move_only_function<void()> publish_fg;
    if (h.dlssfg_take_submitted != nullptr) {
      publish_fg = h.dlssfg_take_submitted(lists);
    } else if (h.dlssfg_submitted != nullptr) {
      submit_ahead::wait_present();
      h.dlssfg_submitted(lists);
    }
    if (work.lists()) {
      submit_ahead::push([self, work = std::move(work), publish_fg = std::move(publish_fg),
                          run = h.host_execute_late, kind = that.kind]() mutable {
        if (!hold(self, [&] { return Held{.what = Held::What::Run, .taken = std::move(work)}; })) {
          run(std::move(work), kind, {});
        }
        if (publish_fg) publish_fg();
        release_held(false, Releaser::Queue);
      });
    } else {
      submit_ahead::drain();
      if (publish_fg) publish_fg();
      release_held(false, Releaser::Queue);
    }
    return;
  }
  if (submit_ahead::enabled() && first < lists.size() && host_late() &&
      submit_ahead::detail::cut_eligible(that.kind, holds_nothing, h.list_cut != nullptr, h.list_detach != nullptr,
                                         h.list_detach_parts != nullptr, h.host_execute_late != nullptr,
                                         no_borrowed) &&
      submit_ahead::ready()) {
    Taken head = first > 0 ? h.list_detach(lists.first(first)) : Taken();
    std::move_only_function<void()> publish_fg;
    if (h.dlssfg_take_submitted != nullptr) {
      publish_fg = h.dlssfg_take_submitted(lists);
    } else if (h.dlssfg_submitted != nullptr) {
      submit_ahead::wait_present();
      h.dlssfg_submitted(lists);
    }
    std::vector<Part> parts = h.list_detach_parts(lists.subspan(first));
    submit_ahead::push([self, head = std::move(head), parts = std::move(parts), publish_fg = std::move(publish_fg),
                        run = h.host_execute_late, kind = that.kind]() mutable {
      if (head.lists()) {
        if (!hold(self, [&] { return Held{.what = Held::What::Run, .taken = std::move(head)}; })) {
          run(std::move(head), kind, {});
        }
      }
      if (publish_fg) publish_fg();
      if (!parts.empty()) {
        Queue& q = queue_of(self);
        {
          std::lock_guard held(q.mu);
          for (Part& part : parts) {
            for (const ValueWait& stood_at : part.waits)
              q.held.push_back(Held{.what = Held::What::Value, .wait = stood_at});
            q.held.push_back(Held{.what = Held::What::Run, .taken = std::move(part.taken)});
          }
        }
        waits(self);
      }
      release_held(false, Releaser::Queue);
    });
    return;
  }
  submit_ahead::drain();
  if (first > 0 && host_late()) {
    // Sent to the card and not waited for: their host sides are taken from
    // the title's lists (which it may reset before they have run) and come
    // back, with their tables' slots, when they are settled.
    Taken taken = h.list_detach != nullptr ? h.list_detach(lists.first(first)) : Taken();
    if (h.host_execute_late != nullptr) h.host_execute_late(std::move(taken), that.kind, {});
  } else if (first > 0) {
    if (h.host_execute != nullptr) h.host_execute(lists.first(first));
    // They have run: their descriptor tables' slots are free again, as on
    // the path without cuts (execute).
    if (h.list_tables_done != nullptr) h.list_tables_done(lists.first(first));
  }
  // An upscaler dispatch among them is the one the next present's frame
  // generation goes by, whether its list runs now or is held at a wait: the
  // present runs what the queues still hold before it shows anything.
  if (h.dlssfg_submitted != nullptr) h.dlssfg_submitted(lists);
  if (first < lists.size()) {
    std::vector<Part> parts = h.list_detach_parts != nullptr ? h.list_detach_parts(lists.subspan(first)) : std::vector<Part>();
    usize waits_in = 0;
    for (const Part& p : parts) waits_in += p.waits.size();
    LARP_LOG_RATE(Debug, 8, 0xFFFF, "gpu",
                  "queues: a submission is given to its queue part by part (its lists wait for memory values)",
                  log_arg("kind", that.kind), log_arg("lists", lists.size()), log_arg("run_at_once", first),
                  log_arg("parts", parts.size()), log_arg("waits", waits_in));
    {
      std::lock_guard held(that.mu);
      for (Part& part : parts) {
        for (const ValueWait& stood_at : part.waits)
          that.held.push_back(Held{.what = Held::What::Value, .wait = stood_at});
        that.held.push_back(Held{.what = Held::What::Run, .taken = std::move(part.taken)});
      }
    }
    waits(self);
  }
  // What ran may be what another queue waits for, and what was just given to
  // the queue may be free to run already.
  release_held(false, Releaser::Queue);
}

// Adds `what()` to what the queue holds, if it holds anything (it waits for
// a fence): whether it was added.
template <class What>
bool hold(This self, What&& what) {
  if (self == nullptr) return false;
  Queue& that = queue_of(self);
  std::lock_guard held(that.mu);
  if (that.held.empty()) return false;
  that.held.push_back(what());
  return true;
}

Hresult query(This self, const Iid* iid, This* out) {
  return object::answer(object::kQueue, iid, object::is(iid, kQueueIids) ? self : nullptr, out);
}

// The title's release of a queue reference. The last one frees the queue,
// which may still be on the list of waiting queues; whoever reads a queue
// through that list holds `releasing` (a pass of release_held, from its copy
// of the list to its end) or the list's own lock (the memory value watcher,
// the stall report). So the last release takes both, in a pass's order, takes
// the queue off the list and frees it before either is let go: no one finds
// it there freed. A release that leaves a reference takes neither.
u32 release(This self) {
  submit_ahead::drain();
  struct Both {
    std::unique_lock<std::mutex> one, waiting;
  };
  bool held_releasing = false;
  const u32 count = object::release_held<Queue>(self, [self, &held_releasing] {
    State& s = state();
    Both both{releasing(Releaser::Queue), std::unique_lock(s.waiting_mu)};
    held_releasing = true;
    std::erase(s.waiting, reinterpret_cast<uptr>(self));
    return both;
  });
  // A pass that found `releasing` taken while this queue was being freed is
  // made now.
  if (held_releasing && state().recheck.load(std::memory_order_seq_cst)) release_held(false, Releaser::Queue);
  return count;
}

// Runs the lists' host lists and waits for them. A queue that waits for a
// fence keeps them until the fence is reached.
void execute(This self, u32 count, const This* lists_at) {
  if (lists_at == nullptr) return;
  const Timed timed(Call::Execute);
  if (host_there()) {
    const QueueHooks& h = hooks();
    // The title passes `count` lists.
    const std::span<const This> lists(lists_at, count);
    LARP_ZONE("the title's ExecuteCommandLists");
    if (self != nullptr) {
      submit_cut(self, lists);
      return;
    }
    submit_ahead::drain();
    const bool kept = hold(self, [&] {
      return Held{.what = Held::What::Run, .taken = h.list_detach != nullptr ? h.list_detach(lists) : Taken()};
    });
    if (kept) return;
    if (h.host_execute != nullptr) h.host_execute(lists);
    if (h.list_tables_done != nullptr) h.list_tables_done(lists);
    // What the lists wrote at the bottom of the pipe may be a fence another
    // queue waits for.
    release_held(false, Releaser::Queue);
    return;
  }
  LARP_LOG_ONCE(Warn, "gpu", "queues: command lists submitted with no host device to run them",
                log_arg("count", count));
}

// Submission tagged with the frame it belongs to `(count, lists, frame
// token, flags)`; frames are paced elsewhere, so it runs as a plain one.
void execute_x(This self, u32 count, const This* lists, u64, u32) { execute(self, count, lists); }

Hresult signal(This self, This target, u64 value) {
  if (target == nullptr) return object::kInvalidArg;
  LARP_ZONE("the title's queue Signal");
  const Timed timed(Call::Signal);
  if (self && submit_ahead::async_signal_enabled() && queue_of(self).kind == 0 && host_late() &&
      submit_ahead::ready()) {
    Queue& that = queue_of(self);
    auto retained = std::make_shared<fence::FenceRef>(fence::FenceRef::retain(target));
    std::lock_guard held(that.mu);
    if (submit_ahead::detail::signal_eligible(that.kind, that.held.empty(), true, true) &&
        submit_ahead::try_push_signal([self, retained, value] {
          This live = retained->as_this();
          try {
            if (const auto f = hooks().framewaits_signalled) f(reinterpret_cast<uptr>(live), value);
            if (hold(self, [&] {
                  return Held{.what = Held::What::Signal, .fence = fence::FenceRef::retain(live), .value = value};
                }))
              return;
            if (!host_late_signal(live, value)) {
              const Hresult hr = fence::signal(live, value);
              if (hr != object::kOk) {
                fence::fail(live);
                throw std::runtime_error("async fence signal failed");
              }
            }
          } catch (...) {
            fence::fail(live);
            throw;
          }
        }))
      return object::kOk;
  }
  submit_ahead::drain();
  if (const auto f = hooks().framewaits_signalled) f(reinterpret_cast<uptr>(target), value);
  // A queue that waits signals after what it holds.
  if (hold(self, [&] {
        return Held{.what = Held::What::Signal, .fence = fence::FenceRef::retain(target), .value = value};
      }))
    return object::kOk;
  // Behind the submissions sent to the card and not waited for: the fence is
  // set when they are settled.
  if (host_late_signal(target, value)) return object::kOk;
  return fence::signal(target, value);
}

// Signal with sync settings for the top and bottom of the pipe; our
// submissions are complete when they return, so it signals at once.
Hresult signal2_x(This self, This target, u64 value, const u8*, const u8*) { return signal(self, target, value); }

// ---- PIX markers and events ----

PixOp pix_op_from(pix::DecodedMarker marker) {
  switch (marker.kind) {
    case pix::EventKind::SetMarker: return {PixOp::What::SetMarker, std::move(marker.name)};
    case pix::EventKind::BeginEvent: return {PixOp::What::BeginEvent, std::move(marker.name)};
    case pix::EventKind::EndEvent: break;
  }
  return {PixOp::What::EndEvent, {}};
}

// The operation on the queue's host queue, where there is a host.
void emit_pix_op(Queue& q, const PixOp& op) {
  if (!host_there()) return;
  const QueueHooks& h = hooks();
  switch (op.what) {
    case PixOp::What::SetMarker:
      if (h.host_queue_pix_set_marker != nullptr) h.host_queue_pix_set_marker(q.kind, op.name);
      break;
    case PixOp::What::BeginEvent:
      if (h.host_queue_pix_begin_event != nullptr &&
          pix::is_tracked(h.host_queue_pix_begin_event(q.kind, q.pix_owner, op.name)))
        q.pix_active.store(true, std::memory_order_release);
      break;
    case PixOp::What::EndEvent:
      if (q.pix_active.load(std::memory_order_acquire) && h.host_queue_pix_end_event != nullptr)
        h.host_queue_pix_end_event(q.kind, q.pix_owner);
      break;
  }
}

// A decoded marker: logged; passed on to the host queue where markers are
// forwarded, at once if the queue holds nothing, else in its place behind
// what the queue holds.
void apply_pix_marker(This self, pix::DecodedMarker marker) {
  pix::log_marker("queue", marker);
  if (!pix::forward_enabled() || self == nullptr) return;
  Queue& q = queue_of(self);
  PixOp op = pix_op_from(std::move(marker));
  {
    std::lock_guard held(q.mu);
    if (!q.held.empty()) {
      q.held.push_back(Held{.what = Held::What::Pix, .pix = std::move(op)});
      return;
    }
  }
  emit_pix_op(q, op);
}

// The caller passes `data` readable for `size` bytes (or null and 0).
void set_marker(This self, u32 metadata, const void* data, u32 size) {
  submit_ahead::drain();
  if (auto decoded = pix::decode_marker_ptr(pix::EventKind::SetMarker, metadata, data, size))
    apply_pix_marker(self, std::move(*decoded));
}

void begin_event(This self, u32 metadata, const void* data, u32 size) {
  submit_ahead::drain();
  if (auto decoded = pix::decode_marker_ptr(pix::EventKind::BeginEvent, metadata, data, size))
    apply_pix_marker(self, std::move(*decoded));
}

void end_event(This self) {
  submit_ahead::drain();
  if (pix::enabled()) apply_pix_marker(self, pix::DecodedMarker::end_event());
}

// The console's InsertGpuMarker(opcode, data, size), in newer queues.
void insert_gpu_marker(This self, u8 opcode, const void* data, u32 size) {
  submit_ahead::drain();
  if (auto decoded = pix::decode_gpu_marker_ptr(opcode, data, size)) apply_pix_marker(self, std::move(*decoded));
}

// The console's InsertTimingMarker(opcode), in newer queues.
void insert_timing_marker(This, u8 opcode) {
  if (pix::enabled()) pix::log_timing_marker("queue", opcode);
}

// From here on the queue runs nothing it is given until `fence` reaches
// `value`: how the console orders work between queues (the title's compute
// queue waits for the depth the graphics queue draws). Our submissions run
// when they are made, so a wait for a value already reached is nothing;
// otherwise what the queue is given next is held until a signal or a list's
// bottom-of-pipe write gets the fence there.
Hresult wait(This self, This target, u64 value) {
  if (target == nullptr) return object::kInvalidArg;
  LARP_ZONE("the title's queue Wait");
  const Timed timed(Call::Wait);
  submit_ahead::drain();
  if (self != nullptr) {
    Queue& that = queue_of(self);
    const u64 now = fence::value(target);
    // Whether the title uses this at all (the first calls).
    LARP_LOG_RATE(Debug, 8, 0xFFFF, "gpu", "queues: a queue is told to wait for a fence", log_arg("kind", that.kind),
                  log_arg("now", now), log_arg("value", value));
    bool behind;
    {
      std::lock_guard held(that.mu);
      behind = !that.held.empty() || now < value;
      if (behind)
        that.held.push_back(Held{.what = Held::What::Wait, .fence = fence::FenceRef::retain(target), .value = value});
    }
    if (behind) {
      LARP_LOG_RATE(Debug, 8, 0xFFFF, "gpu", "queues: a queue waits for a fence not reached yet",
                    log_arg("kind", that.kind), log_arg("now", now), log_arg("value", value));
      waits(self);
      // The fence may have got there meanwhile.
      release_held(false, Releaser::Queue);
    }
  }
  return object::kOk;
}

// Ticks per second of GPU timestamps (Written::Kind::GpuTimestamp).
Hresult timestamp_frequency(This, u64* out) {
  if (out == nullptr) return object::kInvalidArg;
  *out = kTimestampFrequency;
  return object::kOk;
}

u64 system_timestamp() {
  LARGE_INTEGER count{};
  QueryPerformanceCounter(&count);
  return static_cast<u64>(count.QuadPart);
}

void release_held_at_present(bool late);

// The colour space a plane in HDR10 has: PQ over BT.2020
// (DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020).
constexpr u32 kHdr10ColourSpace = 12;

// The plane the others are laid over: the first in the HDR10 colour space
// that has a resource, else the first plane.
//
// Under its HDR output mode with an interface plane of its own (which a
// custom output size brings, through the legacy 4K interface flag), the title
// gives the interface first (sRGB, 8 bits) and its scene second (HDR10, 10
// bits), and the console's display lays the interface over the scene. Taken
// as the base, the interface would set the swap chain's format (8 bits, so
// HDR10 never on) and the opaque scene would cover it. Otherwise (SDR, where
// the scene comes first, or a first plane in the HDR10 colour space) the
// first plane stays the base.
usize base_plane_of(std::span<const Plane> planes) noexcept {
  for (usize i = 0; i < planes.size(); ++i)
    if (planes[i].colour_space == kHdr10ColourSpace && planes[i].count > 0 && planes[i].resources != nullptr) return i;
  return 0;
}

// Shows the planes' first resources in our window, the others laid over the
// base plane (base_plane_of; planes.rs).
//
// shortcut: every plane whole over the whole window, whatever part and
// placement its parameters give; the sources expected in the common state.
Hresult present(This, u32 planes, const Plane* plane_parameters, const u8*) {
  LARP_ZONE("the title's present");
  const Timed timed(Call::Present);
  const QueueHooks& h = hooks();
  const bool async_present = submit_ahead::enabled() && host_late() && submit_ahead::ready();
  // Drain queued submissions and force-release any lists still held behind an
  // unmet ValueWait BEFORE returning or handing off async Present, so the title
  // thread cannot mutate borrowed inputs before held lists are submitted.
  (void)submit_ahead::drain();
  release_held_at_present(host_late());
  const u64 frame = g_frames.fetch_add(1, std::memory_order_relaxed) + 1;
  // (The line of draws and dispatches at frames that are powers of two is
  // the diagnostics build's.)
  if (h.capture_frame_drew != nullptr) h.capture_frame_drew(frame, h.draw_drawn != nullptr ? h.draw_drawn() : u64{0});
  // The title passes `planes` plane descriptions; each lists `count` resources.
  const std::span<const Plane> all =
      planes > 0 && plane_parameters != nullptr ? std::span(plane_parameters, planes) : std::span<const Plane>();
  const usize base = base_plane_of(all);
  if (base != 0)
    LARP_LOG_ONCE(Info, "gpu",
                  "present: the plane in the HDR10 colour space is the base, the others are laid over it (said once)",
                  log_arg("base", base), log_arg("planes", planes));
  HostTexture texture;
  std::vector<HostTexture> over;
  if (base < all.size() && all[base].count > 0 && all[base].resources != nullptr) {
    const This resource = *all[base].resources;
    texture = h.resource_host_side != nullptr ? h.resource_host_side(resource) : HostTexture();
    if (texture != nullptr && host_there()) {
      // The planes other than the base, in their order, each by its first resource.
      for (usize i = 0; i < all.size(); ++i) {
        const Plane& plane = all[i];
        if (i == base || plane.count == 0 || plane.resources == nullptr) continue;
        HostTexture copy = h.resource_host_copy != nullptr ? h.resource_host_copy(*plane.resources) : HostTexture();
        if (copy != nullptr) over.push_back(std::move(copy));
      }
    }
  }
  if (async_present) {
    submit_ahead::push_present([texture = std::move(texture), over = std::move(over), frame, h]() mutable {
      if (texture != nullptr && host_there()) {
        const u64 reflex = h.reflex_present_begin != nullptr ? h.reflex_present_begin() : u64{0};
        if (h.host_present != nullptr) h.host_present(texture, over, frame);
        if (h.reflex_present_end != nullptr) h.reflex_present_end(reflex);
      }
      if (const auto hook = g_on_present.load(std::memory_order_acquire)) hook();
      LARP_FRAME_MARK;
    });
    return object::kOk;
  }
  if (texture != nullptr && host_there()) {
    const u64 reflex = h.reflex_present_begin != nullptr ? h.reflex_present_begin() : u64{0};
    if (h.host_present != nullptr) h.host_present(texture, over, frame);
    if (h.reflex_present_end != nullptr) h.reflex_present_end(reflex);
  }
  if (const auto hook = g_on_present.load(std::memory_order_acquire)) hook();
  // The profiler's frame: from present to present.
  LARP_FRAME_MARK;
  return object::kOk;
}

// Suspend (0xb8 in newer queues): the title calls it on its way to being
// suspended (its window closed). It got E_NOTIMPL from the missing slot,
// logged as a warning on every exit. The submissions sent to the card are
// settled so that the queue is idle, as a suspended one is; the arguments are
// not read.
Hresult suspend(This) {
  submit_ahead::drain();
  if (const auto f = hooks().host_settle_for_suspend) f();
  return object::kOk;
}

// Resume (0xc0 in newer queues): nothing was stopped by suspend, so the queue
// takes work again at once.
Hresult resume(This) { return object::kOk; }

void desc(This self, Desc* out) {
  if (out != nullptr) *out = queue_of(self).desc;
}

template <class F>
object::Fn fn(F f) {
  return reinterpret_cast<object::Fn>(f);
}

// Newer titles' queues have two more methods after SetMarker (11 / 0x58),
// BeginEvent (12 / 0x60) and EndEvent (13 / 0x68) and before Signal: slot 14
// (0x70) InsertGpuMarker and slot 15 (0x78) InsertTimingMarker, so every slot
// from 0x70 on is two later (the methods before it kept in place). Inferred
// from the title's calls: Signal 0x80 `(fence, value)`, timestamp frequency
// 0x90, suspend and resume 0xb8/0xc0, PresentX 0x100, the frame-token
// submission 0x118 `(count, lists, token, flags)`.
constexpr usize newer_slot(usize slot) noexcept { return slot >= 14 ? slot + 2 : slot; }

// The queue methods by their slot in older titles' queues (the 2020-era
// layout): IUnknown 3, object 4, device child 1, queue 26 (12 as on PC, then
// console ones). The table has the newer queues' length, 38 methods (to
// 0x128): a call of one we do not have is answered and said, not a jump past
// the table.
std::array<object::Fn, 38> queue_table(bool newer) {
  auto f = object::d3d12_object(object::missing_table<object::kQueue, 38>());
  const std::pair<usize, object::Fn> methods[] = {
      {0, fn(&query)},
      {2, fn(&release)},
      {7, fn(&object::parent_device)},  // 0x38
      {10, fn(&execute)},               // 0x50
      {11, fn(&set_marker)},            // 0x58 set marker
      {12, fn(&begin_event)},           // 0x60 begin event
      {13, fn(&end_event)},             // 0x68 end event
      {14, fn(&signal)},                // 0x70
      {15, fn(&wait)},                  // 0x78
      {16, fn(&timestamp_frequency)},   // 0x80
      {21, fn(&suspend)},               // 0xa8 (newer 0xb8)
      {22, fn(&resume)},                // 0xb0 (newer 0xc0)
      {26, fn(&desc)},                  // 0xd0
      // 29 (0xe8) CopyPageMappingsBatchX: the title's streaming pager calls
      // it, and it does not run (pager.rs); a call is said by the slot's
      // report.
      {30, fn(&present)},               // 0xf0
      {33, fn(&execute_x)},             // 0x108
      {32, fn(&signal2_x)},             // 0x100
  };
  for (const auto& [slot, method] : methods) f[newer ? newer_slot(slot) : slot] = method;
  // The methods only newer queues have (0x70, 0x78).
  if (newer) {
    f[14] = fn(&insert_gpu_marker);
    f[15] = fn(&insert_timing_marker);
  }
  return f;
}

const auto kFunctions = queue_table(false);
const auto kNewerFunctions = queue_table(true);

// As the Rust's `{:?}` writes a string.
std::string quoted(const std::string& s) {
  std::string out = "\"";
  for (const char c : s) {
    if (c == '"' || c == '\\') out += '\\';
    out += c;
  }
  return out + '"';
}

}  // namespace

bool ValueWait::holds_for(u64 v) const noexcept {
  // Only the word read is masked.
  if (mask) v = u64{static_cast<u32>(v) & *mask};
  const u64 ref = reference;
  switch (comparison) {
    case 1: return false;
    case 2: return v < ref;
    case 3: return v == ref;
    case 4: return v <= ref;
    case 5: return v > ref;
    case 6: return v != ref;
    case 7: return v >= ref;
    default: return true;
  }
}

namespace {
// Reads title memory; false if a page of it is not readable (host::read_into).
bool read_into(const u8* from, std::span<u8> into) {
  if (const auto f = hooks().host_read_into) return f(from, into);
  SIZE_T done = 0;
  return ReadProcessMemory(GetCurrentProcess(), from, into.data(), into.size(), &done) != 0;
}
}  // namespace

bool ValueWait::met() const {
  const usize bytes = place().second;
  if (address == 0) return true;
  // The low `bytes` bytes; the rest stays zero.
  u8 raw[8] = {};
  if (!read_into(reinterpret_cast<const u8*>(static_cast<uptr>(address)), std::span(raw, bytes))) return true;
  u64 v;
  std::memcpy(&v, raw, sizeof v);
  return holds_for(v);
}

std::optional<u64> ValueWait::now() const {
  const usize bytes = place().second;
  u8 raw[8] = {};
  if (address == 0 || !read_into(reinterpret_cast<const u8*>(static_cast<uptr>(address)), std::span(raw, bytes)))
    return std::nullopt;
  u64 v;
  std::memcpy(&v, raw, sizeof v);
  return v;
}

std::string ValueWait::text() const {
  return std::format("ValueWait {{ address: {}, comparison: {}, reference: {}, mask: {} }}", address, comparison,
                     reference, mask ? std::format("Some({})", *mask) : std::string("None"));
}

void set_queue_hooks(const QueueHooks& h) noexcept { g_hooks.store(new QueueHooks(h), std::memory_order_release); }

QueueHooks queue_hooks() noexcept { return hooks(); }

Hresult create(This, const Desc* desc_at, const Iid* iid, This* out) {
  // The title passes a description (null is tolerated).
  if (desc_at == nullptr) return object::kInvalidArg;
  const Desc d = *desc_at;
  LARP_LOG(Debug, "gpu", "queues: command queue made", log_arg("kind", d.kind), log_arg("priority", d.priority),
           log_arg("flags", d.flags), log_arg("nodes", d.nodes));
  auto* const made = new Queue(device::newer() ? kNewerFunctions.data() : kFunctions.data(), d);
  return object::hand_out(object::kQueue, made, iid, kQueueIids, out);
}

Hresult create_x(This self, const DescX* desc_at, const Iid* iid, This* out) {
  // The title passes a description (null is tolerated).
  if (desc_at == nullptr) return object::kInvalidArg;
  const DescX x = *desc_at;
  LARP_LOG(Debug, "gpu", "queues: console command queue made", log_arg("kind", x.kind), log_arg("flags", x.flags),
           log_arg("engine_or_pipe", x.engine_or_pipe), log_arg("queue", x.queue));
  const Desc d{x.kind, 0, x.flags, 1};
  return create(self, &d, iid, out);
}

namespace {
// One pass over the waiting queues, with `releasing` held by the caller.
void drain_held(bool all) {
  State& s = state();
  // Whether a queue is left standing at a memory value: the last pass over
  // the queues says (it moves nothing).
  bool at_value = false;
  for (;;) {
    at_value = false;
    std::vector<uptr> queues;
    {
      std::lock_guard waiting(s.waiting_mu);
      queues = s.waiting;
    }
    bool moved = false;
    for (const uptr q : queues) {
      // A live queue: one is freed and taken off the list only with
      // `releasing` held, which this pass holds (release).
      Queue& that = *reinterpret_cast<Queue*>(q);
      std::lock_guard held_lock(that.mu);
      std::vector<Held>& held = that.held;
      for (;;) {
        if (held.empty()) break;
        std::optional<std::array<u64, 2>> met;
        {
          const Held& first = held.front();
          if (first.what == Held::What::Wait) {
            if (!all && fence::value(first.fence.as_this()) < first.value) break;
          } else if (first.what == Held::What::Value) {
            met = value_met(first.wait);
            if (!met && !all) {
              at_value = true;
              break;
            }
          }
        }
        Held item = std::move(held.front());
        held.erase(held.begin());
        switch (item.what) {
          case Held::What::Wait: break;
          case Held::What::Value: {
            // The part behind the wait goes behind the write that meets it,
            // on whichever host queue.
            if (met) {
              const auto run = std::ranges::find(held, Held::What::Run, &Held::what);
              if (run != held.end())
                for (usize i = 0; i < 2; ++i) run->behind[i] = std::max(run->behind[i], (*met)[i]);
            }
            // Passed at a present without being met: what the queue stood at.
            if (all && !met)
              LARP_LOG_RATE(Warn, 16, 0xFFFF, "gpu",
                            "queues: a wait for a memory value was not met at a present; the queue runs on",
                            log_arg("queue", reinterpret_cast<const void*>(q)), log_arg("wait", item.wait.text()));
            break;
          }
          case Held::What::Run: {
            const QueueHooks& h = hooks();
            if (host_late() && host_there()) {
              // Not waited for: the host keeps the lists until they are settled.
              if (h.host_execute_late != nullptr) h.host_execute_late(std::move(item.taken), that.kind, item.behind);
            } else {
              bool ran = false;
              if (host_there()) {
                if (h.host_execute_taken != nullptr) h.host_execute_taken(item.taken);
                ran = true;
              }
              // They have run: their host lists are used again.
              if (ran && h.list_recycle != nullptr) h.list_recycle(std::move(item.taken));
            }
            if (all)
              LARP_LOG_ONCE(Warn, "gpu",
                            "queues: a queue still held a submission at a present; its fence was not reached");
            break;
          }
          // Behind what was sent to the card and not waited for, if anything was.
          case Held::What::Signal:
            if (!host_late_signal(item.fence.as_this(), item.value)) fence::set(item.fence.as_this(), item.value);
            break;
          case Held::What::Pix: emit_pix_op(that, item.pix); break;
        }
        moved = true;
      }
      if (held.empty()) {
        std::lock_guard waiting(s.waiting_mu);
        std::erase(s.waiting, q);
      }
    }
    if (!moved) break;
  }
  stands_at_value(at_value);
}

bool waiting_empty() {
  State& s = state();
  std::lock_guard waiting(s.waiting_mu);
  return s.waiting.empty();
}

// At a present: the ordinary pass (when `late`) and then the forced one with
// `releasing` taken once, so that a producer that is ready is always
// submitted before a consumer is forced past a wait not met.
void release_held_at_present(bool late) {
  if (waiting_empty()) return;
  LARP_ZONE("release_held");
  State& s = state();
  {
    const std::unique_lock one = releasing(Releaser::Present);
    s.recheck.store(false, std::memory_order_seq_cst);
    if (late) drain_held(false);
    drain_held(true);
  }
  if (perf_flags::opt_release_held() && s.recheck.load(std::memory_order_seq_cst))
    release_held(false, Releaser::Present);
}
}  // namespace

void release_held(bool all, Releaser by) {
  if (waiting_empty()) return;
  State& s = state();
  const bool opt = perf_flags::opt_release_held();
  LARP_ZONE("release_held");
  // Only the passes that need not run (a queue call's, the helper's, the
  // watcher's) come back where the lock is taken; a fence's signal stays
  // synchronous, so that a fence set back quickly cannot hide a value it
  // was signalled to in between, and so does a present.
  std::unique_lock<std::mutex> one;
  if (opt && !all && by != Releaser::Fence && by != Releaser::Present) {
    s.recheck.store(true, std::memory_order_seq_cst);
    one = std::unique_lock(s.releasing, std::try_to_lock);
    if (!one.owns_lock()) return;
  } else {
    one = releasing(by);
  }
  for (;;) {
    s.recheck.store(false, std::memory_order_seq_cst);
    drain_held(all);
    one.unlock();
    if (!perf_flags::opt_release_held() || !s.recheck.load(std::memory_order_seq_cst)) break;
    one = std::unique_lock(s.releasing, std::try_to_lock);
    if (!one.owns_lock()) break;
  }
}

std::array<u64, 5> release_waited() {
  std::array<u64, 5> out{};
  for (usize i = 0; i < out.size(); ++i) out[i] = g_release_waited[i].exchange(0, std::memory_order_relaxed);
  return out;
}

std::vector<std::string> held_report() {
  State& s = state();
  const std::unique_lock waiting(s.waiting_mu, std::try_to_lock);
  if (!waiting.owns_lock()) return {"queues: the list of waiting queues is locked"};
  std::vector<std::string> lines;
  for (const uptr q : s.waiting) {
    // A live queue: one is freed and taken off the list with the list locked (release).
    Queue& that = *reinterpret_cast<Queue*>(q);
    const std::unique_lock held_lock(that.mu, std::try_to_lock);
    if (!held_lock.owns_lock()) {
      lines.push_back(std::format("queue {:#x} kind {}: what it holds is locked", q, that.kind));
      continue;
    }
    const std::vector<Held>& held = that.held;
    std::string stands = "nothing";
    if (!held.empty()) {
      const Held& first = held.front();
      switch (first.what) {
        case Held::What::Wait:
          stands = std::format("a wait for the fence {:#x} to reach {} (now {})", first.fence.addr(), first.value,
                               fence::value(first.fence.as_this()));
          break;
        case Held::What::Value: {
          const std::optional<u64> now = first.wait.now();
          stands = std::format("{} (in memory now: {})", first.wait.text(),
                               now ? std::format("Some({})", *now) : std::string("None"));
          break;
        }
        case Held::What::Run: stands = std::format("a submission of {} lists", first.taken.order().size()); break;
        case Held::What::Signal:
          stands = std::format("a signal of the fence {:#x} to {}", first.fence.addr(), first.value);
          break;
        case Held::What::Pix:
          switch (first.pix.what) {
            case PixOp::What::SetMarker: stands = std::format("a PIX marker ({})", first.pix.name); break;
            case PixOp::What::BeginEvent: stands = std::format("a PIX event ({})", first.pix.name); break;
            case PixOp::What::EndEvent: stands = "a PIX event end"; break;
          }
          break;
      }
    }
    usize count[5] = {};
    std::string signals = "[";
    usize said = 0;
    for (const Held& h : held) {
      ++count[static_cast<usize>(h.what)];
      if (h.what != Held::What::Signal || said == 4) continue;
      if (said++ > 0) signals += ", ";
      signals += quoted(
          std::format("{:#x} to {} (now {})", h.fence.addr(), h.value, fence::value(h.fence.as_this())));
    }
    signals += ']';
    lines.push_back(std::format(
        "queue {:#x} kind {} stands at {}; behind it {} fence waits, {} value waits, {} submissions, {} signals {}", q,
        that.kind, stands, count[static_cast<usize>(Held::What::Wait)], count[static_cast<usize>(Held::What::Value)],
        count[static_cast<usize>(Held::What::Run)], count[static_cast<usize>(Held::What::Signal)], signals));
  }
  return lines;
}

void Written::write(u8* at, usize bytes) const {
  // The layer's own words (query's answers): an aligned atomic qword held
  // while the list that writes it is.
  const auto own = [at]() -> std::atomic<u64>& { return *reinterpret_cast<std::atomic<u64>*>(at); };
  const auto qword_at = [](u64 from) {
    return *reinterpret_cast<const volatile u64*>(static_cast<uptr>(from));
  };
  u64 v = 0;
  switch (kind) {
    case Kind::Own: own().store(value, std::memory_order_relaxed); return;
    case Kind::Add:
      // A qword of a mapping the list keeps.
      own().fetch_add(qword_at(value), std::memory_order_relaxed);
      return;
    case Kind::Value: v = value; break;
    case Kind::GpuTimestamp: {
      static const Clock::time_point start = Clock::now();
      const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
      v = static_cast<u64>(elapsed) / (1'000'000'000 / kTimestampFrequency);
      break;
    }
    case Kind::SystemTimestamp: v = system_timestamp(); break;
    // A mapped buffer the list keeps until its reset.
    case Kind::Mapped: v = qword_at(value); break;
    case Kind::Answer: v = query::landed(static_cast<uptr>(value)); break;
  }
  // The title names writable GPU memory (unified with ours).
  if (bytes == 4) {
    const u32 low = static_cast<u32>(v);
    std::memcpy(at, &low, sizeof low);
  } else {
    std::memcpy(at, &v, sizeof v);
  }
  // Into the heap fed in the card's memory: the piece there does not see it.
  if (const auto f = hooks().heapfeed_layer_wrote) f(reinterpret_cast<uptr>(at), bytes);
}

void on_present(void (*hook)()) {
  void (*none)() = nullptr;
  g_on_present.compare_exchange_strong(none, hook, std::memory_order_acq_rel);
}

u64 presented() noexcept { return g_frames.load(std::memory_order_relaxed); }

usize base_plane(std::span<const Plane> planes) noexcept { return base_plane_of(planes); }

void install() noexcept {
  fence::FenceHooks h = fence::fence_hooks();
  h.queue_release_held = [] { release_held(false, Releaser::Fence); };
  fence::set_fence_hooks(h);
}

namespace detail {
u64 watcher_looks() noexcept { return g_watcher_looks.load(std::memory_order_relaxed); }
}  // namespace detail

}  // namespace larp::gpu::queue
