// Command queues (port of larp-gpu queue.rs). Submitted lists run on the host
// GPU and are waited for, so fence signals complete at once.
//
// Queues wait for fences, and a list is cut into host lists at its waits for
// memory values (list.rs's cut): a queue runs a submission part by part,
// standing at each wait until the value is in memory, with everything
// recorded before the wait run and its bottom-of-pipe writes done, as on the
// console. A present runs what queues still hold: a wait is not kept across
// frames. A wait or a signal a queue holds keeps its fence (fence::FenceRef)
// until it has run or the queue is freed.
//
// The title's PIX markers and events on a queue (gpu/pix.h) go to its host
// queue where markers are forwarded, in their place behind what the queue
// holds; Suspend settles what was sent to the card.
//
// What a queue asks of unported parts (the host device and its late
// submissions, the lists' host sides, textures' host copies, statistics)
// goes through QueueHooks. With no `host` hook there is no host device:
// submissions run nothing, as the Rust does without one. Diagnostics-only
// parts (the capture's lines, pass recorder, black-frame watch) are not
// ported.
#pragma once

#include <array>
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "larp/gpu/object.h"
#include "larp/gpu/pageable.h"
#include "larp/gpu/pix.h"

namespace larp::gpu::queue {

using object::Hresult;
using object::Iid;
using object::This;

inline constexpr std::array<Iid, 4> kQueueIids = {
    object::guid(0x0ec870a6, 0x5d7e, 0x4c22, {0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed}),
    kPageableIids[0],
    kPageableIids[1],
    kPageableIids[2],
};

// D3D12_COMMAND_QUEUE_DESC.
struct Desc {
  u32 kind;
  i32 priority;
  u32 flags;
  u32 nodes;
};

// The console's queue description: an engine or pipe and a queue on it in
// place of PC's priority and node mask.
struct DescX {
  u32 kind;
  u32 flags;
  u32 engine_or_pipe;
  u32 queue;
};

// A present's plane as the title fills it (72 bytes each): frame token, the
// plane's resources, then the part of each that is shown and where on the
// screen and its colour space.
struct Plane {
  u64 token;
  u32 count;
  const This* resources;
  const u8* source;
  const u8* placement;
  u32 colour_space;
  u32 rest[7];
};
static_assert(sizeof(Plane) == 72 && offsetof(Plane, resources) == 16);

// A GPU wait for a memory value (list.rs's ValueWait, which the queue stands
// at): the list's commands after it run when the 32 or 64 bits at `address`
// compare as asked with `reference`.
struct ValueWait {
  u64 address = 0;
  u32 comparison = 0;
  u64 reference = 0;
  // A 32-bit wait: the word read is masked with this before it is compared
  // (the reference is not). None: a 64-bit wait.
  std::optional<u32> mask;

  // Whether the memory holds what is waited for now. The comparison codes
  // are taken to be the comparison functions' (1 never .. 8 always, value
  // against reference); one not known counts as met, and so does memory that
  // is not mapped (the value is read through the kernel, which reports
  // memory that is not there instead of faulting).
  [[nodiscard]] bool met() const;
  // The raw value at the address now (4 bytes of it for a 32-bit wait), if
  // the memory is there: for the stall report.
  [[nodiscard]] std::optional<u64> now() const;
  // Where the value waited for is: address and bytes.
  [[nodiscard]] std::pair<uptr, usize> place() const noexcept {
    return {static_cast<uptr>(address), mask ? usize{4} : usize{8}};
  }
  // Whether the wait is met with `value` at its address (for a 32-bit wait
  // its low half, masked).
  [[nodiscard]] bool holds_for(u64 value) const noexcept;
  // As the Rust's `{:?}` writes it.
  [[nodiscard]] std::string text() const;
};

// The host sides of submitted lists, taken from the title's lists (which it
// may reset meanwhile), and the order they run in: list.rs's
// `(Vec<Detached>, Vec<usize>)`. The lists are the list module's (opaque
// here); `drop` lets them go where nothing took them over.
class Taken {
 public:
  Taken() = default;
  Taken(void* lists, std::vector<usize> order, void (*drop)(void* lists)) noexcept
      : lists_(lists), order_(std::move(order)), drop_(drop) {}
  Taken(Taken&& o) noexcept
      : lists_(std::exchange(o.lists_, nullptr)), order_(std::move(o.order_)), drop_(o.drop_) {}
  Taken& operator=(Taken&& o) noexcept {
    if (this != &o) {
      reset();
      lists_ = std::exchange(o.lists_, nullptr);
      order_ = std::move(o.order_);
      drop_ = o.drop_;
    }
    return *this;
  }
  Taken(const Taken&) = delete;
  Taken& operator=(const Taken&) = delete;
  ~Taken() { reset(); }

  [[nodiscard]] void* lists() const noexcept { return lists_; }
  [[nodiscard]] const std::vector<usize>& order() const noexcept { return order_; }
  // The lists, now the caller's to let go.
  [[nodiscard]] void* release() noexcept { return std::exchange(lists_, nullptr); }

 private:
  void reset() noexcept {
    if (lists_ != nullptr && drop_ != nullptr) drop_(lists_);
    lists_ = nullptr;
  }
  void* lists_ = nullptr;
  std::vector<usize> order_;
  void (*drop_)(void*) = nullptr;
};

// What a queue is given for submitted lists that were cut at their waits
// (an entry of list.rs's Parts): the waits it stands at, then the host lists
// it runs once they are met.
struct Part {
  std::vector<ValueWait> waits;
  Taken taken;
};

// Who waits to take the lock one pass of release_held holds.
enum class Releaser : usize {
  Queue = 0,    // the title's queue calls: a submission, a wait, the release of a queue
  Present = 1,  // the title's present
  Fence = 2,    // a fence set at once by a signal: the title's, or a queue's that nothing holds back
  Helper = 3,   // the thread that looks at the queues after a landing (host)
  Watcher = 4,  // the thread that watches the memory value a queue stands at
};

// framewaits::Call, for the calls timed here.
enum class Call : u32 { Execute = 0, Signal = 1, Wait = 2, Present = 3 };

// A host texture (resource.rs's HostTexture), shared; opaque here.
using HostTexture = std::shared_ptr<const void>;

struct QueueHooks {
  // --- host.rs ---
  // Whether there is a host device (host::host().is_some(); made on first use).
  bool (*host)() = nullptr;
  bool (*host_late)() = nullptr;  // host::late
  // host.execute of the lists' host lists (list::host_lists_of each, in order): run and waited for.
  void (*host_execute)(std::span<const This> lists) = nullptr;
  // host.execute of the taken lists in their order: run and waited for.
  void (*host_execute_taken)(const Taken& taken) = nullptr;
  // host.execute_late(lists, order, queues::for_kind(kind), after): sent and not waited for.
  void (*host_execute_late)(Taken taken, u32 kind, std::array<u64, 2> after) = nullptr;
  bool (*host_late_signal)(This fence, u64 value) = nullptr;  // host::late_signal
  void (*host_settle_for_suspend)() = nullptr;                // host::settle_for_suspend
  std::optional<std::array<u64, 2>> (*host_late_met)(const ValueWait& wait) = nullptr;  // host::late_met
  // host::read_into; without it the kernel's read it comes down to.
  bool (*host_read_into)(const u8* from, std::span<u8> into) = nullptr;
  void (*host_frame_thread)() = nullptr;  // host::frame_thread
  // host.present(shown, over, frame).
  void (*host_present)(const HostTexture& shown, std::span<const HostTexture> over, u64 frame) = nullptr;
  // host.queue_pix_set_marker(kind, name), queue_pix_begin_event(kind, owner,
  // name), queue_pix_end_event(kind, owner): the title queue's marker and
  // events on the host queue of its kind, `owner` the title queue's number.
  void (*host_queue_pix_set_marker)(u32 kind, std::string_view name) = nullptr;
  pix::BeginOutcome (*host_queue_pix_begin_event)(u32 kind, u64 owner, std::string_view name) = nullptr;
  void (*host_queue_pix_end_event)(u32 kind, u64 owner) = nullptr;
  // host.queue_pix_drop_owner(kind, owner) of the host if one has been made
  // (host::initialized(host::host_cell()): a queue's end makes none).
  void (*host_queue_pix_drop_owner)(u32 kind, u64 owner) = nullptr;
  // --- list.rs ---
  bool (*list_cut)(This list) = nullptr;                               // list::cut_list
  bool (*list_has_borrowed_inputs)(std::span<const This> lists) = nullptr;
  Taken (*list_detach)(std::span<const This> lists) = nullptr;         // list::detach
  std::vector<Part> (*list_detach_parts)(std::span<const This> lists) = nullptr;  // list::detach_parts
  void (*list_tables_done)(std::span<const This> lists) = nullptr;     // list::tables_done
  void (*list_recycle)(Taken taken) = nullptr;                         // list::recycle(lists, &order)
  // --- resource.rs ---
  HostTexture (*resource_host_side)(This resource) = nullptr;  // resource::host_side's texture
  HostTexture (*resource_host_copy)(This resource) = nullptr;  // resource::host_copy
  // --- the rest ---
  void (*dlssfg_submitted)(std::span<const This> lists) = nullptr;  // dlssfg::submitted
  std::move_only_function<void()> (*dlssfg_take_submitted)(std::span<const This> lists) = nullptr;
  // framewaits::call: whether the call is timed; then `framewaits_called` when it returns.
  bool (*framewaits_call)(Call what) = nullptr;
  void (*framewaits_called)(Call what) = nullptr;
  void (*framewaits_signalled)(uptr fence, u64 value) = nullptr;  // framewaits::signalled
  // stall::doing(Doing::Idle, 0), from true to false.
  void (*stall_idle)(bool begins) = nullptr;
  u64 (*draw_drawn)() = nullptr;                         // draw::drawn
  void (*capture_frame_drew)(u64 frame, u64 drawn) = nullptr;  // capture::frame_drew
  u64 (*reflex_present_begin)() = nullptr;               // reflex::present_begin
  void (*reflex_present_end)(u64 frame) = nullptr;       // reflex::present_end
  void (*heapfeed_layer_wrote)(uptr at, usize len) = nullptr;  // heapfeed::layer_wrote
};
void set_queue_hooks(const QueueHooks& hooks) noexcept;
[[nodiscard]] QueueHooks queue_hooks() noexcept;

// Device method (slot 0x40).
Hresult create(This device, const Desc* desc, const Iid* iid, This* out);
// Device method CreateCommandQueueX (slot 0x180). The host picks engines
// itself, so the queue is created as on PC.
Hresult create_x(This device, const DescX* desc, const Iid* iid, This* out);

// Runs what waiting queues hold as far as their fences have been reached
// (`all`: all of it), each queue's in the order it was given. Called where a
// fence may have moved: after a signal and after a submission (a list's
// bottom-of-pipe write may be into a fence), never from inside one. `by`
// says who calls, for the count of waits to take the pass's lock.
//
// With perf_flags::opt_release_held (on by default) a pass that need not run
// (not `all`, and not a fence's or a present's) does not wait for a pass under
// way: it leaves word and comes back, and the pass under way looks again when
// it is done.
void release_held(bool all, Releaser by);

// For the frame-rate line: microseconds spent waiting to take the pass's
// lock since the last one, by Releaser, and zeroed.
[[nodiscard]] std::array<u64, 5> release_waited();

// What each waiting queue holds, for the stall report: its kind, what it
// stands at with the value there now, and what is behind that. Looks without
// waiting: a lock found held is said.
[[nodiscard]] std::vector<std::string> held_report();

// Ticks per second of GPU timestamps (Written::GpuTimestamp).
inline constexpr u64 kTimestampFrequency = 100'000'000;

// What a list's bottom-of-pipe write stores when the list has run.
struct Written {
  enum class Kind : u8 {
    Value,            // `value`
    GpuTimestamp,     // the GPU clock: kTimestampFrequency ticks per second since the process started
    SystemTimestamp,  // the CPU's performance counter
    Mapped,           // the qword at address `value` of a mapped host buffer the list keeps
    Answer,           // the answer of a title query at address `value` (query::landed)
    Own,              // into the layer's own memory, not the title's: `value`
    Add,              // into the layer's own memory: the qword there plus the one at address `value`
  };
  Kind kind = Kind::Value;
  u64 value = 0;

  // Stores the low `bytes` (4 or 8) of the value at `at`.
  void write(u8* at, usize bytes) const;
};

// Sets what runs after each present, on the presenting thread, once the
// host's Present has returned (the first one set stays).
void on_present(void (*hook)());
// Frames presented so far.
[[nodiscard]] u64 presented() noexcept;

// Installs the queues into the fences (fence::FenceHooks's
// queue_release_held), keeping the other hooks.
void install() noexcept;

// The plane of a present the others are laid over: the first in the HDR10
// colour space (12) that has a resource, else the first.
[[nodiscard]] usize base_plane(std::span<const Plane> planes) noexcept;

namespace detail {
// Tests: the watcher of memory values has looked this often.
[[nodiscard]] u64 watcher_looks() noexcept;
}  // namespace detail

}  // namespace larp::gpu::queue
