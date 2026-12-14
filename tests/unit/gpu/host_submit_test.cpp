// host.rs's Host::submit (gpu/host_submit.h), on stand-in calls: a submission sent ahead comes back with the
// submission lock held, each write counted from its list's group, closed ranges gathered per pair of copies; one
// waited for is counted finished, its read-backs land before its writes, and what it retired is buried with the lock
// let go; one that could not be sent fails and lets the lock go; fill_submit_hooks sets only ExecuteCalls::submit.
// Every table is put back.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "larp/gpu/host_submit.h"
#include "larp/gpu/async_route.h"

#include <cstdlib>
#include <format>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/host_order.h"
#include "larp/gpu/host_retire.h"

using namespace larp;
namespace gp = larp::gpu;
namespace ho = larp::gpu::host;
namespace sh = larp::gpu::shadow;

namespace {

using HostList = gp::list::HostList;
using Runs = ho::SubmitCalls::Runs;

std::string g_log;
ho::Host* g_host = nullptr;
bool g_bad = false;
void note(const std::string& s) {
  g_log += s;
  g_log += '\n';
}
usize id(const void* p) { return reinterpret_cast<usize>(p); }
sh::ShadowRef copy_at(usize v) { return sh::ShadowRef(std::shared_ptr<void>(), reinterpret_cast<sh::Shadow*>(v)); }

struct Saved {
  ho::SubmitCalls calls = ho::submit_calls();
  ho::ExecuteCalls execute = ho::execute_calls();
  u64 finished = ho::retirement().finished.load();
  ~Saved() {
    ho::set_submit_calls(calls);
    ho::set_execute_calls(execute);
    ho::retirement().finished.store(finished);
  }
};

// Every entry answers with nothing to do; the ones the tests look at note themselves.
void stand_tables() {
  ho::SubmitCalls k;
  k.sweep = [](ho::Host&, bool) {};
  k.settle = [](ho::Host&, std::array<u64, 2>&, usize why) { note(std::format("settle {}", why)); };
  k.title_ordered = [](ho::Host&, usize, std::array<u64, 2>) { return u64{0}; };
  k.graphics_lists = [](ho::Host&, const ho::Touch&, u64) {};
  k.compute_lists = [](ho::Host&, const ho::Touch&, u64, u64, bool) {};
  k.compute_lists_no_flights = [](ho::Host&, u64, bool) {};
  k.behind_fetch = [](ho::Host&) {};
  k.working = [](bool) { return false; };
  k.stood = [](u64) {};
  k.submitting = [](u64, usize) {};
  k.bury = [](u64) {
    const bool free = g_host->submitted.lock.try_lock();
    if (free) g_host->submitted.lock.unlock();
    note(std::format("bury, lock free {}", free ? 1 : 0));
  };
  k.plan_card_order = [](Runs) {};
  k.recheck_plan = [] { return false; };
  k.late_blocked = [](Runs) { return std::optional<usize>(); };
  k.blocked_by = [](std::span<const std::pair<usize, usize>>, std::span<const std::tuple<usize, usize, usize>>,
                    Runs) { return std::optional<usize>(); };
  k.stale_under_flights = [](Runs) { return false; };
  k.flying = [] { return false; };
  k.relay_wait = [](usize, const std::function<bool(const ho::Line&)>&) {};
  k.late = [] { return false; };
  k.order = [](ho::Host&, usize, u64, usize) { return false; };
  k.sends_signal = [](ho::Host&, std::array<u64, 2>&, bool) {};
  k.has_flights = [](ho::Host&, usize, u64) { return false; };
  k.one_queue = [] { return false; };
  k.send_groups = [](ho::Host&, std::array<u64, 2>&, usize, std::span<ID3D12CommandList* const> lists,
                     std::span<const usize> ends, bool) -> std::expected<std::pair<std::vector<u64>, u64>, ho::WinError> {
    note(std::format("groups {} of {}", ends.size(), lists.size()));
    std::vector<u64> marks;
    for (usize i = 0; i < ends.size(); ++i) marks.push_back(20 + i);
    return std::pair{std::move(marks), u64{30}};
  };
  k.send_lists = [](ho::Host&, std::array<u64, 2>&, usize,
                    std::span<ID3D12CommandList* const> lists, bool) -> std::expected<u64, ho::WinError> {
    note(std::format("lists {}", lists.size()));
    if (g_bad) return std::unexpected(ho::error_from_hresult(static_cast<i32>(0x8007'0057)));
    return u64{5};
  };
  k.object_send = k.texture_send = k.pieces_send = k.small_send = k.small_and_heap_send = [](ho::Host&, u64) {};
  k.signal_copies = [](ho::Host&) {};
  k.behind_copies = k.card_sent = [](ho::Host&, usize) {};
  k.sync_list = [](ho::Host&, u64) -> ID3D12CommandList* { return nullptr; };
  k.card_results_low = [] { return false; };
  k.card_before = [](ho::Host&, std::span<const ho::Declared>, bool) { return std::optional<ho::CardPlan>(); };
  k.card_done = [](ho::CardPlan) {};
  k.card_back = [](ho::Host&, const ho::CardPlan&, std::array<u64, 2>&) {};
  k.declared_writes = [](Runs) { return std::vector<ho::Declared>(); };
  k.hand_back = [](std::span<const ho::Declared>) { note("hand_back"); };
  k.read_backs = [](const HostList& l) { note(std::format("read_backs {}", id(&l))); };
  k.touch_of = [](Runs, const ho::CardPlan*, const gp::list::PreludeNotes&, u64) { return ho::Touch{}; };
  k.removal_data = [](const ho::Host&, Runs) { return std::string(); };
  k.log_messages = [](const ho::Host&) {};
  k.last_notes = [](Runs) { return std::string(); };
  k.list_of = [](const HostList& l) { return reinterpret_cast<ID3D12CommandList*>(id(&l) + 100); };
  k.repeat = [](const HostList&) { return gp::list::Repeat{}; };
  k.is_title = [](const HostList&) { return true; };
  k.released = [](const HostList& l) { return id(&l) == 3; };
  k.skippable = [](const HostList&) { return false; };
  k.ends_at_write = [](const HostList& l) { return id(&l) == 1; };
  k.layouts_submitted = [](const HostList&) {};
  k.take_hudless = [](const HostList&) { return u64{0}; };
  k.run_deferred = [](const HostList&, ho::Batch&) { return true; };
  k.flush = [](ho::Batch&) {};
  k.prelude = [](const HostList&, gp::list::PreludeNotes&) -> ID3D12CommandList* { return nullptr; };
  k.refreshes = [](const HostList&, const std::function<void(const sh::Shadow&, usize, usize)>&) {};
  k.backs = [](const HostList& l) {
    ho::Back b;
    b.dst = id(&l) * 0x1000;
    b.rows = {16, 3, 64};
    return std::vector<ho::Back>{b};
  };
  k.writes = [](const HostList& l) {
    ho::DeferredWrite w;
    w.dst = id(&l);
    w.bytes = 8;
    return std::vector<ho::DeferredWrite>{w};
  };
  k.card_closed = [](const HostList&) {
    std::vector<std::tuple<sh::ShadowRef, usize, usize, sh::ShadowRef>> out;
    out.emplace_back(copy_at(1), 0x100, 0x20, copy_at(2));
    return out;
  };
  k.take_open_uses = [](const HostList&) { return std::vector<gp::bufobj::ObjectRef>(); };
  k.pipelines = [](const HostList&) { return std::set<std::string, std::less<>>(); };
  k.unwatched = [](const sh::Shadow&) { return false; };
  k.preparing = k.relay_fetched = k.heapfeed_send = k.hudless_submitted = k.sent_at_submission = [](u64) {};
  k.take_snapshots = k.ask_once_end = k.make_waiting = k.slotfree_send = k.sparse_send = k.layers_unread = k.skipped =
      [] {};
  k.object_written = [](const gp::bufobj::ObjectRef&) { return gp::bufobj::Closed::BeforeUse; };
  k.owned_sends_waiting = k.heapfeed_queued = k.pix_capturing = k.opt_skip_untouched_lists = k.opt_copy_batch =
      [] { return false; };
  k.ask_once = [](std::span<const std::pair<usize, usize>>) {};
  k.layers_before = [](usize, usize) {};
  k.discard = [](const HostList&) {};
  k.layers_sent = [](usize, usize) { return std::vector<gp::cardzones::Layer>(); };
  k.sent_at = [] { return gp::cardzones::Sending{}; };
  k.copyback_behind = [](Runs, u64, std::vector<usize>&) -> ID3D12CommandList* { return nullptr; };
  k.in_class = [](const gp::bufobj::Object&) { return false; };
  k.lock_event = [](const gp::bufobj::Object&) {};
  k.write = [](const gp::queue::Written&, usize at, usize bytes) { note(std::format("write {} {}", at, bytes)); };
  k.set_event = [](ho::Host&, u64 value) -> std::expected<void, ho::WinError> {
    note(std::format("event {}", value));
    return {};
  };
  k.wait_event = [](ho::Host&) -> std::expected<u64, ho::WinError> {
    note("wait");
    return u64{5};
  };
  k.removed = [](ho::Host&) { return false; };
  k.now_us = [] { return u64{0}; };
  k.say = [](bool, std::string_view) {};
  // (It returns: submit comes back with none.)
  k.fail = [](std::string what) { note("fail " + what.substr(0, 24)); };
  ho::set_submit_calls(k);
}

std::vector<const HostList*> lists(usize n) {
  std::vector<const HostList*> out;
  for (usize i = 1; i <= n; ++i) out.push_back(reinterpret_cast<const HostList*>(i));
  return out;
}

bool lock_free(ho::Host& host) {
  const bool free = host.submitted.lock.try_lock();
  if (free) host.submitted.lock.unlock();
  return free;
}

// Exercise the real group and fence code. Only the calls to D3D12 are stand-ins here.
struct CompareSetup {
  Saved saved;
  ho::OrderCalls order = ho::order_calls();
  ho::PlanCalls plan = ho::plan_calls();
  explicit CompareSetup(ho::Host& host) {
    stand_tables();
    g_host = &host;
    g_log.clear();
    auto o = order;
    o.sending = [](usize) {};
    o.execute = [](void*, std::span<ID3D12CommandList* const> batch) {
      std::string text = "execute";
      for (const auto* list : batch) text += std::format(" {}", id(list));
      note(text);
    };
    o.signal = [](void*, void*, u64 value) -> std::expected<void, ho::WinError> {
      note(std::format("signal {}", value));
      return {};
    };
    ho::set_order_calls(o);
    auto p = plan;
    p.release = [](void* list) { note(std::format("release {}", id(list))); };
    ho::set_plan_calls(p);
    auto k = ho::submit_calls();
    k.send_groups = &ho::send_groups;
    k.send_lists = &ho::send_lists;
    k.card_before = [](ho::Host&, std::span<const ho::Declared>, bool) {
      std::optional<ho::CardPlan> card(std::in_place);
      card->check = ho::Held<ID3D12CommandList>(reinterpret_cast<ID3D12CommandList*>(usize{900}));
      return card;
    };
    k.card_back = [](ho::Host&, const ho::CardPlan&, std::array<u64, 2>&) { note("card_back"); };
    k.card_done = [](ho::CardPlan) { note("card_done"); };
    ho::set_submit_calls(k);
  }
  ~CompareSetup() {
    ho::set_plan_calls(plan);
    ho::set_order_calls(order);
    g_host = nullptr;
  }
};

}  // namespace

TEST(gpu_host_submit_compare_after_writes) {
  ho::Host host;
  const CompareSetup setup(host);
  auto k = ho::submit_calls();
  k.copyback_behind = [](Runs, u64, std::vector<usize>&) { return reinterpret_cast<ID3D12CommandList*>(usize{103}); };
  ho::set_submit_calls(k);
  {
    const auto sent = ho::submit(host, lists(2), true, false, 1, {});
    REQUIRE(sent.has_value());
    CHECK(g_log == "execute 101\nsignal 1\nexecute 102 103\nexecute 900\nsignal 2\n");
    const auto& s = sent->second;
    CHECK(s.queue == 1 && s.fence == 2 && s.card && id(s.card->check.get()) == 900);
    CHECK(s.writes.size() == 2 && s.writes[0].fence == 1 && s.writes[1].fence == 2);
  }
  CHECK(g_log.ends_with("signal 2\nrelease 900\n"));
}

TEST(gpu_host_submit_compare_existing_boundary) {
  ho::Host host;
  const CompareSetup setup(host);
  const auto runs = lists(1);
  // The first list already ends at a write. A second cut here would execute an empty batch.
  CHECK(ho::submit(host, runs, true, false, 0, {}).has_value());
  CHECK(g_log == "execute 101\nsignal 1\nexecute 900\nsignal 2\nrelease 900\n");
  auto k = ho::submit_calls();
  k.ends_at_write = [](const HostList&) { return false; };
  k.released = [](const HostList&) { return true; };
  ho::set_submit_calls(k);
  g_log.clear();
  CHECK(ho::submit(host, runs, true, false, 0, {}).has_value());
  CHECK(g_log == "execute 900\nsignal 3\nrelease 900\n");
  // A card plan without a compare still sends the whole group in one call.
  k.released = [](const HostList&) { return false; };
  k.card_before = [](ho::Host&, std::span<const ho::Declared>, bool) { return std::optional<ho::CardPlan>(std::in_place); };
  ho::set_submit_calls(k);
  g_log.clear();
  CHECK(ho::submit(host, lists(2), true, false, 0, {}).has_value());
  CHECK(g_log == "execute 101 102\nsignal 4\n");
}

TEST(gpu_host_submit_compare_waited_for) {
  ho::Host host;
  const CompareSetup setup(host);
  CHECK(!ho::submit(host, lists(2), false, false, 0, {}).has_value());
  CHECK(g_log ==
        "settle 2\nexecute 101 102\nexecute 900\nsignal 1\nevent 1\nwait\ncard_back\nhand_back\ncard_done\nrelease 900\n"
        "read_backs 1\nwrite 1 8\nread_backs 2\nwrite 2 8\nbury, lock free 1\n");
  CHECK(ho::finished() == ho::started() && lock_free(host));
}

TEST(gpu_host_submit_sent_ahead) {
  const Saved saved;
  stand_tables();
  ho::Host host;
  g_host = &host;
  g_log.clear();
  const std::vector<const HostList*> runs = lists(3);
  {
    ho::Submitted got = ho::submit(host, runs, true, false, 0, {});
    // The first list ends a group; the third was given back and does not run.
    CHECK(g_log == "groups 1 of 2\n");
    CHECK(got.has_value());
    CHECK(got->first.owns_lock());
    const ho::Sent& s = got->second;
    CHECK(s.queue == 0 && s.fence == 30 && s.touch.has_value() && !s.card.has_value());
    CHECK(s.writes.size() == 3 && s.writes[0].fence == 20 && s.writes[1].fence == 30 && s.writes[2].fence == 30);
    // The same range of the same two copies, from three lists: once.
    CHECK(s.closed.size() == 1 && s.closed[0].ranges.size() == 1);
    CHECK(s.closed[0].ranges[0] == sh::Range(0x100, 0x120));
    CHECK(s.backs.size() == 3 && s.backs[0] == sh::Range(0x1000, 0x1000 + 2 * 64 + 16));
  }
  CHECK(lock_free(host));
  g_host = nullptr;
}

TEST(gpu_host_submit_scratch_reset_between_groups) {
  const Saved saved;
  stand_tables();
  ho::Host host;
  g_host = &host;
  auto k = ho::submit_calls();
  static bool split = false;
  k.ends_at_write = [](const HostList& l) { return split && id(&l) == 1; };
  ho::set_submit_calls(k);
  for (usize n : {3u, 1u, 2u, 1u, 3u}) {
    g_log.clear();
    split = n > 1;
    const auto runs = lists(n);
    auto got = ho::submit(host, runs, true, false, 0, {});
    REQUIRE(got.has_value());
    const auto& sent = got->second;
    CHECK(g_log == (split ? "groups 1 of 2\n" : "groups 0 of 1\n"));
    CHECK(sent.writes.size() == n);
    for (usize i = 0; i < sent.writes.size(); ++i) {
      CHECK(sent.writes[i].fence == (split && i == 0 ? 20u : 30u));
    }
  }
  g_host = nullptr;
}

TEST(gpu_host_submit_single_queue_preserves_fences) {
  const Saved saved;
  stand_tables();
  ho::Host host;
  g_host = &host;
  auto k = ho::submit_calls();
  if (std::getenv("LARP_TEST_SHARED_ROUTE")) {
    k.one_queue = ho::real_submit_calls().one_queue;
    REQUIRE(k.one_queue && k.one_queue());
  } else {
    k.one_queue = [] { return true; };
  }
  k.order = [](ho::Host&, usize, u64, usize) { note("order"); return false; };
  k.has_flights = [](ho::Host&, usize, u64) { note("flights"); return false; };
  k.behind_copies = [](ho::Host&, usize) { note("copies"); };
  ho::set_submit_calls(k);
  const auto runs = lists(3);
  for (int mode : {0, 1, 2}) {
    g_log.clear();
    host.submitted.value[1] = mode == 1 ? 7 : 0;
    auto got = ho::submit(host, runs, true, false, 0, {0, mode == 2 ? 7u : 0u});
    REQUIRE(got.has_value());
    const auto& s = got->second;
    CHECK(s.touch.has_value() == (mode != 0));
    CHECK(s.queue == 0 && s.fence == 30);
    CHECK(s.writes.size() == 3 && s.writes[0].fence == 20 && s.writes[1].fence == 30 && s.writes[2].fence == 30);
    CHECK(g_log == (mode == 0 ? "copies\ngroups 1 of 2\n" : "order\nflights\ncopies\ngroups 1 of 2\n"));
  }
  g_host = nullptr;
}

TEST(gpu_host_submit_waited_for) {
  const Saved saved;
  stand_tables();
  ho::Host host;
  g_host = &host;
  g_log.clear();
  const std::vector<const HostList*> runs = lists(2);
  ho::retirement().finished.store(0);
  CHECK(!ho::submit(host, runs, false, false, 1, {}).has_value());
  CHECK(g_log ==
        "settle 2\nlists 2\nevent 5\nwait\nhand_back\nread_backs 1\nwrite 1 8\nread_backs 2\nwrite 2 8\n"
        "bury, lock free 1\n");
  CHECK(ho::retirement().finished.load() == ho::retirement().started.load());
  g_host = nullptr;
}

TEST(gpu_host_submit_uncertain_wait_never_publishes_completion) {
  const Saved saved;
  stand_tables();
  ho::Host host;
  g_host = &host;
  const auto runs = lists(1);
  const auto base = ho::submit_calls();
  const u64 before = ho::started();
  ho::retirement().finished.store(before);
  auto check_failure = [&](ho::SubmitCalls k, const char* expected) {
    k.fail = [](std::string what) {
      if (what.starts_with("waiting for graphics fence 5 failed")) note("wait failed");
      else if (what.starts_with("graphics fence event woke at 4")) note("early");
      else if (what.starts_with("host GPU device removed")) note("removed");
      else note("unexpected failure");
    };
    k.removal_data = [](const ho::Host&, Runs) {
      note("removal data");
      return std::string{};
    };
    ho::set_submit_calls(k);
    g_log.clear();
    CHECK(!ho::submit(host, runs, false, false, 0, {}).has_value());
    CHECK(g_log == std::string("settle 2\nlists 1\nevent 5\nwait\n") + expected);
    CHECK(ho::finished() == before && lock_free(host));
  };
  auto k = base;
  k.wait_event = [](ho::Host&) -> std::expected<u64, ho::WinError> {
    note("wait");
    return std::unexpected(ho::error_from_hresult(-1));
  };
  check_failure(k, "wait failed\n");
  k.wait_event = [](ho::Host&) -> std::expected<u64, ho::WinError> {
    note("wait");
    return u64{4};
  };
  check_failure(k, "early\n");
  k.wait_event = [](ho::Host&) -> std::expected<u64, ho::WinError> {
    note("wait");
    return ~u64{0};
  };
  check_failure(k, "removal data\nremoved\n");
  k = base;
  k.removed = [](ho::Host&) { return true; };
  check_failure(k, "removal data\nremoved\n");
  ho::retirement().started.store(before);
  g_host = nullptr;
}

TEST(gpu_host_submit_not_sent) {
  const Saved saved;
  stand_tables();
  ho::Host host;
  g_host = &host;
  g_log.clear();
  g_bad = true;
  const std::vector<const HostList*> runs = lists(1);
  CHECK(!ho::submit(host, runs, false, false, 0, {}).has_value());
  g_bad = false;
  CHECK(g_log == "settle 2\nlists 1\nfail a synchronous submission\n");
  CHECK(lock_free(host));
  g_host = nullptr;
}

TEST(gpu_host_submit_fill_hooks) {
  const Saved saved;
  const auto order = ho::execute_calls().order;
  ho::fill_submit_hooks();
  CHECK(ho::execute_calls().submit == &ho::submit);
  CHECK(ho::execute_calls().order == order);
}

TEST(gpu_host_submit_compute_groups) {
  // Exhaust all placements of inserted DIRECT lists and all cuts for six
  // lists. Test both explicit nulls and omitted trailing mirrors.
  constexpr usize n = 6;
  for (usize mask = 0; mask < (1u << n); ++mask) {
    for (usize cuts = 0; cuts < (1u << (n - 1)); ++cuts) {
      std::vector<ID3D12CommandList*> originals, mirrors;
      std::vector<usize> ends{0};
      for (usize i = 0; i < n; ++i) {
        originals.push_back(reinterpret_cast<ID3D12CommandList*>(1 + i));
        mirrors.push_back((mask >> i) & 1 ? reinterpret_cast<ID3D12CommandList*>(11 + i) : nullptr);
        if ((cuts >> i) & 1) {
          ends.push_back(i + 1);
          ends.push_back(i + 1);
        }
      }
      auto full = originals;
      gp::async_lane::select_groups(full, mirrors, ends);
      while (!mirrors.empty() && !mirrors.back()) mirrors.pop_back();
      auto trimmed = originals;
      gp::async_lane::select_groups(trimmed, mirrors, ends);
      CHECK(full == trimmed);
      for (usize i = 0; i < n; ++i) {
        usize lo = i, hi = i;
        while (lo && !((cuts >> (lo - 1)) & 1)) --lo;
        while (hi + 1 < n && !((cuts >> hi) & 1)) ++hi;
        const usize group = ((usize{2} << hi) - (usize{1} << lo));
        CHECK(id(full[i]) == ((mask & group) == group ? 11 : 1) + i);
      }
    }
  }
}

TEST(gpu_host_submit_early_heap_send_opt_in_and_late_replacement) {
  const Saved saved;
  stand_tables();
  ho::Host host;
  g_host = &host;

  // 1. Default off: no early heapfeed_send before run_deferred.
  {
    auto k = ho::submit_calls();
    k.opt_early_heap_send = [] { return false; };
    k.opt_copy_batch = [] { return false; };
    k.heapfeed_queued = [] { return true; };
    k.heapfeed_send = [](u64) { g_log += "heapfeed\n"; };
    k.run_deferred = [](const HostList&, ho::Batch&) {
      g_log += "run_deferred\n";
      return false;
    };
    ho::set_submit_calls(k);
    g_log.clear();
    auto got = ho::submit(host, lists(1), true, false, 0, {});
    REQUIRE(got.has_value());
    const usize deferred = g_log.find("run_deferred\n");
    const usize heap = g_log.find("heapfeed\n");
    CHECK(deferred != std::string::npos && heap != std::string::npos);
    CHECK(deferred < heap);
  }

  // 2. Opt-in on + no second upload: early pass sends only ready heap uploads
  //    before run_deferred/texture_send (never owned/pieces), drains the queue,
  //    and the final pass does not upload the same heap batch a second time.
  {
    static bool heap_ready = false;
    static int heap_sends = 0;
    heap_ready = true;
    heap_sends = 0;
    auto k = ho::submit_calls();
    k.opt_early_heap_send = [] { return true; };
    k.opt_copy_batch = [] { return false; };
    k.owned_sends_waiting = [] { return true; };
    k.heapfeed_queued = [] { return heap_ready; };
    k.heapfeed_send = [](u64) {
      heap_ready = false;
      ++heap_sends;
      g_log += "heapfeed\n";
    };
    k.pieces_send = [](ho::Host&, u64) { g_log += "pieces\n"; };
    k.small_send = [](ho::Host&, u64) { g_log += "small\n"; };
    k.signal_copies = [](ho::Host&) { g_log += "signal_copies\n"; };
    k.run_deferred = [](const HostList&, ho::Batch&) {
      g_log += "run_deferred\n";
      return false;
    };
    k.texture_send = [](ho::Host&, u64) { g_log += "texture_send\n"; };
    ho::set_submit_calls(k);
    g_log.clear();
    auto got = ho::submit(host, lists(1), true, false, 0, {});
    REQUIRE(got.has_value());
    CHECK(heap_sends == 1);
    const usize heap = g_log.find("heapfeed\n");
    const usize sig = g_log.find("signal_copies\n");
    const usize deferred = g_log.find("run_deferred\n");
    const usize tex = g_log.find("texture_send\n");
    const usize pieces = g_log.find("pieces\n");
    const usize small = g_log.find("small\n");
    CHECK(heap < sig && sig < deferred && deferred < pieces && pieces < tex && tex < small);
  }

  // 3. Late replacement: an owned buffer write / replacement produced during
  //    preparation is still flushed by the final small_and_heap_send pass.
  {
    static bool heap_ready = false;
    static bool late_owned_write = false;
    heap_ready = true;
    late_owned_write = false;
    auto k = ho::submit_calls();
    k.opt_early_heap_send = [] { return true; };
    k.opt_copy_batch = [] { return true; };
    k.heapfeed_queued = [] { return heap_ready; };
    k.heapfeed_send = [](u64) {
      heap_ready = false;
      g_log += "early_heap\n";
    };
    k.signal_copies = [](ho::Host&) { g_log += "signal_copies\n"; };
    k.run_deferred = [](const HostList&, ho::Batch&) {
      late_owned_write = true;
      g_log += "late_replace\n";
      return true;
    };
    k.small_and_heap_send = [](ho::Host&, u64) {
      CHECK(late_owned_write);
      CHECK(!heap_ready);
      g_log += "final_flush\n";
    };
    ho::set_submit_calls(k);
    g_log.clear();
    auto got = ho::submit(host, lists(1), true, false, 0, {});
    REQUIRE(got.has_value());
    const usize early = g_log.find("early_heap\n");
    const usize late = g_log.find("late_replace\n");
    const usize final_flush = g_log.find("final_flush\n");
    CHECK(early != std::string::npos && late != std::string::npos && final_flush != std::string::npos);
    CHECK(early < late && late < final_flush);
  }
  g_host = nullptr;
}
