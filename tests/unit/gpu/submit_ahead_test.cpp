// The bounded FIFO used for opt-in asynchronous graphics submission, signals, and presents.
#include <atomic>
#include <future>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <windows.h>

#include "check.h"
#include "larp/gpu/dlssfg.h"
#include "larp/gpu/fence.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/submit_ahead.h"

using namespace larp;
namespace sa = larp::gpu::submit_ahead;

TEST(submit_ahead_split_wakeups_multiple_producers_and_drainers) {
  sa::detail::Line line(1);
  std::atomic<int> completed{0};
  std::vector<std::future<void>> tasks;
  for (int producer = 0; producer < 4; ++producer) {
    tasks.push_back(std::async(std::launch::async, [&] {
      for (int i = 0; i < 40; ++i) {
        line.push([&] { ++completed; });
        if (i % 5 == 0) line.drain();
      }
    }));
  }
  for (auto& t : tasks) t.get();
  line.drain();
  CHECK(completed == 160);
  CHECK(!line.busy());
}

TEST(submit_ahead_only_detaches_ordered_wait_free_graphics_batches) {
  CHECK(sa::detail::eligible(0, true, true, true, true));
  CHECK(!sa::detail::eligible(2, true, true, true, true));
  CHECK(!sa::detail::eligible(0, false, true, true, true));
  CHECK(!sa::detail::eligible(0, true, false, true, true));
  CHECK(!sa::detail::eligible(0, true, true, false, true));
  CHECK(!sa::detail::eligible(0, true, true, true, false));
}

TEST(submit_ahead_cut_eligible_checks_direct_empty_late_detachable_queues) {
  CHECK(sa::detail::cut_eligible(0, true, true, true, true, true));
  CHECK(!sa::detail::cut_eligible(2, true, true, true, true, true));
  CHECK(!sa::detail::cut_eligible(0, false, true, true, true, true));
  CHECK(!sa::detail::cut_eligible(0, true, false, true, true, true));
  CHECK(!sa::detail::cut_eligible(0, true, true, false, true, true));
  CHECK(!sa::detail::cut_eligible(0, true, true, true, false, true));
  CHECK(!sa::detail::cut_eligible(0, true, true, true, true, false));
}

TEST(submit_ahead_async_signal_only_accepts_direct_empty_late_queues) {
  CHECK(sa::detail::signal_eligible(0, true, true, true));
  CHECK(!sa::detail::signal_eligible(2, true, true, true));
  CHECK(!sa::detail::signal_eligible(0, false, true, true));
  CHECK(!sa::detail::signal_eligible(0, true, false, true));
  CHECK(!sa::detail::signal_eligible(0, true, true, false));
}

TEST(submit_ahead_full_fifo_rejects_signal_without_losing_earlier_work) {
  sa::detail::Line line(1);
  std::promise<void> started, release;
  auto gate = release.get_future();
  int ran = 0;
  line.push([&] {
    started.set_value();
    gate.wait();
    ran = 1;
  });
  started.get_future().wait();
  const bool accepted = line.try_push([&] { ran = ran * 10 + 2; });
  const bool overflow = line.try_push([&] { ran = 3; });
  release.set_value();
  line.drain();
  CHECK(accepted && !overflow && ran == 12);
}

TEST(submit_ahead_fifo_drains_all_work_queued_before_the_boundary) {
  sa::detail::Line line(3);
  std::mutex mutex;
  std::vector<int> ran;
  for (int i = 0; i < 32; ++i) {
    line.push([&mutex, &ran, i] {
      std::lock_guard lock(mutex);
      ran.push_back(i);
    });
  }
  line.drain();
  CHECK(!line.busy());
  CHECK(ran.size() == 32);
  for (int i = 0; i < static_cast<int>(ran.size()); ++i) CHECK(ran[static_cast<usize>(i)] == i);
}

TEST(submit_ahead_present_backpressure_waits_for_prior_present_only) {
  sa::detail::Line line(8);
  std::promise<void> p1_started, p1_release, post_started, post_release;
  auto p1_gate = p1_release.get_future();
  auto post_gate = post_release.get_future();
  std::atomic<int> order{0};
  int p1_done = 0, post_done = 0, p2_done = 0;

  line.push_present([&] {
    p1_started.set_value();
    p1_gate.wait();
    p1_done = ++order;
  });
  p1_started.get_future().wait();

  line.push([&] {
    post_started.set_value();
    post_gate.wait();
    post_done = ++order;
  });
  p1_release.set_value();
  post_started.get_future().wait();

  line.wait_present();
  CHECK(p1_done == 1 && post_done == 0);

  line.push_present([&] { p2_done = ++order; });
  post_release.set_value();
  CHECK(line.drain());
  CHECK(post_done == 2 && p2_done == 3);
}

TEST(submit_ahead_async_present_preserves_per_frame_dlssfg_inputs) {
  namespace fg = larp::gpu::dlssfg;
  fg::detail::reset_for_tests();
  fg::detail::InputState& s = fg::detail::inputs_state();

  auto make_inputs = [](u32 width, bool reset) {
    fg::Inputs in;
    in.render = {width, 720};
    in.reset = reset;
    return in;
  };
  const auto list_n = reinterpret_cast<larp::gpu::object::This>(uintptr_t{0x100});
  const auto list_n1 = reinterpret_cast<larp::gpu::object::This>(uintptr_t{0x200});

  // Record pending inputs for frame N, take deferred publisher, and publish on worker.
  {
    std::lock_guard lock(s.pending_lock);
    s.pending.emplace_back(reinterpret_cast<usize>(list_n), make_inputs(1280, true));
    s.pending_any.store(true, std::memory_order_release);
  }
  const larp::gpu::object::This arr_n[1] = {list_n};
  auto pub_n = fg::take_submitted_deferred(arr_n);
  CHECK(static_cast<bool>(pub_n));

  sa::detail::Line line(8);
  std::promise<void> present_n_started, present_n_release;
  auto present_n_gate = present_n_release.get_future();
  u32 seen_n_width = 0, seen_n1_width = 0;

  // Frame N batch publishes its inputs on the worker, then Frame N's Present stalls before consuming them.
  line.push([pub = std::move(pub_n)]() mutable { pub(); });
  line.push_present([&] {
    present_n_started.set_value();
    present_n_gate.wait();
    std::lock_guard lock(s.submitted_lock);
    if (s.submitted) {
      seen_n_width = s.submitted->render[0];
      s.submitted.reset();
    }
  });
  present_n_started.get_future().wait();

  // While Frame N's Present is stalled on the worker, Frame N+1 submits on the caller thread
  // and immediately resets/discards its recording list.
  {
    std::lock_guard lock(s.pending_lock);
    s.pending.emplace_back(reinterpret_cast<usize>(list_n1), make_inputs(1920, false));
    s.pending_any.store(true, std::memory_order_release);
  }
  const larp::gpu::object::This arr_n1[1] = {list_n1};
  auto pub_n1 = fg::take_submitted_deferred(arr_n1);
  CHECK(static_cast<bool>(pub_n1));
  fg::discard_recording(list_n1);

  line.push([pub = std::move(pub_n1)]() mutable { pub(); });
  line.push_present([&] {
    std::lock_guard lock(s.submitted_lock);
    if (s.submitted) {
      seen_n1_width = s.submitted->render[0];
      s.submitted.reset();
    }
  });

  // Release Frame N's Present and drain: Frame N must still see 1280, and Frame N+1 must see 1920.
  present_n_release.set_value();
  CHECK(line.drain());
  CHECK(seen_n_width == 1280);
  CHECK(seen_n1_width == 1920);
  fg::detail::reset_for_tests();
}

TEST(submit_ahead_worker_reports_throwing_signal_without_deadlocking_drain) {
  sa::detail::Line line(4);
  std::atomic<int> after_ran{0};
  const bool pushed = line.try_push([] { throw std::runtime_error("signal failure"); });
  CHECK(pushed);
  line.push([&] { after_ran.store(1, std::memory_order_release); });

  const bool ok = line.drain();
  CHECK(!ok);
  CHECK(line.failed_count() == 1);
  CHECK(after_ran.load(std::memory_order_acquire) == 1);

  std::exception_ptr err = line.take_error();
  CHECK(static_cast<bool>(err));
  std::string message;
  try {
    std::rethrow_exception(err);
  } catch (const std::runtime_error& e) {
    message = e.what();
  }
  CHECK(message == "signal failure");
  CHECK(!line.take_error());
}

TEST(submit_ahead_borrowed_inputs_disqualify_async_execution) {
  CHECK(sa::detail::eligible(0, true, true, true, true, true));
  CHECK(!sa::detail::eligible(0, true, true, true, true, false));
  CHECK(sa::detail::cut_eligible(0, true, true, true, true, true, true));
  CHECK(!sa::detail::cut_eligible(0, true, true, true, true, true, false));

  larp::gpu::list::HostList list;
  CHECK(!list.has_borrowed_inputs());
  list.defer_host([] {});
  CHECK(!list.has_borrowed_inputs());
  u32 src = 38001;
  u32 dst = 0;
  list.defer_fill(reinterpret_cast<u8*>(&dst), reinterpret_cast<const u8*>(&src), sizeof(src),
                  larp::gpu::list::StepFrom::FillRoot);
  CHECK(list.has_borrowed_inputs());
}

TEST(submit_ahead_fence_fail_unblocks_null_and_event_waiters) {
  namespace f = larp::gpu::fence;
  namespace o = larp::gpu::object;
  o::This raw = nullptr;
  CHECK(f::create(nullptr, 0, 0, &f::kFenceIids[0], &raw) == o::kOk);
  CHECK(raw != nullptr);

  // Register an event waiter before failure.
  HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
  CHECK(ev != nullptr);
  using SetEventFn = o::Hresult (*)(o::This, u64, HANDLE);
  auto set_event_fn = reinterpret_cast<SetEventFn>(raw->functions[9]);
  CHECK(set_event_fn(raw, 5, ev) == o::kOk);
  CHECK(WaitForSingleObject(ev, 0) == WAIT_TIMEOUT);

  // Start a blocking null-event waiter on another thread.
  std::atomic<o::Hresult> wait_hr{o::kOk};
  std::thread waiter([&] {
    wait_hr.store(f::detail::wait_null_event_with(raw, 5, [](void*) {}, nullptr), std::memory_order_release);
  });
  while (f::detail::blocked(raw) == 0) std::this_thread::yield();

  // Failing the fence must unblock both waiters with E_FAIL.
  f::fail(raw);
  waiter.join();
  CHECK(wait_hr.load(std::memory_order_acquire) == static_cast<o::Hresult>(E_FAIL));
  CHECK(WaitForSingleObject(ev, 1000) == WAIT_OBJECT_0);

  // Subsequent waits for an unreached value also return E_FAIL immediately.
  HANDLE ev2 = CreateEventW(nullptr, TRUE, FALSE, nullptr);
  CHECK(set_event_fn(raw, 5, ev2) == static_cast<o::Hresult>(E_FAIL));
  CHECK(f::detail::wait_null_event_with(raw, 5, [](void*) {}, nullptr) == static_cast<o::Hresult>(E_FAIL));

  CloseHandle(ev);
  CloseHandle(ev2);
  (void)o::release(raw);
}
