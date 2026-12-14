#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>

#include "larp/core/base.h"

namespace larp::gpu::submit_ahead {

// Opt-in asynchronous graphics submission (LARP_SUBMIT_AHEAD=1) and
// asynchronous graphics Signal (LARP_ASYNC_SIGNAL=1). The caller also checks
// that the current host supports late submissions.
[[nodiscard]] bool enabled() noexcept;
[[nodiscard]] bool async_signal_enabled() noexcept;
[[nodiscard]] bool ready() noexcept;
[[nodiscard]] bool failed() noexcept;
[[nodiscard]] u64 take_count() noexcept;
[[nodiscard]] u64 take_signal_count() noexcept;
bool drain() noexcept;
void push(std::move_only_function<void()> work);
void push_present(std::move_only_function<void()> work);
void wait_present() noexcept;
[[nodiscard]] bool try_push_signal(std::move_only_function<void()> work);

namespace detail {

[[nodiscard]] constexpr bool eligible(u32 queue_kind, bool queue_empty, bool wait_free, bool can_detach,
                                      bool can_submit_late, bool no_borrowed_inputs = true) noexcept {
  return queue_kind == 0 && queue_empty && wait_free && can_detach && can_submit_late && no_borrowed_inputs;
}

[[nodiscard]] constexpr bool cut_eligible(u32 queue_kind, bool queue_empty, bool can_cut, bool can_detach,
                                          bool can_detach_parts, bool can_submit_late,
                                          bool no_borrowed_inputs = true) noexcept {
  return queue_kind == 0 && queue_empty && can_cut && can_detach && can_detach_parts && can_submit_late &&
         no_borrowed_inputs;
}

[[nodiscard]] constexpr bool signal_eligible(u32 queue_kind, bool queue_empty, bool late,
                                              bool worker_ready) noexcept {
  return queue_kind == 0 && queue_empty && late && worker_ready;
}

// Bounded, single-worker FIFO. Production leaks one for process lifetime so
// the worker can never race static destruction during shutdown.
class Line {
 public:
  explicit Line(usize capacity = 64);
  Line(const Line&) = delete;
  Line& operator=(const Line&) = delete;
  ~Line();
  [[nodiscard]] bool busy();
  void push(std::move_only_function<void()> work);
  void push_present(std::move_only_function<void()> work);
  void wait_present();
  [[nodiscard]] bool try_push(std::move_only_function<void()> work);
  // Waits for all work queued before the call. Returns false if any queued
  // work item threw an exception (retrievable via take_error()).
  bool drain();
  [[nodiscard]] u64 failed_count() const noexcept;
  [[nodiscard]] std::exception_ptr take_error();

 private:
  void run();
  const usize capacity_;
  std::mutex mutex_;
  std::condition_variable given_, ran_, space_;
  usize producers_waiting_ = 0;
  std::deque<std::move_only_function<void()>> queue_;
  u64 pushed_ = 0, done_ = 0, present_target_ = 0;
  std::atomic<u64> pushed_atomic_{0}, done_atomic_{0}, present_target_atomic_{0};
  std::atomic<u64> failed_count_{0};
  std::exception_ptr error_;
  u32 drain_waiters_ = 0;
  bool stopping_ = false;
  std::thread worker_;
};

}  // namespace detail
}  // namespace larp::gpu::submit_ahead
