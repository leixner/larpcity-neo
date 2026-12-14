#include "larp/gpu/submit_ahead.h"

#include <windows.h>

#include <atomic>
#include <exception>
#include <format>
#include <string_view>
#include <system_error>

#include "larp/core/log.h"
#include "larp/gpu/queue.h"

namespace larp::gpu::submit_ahead {
namespace {

bool opted_in() noexcept {
  static const bool asked = [] {
    char value[8]{};
    const DWORD n = GetEnvironmentVariableA("LARP_SUBMIT_AHEAD", value, sizeof value);
    if (n == 0 || n >= sizeof value) return false;
    return std::string_view(value, n) == "1" || std::string_view(value, n) == "on" ||
           std::string_view(value, n) == "true";
  }();
  return asked;
}

bool async_signal_opted_in() noexcept {
  static const bool asked = [] {
    char value[8]{};
    const DWORD n = GetEnvironmentVariableA("LARP_ASYNC_SIGNAL", value, sizeof value);
    if (n == 0 || n >= sizeof value) return false;
    return std::string_view(value, n) == "1" || std::string_view(value, n) == "on" ||
           std::string_view(value, n) == "true";
  }();
  return asked;
}

std::atomic<detail::Line*> g_line{nullptr};
std::atomic<u64> g_count{0};
std::atomic<u64> g_signal_count{0};

}  // namespace

bool enabled() noexcept { return opted_in(); }
bool async_signal_enabled() noexcept { return opted_in() && async_signal_opted_in(); }

bool ready() noexcept {
  static auto* const worker = []() noexcept -> detail::Line* {
    try {
      auto* result = new detail::Line;
      g_line.store(result, std::memory_order_release);
      log_text(Level::Info, "larp_gpu::submit_ahead", "async graphics submission enabled (LARP_SUBMIT_AHEAD)");
      return result;
    } catch (const std::system_error&) {
      log_text(Level::Warn, "larp_gpu::submit_ahead", "no worker thread, using synchronous submission");
      return nullptr;
    }
  }();
  return worker != nullptr && worker->failed_count() == 0;
}

bool failed() noexcept {
  detail::Line* const current = g_line.load(std::memory_order_acquire);
  return current != nullptr && current->failed_count() != 0;
}

bool drain() noexcept {
  if (detail::Line* const current = g_line.load(std::memory_order_acquire)) return current->drain();
  return true;
}

void push(std::move_only_function<void()> work) {
  g_line.load(std::memory_order_acquire)->push(std::move(work));
  g_count.fetch_add(1, std::memory_order_relaxed);
}

void push_present(std::move_only_function<void()> work) {
  g_line.load(std::memory_order_acquire)->push_present(std::move(work));
}

void wait_present() noexcept {
  if (detail::Line* const current = g_line.load(std::memory_order_acquire)) current->wait_present();
}

bool try_push_signal(std::move_only_function<void()> work) {
  detail::Line* const line = g_line.load(std::memory_order_acquire);
  if (line == nullptr || !line->try_push(std::move(work))) return false;
  g_signal_count.fetch_add(1, std::memory_order_relaxed);
  return true;
}

u64 take_count() noexcept { return g_count.exchange(0, std::memory_order_relaxed); }
u64 take_signal_count() noexcept { return g_signal_count.exchange(0, std::memory_order_relaxed); }

namespace detail {

Line::Line(usize capacity) : capacity_(capacity ? capacity : 1), worker_([this] { run(); }) {}

Line::~Line() {
  {
    std::lock_guard lock(mutex_);
    stopping_ = true;
  }
  given_.notify_one();
  if (worker_.joinable()) worker_.join();
}

void Line::push(std::move_only_function<void()> work) {
  std::unique_lock lock(mutex_);
  if (queue_.size() >= capacity_) {
    ++producers_waiting_;
    space_.wait(lock, [&] { return queue_.size() < capacity_; });
    --producers_waiting_;
  }
  queue_.push_back(std::move(work));
  ++pushed_;
  pushed_atomic_.store(pushed_, std::memory_order_release);
  lock.unlock();
  given_.notify_one();
}

void Line::push_present(std::move_only_function<void()> work) {
  std::unique_lock lock(mutex_);
  if (queue_.size() >= capacity_) {
    ++producers_waiting_;
    space_.wait(lock, [&] { return queue_.size() < capacity_; });
    --producers_waiting_;
  }
  queue_.push_back(std::move(work));
  ++pushed_;
  present_target_ = pushed_;
  pushed_atomic_.store(pushed_, std::memory_order_release);
  present_target_atomic_.store(present_target_, std::memory_order_release);
  lock.unlock();
  given_.notify_one();
}

void Line::wait_present() {
  if (worker_.joinable() && worker_.get_id() == std::this_thread::get_id()) return;
  const u64 target_fast = present_target_atomic_.load(std::memory_order_acquire);
  if (done_atomic_.load(std::memory_order_acquire) >= target_fast) [[likely]] return;
  std::unique_lock lock(mutex_);
  const u64 target = present_target_;
  if (done_ >= target) return;
  ++drain_waiters_;
  ran_.wait(lock, [&] { return done_ >= target; });
  --drain_waiters_;
}

bool Line::try_push(std::move_only_function<void()> work) {
  std::unique_lock lock(mutex_);
  if (queue_.size() >= capacity_) return false;
  queue_.push_back(std::move(work));
  ++pushed_;
  pushed_atomic_.store(pushed_, std::memory_order_release);
  lock.unlock();
  given_.notify_one();
  return true;
}

bool Line::drain() {
  if (worker_.joinable() && worker_.get_id() == std::this_thread::get_id())
    return failed_count_.load(std::memory_order_acquire) == 0;
  const u64 target_fast = pushed_atomic_.load(std::memory_order_acquire);
  if (done_atomic_.load(std::memory_order_acquire) >= target_fast) [[likely]]
    return failed_count_.load(std::memory_order_acquire) == 0;
  std::unique_lock lock(mutex_);
  const u64 target = pushed_;
  if (done_ >= target) return failed_count_.load(std::memory_order_acquire) == 0;
  ++drain_waiters_;
  ran_.wait(lock, [&] { return done_ >= target; });
  --drain_waiters_;
  return failed_count_.load(std::memory_order_acquire) == 0;
}

u64 Line::failed_count() const noexcept { return failed_count_.load(std::memory_order_acquire); }

std::exception_ptr Line::take_error() {
  std::lock_guard lock(mutex_);
  return std::exchange(error_, std::exception_ptr{});
}

bool Line::busy() {
  return done_atomic_.load(std::memory_order_acquire) < pushed_atomic_.load(std::memory_order_acquire);
}

void Line::run() {
  const queue::QueueHooks hooks = queue::queue_hooks();
  if (hooks.host_frame_thread != nullptr) hooks.host_frame_thread();
  (void)SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
  for (;;) {
    std::move_only_function<void()> work;
    bool wake_producer = false;
    {
      std::unique_lock lock(mutex_);
      given_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
      if (stopping_ && queue_.empty()) return;
      work = std::move(queue_.front());
      queue_.pop_front();
      wake_producer = producers_waiting_ != 0;
    }
    if (wake_producer) space_.notify_one();
    std::exception_ptr caught;
    try {
      work();
    } catch (const std::exception& e) {
      caught = std::current_exception();
      log_text(Level::Error, "larp_gpu::submit_ahead",
               std::format("async worker item failed (signal or batch may be missing): {}", e.what()));
    } catch (...) {
      caught = std::current_exception();
      log_text(Level::Error, "larp_gpu::submit_ahead",
               "async worker item failed with unknown exception (signal or batch may be missing)");
    }
    bool wake_drainers = false;
    {
      std::lock_guard lock(mutex_);
      if (caught) {
        if (!error_) error_ = caught;
        failed_count_.fetch_add(1, std::memory_order_release);
      }
      ++done_;
      done_atomic_.store(done_, std::memory_order_release);
      wake_drainers = drain_waiters_ != 0;
    }
    if (wake_drainers) ran_.notify_all();
  }
}

}  // namespace detail
}  // namespace larp::gpu::submit_ahead
