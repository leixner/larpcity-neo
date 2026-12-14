// Fences (port of larp-gpu fence.rs): a 64-bit value and the events waiting
// for it. Only signals (the title's, later our queues') move one. A wait
// with no event (SetEventOnCompletion with a null handle) blocks until a
// signal reaches its value.
//
// What a fence asks of unported parts (host's late submissions, frame-wait
// statistics, the queue's held work) goes through FenceHooks.
#pragma once

#include <array>
#include <utility>

#include "larp/gpu/object.h"
#include "larp/gpu/pageable.h"

namespace larp::gpu::fence {

using object::Hresult;
using object::Iid;
using object::This;

inline constexpr std::array<Iid, 4> kFenceIids = {
    object::guid(0x0a753dcf, 0xc4d8, 0x4b91, {0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76}),
    kPageableIids[0],
    kPageableIids[1],
    kPageableIids[2],
};

struct FenceHooks {
  bool (*host_late)() = nullptr;                     // larp_gpu::host::late
  void (*host_settle_for_fence)() = nullptr;         // larp_gpu::host::settle_for_fence
  void (*reached)(uptr fence, u64 value) = nullptr;  // larp_gpu::framewaits::reached
  void (*queue_release_held)() = nullptr;            // queue::release_held(false, Releaser::Fence)
};
void set_fence_hooks(const FenceHooks& hooks) noexcept;
[[nodiscard]] FenceHooks fence_hooks() noexcept;

// Device method (slot 0x120).
Hresult create(This device, u64 initial, u32 flags, const Iid* iid, This* out);

// The value, for the layer's own looks.
[[nodiscard]] u64 value(This fence);
// Moves the fence to `value` and sets the events that waited for it.
void set(This fence, u64 value);
// Marks the fence as failed (e.g. an async worker signal failed) and wakes
// all blocked callers and event waiters so none can hang indefinitely.
void fail(This fence);
// The queue's and the title's Signal: set, then a queue that waited for it
// runs what it held.
Hresult signal(This fence, u64 value);

// An owned reference to a fence, keeping it alive while a queue holds a wait
// or a signal (or a late signal put off) against it, even if the title
// releases its own reference first.
class FenceRef {
 public:
  FenceRef() noexcept = default;
  // One more reference to `fence` (a live fence).
  [[nodiscard]] static FenceRef retain(This fence);
  FenceRef(FenceRef&& o) noexcept : fence_(std::exchange(o.fence_, nullptr)) {}
  FenceRef& operator=(FenceRef&& o) noexcept {
    if (this != &o) {
      reset();
      fence_ = std::exchange(o.fence_, nullptr);
    }
    return *this;
  }
  FenceRef(const FenceRef&) = delete;
  FenceRef& operator=(const FenceRef&) = delete;
  ~FenceRef() { reset(); }
  [[nodiscard]] This as_this() const noexcept { return fence_; }
  [[nodiscard]] uptr addr() const noexcept { return reinterpret_cast<uptr>(fence_); }
  [[nodiscard]] explicit operator bool() const noexcept { return fence_ != nullptr; }

 private:
  explicit FenceRef(This fence) noexcept : fence_(fence) {}
  void reset() noexcept;
  This fence_ = nullptr;
};

// For tests.
namespace detail {
// How many callers with no event are blocked in the fence's wait.
[[nodiscard]] usize blocked(This fence);
// The blocking wait with the settling given: `settle(context)` is called
// once, with the fence's lock not held, if `value` is not reached yet.
Hresult wait_null_event_with(This fence, u64 value, void (*settle)(void*), void* context);
}  // namespace detail

}  // namespace larp::gpu::fence
