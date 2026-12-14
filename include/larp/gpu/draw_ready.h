// draw.rs's views made ready before a draw is recorded (gpu-draw-5b): the
// half places of a table whose views have an unsigned twin (half_twins), a
// table entry that carries bytes of the fed heap as a word (bytes_word), a
// view made readable by the list (readable), and the draw prepared
// (State::prepare_for, in draw_ready.cpp).
//
// The walks are templates over what they ask (`A`), so the refdiff runs the
// same code with stand-ins; draw_ready.cpp instantiates them with the layer's
// modules (descriptor, descriptor::stage, descriptor::host, heapfeed, the
// host copies, and DrawHooks for the modules not ported yet).
#pragma once

#include <algorithm>
#include <memory>
#include <optional>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include "larp/gpu/descriptor.h"
#include "larp/gpu/descriptor_stage.h"
#include "larp/gpu/draw.h"

namespace larp::gpu::descriptor::host {
struct TextureUse;
}

namespace larp::gpu::draw {

using descriptor::View;

namespace detail {

// Local to one binding. The feed or a live staged entry owns a borrowed
// reference. A buffer_copy_by answer instead transfers its reference here.
class BindShadow {
 public:
  explicit BindShadow(const std::shared_ptr<const void>* source) noexcept : borrowed_(source) {}
  explicit BindShadow(std::shared_ptr<const void>&& source) noexcept
      : owned_(std::static_pointer_cast<shadow::Shadow>(std::const_pointer_cast<void>(std::move(source)))) {}

  [[nodiscard]] shadow::Shadow* get() const noexcept {
    return borrowed_ ? static_cast<shadow::Shadow*>(const_cast<void*>(borrowed_->get())) : owned_.get();
  }
  explicit operator bool() const noexcept { return get() != nullptr; }
  shadow::Shadow* operator->() const noexcept { return get(); }

  // A refresh followed by a UAV write shares the same reference.
  [[nodiscard]] const ShadowRef& materialize() & noexcept {
    if (borrowed_) {
      owned_ = ShadowRef(*borrowed_, get());
      borrowed_ = nullptr;
    }
    return owned_;
  }

 private:
  const std::shared_ptr<const void>* borrowed_ = nullptr;
  ShadowRef owned_;
};

}  // namespace detail

// While a stage's tables are walked (State::bind): whether that stage's
// shader can store to buffers (Translated::stores). This thread's; true at
// first.
[[nodiscard]] bool& stores() noexcept;

// While a draw or dispatch is prepared (State::bind): the title textures its
// views move to unordered access (draw.rs's CAST_USE, this thread's).
struct CastUse {
  std::vector<usize> written;

  void clear() noexcept { written.clear(); }
  // The command reads `texture` through a view in another format: whether
  // it moved it to unordered access already.
  [[nodiscard]] bool read(usize texture) const noexcept {
    return std::find(written.begin(), written.end(), texture) != written.end();
  }
  // The command moves `texture` to unordered access.
  void wrote(usize texture) { written.push_back(texture); }
};
[[nodiscard]] CastUse& cast_use() noexcept;

// A half place's table entry whose view has an unsigned twin.
struct HalfTwin {
  u32 entry = 0;
  View view;
  View twin;
};

// The legacy states readable notes a texture's use in.
inline constexpr u32 kShaderRead = 0x40 | 0x80;
inline constexpr u32 kUnorderedAccess = 0x8;
// A host texture's flag: a depth texture.
inline constexpr u32 kDepthStencilFlag = 0x2;

// half_twins: for the table at `table`, the entries among the shader's half
// places there (`halves`, their dwords) whose view has an unsigned twin
// (halves::looked, which also counts each half place's view by its format).
// `a`: in_heap(handle), staged_view(handle) (staged_record + stage::find),
// view(handle), looked(const View*).
template <class A>
[[nodiscard]] std::vector<HalfTwin> half_twins_by(A& a, u64 table, std::span<const u32> halves) {
  std::vector<HalfTwin> twins;
  for (const u32 dword : halves) {
    const u32 k = dword / 8;
    const u64 handle = table + u64{k} * 32;
    // (An entry past the heap's end has no record: the list names the null slot.)
    std::optional<View> view;
    if (!a.in_heap(handle)) {
    } else if (std::optional<View> staged = a.staged_view(handle)) {
      view = std::move(staged);
    } else {
      view = a.view(handle);
    }
    std::optional<View> twin = a.looked(view ? &*view : nullptr);
    if (twin && view &&
        std::none_of(twins.begin(), twins.end(), [k](const HalfTwin& w) { return w.entry == k; })) {
      twins.push_back(HalfTwin{k, std::move(*view), std::move(*twin)});
    }
  }
  return twins;
}

// bytes_word: the word of the table entry at `handle` if its record carries
// bytes of the fed heap: their place in the heap view (kBytesInHeap | units of
// 16 bytes), the list's read of them noted (refreshed). None for any other
// record, and for bytes the heap view does not show on 16 bytes. `a`:
// carried_bytes(handle), heap_view(at, len), copy_holding(at, len) (a copy,
// tested as a bool), refresh(copy, list, at, len).
template <class A>
[[nodiscard]] std::optional<u32> bytes_word_by(A& a, const HostList* list, u64 handle, u32 bytes_in_heap) {
  const std::optional<std::pair<u64, u32>> carried = a.carried_bytes(handle);
  if (!carried) return std::nullopt;
  const auto [at, len] = *carried;
  const std::optional<u32> units = a.heap_view(at, len);
  if (!units) return std::nullopt;
  auto copy = a.copy_holding(at, u64{len});
  if (!copy) return std::nullopt;
  a.refresh(copy, list, at, u64{len});
  return bytes_in_heap | *units;
}

// readable: `view` made readable by `list` for a use of kind `kind`. `kept`:
// what the staged view's making resolved for a texture view (null: none);
// `answered`: its buffer copy (copy, address, len), if it has one. Returns
// what a later use of the view in the same list needs (none: all of this
// again). See draw.rs's `readable`.
//
// `a`: placed_texture(view), buffer_copy(view) -> optional<tuple<Copy, u64,
// u64>>; of a copy: used_again, writes_stay, only_held, uploaded,
// owned_use(copy, list, address, len), refresh(copy, list, address, len),
// gpu_writes(copy, list, address, len); side(view, placed) -> Side (cast,
// copy, twin, alias); flags(side.copy); alias(list, texture, source);
// uses(list, resource, side.copy, state); holds_twin(list, side.twin).
template <class A, class Kept, class Copy>
[[nodiscard]] std::optional<Steady> readable_by(A& a, const HostList* list, ViewKind kind, const View& view,
                                                const Kept* kept,
                                                std::optional<std::tuple<Copy, u64, u64>> answered) {
  // A view of nothing: nothing to make readable, now or later.
  if (descriptor::stage::of_nothing(view)) return Steady{Steady::Kind::Any};
  std::optional<Steady> steady;
  std::optional<View> fresh_placed;
  const View* placed = nullptr;
  if (kept != nullptr) {
    placed = kept->placed ? &*kept->placed : nullptr;
  } else {
    fresh_placed = a.placed_texture(view);
    placed = fresh_placed ? &*fresh_placed : nullptr;
  }
  const View& v = placed != nullptr ? *placed : view;
  // Buffer views read title memory: their range is copied at submission;
  // what shaders write through unordered access goes back to it after.
  std::optional<std::tuple<Copy, u64, u64>> copy;
  if (answered) {
    a.used_again(std::get<0>(*answered));
    copy = std::move(answered);
  } else if (kept == nullptr) {
    // (A view of a texture has no buffer copy.)
    copy = a.buffer_copy(v);
  }
  if (copy) {
    Copy& shadow = std::get<0>(*copy);
    const u64 address = std::get<1>(*copy);
    const u64 len = std::get<2>(*copy);
    // Shaders' writes through it stay in the buffer, with nothing to
    // declare: the fed heap. Through any other copy they are declared at
    // every use.
    const bool declared = kind == ViewKind::Uav && !a.writes_stay(shadow);
    if (a.only_held(shadow)) {
      (void)a.owned_use(shadow, list, address, len);
      // (Asked whether declared or not, as draw.rs does.)
      const bool uploaded = a.uploaded(shadow);
      if (declared) {
        steady = std::nullopt;
      } else if (uploaded) {
        steady = Steady{Steady::Kind::Object};
      } else {
        steady = Steady{Steady::Kind::Held, a.writes_stay(shadow)};
      }
    } else {
      a.refresh(shadow, list, address, len);
      if (!declared) steady = Steady{Steady::Kind::Read};
    }
    // A shader that cannot store to buffers leaves the range as the title
    // has it: nothing to find afterwards.
    if (kind == ViewKind::Uav && stores()) a.gpu_writes(shadow, list, address, len);
  }
  if (const auto* s = std::get_if<descriptor::Shader>(&v); s != nullptr && kind == ViewKind::Srv) {
    const usize resource = s->resource;
    const auto side = kept != nullptr ? kept->side : a.side(v, placed != nullptr);
    // A view the title placed, in another format, in the memory of a
    // texture the host writes: that texture's texels, copied on the host.
    const std::optional<usize> alias = side.alias;
    if (alias) (void)a.alias(list, resource, *alias);
    if (side.copy) {
      // Read through a view in another format by a command that also
      // writes it: the command's use of it is the write.
      const bool written_here = side.cast && cast_use().read(resource);
      if (!written_here) a.uses(list, resource, side.copy, kShaderRead);
      // Read again in the list, the note stands until a texture of the
      // list is written: but a view placed by the title, an alias's copy,
      // and a depth texture are asked at every use.
      if (placed == nullptr && !alias && (a.flags(side.copy) & kDepthStencilFlag) == 0) {
        u64 bloom = 0;
        if constexpr (requires { a.texture_bloom(side.copy); }) {
          bloom = a.texture_bloom(side.copy);
        }
        steady = Steady{Steady::Kind::Texture, false, bloom};
      }
    }
  } else if (const auto* u = std::get_if<descriptor::Unordered>(&v); u != nullptr && kind == ViewKind::Uav) {
    const usize resource = u->resource;
    const auto side = kept != nullptr ? kept->side : a.side(v, placed != nullptr);
    if (side.copy) {
      a.uses(list, resource, side.copy, kUnorderedAccess);
      // Unordered access to a depth texture is its colour twin's.
      if (side.twin) {
        a.holds_twin(list, side.twin);
      } else {
        cast_use().wrote(resource);
      }
    }
  }
  return steady;
}

// The production walks (draw_ready.cpp).
[[nodiscard]] std::vector<HalfTwin> half_twins(const descriptor::Heap& heap, const descriptor::stage::Live& live,
                                               u64 table, std::span<const u32> halves);
[[nodiscard]] std::optional<u32> bytes_word(const HostList* list, const descriptor::host::HostHeap& host,
                                            u64 handle);
[[nodiscard]] std::optional<u32> bytes_word_of(const HostList* list, const descriptor::host::HostHeap& host,
                                               const std::array<u64, 4>& record);
[[nodiscard]] std::optional<Steady> readable(const HostList* list, ViewKind kind, const View& view,
                                             const descriptor::stage::Taken* staged);

}  // namespace larp::gpu::draw
