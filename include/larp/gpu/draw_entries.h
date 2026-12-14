// draw.rs's entries of a table's list made at a bind (gpu-draw-7a):
// State::list_entry (the word of a table's list for a record: the null slot,
// a staged slot the list names, a view made at a single slot of the list's
// own, the null view of a refused one, or a constant view's place),
// view_entry (a view of an entry's bytes at a single slot), twin_entry (an
// unsigned twin at a single slot), null_constants (the slot a null constant
// view reads zeros through) and single (a single dynamic slot, taken
// kSinglesAtOnce at a time).
//
// The walks are templates over what they ask (`A`), so the refdiff runs the
// same code with stand-ins; draw_entries.cpp instantiates them with the
// layer's modules, and install_entries() fills ListsHooks' list_entry,
// single, view_entry and twin_entry with them.
#pragma once

#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "larp/gpu/descriptor.h"
#include "larp/gpu/descriptor_stage.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/draw_lists.h"
#include "larp/shader/emit/shader.h"

namespace larp::gpu::descriptor::host {
class HostHeap;
}

namespace larp::gpu::draw {

// halves.rs's counter twin_entry adds to (a no-op in the release build).
namespace halved {
inline constexpr u32 kTwins = 5;
}  // namespace halved

// single: a single dynamic slot of the view heap `heap_key` for the list,
// taken kSinglesAtOnce at a time (one where so many are not free) and held
// with the list's other dynamic slots. `a`: dynamic(n).
template <class A>
[[nodiscard]] std::optional<u32> single_by(A& a, std::pair<usize, std::vector<u32>>& singles,
                                           std::vector<std::tuple<usize, u32, u32>>& dynamic, usize heap_key) {
  if (singles.first != heap_key) {
    singles.first = heap_key;
    singles.second.clear();
  }
  if (!singles.second.empty()) {
    const u32 index = singles.second.back();
    singles.second.pop_back();
    return index;
  }
  u32 first = 0;
  u32 n = kSinglesAtOnce;
  if (const std::optional<u32> many = a.dynamic(kSinglesAtOnce)) {
    first = *many;
  } else {
    const std::optional<u32> one = a.dynamic(1);
    if (!one) return std::nullopt;
    first = *one;
    n = 1;
  }
  dynamic.emplace_back(heap_key, first, n);
  for (u32 i = n; i > 1; --i) singles.second.push_back(first + i - 1);
  return first;
}

// null_constants: the slot of the list's own in heap `heap_key` that reads
// zeros as a raw view, made at the first such entry and kept in
// `list_views` under chunk 0. `a`: single(), null_raw_at(index).
template <class A, class Views>
[[nodiscard]] std::optional<u32> null_constants_by(A& a, Views& list_views, usize heap_key) {
  const auto key = std::pair<u64, u64>{heap_key, 0};
  if (const u32* v = list_views.find(key)) return *v;
  const std::optional<u32> index = a.single();
  if (!index) return std::nullopt;
  a.null_raw_at(*index);
  list_views.try_emplace(key, *index);
  return index;
}

// view_entry: the view of the record at `handle` made at a single slot (the
// null slot where it names none), its memory made readable as `kind`. `a`:
// view(handle), title_null(), single(), make_held(index, view),
// readable(kind, view), add(counter, by).
template <class A>
[[nodiscard]] std::optional<u32> view_entry_by(A& a, u64 handle, ViewKind kind) {
  const auto view = a.view(handle);
  if (!view) return a.title_null();
  const std::optional<u32> index = a.single();
  if (!index) return std::nullopt;
  a.make_held(*index, *view);
  (void)a.readable(kind, *view);
  a.add(filled::kByteViews, 1);
  return index;
}

// twin_entry: `twin`, the unsigned twin of `view`, made at a single slot;
// the view's memory made readable as `kind`. `a`: single(),
// make_held(index, view), readable(kind, view), halves_add(counter, by).
template <class A, class V>
[[nodiscard]] std::optional<u32> twin_entry_by(A& a, const V& view, const V& twin, ViewKind kind) {
  const std::optional<u32> index = a.single();
  if (!index) return std::nullopt;
  a.make_held(*index, twin);
  (void)a.readable(kind, view);
  a.halves_add(halved::kTwins, 1);
  return index;
}

// list_entry: the word of a table's list for the record at `handle`, an
// entry of kind `kind` (`read`: the stage reads it; `kept`: the entry's word
// as built, when it is the list's own, at a walk again; `title`: none past
// the heap's end). None if no single slot is free. `a`: title_null(),
// staged_record(handle), quick(r) (index, texture), numbered(word), take(r)
// (kind; taken: index(), view(); view), is_texture_view(view),
// readable(kind, view), readable_taken(kind, taken), single(),
// make_null_for(index, view), view(handle), constant(view) (its address and
// size, if a constant view), null_constants(), table_constants(address,
// size) (kind, units, buffer, offset), raw_at(index, buffer, offset, len),
// make_held(index, view) (the resource held by the state), no_view().
// `seen`: named.test(n)/set(n), ready(list, n, kind, texture),
// made_ready(list, n, steady).
template <class A, class S>
[[nodiscard]] std::optional<Entry> list_entry_by(A& a, S& seen, const HostList* list, std::optional<u32> title,
                                                 bool staged_here, u64 handle, ViewKind kind, bool read,
                                                 std::optional<std::pair<Own, u32>> kept) {
  using Kind = descriptor::stage::Got::Kind;
  const auto kept_as = [&](Own own) -> std::optional<u32> {
    if (kept && kept->first == own) return kept->second;
    return std::nullopt;
  };
  const auto null_entry = [&] { return Entry{a.title_null(), false, Lasts::List, Own::None}; };
  if (!title) return null_entry();
  const auto record = a.staged_record(handle);
  // Named by the list already, with nothing left to make readable (or
  // nothing to make readable now: the stage does not read it).
  if (staged_here && record) {
    if (const auto q = a.quick(*record)) {
      if (const std::optional<usize> n = a.numbered(q->index); n && seen.named.test(*n)) {
        const std::optional<Lasts> ready = seen.ready(list, *n, kind, q->texture);
        if (ready || !read) {
          Entry out{q->index, !ready.has_value(), ready.value_or(Lasts::Counts), Own::None};
          if constexpr (requires { seen.texture_bloom(*n); }) {
            if (ready && *ready == Lasts::Textures) out.tex_bloom = seen.texture_bloom(*n);
          }
          return out;
        }
      }
    }
  }
  const auto after = [&](const auto& view) -> std::optional<Steady> {
    if (!read) return std::nullopt;
    return a.readable(kind, view);
  };
  decltype(a.view(handle)) view;
  if (record && staged_here) {
    auto got = a.take(*record);
    switch (got.kind) {
      case Kind::Staged: {
        const auto& taken = *got.taken;
        const u32 index = taken.index();
        const std::optional<usize> n = a.numbered(index);
        if (n && !seen.named.test(*n)) seen.named.set(*n);
        const bool texture = a.is_texture_view(taken.view());
        const bool ready_now = n && seen.ready(list, *n, kind, texture).has_value();
        if (!ready_now && read) {
          if (const std::optional<Steady> steady = a.readable_taken(kind, taken); steady && n) {
            seen.made_ready(list, *n, *steady);
          }
        }
        std::optional<Lasts> ready;
        if (n) ready = seen.ready(list, *n, kind, texture);
        Entry out{index, !ready.has_value(), ready.value_or(Lasts::Counts), Own::None};
        if constexpr (requires { seen.texture_bloom(*n); }) {
          if (n && ready && *ready == Lasts::Textures) out.tex_bloom = seen.texture_bloom(*n);
        }
        if constexpr (std::is_same_v<std::decay_t<decltype(taken)>, descriptor::stage::Taken>) {
          out.taken = taken;
        }
        return out;
      }
      case Kind::Direct:
      case Kind::Other: view = std::move(got.view); break;
      case Kind::Refused: {
        const auto& refused = *got.view;
        std::optional<u32> index = kept_as(Own::Refused);
        if (!index) {
          index = a.single();
          if (!index) return std::nullopt;
          a.make_null_for(*index, refused);
        }
        const std::optional<Steady> steady = after(refused);
        Entry out{*index, !steady.has_value(), lasts_of(steady), Own::Refused};
        if (steady && steady->kind == Steady::Kind::Texture) out.tex_bloom = steady->tex_bloom;
        return out;
      }
      case Kind::Gone: break;
    }
  } else {
    view = a.view(handle);
  }
  const auto constants = [](u32 word) { return Entry{word, false, Lasts::List, Own::Place}; };
  // A constant view's place, kept: its bytes were asked for when it was made.
  const std::optional<std::pair<u64, u32>> constant = view ? a.constant(*view) : std::nullopt;
  if (constant) {
    if (const std::optional<u32> word = kept_as(Own::Place)) return constants(*word);
    const auto [address, size] = *constant;
    // The null constant view (no address, or no bytes): read through a raw
    // view of zeros.
    if (address == 0 || size == 0) {
      const std::optional<u32> index = a.null_constants();
      if (!index) return std::nullopt;
      return constants(*index);
    }
    const auto placed = a.table_constants(address, size);
    if (!placed) return null_entry();
    const auto placed_entry = [&](u32 word) {
      Entry entry = constants(word);
      if constexpr (requires { a.retain_constants(); }) {
        if (a.retain_constants()) entry.constants = {placed->buffer, placed->offset, size};
      }
      return entry;
    };
    if (placed->kind == Constants::Kind::InHeap) {
      return placed_entry(larp::shader::emit::shader::kConstantsInHeap | placed->units);
    }
    const std::optional<u32> index = a.single();
    if (!index) return std::nullopt;
    // (With the room a constant buffer view of them had: 256 bytes each.)
    a.raw_at(*index, placed->buffer, placed->offset, (u64{size} + 255) / 256 * 256);
    return placed_entry(*index);
  }
  if (view) {
    std::optional<u32> index = kept_as(Own::View);
    if (!index) {
      index = a.single();
      if (!index) return std::nullopt;
      a.make_held(*index, *view);
    }
    const std::optional<Steady> steady = after(*view);
    Entry out{*index, !steady.has_value(), lasts_of(steady), Own::View};
    if (steady && steady->kind == Steady::Kind::Texture) out.tex_bloom = steady->tex_bloom;
    return out;
  }
  a.no_view();
  return null_entry();
}

// The production entries (draw_entries.cpp), on the state's own slots, in
// the heap `host` of key `heap_key`.
[[nodiscard]] std::optional<u32> single(State& state, usize heap_key, const descriptor::host::HostHeap& host);
[[nodiscard]] std::optional<u32> null_constants(State& state, usize heap_key, const descriptor::host::HostHeap& host);
[[nodiscard]] std::optional<u32> view_entry(State& state, const HostList* list, const descriptor::host::HostHeap& host,
                                            usize heap_key, u64 handle, ViewKind kind);
[[nodiscard]] std::optional<u32> twin_entry(State& state, const HostList* list, const descriptor::host::HostHeap& host,
                                            usize heap_key, const descriptor::View& view, const descriptor::View& twin,
                                            ViewKind kind);
[[nodiscard]] std::optional<Entry> list_entry(State& state, const HostList* list, std::optional<u32> title,
                                              const descriptor::host::HostHeap& host, usize heap_key,
                                              bool staged_here, u64 handle, ViewKind kind, bool read,
                                              std::optional<std::pair<Own, u32>> kept);
[[nodiscard]] std::optional<Entry> list_entry_with_record(State& state, const HostList* list, std::optional<u32> title,
                                                          const descriptor::host::HostHeap& host, usize heap_key,
                                                          bool staged_here, u64 handle,
                                                          const std::array<u64, 4>* pre_record, ViewKind kind,
                                                          bool read, std::optional<std::pair<Own, u32>> kept);
// Fills ListsHooks' list_entry, single, view_entry and twin_entry with the
// above (the table's other entries stay).
void install_entries() noexcept;

}  // namespace larp::gpu::draw
