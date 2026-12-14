// draw.rs's lists of a table's host view slots built and stood for a bind
// (gpu-draw-6a): State::stand (a table's list built, carried from the fill
// before, taken again or found standing, and the work its entries owe done
// for the entries the stage reads), State::read_entry (an entry's memory made
// readable at a later bind), built_mut/built_ref (where a list is), place and
// put (words of lists in the host list's scratch memory), entries_in.
//
// The walks are templates over what they ask (`A`), so the refdiff runs the
// same code with stand-ins; draw_lists.cpp instantiates them with the layer's
// modules, and ListsHooks for what is not ported yet (the entries' words,
// list_entry and single, are gpu-draw-7's; tablefill.rs's writes and
// entries).
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "larp/gpu/descriptor.h"
#include "larp/gpu/descriptor_stage.h"
#include "larp/gpu/draw.h"
#include "larp/shader/emit/shader.h"
#include "larp/shader/native.h"

namespace larp::gpu::descriptor::host {
class HostHeap;
}

namespace larp::gpu::draw {

// tablefill.rs's counters (`N`, release build order) the lists add to.
namespace filled {
inline constexpr u32 kBuiltTransient = 1;
inline constexpr u32 kBuiltPersistent = 2;
inline constexpr u32 kEntries = 3;
inline constexpr u32 kBytes = 4;
inline constexpr u32 kByteViews = 5;
inline constexpr u32 kByteViewsEvery = 6;
inline constexpr u32 kFound = 7;
inline constexpr u32 kSkipped = 8;
inline constexpr u32 kWorked = 9;
inline constexpr u32 kWorkedEntries = 10;
inline constexpr u32 kRetaken = 11;
inline constexpr u32 kEmptied = 12;
inline constexpr u32 kOpened = 13;
inline constexpr u32 kCopied = 14;
inline constexpr u32 kCarries = 15;
inline constexpr u32 kCarried = 16;
inline constexpr u32 kCarriesInPlace = 17;
}  // namespace filled

// The entries a stage reads of a table: those it names (the kind it names
// each as, as bits) and those it picks beside them (sorted).
struct Reads {
  std::span<const std::optional<larp::shader::ResourceType>> named;
  std::span<const u64> bits;
  std::span<const u32> picks;

  [[nodiscard]] bool names(u32 k) const noexcept { return k < named.size() && named[k].has_value(); }
  [[nodiscard]] bool has(u32 k) const noexcept {
    return names(k) || std::binary_search(picks.begin(), picks.end(), k);
  }
};

// The number of descriptors of the heap ending at `end` from `table` on, in
// 32-byte slots (rounded up; 0 past the end).
[[nodiscard]] constexpr u32 entries_to(u64 end, u64 table) noexcept {
  const u64 n = (end > table ? end - table : 0);
  const u64 slots = n / 32 + (n % 32 != 0 ? 1 : 0);
  return slots > 0xFFFF'FFFFull ? 0xFFFF'FFFFu : static_cast<u32>(slots);
}
// The entries of the table at `table` with a record: those in the heap.
[[nodiscard]] u32 entries_in(const descriptor::Heap& heap, u64 table) noexcept;

// What is not ported yet that the lists ask.
struct ListsHooks {
  // draw.rs's State::list_entry (gpu-draw-7): the word of a table's list for
  // the record at `handle` (see there). `kept`: the entry's word as built,
  // when it is the list's own, at a walk again.
  std::optional<Entry> (*list_entry)(State& state, const HostList* list, std::optional<u32> title,
                                     const descriptor::host::HostHeap& host, usize heap_key, bool staged_here,
                                     u64 handle, ViewKind kind, bool read,
                                     std::optional<std::pair<Own, u32>> kept) = nullptr;
  // draw.rs's State::single (gpu-draw-7): a single slot of the list's own.
  std::optional<u32> (*single)(State& state, usize heap_key, const descriptor::host::HostHeap& host) = nullptr;
  // draw.rs's State::view_entry (gpu-draw-7): the word of a stage's own list for the entry at `handle` the
  // stage reads as a slot alone, a view made of its bytes as `kind`.
  std::optional<u32> (*view_entry)(State& state, const HostList* list, const descriptor::host::HostHeap& host,
                                   usize heap_key, u64 handle, ViewKind kind) = nullptr;
  // draw.rs's State::twin_entry (gpu-draw-7): the word of a stage's own list for an entry shown the unsigned
  // twin `twin` of `view`, made readable as `kind`.
  std::optional<u32> (*twin_entry)(State& state, const HostList* list, const descriptor::host::HostHeap& host,
                                   usize heap_key, const descriptor::View& view, const descriptor::View& twin,
                                   ViewKind kind) = nullptr;
  // tablefill::writes(i): the count of writes into persistent table `i`.
  u64 (*tablefill_writes)(u32 i) = nullptr;
  // tablefill::entries: the size in slots of the table `described`
  // describes, its entries put into `out`; none with no layout.
  std::optional<u32> (*tablefill_entries)(const Described& described, std::vector<u32>& out) = nullptr;
};
void set_lists_hooks(const ListsHooks& hooks) noexcept;
[[nodiscard]] const ListsHooks& lists_hooks() noexcept;

// read_entry: the memory of a list's entry made readable for a stage that
// reads it, at a bind after the one that took its slot (`word`: the list's
// word for the record at `handle`, an entry of kind `kind`). How long that
// stands; none: owed at the next read. `title`: none past the heap's end.
// `a`: staged_record(handle), quick(r) (index, texture), numbered(word),
// find(r) (index(), view()), readable_taken(list, kind, taken),
// view(handle), is_constant(view), readable(list, kind, view). `seen`:
// named.test(n), ready(list, n, kind, texture), made_ready(list, n, steady).
template <class A, class S>
[[nodiscard]] std::optional<Lasts> read_entry_by(A& a, S& seen, const HostList* list, std::optional<u32> title,
                                                 u32 word, u64 handle, ViewKind kind) {
  if (!title) return Lasts::List;
  if (const auto r = a.staged_record(handle)) {
    if (const auto q = a.quick(*r); q && q->index == word) {
      if (const std::optional<usize> n = a.numbered(word)) {
        if (seen.named.test(*n)) {
          if (const std::optional<Lasts> lasts = seen.ready(list, *n, kind, q->texture)) return lasts;
        }
        if (const auto taken = a.find(*r); taken && taken->index() == word) {
          const std::optional<Steady> steady = a.readable_taken(list, kind, *taken);
          if (steady && seen.named.test(*n)) {
            seen.made_ready(list, *n, *steady);
            return steady->lasts();
          }
          return std::nullopt;
        }
      }
    }
  }
  const auto view = a.view(handle);
  if (!view || a.is_constant(*view)) return Lasts::List;
  const std::optional<Steady> steady = a.readable(list, kind, *view);
  if (!steady) return std::nullopt;
  return steady->lasts();
}

// Where a list is put: its chunk (the scratch buffer, as a number), the byte
// offset there and where the CPU writes it.
struct Place {
  usize chunk = 0;
  u64 offset = 0;
  u32* to = nullptr;
};

// place: room for `n` words of lists in the list's scratch memory; the
// chunk's raw view made at a single slot of the list's own when a list first
// lies in it. None without scratch memory or a free slot. `a`:
// scratch_view(len) (an optional ScratchView-like: offset, to), chunk(v),
// single(), width(v), raw_at(view, v, offset, width), no_scratch().
template <class A, class Views>
[[nodiscard]] std::optional<Place> place_by(A& a, Views& list_views, usize heap_key, usize n) {
  if (n > ~u64{0} / sizeof(u32)) return std::nullopt;
  auto v = a.scratch_view(static_cast<u64>(n) * sizeof(u32));
  if (!v) {
    a.no_scratch();
    return std::nullopt;
  }
  const usize chunk = a.chunk(*v);
  const auto key = std::pair<u64, u64>{heap_key, chunk};
  if (!list_views.contains(key)) {
    const std::optional<u32> view = a.single();
    if (!view) return std::nullopt;
    const u64 width = a.width(*v);
    a.raw_at(*view, *v, 0, width);
    list_views.try_emplace(key, *view);
  }
  return Place{chunk, v->offset, reinterpret_cast<u32*>(v->to)};
}

// put: `words` written into the list's scratch memory (place): their chunk
// and byte offset.
template <class A, class Views>
[[nodiscard]] std::optional<std::pair<usize, u64>> put_by(A& a, Views& list_views, usize heap_key,
                                                         std::span<const u32> words) {
  const std::optional<Place> p = place_by(a, list_views, heap_key, words.size());
  if (!p) return std::nullopt;
  if (!words.empty()) std::memcpy(p->to, words.data(), words.size() * sizeof(u32));
  return std::pair<usize, u64>{p->chunk, p->offset};
}

// What a bind stands a list under: the state's part, the host list's id,
// the live serial, the view heap; the table (its handle, its first
// descriptor, what describes it); the counts now; the title's null slot.
struct StandAt {
  u64 part = 0;
  u64 list = 0;
  u64 live = 0;
  usize heap_key = 0;
  u64 table = 0;
  u32 first = 0;
  Described described;
  Counts now;
  u32 in_heap = 0;
  u32 title_null = 0;
};

// Whether a list can be built from the list before it (stand): the layout,
// read now, names the same entries in the same order (each its index and
// class), and the list before holds a record for each. The last is the
// list's own invariant, and a list that breaks it is built whole: a build
// from it would read and write records it does not have (Neo patch 0008,
// upstream #3844).
[[nodiscard]] inline bool names_the_same(std::span<const u32> entries, std::span<const u32> before,
                                         usize records) noexcept {
  constexpr u32 kShape = kTableIndex | u32{3} << kTableClassShift;
  if (entries.size() != before.size() || records != entries.size()) return false;
  for (usize i = 0; i < entries.size(); ++i) {
    if (((entries[i] ^ before[i]) & kShape) != 0) return false;
  }
  return true;
}

// Whether the words of the list before, and the places of their entries,
// are sized as a whole build sizes them for a table of `count` slots (a
// word and a place for each slot, one of each for an empty table). A build
// from the list before reads and writes both by an entry's index, so a
// list whose sizes are others is built whole, as one short of records is.
[[nodiscard]] constexpr bool sized_for(u32 count, usize words, usize at) noexcept {
  return words == static_cast<usize>(std::max<u32>(count, 1)) && at == words;
}

// stand: makes `built` the list of the view table `s.table` for a bind by a
// stage that reads `reads` (draw.rs's State::stand; see there). False (the
// list not made) if the description gives no layout, an entry needs a single
// slot and none is free, or there is no scratch memory. `a`: writes(i),
// entries(described, out), record(handle), bytes_word(handle),
// list_entry(title, handle, kind, read, kept), read_entry(title, word,
// handle, kind), put(words), add(counter, by); and, where `a` has it,
// short_before(entries, records, words, at, count): the list before was
// short of a record, a word or a place (said once by the layer's).
template <class A>
[[nodiscard]] bool stand_by(A& a, const StandAt& s, const Reads& reads, Built& built) {
  const u64 writes = s.described.kind == Described::Kind::Persistent ? a.writes(static_cast<u32>(s.described.value)) : 0;
  const bool stands = built.made && built.part == s.part && built.list == s.list && built.live == s.live &&
                      built.heap == s.heap_key && built.writes == writes;
  const auto title = [&](u32 k) -> std::optional<u32> {
    return k < s.in_heap ? std::optional<u32>(s.first + k) : std::nullopt;
  };
  const auto handle = [&](u32 k) -> u64 { return s.table + u64{k} * 32; };
  // A staged-slot move changes where the view is resolved. Keep the
  // descriptor identity that produced this word until the list is rebuilt.
  const auto resolve = [&](u32 k, u32 e, const std::optional<std::array<u64, 4>>& record,
                           std::optional<std::pair<Own, u32>> kept) {
    if constexpr (requires { a.list_entry_with_record(title(k), handle(k), record, entry_kind(e), reads.has(k), kept); }) {
      return a.list_entry_with_record(title(k), handle(k), record, entry_kind(e), reads.has(k), kept);
    } else {
      return a.list_entry(title(k), handle(k), entry_kind(e), reads.has(k), kept);
    }
  };
  const Counts now = s.now;
  if (!stands) {
    const u64 layout = s.described.kind == Described::Kind::Transient ? s.described.value : 0;
    const bool prior = std::exchange(built.prior, false);
    bool from_before = prior && layout != 0 && built.layout == layout && built.part == s.part &&
                       built.list == s.list && built.live == s.live && built.heap == s.heap_key &&
                       built.counts.moved == now.moved;
    built.made = false;
    std::swap(built.entries, built.before);
    std::swap(built.bytes, built.before_bytes);
    built.entries.clear();
    built.bytes.clear();
    const std::optional<u32> counted = a.entries(s.described, built.entries);
    if (!counted) return false;
    const u32 count = *counted;
    if (from_before && built.entries.size() == built.before.size() &&
        (built.records.size() != built.entries.size() || !sized_for(count, built.words.size(), built.at.size()))) {
      // (Issue 3844: such a build wrote a record past the end.)
      if constexpr (requires { a.short_before(usize{}, usize{}, usize{}, usize{}, u32{}); }) {
        a.short_before(built.entries.size(), built.records.size(), built.words.size(), built.at.size(), count);
      }
    }
    from_before = from_before && count == built.count &&
                  names_the_same(built.entries, built.before, built.records.size()) &&
                  sized_for(count, built.words.size(), built.at.size());
    if (!from_before) {
      built.constants.clear();
      built.words.assign(std::max<u32>(count, 1), s.title_null);
      built.at.assign(built.words.size(), 0);
      built.records.assign(built.entries.size(), std::nullopt);
      built.taken.assign(built.entries.size(), std::nullopt);
      built.tex_bloom = 0;
    } else if (built.taken.size() != built.entries.size()) {
      built.taken.assign(built.entries.size(), std::nullopt);
    }
    const bool buf_emptied = built.counts.buffers != now.buffers;
    bool tex_emptied = built.counts.textures != now.textures;
    if (tex_emptied) {
      if constexpr (requires { a.texture_writes_now(); a.texture_writes_bloom(u64{}, u64{}); }) {
        if ((a.texture_writes_bloom(built.tex_writes, a.texture_writes_now()) & built.tex_bloom) == 0) {
          tex_emptied = false;
        }
      }
    }
    const bool opened = built.counts.objects != now.objects;
    bool changed = !from_before;
    u64 carried = 0;
    usize next_bytes = 0;
    built.found.clear();
    if (from_before) built.found.assign((built.words.size() + 63) / 64, 0);
    for (usize i = 0; i < built.entries.size(); ++i) {
      const u32 e = built.entries[i];
      const u32 k = e & kTableIndex;
      const auto slot = static_cast<TableSlot>(k);
      std::optional<std::array<u64, 4>> record;
      if (title(k)) record = a.record(handle(k));
      std::optional<u32> before;
      if (from_before && record && built.records[i] == record) before = built.before[i];
      const bool was_bytes = from_before && next_bytes < built.before_bytes.size() && built.before_bytes[next_bytes] == slot;
      next_bytes += was_bytes ? 1 : 0;
      std::optional<std::pair<Own, u32>> kept;
      if (before) {
        const u32 old = *before;
        const Own own = own_of(old);
        const bool carries = own == Own::None ||
                             (own == Own::Place && (was_bytes || (built.words[k] & larp::shader::emit::shader::kConstantsInHeap) != 0));
        if (carries) {
          const Lasts l = lasts_of(old);
          built.entries[i] =
              (l == Lasts::Counts && buf_emptied) || (l == Lasts::Textures && tex_emptied) ||
                      (l == Lasts::Opening && opened)
                  ? old | kOwed
                  : old;
          if (was_bytes) built.bytes.push_back(slot);
          ++carried;
          continue;
        }
        if (own != Own::Place) kept = std::pair<Own, u32>{own, built.words[k]};
      }
      if (from_before) built.found[k / 64] |= u64{1} << (k % 64);
      std::optional<u32> bytes;
      if (title(k)) {
        if constexpr (requires { a.bytes_word_of(*record); }) {
          bytes = record ? a.bytes_word_of(*record) : std::nullopt;
        } else {
          bytes = a.bytes_word(handle(k));
        }
      }
      Entry entry;
      if (bytes) {
        built.bytes.push_back(slot);
        entry = Entry{*bytes, false, Lasts::List, Own::Place};
      } else {
        const auto got = resolve(k, e, record, kept);
        if (!got) return false;
        entry = *got;
      }
      if (entry.constants.size) built.constants.insert_or_assign(k, std::move(entry.constants));
      else if (from_before) built.constants.erase(k);
      changed |= entry.word != built.words[k];
      built.words[k] = entry.word;
      built.at[k] = static_cast<u16>(i + 1);
      built.records[i] = record;
      built.taken[i] = entry.taken;
      if (entry.lasts == Lasts::Textures && !entry.owed) {
        built.tex_bloom |= (entry.tex_bloom != 0 ? entry.tex_bloom : ~u64{0});
      }
      built.entries[i] = walked(e, entry);
    }
    built.owe();
    if (changed) {
      const std::optional<std::pair<usize, u64>> placed = a.put(std::span<const u32>(built.words));
      if (!placed) return false;
      built.chunk = placed->first;
      built.offset = placed->second;
    }
    built.part = s.part;
    built.list = s.list;
    built.live = s.live;
    built.heap = s.heap_key;
    built.writes = writes;
    built.counts = now;
    if constexpr (requires { a.texture_writes_now(); }) built.tex_writes = a.texture_writes_now();
    built.count = count;
    built.layout = layout;
    built.made = true;
    a.add(s.described.kind == Described::Kind::Persistent ? filled::kBuiltPersistent : filled::kBuiltTransient, 1);
    a.add(filled::kEntries, built.entries.size());
    a.add(filled::kBytes, built.bytes.size());
    if (!from_before) return true;
    a.add(filled::kCarries, 1);
    a.add(filled::kCarried, carried);
    a.add(filled::kCarriesInPlace, changed ? 0 : 1);
  }
  if (built.counts.moved != now.moved) {
    a.add(filled::kRetaken, 1);
    bool changed = false;
    built.taken.assign(built.entries.size(), std::nullopt);
    built.tex_bloom = 0;
    for (usize i = 0; i < built.entries.size(); ++i) {
      const u32 e = built.entries[i];
      const u32 k = e & kTableIndex;
      if (std::find(built.bytes.begin(), built.bytes.end(), static_cast<TableSlot>(k)) != built.bytes.end()) continue;
      const u32 word = built.words[k];
      std::optional<std::pair<Own, u32>> kept;
      if (const Own own = own_of(e); own != Own::None) kept = std::pair<Own, u32>{own, word};
      const auto entry = i < built.records.size() ? resolve(k, e, built.records[i], kept)
                                                   : a.list_entry(title(k), handle(k), entry_kind(e), reads.has(k), kept);
      if (!entry) {
        built.made = false;
        return false;
      }
      // A kept Place reuses its allocation. Other entries replace it.
      if (entry->constants.size) built.constants.insert_or_assign(k, entry->constants);
      else if (!kept || kept->first != Own::Place || entry->own != Own::Place) built.constants.erase(k);
      changed |= entry->word != word;
      built.words[k] = entry->word;
      built.taken[i] = entry->taken;
      if (entry->lasts == Lasts::Textures && !entry->owed) {
        built.tex_bloom |= (entry->tex_bloom != 0 ? entry->tex_bloom : ~u64{0});
      }
      built.entries[i] = walked(e, *entry);
    }
    built.owe();
    if (changed) {
      const std::optional<std::pair<usize, u64>> placed = a.put(std::span<const u32>(built.words));
      if (!placed) {
        built.made = false;
        return false;
      }
      built.chunk = placed->first;
      built.offset = placed->second;
    }
    built.counts = now;
    if constexpr (requires { a.texture_writes_now(); }) built.tex_writes = a.texture_writes_now();
    return true;
  }
  if (built.counts != now) {
    const bool buf_emptied = built.counts.buffers != now.buffers;
    bool tex_emptied = built.counts.textures != now.textures;
    if (tex_emptied) {
      if constexpr (requires { a.texture_writes_now(); a.texture_writes_bloom(u64{}, u64{}); }) {
        if ((a.texture_writes_bloom(built.tex_writes, a.texture_writes_now()) & built.tex_bloom) == 0) {
          tex_emptied = false;
        }
      }
    }
    const bool opened = built.counts.objects != now.objects;
    if (buf_emptied || tex_emptied) a.add(filled::kEmptied, 1);
    if (opened) a.add(filled::kOpened, 1);
    if (buf_emptied || tex_emptied || opened) {
      for (u32& e : built.entries) {
        const Lasts l = lasts_of(e);
        if ((l == Lasts::Counts && buf_emptied) || (l == Lasts::Textures && tex_emptied) ||
            (l == Lasts::Opening && opened))
          e |= kOwed;
      }
      built.owe();
    }
    built.counts = now;
    if constexpr (requires { a.texture_writes_now(); }) built.tex_writes = a.texture_writes_now();
  }
  if (built.owed == 0) {
    built.found.clear();
    if (stands) {
      a.add(filled::kFound, 1);
      a.add(filled::kSkipped, 1);
    }
    return true;
  }
  u64 worked = 0;
  const auto work = [&](u32 k) {
    const usize i = static_cast<usize>(built.at[k]) - 1;
    const u32 e = built.entries[i];
    ++worked;
    u64 entry_bloom = 0;
    const auto lasts = [&]() -> std::optional<Lasts> {
      if constexpr (requires { a.read_entry_with_taken(title(k), built.words[k], handle(k), entry_kind(e),
                                                       *built.taken[i], entry_bloom); }) {
        if (i < built.taken.size() && built.taken[i]) {
          return a.read_entry_with_taken(title(k), built.words[k], handle(k), entry_kind(e), *built.taken[i],
                                         entry_bloom);
        }
      }
      if constexpr (requires { a.read_entry_with_record_bloom(title(k), built.words[k], handle(k), entry_kind(e),
                                                              *built.records[i], entry_bloom); }) {
        if (i < built.records.size() && built.records[i]) {
          return a.read_entry_with_record_bloom(title(k), built.words[k], handle(k), entry_kind(e), *built.records[i],
                                                entry_bloom);
        }
      } else if constexpr (requires { a.read_entry_with_record(title(k), built.words[k], handle(k), entry_kind(e),
                                                               *built.records[i]); }) {
        if (i < built.records.size() && built.records[i]) {
          return a.read_entry_with_record(title(k), built.words[k], handle(k), entry_kind(e), *built.records[i]);
        }
      }
      return a.read_entry(title(k), built.words[k], handle(k), entry_kind(e));
    }();
    if (lasts) {
      if (*lasts == Lasts::Textures) {
        built.tex_bloom |= (entry_bloom != 0 ? entry_bloom : ~u64{0});
      }
      built.entries[i] = (e & ~(kOwed | u32{3} << kLastsShift)) | static_cast<u32>(*lasts) << kLastsShift;
      built.owed -= 1;
      built.owing[k / 64] &= ~(u64{1} << (k % 64));
    }
  };
  const auto found_bit = [&](u32 k) {
    return k / 64 < built.found.size() && (built.found[k / 64] & u64{1} << (k % 64)) != 0;
  };
  const usize rounds = std::min(built.owing.size(), reads.bits.size());
  for (usize at = 0; at < rounds; ++at) {
    u64 both = built.owing[at] & reads.bits[at] & ~(at < built.found.size() ? built.found[at] : 0);
    while (both != 0) {
      work(static_cast<u32>(at) * 64 + static_cast<u32>(std::countr_zero(both)));
      both &= both - 1;
    }
  }
  for (const u32 k : reads.picks) {
    if (!reads.names(k) && built.owes(k) && !found_bit(k)) work(k);
  }
  built.found.clear();
  if (stands) {
    if (worked == 0) {
      a.add(filled::kFound, 1);
    } else {
      a.add(filled::kWorked, 1);
      a.add(filled::kWorkedEntries, worked);
    }
  }
  return true;
}

// The production walks (draw_lists.cpp), on the state's own lists.
// The list at `at` (a root slot's of graphics or compute, or a persistent
// table's), made empty where there is none yet.
[[nodiscard]] std::unique_ptr<Built>& built_mut(State& state, bool compute, At at);
// The list at `at`, which built_mut has made.
[[nodiscard]] const Built& built_ref(const State& state, bool compute, At at);
[[nodiscard]] std::optional<Lasts> read_entry(State& state, const HostList* list, std::optional<u32> title, u32 word,
                                              u64 handle, ViewKind kind);
[[nodiscard]] std::optional<Place> place(State& state, const HostList* list, usize heap_key,
                                         const descriptor::host::HostHeap& host, usize n);
[[nodiscard]] std::optional<std::pair<usize, u64>> put(State& state, const HostList* list, usize heap_key,
                                                       const descriptor::host::HostHeap& host,
                                                       std::span<const u32> words);
// stand on `heap`'s table `table` (descriptor `first`), as `described` lays
// it out, under `now` (see stand_by).
[[nodiscard]] bool stand(State& state, const HostList* list, const descriptor::host::HostHeap& host,
                         const descriptor::Heap& heap, usize heap_key, bool staged_here, u64 table, u32 first,
                         const Described& described, const Counts& now, const Reads& reads, Built& built);

}  // namespace larp::gpu::draw
