// draw.rs's lists of a table's host view slots built and stood (gpu-draw-6a)
// with the layer's modules. See draw_lists.h.
#include "larp/gpu/draw_lists.h"
#include "larp/gpu/shadow_copy.h"

#include <d3d12.h>

#include <format>
#include <mutex>

#include "larp/core/log.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/draw_entries.h"
#include "larp/gpu/draw_ready.h"
#include "larp/gpu/heapfeed.h"
#include "larp/gpu/host_list.h"
#include "larp/shader/emit/emit.h"

namespace larp::gpu::draw {

namespace {

constexpr const char* kModule = "larp_gpu::draw";

ListsHooks g_lists;

void add(u32 counter, u64 by) {
  if (draw_hooks().tablefill_add != nullptr) draw_hooks().tablefill_add(counter, by);
}

// read_entry's asks.
struct ReadReal {
  const std::array<u64, 4>* pre_record = nullptr;
  std::optional<descriptor::Record> staged_record(u64 handle) const {
    if (pre_record) return descriptor::staged_record_from(descriptor::record_words(*pre_record));
    return descriptor::staged_record(handle);
  }
  std::optional<descriptor::stage::Quick> quick(const descriptor::Record& r) const { return descriptor::stage::quick(r); }
  std::optional<usize> numbered(u32 word) const { return descriptor::stage::numbered(word); }
  const descriptor::stage::Live* live = nullptr;
  std::optional<descriptor::stage::Taken> find(const descriptor::Record& r) const {
    return descriptor::stage::find(r, *live);
  }
  std::optional<Steady> readable_taken(const HostList* list, ViewKind kind, const descriptor::stage::Taken& t) const {
    return draw::readable(list, kind, t.view(), &t);
  }
  std::optional<View> view(u64 handle) const {
    if (pre_record) return descriptor::view_from(descriptor::record_words(*pre_record));
    return descriptor::view(handle);
  }
  bool is_constant(const View& v) const { return std::holds_alternative<descriptor::Constant>(v); }
  std::optional<Steady> readable(const HostList* list, ViewKind kind, const View& v) const {
    return draw::readable(list, kind, v, nullptr);
  }
};

// place's asks: the host list's scratch memory (its buffer an
// ID3D12Resource), the state's single slots, the chunk's raw view.
struct PlaceReal {
  State* state = nullptr;
  const HostList* list = nullptr;
  usize heap_key = 0;
  const descriptor::host::HostHeap* host = nullptr;

  std::optional<ScratchView> scratch_view(u64 len) const {
    return table_scratch_view(list, len);
  }
  void no_scratch() const {
    static std::once_flag flag;
    std::call_once(flag, [] { log_text(Level::Warn, kModule, "draw: dropped, no scratch memory for a stage's table lists"); });
  }
  static usize chunk(const ScratchView& v) noexcept { return reinterpret_cast<usize>(v.buffer.get()); }
  std::optional<u32> single() const {
    return g_lists.single != nullptr ? g_lists.single(*state, heap_key, *host) : std::nullopt;
  }
  static u64 width(const ScratchView& v) { return static_cast<ID3D12Resource*>(v.buffer.get())->GetDesc().Width; }
  void raw_at(u32 view, const ScratchView& v, u64 offset, u64 len) const {
    host->raw_at(view, static_cast<ID3D12Resource*>(v.buffer.get()), offset, len);
  }
};

// stand's asks.
struct StandReal {
  State* state = nullptr;
  const HostList* list = nullptr;
  const descriptor::host::HostHeap* host = nullptr;
  usize heap_key = 0;
  bool staged_here = false;
  u64 fed_start = 0;
  u64 fed_end = 0;
  u32 fed_page_count = 0;
  bool fed_ready = false;
  bool retain_constants = false;

  void init_fast_heap() noexcept {
    retain_constants = shader::emit::table_cbv_limit() != 0;
    if (host == nullptr || list == nullptr) return;
    const auto b = host->heap_view_bounds();
    if (b.last <= b.first) return;
    const heapfeed::Shadow* fed = heapfeed::copy_holding(b.first, 1);
    if (fed == nullptr || !*fed) return;
    auto* const s = static_cast<shadow::Shadow*>(const_cast<void*>(fed->get()));
    if (s->fed() && s->only_held() && !s->is_uploaded() && list->holds_copy_lately(s)) {
      fed_start = b.first;
      fed_end = b.last;
      fed_page_count = b.page_count;
      fed_ready = true;
    }
  }

  static u64 writes(u32 i) { return g_lists.tablefill_writes != nullptr ? g_lists.tablefill_writes(i) : 0; }
  static std::optional<u32> entries(const Described& d, std::vector<u32>& out) {
    return g_lists.tablefill_entries != nullptr ? g_lists.tablefill_entries(d, out) : std::nullopt;
  }
  // Reuse the stripe-checked read for the key and the corresponding entry.
  static std::array<u64, 4> record(u64 handle) {
    return descriptor::capture_slot(handle);
  }
  std::optional<u32> bytes_word(u64 handle) const { return draw::bytes_word(list, *host, handle); }
  std::optional<u32> bytes_word_of(const std::array<u64, 4>& rec) const {
    if (fed_ready) {
      const auto words = descriptor::record_words(rec);
      if (words[0] != descriptor::kViewTag || descriptor::kind_of(words[2]) == descriptor::kConstant) {
        return std::nullopt;
      }
      const descriptor::Record r{words[1], words[2], {words[3], words[4], words[5], words[6], words[7]}};
      const auto carried = descriptor::stage::carried_bytes(r);
      if (!carried) return std::nullopt;
      const auto [at, len] = *carried;
      if (at >= fed_start && at <= fed_end && len <= fed_end - at && ((at - fed_start) & 15) == 0) {
        return larp::shader::emit::shader::kBytesInHeap | static_cast<u32>((at - fed_start) / 16);
      }
    }
    return draw::bytes_word_of(list, *host, rec);
  }
  std::optional<Entry> list_entry(std::optional<u32> title, u64 handle, ViewKind kind, bool read,
                                  std::optional<std::pair<Own, u32>> kept) const {
    if (g_lists.list_entry == nullptr) return std::nullopt;
    return g_lists.list_entry(*state, list, title, *host, heap_key, staged_here, handle, kind, read, kept);
  }
  std::optional<Entry> list_entry_with_record(std::optional<u32> title, u64 handle,
                                              const std::optional<std::array<u64, 4>>& rec, ViewKind kind, bool read,
                                              std::optional<std::pair<Own, u32>> kept) const {
    // Preserve a custom list_entry even when installed over the production hooks.
    if (g_lists.list_entry == &draw::list_entry && rec) {
      if (fed_ready && title) {
        const auto words = descriptor::record_words(*rec);
        if (words[0] == descriptor::kViewTag && descriptor::kind_of(words[2]) == descriptor::kConstant) {
          if (kept && kept->first == Own::Place) {
            return Entry{kept->second, false, Lasts::List, Own::Place};
          }
          const descriptor::ConstantView c = descriptor::constant_of(words[1], words[2]);
          if (c.address != 0 && c.size != 0 && c.address >= fed_start && c.address <= fed_end &&
              c.size <= fed_end - c.address && ((c.address - fed_start) & 15) == 0) {
            const u32 units = shader::emit::constant_pages::mark(
                static_cast<u32>((c.address - fed_start) / 16), fed_page_count);
            if (const auto fn = draw_hooks().host_constants_in_place; fn != nullptr) fn();
            Entry out{larp::shader::emit::shader::kConstantsInHeap | units, false, Lasts::List, Own::Place};
            if (retain_constants) out.constants = {nullptr, 0, c.size};
            return out;
          }
        }
      }
      return draw::list_entry_with_record(*state, list, title, *host, heap_key, staged_here, handle,
                                          &*rec, kind, read, kept);
    }
    return list_entry(title, handle, kind, read, kept);
  }
  std::optional<Lasts> read_entry(std::optional<u32> title, u32 word, u64 handle, ViewKind kind) const {
    return draw::read_entry(*state, list, title, word, handle, kind);
  }
  std::optional<Lasts> read_entry_with_record(std::optional<u32> title, u32 word, u64 handle, ViewKind kind,
                                              const std::array<u64, 4>& saved) const {
    // A custom resolver may have produced its word from a different record.
    if (g_lists.list_entry != &draw::list_entry) return read_entry(title, word, handle, kind);
    ReadReal a;
    a.pre_record = &saved;
    a.live = &state->live;
    return read_entry_by(a, state->seen, list, title, word, handle, kind);
  }
  std::optional<std::pair<usize, u64>> put(std::span<const u32> words) const {
    return draw::put(*state, list, heap_key, *host, words);
  }
  static void add(u32 counter, u64 by) { draw::add(counter, by); }
  // Neo patch 0008 (upstream #3844): the list before is built whole; said
  // once, as the Rust's once! (tracing's fields after the text).
  static void short_before(usize entries, usize records, usize words, usize at, u32 count) {
    static std::once_flag flag;
    std::call_once(flag, [&] {
      log_text(Level::Warn, kModule,
               std::format("descriptor tables: the list before is short of a record, a word or a place for some "
                           "entry; built whole (said once) entries={} records={} words={} at={} count={}",
                           entries, records, words, at, count));
    });
  }
};

}  // namespace

void set_lists_hooks(const ListsHooks& hooks) noexcept { g_lists = hooks; }
const ListsHooks& lists_hooks() noexcept { return g_lists; }

u32 entries_in(const descriptor::Heap& heap, u64 table) noexcept { return entries_to(descriptor::end_of(heap), table); }

std::unique_ptr<Built>& built_mut(State& state, bool compute, At at) {
  if (!at.persistent) return state.table_slots[compute ? 1 : 0][at.index].built;
  auto [val, made] = state.persistent.try_emplace(at.index);
  if (made) {
    if (state.built_pool.empty()) {
      *val = std::make_unique<Built>();
    } else {
      *val = std::move(state.built_pool.back());
      state.built_pool.pop_back();
    }
  }
  return *val;
}

const Built& built_ref(const State& state, bool compute, At at) {
  if (!at.persistent) return *state.table_slots[compute ? 1 : 0][at.index].built;
  return **state.persistent.find(at.index);
}

std::optional<Lasts> read_entry(State& state, const HostList* list, std::optional<u32> title, u32 word, u64 handle,
                                ViewKind kind) {
  ReadReal a;
  a.live = &state.live;
  return read_entry_by(a, state.seen, list, title, word, handle, kind);
}

std::optional<Place> place(State& state, const HostList* list, usize heap_key, const descriptor::host::HostHeap& host,
                           usize n) {
  PlaceReal a{&state, list, heap_key, &host};
  return place_by(a, state.list_views, heap_key, n);
}

std::optional<std::pair<usize, u64>> put(State& state, const HostList* list, usize heap_key,
                                         const descriptor::host::HostHeap& host, std::span<const u32> words) {
  const bool can_dedup = list != nullptr && !words.empty() && words.size() <= 64;
  u64 hash = 0;
  State::WordListDedup::Entry* slot = nullptr;
  if (can_dedup) {
    const u64 id = list->id();
    if (state.word_dedup.list_id != id) {
      state.word_dedup.clear();
      state.word_dedup.list_id = id;
    }
    u64 h = 14695981039346656037ULL ^ static_cast<u64>(heap_key);
    for (const u32 w : words) {
      h ^= w;
      h *= 1099511628211ULL;
    }
    hash = h | u64{1};
    slot = &state.word_dedup.slots[(hash >> 1) & (State::WordListDedup::kSlots - 1)];
    if (slot->hash == hash && slot->heap_key == heap_key && slot->words.size() == words.size() &&
        std::memcmp(slot->words.data(), words.data(), words.size() * sizeof(u32)) == 0) {
      return std::pair<usize, u64>{slot->chunk, slot->offset};
    }
  }
  PlaceReal a{&state, list, heap_key, &host};
  const auto placed = put_by(a, state.list_views, heap_key, words);
  if (placed && slot != nullptr) {
    slot->hash = hash;
    slot->heap_key = heap_key;
    slot->chunk = placed->first;
    slot->offset = placed->second;
    slot->words.assign(words.begin(), words.end());
  }
  return placed;
}

bool stand(State& state, const HostList* list, const descriptor::host::HostHeap& host, const descriptor::Heap& heap,
           usize heap_key, bool staged_here, u64 table, u32 first, const Described& described, const Counts& now,
           const Reads& reads, Built& built) {
  StandReal a{&state, list, &host, heap_key, staged_here};
  a.init_fast_heap();
  StandAt s;
  s.part = state.part;
  s.list = draw_hooks().host_list_id != nullptr ? draw_hooks().host_list_id(list) : 0;
  s.live = state.live.serial();
  s.heap_key = heap_key;
  s.table = table;
  s.first = first;
  s.described = described;
  s.now = now;
  s.in_heap = entries_in(heap, table);
  s.title_null = host.title_null();
  return stand_by(a, s, reads, built);
}

}  // namespace larp::gpu::draw
