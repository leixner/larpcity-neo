// draw.rs's lists of a table's host view slots built and stood (gpu-draw-6a)
// with the layer's modules. See draw_lists.h.
#include "larp/gpu/draw_lists.h"

#include <d3d12.h>

#include <format>
#include <mutex>

#include "larp/core/log.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/draw_entries.h"
#include "larp/gpu/draw_ready.h"
#include "larp/gpu/host_list.h"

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
  mutable u64 last_tex_bloom = 0;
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
    auto s = draw::readable(list, kind, t.view(), &t);
    if (s && s->kind == Steady::Kind::Texture) last_tex_bloom = s->tex_bloom;
    return s;
  }
  std::optional<View> view(u64 handle) const {
    if (pre_record) return descriptor::view_from(descriptor::record_words(*pre_record));
    return descriptor::view(handle);
  }
  bool is_constant(const View& v) const { return std::holds_alternative<descriptor::Constant>(v); }
  std::optional<Steady> readable(const HostList* list, ViewKind kind, const View& v) const {
    auto s = draw::readable(list, kind, v, nullptr);
    if (s && s->kind == Steady::Kind::Texture) last_tex_bloom = s->tex_bloom;
    return s;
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
      return draw::list_entry_with_record(*state, list, title, *host, heap_key, staged_here, handle,
                                          &*rec, kind, read, kept);
    }
    return list_entry(title, handle, kind, read, kept);
  }
  u64 texture_writes_now() const noexcept { return list != nullptr ? list->texture_writes() : 0; }
  u64 texture_writes_bloom(u64 from, u64 to) const noexcept {
    return list != nullptr ? list->texture_writes_bloom(from, to) : ~u64{0};
  }
  std::optional<Lasts> read_entry(std::optional<u32> title, u32 word, u64 handle, ViewKind kind) const {
    return draw::read_entry(*state, list, title, word, handle, kind);
  }
  std::optional<Lasts> read_entry_with_taken(std::optional<u32> title, u32 word, u64 handle, ViewKind kind,
                                             const descriptor::stage::Taken& taken, u64& out_bloom) const {
    if (g_lists.list_entry != &draw::list_entry) return read_entry(title, word, handle, kind);
    if (!title) return Lasts::List;
    if (taken.index() == word) {
      if (const std::optional<usize> n = descriptor::stage::numbered(word)) {
        const bool is_tex = descriptor::host::is_texture_view(taken.view());
        if (state->seen.named.test(*n)) {
          if (const std::optional<Lasts> lasts = state->seen.ready(list, *n, kind, is_tex)) {
            if (*lasts == Lasts::Textures) out_bloom = state->seen.texture_bloom(*n);
            return lasts;
          }
        }
        const std::optional<Steady> steady = draw::readable(list, kind, taken.view(), &taken);
        if (steady && state->seen.named.test(*n)) {
          state->seen.made_ready(list, *n, *steady);
          if (steady->kind == Steady::Kind::Texture) out_bloom = steady->tex_bloom;
          return steady->lasts();
        }
        return std::nullopt;
      }
    }
    return read_entry(title, word, handle, kind);
  }
  std::optional<Lasts> read_entry_with_record_bloom(std::optional<u32> title, u32 word, u64 handle, ViewKind kind,
                                                    const std::array<u64, 4>& saved, u64& out_bloom) const {
    // A custom resolver may have produced its word from a different record.
    if (g_lists.list_entry != &draw::list_entry) return read_entry(title, word, handle, kind);
    ReadReal a;
    a.pre_record = &saved;
    a.live = &state->live;
    const auto lasts = read_entry_by(a, state->seen, list, title, word, handle, kind);
    if (lasts && *lasts == Lasts::Textures) {
      if (a.last_tex_bloom != 0) {
        out_bloom = a.last_tex_bloom;
      } else if (const std::optional<usize> n = descriptor::stage::numbered(word)) {
        out_bloom = state->seen.texture_bloom(*n);
      }
    }
    return lasts;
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
  PlaceReal a{&state, list, heap_key, &host};
  return put_by(a, state.list_views, heap_key, words);
}

bool stand(State& state, const HostList* list, const descriptor::host::HostHeap& host, const descriptor::Heap& heap,
           usize heap_key, bool staged_here, u64 table, u32 first, const Described& described, const Counts& now,
           const Reads& reads, Built& built) {
  StandReal a{&state, list, &host, heap_key, staged_here};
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
