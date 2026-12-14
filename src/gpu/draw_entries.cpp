// draw.rs's entries of a table's list made at a bind (gpu-draw-7a) with the
// layer's modules. See draw_entries.h.
#include "larp/gpu/draw_entries.h"

#include <d3d12.h>

#include <mutex>
#include <variant>

#include "larp/core/log.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/draw_ready.h"
#include "larp/shader/emit/emit.h"

namespace larp::gpu::draw {

namespace {

constexpr const char* kModule = "larp_gpu::draw";

// The host resource of a view made at a single slot of the list's own, held
// by the state (State::held) until the list's submission has run.
HostRef held_ref(descriptor::host::Kept kept) {
  return HostRef(kept.release(), [](void* p) {
    if (p != nullptr) static_cast<ID3D12Resource*>(p)->Release();
  });
}

// The asks of the entries, on the state's slots in `host`.
struct EntriesReal {
  State* state = nullptr;
  const HostList* list = nullptr;
  const descriptor::host::HostHeap* host = nullptr;
  usize heap_key = 0;
  const std::array<u64, 4>* pre_record = nullptr;

  std::optional<u32> dynamic(u32 n) const { return host->dynamic(n); }
  std::optional<u32> single() const { return draw::single(*state, heap_key, *host); }
  void null_raw_at(u32 index) const { host->null_raw_at(index); }
  u32 title_null() const noexcept { return host->title_null(); }
  std::optional<descriptor::Record> staged_record(u64 handle) const {
    if (pre_record) return descriptor::staged_record_from(descriptor::record_words(*pre_record));
    return descriptor::staged_record(handle);
  }
  std::optional<descriptor::stage::Quick> quick(const descriptor::Record& r) const { return descriptor::stage::quick(r); }
  std::optional<usize> numbered(u32 word) const { return descriptor::stage::numbered(word); }
  descriptor::stage::Got take(const descriptor::Record& r) const { return descriptor::stage::take(r, state->live); }
  descriptor::stage::Got take_with_quick(const descriptor::Record& r, const descriptor::stage::Quick* hint) const {
    return descriptor::stage::take_with_quick(r, state->live, hint);
  }
  bool is_texture_view(const View& v) const { return descriptor::host::is_texture_view(v); }
  std::optional<Steady> readable(ViewKind kind, const View& v) const { return draw::readable(list, kind, v, nullptr); }
  std::optional<Steady> readable_taken(ViewKind kind, const descriptor::stage::Taken& t) const {
    return draw::readable(list, kind, t.view(), &t);
  }
  void make_null_for(u32 index, const View& v) const { host->make_null_for(index, v); }
  void make_held(u32 index, const View& v) const {
    descriptor::host::Kept kept = host->make_held(index, v);
    if (kept) state->held.push_back(held_ref(std::move(kept)));
  }
  std::optional<View> view(u64 handle) const {
    if (pre_record) return descriptor::view_from(descriptor::record_words(*pre_record));
    return descriptor::view(handle);
  }
  static bool retain_constants() { return shader::emit::table_cbv_limit() != 0; }
  static std::optional<std::pair<u64, u32>> constant(const View& v) {
    if (const auto* c = std::get_if<descriptor::Constant>(&v)) return std::pair<u64, u32>{c->address, c->size};
    return std::nullopt;
  }
  std::optional<u32> null_constants() const { return draw::null_constants(*state, heap_key, *host); }
  std::optional<Constants> table_constants(u64 address, u32 size) const {
    return draw::table_constants(list, host, state->memo, address, size);
  }
  void raw_at(u32 index, const HostRef& buffer, u64 offset, u64 len) const {
    host->raw_at(index, static_cast<ID3D12Resource*>(buffer.get()), offset, len);
  }
  static void add(u32 counter, u64 by) {
    if (draw_hooks().tablefill_add != nullptr) draw_hooks().tablefill_add(counter, by);
  }
  // halves.rs's counters count in diagnostics builds only.
  static void halves_add(u32, u64) {}
  static void no_view() {
    static std::once_flag flag;
    std::call_once(flag, [] {
      log_text(Level::Warn, kModule, "table entry: one its layout names holds no view, it is given the null slot");
    });
  }
};

}  // namespace

std::optional<u32> single(State& state, usize heap_key, const descriptor::host::HostHeap& host) {
  EntriesReal a{&state, nullptr, &host, heap_key};
  return single_by(a, state.singles, state.dynamic, heap_key);
}

std::optional<u32> null_constants(State& state, usize heap_key, const descriptor::host::HostHeap& host) {
  EntriesReal a{&state, nullptr, &host, heap_key};
  return null_constants_by(a, state.list_views, heap_key);
}

std::optional<u32> view_entry(State& state, const HostList* list, const descriptor::host::HostHeap& host,
                              usize heap_key, u64 handle, ViewKind kind) {
  EntriesReal a{&state, list, &host, heap_key};
  return view_entry_by(a, handle, kind);
}

std::optional<u32> twin_entry(State& state, const HostList* list, const descriptor::host::HostHeap& host,
                              usize heap_key, const descriptor::View& view, const descriptor::View& twin,
                              ViewKind kind) {
  EntriesReal a{&state, list, &host, heap_key};
  return twin_entry_by(a, view, twin, kind);
}

std::optional<Entry> list_entry(State& state, const HostList* list, std::optional<u32> title,
                                const descriptor::host::HostHeap& host, usize heap_key, bool staged_here, u64 handle,
                                ViewKind kind, bool read, std::optional<std::pair<Own, u32>> kept) {
  EntriesReal a{&state, list, &host, heap_key, nullptr};
  return list_entry_by(a, state.seen, list, title, staged_here, handle, kind, read, kept);
}

std::optional<Entry> list_entry_with_record(State& state, const HostList* list, std::optional<u32> title,
                                            const descriptor::host::HostHeap& host, usize heap_key, bool staged_here,
                                            u64 handle, const std::array<u64, 4>* pre_record, ViewKind kind, bool read,
                                            std::optional<std::pair<Own, u32>> kept) {
  EntriesReal a{&state, list, &host, heap_key, pre_record};
  return list_entry_by(a, state.seen, list, title, staged_here, handle, kind, read, kept);
}

void install_entries() noexcept {
  ListsHooks hooks = lists_hooks();
  hooks.list_entry = &list_entry;
  hooks.single = &single;
  hooks.view_entry = &view_entry;
  hooks.twin_entry = &twin_entry;
  set_lists_hooks(hooks);
}

}  // namespace larp::gpu::draw
