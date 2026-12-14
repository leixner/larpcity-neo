// host.rs's HostList (gpu-host-8a): the state a host list keeps of the textures its commands name, the twins it
// holds and copies, and its marks. Every call outside this file goes through HostListCalls.
#include "larp/gpu/host_list.h"

#include <algorithm>
#include <format>

#include "larp/core/hash.h"
#include "larp/core/log.h"
#include "larp/gpu/allocators.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/host_pure.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/submitzones.h"
#include "larp/gpu/perf_flags.h"

namespace larp::gpu::host {
namespace {

std::atomic<const HostListCalls*> g_calls{nullptr};
std::atomic<bool> g_said{false};

const HostListCalls& calls() { return host_list_calls(); }

constexpr const char kTwinsWhole[] =
    "title barriers: one takes a range of a depth texture with a stencil plane into or out of unordered access; the "
    "planes' twins are copied whole, and this one is not (said once; counted)";

// copyback.rs's writes: the states the copy back counts as a write of a texture.
bool copyback_writes(u32 state) {
  constexpr u32 kWriteStates = 0x4 | 0x8 | 0x10 | 0x400 | 0x1000;
  return (state & kWriteStates) != 0;
}

void real_warn(std::string_view, const std::array<u32, 6>& sub) {
  LARP_LOG(Warn, "gpu", kTwinsWhole,
           log_arg("sub", std::format("[{}, {}, {}, {}, {}, {}]", sub[0], sub[1], sub[2], sub[3], sub[4], sub[5])));
}

void barrier(ID3D12GraphicsCommandList* list, std::span<const Transition> t) {
  if (calls().resource_barrier != nullptr) calls().resource_barrier(list, t);
}

}  // namespace

// Defined in host_list_win.cpp (the real ResourceBarrier) and here elsewhere.
void real_resource_barrier(ID3D12GraphicsCommandList* list, std::span<const Transition> barriers);
// The list's other commands (gpu-host-8b), in host_list_win.cpp.
void real_end_event(ID3D12GraphicsCommandList* list);
std::optional<std::string> real_close(ID3D12GraphicsCommandList* list);
void real_set_marker(ID3D12GraphicsCommandList* list, u32 metadata, const u16* text, u32 bytes);
void real_begin_event(ID3D12GraphicsCommandList* list, u32 metadata, const u16* text, u32 bytes);
void real_uav_barrier(ID3D12GraphicsCommandList* list);
void real_copy_buffer_region(ID3D12GraphicsCommandList* list, ID3D12Resource* to, u64 to_at, ID3D12Resource* from,
                             u64 from_at, u64 bytes);
void real_release_list(ID3D12GraphicsCommandList* list);

namespace {

// An allocator's lease as the list holds it.
struct RealLease final : list::HeldLease {
  explicit RealLease(allocators::Lease held) noexcept : lease(std::move(held)) {}
  void closed() noexcept override { lease.closed(); }
  allocators::Lease lease;
};

std::expected<std::unique_ptr<list::HeldLease>, std::string> real_open_allocator(ID3D12GraphicsCommandList* list) {
  auto opened = submitzones::host([&] { return allocators::open(allocators::kDirect, list); });
  if (!opened) return std::unexpected(error_text(error_from_hresult(opened.error())));
  return std::make_unique<RealLease>(std::move(*opened));
}

std::atomic<u64> g_next_id{1};

}  // namespace

u64 fresh_id() noexcept { return g_next_id.fetch_add(1, std::memory_order_relaxed); }


HostListCalls real_host_list_calls() noexcept {
  HostListCalls c;
#ifdef _WIN32
  c.resource_barrier = real_resource_barrier;
#endif
  c.opt_list_reuse = [] { return perf_flags::opt_list_reuse(); };
  c.copyback_writes = copyback_writes;
  c.depth_written = [](const resource::HostTexture& depth) { return barriers::depth_written(depth); };
  c.record_textures = [](ID3D12GraphicsCommandList* list, std::span<const barriers::Texture> textures) {
    barriers::record_textures(list, textures);
  };
  c.warn = real_warn;
#ifdef _WIN32
  c.end_event = real_end_event;
  c.close = real_close;
  c.set_marker = real_set_marker;
  c.begin_event = real_begin_event;
  c.uav_barrier = real_uav_barrier;
  c.copy_buffer_region = real_copy_buffer_region;
  c.release_list = real_release_list;
#endif
  c.open_allocator = real_open_allocator;
  c.fail = [](std::string what) { fail(std::move(what)); };
  c.card_budget_out = [](const list::HostList& list) { list.card_budget_out(); };
  c.scratch_reset = [](const list::HostList& list) { list.scratch_reset(); };
  c.card_constants_reset = [](const list::HostList& list) { list.card_constants_reset(); };
  c.deferred_wrote = [](const list::HostList& list, usize resource,
                       const std::shared_ptr<resource::HostTexture>& copy) { list.note_wrote(resource, copy); };
  c.deferred_empty = [](const list::HostList& list) { return list.deferred_empty(); };
  c.dred_on = [] {
    const auto on = report_hooks().dred_on;
    return on != nullptr && on();
  };
  return c;
}

const HostListCalls& host_list_calls() noexcept {
  const HostListCalls* c = g_calls.load(std::memory_order_acquire);
  if (c != nullptr) return *c;
  static const HostListCalls real = real_host_list_calls();
  return real;
}

void set_host_list_calls(const HostListCalls& c) noexcept {
  HostListCalls merged = real_host_list_calls();
  const auto take = [](auto& into, auto from) {
    if (from != nullptr) into = from;
  };
  take(merged.resource_barrier, c.resource_barrier);
  take(merged.opt_list_reuse, c.opt_list_reuse);
  take(merged.copyback_writes, c.copyback_writes);
  take(merged.depth_written, c.depth_written);
  take(merged.record_textures, c.record_textures);
  take(merged.warn, c.warn);
  take(merged.deferred_wrote, c.deferred_wrote);
  take(merged.deferred_empty, c.deferred_empty);
  take(merged.queries_has_work, c.queries_has_work);
  take(merged.cardzones_own, c.cardzones_own);
  take(merged.query_outside, c.query_outside);
  take(merged.record_twin_copy, c.record_twin_copy);
  take(merged.record_plane_pass, c.record_plane_pass);
  take(merged.end_event, c.end_event);
  take(merged.close, c.close);
  take(merged.set_marker, c.set_marker);
  take(merged.begin_event, c.begin_event);
  take(merged.uav_barrier, c.uav_barrier);
  take(merged.copy_buffer_region, c.copy_buffer_region);
  take(merged.release_list, c.release_list);
  take(merged.open_allocator, c.open_allocator);
  take(merged.fail, c.fail);
  take(merged.dred_on, c.dred_on);
  take(merged.query_close, c.query_close);
  take(merged.query_reset, c.query_reset);
  take(merged.cardzones_close, c.cardzones_close);
  take(merged.zones_reset, c.zones_reset);
  take(merged.cardzones_layer, c.cardzones_layer);
  take(merged.cardzones_layer_close, c.cardzones_layer_close);
  take(merged.card_budget_out, c.card_budget_out);
  take(merged.deferred_at_close, c.deferred_at_close);
  take(merged.deferred_clear, c.deferred_clear);
  take(merged.scratch_reset, c.scratch_reset);
  take(merged.card_constants_reset, c.card_constants_reset);
  take(merged.fill_late_prelude, c.fill_late_prelude);
  take(merged.prelude_list, c.prelude_list);
  // The tables set stay for the process (a few per test run).
  g_calls.store(new HostListCalls(merged), std::memory_order_release);
}

namespace detail {
void reset_list_said() noexcept { g_said.store(false, std::memory_order_relaxed); }
}  // namespace detail

}  // namespace larp::gpu::host

namespace larp::gpu::list {

namespace {

using host::calls;

usize key(const void* p) { return static_cast<usize>(reinterpret_cast<uptr>(p)); }

// The list's Named of `copy`, made where it has none (the caller holds named_mu).
Named& named_of(FlatMap<usize, Named>& named, const std::shared_ptr<resource::HostTexture>& copy) {
  auto [val, made] = named.try_emplace(key(copy.get()));
  if (made) val->copy = copy;
  return *val;
}

}  // namespace

bool HostList::uses(object::This resource, const std::shared_ptr<resource::HostTexture>& copy, u32 wanted) const {
  const host::HostListCalls& c = calls();
  const u32 legal = host::legal_for(copy->flags(), wanted);
  if (copy->rest().has_value()) own_use(copy, wanted);
  if (c.copyback_writes(legal) && c.deferred_wrote != nullptr) c.deferred_wrote(*this, key(resource), copy);
  // (By what the title asks: unordered access to a depth texture, which its host copy's flags do not allow, writes
  // its twin.)
  const bool write = (wanted & host::WRITE_STATES) != 0;
  const u32 cls = host::use_class(wanted);
  u32 before = 0;
  {
    OwnerLock lock(named_mu);
    Named& n = named_of(named, copy);
    before = std::exchange(n.last, cls);
    if (before != cls) n.seen = 0;
    n.seen |= wanted;
    n.write |= write;
  }
  if (before == cls) return false;
  uses_changed.fetch_add(1, std::memory_order_relaxed);
  // (A texture the list names first has no draw of the list that made it readable.)
  if (write && before != 0) {
    const u64 seq = texture_writes_.fetch_add(1, std::memory_order_relaxed);
    texture_write_ring_[seq & 63].store(host::texture_bloom_bit(copy.get()), std::memory_order_relaxed);
  }
  return true;
}

u64 HostList::texture_writes() const noexcept { return texture_writes_.load(std::memory_order_relaxed); }

u64 HostList::texture_writes_bloom(u64 from, u64 to) const noexcept {
  if (to <= from) return 0;
  if (to - from > 64) return ~u64{0};
  u64 mask = 0;
  for (u64 i = from; i < to; ++i) {
    mask |= texture_write_ring_[i & 63].load(std::memory_order_relaxed);
  }
  return mask;
}

std::pair<u64, u64> HostList::uses_key() const noexcept {
  return {id(), uses_changed.load(std::memory_order_relaxed)};
}

void HostList::stated(const std::shared_ptr<resource::HostTexture>& copy, const std::array<u32, 6>& sub, u32 layout,
                      bool written) const {
  {
    OwnerLock lock(named_mu);
    named_of(named, copy).write |= written;
  }
  OwnerLock lock(entries_mu);
  entries.push_back(Stated{copy, sub, layout});
}

void HostList::layouts_submitted() const {
  std::lock_guard lock(entries_mu);
  for (const Stated& e : entries) e.copy->stated(e.sub, e.layout);
}

std::optional<u32> HostList::layout_now(const resource::HostTexture& copy) const {
  if (copy.shape() != std::array<u32, 3>{1, 1, 1}) return std::nullopt;
  const auto layouts = copy.layouts();
  if (layouts.empty()) return std::nullopt;
  u32 layout = layouts.front().second;
  std::lock_guard lock(entries_mu);
  for (const Stated& e : entries) {
    if (e.copy.get() == &copy) layout = e.layout;
  }
  return layout;
}

void HostList::own_use(const std::shared_ptr<resource::HostTexture>& copy, u32 wanted) const {
  const std::optional<u32> rest = copy->rest();
  if (!rest) return;
  const u32 legal = host::legal_for(copy->flags(), wanted);
  const u32 to = (legal & ~*rest) == 0 ? *rest : legal;
  u32 from = 0;
  {
    std::lock_guard lock(away_mu);
    usize at = away.size();
    for (usize i = 0; i < away.size(); ++i) {
      if (away[i].first.get() == copy.get()) {
        at = i;
        break;
      }
    }
    const bool found = at < away.size();
    from = found ? away[at].second : *rest;
    if (from == to) return;
    if (found && to == *rest) {
      // swap_remove.
      if (at + 1 != away.size()) away[at] = std::move(away.back());
      away.pop_back();
    } else if (found) {
      away[at].second = to;
    } else {
      away.emplace_back(copy, to);
      has_away.store(true, std::memory_order_relaxed);
    }
  }
  const host::Transition t{copy->texture, from, to};
  host::barrier(list, std::span(&t, 1));
}

void HostList::own_back() const {
  if (calls().opt_list_reuse() && !has_away.exchange(false, std::memory_order_relaxed)) return;
  std::vector<std::pair<std::shared_ptr<resource::HostTexture>, u32>> taken;
  {
    std::lock_guard lock(away_mu);
    taken.swap(away);
  }
  std::vector<host::Transition> barriers;
  for (const auto& [copy, state] : taken) {
    const std::optional<u32> rest = copy->rest();
    if (rest) barriers.push_back(host::Transition{copy->texture, state, *rest});
  }
  if (!barriers.empty()) host::barrier(list, barriers);
}

void HostList::holds_twin(const std::shared_ptr<resource::Twin>& twin) const {
  std::lock_guard lock(twins_mu);
  twins.try_emplace(key(twin.get()), twin);
}

bool HostList::twin_copy(const std::shared_ptr<resource::HostTexture>& depth, const std::shared_ptr<resource::Twin>& twin,
                         const std::array<u32, 6>& sub, bool colour) const {
  constexpr u32 kUnorderedAccess = 0x8;
  constexpr u32 kCopyDest = 0x400;
  constexpr u32 kCopySource = 0x800;
  const host::HostListCalls& c = calls();
  if (twin->through != nullptr && sub != barriers::kWhole) {
    if (!host::g_said.exchange(true, std::memory_order_relaxed)) c.warn(host::kTwinsWhole, sub);
    return false;
  }
  holds_twin(twin);
  if (!colour) {
    std::lock_guard lock(named_mu);
    named_of(named, depth).write = true;
  }
  if (c.cardzones_own != nullptr) c.cardzones_own(*this, "layer: depth textures and their twins");
  own_use(twin->colour, colour ? kCopyDest : kCopySource);
  if (c.record_twin_copy != nullptr) c.record_twin_copy(list, depth, twin, sub, colour);
  own_use(twin->colour, kUnorderedAccess);
  return true;
}

void HostList::twin_in(const std::shared_ptr<resource::HostTexture>& depth, const std::shared_ptr<resource::Twin>& twin,
                       const std::array<u32, 6>& sub) const {
  (void)twin_copy(depth, twin, sub, true);
}

void HostList::twin_out(const std::shared_ptr<resource::HostTexture>& depth,
                        const std::shared_ptr<resource::Twin>& twin, const std::array<u32, 6>& sub) const {
  constexpr u32 kUnorderedAccess = 0x8;
  constexpr u32 kPixelShaderResource = 0x80;
  if (!twin_copy(depth, twin, sub, false)) return;
  if (twin->plane == nullptr) return;
  const std::shared_ptr<resource::HostTexture>& plane = twin->plane;
  const host::HostListCalls& c = calls();
  const std::function<void()> pass = [&] {
    const std::array<barriers::Texture, 2> written = c.depth_written(*depth);
    c.record_textures(list, std::span(&written[0], 1));
    own_use(plane, kPixelShaderResource);
    if (c.record_plane_pass != nullptr) c.record_plane_pass(list, depth->texture, plane->texture);
    own_use(plane, kUnorderedAccess);
    c.record_textures(list, std::span(&written[1], 1));
  };
  if (c.query_outside != nullptr) {
    c.query_outside(*this, pass);
  } else {
    pass();
  }
  pass_state.store(true, std::memory_order_relaxed);
}

bool HostList::pass_state_left() const noexcept {
  return pass_state.load(std::memory_order_relaxed) && pass_state.exchange(false, std::memory_order_relaxed);
}

void HostList::mark(Repeat repeat) const noexcept {
  const u8 bits = static_cast<u8>(static_cast<u8>(repeat.syncs) | (static_cast<u8>(repeat.again) << 1) |
                                  (static_cast<u8>(repeat.worked) << 2));
  repeat_.store(bits, std::memory_order_relaxed);
}

Repeat HostList::repeat() const noexcept {
  const u8 bits = repeat_.load(std::memory_order_relaxed);
  return Repeat{(bits & 1) != 0, (bits & 2) != 0, (bits & 4) != 0};
}

void HostList::mark_hudless(u64 id) const noexcept { hudless_.store(id, std::memory_order_relaxed); }
u64 HostList::hudless() const noexcept { return hudless_.load(std::memory_order_relaxed); }
u64 HostList::take_hudless() const noexcept { return hudless_.exchange(0, std::memory_order_relaxed); }

void HostList::noted_barrier() const noexcept { has_barrier.store(true, std::memory_order_relaxed); }

void HostList::note_rt_read() const noexcept {
  rt_read.store(true, std::memory_order_relaxed);
  dirty.store(true, std::memory_order_relaxed);
}

void HostList::note_rt_write() const noexcept {
  rt_write.store(true, std::memory_order_relaxed);
  dirty.store(true, std::memory_order_relaxed);
}

bool HostList::untouched() const {
  if (rt_read.load(std::memory_order_relaxed) || rt_write.load(std::memory_order_relaxed)) return false;
  const host::HostListCalls& c = calls();
  if (c.deferred_empty != nullptr && !c.deferred_empty(*this)) return false;
  std::lock_guard lock(named_mu);
  return named.empty();
}

bool HostList::skippable_after_steps() const {
  if (rt_read.load(std::memory_order_relaxed) || rt_write.load(std::memory_order_relaxed)) return false;
  const host::HostListCalls& c = calls();
  if (has_barrier.load(std::memory_order_relaxed)) return false;
  if (c.queries_has_work != nullptr && c.queries_has_work(*this)) return false;
  std::lock_guard lock(named_mu);
  return named.empty();
}

void HostList::used_pipeline(std::string_view name) const {
  constexpr usize linear = 8;
  const auto hash = [](std::string_view text) {
    return fast64(std::span<const u8>(reinterpret_cast<const u8*>(text.data()), text.size()));
  };
  OwnerLock lock(pipelines_mu);
  const auto present = [&] { return std::find(pipelines.begin(), pipelines.end(), name) != pipelines.end(); };
  // Small lists avoid the index altogether. Build it on the ninth distinct name.
  if (pipeline_hashes.empty()) {
    if (present()) return;
    if (pipelines.size() < linear) {
      pipelines.emplace_back(name);
      return;
    }
    pipeline_hashes.reserve(2 * linear);
    for (usize i = 0; i < pipelines.size(); ++i) pipeline_hashes.try_emplace(hash(pipelines[i]), i);
  }
  const u64 h = hash(name);
  if (const usize* seen = pipeline_hashes.find(h)) {
    // One entry per hash. For a collision, compare against all owned names.
    if (pipelines[*seen] != name && !present()) pipelines.emplace_back(name);
    return;
  }
  pipelines.emplace_back(name);
  pipeline_hashes.try_emplace(h, pipelines.size() - 1);
}

std::set<std::string, std::less<>> HostList::pipeline_names() const {
  std::lock_guard lock(pipelines_mu);
  return {pipelines.begin(), pipelines.end()};
}

// ---- gpu-host-8b: opening, closing, release, the prelude, markers ----

namespace {

// pix.rs's METADATA_UNICODE, and marker's UNICODE.
constexpr u32 kMetadataUnicode = 0;
// pix::wire::MAX_OUTPUT_CHARS.
constexpr usize kMaxOutputChars = 1024;
// The prelude's barrier of its scratch chunks: copy destination to generic read.
constexpr u32 kCopyDest = 0x400;
constexpr u32 kGenericRead = 0xAC3;

// `text` as UTF-16 (str::encode_utf16) with a NUL after it; `pix`: as pix::with_utf16_nul, its NULs left out and
// at most MAX_OUTPUT_CHARS units before the NUL (a pair may be cut, as there). A byte that is not UTF-8 (a Rust
// str has none) is U+FFFD.
std::vector<u16> utf16(std::string_view text, bool pix) {
  std::vector<u16> out;
  out.reserve(text.size() + 1);
  const auto put = [&](u32 unit) {
    if (pix && (unit == 0 || out.size() >= kMaxOutputChars)) return;
    out.push_back(static_cast<u16>(unit));
  };
  usize i = 0;
  while (i < text.size()) {
    const u32 b = static_cast<u8>(text[i]);
    usize n = 1;
    u32 cp = b;
    if (b >= 0xF0 && b < 0xF8) {
      n = 4;
      cp = b & 0x07;
    } else if (b >= 0xE0) {
      n = 3;
      cp = b & 0x0F;
    } else if (b >= 0xC0) {
      n = 2;
      cp = b & 0x1F;
    } else if (b >= 0x80) {
      cp = 0xFFFD;
    }
    if (n > 1 && (b >= 0xF8 || i + n > text.size())) {
      n = 1;
      cp = 0xFFFD;
    }
    for (usize k = 1; k < n; ++k) cp = (cp << 6) | (static_cast<u8>(text[i + k]) & 0x3F);
    i += n;
    if (cp >= 0x10000) {
      const u32 v = cp - 0x10000;
      put(0xD800 + (v >> 10));
      put(0xDC00 + (v & 0x3FF));
    } else {
      put(cp);
    }
  }
  out.push_back(0);
  return out;
}

bool dred(const host::HostListCalls& c) { return c.dred_on != nullptr && c.dred_on(); }

}  // namespace

HostList::~HostList() {
#ifdef _WIN32
  if (recording) async_lane::restore(*recording, list, list7);
#endif
  if (owns_list && calls().release_list != nullptr) {
    if (list != nullptr) calls().release_list(list);
    if (list7 != nullptr) calls().release_list(reinterpret_cast<ID3D12GraphicsCommandList*>(list7));
  }
  let_go_scratch();
  if (prelude_list != nullptr && calls().release_list != nullptr) calls().release_list(prelude_list);
  if (behind_list != nullptr && calls().release_list != nullptr) calls().release_list(behind_list);
  {
    std::lock_guard lock(leases_mu);
    for (auto& lease : leases) lease.reset();
  }
  let_go_budget();
}

void HostList::close() const {
  const host::HostListCalls& c = calls();
  if (c.query_close != nullptr) c.query_close(*this);
  if (c.card_budget_out != nullptr) c.card_budget_out(*this);
  // The fills held for the close, on the thread that closes the list.
  if (c.deferred_at_close != nullptr) {
    std::lock_guard lock(deferred_mu);
    c.deferred_at_close(*this);
  }
  // After everything else the list records.
  own_back();
  if (c.cardzones_close != nullptr) c.cardzones_close(*this);
  const u32 open = pix_depth_.exchange(0, std::memory_order_relaxed);
  for (u32 i = 0; i < open; ++i) {
    if (c.end_event != nullptr) c.end_event(list);
  }
  if (c.close != nullptr) {
    if (const std::optional<std::string> e = c.close(list)) {
      c.fail(std::format("a host command list did not close ({}): a command recorded into it was invalid", *e));
      return;
    }
  }
#ifdef _WIN32
  if (recording) async_lane::restore(*recording, list, list7);
#endif
  closed_side(kLeaseList);
}

void HostList::reset() const {
  alive.used();
  if (!calls().opt_list_reuse() || dirty.load(std::memory_order_relaxed)) clear();
  open();
}

void HostList::open() const {
  if (const std::optional<std::string> e = open_side(kLeaseList, list)) {
    calls().fail(std::format("a host command list did not reset ({})", *e));
  }
}

void HostList::release() const {
  clear();
  std::lock_guard lock(leases_mu);
  for (auto& lease : leases) lease.reset();
}

bool HostList::released() const {
  std::lock_guard lock(leases_mu);
  return leases[kLeaseList] == nullptr;
}

std::optional<std::string> HostList::open_side(usize side, ID3D12GraphicsCommandList* side_list) const {
  std::lock_guard lock(leases_mu);
  leases[side].reset();
  auto lease = calls().open_allocator(side_list);
  if (!lease) return std::move(lease.error());
  leases[side] = std::move(*lease);
  if (side == kLeaseList) dirty.store(true, std::memory_order_relaxed);
  return std::nullopt;
}

void HostList::closed_side(usize side) const {
  std::lock_guard lock(leases_mu);
  if (leases[side] != nullptr) leases[side]->closed();
}

void HostList::clear() const {
  const host::HostListCalls& c = calls();
  alive.used();
  id_.store(host::fresh_id(), std::memory_order_relaxed);
  {
    std::lock_guard lock(deferred_mu);
    if (c.deferred_clear != nullptr) c.deferred_clear(*this);
    deferred.clear();
    for (auto& held : held_lately) held.store(0, std::memory_order_relaxed);
  }
  if (c.query_reset != nullptr) c.query_reset(*this);
  if (c.zones_reset != nullptr) c.zones_reset(*this);
  {
    std::lock_guard lock(named_mu);
    named.clear_bounded(host::kKeepBytes);
  }
  {
    std::lock_guard lock(entries_mu);
    entries.clear();
  }
  {
    std::lock_guard lock(away_mu);
    away.clear();
  }
  has_away.store(false, std::memory_order_relaxed);
  has_barrier.store(false, std::memory_order_relaxed);
  dirty.store(false, std::memory_order_relaxed);
  rt_read.store(false, std::memory_order_relaxed);
  rt_write.store(false, std::memory_order_relaxed);
  {
    std::lock_guard lock(twins_mu);
    twins.clear();
  }
  pass_state.store(false, std::memory_order_relaxed);
  {
    std::lock_guard lock(pipelines_mu);
    pipeline_hashes.clear_bounded(host::kKeepBytes);
    if (pipelines.capacity() > host::kKeepBytes / sizeof(std::string))
      std::vector<std::string>().swap(pipelines);
    else
      pipelines.clear();
  }
  {
    std::lock_guard lock(card_reads_mu);
    card_reads.clear();
  }
  repeat_.store(0, std::memory_order_relaxed);
  hudless_.store(0, std::memory_order_relaxed);
  // Every submission of the list has run: the buffer is free, and in the common state again.
  if (c.card_constants_reset != nullptr) c.card_constants_reset(*this);
  {
    std::lock_guard lock(notes_mu);
    notes.clear();
  }
  pix_depth_.store(0, std::memory_order_relaxed);
  // Nothing reads its scratch memory any more, and the next list to ask takes it.
  if (c.scratch_reset != nullptr) c.scratch_reset(*this);
}

ID3D12GraphicsCommandList* HostList::prelude(PreludeNotes& noted) const {
  const host::HostListCalls& c = calls();
  std::vector<CardFill> fills;
  {
    std::lock_guard lock(card_fills_mu);
    fills.swap(card_fills);
  }
  for (const CardFill& f : fills) noted.read.push_back(key(f.copy.get()));
  if (fills.empty()) return nullptr;
  std::call_once(prelude_once, [&] { prelude_list = c.prelude_list != nullptr ? c.prelude_list() : nullptr; });
  ID3D12GraphicsCommandList* const side = prelude_list;
  if (side == nullptr) {
    c.fail("no host list for a prelude");
    return nullptr;
  }
  // The prelude's last submission has finished (the list's has); the buffers are live.
  std::optional<std::string> e = open_side(kLeasePrelude, side);
  if (!e) {
    if (c.cardzones_layer != nullptr) c.cardzones_layer(side, false, "layer: preludes");
    // Behind what the flights' shaders wrote to the copies, into the scratch (in the common state, taken to the
    // copy state by the copy), which the list's draws then read.
    if (c.fill_late_prelude != nullptr) c.fill_late_prelude();
    if (c.uav_barrier != nullptr) c.uav_barrier(side);
    std::vector<ID3D12Resource*> chunks;
    for (const CardFill& f : fills) {
      if (c.copy_buffer_region != nullptr) {
        c.copy_buffer_region(side, f.chunk, f.at, static_cast<ID3D12Resource*>(f.copy->buffer.get()), f.from, f.len);
      }
      if (std::ranges::find(chunks, f.chunk) == chunks.end()) chunks.push_back(f.chunk);
    }
    std::vector<host::Transition> read;
    read.reserve(chunks.size());
    for (ID3D12Resource* chunk : chunks) read.push_back(host::Transition{chunk, kCopyDest, kGenericRead});
    host::barrier(side, read);
    if (c.cardzones_layer_close != nullptr) c.cardzones_layer_close(side);
    if (c.close != nullptr) e = c.close(side);
  }
  if (e) {
    c.fail(std::format("a host prelude did not record ({})", *e));
    return nullptr;
  }
  closed_side(kLeasePrelude);
  // The copies are held by the list's steps until it is reset.
  return side;
}

ID3D12GraphicsCommandList* HostList::record_behind(
    const std::function<void(ID3D12GraphicsCommandList*)>& record) const {
  const host::HostListCalls& c = calls();
  std::call_once(behind_once, [&] { behind_list = c.prelude_list != nullptr ? c.prelude_list() : nullptr; });
  ID3D12GraphicsCommandList* const side = behind_list;
  if (side == nullptr) return nullptr;
  // As for the prelude, the list is not executing: a host list is submitted again only once its last submission
  // has run.
  std::optional<std::string> e = open_side(kLeaseBehind, side);
  if (!e) {
    if (c.cardzones_layer != nullptr) c.cardzones_layer(side, false, "layer: copies back behind the lists");
    record(side);
    if (c.cardzones_layer_close != nullptr) c.cardzones_layer_close(side);
    if (c.close != nullptr) e = c.close(side);
  }
  if (e) {
    c.fail(std::format("a host list of texture copies back did not record ({})", *e));
    return nullptr;
  }
  closed_side(kLeaseBehind);
  return side;
}

void HostList::note_program(std::string (*what)(const void* context), const void* context) const {
  if (dred(calls())) marker(what(context), std::nullopt);
}

void HostList::marker(std::string what, std::optional<std::pair<u64, u64>> range) const {
  const host::HostListCalls& c = calls();
  const std::vector<u16> text = utf16(what, false);
  // An open list; the marker is copied when recorded.
  if (c.set_marker != nullptr) c.set_marker(list, kMetadataUnicode, text.data(), 2 * static_cast<u32>(text.size()));
  std::lock_guard lock(notes_mu);
  notes.emplace_back(std::move(what), range);
}

void HostList::pix_set_marker(std::string_view name) const {
  const host::HostListCalls& c = calls();
  // Held across the marker, as the Rust's guard is.
  std::unique_lock<std::mutex> noting;
  const bool on = dred(c);
  if (on) noting = std::unique_lock(notes_mu);
  std::string text = on ? std::format("pix: {}", name) : std::string(name);
  const std::vector<u16> wide = utf16(text, true);
  if (c.set_marker != nullptr) c.set_marker(list, kMetadataUnicode, wide.data(), static_cast<u32>(wide.size() * 2));
  if (on) notes.emplace_back(std::move(text), std::nullopt);
}

void HostList::pix_begin_event(std::string_view name) const {
  const host::HostListCalls& c = calls();
  const std::vector<u16> wide = utf16(name, true);
  if (c.begin_event != nullptr) c.begin_event(list, kMetadataUnicode, wide.data(), static_cast<u32>(wide.size() * 2));
  pix_depth_.fetch_add(1, std::memory_order_relaxed);
}

void HostList::pix_end_event() const {
  u32 depth = pix_depth_.load(std::memory_order_relaxed);
  while (depth != 0) {
    if (pix_depth_.compare_exchange_weak(depth, depth - 1, std::memory_order_relaxed)) {
      if (calls().end_event != nullptr) calls().end_event(list);
      return;
    }
  }
}

}  // namespace larp::gpu::list
