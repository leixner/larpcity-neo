// staging.rs and heapfeed.rs: their own tests, the feed over upload memory
// that is plain memory, and the arenas over upload buffers of the host's
// device.
#include "larp/gpu/draw.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/shadow_copy.h"

#include <windows.h>
#include <d3d12.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "check.h"
#include "larp/gpu/heapfeed.h"
#include "larp/gpu/list.h"
#include "larp/gpu/perf_flags.h"
#include "larp/gpu/queue.h"
#include "larp/gpu/staging.h"

using namespace larp;
namespace hf = larp::gpu::heapfeed;
namespace hd = larp::gpu::heapfeed::detail;
namespace st = larp::gpu::staging;

namespace {

using Range = std::pair<usize, usize>;

std::vector<Range> old_outside(usize from, usize to, const std::vector<Range>& skip) {
  std::vector<Range> out;
  usize at = from;
  for (const auto& [a, b] : skip) {
    if (!(a < to && b > from)) continue;
    if (a > at) out.emplace_back(at, a);
    at = std::max(at, b);
  }
  if (at < to) out.emplace_back(at, to);
  return out;
}

std::vector<Range> all(const hd::OutsidePieces& pieces) {
  std::vector<Range> out;
  for (usize i = 0; i < pieces.size(); ++i) out.push_back(pieces[i]);
  return out;
}

// Upload memory that is plain memory: no host object, the mapping a block of
// ours.
std::vector<void*> g_blocks;
// The arenas among them in the order made (an arena's index, while none is trimmed), and the buffers of their own.
std::vector<const u8*> g_arena_blocks, g_own_blocks;
std::atomic<u64> g_finished{0};
bool g_no_memory = false;
int g_sent = 0;
u64 g_sent_bytes = 0;
int g_retired = 0;
bool g_times = false;
const u8* g_title = nullptr;
std::vector<u8>* g_card = nullptr;

st::StagingHooks plain_staging() {
  st::StagingHooks hooks;
  hooks.host_finished = [] { return g_finished.load(); };
  hooks.host_upload_buffer = [](u64 bytes, ID3D12Resource** buffer, u8** data) {
    if (g_no_memory) return false;
    *buffer = nullptr;
    *data = static_cast<u8*>(std::malloc(bytes));
    g_blocks.push_back(*data);
    (bytes == st::kArena ? g_arena_blocks : g_own_blocks).push_back(*data);
    return *data != nullptr;
  };
  return hooks;
}

void free_blocks() {
  for (void* block : g_blocks) std::free(block);
  g_blocks.clear();
  g_arena_blocks.clear();
  g_own_blocks.clear();
}

hf::HeapfeedHooks plain_feed() {
  hf::HeapfeedHooks hooks;
  hooks.titleviews_shown = [](usize, usize) { return true; };
  hooks.safecopy_copy_known = [](const u8* src, u8* dst, usize len) {
    std::memcpy(dst, src, len);
    return true;
  };
  hooks.cardzones_times = [] { return g_times; };
  hooks.host_copy_send = [](u64, ID3D12Resource*, std::span<const hf::Queued> copies) {
    ++g_sent;
    for (const hf::Queued& q : copies) g_sent_bytes += q.len;
  };
  hooks.host_retire = [](ID3D12Resource* buffer) {
    CHECK(buffer == nullptr);
    ++g_retired;
  };
  return hooks;
}

struct GapReadCtx {
  std::vector<u8>* mem = nullptr;
  std::vector<std::pair<u64, u64>>* reads = nullptr;
};

void gap_test_read(void* ptr, u64 at, u8* dst, usize len) {
  auto* ctx = static_cast<GapReadCtx*>(ptr);
  if (ctx->reads != nullptr) ctx->reads->emplace_back(at, at + len);
  std::memcpy(dst, ctx->mem->data() + at, len);
}

void gap_test_none(void*, u64, u8*, usize) { std::abort(); }

ID3D12Device* g_device = nullptr;

bool host_device() {
  if (g_device != nullptr) return true;
  const HMODULE module = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (module == nullptr) return false;
  using Create = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
  const auto create = reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(module, "D3D12CreateDevice")));
  if (create == nullptr) return false;
  return SUCCEEDED(create(nullptr, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&g_device))) &&
         g_device != nullptr;
}

}  // namespace

TEST(gpu_staging_a_spare_waits_for_every_piece_and_its_last_submission) {
  st::detail::Usage usage{1, 12, std::nullopt};
  CHECK(!usage.expired(12, 0));
  CHECK(!usage.expired(12, st::kIdleMs));
  usage.waiting = 0;
  usage.sent_in = 14;
  CHECK(!usage.expired(13, 2 * st::kIdleMs));
  const u64 idle_since = 3 * st::kIdleMs;
  CHECK(!usage.expired(14, idle_since));
  CHECK(!usage.expired(14, idle_since + st::kIdleMs - 1));
  CHECK(usage.expired(14, idle_since + st::kIdleMs));
}

// (The release's test of this needs a device; here upload memory is plain
// memory, and the test below runs it on the host's device too.)
static void trimming_a_spare_preserves_the_indices_of_queued_uploads(bool objects) {
  st::Staging staging("test upload", [](bool, u64) {});
  const auto make = [] {
    auto made = st::Want{st::kArenaPieceMost, false, "test upload", [](bool, u64) {}}.make();
    return made;
  };
  auto made_first = make();
  REQUIRE(made_first.has_value());
  auto first = staging.cut_with(st::kArenaPieceMost, std::move(*made_first));
  REQUIRE(first.has_value());
  for (u64 i = 1; i < st::kArena / st::kArenaPieceMost; ++i) {
    auto piece = staging.cut(st::kArenaPieceMost);
    REQUIRE(piece.has_value());
    CHECK(piece->offset == i * st::kArenaPieceMost && piece->data == first->data + piece->offset);
    staging.taken(piece->arena, 7);
  }
  // No room and none free: an arena is wanted.
  const auto none = staging.cut(st::kArenaPieceMost);
  CHECK(!none.has_value() && !none.error().own && none.error().len == st::kArenaPieceMost);
  auto made_active = make();
  REQUIRE(made_active.has_value());
  auto active = staging.cut_with(st::kArenaPieceMost, std::move(*made_active));
  REQUIRE(active.has_value());
  CHECK((first->arena == std::optional<usize>(0)));
  CHECK((active->arena == std::optional<usize>(1)));

  CHECK(staging.trim(7, st::kIdleMs).empty());
  staging.taken(first->arena, 8);
  CHECK(staging.trim(7, st::kIdleMs * 2).empty());
  CHECK(staging.trim(8, st::kIdleMs * 3).empty());
  const std::vector<st::Kept> released = staging.trim(8, st::kIdleMs * 4);
  REQUIRE(released.size() == 1);
  CHECK(released[0].get() == first->buffer.get() && (released[0].get() != nullptr) == objects);
  CHECK(staging.arena(0) == nullptr);
  staging.taken(active->arena, 9);
  auto made_third = make();
  REQUIRE(made_third.has_value());
  CHECK(staging.cut_with(st::kArenaPieceMost, std::move(*made_third)).has_value());
  CHECK(staging.arenas() == 2);
  CHECK(staging.arena(1)->usage.sent_in == 9);

  // A buffer of its own: over the most an arena gives, wanted and cut whole;
  // one made for a shorter piece, or an arena for a piece over the most, is
  // handed back.
  auto big = staging.cut(st::kArenaPieceMost + 1);
  REQUIRE(!big.has_value() && big.error().own);
  std::optional<st::Made> own = big.error().make();
  REQUIRE(own.has_value());
  CHECK(own->own && own->len == st::kArenaPieceMost + 1);
  auto longer = staging.cut_from(st::kArenaPieceMost + 2, own);
  CHECK(!longer.has_value() && longer.error().own && own.has_value());
  auto whole = staging.cut_from(st::kArenaPieceMost + 1, own);
  REQUIRE(whole.has_value());
  CHECK(!whole->arena.has_value() && whole->offset == 0 && !own.has_value());
  std::optional<st::Made> spare = make();
  REQUIRE(spare.has_value());
  CHECK(!staging.cut_from(st::kArenaPieceMost + 1, spare).has_value() && spare.has_value());
  CHECK(staging.arenas() == 2);
}

TEST(gpu_staging_trimming_a_spare_preserves_the_indices_of_queued_uploads) {
  const st::StagingHooks before = st::staging_hooks();
  // With no host nothing is made.
  st::set_staging_hooks({});
  const st::Want nothing{16, false, "test upload", [](bool, u64) {}};
  CHECK(!nothing.make().has_value());
  g_finished = 0;
  st::set_staging_hooks(plain_staging());
  trimming_a_spare_preserves_the_indices_of_queued_uploads(false);
  free_blocks();
  if (!host_device()) {
    std::printf("  (no host D3D12 device: the upload arenas not tested on upload buffers)\n");
  } else {
    static int named;
    named = 0;
    st::StagingHooks hooks;
    hooks.host_upload_buffer = [](u64 bytes, ID3D12Resource** buffer, u8** data) {
      D3D12_HEAP_PROPERTIES heap{};
      heap.Type = D3D12_HEAP_TYPE_UPLOAD;
      D3D12_RESOURCE_DESC d{};
      d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
      d.Width = bytes;
      d.Height = 1;
      d.DepthOrArraySize = 1;
      d.MipLevels = 1;
      d.SampleDesc.Count = 1;
      d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
      if (FAILED(g_device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                                   __uuidof(ID3D12Resource), reinterpret_cast<void**>(buffer))))
        return false;
      void* mapped = nullptr;
      if (FAILED((*buffer)->Map(0, nullptr, &mapped))) {
        (*buffer)->Release();
        return false;
      }
      *data = static_cast<u8*>(mapped);
      return true;
    };
    hooks.host_name = [](ID3D12Resource* buffer, std::string_view name) {
      CHECK(buffer != nullptr && name == "test upload");
      ++named;
    };
    st::set_staging_hooks(hooks);
    trimming_a_spare_preserves_the_indices_of_queued_uploads(true);
    // The arenas are named, a buffer of its own is not.
    CHECK(named == 4);
  }
  st::set_staging_hooks(before);
}

TEST(gpu_heapfeed_outside_stack_first_matches_reference_and_avoids_heap_alloc) {
  // The common fast path with no overlap: nothing allocated.
  const std::vector<Range> skip = {{0x1000, 0x2000}, {0x5000, 0x6000}};
  hd::OutsidePieces pieces = hd::outside(0x2000, 0x5000, skip);
  CHECK(pieces.spilled.capacity() == 0);
  CHECK((all(pieces) == std::vector<Range>{{0x2000, 0x5000}}));

  // An empty range, and one skipped whole.
  CHECK(hd::outside(0x1200, 0x1800, skip).size() == 0);
  CHECK(hd::outside(0x3000, 0x3000, skip).size() == 0);

  // Past the pieces kept in place (7 pieces apart).
  std::vector<Range> many_skip;
  for (usize i = 0; i < 6; ++i) many_skip.emplace_back(100 + i * 20, 110 + i * 20);
  const std::vector<Range> got = all(hd::outside(90, 230, many_skip));
  CHECK(got == old_outside(90, 230, many_skip));
  CHECK(got.size() == 7);

  // 500 cases against the reference.
  u64 seed = 0xCAFE'BABE'1357'2468ull;
  const auto next = [&] {
    seed ^= seed << 13;
    seed ^= seed >> 7;
    seed ^= seed << 17;
    return seed;
  };
  for (int c = 0; c < 500; ++c) {
    std::vector<Range> ranges;
    usize cur = next() % 40;
    const usize count = next() % 10;
    for (usize i = 0; i < count; ++i) {
      const usize len = 1 + next() % 20;
      ranges.emplace_back(cur, cur + len);
      cur += len + 1 + next() % 20;
    }
    const usize from = next() % 250;
    const usize to = from + next() % 200;
    CHECK(all(hd::outside(from, to, ranges)) == old_outside(from, to, ranges));
  }
}

TEST(gpu_heapfeed_coalesce_span_merges_only_contiguous_arena_copies_and_tracks_pieces) {
  using O = std::optional<usize>;
  using M = std::optional<u64>;
  // Arena cuts that touch merge.
  CHECK((hd::can_coalesce_span(O(0), 0, 1024, 256, 1, O(0), 256, 1280, 512) == M(768)));
  // A length not on 16: the next cut is padded, its offset does not touch.
  CHECK((hd::can_coalesce_span(O(0), 0, 1024, 20, 1, O(0), 32, 1044, 16) == M()));
  // A gap in the destination (its bytes are never written over).
  CHECK((hd::can_coalesce_span(O(0), 0, 1024, 256, 1, O(0), 256, 1280 + 64, 256) == M()));
  // A destination that overlaps or goes back.
  CHECK((hd::can_coalesce_span(O(0), 0, 1024, 256, 1, O(0), 256, 1024, 256) == M()));
  // Another arena.
  CHECK((hd::can_coalesce_span(O(0), 0, 1024, 256, 1, O(1), 256, 1280, 256) == M()));
  // A buffer of its own is never merged (each is retired apart).
  CHECK((hd::can_coalesce_span(O(), 0, 1024, 256, 1, O(), 256, 1280, 256) == M()));
  // The count of pieces at its most.
  CHECK((hd::can_coalesce_span(O(0), 0, 1024, 256, ~u32{0}, O(0), 256, 1280, 256) == M()));
  // Sums past the end of the numbers.
  CHECK((hd::can_coalesce_span(O(0), ~u64{0} - 8, 1024, 16, 1, O(0), 7, 1040, 16) == M()));
  CHECK((hd::can_coalesce_span(O(0), 0, 1024, ~u64{0} - 1023, 1, O(0), ~u64{0} - 1023, 0, 16) == M()));

  // A stream of cuts: the pieces in all are the cuts in all.
  struct Fake {
    u64 offset, at, len;
    u32 pieces;
  };
  std::vector<Fake> q;
  u64 staging_offset = 0;
  u32 total_cuts = 0;
  for (u64 i = 0; i < 200; ++i) {
    const u64 len = i % 11 == 0 ? 20 : 256;
    const u64 at = i % 25 == 0 ? i * 1024 : (q.empty() ? 0 : q.back().at + q.back().len);
    const u64 offset = staging_offset;
    staging_offset += (len + 15) & ~u64{15};
    ++total_cuts;
    if (!q.empty()) {
      Fake& prev = q.back();
      if (const auto merged = hd::can_coalesce_span(O(0), prev.offset, prev.at, prev.len, prev.pieces, O(0), offset, at, len)) {
        prev.len = *merged;
        prev.pieces += 1;
        continue;
      }
    }
    q.push_back({offset, at, len, 1});
  }
  CHECK(q.size() < 40);
  u32 pieces = 0;
  for (const Fake& e : q) pieces += e.pieces;
  CHECK(pieces == total_cuts);
}

TEST(gpu_heapfeed_cards_own_ranges_and_how_copies_lie) {
  const Range ranges[] = {{50, 60}, {10, 20}, {30, 30}, {40, 35}, {20, 25}, {55, 70}, {80, 90}};
  CHECK((hd::joined(ranges) == std::vector<Range>{{10, 25}, {50, 70}, {80, 90}}));
  CHECK(hd::joined({}).empty());
  // Copies by where they lie: one before the reach, one at it with its piece
  // touching, one at it without, near, close, far.
  std::vector<hf::Queued> queued;
  const auto copy = [&](u64 offset, u64 at, u64 len) { queued.push_back(hf::Queued{{}, offset, std::nullopt, at, len, 1}); };
  copy(0, 1000, 100);       // the first
  copy(5000, 1050, 10);     // begins before the reach, and ends before it
  copy(100, 1100, 50);      // at it, its piece behind the first's
  copy(900, 1150, 50);      // at it, its piece elsewhere
  copy(0, 1200 + 64, 10);   // 64 bytes behind
  copy(0, 1274 + 4096, 6);  // 4096 behind
  copy(0, 5376 + 4097, 1);  // further
  const std::array<u64, 10> lies = hd::lie(queued);
  CHECK((lies == std::array<u64, 10>{1, 7, 1, 2, 1, 1, 64, 1, 4096, 1}));
  CHECK(!hd::lie_text({}, 1.0).has_value());
  const auto text = hd::lie_text(lies, 2.0);
  REQUIRE(text.has_value());
  CHECK(text->starts_with("the fed graphics heap's copies by where they lie (LARP_CARD_TIMES), per frame: 0.5 sends of 3.5 "
                          "copies; "));
  CHECK(text->ends_with("0.5 within 4096 (2.0 KB between), 0.5 further; the first of          each send and those further "
                        "make 1.0 blocks"));
  std::array<u64, hd::kCounts> c{};
  c[0] = 3;
  c[1] = 2'500'000;
  c[hd::kRefused] = 1;
  c[hd::kHeldUs] = 250;
  const std::string line = hd::line_text(c, 2.0);
  CHECK(line.starts_with("the fed graphics heap per frame: copies queued (MB) at cache write-backs 1.5 (1.25), the frame "
                         "heaps' flip 0.0 (0.00), "));
  CHECK(line.ends_with("ranges refused in the card's own memory 0.50 (0.000 MB), dropped before the card buffer was made "
                       "0.00 (0.000 MB); the feed's lock held by announcements 125 microseconds; reads of title memory "
                       "that faulted 0.00"));
}

TEST(gpu_heapfeed_draw_borrows_until_list_release_and_falls_back_after_reset) {
  namespace dr = gpu::draw;
  namespace sh = gpu::shadow;
  const auto staging = st::staging_hooks();
  const auto feed = hf::heapfeed_hooks();
  const auto copies = sh::copy_hooks();
  const auto draw = dr::draw_hooks();
  hd::reset();
  st::set_staging_hooks(plain_staging());
  hf::set_heapfeed_hooks(plain_feed());
  hf::hooked();
  g_no_memory = false;
  static int holds, fills, misses;
  holds = fills = misses = 0;
  sh::CopyHooks ch{};
  ch.hold_copy = [](void* list, const sh::ShadowRef& copy) {
    ++holds;
    return static_cast<dr::HostList*>(list)->hold_copy(copy);
  };
  sh::set_copy_hooks(ch);
  dr::DrawHooks dh{};
  dh.shadow_find = [](u64, u64) -> sh::ShadowRef {
    ++misses;
    return {};
  };
  dh.host_list_scratch = [](const dr::HostList*, u64) -> std::optional<std::pair<u64, u8*>> {
    static u8 scratch[4096];
    return std::pair<u64, u8*>{0x200000, scratch};
  };
  dh.host_list_defer_fill = [](const dr::HostList*, u8*, u64, usize len, dr::StepFrom step) {
    CHECK(step == dr::StepFrom::FillRoot && len == 4096 - 16);
    ++fills;
  };
  dr::set_draw_hooks(dh);

  std::vector<u8> bytes(4096, 0x33);
  const usize start = reinterpret_cast<usize>(bytes.data());
  auto shadow = sh::Shadow::make(std::make_shared<int>(1), nullptr, 0x100000, start, bytes.size());
  shadow->owned_memory = true;
  shadow->fed_heap = true;
  std::weak_ptr<sh::Shadow> lifetime = shadow;
  CHECK(!hf::card_buffer_view());
  CHECK(hf::fill(shadow, start, bytes.size(), nullptr));
  CHECK(!hf::card_buffer_view());  // plain staging supplies no D3D resource
  dr::Memo memo;
  dr::HostList list;
  CHECK(dr::root_view(&list, memo, start, 16) == 0x100000);
  CHECK(holds == 1 && list.holds_copy_lately(shadow.get()));
  CHECK(dr::root_view(&list, memo, start + 256, 16) == 0x100100);
  const auto constants = dr::table_constants(&list, nullptr, memo, start + 256, 16);
  CHECK(constants && constants->kind == dr::Constants::Kind::At &&
        constants->buffer == shadow->buffer && constants->offset == 256);
  CHECK(holds == 1 && memo.filled == 0 && misses == 0);
  CHECK(dr::root_view(&list, memo, start + 16, 16) == 0x200000);
  CHECK(fills == 1 && misses == 0);
  list.release();
  CHECK(!list.holds_copy_lately(shadow.get()));
  CHECK(dr::root_view(&list, memo, start, 16) == 0x100000 && holds == 2);

  // All binding calls have ended. Only the list's own hold survives reset.
  shadow.reset();
  hd::reset();
  CHECK(!hf::copy_holding(start, 1) && !hf::card_buffer_view() && !lifetime.expired());
  CHECK(!dr::root_view(&list, memo, start, 16) && misses == 1);
  list.release();
  CHECK(lifetime.expired());
  free_blocks();
  dr::set_draw_hooks(draw);
  sh::set_copy_hooks(copies);
  hf::set_heapfeed_hooks(feed);
  st::set_staging_hooks(staging);
}

// The feed over upload memory that is plain memory: the first fill, the
// announcements cut to the heap and around the card's own ranges, the copies
// coalesced and taken by submissions, the arenas used again.
TEST(gpu_heapfeed_feeds_the_heap_from_title_memory_at_announcements) {
  const st::StagingHooks staging_before = st::staging_hooks();
  const hf::HeapfeedHooks before = hf::heapfeed_hooks();
  hd::reset();
  g_finished = 0;
  g_no_memory = false;
  g_sent = g_retired = 0;
  g_sent_bytes = 0;
  g_times = true;
  st::set_staging_hooks(plain_staging());
  hf::set_heapfeed_hooks({});

  // 6 MiB of title memory: the heap is its middle 5 MiB.
  constexpr usize kBytes = 6 << 20;
  constexpr usize kHeap = 5 << 20;
  std::vector<u8> title(kBytes);
  for (usize i = 0; i < kBytes; ++i) title[i] = static_cast<u8>(i * 7 + (i >> 9));
  const usize start = reinterpret_cast<usize>(title.data()) + 0x1000;
  // What the card buffer holds: the copies of each submission carried out.
  std::vector<u8> card(kHeap, 0xEE);
  const auto carry = [&](const std::vector<hf::Queued>& copies) {
    for (const hf::Queued& q : copies) {
      REQUIRE(q.at + q.len <= kHeap);
      // (Upload memory here is plain memory: an arena's block by its index,
      // a buffer of its own the last one made.)
      const u8* const data = (q.arena ? g_arena_blocks[*q.arena] : g_own_blocks.back()) + q.offset;
      REQUIRE(data != nullptr);
      std::memcpy(card.data() + q.at, data, q.len);
    }
  };
  const auto same = [&](usize from, usize to) { return std::memcmp(card.data() + from, title.data() + 0x1000 + from, to - from) == 0; };

  // Not hooked: nothing is fed, said once; an announcement is nothing.
  CHECK(!hf::on() && !hf::made() && !hf::queued());
  hf::written(start, 64, hf::Event::Flip);
  CHECK(hd::counts()[hd::kDropped] == 0);
  CHECK(!hf::feeding(start, kHeap));
  CHECK(!hf::on());
  hd::reset();
  hf::hooked();
  // The runtime's views do not show it: not fed either.
  CHECK(hf::on() && !hf::feeding(start, kHeap) && !hf::on());
  hd::reset();
  hf::hooked();
  hf::set_heapfeed_hooks(plain_feed());
  CHECK(hf::feeding(start, kHeap));
  // Before the card buffer is made an announcement is dropped (counted).
  hf::written(start + 16, 64, hf::Event::Flip);
  CHECK(hd::counts()[hd::kDropped] == 1 && hd::counts()[hd::kDropped + 1] == 64);
  CHECK(!hf::holds(start, 16) && hf::copy_holding(start, 16) == nullptr && !hf::card_buffer().has_value());
  CHECK(!hf::take_for_send(1).has_value());

  // No upload memory: the heap is not filled.
  const auto shadow = std::make_shared<const int>(7);
  g_no_memory = true;
  CHECK(!hf::fill(shadow, start, kHeap, nullptr) && !hf::made());
  g_no_memory = false;
  // The fill: the whole range in a buffer of its own (over the most an
  // arena gives a piece).
  CHECK(hf::fill(shadow, start, kHeap, nullptr));
  CHECK(hf::made() && hf::queued() && hf::feeding(start, kHeap));
  CHECK((hd::uploads() == std::array<u64, 4>{0, 1, 0, kHeap}));
  // Another fill came first.
  CHECK(!hf::fill(shadow, start, kHeap, nullptr));
  CHECK(hf::holds(start, kHeap) && hf::holds(start + 5, 10) && !hf::holds(start - 1, 2) && !hf::holds(start, kHeap + 1));
  CHECK(!hf::holds(start, ~u64{0}));
  CHECK(hf::holding(start + 64, 64) == shadow && !hf::holding(start + kHeap, 1));
  REQUIRE(hf::copy_holding(start, 1) != nullptr);
  CHECK(*hf::copy_holding(start, 1) == shadow);
  const auto buffer = hf::card_buffer();
  REQUIRE(buffer.has_value());
  CHECK(buffer->start == start && buffer->len == kHeap && buffer->buffer.get() == nullptr);

  auto taken = hf::take_for_send(1);
  REQUIRE(taken.has_value());
  REQUIRE(taken->first.size() == 1);
  CHECK(!taken->first[0].arena.has_value() && taken->first[0].at == 0 && taken->first[0].len == kHeap);
  CHECK(!hf::queued() && !hf::take_for_send(1).has_value());
  carry(taken->first);
  CHECK(same(0, kHeap));

  // Announcements: outside the heap nothing; over its ends cut to it; ranges
  // that touch coalesced into one copy.
  hf::written(start - 0x800, 0x400, hf::Event::Material);
  hf::written(start + kHeap, 64, hf::Event::Material);
  hf::written(start, 0, hf::Event::Material);
  CHECK(!hf::queued());
  for (usize i = 0; i < kHeap; i += 97) title[0x1000 + i] ^= 0x5a;
  hf::written(start - 0x100, 0x100 + 256, hf::Event::WriteBack);
  hf::written(start + 256, 256, hf::Event::WriteBack);
  hf::written(start + 512, 20, hf::Event::Flip);
  hf::written(start + 532, 64, hf::Event::Flip);          // (its piece does not touch: 20 is padded to 32)
  hf::written(start + kHeap - 100, 4096, hf::Event::Layer);
  CHECK(hf::queued());
  auto c = hd::counts();
  CHECK(c[0] == 2 && c[1] == 512 && c[2] == 2 && c[3] == 84 && c[16] == 1 && c[17] == 100 && c[hd::kRefused] == 0);
  CHECK((hd::uploads() == std::array<u64, 4>{1, 1, st::kArena, kHeap}));
  taken = hf::take_for_send(2);
  REQUIRE(taken.has_value());
  REQUIRE(taken->first.size() == 3);
  CHECK(taken->first[0].at == 0 && taken->first[0].len == 532 && taken->first[0].pieces == 3);
  CHECK(taken->first[1].at == 532 && taken->first[1].len == 64 && taken->first[1].offset == 544);
  CHECK(taken->first[2].at == kHeap - 100 && taken->first[2].len == 100);
  carry(taken->first);
  CHECK(same(0, 596) && same(kHeap - 100, kHeap) && !same(596, kHeap - 100));

  // The card's own ranges are refused; the layer's writes go up as
  // announcements do, those outside the heap not at all.
  const Range own[] = {{start + 0x3000, start + 0x4000}, {start + 0x2000, start + 0x2800}, {start + 0x2800, start + 0x2900}};
  hf::cards_own(own);
  hf::written(start + 0x1000, 0x4000, hf::Event::InstanceLists);
  hf::layer_wrote(start - 64, 32);
  hf::layer_wrote(start - 64, 128);
  c = hd::counts();
  CHECK(c[14] == 3 && c[15] == 0x4000 - 0x1900 && c[hd::kRefused] == 1 && c[hd::kRefused + 1] == 0x1900);
  CHECK(c[16] == 2 && c[17] == 164);
  hf::written(start + 0x3000, 0x1000, hf::Event::Flip);  // (wholly the card's own)
  CHECK(hd::counts()[hd::kRefused] == 2 && hd::counts()[hd::kRefused + 1] == 0x2900);
  // Sent by the host: the copies in order, the pieces taken by the submission.
  hf::send(3);
  CHECK(g_sent == 1 && g_sent_bytes == 0x4000 - 0x1900 + 64 && g_retired == 0 && !hf::queued());
  hf::send(4);
  CHECK(g_sent == 1);
  hf::cards_own({});

  // The arena is cut from again once the submission that took its pieces has
  // finished: 5 cuts of 4 MiB need a second arena before that, none after.
  for (int i = 0; i < 5; ++i) hf::written(start + 0x10000, 4 << 20, hf::Event::RecordPool);
  CHECK(hd::uploads()[0] == 2);
  taken = hf::take_for_send(5);
  REQUIRE(taken.has_value());
  // (They touch in upload memory but not in the card buffer: none merged.)
  CHECK(taken->first.size() == 5);
  g_finished = 5;
  for (int i = 0; i < 6; ++i) hf::written(start + 0x10000, 4 << 20, hf::Event::RecordPool);
  CHECK(hd::uploads()[0] == 2);
  taken = hf::take_for_send(6);
  REQUIRE(taken.has_value());
  CHECK(taken->first.size() == 6);
  // An announcement over the most an arena gives: a buffer of its own,
  // retired once sent.
  hf::written(start, (4 << 20) + 16, hf::Event::Flip);
  CHECK(hd::uploads()[1] == 2);
  hf::send(7);
  CHECK(g_sent == 2 && g_retired == 1);
  // No upload memory for an announcement: it does not go up.
  g_no_memory = true;
  hf::written(start, (4 << 20) + 32, hf::Event::Flip);
  CHECK(!hf::queued());
  g_no_memory = false;

  // Idle spares go back after a while.
  hf::trim_uploads(7, 100);
  hf::trim_uploads(7, 100 + st::kIdleMs);
  hf::transient_pool(start, start + 0x1000);
  hf::regions({});
  hf::flipped();
  hf::beside(start + kHeap, 64);
  hf::line(60.0);
  CHECK(hd::counts()[0] == 0 && hd::counts()[hd::kRefused] == 0);

  // install() puts the feed behind the other tables.
  const gpu::descriptor::host::HostHooks host_before = gpu::descriptor::host::host_hooks();
  const gpu::list::ListHooks list_before = gpu::list::list_hooks();
  const gpu::queue::QueueHooks queue_before = gpu::queue::queue_hooks();
  hf::install();
  const gpu::descriptor::host::HostHooks h = gpu::descriptor::host::host_hooks();
  ID3D12Resource* resource = reinterpret_cast<ID3D12Resource*>(usize{8});
  u64 from = 0, len = 0;
  CHECK(h.heapfeed_card_buffer(&resource, &from, &len) && resource == nullptr && from == start && len == kHeap);
  CHECK(h.heapfeed_copy_holding(start, 16) && !h.heapfeed_copy_holding(start - 1, 16));
  CHECK(h.heapfeed_copy(start, 16) == shadow && !h.heapfeed_copy(start + kHeap, 16));
  CHECK(h.heapfeed_holds(start, kHeap) && gpu::list::list_hooks().heapfeed_holds(start + 1, 1));
  gpu::queue::queue_hooks().heapfeed_layer_wrote(start + 64, 64);
  CHECK(hd::counts()[16] == 1 && hf::queued());
  gpu::descriptor::host::set_host_hooks(host_before);
  gpu::list::set_list_hooks(list_before);
  gpu::queue::set_queue_hooks(queue_before);

  hd::reset();
  CHECK(!hf::made() && !hf::queued() && !hf::holds(start, 1));
  free_blocks();
  g_times = false;
  hf::set_heapfeed_hooks(before);
  st::set_staging_hooks(staging_before);
}

TEST(gpu_heapfeed_partial_drains_preserve_order_across_appends_and_compaction) {
  namespace pf = gpu::perf_flags;
  const auto staging_before = st::staging_hooks();
  const auto before = hf::heapfeed_hooks();
  st::set_staging_hooks(plain_staging());
  hf::set_heapfeed_hooks(plain_feed());
  for (const bool cursor : {false, true}) {
    hd::reset();
    pf::detail::force(pf::Flag::OptFeedCursor, cursor);
    g_finished = 0;
    hf::hooked();
    std::vector<u8> bytes(4096, 0x33);
    const usize start = reinterpret_cast<usize>(bytes.data());
    REQUIRE(hf::fill(std::make_shared<const int>(1), start, bytes.size(), nullptr));
    REQUIRE(hf::take_for_send(1).has_value());
    for (usize i = 0; i < 9; ++i) hf::written(start + i * 256, 64, hf::Event::Flip);
    usize next = 0;
    for (u64 n = 2; n <= 5; ++n) {
      CHECK(hf::queued());
      const auto part = hf::take_for_send(n, 2);
      REQUIRE(part && part->first.size() == 2);
      for (const auto& q : part->first) {
        CHECK(q.at == next * 256 && q.len == 64 && q.pieces == 1);
        ++next;
      }
      if (n == 2) hf::written(start + 9 * 256, 64, hf::Event::Flip);
    }
    const auto tail = hf::take_for_send(6);
    REQUIRE(tail && tail->first.size() == 2);
    CHECK(tail->first[0].at == 8 * 256 && tail->first[1].at == 9 * 256);
    CHECK(!hf::queued() && !hf::take_for_send(7));
    // The title takes the entire tail with a moved-from prefix still present.
    for (usize i = 0; i < 6; ++i) hf::written(start + i * 256, 64, hf::Event::Flip);
    const auto first = hf::take_for_send(8, 1);
    REQUIRE(first && first->first.size() == 1 && first->first.front().at == 0);
    const auto rest = hf::take_for_send(9);
    REQUIRE(rest && rest->first.size() == 5);
    CHECK(rest->first.front().at == 256 && rest->first.back().at == 5 * 256 && !hf::queued());
    hd::reset();
    free_blocks();
  }
  pf::detail::force(pf::Flag::OptFeedCursor, std::nullopt);
  hf::set_heapfeed_hooks(before);
  st::set_staging_hooks(staging_before);
}

// Announcements from several threads while submissions drain: a queue that
// holds copies is never hidden behind `queued()` false, and every byte
// announced is taken once.
TEST(gpu_heapfeed_concurrent_append_and_drain_never_hides_a_nonempty_queue) {
  const st::StagingHooks staging_before = st::staging_hooks();
  const hf::HeapfeedHooks before = hf::heapfeed_hooks();
  hd::reset();
  g_finished = 0;
  g_no_memory = false;
  g_times = false;
  static std::mutex blocks_mu;
  st::StagingHooks staging = plain_staging();
  staging.host_upload_buffer = [](u64 bytes, ID3D12Resource** buffer, u8** data) {
    *buffer = nullptr;
    *data = static_cast<u8*>(std::malloc(bytes));
    const std::lock_guard guard(blocks_mu);
    g_blocks.push_back(*data);
    return *data != nullptr;
  };
  st::set_staging_hooks(staging);
  hf::set_heapfeed_hooks(plain_feed());
  hf::hooked();
  constexpr usize kProducers = 4;
  constexpr usize kItems = 4'000;
  constexpr usize kHeap = kProducers * kItems * 256;
  std::vector<u8> title(kHeap, 0x11);
  const usize start = reinterpret_cast<usize>(title.data());
  REQUIRE(hf::fill(std::make_shared<const int>(1), start, kHeap, nullptr));
  REQUIRE(hf::take_for_send(1).has_value());

  std::atomic<bool> stop{false};
  std::atomic<u64> drained{0}, pieces{0}, number{2};
  const auto drain = [&] {
    if (auto batch = hf::take_for_send(number.fetch_add(1))) {
      u64 bytes = 0, cuts = 0;
      for (const hf::Queued& q : batch->first) {
        bytes += q.len;
        cuts += q.pieces;
      }
      drained.fetch_add(bytes);
      pieces.fetch_add(cuts);
      // (Every submission has finished at once: the arenas go round.)
      u64 seen = g_finished.load();
      const u64 mine = number.load();
      while (seen < mine && !g_finished.compare_exchange_weak(seen, mine)) {
      }
    }
  };
  std::vector<std::thread> consumers;
  for (int i = 0; i < 2; ++i)
    consumers.emplace_back([&] {
      while (!stop.load(std::memory_order_acquire)) {
        if (hf::queued())
          drain();
        else
          std::this_thread::yield();
      }
    });
  std::vector<std::thread> producers;
  for (usize tid = 0; tid < kProducers; ++tid)
    producers.emplace_back([&, tid] {
      for (usize i = 0; i < kItems; ++i) hf::written(start + (tid * kItems + i) * 256, 256, hf::Event::Flip);
    });
  for (std::thread& p : producers) p.join();
  stop.store(true, std::memory_order_release);
  for (std::thread& t : consumers) t.join();
  // By the mirror alone: if anything is left in the queue, `queued()` says so.
  if (hf::queued()) drain();
  CHECK(!hf::queued() && !hf::take_for_send(number.load()).has_value());
  CHECK(drained.load() == kHeap && pieces.load() == kProducers * kItems);
  CHECK(hd::counts()[2] == kProducers * kItems && hd::counts()[3] == kHeap);

  hd::reset();
  free_blocks();
  hf::set_heapfeed_hooks(before);
  st::set_staging_hooks(staging_before);
}

// The small fed-heap write coalescer ported from upstream #936.
TEST(gpu_heapfeed_coalesce_groups_overlapping_touching_and_nearby_outside_cards_own) {
  constexpr usize heap_start = 0x1000'0000;
  const std::vector<Range> cards_own{{heap_start + 500, heap_start + 600}};
  std::vector<hd::SmallWrite> writes{
      hd::SmallWrite{0, 0, 64},
      hd::SmallWrite{32, 64, 64},
      hd::SmallWrite{224, 128, 64},
      hd::SmallWrite{620, 192, 32},
      hd::SmallWrite{652, 224, 32},
      hd::SmallWrite{2000, 256, 16},
  };
  std::vector<hd::CoalescedBlock> blocks;
  hd::coalesce_spans_into(writes, heap_start, cards_own, hd::kCoalesceGap, hd::kCoalesceMaxSpanBytes,
                          hd::kCoalesceMaxBridgedGapBytes, blocks);
  REQUIRE(blocks.size() == 3);
  CHECK((blocks[0] == hd::CoalescedBlock{0, 288, 0, 3, true}));
  CHECK(writes[0].scratch_off == 0 && writes[1].scratch_off == 64 && writes[2].scratch_off == 128);
  CHECK((blocks[1] == hd::CoalescedBlock{620, 684, 3, 2, false}));
  CHECK(writes[3].scratch_off == 192 && writes[4].scratch_off == 224);
  CHECK((blocks[2] == hd::CoalescedBlock{2000, 2016, 5, 1, false}));
}

TEST(gpu_heapfeed_coalesce_assemble_replays_snapshots_chronologically_and_bridges_gaps) {
  constexpr usize heap_start = 0x2000'0000;
  std::vector<u8> title_mem(64, 0xAA);
  const std::vector<Range> cards_own{{heap_start + 40, heap_start + 48}};
  std::vector<u8> scratch;
  std::vector<hd::SmallWrite> writes;
  const auto push_write = [&](u64 at, const std::vector<u8>& bytes) {
    const u32 off = static_cast<u32>(scratch.size());
    scratch.insert(scratch.end(), bytes.begin(), bytes.end());
    writes.push_back(hd::SmallWrite{at, off, static_cast<u32>(bytes.size())});
  };
  push_write(0, std::vector<u8>(8, 0x11));
  push_write(4, std::vector<u8>(8, 0x22));
  std::fill(title_mem.begin() + 12, title_mem.begin() + 20, 0x77);
  push_write(20, std::vector<u8>(8, 0x33));
  push_write(14, std::vector<u8>(4, 0x44));
  push_write(28, std::vector<u8>(4, 0x55));
  push_write(50, std::vector<u8>(4, 0x66));
  // Snapshotted writes must win over later mutations of title memory.
  std::fill(title_mem.begin() + 0, title_mem.begin() + 12, 0xEE);
  std::fill(title_mem.begin() + 14, title_mem.begin() + 18, 0xEE);
  std::fill(title_mem.begin() + 20, title_mem.begin() + 32, 0xEE);

  std::vector<hd::CoalescedBlock> blocks;
  hd::coalesce_spans_into(writes, heap_start, cards_own, 64, hd::kCoalesceMaxSpanBytes, hd::kCoalesceMaxBridgedGapBytes,
                          blocks);
  REQUIRE(blocks.size() == 2);
  CHECK(blocks[0].start == 0 && blocks[0].end == 32);
  CHECK(blocks[1].start == 50 && blocks[1].end == 54);

  GapReadCtx ctx;
  ctx.mem = &title_mem;
  std::vector<std::pair<u64, u64>> gap_reads;
  ctx.reads = &gap_reads;
  std::vector<u8> out;
  const std::span<hd::SmallWrite> group(writes.data() + blocks[0].first, blocks[0].count);
  hd::assemble_block(blocks[0].start, blocks[0].end, group, scratch, out, gap_test_read, &ctx);
  CHECK((gap_reads == std::vector<std::pair<u64, u64>>{{12, 14}, {18, 20}}));
  std::vector<u8> expected;
  expected.insert(expected.end(), 4, 0x11);
  expected.insert(expected.end(), 8, 0x22);
  expected.insert(expected.end(), 2, 0x77);
  expected.insert(expected.end(), 4, 0x44);
  expected.insert(expected.end(), 2, 0x77);
  expected.insert(expected.end(), 8, 0x33);
  expected.insert(expected.end(), 4, 0x55);
  CHECK(out == expected);
}

TEST(gpu_heapfeed_coalesce_caps_span_and_total_bridged_gap_budget) {
  std::vector<hd::SmallWrite> writes;
  for (u32 i = 0; i < 2000; ++i)
    writes.push_back(hd::SmallWrite{u64{i} * (hd::kCoalesceGap + 1), i, 1});
  constexpr u64 max_span = 64 << 10;
  constexpr u64 max_total_gap = 128 << 10;
  std::vector<hd::CoalescedBlock> blocks;
  hd::coalesce_spans_into(writes, 0x3000'0000, {}, hd::kCoalesceGap, max_span, max_total_gap, blocks);
  u64 total_gap = 0;
  for (const auto& b : blocks) {
    CHECK(b.end - b.start <= max_span);
    const std::span<const hd::SmallWrite> group(writes.data() + b.first, b.count);
    u64 payload = 0;
    for (const auto& w : group) payload += w.len;
    total_gap += (b.end - b.start) > payload ? (b.end - b.start) - payload : 0;
  }
  CHECK(total_gap <= max_total_gap);
  CHECK(blocks.size() > 2);
}

TEST(gpu_heapfeed_coalesce_pending_caps_and_conflicts) {
  CHECK(!hd::pending_over_cap(hd::kCoalesceMaxPendingWrites - 1, 0, 1));
  CHECK(hd::pending_over_cap(hd::kCoalesceMaxPendingWrites, 0, 1));
  CHECK(!hd::pending_over_cap(0, hd::kCoalesceScratchCap - 1, 1));
  CHECK(hd::pending_over_cap(0, hd::kCoalesceScratchCap, 1));

  const std::vector<hd::SmallWrite> pending{
      hd::SmallWrite{1000, 0, 64},
      hd::SmallWrite{5000, 64, 32},
  };
  CHECK(!hd::pending_conflicts(pending, 1000, 5032, 20'000, 30'000, 512));
  CHECK(!hd::pending_conflicts(pending, 1000, 5032, 0, 400, 512));
  CHECK(!hd::pending_conflicts(pending, 1000, 5032, 1576, 4488, 512));
  CHECK(hd::pending_conflicts(pending, 1000, 5032, 1500, 4000, 512));
  CHECK(hd::pending_conflicts(pending, 1000, 5032, 5016, 12'000, 0));
}

TEST(gpu_heapfeed_coalesce_retry_and_span_boundary_preserve_last_writer) {
  constexpr usize heap_start = 0x4000'0000;
  std::vector<u8> scratch;
  std::vector<hd::SmallWrite> pending;
  const auto push = [&](u64 at, u8 byte, u32 len) {
    const u32 off = static_cast<u32>(scratch.size());
    scratch.insert(scratch.end(), len, byte);
    pending.push_back(hd::SmallWrite{at, off, len});
  };
  push(0, 0x01, 16);
  push(2000, 0x02, 16);
  push(4000, 0x03, 16);
  push(10'000, 0xAA, 16);
  push(20'000, 0xBB, 16);
  std::vector<hd::CoalescedBlock> blocks;
  hd::coalesce_spans_into(pending, heap_start, {}, 0, hd::kCoalesceMaxSpanBytes, hd::kCoalesceMaxBridgedGapBytes, blocks);
  REQUIRE(blocks.size() == 5);
  hd::retain_unflushed_writes(pending, blocks[3].first);
  CHECK(pending.size() == 2);
  push(10'000, 0xCC, 16);
  blocks.clear();
  hd::coalesce_spans_into(pending, heap_start, {}, 0, hd::kCoalesceMaxSpanBytes, hd::kCoalesceMaxBridgedGapBytes, blocks);
  REQUIRE(blocks.size() == 2);
  CHECK((blocks[0].start == 10'000 && blocks[0].end == 10'016 && blocks[0].has_overlap));
  std::vector<u8> out;
  hd::assemble_block(blocks[0].start, blocks[0].end, std::span<hd::SmallWrite>(pending.data() + blocks[0].first, blocks[0].count),
                     scratch, out, gap_test_none, nullptr);
  CHECK(out == std::vector<u8>(16, 0xCC));

  // Overlapping writes across a max_span boundary stay disjoint and keep the last writer.
  constexpr u64 max_span = 128;
  std::vector<u8> scratch2;
  const auto push2 = [&](u64 at, u8 byte, u32 len) {
    const u32 off = static_cast<u32>(scratch2.size());
    scratch2.insert(scratch2.end(), len, byte);
    return hd::SmallWrite{at, off, len};
  };
  const hd::SmallWrite w_old = push2(104, 0x11, 40);
  const hd::SmallWrite w_head = push2(0, 0x22, 96);
  const hd::SmallWrite w_new = push2(96, 0x99, 24);
  std::vector<hd::SmallWrite> writes{w_old, w_head, w_new};
  blocks.clear();
  hd::coalesce_spans_into(writes, 0x5000'0000, {}, 0, max_span, hd::kCoalesceMaxBridgedGapBytes, blocks);
  for (usize i = 1; i < blocks.size(); ++i) CHECK(blocks[i - 1].end <= blocks[i].start);
  std::vector<u8> gpu(160, 0);
  for (const auto& b : blocks) {
    std::vector<u8> block_bytes;
    hd::assemble_block(b.start, b.end, std::span<hd::SmallWrite>(writes.data() + b.first, b.count), scratch2, block_bytes,
                       gap_test_none, nullptr);
    std::memcpy(gpu.data() + b.start, block_bytes.data(), block_bytes.size());
  }
  for (usize i = 0; i < 96; ++i) CHECK(gpu[i] == 0x22);
  for (usize i = 96; i < 120; ++i) CHECK(gpu[i] == 0x99);
  for (usize i = 120; i < 144; ++i) CHECK(gpu[i] == 0x11);
}

TEST(gpu_heapfeed_coalesce_zero_gap_and_compact_pending) {
  std::vector<hd::SmallWrite> writes{
      hd::SmallWrite{0, 0, 32},
      hd::SmallWrite{16, 32, 32},
      hd::SmallWrite{48, 64, 16},
      hd::SmallWrite{65, 80, 16},
  };
  std::vector<hd::CoalescedBlock> blocks;
  hd::coalesce_spans_into(writes, 0x6000'0000, {}, 0, hd::kCoalesceMaxSpanBytes, hd::kCoalesceMaxBridgedGapBytes, blocks);
  REQUIRE(blocks.size() == 2);
  CHECK((blocks[0] == hd::CoalescedBlock{0, 64, 0, 3, true}));
  CHECK((blocks[1] == hd::CoalescedBlock{65, 81, 3, 1, false}));

  std::vector<u8> scratch;
  scratch.insert(scratch.end(), 100, 0xFF);
  const u32 off1 = static_cast<u32>(scratch.size());
  scratch.insert(scratch.end(), 8, 0x11);
  scratch.insert(scratch.end(), 50, 0xEE);
  const u32 off2 = static_cast<u32>(scratch.size());
  scratch.insert(scratch.end(), 12, 0x22);
  std::vector<hd::SmallWrite> pending{
      hd::SmallWrite{10, off2, 12},
      hd::SmallWrite{500, off1, 8},
  };
  hd::compact_pending_writes(pending, scratch);
  CHECK(scratch.size() == 20);
  CHECK((pending[0] == hd::SmallWrite{500, 0, 8}));
  CHECK((pending[1] == hd::SmallWrite{10, 8, 12}));
  CHECK(scratch[0] == 0x11 && scratch[7] == 0x11 && scratch[8] == 0x22 && scratch[19] == 0x22);
}

TEST(gpu_heapfeed_coalesce_snapshots_and_delivers_coalesced_ranges) {
  const auto staging_before = st::staging_hooks();
  const auto before = hf::heapfeed_hooks();
  hd::reset();
  g_finished = 0;
  g_no_memory = false;
  g_sent = g_retired = 0;
  g_sent_bytes = 0;
  g_times = false;
  st::set_staging_hooks(plain_staging());
  hf::set_heapfeed_hooks(plain_feed());
  hf::hooked();
  hd::force_coalesce(true);

  constexpr usize kHeap = 0x10000;
  std::vector<u8> title(kHeap);
  for (usize i = 0; i < kHeap; ++i) title[i] = static_cast<u8>(i * 7 + (i >> 8));
  const std::vector<u8> original = title;
  const usize start = reinterpret_cast<usize>(title.data());
  REQUIRE(hf::fill(std::make_shared<const int>(1), start, kHeap, nullptr));
  auto initial = hf::take_for_send(1);
  REQUIRE(initial.has_value());
  initial.reset();
  CHECK(!hf::queued());

  // Enables gap bridging outside the card's own ranges.
  const Range own[] = {{start + 0x8000, start + 0x9000}};
  hf::cards_own(own);
  std::vector<u8> card(kHeap, 0xEE);
  const auto carry = [&](const std::vector<hf::Queued>& copies) {
    for (const hf::Queued& q : copies) {
      REQUIRE(q.at + q.len <= kHeap);
      const u8* const data = (q.arena ? g_arena_blocks[*q.arena] : g_own_blocks.back()) + q.offset;
      std::memcpy(card.data() + q.at, data, q.len);
    }
  };

  hf::written(start + 0x100, 64, hf::Event::Flip);
  title[0x100] = 0xAA;
  title[0x120] = 0xBB;
  hf::written(start + 0x120, 32, hf::Event::Flip);
  hf::written(start + 0x160, 32, hf::Event::Flip);
  hf::written(start + 0x2000, 64, hf::Event::Flip);
  CHECK(hf::queued());  // pending small writes count as queued
  auto taken = hf::take_for_send(2);
  REQUIRE(taken.has_value());
  REQUIRE(taken->first.size() == 2);
  CHECK(taken->first[0].at == 0x100 && taken->first[0].len == 0x80);
  CHECK(taken->first[1].at == 0x2000 && taken->first[1].len == 0x40);
  carry(taken->first);
  CHECK(std::memcmp(card.data() + 0x100, original.data() + 0x100, 0x20) == 0);
  CHECK(std::memcmp(card.data() + 0x120, title.data() + 0x120, 0x20) == 0);
  CHECK(std::memcmp(card.data() + 0x140, title.data() + 0x140, 0x40) == 0);
  CHECK(std::memcmp(card.data() + 0x2000, title.data() + 0x2000, 0x40) == 0);
  CHECK(!hf::queued());

  // A gap crossing a card-owned range is never bridged.
  const Range own2[] = {{start + 0x3100, start + 0x3120}};
  hf::cards_own(own2);
  hf::written(start + 0x3000, 0x40, hf::Event::Flip);
  hf::written(start + 0x3140, 0x40, hf::Event::Flip);
  taken = hf::take_for_send(3);
  REQUIRE(taken.has_value());
  REQUIRE(taken->first.size() == 2);
  CHECK(taken->first[0].at == 0x3000 && taken->first[1].at == 0x3140);
  carry(taken->first);
  CHECK(std::memcmp(card.data() + 0x3000, original.data() + 0x3000, 0x40) == 0);
  CHECK(std::memcmp(card.data() + 0x3140, original.data() + 0x3140, 0x40) == 0);

  // A direct large write overlapping pending small writes flushes them first.
  hf::cards_own({});
  hf::written(start + 0x4000, 32, hf::Event::Flip);
  hf::written(start + 0x4010, 5000, hf::Event::Flip);
  taken = hf::take_for_send(4);
  REQUIRE(taken.has_value());
  REQUIRE(taken->first.size() == 2);
  CHECK(taken->first[0].at == 0x4000 && taken->first[0].len == 32);
  CHECK(taken->first[1].at == 0x4010 && taken->first[1].len == 5000);
  carry(taken->first);
  CHECK(std::memcmp(card.data() + 0x4000, original.data() + 0x4000, 0x4010 + 5000 - 0x4000) == 0);

  hd::force_coalesce(std::nullopt);
  hf::cards_own({});
  hd::reset();
  free_blocks();
  hf::set_heapfeed_hooks(before);
  st::set_staging_hooks(staging_before);
}
