// The lookup of title buffers' host copies (gpu/shadow_lookup.h) with
// stand-ins for the host's buffers; the refdiff mode gpu-shadow-lookup runs it
// against the Rust's lines.
#include "larp/gpu/shadow_lookup.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/bufobj.h"
#include "larp/gpu/host_retire.h"
#include "larp/gpu/ownedslab.h"
#include "larp/gpu/poolheap.h"

#if defined(_WIN32)
#include <d3d12.h>
#include <windows.h>
#undef small
#undef near
#undef far
#endif

using namespace larp;
namespace os = larp::gpu::ownedslab;
namespace sh = larp::gpu::shadow;
namespace st = larp::gpu::staging;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

// Host memory the stand-ins hand out, let go at the next fresh().
std::vector<std::unique_ptr<u8[]>> g_memory;
u8* memory(u64 bytes) {
  g_memory.push_back(std::make_unique<u8[]>(static_cast<usize>(bytes)));
  return g_memory.back().get();
}

void fresh() {
  sh::detail::lookup_reset();
  sh::detail::reset();
  sh::detail::copy_reset();
  sh::LookupHooks h;
  h.shared_buffer = [](u64 size) { return sh::Made{std::make_shared<int>(1), memory(size)}; };
  h.uav_buffer = [](u64) -> sh::HostRef { return std::make_shared<int>(2); };
  h.card_ready = [] { return true; };
  h.host_ram_ok = [] { return true; };
  h.may_place = [](u64) { return true; };
  h.long_ago = [](u64, u64, u64) { return true; };
  h.references = [](const sh::HostRef&) { return u32{1}; };
  h.read_title = [](u64, std::span<u8> into) {
    for (u8& b : into) b = 0x5a;
    return true;
  };
  h.owned = [](usize, usize) { return true; };
  h.owned_title_buffer = [](u64, void*, u64) -> sh::HostRef { return std::make_shared<int>(3); };
  sh::set_lookup_hooks(h);
  st::StagingHooks s;
  s.host_upload_buffer = [](u64 bytes, ID3D12Resource** buffer, u8** data) {
    *buffer = nullptr;
    *data = memory(bytes);
    return true;
  };
  st::set_staging_hooks(s);
}

void done() {
  sh::detail::lookup_reset();
  sh::detail::reset();
  sh::detail::copy_reset();
  st::set_staging_hooks({});
  g_memory.clear();
}

}  // namespace

TEST(gpu_shadow_memory_distinguishes_private_commit_and_residency) {
  const auto before = sh::lookup_hooks();
  static u64 resident, committed;
  static std::string line;
  static unsigned calls;
  calls = 0;
  sh::LookupHooks h;
  h.private_resident = [](u64* bytes) {
    ++calls;
    *bytes = committed;
    return resident;
  };
  h.say = [](const std::string& text) {
    if (text.starts_with("memory: process ")) line = text;
  };
  sh::set_lookup_hooks(h);
  resident = u64{321} << 20;
  committed = u64{789} << 20;
  sh::detail::memory_line_now();
  CK(calls == 1 && line.starts_with("memory: process 321 MB private and resident; host copies"));
  CK(line.ends_with("; process private commit 789 MB"));
  resident = 0;
  sh::detail::memory_line_now();
  CK(calls == 2 && line.starts_with("memory: process private working set unavailable; host copies"));
  CK(line.ends_with("; process private commit 789 MB"));
  committed = 0;
  sh::detail::memory_line_now();
  CK(calls == 3 && line.find("private and resident") == std::string::npos);
  CK(line.find("private commit") == std::string::npos);
  sh::set_lookup_hooks(before);
}

TEST(gpu_shadow_lookup_null_page_ask_gets_none_and_counts) {
  fresh();
  CK(sh::find(0x100, 16) == nullptr);
  CK(sh::null_asks() == 1);
  CK(sh::windows_alive().empty());
  done();
}

TEST(gpu_shadow_lookup_two_asks_in_one_window_share_it) {
  fresh();
  auto h = sh::lookup_hooks();
  h.owned = nullptr;
  sh::set_lookup_hooks(h);
  const sh::ShadowRef a = sh::find(0x1000'0010, 16);
  const sh::ShadowRef b = sh::find(0x1000'1000, 64);
  CK(a != nullptr);
  CK(a == b);
  CK(a->window);
  CK(a->start == 0x1000'0000 && a->len == sh::kWindow);
  CK(sh::windows_alive().size() == 1);
  CK(sh::windows_over(0x1000'0000, 0x1000'0001) == 1);
  done();
}

TEST(gpu_shadow_lookup_let_go_idle_only_what_nothing_names) {
  fresh();
  auto h = sh::lookup_hooks();
  h.owned = nullptr;
  sh::set_lookup_hooks(h);
  sh::ShadowRef held = sh::find(0x2000'0000, 256);
  CK(held != nullptr);
  sh::let_go_idle();
  CK(sh::windows_alive().size() == 1);
  CK(sh::let_go()[0] == 0);
  held.reset();
  sh::let_go_idle();
  CK(sh::windows_alive().empty());
  CK(sh::let_go()[0] == 1 && sh::let_go()[1] == sh::kWindow);
  done();
}

namespace {
std::string upload_line;
void capture_upload_line(const std::string& line) {
  if (line.starts_with("  uploaded buffer copies since startup,")) upload_line = line;
}
}  // namespace

TEST(gpu_shadow_lookup_upload_placement_needs_a_complete_first_write) {
  namespace bo = larp::gpu::bufobj;
  constexpr u64 start = 0x3900'0000, page = 65536;
  enum class Case { Full, Padded, NoSpace, NoStaging, Neither, NoStagingCommitted, ReadFailed };
  static Case mode;
  static int pieces, commits, missing, writes;
  static std::weak_ptr<void> piece;
  for (const auto test : {Case::Full, Case::Padded, Case::NoSpace, Case::NoStaging, Case::Neither,
                          Case::NoStagingCommitted, Case::ReadFailed}) {
    fresh();
    mode = test;
    pieces = commits = missing = writes = 0;
    piece.reset();
    const bool padded = mode == Case::Padded;
    const bool placed = mode != Case::NoSpace && mode != Case::NoStagingCommitted && !padded;
    const bool staging = mode != Case::NoStaging && mode != Case::Neither && mode != Case::NoStagingCommitted;
    const u64 length = padded ? page - 1 : page;
    auto h = sh::lookup_hooks();
    h.card_heap_buffer = [](u64 size) -> sh::HostRef {
      ++pieces;
      CK(size == page);
      if (mode == Case::NoSpace || mode == Case::NoStagingCommitted) return {};
      auto result = std::make_shared<int>(7);
      piece = result;
      return result;
    };
    h.uav_buffer = [](u64 size) -> sh::HostRef {
      ++commits;
      CK(size == page && piece.expired());
      if (mode == Case::Neither) return {};
      return std::make_shared<int>(2);
    };
    h.object_no_upload = [] { ++missing; };
    h.say = capture_upload_line;
    h.object_sent = [](const bo::Object& object, bool first, std::span<const u8> bytes) {
      ++writes;
      CK(first && object.len == bytes.size());
      const u8 expected = mode == Case::ReadFailed ? 0 : 0x5a;
      CK(std::ranges::all_of(bytes, [expected](u8 b) { return b == expected; }));
    };
    if (mode == Case::ReadFailed) h.read_title = [](u64, std::span<u8>) { return false; };
    sh::set_lookup_hooks(h);
    if (!staging) {
      st::StagingHooks hooks;
      hooks.host_upload_buffer = [](u64, ID3D12Resource**, u8**) { return false; };
      st::set_staging_hooks(hooks);
    }
    {
      const auto object = bo::Object::make(start, length, 1, 0, bo::Heap::WcHeap, false, false);
      sh::register_object(object);
      const auto stored = sh::find(start, 16);
      CK(pieces == (padded ? 0 : 1));
      CK(commits == (placed && staging ? 0 : 1));
      CK(writes == (staging ? 1 : 0));
      CK(missing == (staging || mode == Case::Neither ? 0 : 1));
      CK(sh::owned_sends_waiting() == staging);
      if (mode == Case::Neither) {
        CK(!stored && piece.expired());
      } else {
        CK(stored && stored->uploaded == object && sh::find(start, 16) == stored);
        CK(stored && *static_cast<int*>(stored->buffer.get()) == (placed && staging ? 7 : 2));
        CK(piece.expired() == !(placed && staging));
      }
      const auto sends = sh::owned_sends(1);
      CK(sends.size() == (staging ? 1u : 0u));
      if (!sends.empty()) CK(sends[0].copy == stored && sends[0].len == length);
      upload_line.clear();
      sh::detail::memory_line_now();
      if (mode == Case::Neither) {
        CK(upload_line.empty());
      } else if (padded) {
        CK(upload_line.ends_with("placed 0, padded 1, fallback 0"));
      } else if (placed && staging) {
        CK(upload_line.ends_with("placed 1, padded 0, fallback 0"));
      } else {
        CK(upload_line.ends_with("placed 0, padded 0, fallback 1"));
      }
    }
    done();
    CK(piece.expired());
  }
}

TEST(gpu_shadow_lookup_uploaded_object_uploads_only_changed_ranges) {
  namespace bo = larp::gpu::bufobj;
  fresh();
  constexpr u64 start = 0x3a00'0000, len = 16384;
  static std::array<u8, len> source;
  source.fill(0x11);
  static u64 sent_calls, sent_bytes;
  sent_calls = sent_bytes = 0;
  auto h = sh::lookup_hooks();
  h.read_title = [](u64 from, std::span<u8> into) {
    std::memcpy(into.data(), source.data() + (from - start), into.size());
    return true;
  };
  h.dedupe_uploads = true;
  h.object_sent = [](const bo::Object&, bool, std::span<const u8> bytes) {
    ++sent_calls;
    sent_bytes += bytes.size();
  };
  sh::set_lookup_hooks(h);
  // The arena's memory, to read what each send staged: every piece here is cut from the one arena.
  static u8* arena_data;
  arena_data = nullptr;
  st::StagingHooks shk = st::staging_hooks();
  shk.host_upload_buffer = [](u64 bytes, ID3D12Resource** buffer, u8** data) {
    *buffer = nullptr;
    *data = memory(bytes);
    if (bytes == st::kArena) arena_data = *data;
    return true;
  };
  st::set_staging_hooks(shk);
  // A send staged the title's bytes of its range, which go to that range of the copy.
  const auto staged_right = [](const sh::OwnedSend& send) {
    return arena_data != nullptr && send.arena &&
           std::memcmp(arena_data + send.offset, source.data() + send.at, static_cast<usize>(send.len)) == 0;
  };
  const auto object = bo::Object::make(start, len, 1, 0, bo::Heap::WcHeap, false, false);
  sh::register_object(object);
  const sh::ShadowRef copy = sh::find(start, 16);
  CK(copy != nullptr);
  const auto first = sh::owned_sends(1);
  CK(first.size() == 1 && first[0].len == len && first[0].at == 0);
  CK(sent_calls == 1 && sent_bytes == len);
  // The first write after the first upload sends the whole object and starts
  // the snapshot; later writes send only changed ranges.
  sh::owned_upload(copy, sh::Upload::Written);
  const auto init = sh::owned_sends(2);
  CK(init.size() == 1 && init[0].len == len && init[0].at == 0);
  CK(sent_calls == 2 && sent_bytes == 2 * len);
  source[100] = 0x22;
  source[12000] = 0x33;
  sh::owned_upload(copy, sh::Upload::Written);
  const auto changed = sh::owned_sends(3);
  CK(changed.size() == 2);
  CK(changed[0].at == 100 && changed[0].len == 4);
  CK(changed[1].at == 12000 && changed[1].len == 4);
  CK(staged_right(changed[0]) && staged_right(changed[1]));
  CK(sent_calls == 3 && sent_bytes == 2 * len + 8);
  // Nothing changed: nothing queued, but the close is still counted (no bytes).
  sh::owned_upload(copy, sh::Upload::Written);
  CK(sh::owned_sends(4).empty());
  CK(sent_calls == 4 && sent_bytes == 2 * len + 8);
  source[100] = 0x44;
  source[3100] = 0x55;
  sh::owned_upload(copy, sh::Upload::Written);
  const auto merged = sh::owned_sends(5);
  CK(merged.size() == 1);
  CK(merged[0].at == 100 && merged[0].len == 3004);
  CK(staged_right(merged[0]));
  CK(sent_calls == 5 && sent_bytes == 2 * len + 8 + 3004);
  done();
}

TEST(gpu_shadow_lookup_uploaded_object_changed_tail_is_clamped) {
  namespace bo = larp::gpu::bufobj;
  fresh();
  constexpr u64 start = 0x3b00'0000, len = 16386;  // len % 4 != 0
  static std::array<u8, len> source;
  source.fill(0x11);
  auto h = sh::lookup_hooks();
  h.read_title = [](u64 from, std::span<u8> into) {
    std::memcpy(into.data(), source.data() + (from - start), into.size());
    return true;
  };
  h.dedupe_uploads = true;
  h.object_sent = [](const bo::Object&, bool, std::span<const u8>) {};
  sh::set_lookup_hooks(h);
  const auto object = bo::Object::make(start, len, 1, 0, bo::Heap::WcHeap, false, false);
  sh::register_object(object);
  const sh::ShadowRef copy = sh::find(start, 16);
  CK(copy != nullptr);
  (void)sh::owned_sends(1);
  sh::owned_upload(copy, sh::Upload::Written);
  (void)sh::owned_sends(2);
  source[len - 1] = 0x77;
  sh::owned_upload(copy, sh::Upload::Written);
  const auto tail = sh::owned_sends(3);
  CK(tail.size() == 1);
  CK(tail[0].at == 16384 && tail[0].len == 2);
  done();
}

TEST(gpu_shadow_lookup_uploaded_object_ranges_queue_atomically) {
  namespace bo = larp::gpu::bufobj;
  fresh();
  static int made;
  static bool capture, waiting_in_make;
  made = 0;
  capture = waiting_in_make = false;
  st::StagingHooks shk = st::staging_hooks();
  shk.host_upload_buffer = [](u64 bytes, ID3D12Resource** buffer, u8** data) {
    if (capture) {
      ++made;
      waiting_in_make = waiting_in_make || sh::owned_sends_waiting();
    }
    *buffer = nullptr;
    *data = memory(bytes);
    return true;
  };
  st::set_staging_hooks(shk);
  constexpr u64 base = 0x3c00'0000, big = u64{4} << 20;
  constexpr u64 a_len = u64{2} << 20;
  static std::array<u8, a_len> source;
  source.fill(0x11);
  auto h = sh::lookup_hooks();
  h.read_title = [](u64 from, std::span<u8> into) {
    if (from >= base && from + into.size() <= base + a_len)
      std::memcpy(into.data(), source.data() + (from - base), into.size());
    else
      std::memset(into.data(), 0, into.size());
    return true;
  };
  h.dedupe_uploads = true;
  h.object_sent = [](const bo::Object&, bool, std::span<const u8>) {};
  sh::set_lookup_hooks(h);
  const auto a = bo::Object::make(base, a_len, 1, 0, bo::Heap::WcHeap, false, false);
  sh::register_object(a);
  const sh::ShadowRef a_copy = sh::find(base, 16);
  CK(a_copy != nullptr);
  (void)sh::owned_sends(1);
  sh::owned_upload(a_copy, sh::Upload::Written);  // snapshot initialized, 2 MiB
  (void)sh::owned_sends(2);
  // Fill the arena to 16 bytes free: two 4 MiB objects and one 4 MiB - 16.
  const u64 sizes[3] = {big, big, big - 16};
  for (u32 i = 0; i < 3; ++i) {
    const u64 at = base + a_len + u64{i} * big;
    sh::register_object(bo::Object::make(at, sizes[i], 1, 0, bo::Heap::WcHeap, false, false));
    CK(sh::find(at, 16) != nullptr);
    (void)sh::owned_sends(3 + i);
  }
  source[10] = 0x22;
  source[10000] = 0x33;
  capture = true;
  sh::owned_upload(a_copy, sh::Upload::Written);
  capture = false;
  CK(made == 1);
  CK(!waiting_in_make);
  const auto sends = sh::owned_sends(7);
  CK(sends.size() == 2);
  CK(sends[0].at == 8 && sends[0].len == 4);
  CK(sends[1].at == 10000 && sends[1].len == 4);
  done();
}

TEST(gpu_shadow_lookup_losing_upload_returns_the_unused_piece) {
  namespace bo = larp::gpu::bufobj;
  fresh();
  constexpr u64 start = 0x3900'0000;
  static int requested;
  static std::weak_ptr<void> loser;
  requested = 0;
  loser.reset();
  auto h = sh::lookup_hooks();
  h.say = capture_upload_line;
  h.card_heap_buffer = [](u64) -> sh::HostRef {
    auto candidate = std::make_shared<int>(++requested);
    if (requested == 1) {
      loser = candidate;
      (void)sh::find(start, 16);
    }
    return candidate;
  };
  sh::set_lookup_hooks(h);
  {
    sh::register_object(bo::Object::make(start, 65536, 1, 0, bo::Heap::WcHeap, false, false));
    const auto stored = sh::find(start, 16);
    CK(requested == 2 && loser.expired());
    upload_line.clear();
    sh::detail::memory_line_now();
    CK(upload_line.ends_with("placed 1, padded 0, fallback 0"));
    CK(stored && *static_cast<int*>(stored->buffer.get()) == 2);
    const auto sends = sh::owned_sends(1);
    CK(sends.size() == 1 && sends[0].copy == stored);
  }
  done();
}

TEST(gpu_shadow_lookup_mirrored_copy_goes_on_the_card) {
  fresh();
  auto h = sh::lookup_hooks();
  h.owned = nullptr;
  sh::set_lookup_hooks(h);
  constexpr u64 kStart = 0x3000'0000, kLen = u64{2} << 20;
  sh::register_buffer(1, kStart, kLen);
  const sh::ShadowRef s = sh::find(kStart + 0x100, 16);
  CK(s != nullptr);
  CK(!s->window);
  CK(s->card != nullptr);
  CK(s->card && s->card->size == kLen);
  CK(sh::counters().card_bytes[0].load() == kLen);
  CK(sh::find(kStart + 0x200, 16) == s);
  done();
}

// The retirement callback runs after publication. Re-enter there to model
// the earliest submission that can observe a replacement and write to it.
TEST(gpu_shadow_lookup_replacement_is_visible_to_the_first_card_sweep) {
  namespace bo = larp::gpu::bufobj;
  fresh();
  constexpr u64 kStart = 0x3700'0000, kLen = u64{2} << 20;
  static bool called = false, saw_new = false, flushed = false;
  called = saw_new = flushed = false;
  auto h = sh::lookup_hooks();
  h.owned = nullptr;
  h.retire = [](sh::ShadowRef old) {
    if (!old || !old->uploaded) return;
    called = true;
    const auto now = sh::find(kStart, 16);
    if (!now || !now->card || now == old) return;
    saw_new = true;
    {
      const std::lock_guard lock(now->card->dirty_lock);
      now->card->dirty.emplace_back(0, 16);
      now->card->dirty.emplace_back(8, 32);
    }
    const auto dirty = sh::card_dirty(7);
    flushed = dirty.size() == 1 && dirty[0].first == now &&
              dirty[0].second == std::vector<sh::Range>{{0, 32}};
  };
  sh::set_lookup_hooks(h);
  const auto object = bo::Object::make(kStart, kLen, 1, 0, bo::Heap::WcHeap, false, false);
  sh::register_object(object);
  {
    const auto first = sh::find(kStart, 16);
    CK(first && first->uploaded == object);
    object->leave(bo::Leave::ShaderWrites);
    const auto replacement = sh::find(kStart, 16);
    CK(replacement && replacement->card && replacement != first);
    CK(called && saw_new);
    CK(flushed);
    CK(sh::card_dirty(8).empty());
  }
  done();
}

// Exercise both lookup paths without a scheduler dependency. A second
// lookup publishes its card copy while the first is allocating storage.
TEST(gpu_shadow_lookup_losing_card_copy_drops_without_a_second_upload) {
  fresh();
  constexpr u64 kStart = 0x3800'0000, kLen = u64{2} << 20;
  static bool entered = false;
  static std::weak_ptr<void> loser;
  entered = false;
  loser.reset();
  auto h = sh::lookup_hooks();
  h.owned = nullptr;
  h.shared_buffer = [](u64 bytes) {
    auto buffer = std::make_shared<int>(1);
    if (!entered) {
      entered = true;
      loser = buffer;
      (void)sh::find(kStart, 16);
    }
    return sh::Made{std::move(buffer), memory(bytes)};
  };
  sh::set_lookup_hooks(h);
  sh::register_buffer(1, kStart, kLen);
  {
    const auto winner = sh::find(kStart, 16);
    CK(entered && loser.expired());
    CK(winner && winner->card && winner == sh::find(kStart, 16));
    if (winner && winner->card) {
      {
        const std::lock_guard lock(winner->card->dirty_lock);
        winner->card->dirty.emplace_back(16, 24);
      }
      const auto pending = sh::card_dirty(10);
      CK(pending.size() == 1 && pending.front().first == winner);
      CK(sh::card_dirty(11).empty());
      CK(sh::counters().card_bytes[0].load() == kLen);
    }
  }
  done();
}

TEST(gpu_shadow_lookup_owned_upload_queues_one_send) {
  fresh();
  constexpr u64 kStart = 0x4000'0000, kLen = 0x3000;
  sh::register_buffer(1, kStart, kLen);
  const sh::ShadowRef s = sh::find(kStart, 16);
  CK(s != nullptr);
  CK(s->owned_memory);
  CK(!sh::owned_sends_waiting());
  sh::owned_upload(s, sh::Upload::Written);
  CK(sh::owned_sends_waiting());
  const auto sends = sh::owned_sends(1);
  CK(sends.size() == 1);
  CK(sends.size() == 1 && sends[0].copy == s && sends[0].len == kLen);
  CK(sh::owned_uploads()[2] == 1 && sh::owned_uploads()[3] == kLen);
  CK(!sh::owned_sends_waiting());
  done();
}

namespace {
int g_refused = 0;
bool g_host = false;
}  // namespace

// shadow.rs's owned_copy: the title-buffer pool's buffer refused (poolheap::refused) only when there is a host that
// did not make it; with none the Rust's closure returns at `host()?` first.
TEST(gpu_shadow_lookup_owned_pool_refused_only_with_a_host) {
  for (const int hosted : {0, 1, 2}) {
    fresh();
    auto h = sh::lookup_hooks();
    g_refused = 0;
    g_host = hosted == 1;
    h.pool_buffer = [](usize, u64, void** heap, u64* offset) {
      *heap = nullptr;
      *offset = 0;
      return true;
    };
    h.owned_title_buffer = [](u64, void*, u64) -> sh::HostRef { return nullptr; };
    h.pool_refused = [] { ++g_refused; };
    if (hosted != 2) h.host_present = [] { return g_host; };
    sh::set_lookup_hooks(h);
    constexpr u64 kStart = 0x5000'0000, kLen = 0x3000;
    sh::register_buffer(1, kStart, kLen);
    CK(sh::find(kStart, 16) == nullptr);
    // No host: not refused; a host (or no answer, as before): refused once.
    CK(g_refused == (hosted == 0 ? 0 : 1));
    done();
  }
}

namespace {

struct MockHeap {
  std::atomic<int> refs{1};
  std::atomic<int>* live_heaps = nullptr;
  explicit MockHeap(std::atomic<int>* live) noexcept : live_heaps(live) {
    live_heaps->fetch_add(1, std::memory_order_relaxed);
  }
  void add_ref() noexcept { refs.fetch_add(1, std::memory_order_relaxed); }
  void release() noexcept {
    if (refs.fetch_sub(1, std::memory_order_acq_rel) == 1) {
      live_heaps->fetch_sub(1, std::memory_order_relaxed);
      delete this;
    }
  }
};

class MockHeapRef {
 public:
  explicit MockHeapRef(MockHeap* owned) noexcept : heap_(owned) {}
  MockHeapRef(const MockHeapRef& other) noexcept : heap_(other.heap_) {
    if (heap_ != nullptr) heap_->add_ref();
  }
  MockHeapRef(MockHeapRef&& other) noexcept : heap_(std::exchange(other.heap_, nullptr)) {}
  MockHeapRef& operator=(MockHeapRef other) noexcept {
    std::swap(heap_, other.heap_);
    return *this;
  }
  ~MockHeapRef() {
    if (heap_ != nullptr) heap_->release();
  }
  [[nodiscard]] MockHeap* take() noexcept { return std::exchange(heap_, nullptr); }

 private:
  MockHeap* heap_ = nullptr;
};

struct MockResource {
  bool placed = false;
  std::atomic<int>* live_placed = nullptr;
  MockHeap* held_heap = nullptr;
  void* held_place = nullptr;

  MockResource(bool is_placed, std::atomic<int>* placed_counter) noexcept
      : placed(is_placed), live_placed(placed_counter) {
    if (placed && live_placed != nullptr) live_placed->fetch_add(1, std::memory_order_relaxed);
  }
  MockResource(const MockResource&) = delete;
  MockResource& operator=(const MockResource&) = delete;
  ~MockResource() {
    if (held_place != nullptr) {
      (*static_cast<const sh::com::UnknownVtbl* const*>(held_place))->release(held_place);
    }
    if (held_heap != nullptr) held_heap->release();
    if (placed && live_placed != nullptr) live_placed->fetch_sub(1, std::memory_order_relaxed);
  }
};

struct SlabStandIn {
  os::detail::Counts counts;
  os::detail::Slabs<MockHeapRef> slabs{&counts, std::nullopt};
  std::atomic<int> live_heaps{0};
  std::atomic<int> live_placed_buffers{0};
  int committed_buffers = 0;
  bool fail_placed_create = false;
  bool fail_pool_hold = false;
  bool fail_slab_hold = false;
};

SlabStandIn* g_slab_env = nullptr;

void install_slab_stand_in(SlabStandIn* env) {
  g_slab_env = env;
  auto h = sh::lookup_hooks();
  h.slab_place = [](u64 size, void** heap, u64* at, os::Placed* placed) {
    auto p = g_slab_env->slabs.place(
        size, []() -> std::optional<MockHeapRef> { return MockHeapRef(new MockHeap(&g_slab_env->live_heaps)); });
    if (!p) return false;
    *heap = p->heap.take();
    *at = p->at;
    *placed = std::move(p->placed);
    return true;
  };
  h.owned_title_buffer = [](u64, void* heap, u64) -> sh::HostRef {
    if (heap != nullptr) {
      if (g_slab_env->fail_placed_create) return nullptr;
      return std::make_shared<MockResource>(true, &g_slab_env->live_placed_buffers);
    }
    ++g_slab_env->committed_buffers;
    return std::make_shared<MockResource>(false, &g_slab_env->live_placed_buffers);
  };
  h.pool_hold = [](const sh::HostRef& buffer, void* heap) {
    if (g_slab_env->fail_pool_hold || !buffer || heap == nullptr) return false;
    auto* const h_ptr = static_cast<MockHeap*>(heap);
    h_ptr->add_ref();
    std::static_pointer_cast<MockResource>(buffer)->held_heap = h_ptr;
    return true;
  };
  h.slab_hold = [](const sh::HostRef& buffer, void* unknown) {
    if (g_slab_env->fail_slab_hold || !buffer || unknown == nullptr) return false;
    (*static_cast<const sh::com::UnknownVtbl* const*>(unknown))->add_ref(unknown);
    std::static_pointer_cast<MockResource>(buffer)->held_place = unknown;
    return true;
  };
  h.heap_release = [](void* heap) {
    if (heap != nullptr) static_cast<MockHeap*>(heap)->release();
  };
  sh::set_lookup_hooks(h);
}

}  // namespace

// Regression test for larp#3285: when a `Shadow` drops while descriptor tables, command lists or retire queues still
// retain a reference to its host buffer, `ownedslab::Placed` must live with the buffer rather than dropping with
// `Shadow`, so `ownedslab` `live` and `kept` stay exact and enforce `2 * live + kSlack`.
TEST(gpu_shadow_lookup_owned_slab_lifetime_follows_retained_buffer) {
  fresh();
  SlabStandIn env;
  install_slab_stand_in(&env);

  // 1. Single buffer retained past Shadow destruction.
  sh::HostRef retained_first;
  {
    constexpr u64 kStart = 0x6000'0000, kLen = os::kAlign;
    sh::register_buffer(1, kStart, kLen);
    sh::ShadowRef s = sh::find(kStart, 16);
    REQUIRE(s != nullptr);
    CK(env.live_placed_buffers.load() == 1 && env.committed_buffers == 0);
    CK(env.counts.live.load() == os::kAlign && env.counts.kept.load() == os::kHeap);
    // Simulate descriptor stage / command list holding a COM ref on ID3D12Resource, then unregistering and dropping
    // Shadow + rotating slabs.now away from the first heap.
    retained_first = s->buffer;
    sh::unregister(1, kStart);
    s.reset();
    env.slabs.now.reset();
  }
  CK(sh::counters().owned_live[0].load() == 0);
  // Shadow is gone and slabs.now is gone, yet the retained buffer still pins the 16 MiB heap and its Placed!
  CK(env.live_heaps.load() == 1);
  CK(env.counts.live.load() == os::kAlign);
  CK(env.counts.kept.load() == os::kHeap);

  retained_first.reset();
  CK(env.live_heaps.load() == 0);
  CK(env.counts.live.load() == 0);
  CK(env.counts.kept.load() == 0);

  // 2. Pinning one 1 MiB buffer per 16 MiB heap across 20 heaps (20 MiB retained buffers) while dropping every Shadow:
  // because Placed stays attached to the retained buffers, `kept` never exceeds `2 * retained_bytes + kSlack + kHeap`
  // (instead of undercounting live=0/kept=0 and pinning all 20 * 16 MiB = 320 MiB in Pool::Copies).
  std::vector<sh::HostRef> retained;
  for (u64 h_idx = 0; h_idx < 20; ++h_idx) {
    for (u64 slot = 0; slot < 16; ++slot) {
      const u64 addr = 0x6100'0000 + (h_idx * 16 + slot) * os::kLargest;
      sh::register_buffer(1, addr, os::kLargest);
      sh::ShadowRef s = sh::find(addr, 16);
      REQUIRE(s != nullptr);
      if (slot == 0) retained.push_back(s->buffer);
      sh::unregister(1, addr);
    }
  }
  CK(sh::counters().owned_live[0].load() == 0);
  const u64 live_now = env.counts.live.load();
  const u64 kept_now = env.counts.kept.load();
  const u64 pinned_heaps = static_cast<u64>(env.live_heaps.load());
  CK(kept_now == pinned_heaps * os::kHeap);
  CK(kept_now <= 2 * live_now + os::kSlack + os::kHeap);
  CK(kept_now < u64{320} << 20);
  CK(env.committed_buffers > 0);

  retained.clear();
  env.slabs.now.reset();
  CK(env.counts.live.load() == 0 && env.counts.kept.load() == 0 && env.live_heaps.load() == 0);
  g_slab_env = nullptr;
  done();
}

TEST(gpu_shadow_lookup_owned_slab_hold_failures_fall_back_without_leak) {
  for (const int failure : {0, 1, 2}) {
    fresh();
    SlabStandIn env;
    env.fail_placed_create = failure == 0;
    env.fail_pool_hold = failure == 1;
    env.fail_slab_hold = failure == 2;
    install_slab_stand_in(&env);

    constexpr u64 kStart = 0x6800'0000, kLen = os::kAlign;
    sh::register_buffer(1, kStart, kLen);
    sh::ShadowRef s = sh::find(kStart, 16);
    REQUIRE(s != nullptr);
    // Fell back cleanly to a committed buffer, and neither Placed nor the placed buffer nor an extra heap ref leaked.
    CK(env.committed_buffers == 1);
    CK(env.live_placed_buffers.load() == 0);
    CK(env.counts.live.load() == 0);
    env.slabs.now.reset();
    CK(env.counts.kept.load() == 0);
    CK(env.live_heaps.load() == 0);

    sh::unregister(1, kStart);
    s.reset();
    g_slab_env = nullptr;
    done();
  }
}

#if defined(_WIN32)
namespace {
ID3D12Device* g_d3d_device = nullptr;

// Each real-device test owns its final partially filled slab. Let it go only
// after the lookup table and the test's local references have been released.
struct RestoreSlabDevice {
  os::OwnedslabHooks hooks = os::ownedslab_hooks();
  std::pair<u64, u64> baseline = os::counts();
  ~RestoreSlabDevice() {
    done();
    os::detail::release_heap_for_tests();
    CK(os::counts() == baseline);
    os::set_ownedslab_hooks(hooks);
    g_d3d_device->Release();
    g_d3d_device = nullptr;
  }
};
}  // namespace

TEST(gpu_shadow_lookup_real_d3d12_resource_holds_placed_until_last_com_release) {
  const HMODULE d3d12 = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  REQUIRE(d3d12 != nullptr);
  using Create = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
  const auto create = reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(d3d12, "D3D12CreateDevice")));
  REQUIRE(create != nullptr);
  if (FAILED(
          create(nullptr, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&g_d3d_device))) ||
      g_d3d_device == nullptr) {
    std::printf("  (no host D3D12 device: SetPrivateDataInterface lifetime not tested on hardware)\n");
    return;
  }

  fresh();
  RestoreSlabDevice restore;
  os::OwnedslabHooks oh;
  oh.host_device = [] { return g_d3d_device; };
  os::set_ownedslab_hooks(oh);

  auto h = sh::lookup_hooks();
  h.slab_place = [](u64 size, void** heap, u64* at, os::Placed* placed) {
    auto p = os::place(size);
    if (!p) return false;
    *heap = p->heap;
    *at = p->at;
    *placed = std::move(p->placed);
    return true;
  };
  h.owned_title_buffer = [](u64 size, void* heap, u64 offset) -> sh::HostRef {
    D3D12_RESOURCE_DESC desc{};
    larp::gpu::poolheap::buffer_desc(size, &desc);
    ID3D12Resource* buffer = nullptr;
    HRESULT hr = E_FAIL;
    if (heap != nullptr) {
      hr =
          g_d3d_device->CreatePlacedResource(static_cast<ID3D12Heap*>(heap), offset, &desc, D3D12_RESOURCE_STATE_COMMON,
                                             nullptr, __uuidof(ID3D12Resource), reinterpret_cast<void**>(&buffer));
    } else {
      D3D12_HEAP_PROPERTIES props{};
      props.Type = D3D12_HEAP_TYPE_DEFAULT;
      hr = g_d3d_device->CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON,
                                                 nullptr, __uuidof(ID3D12Resource), reinterpret_cast<void**>(&buffer));
    }
    if (FAILED(hr) || buffer == nullptr) return nullptr;
    return sh::HostRef(buffer, [](void* p) { static_cast<ID3D12Resource*>(p)->Release(); });
  };
  h.pool_hold = [](const sh::HostRef& buffer, void* heap) {
    return buffer != nullptr &&
           larp::gpu::poolheap::hold(static_cast<ID3D12Resource*>(buffer.get()), static_cast<ID3D12Heap*>(heap));
  };
  h.slab_hold = [](const sh::HostRef& buffer, void* unknown) {
    static constexpr GUID kKey = {0xa3a1cfd4, 0x3be4, 0x4344, {0x8a, 0x6d, 0xb8, 0xb3, 0x6d, 0xe3, 0x9f, 0x24}};
    return buffer != nullptr && unknown != nullptr &&
           SUCCEEDED(static_cast<ID3D12Resource*>(buffer.get())
                         ->SetPrivateDataInterface(kKey, static_cast<IUnknown*>(unknown)));
  };
  h.heap_release = [](void* heap) {
    if (heap != nullptr) static_cast<ID3D12Heap*>(heap)->Release();
  };
  sh::set_lookup_hooks(h);

  const auto before = os::counts();
  constexpr u64 kStart = 0x7000'0000, kLen = os::kAlign;
  sh::register_buffer(1, kStart, kLen);
  sh::ShadowRef s = sh::find(kStart, 16);
  REQUIRE(s != nullptr && s->buffer != nullptr);
  CK(os::counts().first == before.first + os::kAlign);

  // Retain raw COM reference on ID3D12Resource across Shadow teardown.
  auto* const raw = static_cast<ID3D12Resource*>(s->buffer.get());
  raw->AddRef();
  sh::unregister(1, kStart);
  s.reset();
  CK(sh::counters().owned_live[0].load() == 0);
  CK(os::counts().first == before.first + os::kAlign);

  // Last COM Release on ID3D12Resource destroys private-data ComHold<Placed> and decrements ownedslab::counts().first.
  CK(raw->Release() == 0);
  CK(os::counts().first == before.first);
}

namespace {

struct DestroyProbe {
  std::atomic<u32>* count = nullptr;
  DestroyProbe() noexcept = default;
  explicit DestroyProbe(std::atomic<u32>* c) noexcept : count(c) {}
  DestroyProbe(DestroyProbe&& o) noexcept : count(std::exchange(o.count, nullptr)) {}
  DestroyProbe& operator=(DestroyProbe&& o) noexcept {
    if (this != &o) count = std::exchange(o.count, nullptr);
    return *this;
  }
  DestroyProbe(const DestroyProbe&) = delete;
  DestroyProbe& operator=(const DestroyProbe&) = delete;
  ~DestroyProbe() noexcept {
    if (count != nullptr) count->fetch_add(1, std::memory_order_release);
  }
};

struct DeferredComRef {
  ID3D12Resource* resource = nullptr;
  std::atomic<u32>* release_ret = nullptr;
  std::atomic<u32>* release_tid = nullptr;
  DeferredComRef(ID3D12Resource* r, std::atomic<u32>* ret, std::atomic<u32>* tid) noexcept
      : resource(r), release_ret(ret), release_tid(tid) {}
  DeferredComRef(DeferredComRef&& o) noexcept
      : resource(std::exchange(o.resource, nullptr)), release_ret(o.release_ret), release_tid(o.release_tid) {}
  DeferredComRef& operator=(DeferredComRef&&) = delete;
  DeferredComRef(const DeferredComRef&) = delete;
  DeferredComRef& operator=(const DeferredComRef&) = delete;
  ~DeferredComRef() noexcept {
    if (resource != nullptr) {
      if (release_tid != nullptr) release_tid->store(GetCurrentThreadId(), std::memory_order_release);
      const u32 left = resource->Release();
      if (release_ret != nullptr) release_ret->store(left, std::memory_order_release);
    }
  }
};

std::atomic<u32> g_heaps_created{0};
std::atomic<bool> g_probe_next_heap{false};
std::atomic<u32> g_heap_destroyed{0};

}  // namespace

TEST(gpu_shadow_lookup_real_d3d12_deferred_gpu_completion_destroys_resource_placed_and_heap) {
  const HMODULE d3d12 = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  REQUIRE(d3d12 != nullptr);
  using Create = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
  const auto create = reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(d3d12, "D3D12CreateDevice")));
  REQUIRE(create != nullptr);
  if (FAILED(
          create(nullptr, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&g_d3d_device))) ||
      g_d3d_device == nullptr) {
    std::printf("  (no host D3D12 device: deferred GPU completion lifetime not tested on hardware)\n");
    return;
  }

  // {C4B760D8-8789-4F0F-96F4-4CCEA9D91F11}
  static constexpr GUID kResProbeKey = {0xc4b760d8, 0x8789, 0x4f0f, {0x96, 0xf4, 0x4c, 0xce, 0xa9, 0xd9, 0x1f, 0x11}};
  // {95B1C63E-F5A1-44F0-B4E0-E46F4E73E822}
  static constexpr GUID kHeapProbeKey = {0x95b1c63e, 0xf5a1, 0x44f0, {0xb4, 0xe0, 0xe4, 0x6f, 0x4e, 0x73, 0xe8, 0x22}};

  // The destruction probe must outlive lookup cleanup on a failed REQUIRE.
  std::atomic<u32> res_destroyed{0};
  fresh();
  RestoreSlabDevice restore;
  g_heaps_created.store(0, std::memory_order_relaxed);
  g_probe_next_heap.store(false, std::memory_order_relaxed);
  g_heap_destroyed.store(0, std::memory_order_relaxed);

  os::OwnedslabHooks oh;
  oh.host_device = [] { return g_d3d_device; };
  oh.hostmem_heap = [](ID3D12Heap* heap) {
    g_heaps_created.fetch_add(1, std::memory_order_relaxed);
    if (g_probe_next_heap.exchange(false, std::memory_order_acq_rel)) {
      const bool ok = sh::com::ComHold<DestroyProbe>::hold(DestroyProbe{&g_heap_destroyed}, [&](void* unknown) {
        return SUCCEEDED(heap->SetPrivateDataInterface(kHeapProbeKey, static_cast<IUnknown*>(unknown)));
      });
      CK(ok);
    }
  };
  os::set_ownedslab_hooks(oh);

  auto h = sh::lookup_hooks();
  h.slab_place = [](u64 size, void** heap, u64* at, os::Placed* placed) {
    auto p = os::place(size);
    if (!p) return false;
    *heap = p->heap;
    *at = p->at;
    *placed = std::move(p->placed);
    return true;
  };
  h.owned_title_buffer = [](u64 size, void* heap, u64 offset) -> sh::HostRef {
    D3D12_RESOURCE_DESC desc{};
    larp::gpu::poolheap::buffer_desc(size, &desc);
    ID3D12Resource* buffer = nullptr;
    HRESULT hr = E_FAIL;
    if (heap != nullptr) {
      hr = g_d3d_device->CreatePlacedResource(static_cast<ID3D12Heap*>(heap), offset, &desc,
                                              D3D12_RESOURCE_STATE_COMMON, nullptr, __uuidof(ID3D12Resource),
                                              reinterpret_cast<void**>(&buffer));
    }
    if (FAILED(hr) || buffer == nullptr) return nullptr;
    return sh::HostRef(buffer, [](void* p) { static_cast<ID3D12Resource*>(p)->Release(); });
  };
  h.pool_hold = [](const sh::HostRef& buffer, void* heap) {
    return buffer != nullptr &&
           larp::gpu::poolheap::hold(static_cast<ID3D12Resource*>(buffer.get()), static_cast<ID3D12Heap*>(heap));
  };
  h.slab_hold = [](const sh::HostRef& buffer, void* unknown) {
    static constexpr GUID kKey = {0xa3a1cfd4, 0x3be4, 0x4344, {0x8a, 0x6d, 0xb8, 0xb3, 0x6d, 0xe3, 0x9f, 0x24}};
    return buffer != nullptr && unknown != nullptr &&
           SUCCEEDED(static_cast<ID3D12Resource*>(buffer.get())
                         ->SetPrivateDataInterface(kKey, static_cast<IUnknown*>(unknown)));
  };
  h.heap_release = [](void* heap) {
    if (heap != nullptr) static_cast<ID3D12Heap*>(heap)->Release();
  };
  sh::set_lookup_hooks(h);

  // Rotate to a freshly created slab (Heap #1) with a destruction probe attached to its ID3D12Heap.
  g_probe_next_heap.store(true, std::memory_order_release);
  const u32 heaps_start = g_heaps_created.load(std::memory_order_relaxed);
  for (usize i = 0; i < 18 && g_heaps_created.load(std::memory_order_relaxed) == heaps_start; ++i) {
    auto p = os::place(os::kLargest);
    REQUIRE(p.has_value());
    p->heap->Release();
  }
  REQUIRE(g_heaps_created.load(std::memory_order_relaxed) == heaps_start + 1);
  REQUIRE(!g_probe_next_heap.load(std::memory_order_acquire));
  const auto before_alloc = os::counts();

  // Place a 64 KiB owned copy inside Heap #1 and attach a resource destruction probe.
  constexpr u64 kStart = 0x7100'0000, kLen = os::kAlign;
  sh::register_buffer(1, kStart, kLen);
  sh::ShadowRef s = sh::find(kStart, 16);
  REQUIRE(s != nullptr && s->buffer != nullptr);
  CK(g_heaps_created.load(std::memory_order_relaxed) == heaps_start + 1);
  CK(os::counts().first == before_alloc.first + kLen);

  auto* const raw = static_cast<ID3D12Resource*>(s->buffer.get());
  CK(sh::com::ComHold<DestroyProbe>::hold(DestroyProbe{&res_destroyed}, [&](void* unknown) {
    return SUCCEEDED(raw->SetPrivateDataInterface(kResProbeKey, static_cast<IUnknown*>(unknown)));
  }));

  // Advance ownedslab::g_slabs to Heap #2 so only the placed ID3D12Resource keeps Heap #1 and its Book alive.
  const u32 heaps_before_rotate = g_heaps_created.load(std::memory_order_relaxed);
  for (usize i = 0; i < 18 && g_heaps_created.load(std::memory_order_relaxed) == heaps_before_rotate; ++i) {
    auto p = os::place(os::kLargest);
    REQUIRE(p.has_value());
    p->heap->Release();
  }
  REQUIRE(g_heaps_created.load(std::memory_order_relaxed) == heaps_before_rotate + 1);
  const u64 kept_two_heaps = os::counts().second;
  CK(kept_two_heaps >= before_alloc.second + os::kHeap);
  CK(g_heap_destroyed.load(std::memory_order_acquire) == 0);
  CK(res_destroyed.load(std::memory_order_acquire) == 0);

  // Set up real D3D12 GPU work touching the placed resource (upload -> CopyBufferRegion -> fence).
  D3D12_COMMAND_QUEUE_DESC qdesc{};
  qdesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
  ID3D12CommandQueue* queue = nullptr;
  REQUIRE(SUCCEEDED(g_d3d_device->CreateCommandQueue(&qdesc, __uuidof(ID3D12CommandQueue),
                                                     reinterpret_cast<void**>(&queue))));
  ID3D12CommandAllocator* alloc = nullptr;
  REQUIRE(SUCCEEDED(g_d3d_device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
                                                         __uuidof(ID3D12CommandAllocator),
                                                         reinterpret_cast<void**>(&alloc))));
  ID3D12GraphicsCommandList* list = nullptr;
  REQUIRE(SUCCEEDED(g_d3d_device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc, nullptr,
                                                    __uuidof(ID3D12GraphicsCommandList),
                                                    reinterpret_cast<void**>(&list))));
  ID3D12Fence* fence = nullptr;
  REQUIRE(SUCCEEDED(g_d3d_device->CreateFence(0, D3D12_FENCE_FLAG_NONE, __uuidof(ID3D12Fence),
                                              reinterpret_cast<void**>(&fence))));
  const HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
  REQUIRE(event != nullptr);

  D3D12_HEAP_PROPERTIES upload_props{};
  upload_props.Type = D3D12_HEAP_TYPE_UPLOAD;
  D3D12_RESOURCE_DESC upload_desc{};
  upload_desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  upload_desc.Width = kLen;
  upload_desc.Height = 1;
  upload_desc.DepthOrArraySize = 1;
  upload_desc.MipLevels = 1;
  upload_desc.SampleDesc.Count = 1;
  upload_desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  ID3D12Resource* upload = nullptr;
  REQUIRE(SUCCEEDED(g_d3d_device->CreateCommittedResource(&upload_props, D3D12_HEAP_FLAG_NONE, &upload_desc,
                                                          D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                                          __uuidof(ID3D12Resource),
                                                          reinterpret_cast<void**>(&upload))));
  void* mapped = nullptr;
  REQUIRE(SUCCEEDED(upload->Map(0, nullptr, &mapped)));
  std::memset(mapped, 0x5a, static_cast<usize>(kLen));
  upload->Unmap(0, nullptr);

  list->CopyBufferRegion(raw, 0, upload, 0, kLen);
  REQUIRE(SUCCEEDED(list->Close()));

  std::atomic<u32> release_ret{~u32{0}};
  std::atomic<u32> release_tid{0};
  const u32 main_tid = GetCurrentThreadId();
  {
    larp::gpu::host::Retirement ret;
    ret.release_held = [] { return true; };
    auto guard = ret.enter_submit_guard();

    ID3D12CommandList* const lists[] = {list};
    queue->ExecuteCommandLists(1, lists);
    REQUIRE(SUCCEEDED(queue->Signal(fence, 1)));
    const u64 sub = std::move(guard).advance_started();

    // Hold the deferred GPU retirement COM reference, then tear down Shadow while the submission is in flight.
    raw->AddRef();
    ret.retire_release(static_cast<usize>(kLen),
                       larp::gpu::host::Retired(DeferredComRef(raw, &release_ret, &release_tid)));
    sh::unregister(1, kStart);
    s.reset();

    // While GPU completion is pending: Shadow is gone, but resource, ComHold<Placed>, and Heap #1 stay alive.
    CK(sh::counters().owned_live[0].load() == 0);
    CK(res_destroyed.load(std::memory_order_acquire) == 0);
    CK(g_heap_destroyed.load(std::memory_order_acquire) == 0);
    CK(os::counts().first == before_alloc.first + kLen);
    CK(os::counts().second == kept_two_heaps);

    // Wait for deferred GPU completion on the real hardware fence.
    if (fence->GetCompletedValue() < 1) {
      REQUIRE(SUCCEEDED(fence->SetEventOnCompletion(1, event)));
      REQUIRE(WaitForSingleObject(event, 10'000) == WAIT_OBJECT_0);
    }
    CK(g_d3d_device->GetDeviceRemovedReason() == S_OK);

    // After GPU completion but before retirement bury: only the retired COM reference remains, nothing destroyed yet.
    raw->AddRef();
    CK(raw->Release() == 1);
    CK(res_destroyed.load(std::memory_order_acquire) == 0);
    CK(g_heap_destroyed.load(std::memory_order_acquire) == 0);
    CK(os::counts().first == before_alloc.first + kLen);
    CK(os::counts().second == kept_two_heaps);

    // Bury the finished submission: larp-reaper drops the final COM ref off-thread; ~Retirement() joins the reaper.
    ret.finished.store(sub, std::memory_order_seq_cst);
    ret.bury(sub);
  }

  // After final COM release on the reaper thread: resource, ComHold<Placed>, Book, and 16 MiB ID3D12Heap all gone.
  CK(release_ret.load(std::memory_order_acquire) == 0);
  CK(release_tid.load(std::memory_order_acquire) != 0);
  CK(release_tid.load(std::memory_order_acquire) != main_tid);
  CK(res_destroyed.load(std::memory_order_acquire) == 1);
  CK(os::counts().first == before_alloc.first);
  CK(os::counts().second == kept_two_heaps - os::kHeap);
  CK(g_heap_destroyed.load(std::memory_order_acquire) == 1);
  CK(g_d3d_device->GetDeviceRemovedReason() == S_OK);

  upload->Release();
  CloseHandle(event);
  fence->Release();
  list->Release();
  alloc->Release();
  queue->Release();
}
#endif
