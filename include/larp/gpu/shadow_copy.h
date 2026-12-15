// A title buffer's host copy (port of larp-gpu shadow.rs at 06c7b857: its
// `Shadow`; `gpu/shadow.h` has the arithmetic, `gpu/shadow_table.h` the table
// of title buffers).
//
// Title buffers are title memory, which the host GPU cannot read, so a buffer
// a draw uses gets a host buffer of its size, and the ranges each submission
// reads are brought up to date from title memory before it runs: the 64 KiB
// pages the title wrote since they were last copied (`CopyHooks::writes`),
// all of it where the memory is not watched. A title GPU address inside the
// buffer is the same offset in its copy. Ranges shaders write go back to
// title memory after the submission: they are declared (`writing`,
// `closing`), counted per submission (`detail::Flights`), compared with the
// bytes taken before it ran (the snapshot, `take_snapshots`, `find_all`) and
// merged (`copy_back_with`, `relay_merge`, the card's `card_merge`), storing
// into title memory only the runs the card changed.
//
// Here: the copy itself and everything it does with its own bytes and title
// memory, and the pool of threads the snapshots and compares are spread over
// (`wide_run`). Not here yet: the making of copies on the host (the
// committed, card, mapped, owned, fed and uploaded buffers), the lookup that
// makes them (`find`, `found`, the windows outside buffers) and the uploads
// of owned copies. The host's buffers are opaque here (`HostRef`); what a
// copy asks of `host`, `watch`, `pieces` and a host list goes through
// `CopyHooks`, what the pool asks of host and stall.rs `WideHooks`.
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/bufobj.h"
#include "larp/gpu/finals.h"
#include "larp/gpu/shadow.h"

namespace larp::gpu::shadow {

// A host object (a buffer, a heap), held while this lives.
using HostRef = std::shared_ptr<void>;

// A value a host object holds as private data (`SetPrivateDataInterface`),
// let go when the object lets go of it: when the object is destroyed, after
// the last COM reference to it (descriptor slots, lists, retirements), not
// when the copy that made it is. The holder is a COM object of our own: an
// `IUnknown` laid out as a POD with a constexpr table of three functions.
namespace com {

// A GUID's layout.
struct Guid {
  u32 data1;
  u16 data2;
  u16 data3;
  u8 data4[8];
  [[nodiscard]] friend constexpr bool operator==(const Guid& a, const Guid& b) noexcept {
    if (a.data1 != b.data1 || a.data2 != b.data2 || a.data3 != b.data3) return false;
    for (usize i = 0; i < 8; ++i)
      if (a.data4[i] != b.data4[i]) return false;
    return true;
  }
};
static_assert(sizeof(Guid) == 16 && std::is_standard_layout_v<Guid>);

// {00000000-0000-0000-C000-000000000046}
inline constexpr Guid kIidUnknown{0x00000000, 0x0000, 0x0000, {0xc0, 0, 0, 0, 0, 0, 0, 0x46}};
inline constexpr i32 kOk = 0;
inline constexpr i32 kNoInterface = static_cast<i32>(0x80004002u);
inline constexpr i32 kPointer = static_cast<i32>(0x80004003u);

#if defined(_WIN32)
#define LARP_COM_CALL __stdcall
#else
#define LARP_COM_CALL
#endif

// IUnknown's table: QueryInterface, AddRef, Release (`REFIID` is a pointer
// in the ABI).
struct UnknownVtbl {
  i32(LARP_COM_CALL* query_interface)(void* self, const Guid* iid, void** out) noexcept;
  u32(LARP_COM_CALL* add_ref)(void* self) noexcept;
  u32(LARP_COM_CALL* release)(void* self) noexcept;
};
static_assert(std::is_standard_layout_v<UnknownVtbl> && sizeof(UnknownVtbl) == 3 * sizeof(void*));

// The table of a `Hold` (one per held type, constant).
template <class Hold>
inline constexpr UnknownVtbl kHoldVtbl{&Hold::query_interface, &Hold::add_ref, &Hold::release};

// The COM object holding a `T`: the table first, as the ABI has it, then
// the value and the count of references.
template <typename T>
  requires(std::is_nothrow_move_constructible_v<T> && std::is_nothrow_destructible_v<T>)
struct ComHold {
  const UnknownVtbl* vtbl;
  alignas(T) std::byte storage[sizeof(T)];
  std::atomic<u32> refs;

  // Hands `value` to `attach(unknown)` (true: the host object took a
  // reference of its own to `unknown`). True: the value lives until the
  // last reference to the holder is let go. False: it was let go here
  // (attach refused, or no memory for the holder).
  template <class Attach>
  [[nodiscard]] static bool hold(T value, Attach&& attach) noexcept {
    static_assert(std::is_standard_layout_v<ComHold>);
    static_assert(offsetof(ComHold, vtbl) == 0);
    static_assert(std::is_invocable_r_v<bool, Attach&, void*>);
    ComHold* const h = new (std::nothrow) ComHold;
    if (h == nullptr) return false;
    h->vtbl = &kHoldVtbl<ComHold>;
    h->refs.store(1, std::memory_order_relaxed);
    ::new (static_cast<void*>(h->storage)) T(std::move(value));
    const bool attached = attach(static_cast<void*>(h));
    // Ours: if attached, the host object's reference keeps it.
    (void)release(h);
    return attached;
  }

  static i32 LARP_COM_CALL query_interface(void* self, const Guid* iid, void** out) noexcept {
    if (out == nullptr) return kPointer;
    if (iid == nullptr || !(*iid == kIidUnknown)) {
      *out = nullptr;
      return kNoInterface;
    }
    (void)add_ref(self);
    *out = self;
    return kOk;
  }
  static u32 LARP_COM_CALL add_ref(void* self) noexcept {
    return of(self)->refs.fetch_add(1, std::memory_order_relaxed) + 1;
  }
  static u32 LARP_COM_CALL release(void* self) noexcept {
    ComHold* const h = of(self);
    const u32 left = h->refs.fetch_sub(1, std::memory_order_acq_rel) - 1;
    if (left == 0) {
      std::destroy_at(h->value());
      delete h;
    }
    return left;
  }

  // The held value.
  [[nodiscard]] T* value() noexcept { return std::launder(reinterpret_cast<T*>(storage)); }
  [[nodiscard]] static ComHold* of(void* self) noexcept { return static_cast<ComHold*>(self); }
};

}  // namespace com
// The watch's page of title memory.
inline constexpr usize kPage = usize{64} << 10;
// A copy in the card's memory: the least size, and the most in all.
inline constexpr u64 kCardLeast = u64{1} << 20;
inline constexpr u64 kCardMost = u64{1024} << 20;

struct Shadow;
using ShadowRef = std::shared_ptr<Shadow>;

// What the watch says of a range: its asking's number, and the pages
// written with the asking each was last written before, in page order.
struct Writes {
  u64 now = 0;
  std::vector<std::pair<usize, u64>> written;
};

// What a copy takes from host, the watch, the buffers of pieces and a host
// list (`list`: the list's own pointer; `ask`: who asks, for diagnostics).
struct CopyHooks {
  // host::moment, host::note_used.
  u64 (*moment)() = nullptr;
  void (*note_used)(std::atomic<u64>& used) = nullptr;
  // host::read_into: title memory at `from` into `into`; false if it is not there.
  bool (*read_into)(const u8* from, std::span<u8> into) = nullptr;
  // host::copy_mapped and write_mapped.
  void (*copy_mapped)(u8* to, const u8* from, usize n, bool streamed) = nullptr;
  void (*write_mapped)(u8* to, const u8* from, usize n) = nullptr;
  // The buffer's bytes and creation flags.
  std::pair<u64, u32> (*shape)(const HostRef& buffer) = nullptr;
  // host's uav_buffer_from: a buffer of `bytes` placed at `from` of `heap`, named.
  HostRef (*buffer_from)(const HostRef& heap, u64 from, u64 bytes, u64 element) = nullptr;
  // watch::writes (the journal, else the kernel, else the guards) and
  // watch::asked (the submission's asking alone); none: not watched.
  std::optional<Writes> (*writes)(usize from, usize to) = nullptr;
  std::optional<Writes> (*asked)(usize from, usize to) = nullptr;
  // watch::opening: the guards of these pieces (address, bytes) opened together.
  void (*opening)(std::span<const Range> pieces) = nullptr;
  // watch::our_write: `body(ctx)` stores into `[start, start + len)` of title memory.
  void (*our_write)(usize start, usize len, void (*body)(void*), void* ctx) = nullptr;
  // pieces::gpu_written.
  void (*pieces_gpu_written)(u64 address, u64 len) = nullptr;
  // The host list: hold_copy (whether it is the list's first use of the copy),
  // note_open_use, defer_refresh, defer_exact, defer_gpu_write, note_readback.
  bool (*hold_copy)(void* list, const ShadowRef& copy) = nullptr;
  bool (*note_open_use)(void* list, const bufobj::ObjectRef& object) = nullptr;
  void (*defer_refresh)(void* list, const ShadowRef& copy, usize address, usize len, u32 ask) = nullptr;
  void (*defer_exact)(void* list, const ShadowRef& copy, usize address, usize len, u32 ask) = nullptr;
  void (*defer_gpu_write)(void* list, const ShadowRef& copy, usize address, usize len) = nullptr;
  void (*note_readback)(void* list, const ShadowRef& copy, usize address, usize len) = nullptr;
};
void set_copy_hooks(const CopyHooks& hooks) noexcept;
// The table in use (read it, change entries, set it back: set_copy_hooks takes a whole table).
[[nodiscard]] const CopyHooks& copy_hooks() noexcept;

// Of a copy in the card's memory: the rest of it.
struct Card {
  // The CPU's side (`Shadow::data` maps it).
  HostRef staging;
  // The card's copy of the bytes before a submission, once made.
  std::mutex before_lock;
  HostRef before;
  // What changed on the CPU's side and has not gone up, by offset.
  std::mutex dirty_lock;
  std::vector<Range> dirty;
  // What went up, with the submission it went up as.
  std::mutex sent_lock;
  std::vector<std::tuple<usize, usize, u64>> sent;
  u64 size = 0;
};

// The host heap a fed copy's buffer is placed in, from `kLead` to its end,
// and the buffers placed in it from another 64 KiB line on.
struct Lines {
  HostRef heap;
  u64 bytes = 0;
  std::mutex made_lock;
  std::vector<std::pair<u64, HostRef>> made;
};

// A buffer of a fed heap on an element's grid: the buffer, the offset of the
// address in it, and its bytes.
struct OnElement {
  HostRef buffer;
  u64 at = 0;
  u64 bytes = 0;
};

// A host copy.
struct Shadow {
  Shadow() = default;
  Shadow(const Shadow&) = delete;
  Shadow& operator=(const Shadow&) = delete;
  ~Shadow();

  // A number no other copy has had.
  u64 id = 0;
  // Of a copy of memory the GPU owns: a buffer of the write-combined heap
  // the GPU owns from its creation to its release, not the alias pool.
  bool taken = false;
  // Of a taken buffer's copy: a readback object (`readback_object` once
  // `copyback` is ported).
  bool readback = false;
  std::shared_ptr<void> readback_object;
  // A buffer object the CPU writes and the GPU only reads.
  bufobj::ObjectRef uploaded;
  // The bytes last queued for `uploaded`'s copy, and whether they are set:
  // a production upload skips ranges whose bytes did not change. Guarded by
  // shadow_lookup's sends lock.
  std::vector<u8> uploaded_last;
  bool uploaded_last_valid = false;

  HostRef buffer;
  u8* data = nullptr;
  u64 gpu_base = 0;
  // Where the title buffer starts and how long it is.
  u64 start = 0;
  u64 len = 0;
  // Per page of title memory from `start`'s on: the asking after which it was last copied (0: never).
  std::mutex copied_lock;
  std::vector<u64> copied;
  // Whether the memory is write-watched: 0 unknown, 1 yes, `kNotWatched`.
  std::atomic<u8> watched{0};
  // Ranges shaders of a submission not yet copied back may be writing, and
  // how many submissions declared each (`flights`, locked inside `pending`'s lock).
  std::mutex pending_lock;
  detail::Pending pending;
  // Mutate with pending_lock held. Readers seeing true still take the
  // lock before accessing pending or its snapshot.
  std::atomic<bool> has_pending{false};
  std::mutex flights_lock;
  detail::Flights flights;
  // The copy's bytes before the submission ran, for the ranges of `pending`.
  std::mutex before_lock;
  std::optional<std::vector<u8>> before;
  std::atomic<u64> used{0};
  std::array<std::atomic<u64>, 2> asked{~u64{0}, 0};
  std::atomic<u64> unsized_asks{0};
  std::unique_ptr<Card> card;
  std::atomic<u64> seen{~u64{0}};
  // A window of title memory outside buffers.
  bool window = false;
  // `buffer` is in the card's memory and `data` maps it there.
  bool mapped = false;
  // The memory is the GPU's: `data` is null and nothing is copied either way.
  bool owned_memory = false;
  // A buffer of pieces; the title's graphics heap fed in the card's memory.
  bool pieces = false;
  bool fed_heap = false;
  std::unique_ptr<Lines> lines;
  finals::Held held;
  // Whether this copy is counted (`make`, `make_pieces`), for its release.
  bool counted = false;

  // A copy over `[start, start + len)`, mirrored from title memory into `data`.
  [[nodiscard]] static ShadowRef make(HostRef buffer, u8* data, u64 gpu, u64 start, u64 len);
  // A buffer of pieces, over the pieces' addresses of its slots.
  [[nodiscard]] static ShadowRef make_pieces(HostRef buffer, u64 gpu, u64 start, u64 len);

  [[nodiscard]] u64 gpu(u64 address) const noexcept { return gpu_base + (address - start); }
  [[nodiscard]] std::pair<u64, u64> span() const noexcept { return {start, len}; }
  [[nodiscard]] std::optional<u64> offset_in(u64 address) const noexcept {
    return address >= start && address - start < len ? std::optional<u64>(address - start) : std::nullopt;
  }
  [[nodiscard]] u64 left(u64 address) const noexcept { return start + len > address ? start + len - address : 0; }
  // As `left`, up to the 64 KiB line of a copy of memory the GPU owns.
  [[nodiscard]] u64 room(u64 address) const noexcept;
  [[nodiscard]] bool unwatched() const noexcept;
  [[nodiscard]] u64 offset(u64 address) const noexcept { return address - start; }
  [[nodiscard]] bool only_held() const noexcept { return owned_memory; }
  [[nodiscard]] bool pieces_buffer() const noexcept { return pieces; }
  [[nodiscard]] bool owned() const noexcept { return owned_memory && !uploaded && !fed_heap; }
  [[nodiscard]] bool has_grids() const noexcept { return lines != nullptr; }
  [[nodiscard]] bool fed() const noexcept { return fed_heap; }
  [[nodiscard]] bool writes_stay() const noexcept { return fed_heap; }
  [[nodiscard]] bool is_uploaded() const noexcept { return uploaded != nullptr; }
  [[nodiscard]] bool carded() const noexcept { return card != nullptr; }
  [[nodiscard]] std::pair<u64, u32> host_shape();
  // The buffer of a fed heap for typed views of `element`-byte elements at `address`.
  [[nodiscard]] std::optional<OnElement> on_element(u64 address, u64 element);

  void used_again();
  // The list's uses (statics: they hand the list the copy's shared pointer).
  static void used_by(const ShadowRef& self, void* list, u64 address, u64 len, u32 ask);
  static void refresh(const ShadowRef& self, void* list, u64 address, u64 len, u32 ask);
  static bool owned_use(const ShadowRef& self, void* list, u64 address, u64 asked_len, u32 ask);
  static void refresh_exact(const ShadowRef& self, void* list, u64 address, u64 len, u32 ask);
  static void gpu_writes(const ShadowRef& self, void* list, u64 address, u64 len);

  // `[address, address + len)` cut to the copy, as offsets.
  [[nodiscard]] Range inside(usize address, usize len) const noexcept;
  // The range is closed to refreshes (a card copy writes it); shaders write it.
  void closing(usize address, usize len);
  void writing(usize address, usize len);
  // What shaders wrote in the range goes back; `found`: the pieces that differ (`find_all`).
  usize copy_back_with(usize address, usize len, std::vector<Range> found);
  void relay_compared(usize address, usize len);
  usize relay_merge(usize at, usize n, std::vector<u8>& now, std::vector<u8>& title);
  void copy_back_done(std::span<const Range> ranges);
  [[nodiscard]] bool writes_pending();
  [[nodiscard]] std::optional<usize> stale_why(usize address, usize len);
  // The title's writes under declared ranges put in; true: the flights are to be settled first.
  bool merge_under_writes(usize address, usize len, usize& runs_left);
  // Brings the range up to date; the bytes copied.
  usize update(usize address, usize len);
  // The ranges taken whole: how many, the bytes copied, the bytes left to shaders.
  std::array<usize, 3> take_exact(std::span<const Range> ranges);

  void card_changed(usize from, usize to);
  // The CPU's side, the card's bytes before (if made), the size.
  struct Sides {
    HostRef staging;
    HostRef before;
    u64 size = 0;
  };
  [[nodiscard]] std::optional<Sides> card_sides();
  template <class Make>
  bool card_make_before(Make&& make);
  [[nodiscard]] std::optional<CardSpan> card_span(usize address, usize end) const noexcept;
  [[nodiscard]] CardSpan card_run(usize from, usize to) const noexcept;
  [[nodiscard]] Range card_piece(const CardSpan& span, u32 i) const noexcept;
  void opening(std::span<const Range> pieces);
  usize card_merge(usize at, std::span<const u8> gpu, std::vector<u8>& title);
  usize card_merge_relay(usize at, std::span<const u8> gpu, u64 fetched_after, std::vector<u8>& title);

 private:
  void compared(usize from, usize to);
  std::optional<usize> update_final(std::span<const Range> gaps);
  struct Piece {
    usize a = 0;
    usize b = 0;
    Range span;
  };
  usize update_pieces(std::span<const Piece> pieces);
  usize copy_stale_pieces(std::span<const Range> pieces, Range span, u64 now,
                          std::span<const std::pair<usize, u64>> written);
  usize update_free(usize from, usize to);
  usize copy_stale(usize from, usize to, u64 now, std::span<const std::pair<usize, u64>> written);
  usize copy(usize from, usize to);
  [[nodiscard]] std::vector<Range> cut(std::span<const Range> ranges) const;
  [[nodiscard]] std::vector<Range> busy(usize from, usize to);
  // `host_shape`, asked of the host once.
  std::once_flag shape_once_;
  std::pair<u64, u32> shape_{0, 0};
};

inline constexpr u8 kNotWatched = 2;

// Counters the frame lines read. `kSmall`-style arrays are swapped or read as the Rust's are.
struct Counters {
  std::array<std::atomic<u64>, 2> live;        // copies, bytes
  std::array<std::atomic<u64>, 3> owned_live;  // copies, bytes, windows
  std::array<std::atomic<u64>, 2> taken_live;
  std::array<std::atomic<u64>, 2> uploaded_live;
  std::array<std::atomic<u64>, 3> small;
  std::array<std::atomic<u64>, 4> merge_settles;
  std::array<std::atomic<u64>, 4> mapped;
  std::array<std::atomic<u64>, 5> mapped_read;
  std::array<std::atomic<u64>, 8> race;
  std::array<std::atomic<u64>, 7> back_class;
  std::array<std::atomic<u64>, 3> merged;
  std::array<std::atomic<u64>, 2> card_bytes;
  std::array<std::atomic<u64>, 7> card_stats;
  // Of `wide_run`'s calls of more than one job: calls of the submitting side,
  // their wall time and their wait for the kept threads (microseconds); the
  // same for calls from behind (`wide_behind`); jobs of another call run by a caller.
  std::array<std::atomic<u64>, 7> wide_pool;
};
[[nodiscard]] Counters& counters() noexcept;

[[nodiscard]] std::array<u64, 10> card_stats();
[[nodiscard]] constexpr u64 card_hash_bytes(u64 size) noexcept { return (size / kPiece + 2) * 16; }
// A copy in the card's memory joins the copies `card_dirty` walks.
void card_joined(const ShadowRef& copy);
// What changed on the CPU's side of the card copies, taken to go up as submission `sent_as`.
[[nodiscard]] std::vector<std::pair<ShadowRef, std::vector<Range>>> card_dirty(u64 sent_as);
// The submission being prepared; the last one the relay fetched.
void preparing(u64 number) noexcept;
void relay_fetched(u64 number) noexcept;
// A case where shader-written bytes are at risk: counted, and said 8 times a kind (not kind 6).
void race(usize kind, const std::string& what);
// A piece of work for the kept threads. The jobs copy and compare memory; they do not fail.
using Job = std::move_only_function<void()>;
// What the kept threads ask of host and stall.rs.
enum class WideDoing : u8 { Idle, WideWait };
struct WideHooks {
  // host::frame_thread, on each kept thread as it starts.
  void (*frame_thread)() = nullptr;
  // stall::doing(what, n): `start` true as it begins, false as it ends.
  void (*stall_doing)(WideDoing what, u64 n, bool start) = nullptr;
};
void set_wide_hooks(const WideHooks& hooks) noexcept;
// The table as set last (so one entry can be set and the others kept).
[[nodiscard]] WideHooks wide_hooks() noexcept;
// The calling thread's calls of `wide_run` are counted apart from the
// submitting side's (the thread that lands flights).
void wide_behind() noexcept;
// Runs `jobs` on the kept threads (2 to 6, started at the first call of more
// than one job) and on this one; returns when all of them are done.
void wide_run(std::vector<Job> jobs);
// About this many bytes to a piece of work for `wide_run`.
inline constexpr usize kWideJob = usize{1} << 20;

// The snapshots `writing` noted are taken (the submission's refreshes are done).
void take_snapshots();
// Per (copy, address, end): the 64 KiB pieces (offset, bytes) where the copy differs from its snapshot.
struct Scan {
  ShadowRef copy;
  usize address = 0;
  usize end = 0;
};
[[nodiscard]] std::vector<std::vector<Range>> find_all(std::span<const Scan> work);
void back_line(f64 frames);
[[nodiscard]] std::array<u64, 3> merged_stats() noexcept;
[[nodiscard]] std::array<u64, 3> owned_copies() noexcept;
[[nodiscard]] std::array<u64, 2> taken_copies() noexcept;
[[nodiscard]] std::array<u64, 2> uploaded_copies() noexcept;

namespace detail {
// Stores the runs (offset, bytes) of `bytes` into title memory at `start`; the bytes stored.
usize store_runs(usize start, std::span<const u8> bytes, std::span<const Range> runs);
// One piece of a copy-back: `host` against `old`, merged with title memory
// read by `read(first, title)`; `host` takes the merged bytes. The offset of
// the first difference if the card changed any run.
template <class Read>
std::optional<usize> back_piece(std::span<u8> host, std::span<const u8> old, std::vector<u8>& title,
                                std::vector<Range>& runs, Read&& read) {
  const auto first = first_difference(host, old);
  if (!first) return std::nullopt;
  const usize last = last_difference(host, old).value_or(*first);
  const usize n = last + 1 - *first;
  host = host.subspan(*first, n);
  old = old.subspan(*first, n);
  title.assign(n, 0);
  if (!read(*first, std::span<u8>(title))) return std::nullopt;
  runs.clear();
  merge_piece(host, old, title, 0, runs);
  std::copy(title.begin(), title.end(), host.begin());
  return runs.empty() ? std::nullopt : first;
}
// `copies` (from, to, bytes) as pieces of work of about `kWideJob` bytes
// each: long ones cut, short ones together.
[[nodiscard]] std::vector<Job> copy_jobs(std::vector<std::tuple<usize, usize, usize>> copies);
// Where a copy's bytes are, where its snapshot's are, the title address the
// copy starts at, and the offsets compared.
struct ScanAt {
  usize data = 0;
  usize before = 0;
  usize start = 0;
  usize from = 0;
  usize to = 0;
};
// For each of `scans`: the 64 KiB pieces (cut at multiples of 64 KiB of
// title memory) of `[from, to)` whose bytes differ, as (offset, bytes) in
// order; on the kept threads, in pieces of work of about `kWideJob` bytes
// that hold whole pieces.
[[nodiscard]] std::vector<std::vector<Range>> find_pieces(std::vector<ScanAt> scans);
// Tests: the hooks gone, the counters zero, the noted snapshots and card copies forgotten.
void copy_reset();
}  // namespace detail

template <class Make>
bool Shadow::card_make_before(Make&& make) {
  if (!card) return false;
  std::lock_guard guard(card->before_lock);
  if (card->before) return false;
  card->before = make(card->size);
  if (card->before) counters().card_bytes[1].fetch_add(card_hash_bytes(card->size), std::memory_order_relaxed);
  return card->before != nullptr;
}

}  // namespace larp::gpu::shadow
