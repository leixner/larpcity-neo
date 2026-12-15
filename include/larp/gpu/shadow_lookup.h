// The lookup of title buffers' host copies (port of larp-gpu shadow.rs at
// 06c7b857: `find`, `found`, `lookup`, `fed_for`, `missed`, `loose`, the
// makers `mirrored`, `card_for`, `window_mapped_for`, `owned_copy`,
// `fed_copy`, `uploaded_copy`, the uploads of owned copies, `let_go_idle`
// and `memory_line`).
//
// An ask for title memory `[address, address + len)` finds the innermost
// registered title buffer holding it (`gpu/shadow_table.h`) and the copy made
// for it at its first use: a buffer object's uploaded copy, a copy in the
// card's memory of memory the GPU owns, the fed graphics heap, or a mirrored
// copy of its own (in the card's memory with a CPU side when big). An ask no
// buffer holds gets the 4 MiB window of title memory around it, kept until
// nothing names it (`let_go_idle`). Copies are made with no lock of the table
// held and stored under its write lock with the entry looked up again.
//
// What the lookup asks of host and of the modules it reaches goes through
// `LookupHooks`; `install()` fills them with the ported modules (regions,
// heapfeed, cardmem, poolheap, ownedslab, bufobj, descriptor::stage, frame)
// and fills `ShadowHooks::owned_upload` and `windows_over`. Host's own
// (buffers, names, retire, the memory figures) and the unported modules
// (pieces, copyback's readbacks, memory, resource) are left to whoever
// installs host.
#pragma once

#include <array>
#include <atomic>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/ownedslab.h"
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_table.h"
#include "larp/gpu/staging.h"

namespace larp::gpu::shadow {

// A buffer the host made and its CPU mapping (null: none).
struct Made {
  HostRef buffer;
  u8* data = nullptr;
};

struct LookupHooks {
  // host: a buffer of the copies' pool in the PC's memory, mapped (Host::shared_buffer).
  Made (*shared_buffer)(u64 size) = nullptr;
  // host: an unordered-access buffer in the card's memory (Host::uav_buffer).
  HostRef (*uav_buffer)(u64 size) = nullptr;
  // A reusable piece of a card heap for a complete initial upload.
  // It can contain old data. Return null to use committed storage.
  HostRef (*card_heap_buffer)(u64 size) = nullptr;
  // host: one placed `lead` bytes up a heap of its own in the fed heap's pool; the heap into `heap`.
  HostRef (*uav_buffer_in_heap)(u64 size, u64 lead, HostRef* heap) = nullptr;
  // host: a buffer of memory the GPU owns, placed at `offset` of `heap` (null: committed).
  HostRef (*owned_title_buffer)(u64 size, void* heap, u64 offset) = nullptr;
  // host: a buffer in the card's memory the CPU maps (Host::card_mapped_buffer_as).
  Made (*card_mapped_buffer)(u64 size) = nullptr;
  bool (*card_ready)() = nullptr;
  bool (*host_ram_ok)() = nullptr;
  void (*name)(const HostRef& buffer, const std::string& name) = nullptr;
  u64 (*gpu_address)(const HostRef& buffer) = nullptr;
  void (*note_used)(std::atomic<u64>& used) = nullptr;
  // host::retire, host::retire_release.
  void (*retire)(ShadowRef copy) = nullptr;
  void (*retire_release)(usize bytes, ShadowRef copy) = nullptr;
  // host::references: the references on the host buffer.
  u32 (*references)(const HostRef& buffer) = nullptr;
  // host::long_ago(used, limit_ms, frames), host::ram_idle_ms(available_physical_ram()).
  bool (*long_ago)(u64 used, u64 limit_ms, u64 frames) = nullptr;
  u64 (*ram_idle_ms)() = nullptr;
  u64 (*now_ms)() = nullptr;
  // Private working set and commit in bytes, zero where unavailable.
  u64 (*private_resident)(u64* committed) = nullptr;
  std::pair<u64, u64> (*submissions)() = nullptr;
  u64 (*retired_waiting)() = nullptr;
  void (*trail)(const std::string& text) = nullptr;
  void (*say)(const std::string& text) = nullptr;
  // host::read_title: title memory at `start` into `into`; false if not readable.
  bool (*read_title)(u64 start, std::span<u8> into) = nullptr;
  // pieces::holds, pieces::answer.
  bool (*pieces_holds)(u64 address, u64 len) = nullptr;
  ShadowRef (*pieces_answer)(u64 address) = nullptr;
  // copyback::readbacks: of, copy_made, sent_up.
  std::shared_ptr<void> (*readback_of)(usize start, usize len) = nullptr;
  void (*readback_copy_made)(const std::shared_ptr<void>& readback, const ShadowRef& copy) = nullptr;
  void (*readback_sent_up)(const std::shared_ptr<void>& readback, std::span<const u8> bytes) = nullptr;
  // memory::held, resource::placed_textures.
  std::array<u64, 6> (*memory_held)() = nullptr;
  u64 (*placed_textures)() = nullptr;
  // regions.
  bool (*owned)(usize at, usize len) = nullptr;
  bool (*in_taken)(usize at, usize len) = nullptr;
  bool (*touches_taken)(usize at, usize len) = nullptr;
  bool (*in_graphics_heap)(usize at, usize end) = nullptr;
  void (*ask_reaches_taken)(usize address, usize bytes, usize start, usize len) = nullptr;
  void (*window_over_taken)(usize address, usize bytes, usize start, usize len) = nullptr;
  void (*refused_window)(usize at, usize len) = nullptr;
  // heapfeed: on, feeding, made, beside, refused, holding, fill.
  bool (*feed_on)() = nullptr;
  bool (*feeding)(u64 start, u64 len) = nullptr;
  bool (*feed_made)() = nullptr;
  void (*feed_beside)(u64 start, u64 len) = nullptr;
  void (*feed_refused)(u64 start, u64 len, const char* why) = nullptr;
  ShadowRef (*feed_holding)(u64 start, u64 len) = nullptr;
  // heapfeed::fill with `fed` itself as heapfeed's opaque Shadow (draw's Memo casts it back to a
  // shadow::Shadow), its buffer the host's.
  bool (*feed_fill)(const ShadowRef& fed) = nullptr;
  // cardmem::may_place, and whether the card's memory is at its target.
  bool (*may_place)(u64 bytes) = nullptr;
  bool (*vram_tight)() = nullptr;
  // poolheap::buffer (heap, offset), hold, refused; ownedslab::place (heap, at, the place kept with the buffer).
  // The heap's reference both hand out is the caller's: let go with `heap_release` once the buffer placed in it
  // holds the heap itself (poolheap::hold), or was not made.
  bool (*pool_buffer)(usize start, u64 size, void** heap, u64* offset) = nullptr;
  bool (*pool_hold)(const HostRef& buffer, void* heap) = nullptr;
  void (*pool_refused)() = nullptr;
  // host::host().is_some(): with no host the pool's buffer is not asked for and not refused (unset: a host).
  bool (*host_present)() = nullptr;
  bool (*slab_place)(u64 size, void** heap, u64* at, ownedslab::Placed* placed) = nullptr;
  // The buffer takes a COM reference of its own to `unknown` (a com::ComHold) as private data, let go when the
  // buffer is destroyed; false: it did not.
  bool (*slab_hold)(const HostRef& buffer, void* unknown) = nullptr;
  void (*heap_release)(void* heap) = nullptr;
  // bufobj::sent (first: Sent::First), bufobj::no_upload.
  void (*object_sent)(const bufobj::Object& object, bool first, std::span<const u8> bytes) = nullptr;
  void (*object_no_upload)() = nullptr;
  // Whether a later upload of an uploaded buffer object skips ranges whose
  // bytes did not change since the last one (set in production, off in the
  // refdiff's stand-ins so their recorded calls stay the reference's).
  bool dedupe_uploads = false;
  // descriptor::stage::changed, frame::current.
  void (*stage_changed)(u64 start, u64 end) = nullptr;
  u64 (*frame_current)() = nullptr;
};
void set_lookup_hooks(const LookupHooks& hooks) noexcept;
[[nodiscard]] const LookupHooks& lookup_hooks() noexcept;

// The copy of the innermost title buffer holding `[address, address + len)`,
// made on first use. A `len` of 0 or 1 is an ask without a length (a root
// view: the caller reads on to the copy's end).
[[nodiscard]] ShadowRef find(u64 address, u64 len);
// `find` (C++ has one kind of answer: a `ShadowRef`).
[[nodiscard]] inline ShadowRef found(u64 address, u64 len) { return find(address, len); }

// A buffer of zeros of 64 KiB that nothing writes, made once: what a root view
// at a null address reads. Its GPU address, if it could be made.
[[nodiscard]] std::optional<u64> zeros();

// For device-removed reports: the copy whose host range starts closest below
// host GPU address `va`, and where `va` is in it.
[[nodiscard]] std::string near(u64 va);

// Lets go of the windows outside buffers nothing names any more (called by
// the submitting thread before a submission starts).
void let_go_idle();
// The memory line, once a minute and at the first call.
void memory_line();

// An upload of title memory to a copy in the card's memory, waiting for the
// next submission: the caller copies `len` bytes from `offset` in `upload`
// to the start of `copy` ahead of the submission's lists.
struct OwnedSend {
  ShadowRef copy;
  staging::Kept upload;
  u64 offset = 0;
  u64 len = 0;
  std::optional<usize> arena;
  // Where in the copy's buffer these bytes go (0 unless a changed range of an
  // uploaded buffer object goes up on its own).
  u64 at = 0;
  [[nodiscard]] bool own_buffer() const noexcept { return !arena; }
};
// The whole of `copy`'s buffer goes up from title memory (ShadowHooks::owned_upload).
void owned_upload(const ShadowRef& copy, Upload why);
[[nodiscard]] bool owned_sends_waiting() noexcept;
[[nodiscard]] std::vector<OwnedSend> owned_sends(u64 number);
void trim_uploads(u64 finished, u64 now);

// Asks in the first 64 KiB outside any buffer; windows let go (count,
// bytes); uploads of taken buffers by why (count, bytes; First, Written),
// then those that found no upload memory.
[[nodiscard]] u64 null_asks() noexcept;
[[nodiscard]] std::array<u64, 2> let_go() noexcept;
[[nodiscard]] std::array<u64, 5> owned_uploads() noexcept;

// The windows outside buffers that share a byte with `[start, end)` (ShadowHooks::windows_over).
[[nodiscard]] usize windows_over(u64 start, u64 end);
// The windows alive, as (start, bytes, copy).
[[nodiscard]] std::vector<std::pair<std::pair<u64, u64>, ShadowRef>> windows_alive();

// (The windows' arithmetic, `window_of`, `window_reach`, `cover`, `windows_held`, is in gpu/shadow.h.)
inline constexpr u64 kWindowMappedMost = u64{4096} << 20;

// The ported modules into LookupHooks, owned_upload/windows_over into ShadowHooks, and
// `find`, `zeros` and the buffers' GPU address into descriptor::host's, the lists'
// and draw's hooks.
void install();

namespace detail {
// Collect and print a sample without advancing the once-per-minute timer.
void memory_line_now();
// Tests: windows, uploads waiting, counts and hooks gone (not the zeros buffer).
void lookup_reset();
}  // namespace detail

}  // namespace larp::gpu::shadow
