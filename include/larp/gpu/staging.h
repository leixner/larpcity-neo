// Upload memory for bytes the CPU sends to buffers in the card's memory
// (staging.rs). A user cuts a piece of `n` bytes, writes the bytes into it,
// and queues a copy out of it; the submission that takes the copy marks the
// piece taken by its number. Pieces are cut from arenas of kArena bytes, and
// an arena is cut from again once nothing waits in it and the highest
// submission that took a piece of it has finished. A piece of more than
// kArenaPieceMost bytes is an upload buffer of its own, which the caller
// retires once its copy is on a queue.
//
// Each user keeps its own Staging behind its own lock (the buffer objects'
// uploads, shadow; the fed heap, heapfeed): the arenas are written only
// under it.
//
// The lock protects the arenas; the host's call that makes upload memory is
// made with no lock held, since the submitting thread waits for the users'
// locks. So Staging::cut never makes memory: where no arena has room and
// none is free, or the piece is a buffer of its own, it says what is wanted
// (Want). The user lets its lock go, has it made (Want::make), takes the
// lock again and cuts the piece from what was made (Staging::cut_with). An
// arena made by a thread that another thread's arena overtook meanwhile is a
// spare. Idle spares go back after the load (Staging::trim).
//
// What the users keep for it: a piece's bytes are read and its copy queued
// in one section of the user's lock, the cut included, so that a later copy
// holds later bytes whichever threads make them.
//
// host.rs (the upload buffers, the submissions finished, the names) is
// reached through StagingHooks until it is ported.
#pragma once

#include <expected>
#include <optional>
#include <string_view>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/descriptor_host.h"

namespace larp::gpu::staging {

using descriptor::host::Kept;

// Bytes of an upload arena.
inline constexpr u64 kArena = u64{16} << 20;
// An upload of more than this gets a buffer of its own.
inline constexpr u64 kArenaPieceMost = u64{4} << 20;
inline constexpr u64 kIdleMs = 5'000;

// Told of every upload buffer made: whether an arena, and its bytes.
using MadeFn = void (*)(bool arena, u64 bytes);

// Upload memory cut for one upload: the CPU writes the piece, and the copy
// of the submission that takes it reads it.
struct Piece {
  Kept buffer;
  // Where the piece begins in `buffer`.
  u64 offset = 0;
  // Where the CPU writes it (`buffer`'s mapping at `offset`).
  u8* data = nullptr;
  // The arena it was cut from; none for a buffer of its own.
  std::optional<usize> arena;
};

// Upload memory made for a Want, for Staging::cut_with.
struct Made {
  Kept buffer;
  u8* data = nullptr;
  bool own = false;
  u64 len = 0;
};

// Upload memory a Staging::cut wants made: an arena, or a buffer of its own
// of `len` bytes.
struct Want {
  u64 len = 0;
  bool own = false;
  const char* name = "";
  MadeFn made = nullptr;
  // Makes it on the host, with no lock of the user's held (the host's call
  // may wait). None if the host made no upload buffer.
  [[nodiscard]] std::optional<Made> make() const;
};

namespace detail {
struct Usage {
  // Pieces cut and not yet taken by a submission.
  u32 waiting = 0;
  // The highest submission that took a piece of it: it is used again once
  // that one has finished and nothing waits in it.
  u64 sent_in = 0;
  std::optional<u64> idle_since;

  [[nodiscard]] bool reusable(u64 finished) const noexcept { return waiting == 0 && sent_in <= finished; }
  [[nodiscard]] bool expired(u64 finished, u64 now) noexcept {
    if (!reusable(finished)) return false;
    if (!idle_since) idle_since = now;
    return (now >= *idle_since ? now - *idle_since : 0) >= kIdleMs;
  }
};

// One arena of upload memory.
struct Arena {
  Kept buffer;
  u8* data = nullptr;
  // Bytes cut since it was last (re)started.
  u64 used = 0;
  Usage usage;
};
}  // namespace detail

// A user's arenas.
class Staging {
 public:
  // No arenas yet. `name`: what its arenas are called on the host; `made`:
  // told of each upload buffer made (whether an arena, bytes).
  constexpr Staging(const char* name, MadeFn made) noexcept : name_(name), made_(made) {}

  // Upload memory for `len` bytes: from an arena, or a buffer of its own
  // over kArenaPieceMost. Makes nothing: where that takes upload memory not
  // yet made, what is wanted, which the caller makes with its lock let go
  // and cuts from with cut_with.
  [[nodiscard]] std::expected<Piece, Want> cut(u64 len);
  // Upload memory for `len` bytes from `made` (a Want's, made with no lock
  // held): a buffer of its own is the piece; an arena is added to the
  // arenas, becomes the current one if that has no room for the piece, and
  // the piece is cut from the current one. The error, `made` back with
  // nothing changed, where `made` cannot hold the piece (an arena for a
  // piece over kArenaPieceMost, a buffer of its own shorter than `len`):
  // never for the `len` of the Want it was made for. The caller drops it
  // with its lock let go.
  [[nodiscard]] std::expected<Piece, Made> cut_with(u64 len, Made made);
  // cut_with of `made` where there is some and it holds the piece, else
  // cut. What of `made` is not used stays in it, for the caller to drop with
  // its lock let go.
  [[nodiscard]] std::expected<Piece, Want> cut_from(u64 len, std::optional<Made>& made);
  // Makes room in the current arena for pieces of `total` rounded bytes cut
  // together: none when it already has room, else reuses a finished arena,
  // else says what arena to make (Want{0, false, name_, made_}).
  [[nodiscard]] std::optional<Want> prepare_room(u64 total);
  // A piece cut from arena `arena` (a Piece's) is taken by submission
  // `number`: the arena is used again once that one has finished. Nothing
  // for a buffer of its own.
  void taken(std::optional<usize> arena, u64 number) noexcept;
  // Takes spare arenas no upload has used for a while. Keeps the current
  // arena ready for the next cut. The caller drops the returned buffers
  // outside its lock.
  [[nodiscard]] std::vector<Kept> trim(u64 finished, u64 now);

  // For the tests: the arenas' slots (null: none there).
  [[nodiscard]] usize arenas() const noexcept { return arenas_.size(); }
  [[nodiscard]] std::optional<usize> current() const noexcept { return current_; }
  [[nodiscard]] const detail::Arena* arena(usize i) const noexcept { return arenas_[i] ? &*arenas_[i] : nullptr; }

 private:
  [[nodiscard]] bool has_room(u64 piece) const noexcept;
  [[nodiscard]] Piece cut_current(u64 piece);

  // Indices stay as they are while queued pieces still refer to them.
  std::vector<std::optional<detail::Arena>> arenas_;
  // The arena pieces are cut from now.
  std::optional<usize> current_;
  // The name its arenas are given on the host.
  const char* name_;
  MadeFn made_;
};

struct StagingHooks {
  // host::finished() (null: 0).
  u64 (*host_finished)() = nullptr;
  // host()?.upload_buffer(Pool::Upload, bytes): the buffer (a reference of
  // the caller's) and its mapping; false with no host or no buffer.
  bool (*host_upload_buffer)(u64 bytes, ID3D12Resource** buffer, u8** data) = nullptr;
  // host::name(buffer, name).
  void (*host_name)(ID3D12Resource* buffer, std::string_view name) = nullptr;
};
void set_staging_hooks(const StagingHooks& hooks) noexcept;
[[nodiscard]] StagingHooks staging_hooks() noexcept;

}  // namespace larp::gpu::staging
