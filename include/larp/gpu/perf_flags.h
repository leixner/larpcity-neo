// Switches of the layer's optimizations of CPU overhead, read from the
// environment (port of larp-gpu perf_flags.rs). Unless marked opt-in, each
// defaults on and accepts 0 or off to disable. Read and logged once.
#pragma once

#include <optional>
#include <string_view>

#include "larp/core/base.h"

namespace larp::gpu::perf_flags {

// Whether a flag's value (none: not set) leaves its optimization on: unset,
// or anything but 0 / off (any case). Blanks around the value are ignored:
// `set LARP_OPT_COPY_BATCH=0 ` in a .cmd keeps the space, and the switch must
// still turn the path off.
[[nodiscard]] bool flag_on(std::optional<std::string_view> value) noexcept;

// LARP_FAST_HEAP_TABLES: fast heap table cache.
[[nodiscard]] bool fast_heap_tables();
// Optional per-thread recording and submission counts for card timing reports.
[[nodiscard]] bool producer_times();
// LARP_OPT_COPY_BATCH: copy-upload batching & coalescing.
[[nodiscard]] bool opt_copy_batch();
// LARP_OPT_VIEW_MIRROR: descriptor view mirror fast path.
[[nodiscard]] bool opt_view_mirror();
// LARP_OPT_LIST_REUSE: command-list reset/recycle fast path.
[[nodiscard]] bool opt_list_reuse();
// LARP_OPT_RELEASE_HELD: non-blocking release_held + bounded COM reaper.
[[nodiscard]] bool opt_release_held();
// LARP_OPT_SKIP_UNTOUCHED_LISTS: skip submitting untouched title command lists.
[[nodiscard]] bool opt_skip_untouched_lists();
// One in-run measurement only. The persistent priority modes remain disabled.
[[nodiscard]] bool record_priority_ab(std::optional<std::string_view> value) noexcept;
// LARP_OPT_COPY_FEEDER: the fed heap's copies sent between submissions by a thread of their own.
[[nodiscard]] bool opt_copy_feeder();
// Opt-in (1 or on): signal the last copy list before CPU cleanup, and
// amortize moving the backlog when the feeder takes a prefix.
[[nodiscard]] bool opt_early_copy_signal();
[[nodiscard]] bool opt_feed_cursor();
// Opt-in (1 or on), LARP_OPT_UPLOAD_DEDUPE: a buffer object written again
// uploads only the ranges whose bytes changed since its last upload.
[[nodiscard]] bool opt_upload_dedupe();
[[nodiscard]] bool opted_in(std::optional<std::string_view> value) noexcept;

// For tests: a switch's answer whatever the environment says (0 off, 1 on;
// none: what the environment said). Not for the title's threads.
enum class Flag : u8 {
  FastHeapTables,
  OptCopyBatch,
  OptViewMirror,
  OptListReuse,
  OptReleaseHeld,
  OptSkipUntouchedLists,
  OptCopyFeeder,
  OptEarlyCopySignal,
  OptFeedCursor,
  OptUploadDedupe,
  Count,
};
namespace detail {
void force(Flag flag, std::optional<bool> on) noexcept;
}

}  // namespace larp::gpu::perf_flags
