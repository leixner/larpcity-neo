#include "larp/gpu/staging.h"

#include <algorithm>
#include <utility>

namespace larp::gpu::staging {
namespace {

StagingHooks g_hooks;

constexpr u64 on16(u64 len) noexcept { return (std::max<u64>(len, 1) + 15) & ~u64{15}; }

}  // namespace

void set_staging_hooks(const StagingHooks& hooks) noexcept { g_hooks = hooks; }
StagingHooks staging_hooks() noexcept { return g_hooks; }

std::expected<Piece, Want> Staging::cut(u64 len) {
  const auto want = [&](bool own) { return std::unexpected(Want{len, own, name_, made_}); };
  if (len > kArenaPieceMost) return want(true);
  const u64 piece = on16(len);
  if (!has_room(piece)) {
    const u64 finished = g_hooks.host_finished != nullptr ? g_hooks.host_finished() : 0;
    const auto free =
        std::ranges::find_if(arenas_, [&](const auto& a) { return a.has_value() && a->usage.reusable(finished); });
    if (free == arenas_.end()) return want(false);
    (*free)->used = 0;
    current_ = static_cast<usize>(free - arenas_.begin());
  }
  return cut_current(piece);
}

std::expected<Piece, Made> Staging::cut_with(u64 len, Made made) {
  if (made.own) {
    if (made.len < len) return std::unexpected(std::move(made));
    return Piece{std::move(made.buffer), 0, made.data, std::nullopt};
  }
  if (len > kArenaPieceMost) return std::unexpected(std::move(made));
  usize i = 0;
  while (i < arenas_.size() && arenas_[i].has_value()) ++i;
  if (i == arenas_.size()) arenas_.emplace_back();
  arenas_[i] = detail::Arena{std::move(made.buffer), made.data, 0, {}};
  const u64 piece = on16(len);
  if (!has_room(piece)) current_ = i;
  return cut_current(piece);
}

std::expected<Piece, Want> Staging::cut_from(u64 len, std::optional<Made>& made) {
  if (made) {
    auto cut_piece = cut_with(len, std::move(*made));
    made.reset();
    if (cut_piece) return std::move(*cut_piece);
    made = std::move(cut_piece.error());
  }
  return cut(len);
}

bool Staging::has_room(u64 piece) const noexcept { return current_ && arenas_[*current_]->used + piece <= kArena; }

std::optional<Want> Staging::prepare_room(u64 total) {
  if (has_room(total)) return std::nullopt;
  const u64 finished = g_hooks.host_finished != nullptr ? g_hooks.host_finished() : 0;
  const auto free = std::ranges::find_if(arenas_, [&](const auto& a) { return a.has_value() && a->usage.reusable(finished); });
  if (free != arenas_.end()) {
    (*free)->used = 0;
    current_ = static_cast<usize>(free - arenas_.begin());
    return std::nullopt;
  }
  return Want{0, false, name_, made_};
}

// A piece of `piece` bytes (on 16) from the current arena, which has room
// for it.
Piece Staging::cut_current(u64 piece) {
  const usize i = *current_;
  detail::Arena& a = *arenas_[i];
  const u64 at = a.used;
  a.used += piece;
  a.usage.waiting += 1;
  a.usage.idle_since.reset();
  return Piece{a.buffer, at, a.data + at, i};
}

void Staging::taken(std::optional<usize> arena, u64 number) noexcept {
  if (!arena) return;
  detail::Usage& usage = arenas_[*arena]->usage;
  if (usage.waiting != 0) --usage.waiting;
  usage.sent_in = std::max(usage.sent_in, number);
}

std::vector<Kept> Staging::trim(u64 finished, u64 now) {
  std::vector<Kept> released;
  for (usize i = 0; i < arenas_.size(); ++i) {
    auto& slot = arenas_[i];
    if (current_ != i && slot.has_value() && slot->usage.expired(finished, now)) {
      released.push_back(std::move(slot->buffer));
      slot.reset();
    }
  }
  return released;
}

std::optional<Made> Want::make() const {
  const u64 bytes = own ? len : kArena;
  ID3D12Resource* buffer = nullptr;
  u8* data = nullptr;
  if (g_hooks.host_upload_buffer == nullptr || !g_hooks.host_upload_buffer(bytes, &buffer, &data))
    return std::nullopt;
  if (!own && g_hooks.host_name != nullptr) g_hooks.host_name(buffer, name);
  made(!own, bytes);
  return Made{Kept::adopt(buffer), data, own, bytes};
}

}  // namespace larp::gpu::staging
