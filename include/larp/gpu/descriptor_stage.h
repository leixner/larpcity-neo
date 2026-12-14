// Host views made once per record, for the lists of view slots a draw's
// tables are read through (port of larp-gpu descriptor/stage.rs).
//
// The title makes a view once, when it makes the resource, and a draw copies
// its 32-byte record into the draw's table. A record's host view is made
// once, in a slot of the staged region of the shader-visible view heap made
// first (use_region), and a list names that slot itself. The staged slot
// holds its host resource. A list takes no hold of the staged views it
// names: a view that ends waits, its slot and its host resource kept, until
// every list that could have named it has ended (the order of lists: Live,
// and stage.rs's module notes, which this port follows statement for
// statement).
//
// A staged view answers until the title releases the resource a table
// entry's view names (forgot), the host copy a buffer view found by address
// stops being the answer for that address (changed), or what lies at a
// placed view's address leaves (left). Each is told at its event; nothing is
// checked at a use.
//
// host.rs's retire_release and reap_now, regions.rs, pieces.rs and
// cardzones.rs are reached through StageHooks until they are ported.
#pragma once

#include <array>
#include <deque>
#include <memory>
#include <optional>
#include <set>
#include <unordered_map>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/descriptor.h"
#include "larp/gpu/descriptor_host.h"

struct ID3D12DescriptorHeap;

namespace larp::gpu::descriptor::stage {

// Slots a thread takes from the region at a time.
inline constexpr u32 kBlock = 256;
// Frames after its last use at which a kept view is let go, and how often
// the submitting thread looks.
inline constexpr u64 kIdleFrames = 4;
inline constexpr u64 kSweepFrames = 4;
// The views of per-frame memory a thread has in one set at most.
inline constexpr usize kFramedMost = usize{1} << 15;
// Changes of host copies kept for those that ask what was told since a count
// (met_since, changes_in).
inline constexpr usize kLog = 4096;
// From this many at once the ended are released by the reaper.
inline constexpr usize kReapedFrom = 32;
// Ended views and sets waiting past which a retiring says so once.
inline constexpr usize kWaitingMost = usize{1} << 16;

// Hashes a record's two words; and the keys of the per-list maps: pointers,
// addresses and small numbers, each word mixed once.
struct KeyHasher {
  u64 state = 0;
  constexpr void write_u64(u64 x) noexcept {
    const u64 h = (state ^ x ^ (x >> 32)) * 0x9E37'79B9'7F4A'7C15ull;
    state = h ^ (h >> 29);
  }
  [[nodiscard]] constexpr u64 finish() const noexcept { return state; }
};
// KeyHasher over one word, as a map's hash.
struct KeyHash {
  [[nodiscard]] usize operator()(u64 key) const noexcept {
    KeyHasher h;
    h.write_u64(key);
    return static_cast<usize>(h.finish());
  }
};

// Staging slots `base..base + slots` of the shader-visible view heap `heap`
// (its slot 0 at `cpu`, `step` bytes apart) hold the staged views; its table
// of raw view shifts is `shifts`. The first view heap made gives them; a
// later one is told nothing.
void use_region(ID3D12DescriptorHeap* heap, usize cpu, u32 step, u32 base, u32 slots,
                const std::shared_ptr<host::Shifts>& shifts);
// Whether `heap` is the view heap that holds the staged views.
[[nodiscard]] bool region_in(ID3D12DescriptorHeap* heap) noexcept;
// The staging slot heap slot `index` is, numbered from 0; none outside the
// region.
[[nodiscard]] std::optional<usize> numbered(u32 index) noexcept;

// A draw state's place in the order of lists: its serial while it is live, 0
// otherwise. Made live at its first bind of tables through lists (begin,
// before any look at a staged view), it ends when its submission has run or
// it is reset or dropped (end). While it is live, what take and find gave it
// stands.
class Live {
 public:
  Live() noexcept = default;
  Live(const Live&) = delete;
  Live& operator=(const Live&) = delete;
  ~Live() { end(); }
  // Its serial, given now if it is not live.
  u64 begin();
  // Its serial, 0 if it is not live.
  [[nodiscard]] u64 serial() const noexcept { return serial_; }
  // It is live no more: what ended and waited only for it is given back.
  void end();

 private:
  u64 serial_ = 0;
};

// The host copy that answers for addresses in [start, end) may be another
// from now on (shadow): the staged buffer views there answer no more and are
// made again at their next use. Called with the copies' table locked: it
// takes no lock a making holds while it finds a copy.
void changed(u64 start, u64 end);
// How often a record's staged slot as quick gives it, or as take finds it by
// the record's words, may have stopped being that slot; read before the
// quick loads it is to stand for.
[[nodiscard]] u64 moved() noexcept;
// The count of changes told (changed).
[[nodiscard]] u64 seq() noexcept;
// The changes told with counts in (after, upto] as (start, end), newest
// first; none if the log no longer has them all.
[[nodiscard]] std::optional<std::vector<std::pair<u64, u64>>> changes_in(u64 after, u64 upto);
// Whether a change told after `stamp` met [start, end); true too if the log
// no longer has them all.
[[nodiscard]] bool met_since(u64 stamp, std::pair<u64, u64> range);

// A buffer view's host copy as host::buffer_copy resolved it: the copy, and
// the title range (address, bytes) the view reads there.
struct Resolved {
  host::Shadow copy;
  u64 at = 0;
  u64 len = 0;
};
// A staged view's resolved copy, with the seq of its making and the range
// whose changes make it again.
struct Answer {
  const Resolved* resolved = nullptr;
  u64 stamp = 0;
  std::pair<u64, u64> range{};
};

// What lay in [start, end) lies there no more (texevents: the registry's
// entries there removed, a mip handle released; pieces: a piece released):
// the entries given out for views that begin there end.
void left(u64 start, u64 end);

// What a record's slot is, found with no lookup: its heap slot, whether it
// views a texture, whether the slot was carried in the record (else the
// table answered).
struct Quick {
  u32 index = 0;
  bool texture = false;
  bool carried = false;
  // Opaque hint from quick() so an immediate take/find avoids recomputing
  // carried_entry() KeyHasher and 2-level table lookup.
  const void* entry = nullptr;
  u32 entry_gen = 0;
};
// The slot of the view record `r` names, if a kept view of the table answers
// for it or it carries the slot of a view of per-frame memory whose set
// still has it: one load each.
[[nodiscard]] std::optional<Quick> quick(const Record& r);
// The bytes of the fed heap record `r` carries, their address and length, if
// it carries any.
[[nodiscard]] std::optional<std::pair<u64, u32>> carried_bytes(const Record& r) noexcept;

// Where a staged slot was found.
enum class Found : u8 {
  Table,     // the kept views of table entries
  Carried,   // the record carried it
  Fallback,  // the binding thread's own views of per-frame memory, or the kept views of placed memory
};

struct KeptView;
struct Framed;

// A staged view's slot as a live list takes it (take, find), and what the
// view is. It is used within the bind that took it; no reference count is
// taken (what a live list took is let go only after the list ends).
class Taken {
 public:
  Found found = Found::Table;
  bool made = false;

  // The slot's index in the shader-visible view heap, which a list names.
  [[nodiscard]] u32 index() const noexcept;
  [[nodiscard]] const View& view() const noexcept;
  // Its resolved copy, if it has one.
  [[nodiscard]] std::optional<Answer> answer() const noexcept;
  // Of a texture view, what a use of it finds it to be, if its making kept
  // that (null: not).
  [[nodiscard]] const host::TextureUse* texture() const noexcept;

  Taken(const KeptView* kept, Found f, bool m) noexcept : found(f), made(m), kept_(kept) {}
  Taken(const Framed* framed, Found f, bool m) noexcept : found(f), made(m), framed_(framed) {}

 private:
  const KeptView* kept_ = nullptr;
  const Framed* framed_ = nullptr;
};

// What a record's entry of a table's list is.
struct Got {
  enum class Kind : u8 {
    Staged,   // a staged view (`taken`)
    Direct,   // a view to make at a single slot of the list's (`view`)
    Refused,  // a view the host refused: a null view of its kind at a single slot (`view`)
    Gone,     // no view: the null slot
    Other,    // a view the list makes itself: a constant buffer view, or a sampler (`view`)
  };
  Kind kind = Kind::Gone;
  std::optional<Taken> taken;
  std::optional<View> view;
};

// The entry of a table's list for record `r` (no constant buffer view: those
// are the draw's): its staged view, found or made now, for the list `live`,
// which is live: what it gives stands until that list ends.
[[nodiscard]] Got take(const Record& r, const Live& live);
[[nodiscard]] Got take_with_quick(const Record& r, const Live& live, const Quick* hint);
// The staged view record `r` names, if there is one now; none made.
[[nodiscard]] std::optional<Taken> find(const Record& r, const Live& live);
[[nodiscard]] std::optional<Taken> find_with_quick(const Record& r, const Live& live, const Quick* hint);

// At the title's making of `view`, a placed view whose record words are `i`,
// `generation`: the words its record carries (zero for any other view, or
// one not made).
[[nodiscard]] std::array<u32, 5> carry(const View& view, u32 i, u32 generation);
// The title released a resource whose views were table entries: entry `i`'s
// view of `generation` answers no more. Called with the view table locked.
void forgot(u32 i, u32 generation);
// Whether `view` is one the title made of no resource: a null view of its own.
[[nodiscard]] bool of_nothing(const View& view) noexcept;
// Spread the table scan over kSweepFrames frames. Let go of kept views
// idle for more than kIdleFrames or no longer answering. Check the shared
// maps and abandoned sets every kSweepFrames. Called before submission.
void sweep();

// What carry made of a placed buffer view named whole in its record.
enum class Way : u8 { Bytes, Typed, Unordered, Outside };
namespace ways {
// A thread's counts go to the totals after this many.
inline constexpr u32 kTogether = 256;
void add(Way way);
// Behind the report of the card's time: the counts since the last report.
void report(f64 frames);
// The totals now.
[[nodiscard]] std::array<u64, 4> totals() noexcept;
}  // namespace ways

struct StageHooks {
  // host::retire_release(0, resource): let go once no running submission may
  // read it (null: at once).
  void (*host_retire_release)(host::Kept resource) = nullptr;
  // host::reap_now(0, object): `object` is let go on the releasing thread
  // (null: here).
  void (*host_reap_now)(std::shared_ptr<void> object) = nullptr;
  // regions::told and regions::graphics_heap (null: 0, and no runs).
  u64 (*regions_told)() = nullptr;
  std::vector<std::pair<u64, u64>> (*regions_graphics_heap)() = nullptr;
  // pieces::holds (null: false).
  bool (*pieces_holds)(u64 at, u64 len) = nullptr;
  // cardzones::times (null: false).
  bool (*cardzones_times)() = nullptr;
};
void set_stage_hooks(const StageHooks& hooks) noexcept;
[[nodiscard]] const StageHooks& stage_hooks() noexcept;

// Fills the hooks of the modules that call into this one: DescriptorHooks'
// stage_carry and stage_forgot, HostHooks' stage_use_region and stage_seq,
// ResourceHooks' descriptor_stage_changed.
void install();

namespace detail {

// The count of lists made live, the live lists, and what ended and waits for
// them. `E` is what ended.
template <class E>
struct Order {
  // The last serial given (0: none yet).
  u64 serial = 0;
  // The serials of the live lists.
  std::set<u64> live;
  // What ended, with its stamp (`serial` when it ended), in the order of the
  // stamps.
  std::deque<std::pair<u64, E>> ended;

  // What may be given back now: what ended with a stamp below every live
  // list's serial.
  [[nodiscard]] std::vector<E> ready() {
    const u64 oldest = live.empty() ? ~u64{0} : *live.begin();
    std::vector<E> out;
    while (!ended.empty() && ended.front().first < oldest) {
      out.push_back(std::move(ended.front().second));
      ended.pop_front();
    }
    return out;
  }
};

// The ranges of the kept views that have one, for `changed`: by the view's
// id what is kept with it and the range, and by the bit length of the
// range's size the (start, id) pairs in order, so a change looks in each
// size only at the starts that can reach it.
template <class K, class T>
class Ranged {
 public:
  // A range of this class is shorter than 2^class bytes.
  [[nodiscard]] static usize class_of(u64 from, u64 to) noexcept {
    u64 size = to > from ? to - from : 0;
    if (size < 1) size = 1;
    usize bits = 0;
    while (size != 0) {
      ++bits;
      size >>= 1;
    }
    return bits;
  }
  // The first and the last of `cls`'s blocks that [from, to) touches.
  [[nodiscard]] static std::pair<u64, u64> blocks(usize cls, u64 from, u64 to) noexcept {
    const auto block = [cls](u64 at) { return cls >= 64 ? u64{0} : at >> cls; };
    u64 last = to == 0 ? 0 : to - 1;
    if (last < from) last = from;
    return {block(from), block(last)};
  }

  // What was kept with `id` before, if it had a range.
  std::optional<T> insert(K id, T with, u64 from, u64 to) {
    std::optional<T> was = remove(id);
    const usize cls = class_of(from, to);
    if (by_start_.size() <= cls) by_start_.resize(cls + 1);
    by_start_[cls].insert({from, id});
    const auto [first, last] = blocks(cls, from, to);
    for (u64 block = first;; ++block) {
      ++near_[{cls, block}];
      if (block == last) break;
    }
    by_id_.insert_or_assign(id, Entry{std::move(with), from, to});
    return was;
  }

  // What was kept with `id`, if it had a range.
  std::optional<T> remove(K id) {
    const auto found = by_id_.find(id);
    if (found == by_id_.end()) return std::nullopt;
    Entry e = std::move(found->second);
    by_id_.erase(found);
    const usize cls = class_of(e.from, e.to);
    by_start_[cls].erase({e.from, id});
    const auto [first, last] = blocks(cls, e.from, e.to);
    for (u64 block = first;; ++block) {
      const auto n = near_.find({cls, block});
      if (n != near_.end() && --n->second == 0) near_.erase(n);
      if (block == last) break;
    }
    return std::optional<T>(std::move(e.with));
  }

  // `f(id, with)` for the ids whose range meets [start, end); the number of
  // ids looked at, and of classes searched.
  template <class F>
  std::pair<u64, u64> meeting(u64 start, u64 end, F&& f) const {
    // A change over more of a class's blocks than this is not asked block by
    // block: the class's starts are searched.
    constexpr u64 kFew = 4;
    u64 looked = 0, searched = 0;
    for (usize cls = 0; cls < by_start_.size(); ++cls) {
      const auto& starts = by_start_[cls];
      if (starts.empty()) continue;
      const auto [first, last] = blocks(cls, start, end);
      if (last - first < kFew) {
        bool none = true;
        for (u64 block = first;; ++block) {
          if (near_.contains({cls, block})) {
            none = false;
            break;
          }
          if (block == last) break;
        }
        if (none) continue;
      }
      ++searched;
      const u64 reach = cls >= 64 ? ~u64{0} : (u64{1} << cls) - 1;
      const u64 low = start > reach ? start - reach : 0;
      const auto from = starts.lower_bound({low, K{}});
      const auto to = starts.lower_bound({end, K{}});
      // (An empty range where the bounds cross, as the Rust's.)
      for (auto it = from; it != to && it != starts.end(); ++it) {
        ++looked;
        const auto e = by_id_.find(it->second);
        if (e != by_id_.end() && start < e->second.to) f(it->second, e->second.with);
      }
    }
    return {looked, searched};
  }

  [[nodiscard]] usize size() const noexcept { return by_id_.size(); }

 private:
  struct Entry {
    T with;
    u64 from;
    u64 to;
  };
  struct NearHash {
    [[nodiscard]] usize operator()(const std::pair<usize, u64>& k) const noexcept {
      KeyHasher h;
      h.write_u64(k.first);
      h.write_u64(k.second);
      return static_cast<usize>(h.finish());
    }
  };
  struct IdHash {
    [[nodiscard]] usize operator()(const K& k) const noexcept {
      KeyHasher h;
      h.write_u64(static_cast<u64>(k));
      return static_cast<usize>(h.finish());
    }
  };
  std::unordered_map<K, Entry, IdHash> by_id_;
  std::vector<std::set<std::pair<u64, K>>> by_start_;
  // Per class, the blocks of 2^class bytes a range of the class touches,
  // each with the number of ranges that touch it.
  std::unordered_map<std::pair<usize, u64>, u32, NearHash> near_;
};

// A slot carried in a record.
struct Carried {
  u32 index = 0;
  u32 slot = 0;
  u64 serial = 0;
  // Its view's place in the set (below kFramedMost).
  u32 position = 0;
};
// The place a record carries for an entry of the placed table in place of a
// slot, and for bytes of the fed heap.
inline constexpr u32 kEntry = 0xFFFF'FE00;
inline constexpr u32 kBytes = 0xFFFF'FD00;
// The words a record carries for a view of per-frame memory: its staging
// slot, its set's serial (two words), its place in the set, and a check of
// them all with the record's own.
[[nodiscard]] std::array<u32, 5> carried_words(const Record& r, const Carried& c) noexcept;
[[nodiscard]] std::array<u32, 5> entry_words(const Record& r, u32 i, u32 generation) noexcept;
[[nodiscard]] std::array<u32, 5> bytes_words(const Record& r, u64 at, u32 len) noexcept;
// The entry of the placed table record `r` carries and its generation.
[[nodiscard]] std::optional<std::pair<u32, u32>> carried_entry(const Record& r) noexcept;
// Whether the entry key `key` answers for records of `generation`.
[[nodiscard]] constexpr bool answers(u64 key, u32 generation) noexcept {
  return key != 0 && (static_cast<u32>(key >> 32) & ~(u32{1} << 31)) == generation;
}
// Whether [start, end) lies in one of `runs`.
[[nodiscard]] bool within(std::span<const std::pair<u64, u64>> runs, u64 start, u64 end) noexcept;
// The addresses whose changes `view` is made again for.
[[nodiscard]] std::optional<std::pair<u64, u64>> range(const View& view);

// The entry of the placed table for the record words `key` of a view of what
// lies at `place`, given now if the record has none: its number and
// generation.
[[nodiscard]] std::optional<std::pair<u32, u32>> named(u64 key, u64 place);

// The report's counts (stage.rs's N), since the start.
inline constexpr usize kNMade = 0, kNNulls = 4, kNDirect = 5, kNRefused = 6, kNGone = 12, kNStale = 13,
                       kNReleases = 14, kNCleared = 15, kNMetWhileMade = 16, kNLetGo = 17, kNLetGoPlaced = 18,
                       kNCarried = 19, kNFallbackFound = 20, kNFallbackMade = 21, kNSets = 22, kNLooked = 29,
                       kNLookedFramed = 30, kNPastFrames = 31, kNLookedPlaced = 32, kNSearched = 33, kNNamed = 34,
                       kNNamedAgain = 35, kNNamedEnded = 36, kNNamedGone = 37, kNNamedPieces = 38,
                       kNEndedViews = 39, kNEndedSets = 40, kNMetPlaced = 41, kNEnd = 42;
[[nodiscard]] u64 counted(usize n) noexcept;
// The order of lists now: what waits, the live lists, the last serial.
struct OrderNow {
  usize waiting = 0;
  usize live = 0;
  u64 serial = 0;
};
[[nodiscard]] OrderNow order_now();
// The staging slots handed out and given back, and how many there are.
struct SlotsNow {
  u32 taken = 0;
  usize back = 0;
  u32 slots = 0;
};
[[nodiscard]] SlotsNow slots_now();
// Each allocated page is checked once per sweep interval. Scanning part
// of each page balances sparse tables without a second page index. A gap
// in submissions catches up any missed slices, up to a full page.
inline constexpr usize kPageEntries = usize{1} << 12;
inline constexpr u64 kSweepAgain = ~u64{0};
struct SweepWindow {
  usize first = 0;
  usize count = 0;

  [[nodiscard]] constexpr usize index(usize offset) const noexcept { return (first + offset) % kPageEntries; }
};

[[nodiscard]] constexpr SweepWindow sweep_window(u64 last, u64 frame) noexcept {
  static_assert(kPageEntries % kSweepFrames == 0);
  constexpr usize slice = kPageEntries / kSweepFrames;
  if (last == kSweepAgain) return {0, kPageEntries};
  if (frame <= last) return {};
  if (frame - last >= kSweepFrames) return {0, kPageEntries};
  return {static_cast<usize>(last % kSweepFrames) * slice, static_cast<usize>(frame - last) * slice};
}

// For tests: make the next sweep a full one even in the current frame.
void sweep_again() noexcept;

}  // namespace detail

}  // namespace larp::gpu::descriptor::stage
