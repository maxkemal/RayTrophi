#pragma once

#include "LiveWorld/ChangeLedger.h"
#include "Vegetation/FloweringState.h"

#include <cstddef>
#include <atomic>
#include <bitset>
#include <vector>
#include <unordered_set>
#include <unordered_map>

namespace Vegetation {

// Each consumer owns a cursor. Reading on the scene thread does not consume
// another reader's updates. Retain the cursor only after a successful upload.
struct ScatterCursor {
    uint64_t epoch = 0, sequence = 0;
};
struct ScatterEdit {
    int group_id;
    size_t index;
    LiveWorld::EntityKey key;
    bool visible;
};
class ScatterJournal {
  public:
    static constexpr size_t capacity = 4096;

    void reset() {
        epoch_ = nextEpoch();
        sequence_ = 0;
        entries_.clear();
    }
    void append(ScatterEdit change) {
        if (entries_.size() < capacity) entries_.push_back(change);
        else entries_[sequence_ % capacity] = change;
        ++sequence_;
    }
    // True means refresh all. Otherwise visit exactly the edits since cursor.
    template<class Visitor>
    bool read(ScatterCursor& cursor, Visitor&& visit) const {
        const bool all = cursor.epoch != epoch_ || cursor.sequence > sequence_ ||
                         sequence_ - cursor.sequence > capacity;
        if (!all) {
            for (auto i = cursor.sequence; i < sequence_; ++i) visit(entries_[i % capacity]);
        }
        cursor = {epoch_, sequence_};
        return all;
    }

  private:
    static uint64_t nextEpoch() {
        static std::atomic<uint64_t> next{0};
        return ++next;
    }
    uint64_t epoch_ = nextEpoch(), sequence_ = 0;
    std::vector<ScatterEdit> entries_;
};


// Simulation thread writes before frame submission. Scene and draw workers only read.
// Track keys, not slots: painting, refill and undo can all change the slot of a plant.
class ScatterVisibility {
  public:
    // Keep the previous frame readable until the next simulation update.
    void invalidate() { ledger_ = nullptr; journal_.reset(); }
    const ScatterJournal& journal() const { return journal_; }

    // Only ledger-driven topology, unaffected by wind and animation revisions.
    uint64_t generation(uint64_t source) const {
        const auto it = generations_.find(source);
        return it == generations_.end() ? 0 : it->second;
    }

    template<class Group>
    bool visible(const Group& group, size_t index) const {
        return hidden_.empty() || group.transient || index >= group.scatter.keys.size() ||
               !hidden_.contains(group.scatter.keys[index]);
    }

    // Pass jumped=true on clock jumps, source replacement or snapshot restore.
    // Returns true only when a placed plant changed visibility. No iteration or
    // allocation on the frame path between ledger events, including paused frames.
    template<class Groups>
    bool update(Groups& groups, const LiveWorld::ChangeLedger& ledger, double now,
                bool jumped = false) {
        const bool rewind = now < last_;
        last_ = now;
        if (!jumped && !rewind && ledger_ == &ledger && revision_ == ledger.revision() &&
            season_ == floweringState().revision() &&
            (next_ < 0.0 || now < next_)) {
            return false;
        }

        if (!jumped && !rewind && ledger_ == &ledger && revision_ == ledger.revision() &&
            season_ == floweringState().revision()) {
            return advance(groups, ledger, now);
        }

        const bool all = jumped || rewind || ledger_ != &ledger;
        if (all) journal_.reset();

        // Ignore non-plant sources. A group with no placements yet can be
        // refilled later without a ledger write, so include its sources too.
        std::unordered_set<uint64_t> sources;
        for (const auto& group : groups) {
            if (group.transient) continue;
            sources.insert(group.scatter.source());
            sources.insert(group.scatter.brush());
        }

        season_ = floweringState().revision();
        Keys hidden = floweringState().hidden();
        pending_.clear();
        for (const auto& change : ledger.list()) {
            if (change.kind != LiveWorld::ChangeKind::Removed ||
                !sources.contains(change.key.source)) continue;
            if (change.at_seconds > now) pending_.push_back({change.at_seconds,change.key});
            const double end = change.at_seconds + change.restore_seconds;
            if (change.restore_seconds >= 0 && end > now) pending_.push_back({end,change.key});
            if (change.holds(now)) hidden.insert(change.key);
        }

        ledger_ = &ledger;
        revision_ = ledger.revision();
        std::sort(pending_.begin(),pending_.end(),[](auto& a,auto& b){return a.at>b.at;});
        next_ = pending_.empty() ? -1 : pending_.back().at;
        if (hidden == hidden_) return false;

        std::unordered_set<uint64_t> changedSources;
        for (const auto& key : hidden) {
            if (!hidden_.contains(key)) changedSources.insert(key.source);
        }
        for (const auto& key : hidden_) {
            if (!hidden.contains(key)) changedSources.insert(key.source);
        }

        bool changed = false;
        for (auto& group : groups) {
            if (group.transient || group.scatter.keys.empty()) continue;
            if (!changedSources.contains(group.scatter.source()) &&
                !changedSources.contains(group.scatter.brush())) continue;
            bool dirty = false;
            for (size_t slot = 0; slot < group.scatter.keys.size(); ++slot) {
                const auto& key = group.scatter.keys[slot];
                const bool removed = hidden.contains(key);
                if (removed == hidden_.contains(key)) continue;
                dirty = true;
                if (all) break;
                if constexpr (requires { group.id; })
                    journal_.append({group.id, slot, key, !removed});
            }
            if (dirty) {
                ++generations_[group.scatter.source()];
                group.markTransformsDirty();
                changed = true;
            }
        }
        hidden_.swap(hidden);
        return changed;
    }

  private:
    using Keys = std::unordered_set<LiveWorld::EntityKey, LiveWorld::EntityKeyHash>;
    struct Transition { double at; LiveWorld::EntityKey key; };
    std::vector<Transition> pending_;

    // Resolve only due keys. Slots can move during a refill, so scan current
    // placements with a cheap candidate filter instead of caching slot numbers.
    template<class Groups>
    bool advance(Groups& groups, const LiveWorld::ChangeLedger& ledger, double now) {
        Keys changed;
        std::bitset<65536> candidates;
        auto bucket = [](const LiveWorld::EntityKey& k) {
            return (k.candidate ^ (uint32_t(k.cell.x)*397u) ^ (uint32_t(k.cell.z)*7919u)) & 65535u;
        };
        std::unordered_set<uint64_t> sources;
        while (!pending_.empty() && pending_.back().at <= now) {
            const auto key = pending_.back().key;
            pending_.pop_back();
            const bool hide = floweringState().hidden().contains(key) ||
                ledger.holds(key,LiveWorld::ChangeKind::Removed,now);
            if (hide == hidden_.contains(key)) continue;
            if (hide) hidden_.insert(key);
            else hidden_.erase(key);
            changed.insert(key);
            candidates.set(bucket(key));
            sources.insert(key.source);
        }
        next_ = pending_.empty() ? -1 : pending_.back().at;
        bool any = false;
        for (auto& group : groups) {
            if (group.transient || (!sources.contains(group.scatter.source()) &&
                !sources.contains(group.scatter.brush()))) continue;
            bool dirty = false;
            for (size_t i=0; i<group.scatter.keys.size(); ++i) {
                const auto& key = group.scatter.keys[i];
                if (!candidates[bucket(key)] || !changed.contains(key)) continue;
                if constexpr (requires { group.id; })
                    journal_.append({group.id,i,key,!hidden_.contains(key)});
                dirty = true;
            }
            if (dirty) {
                ++generations_[group.scatter.source()];
                group.markTransformsDirty();
                any = true;
            }
        }
        return any;
    }
    ScatterJournal journal_;
    Keys hidden_;
    std::unordered_map<uint64_t, uint64_t> generations_;
    const LiveWorld::ChangeLedger* ledger_ = nullptr; // identity only, never dereferenced
    uint64_t revision_ = 0, season_ = 0;
    double last_ = 0.0;
    double next_ = -1.0;
};

} // namespace Vegetation
