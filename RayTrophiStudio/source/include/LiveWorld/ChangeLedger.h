#pragma once

#include "LiveWorld/EntityKey.h"

#include <algorithm>
#include <cstdint>
#include <tuple>
#include <unordered_map>
#include <vector>

// World = seed + this ledger. Generated things are never saved; what happened to them is.
// Contract of docs/dev/LIVING_WORLD_WORK_PACKAGES.md; owner: Claude. Simulation thread only.
//
// Nothing here counts time. Whether a change still holds is computed from the clock, so
// coming back after three days equals waiting three days, and scrubbing back undoes it.
namespace LiveWorld {

enum class ChangeKind : uint8_t {
    Removed = 0,  // the entity is not there (felled, killed, picked whole)
    Depleted = 1, // it is there without its yield (bush without berries)
};

struct Change {
    EntityKey key;
    ChangeKind kind = ChangeKind::Removed;
    double at_seconds = 0.0;
    double restore_seconds = -1.0; // time until it is back; negative = never

    bool holds(double now) const {
        return now >= at_seconds && (restore_seconds < 0.0 || now < at_seconds + restore_seconds);
    }
};

class ChangeLedger {
  public:
    // One change per key and kind; a new one replaces the old, so scrubbing back before the new
    // one shows the entity untouched. False for a key without source.
    bool record(const Change& change) {
        if (!change.key.valid()) {
            return false;
        }
        auto& list = changes_[change.key];
        const auto same = std::find_if(list.begin(), list.end(), [&](const Change& c) {
            return c.kind == change.kind;
        });
        if (same != list.end()) {
            *same = change;
        } else {
            list.push_back(change);
        }
        ++revision_;
        return true;
    }

    bool holds(const EntityKey& key, ChangeKind kind, double now) const {
        const auto it = changes_.find(key);
        return it != changes_.end() &&
               std::any_of(it->second.begin(), it->second.end(), [&](const Change& c) {
                   return c.kind == kind && c.holds(now);
               });
    }

    // The next moment after `now` at which an answer of holds() may change; negative = none.
    // A plant layer sleeps until then instead of testing every plant in every frame. Ask again
    // when revision() changed, the moment was reached, or the clock jumped or went back.
    double nextTransition(uint64_t source, double now) const {
        double next = -1.0;
        const auto offer = [&](double t) {
            if (t > now && (next < 0.0 || t < next)) {
                next = t;
            }
        };
        for (const auto& [key, list] : changes_) {
            if (key.source != source) {
                continue;
            }
            for (const Change& c : list) {
                offer(c.at_seconds);
                if (c.restore_seconds >= 0.0) {
                    offer(c.at_seconds + c.restore_seconds);
                }
            }
        }
        return next;
    }

    // Sorted, so a saved file does not depend on hash order. source 0 = all.
    std::vector<Change> list(uint64_t source = 0) const {
        std::vector<Change> out;
        for (const auto& [key, list] : changes_) {
            if (source == 0 || key.source == source) {
                out.insert(out.end(), list.begin(), list.end());
            }
        }
        const auto order = [](const Change& c) {
            return std::tuple(c.key.source, c.key.cell.x, c.key.cell.z, c.key.candidate, c.kind);
        };
        std::sort(out.begin(), out.end(),
                  [&](const Change& a, const Change& b) { return order(a) < order(b); });
        return out;
    }

    void clear() {
        changes_.clear();
        ++revision_;
    }
    // Grows with every write; it does not grow when time makes a change expire.
    uint64_t revision() const { return revision_; }

  private:
    std::unordered_map<EntityKey, std::vector<Change>, EntityKeyHash> changes_;
    uint64_t revision_ = 0;
};

} // namespace LiveWorld
