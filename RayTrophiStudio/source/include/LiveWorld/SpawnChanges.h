#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <string>
#include <utility>
#include <vector>

class TriangleMesh;

// What was born and what left since the viewport last looked. The viewport applies it to its own
// copy of the scene instead of building that copy again. Package W2, owner: Claude. Main thread.
namespace LiveWorld {

struct SpawnBirth {
    std::string node;
    std::string source; // the node it looks exactly like; empty = its own geometry
    std::vector<std::shared_ptr<TriangleMesh>> meshes;
};

class SpawnChanges {
  public:
    struct Batch {
        std::vector<SpawnBirth> births; // apply these first: a source may be among `gone`
        std::vector<std::string> gone;
        uint64_t from = 0, to = 0; // scene geometry generations
        bool whole = true;         // false: the scene also changed in another way in between
    };

    void record(std::vector<SpawnBirth> births, const std::vector<std::string>& gone,
                uint64_t from, uint64_t to) {
        if (!pending_) {
            batch_ = {};
            batch_.from = from;
            pending_ = true;
        } else if (batch_.to != from) {
            batch_.whole = false;
        }
        batch_.to = to;
        std::move(births.begin(), births.end(), std::back_inserter(batch_.births));
        for (const std::string& node : gone) {
            const auto it = std::find_if(batch_.births.begin(), batch_.births.end(),
                                         [&](const SpawnBirth& b) { return b.node == node; });
            if (it == batch_.births.end()) {
                batch_.gone.push_back(node);
                continue;
            }
            // Never seen by the viewport. Its own copies look like what it looked like.
            const std::string source = it->source;
            batch_.births.erase(it);
            for (SpawnBirth& birth : batch_.births) {
                if (birth.source == node) birth.source = source;
            }
        }
    }

    bool empty() const { return !pending_; }
    Batch take() {
        pending_ = false;
        return std::exchange(batch_, {});
    }
    void clear() { take(); }

  private:
    Batch batch_;
    bool pending_ = false;
};

// Rows of the viewport's instance table. A row that lost its object stays, hidden, and the next
// object of the same mesh takes it over; only when none is left does the table grow.
// Free rows to add beside `needed` new ones, for a mesh that shows `used` objects.
inline size_t spareRows(size_t used, size_t needed) {
    return (std::max<size_t>)(8, (used + needed) / 2);
}

} // namespace LiveWorld
