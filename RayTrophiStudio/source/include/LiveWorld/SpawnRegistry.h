#pragma once

#include "LiveWorld/Spawn.h"

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

// Who is alive: handles, node names and keys of the objects made while the world runs.
// It knows no mesh and no scene. Package W1, owner: Claude. Main thread only.
namespace LiveWorld {

struct SpawnRecord {
    SpawnHandle handle;
    SpawnRequest request;
    std::string node;    // scene node name; no other object of this run ever had it
    uint64_t serial = 0; // grows with every birth
};

class SpawnRegistry {
  public:
    SpawnHandle add(const SpawnRequest& request) {
        uint32_t slot = 0;
        if (free_.empty()) {
            slot = static_cast<uint32_t>(slots_.size());
            slots_.emplace_back();
        } else {
            slot = free_.back();
            free_.pop_back();
        }
        Slot& s = slots_[slot];
        const SpawnHandle handle{slot, s.generation};
        // Backends, caches and pending deletes find objects by name. A reused name would hand
        // them the dead object's data, so slot and generation are part of it.
        std::string node = request.source + "~" + std::to_string(slot) + "." +
                           std::to_string(s.generation);
        s.record = SpawnRecord{handle, request, std::move(node), next_serial_++};
        by_node_[s.record->node] = slot;
        if (request.key.valid()) {
            by_key_[request.key] = slot;
        }
        ++size_;
        return handle;
    }

    // False for a handle that is old, empty or from a closed scene.
    bool remove(SpawnHandle handle) {
        if (!find(handle)) {
            return false;
        }
        Slot& s = slots_[handle.slot];
        by_node_.erase(s.record->node);
        if (s.record->request.key.valid()) {
            by_key_.erase(s.record->request.key);
        }
        s.record.reset();
        --size_;
        if (++s.generation != 0) { // a slot whose generations ran out is never used again
            free_.push_back(handle.slot);
        }
        return true;
    }

    const SpawnRecord* find(SpawnHandle handle) const {
        if (!handle.valid() || handle.slot >= slots_.size()) {
            return nullptr;
        }
        const Slot& s = slots_[handle.slot];
        return s.record && s.generation == handle.generation ? &*s.record : nullptr;
    }
    const SpawnRecord* findNode(const std::string& node) const {
        const auto it = by_node_.find(node);
        return it == by_node_.end() ? nullptr : &*slots_[it->second].record;
    }
    const SpawnRecord* findKey(const EntityKey& key) const {
        const auto it = by_key_.find(key);
        return it == by_key_.end() ? nullptr : &*slots_[it->second].record;
    }

    // Objects born from now on have a serial of at least this. A session keeps it to undo its own.
    uint64_t mark() const { return next_serial_; }
    std::vector<SpawnHandle> since(uint64_t mark) const {
        std::vector<SpawnHandle> out;
        for (const Slot& s : slots_) {
            if (s.record && s.record->serial >= mark) {
                out.push_back(s.record->handle);
            }
        }
        return out;
    }

    // Handles from before stay refused: generations go on instead of starting again.
    void clear() {
        for (const SpawnHandle handle : since(0)) {
            remove(handle);
        }
    }
    size_t size() const { return size_; }

  private:
    struct Slot {
        uint32_t generation = 1;
        std::optional<SpawnRecord> record;
    };
    std::vector<Slot> slots_;
    std::vector<uint32_t> free_;
    std::unordered_map<std::string, uint32_t> by_node_;
    std::unordered_map<EntityKey, uint32_t, EntityKeyHash> by_key_;
    uint64_t next_serial_ = 1;
    size_t size_ = 0;
};

} // namespace LiveWorld
