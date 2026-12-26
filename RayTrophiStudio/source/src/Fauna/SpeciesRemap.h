#pragma once

#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace Fauna {

// The wire index is uint16_t. Keep the missing marker outside its entire range.
class SpeciesRemap {
    std::map<std::string, uint32_t> current;
    std::set<std::string> seen;
    std::vector<uint32_t> slots;

  public:
    explicit SpeciesRemap(const auto& catalog) {
        for (const auto& entry : catalog) {
            current.emplace(entry.id, static_cast<uint32_t>(current.size()));
        }
    }

    bool append(const std::string& id) {
        if (id.empty() || !seen.insert(id).second) {
            return false;
        }
        const auto it = current.find(id);
        slots.push_back(it == current.end() ? UINT32_MAX : it->second);
        return true;
    }

    // Caller validates every wire index before filtering, including deleted species.
    template<class Rows, class Index>
    void apply(Rows& rows, Index index) const {
        size_t keep = 0;
        for (size_t i = 0; i < rows.size(); ++i) {
            if (retain(index(rows[i]))) {
                if (i != keep) {
                    rows[keep] = std::move(rows[i]);
                }
                ++keep;
            }
        }
        rows.resize(keep);
    }

  private:
    bool retain(uint16_t& index) const {
        const auto mapped = slots[index];
        if (mapped > UINT16_MAX) {
            return false;
        }
        index = static_cast<uint16_t>(mapped);
        return true;
    }
};

} // namespace Fauna
