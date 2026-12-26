#pragma once
#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace Fauna::Render {
struct InsectDetail {
    static constexpr unsigned stamp = 3, hidden = 4;
    struct Choice {
        float pixels;
        uint64_t id;
        unsigned index, level;
    };
    std::unordered_map<uint64_t, unsigned> previous;
    std::vector<Choice> visible;
    std::vector<uint64_t> culled;

    void add(uint64_t id, unsigned index, float pixels) {
        const auto last = previous.find(id);
        if (!(pixels > 1.5f) ||
            (last != previous.end() && last->second == hidden && pixels < 1.725f)) {
            culled.push_back(id);
            return;
        }
        const auto threshold = [&](unsigned lod, float px) {
            if (last == previous.end()) return px;
            return px * (last->second <= lod ? 0.85f : 1.15f);
        };
        unsigned lod = pixels >= threshold(0, 90) ? 0 :
                       pixels >= threshold(1, 20) ? 1 :
                       pixels >= threshold(2, 5) ? 2 : stamp;
        visible.push_back({pixels, id, index, lod});
    }

    void finish() {
        std::sort(visible.begin(), visible.end(), [](const Choice& a, const Choice& b) {
            return a.pixels == b.pixels ? a.id < b.id : a.pixels > b.pixels;
        });
        previous.clear();
        for (auto id : culled) previous[id] = hidden;
        culled.clear();
        unsigned close = 0;
        for (auto& c : visible) {
            previous[c.id] = c.level;
            if (c.level == 0 && ++close > 4) c.level = 1;
        }
    }
};
} // namespace Fauna::Render
