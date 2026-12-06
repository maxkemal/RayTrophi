#pragma once

#if defined(RT_PLAYER) && defined(_WIN32)

#include "Core/PlayerCardMailbox.h"
#include "Core/PlayerVideoCard.h"

#include <algorithm>
#include <map>
#include <string>
#include <vector>

namespace AppRuntime {

class PlayerVideoCards {
public:
    ~PlayerVideoCards() {
        closeMapping();
    }

    bool poll(bool enabled, SDL_Renderer* renderer) {
        if (!enabled) {
            closeMapping();
            retry_at_ = 0;
            return clear();
        }

        const auto now = GetTickCount64();
        if (!mapping_view_ && now >= retry_at_) {
            retry_at_ = now + 200;
            openMapping();
        }
        if (!mapping_view_) {
            return clear();
        }

        const auto result = WaitForSingleObject(lock_, 0);
        if (result == WAIT_TIMEOUT) {
            return !PlayerCardMailbox::fresh(header_, now) && clear();
        }
        if (result != WAIT_OBJECT_0) {
            if (result == WAIT_ABANDONED) {
                ReleaseMutex(lock_);
            }
            closeMapping();
            return clear();
        }

        PlayerCardMailbox::Header next{};
        std::memcpy(&next, mapping_view_, sizeof(next));
        if (!PlayerCardMailbox::fresh(next, GetTickCount64())) {
            ReleaseMutex(lock_);
            const bool changed = clear();
            closeMapping();
            return changed;
        }
        if (active() && next.serial == header_.serial && next.received == header_.received) {
            ReleaseMutex(lock_);
            return false;
        }

        PlayerCardMailbox::Table table{};
        std::size_t bytes = 0;
        try {
            if (!PlayerCardMailbox::readTable(mapping_view_, next, table, bytes)) {
                ReleaseMutex(lock_);
                return clear();
            }
            const auto* pixels = mapping_view_ + PlayerCardMailbox::kPayloadStart;
            rgba_.assign(pixels, pixels + bytes);
        } catch (...) {
            ReleaseMutex(lock_);
            throw;
        }
        ReleaseMutex(lock_);
        apply(next, table, renderer);
        return true;
    }

    bool active() const {
        return header_.magic == PlayerCardMailbox::kMagic;
    }

    std::vector<int> activeTrackIds() const {
        std::vector<int> ids;
        ids.reserve(cards_.size());
        for (const auto& entry : cards_) {
            ids.push_back(entry.first);
        }
        return ids;
    }

    std::vector<int> draw(const PlayerOverlayProjection& projection) const {
        struct DrawCard {
            int id;
            const Slot* slot;
            float depth;
        };
        std::array<DrawCard, PlayerCardMailbox::kMaxCards> order{};
        std::size_t count = 0;
        if (!projection.viewport) {
            return {};
        }
        for (const auto& [id, slot] : cards_) {
            const Vec3 anchor = slot.card.anchor(slot.anchor_key.c_str());
            const float depth = Vec3::dot(anchor - projection.origin, projection.forward);
            if (std::isfinite(depth)) {
                order[count++] = {id, &slot, depth};
            }
        }
        std::sort(order.begin(), order.begin() + count, [](const auto& a, const auto& b) {
            return a.depth == b.depth ? a.id < b.id : a.depth > b.depth;
        });
        std::vector<int> drawn;
        drawn.reserve(count);
        for (std::size_t index = 0; index < count; ++index) {
            const auto& entry = order[index];
            if (entry.slot->card.draw(projection, entry.slot->anchor_key.c_str())) {
                drawn.push_back(entry.id);
            }
        }
        std::sort(drawn.begin(), drawn.end());
        return drawn;
    }

private:
    struct Slot {
        explicit Slot(int id) : anchor_key("video_card_" + std::to_string(id)) {}
        std::string anchor_key;
        PlayerVideoCard card;
    };

    void openMapping() {
        lock_ = OpenMutexW(SYNCHRONIZE | MUTEX_MODIFY_STATE, FALSE,
                           L"Local\\RayTrophiVideoCards.v2.lock");
        if (!lock_) {
            return;
        }
        mapping_ = OpenFileMappingW(FILE_MAP_READ, FALSE, L"Local\\RayTrophiVideoCards.v2");
        if (mapping_) {
            mapping_view_ = static_cast<const unsigned char*>(
                MapViewOfFile(mapping_, FILE_MAP_READ, 0, 0, PlayerCardMailbox::kMappingBytes));
        }
        if (!mapping_view_) {
            closeMapping();
        }
    }

    void closeMapping() {
        if (mapping_view_) {
            UnmapViewOfFile(mapping_view_);
            mapping_view_ = nullptr;
        }
        if (mapping_) {
            CloseHandle(mapping_);
            mapping_ = nullptr;
        }
        if (lock_) {
            CloseHandle(lock_);
            lock_ = nullptr;
        }
    }

    bool clear() {
        const bool changed = active();
        for (auto& entry : cards_) {
            entry.second.card.clearFrame();
        }
        cards_.clear();
        std::vector<unsigned char>().swap(rgba_);
        header_ = {};
        return changed;
    }

    void apply(const PlayerCardMailbox::Header& next, const PlayerCardMailbox::Table& table,
               SDL_Renderer* renderer) {
        const auto end = table.begin() + next.count;
        for (auto existing = cards_.begin(); existing != cards_.end();) {
            const auto id = static_cast<std::uint32_t>(existing->first);
            const auto entry = std::find_if(table.begin(), end, [id](const auto& frame) {
                return frame.track_id == id;
            });
            if (entry == end) {
                existing->second.card.clearFrame();
                existing = cards_.erase(existing);
            } else {
                ++existing;
            }
        }
        for (auto entry = table.begin(); entry != end; ++entry) {
            const int id = static_cast<int>(entry->track_id);
            auto slot = cards_.try_emplace(id, id).first;
            slot->second.card.updateRgba(next.serial, next.received, entry->x, entry->z,
                                         entry->physical_height, entry->width, entry->height,
                                         rgba_.data() + entry->offset, renderer);
        }
        header_ = next;
    }

    HANDLE mapping_ = nullptr;
    HANDLE lock_ = nullptr;
    const unsigned char* mapping_view_ = nullptr;
    std::uint64_t retry_at_ = 0;
    PlayerCardMailbox::Header header_{};
    std::vector<unsigned char> rgba_;
    std::map<int, Slot> cards_;
};

} // namespace AppRuntime

#endif
