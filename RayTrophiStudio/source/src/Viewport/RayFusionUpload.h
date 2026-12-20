#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <vulkan/vulkan.h>

namespace RayFusionUpload {
// Previous transforms must be captured before the in-place transfer writes.
// The queue orders this copy after earlier consumers, without host mapping.
inline void previous(VkCommandBuffer cmd, VkBuffer active, VkBuffer history,
                     VkDeviceSize bytes) {
    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    const VkBufferCopy region{0, 0, bytes};
    vkCmdCopyBuffer(cmd, active, history, 1, &region);
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
}

// Only compare against the last submitted CPU array. GPU-produced placements
// invalidate the mirror. Coalesce dirty runs and cap command count for churn.
template<class T>
void changed(VkCommandBuffer cmd, VkBuffer buffer, const std::vector<T>& next,
             const std::vector<T>& previous, bool valid, VkDeviceSize base = 0) {
    static_assert(sizeof(T) % 4 == 0 && sizeof(T) <= 65536);
    constexpr size_t batch = 65536 / sizeof(T);
    const size_t common = valid ? (std::min)(previous.size(), next.size()) : 0;
    const auto equal = [&](size_t i) {
        return i < common && std::memcmp(&previous[i], &next[i], sizeof(T)) == 0;
    };
    // Avoid uploading a static suffix when the dirty-run cap is reached.
    // An appended range has no valid mirror and must never be trimmed.
    size_t limit = next.size();
    if (limit == common) {
        while (limit >= batch &&
               std::memcmp(previous.data() + limit - batch, next.data() + limit - batch,
                           batch * sizeof(T)) == 0) {
            limit -= batch;
        }
        while (limit && equal(limit - 1)) {
            --limit;
        }
    }
    unsigned runs = 0;
    size_t i = 0;
    while (i < limit) {
        if (runs < 32 && equal(i)) {
            ++i;
            continue;
        }
        const size_t first = i++;
        const size_t end = (std::min)(first + batch, limit);
        if (++runs >= 32) {
            i = end;
        } else {
            while (i < end && !equal(i)) {
                ++i;
            }
        }
        vkCmdUpdateBuffer(cmd, buffer, base + first * sizeof(T), (i - first) * sizeof(T),
                          next.data() + first);
    }
}

// Retain the allocation of each string across visibility and pose changes.
inline void put(std::vector<std::string>& values, size_t slot, const std::string& value) {
    if (slot == values.size()) {
        values.push_back(value);
    } else if (values[slot] != value) {
        values[slot] = value;
    }
}
}
