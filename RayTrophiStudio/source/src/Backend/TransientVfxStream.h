#pragma once

#include "../Game/VfxPlayback.h"
#include "TransientVfxCache.h"

namespace Backend::TransientVfxRaster {

using Stats = Game::TransientVfx::PlaybackStats;
using Clip = Game::TransientVfx::Asset;

struct PointPlan {
    bool started{};
    std::vector<uint32_t> failed;
    std::vector<uint32_t> frames;

    bool contains(uint32_t f) const {
        return std::find(frames.begin(), frames.end(), f) != frames.end();
    }

    template<class Instance>
    static uint32_t sample(const Instance& i, float& fraction) {
        const auto& clip = *i.asset;
        const float duration = clip.loop ? clip.duration : i.duration;
        const float time = i.age / (std::max)(1e-6f, duration);
        const float phase = clip.loop ? time - std::floor(time) : std::clamp(time, 0.f, 1.f);
        const float pos = phase * clip.frames;
        const auto logical = (std::min)(uint32_t(pos), clip.frames - 1);
        fraction = logical + 1 < clip.frames ? pos - logical : 0.f;
        return logical;
    }

    template<class Instance>
    void add(const Instance& i) {
        float fraction{};
        const auto f = sample(i, fraction);
        if (!contains(f)) {
            frames.push_back(f);
        }
    }
};

struct PointStream {
    static constexpr uint32_t maxLayers = 16;
    std::array<uint32_t, maxLayers> frames{};
    std::array<uint32_t, maxLayers> counts{};
    std::vector<uint8_t> raw;
    uint32_t cursor{};
    bool overflow{};
    std::vector<uint32_t> demand;
    std::vector<uint32_t> ahead;
#ifndef __ANDROID__
    std::shared_ptr<Game::TransientVfx::Playback> playback;
#endif

    PointStream() {
        frames.fill(UINT32_MAX);
    }

    static uint32_t workers(uint32_t layers) {
        return layers > 4 ? 4 : 1;
    }

    static uint32_t decodedSlots(uint32_t layers) {
        // Two complete prediction waves for ten independent playheads.
        return layers > 4 ? 20u : layers;
    }

    static uint64_t cpuBudget(const Clip& clip, uint32_t layers) {
        // Decoded jobs, one consumer, compressed scratch per worker and seek table.
        if (!clip.stream) {
            return clip.data.size();
        }
        const uint64_t buffers = decodedSlots(layers) + 1ull + workers(layers);
        return buffers * clip.edge * clip.edge * 8 + 16ull * workers(layers) + 24ull * clip.frames;
    }

    uint32_t find(uint32_t frame) const {
        return uint32_t(std::find(frames.begin(), frames.end(), frame) - frames.begin());
    }

    void plan(TransientVfxCache& tex, const Clip& clip, const PointPlan& plan,
              VkCommandBuffer cmd, Stats& stats) {
#ifndef __ANDROID__
        stats.unique += uint32_t(plan.frames.size());
        stats.layers += tex.slices;
        demand.clear();
        for (auto frame : plan.frames) {
            if (find(frame) == maxLayers) {
                demand.push_back(frame);
            } else {
                ++stats.hits;
            }
        }
        ahead.clear();
        // Prioritize every playhead's immediate successor before looking
        // two frames ahead. Retain the second wave across skipped render ticks.
        const uint32_t horizon = tex.slices > 4 ? 2u : 1u;
        for (uint32_t step = 1; step <= horizon; ++step) {
            for (auto frame : plan.frames) {
                if (!clip.loop && frame + step >= clip.frames) {
                    continue;
                }
                const auto f = (frame + step) % clip.frames;
                if (!plan.contains(f) && find(f) == maxLayers) {
                    ahead.push_back(f);
                }
            }
        }
        if (!demand.empty()) {
            tex.beginUploads(cmd);
        } else {
            tex.cursor = tex.end = 0;
        }
        overflow = plan.frames.size() > tex.slices;
        if (!playback) {
            playback = startPlayback(clip, decodedSlots(tex.slices), workers(tex.slices));
        }
        if (playback) {
            stats.workers += playbackWorkers(*playback);
            // A budget-constrained overfull plan uses synchronous replacement.
            if (overflow) {
                demand.clear();
            } else {
                planPlayback(*playback, demand, ahead);
            }
        }
#endif
    }

    const char* select(VkCommandBuffer cmd, TransientVfxCache& tex, const Clip& clip,
                       const PointPlan& plan, uint32_t& frame, uint32_t& layer, Stats& stats) {
#ifdef __ANDROID__
        return "vfx_asset_mobile_fallback";
#else
        layer = find(frame);
        if (layer != maxLayers) {
            return nullptr;
        }
        for (uint32_t n = 0; n < tex.slices; ++n) {
            layer = cursor;
            cursor = (cursor + 1) % tex.slices;
            if (!plan.contains(frames[layer])) {
                break;
            }
        }
        uint32_t count{};
        if (overflow && playback) {
            demand = {frame};
            planPlayback(*playback, demand, {});
        }
        const auto pending = std::find(demand.begin(), demand.end(), frame);
        const bool queued = playback && pending != demand.end();
        const auto problem = queued
            ? takeFrame(*playback, demand, frame, raw, count, stats)
            : readStreamFrame(clip, frame, raw, count);
        if (pending != demand.end()) {
            demand.erase(std::find(demand.begin(), demand.end(), frame));
        }
        if (problem) {
            return problem;
        }

        constexpr auto transfer = VK_PIPELINE_STAGE_TRANSFER_BIT;
        constexpr auto vertex = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT;
        VkMemoryBarrier reuse{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        reuse.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        reuse.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        VkImageMemoryBarrier image{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        image.srcQueueFamilyIndex = image.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        image.image = tex.image;
        // Initialize all layers for the array view, then transition only the selected layer.
        image.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1,
                                  tex.uploaded ? layer : 0u, tex.uploaded ? 1u : tex.slices};
        image.oldLayout = tex.uploaded ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                       : VK_IMAGE_LAYOUT_UNDEFINED;
        image.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        image.srcAccessMask = tex.uploaded ? VK_ACCESS_SHADER_READ_BIT : 0;
        image.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        const bool mapped = tex.cursor < tex.end;
        vkCmdPipelineBarrier(cmd, vertex | transfer, transfer, 0, mapped ? 0u : 1u,
                             &reuse, 0, nullptr, 1, &image);

        VkBufferImageCopy copy{};
        if (mapped) {
            copy.bufferOffset = VkDeviceSize(tex.cursor++) * raw.size();
            std::memcpy(tex.mapped + copy.bufferOffset, raw.data(), raw.size());
            stats.mappedBytes += raw.size();
        } else {
            // Vulkan limits each update to 64 KiB. A point frame is always word aligned.
            for (size_t pos = 0; pos < raw.size(); pos += 65536) {
                const auto bytes = (std::min)(size_t(65536), raw.size() - pos);
                vkCmdUpdateBuffer(cmd, tex.staging, pos, bytes, raw.data() + pos);
            }
            VkMemoryBarrier copied{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            copied.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            copied.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(cmd, transfer, transfer, 0, 1, &copied, 0, nullptr, 0, nullptr);
        }
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, layer, 1};
        copy.imageExtent = {tex.width, tex.width, 1};
        vkCmdCopyBufferToImage(cmd, mapped ? tex.uploadRing : tex.staging,
                               tex.image, image.newLayout, 1, &copy);

        image.oldLayout = image.newLayout;
        image.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        image.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        image.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, transfer, vertex, 0, 0, nullptr, 0, nullptr, 1, &image);
        tex.uploaded = true;
        frames[layer] = frame;
        counts[layer] = count;
        ++stats.uploads;
        stats.bytes += raw.size();
        return nullptr;
#endif
    }
};
} // namespace Backend::TransientVfxRaster
