// Included inside Backend::MaterialTextureStorage. A reservation is local to
// one Vulkan device and one storage generation. No descriptor ABI changes.
namespace {

struct PaintPlan {
    Paint::ImpactLayerDemand::Counts demand;
    uint64_t remaining = 0;

    PaintPlan(VulkanRT::VulkanDevice& device, const std::vector<Page>& retained) {
#ifndef __ANDROID__
        demand = Paint::ImpactLayerDemand::instance().snapshot();
        const uint64_t vram = device.getCapabilities().dedicatedVRAM;
        remaining = (std::min)(uint64_t(96) << 20, vram ? vram / 64 : uint64_t(16) << 20);
        for (const auto& page : retained) {
            if (page.paintReserved) {
                consume(page, page.image.allocatedBytes / page.image.layers);
            }
        }
#else
        (void)device;
        (void)retained;
#endif
    }

    uint32_t request(const MTP::Key& key, uint32_t room, uint64_t layerBytes) const {
        const auto it = demand.find({key.width, key.height});
        if (it == demand.end() || !layerBytes) {
            return 0;
        }
        return static_cast<uint32_t>((std::min)({
            uint64_t(it->second), uint64_t(room), remaining / layerBytes}));
    }

    void consume(const Page& page, uint64_t layerBytes) {
        const auto& key = page.image.key;
        const uint32_t reserved = page.image.layers - page.paintBegin;
        auto it = demand.find({key.width, key.height});
        if (it != demand.end()) {
            it->second -= (std::min)(it->second, reserved);
        }
        RTPERF_FRAME_SCOPE("material.paint_pool.reserve");
        remaining -= (std::min)(remaining, layerBytes * reserved);
    }
};

// Only use otherwise unoccupied descriptor slots. If all descriptors are
// needed, compatible static arrays already had first choice of the reserve.
void addPaintPages(VulkanRT::VulkanDevice& device, PaintPlan& plan,
                   const SamplerFactory& sampler, VkCommandBuffer cmd,
                   std::vector<Page>& fresh, uint32_t base, uint32_t budget) {
    if (!plan.remaining || plan.demand.empty() || !sampler) {
        return;
    }
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(device.getPhysicalDevice(), &props);
    const std::vector<MTP::ImageProfile> profiles{{VK_FORMAT_R8G8B8A8_UNORM, kPageUsage, 0}};
    const auto limits = MTP::queryImageLimits(device.getPhysicalDevice(), props.limits, profiles);
    for (const auto& [extent, count] : plan.demand) {
        if (!count || base + fresh.size() >= budget) {
            continue;
        }
        const auto [width, height] = extent;
        uint32_t mips = 1;
        if (device.supportsGraphicsQueue()) {
            for (uint32_t d = (std::max)(width, height); d > 1; d >>= 1) {
                ++mips;
            }
        }
        const MTP::Key key{0, width, height, mips};
        const uint64_t bytes = uint64_t(width) * height * 4 * 4 / 3 + 4096;
        const auto layers = plan.request(key, limits.layersFor(key), bytes);
        if (!layers) {
            continue;
        }
        Page page;
        page.sampler = sampler(mips);
        if (!page.sampler) {
            continue;
        }
        const auto result = MTP::allocateArrayImage(
            device, limits, key, layers, VulkanRT::VramCategory::Texture,
            cmd, samplingStages(device), page.image);
        if (result != VK_SUCCESS) {
            vkDestroySampler(device.getDevice(), page.sampler, nullptr);
            continue;
        }
        page.paintReserved = true;
        plan.consume(page, page.image.allocatedBytes / layers);
        fresh.push_back(page);
    }
}

} // namespace

bool Storage::uploadPaintLayer(VulkanRT::VulkanDevice& device,
                               const VulkanRT::BufferHandle& staging,
                               uint32_t width, uint32_t height, int64_t slot,
                               VulkanRT::ImageHandle& result) {
    if (!descriptorResourcesReady() || slot <= 0 ||
        static_cast<uint64_t>(slot) >= m_refTableBytes / sizeof(uint32_t)) {
        return false;
    }
    for (uint32_t i = 0; i < m_pages.size() && i < m_pageBudget; ++i) {
        auto& page = m_pages[i];
        const auto& key = page.image.key;
        if (!page.paintReserved || page.paintNext >= page.image.layers ||
            key.width != width || key.height != height) {
            continue;
        }
        RTPERF_FRAME_SCOPE("material.paint_pool.upload");
        VulkanRT::ImageHandle image{};
        image.image = page.image.image;
        image.sharedImage = true;
        image.arrayLayer = page.paintNext;
        image.width = width;
        image.height = height;
        image.format = VK_FORMAT_R8G8B8A8_UNORM;
        image.mipLevels = key.mipLevels;
        image.view = createLayerView(device.getDevice(), image.image, image.format,
                                     image.arrayLayer, image.mipLevels);
        if (!image.view) {
            return false;
        }
        const VkCommandBuffer cmd = device.beginSingleTimeCommands();
        if (!cmd) {
            vkDestroyImageView(device.getDevice(), image.view, nullptr);
            return false;
        }
        const auto stages = samplingStages(device);
        layerBarrier(cmd, image.image, image.arrayLayer, 1,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_READ_BIT,
                     VK_ACCESS_TRANSFER_WRITE_BIT, stages, VK_PIPELINE_STAGE_TRANSFER_BIT);
        device.recordCopyBufferToImage(cmd, staging, image, image.arrayLayer);
        if (image.mipLevels > 1) {
            Backend::regenerateMipChainRegion(cmd, image, 0, 0,
                                               static_cast<int32_t>(width),
                                               static_cast<int32_t>(height));
        } else {
            layerBarrier(cmd, image.image, image.arrayLayer, 1,
                         VK_IMAGE_LAYOUT_GENERAL,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                         VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, stages);
        }
        // The upload path has waited for previous readers. Publish one new
        // slot without replacing the table or any page descriptor.
        const uint32_t ref = MTP::packRef(i, image.arrayLayer);
        vkCmdUpdateBuffer(cmd, m_refTable, VkDeviceSize(slot) * sizeof(ref), sizeof(ref), &ref);
        VkMemoryBarrier ready{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        ready.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        ready.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, stages, 0, 1, &ready,
                             0, nullptr, 0, nullptr);
        device.endSingleTimeCommands(cmd);
        ++page.paintNext;
        result = image;
        return true;
    }
    RTPERF_FRAME_SCOPE("material.paint_pool.miss");
    return false;
}
