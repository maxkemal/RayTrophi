// Texture-page compaction hook of VulkanBackendAdapter (doku dizisi C modeli).
// Moves every 2D material texture into a layer of a shared 2D-array page and
// rewrites every descriptor that named the old standalone image view.
// Design: docs/dev/MATERIAL_TEXTURE_ARRAYS.md, "C MODELI — KESIN TASARIM".

#include "Backend/VulkanBackend.h"
#include "Backend/TerrainMapRelease.h"
#include "Backend/VulkanMaterialTextureBinding.h"
#include "Backend/VulkanMaterialTextureStorage.h"

#include <algorithm>
#include <string>

namespace Backend {

// Called under m_mutex after publishing the complete terrain SSBO. The old
// views stay alive until every active texture binding has been rewritten.
void VulkanBackendAdapter::publishTerrainMapsLocked(
    const std::vector<VulkanRT::VkTerrainLayerData>& layers, bool added) {
    std::vector<int64_t> stale;
    for (const auto& [key, id] : m_uploadedImageIDs) {
        const auto reverse = m_textureIdToCacheKey.find(id);
        if (TerrainMapRelease::obsolete(key, id, layers) &&
            reverse != m_textureIdToCacheKey.end() && reverse->second == key &&
            m_uploadedImages.contains(id)) {
            stale.push_back(id);
        }
    }
    if (stale.empty() || m_inBatchedTextureUpload) {
        if (added && !m_inBatchedTextureUpload) {
            compactMaterialTexturesLocked();
        }
        return;
    }

    // A freed RT array slot must never name a dead VkImageView. Keep one
    // ordinary standalone texel for all unused terrain slots until purge.
    if (m_device->hasHardwareRT() && !m_terrainDescriptorFallback) {
        const uint8_t pixel[4] = {0, 0, 0, 255};
        m_terrainDescriptorFallback = uploadTexture2D(pixel, 1, 1, 4, false, false);
        if (m_terrainDescriptorFallback <= 0) {
            m_terrainDescriptorFallback = 0;
            compactMaterialTexturesLocked();
            return;
        }
    }
    m_device->waitIdle();
    std::vector<decltype(m_uploadedImages)::node_type> retired;
    retired.reserve(stale.size());
    for (const auto id : stale) {
        retired.push_back(m_uploadedImages.extract(id));
    }
    // A normal append would leave the old array layers allocated forever.
    compactMaterialTexturesLocked(true);
    if (m_device->hasHardwareRT()) {
        const auto& fallback = m_uploadedImages.at(m_terrainDescriptorFallback);
        for (const auto id : stale) {
            m_device->updateRTTextureDescriptor(static_cast<uint32_t>(id), fallback);
        }
    }
    m_device->waitIdle();
    for (auto& node : retired) {
        const auto id = node.key();
        // The scene manager's destroy callback looks up the live handle by id.
        m_uploadedImages.insert(std::move(node));
        destroyTexture(id);
    }
}

void VulkanBackendAdapter::compactMaterialTexturesLocked(bool reclaim) {
    if (!m_device || !m_device->isInitialized() || (m_uploadedImages.empty() && !reclaim)) return;
    if (!m_textureStorage) {
        m_textureStorage = std::make_unique<Backend::MaterialTextureStorage::Storage>(*m_device);
    }

    // The matcap is held by value without its id; per-texture samplers survive
    // compaction unchanged, so the sampler identifies it afterwards.
    const VkSampler matcapSampler = m_interactiveViewport.matcapImage.sampler;

    const auto& caps = m_device->getCapabilities();
    const VkDevice vkDevice = m_device->getDevice();
    // Same policy as the per-texture samplers in uploadTexture2D.
    auto makeSampler = [&](uint32_t mipLevels) -> VkSampler {
        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = VK_FILTER_LINEAR;
        sci.minFilter = VK_FILTER_LINEAR;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        if (caps.supportsSamplerAnisotropy && mipLevels > 1) {
            sci.anisotropyEnable = VK_TRUE;
            sci.maxAnisotropy = std::clamp(caps.maxSamplerAnisotropy, 1.0f, 8.0f);
        } else {
            sci.anisotropyEnable = VK_FALSE;
            sci.maxAnisotropy = 1.0f;
        }
        sci.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        sci.minLod = 0.0f;
        sci.maxLod = static_cast<float>(mipLevels - 1);
        VkSampler sampler = VK_NULL_HANDLE;
        vkCreateSampler(vkDevice, &sci, nullptr, &sampler);
        return sampler;
    };

    // Descriptors queued before the RT set existed still name the old views.
    m_device->clearPendingRTTextureDescriptors();

    const Backend::MaterialTextureStorage::CompactionReport report =
        m_textureStorage->compact(*m_device, m_uploadedImages, makeSampler,
                                  [this](int64_t id) {
                                      // World and preview environment maps are bound to
                                      // standalone env slots outside the material table.
                                      return id == m_terrainDescriptorFallback ||
                                             id == m_envTexID ||
                                             id == m_interactiveViewport.envMapStudioID ||
                                             id == m_interactiveViewport.envMapOutdoorID;
                                  }, reclaim);

    SCENE_LOG_INFO("[TexturePages] compaction result=" + std::to_string(report.result) +
                   " packed=" + std::to_string(report.texturesPacked) +
                   " skipped=" + std::to_string(report.texturesSkipped) +
                   " pages=" + std::to_string(report.pages) +
                   " capacity=" + std::to_string(m_textureStorage->pageBudget()) +
                   " over_viewport_budget=" + std::to_string(report.pagesOverViewportBudget) +
                   " allocated_mb=" + std::to_string(report.allocatedBytes >> 20));

    // Failure may return before compact's wait. Protect the resident ref table.
    if (report.result != VK_SUCCESS) {
        m_device->waitIdle();
    }
    // Rewrite every slot even on failure: pending descriptors were cleared above
    // and the handles are either unchanged (failure) or swapped (success).
    for (const auto& [id, img] : m_uploadedImages) {
        if (id <= 0 || !img.view || !img.sampler) continue;
        const uint32_t slot = static_cast<uint32_t>(id);
        if (m_device->hasHardwareRT()) {
            m_device->updateRTTextureDescriptor(slot, img);
        }
    }
    // Material preview set: pages + slot->ref table, rewritten as a whole
    // (the device is idle). The RayFusion passes follow the generation stamp.
    // Viewport slot->ref table follows the (possibly unchanged) placement. The
    // device is idle here, so the resident table can be updated in place.
    m_textureStorage->ensureDescriptorResources(*m_device);
    m_textureStorage->rebuildRefTable(*m_device, m_uploadedImages);
    bool previewSetRewritten = false;
    if (m_interactiveViewport.materialPreviewDescSet != VK_NULL_HANDLE) {
        previewSetRewritten = Backend::MaterialTextureBinding::writeAll(*m_device, m_textureStorage,
                                                  m_interactiveViewport.materialPreviewDescSet,
                                                  1, 29);
    }
    const uint64_t genBeforeCompaction = m_textureCacheGeneration;
    ++m_textureCacheGeneration;
    // Only stamp the preview descriptor set as fresh if it was already at
    // genBeforeCompaction (i.e. no prior texture purge invalidated binding 2
    // env/matcap views) and its standalone env maps are still live. Otherwise
    // leave the mismatch intact so renderInteractiveViewportImpl rebuilds the
    // descriptor set cleanly before drawing.
    const bool envSlotsAlive =
        (m_interactiveViewport.envMapStudioID == 0 ||
         m_uploadedImages.count(m_interactiveViewport.envMapStudioID) > 0) &&
        (m_interactiveViewport.envMapOutdoorID == 0 ||
         m_uploadedImages.count(m_interactiveViewport.envMapOutdoorID) > 0);
    if (previewSetRewritten && envSlotsAlive &&
        m_interactiveViewport.materialPreviewDescSetTextureGeneration == genBeforeCompaction) {
        m_interactiveViewport.materialPreviewDescSetTextureGeneration = m_textureCacheGeneration;
    }
    m_interactiveViewport.dirty = true;
    if (report.result != VK_SUCCESS || report.texturesPacked == 0) return;

    if (matcapSampler) {
        for (const auto& [id, img] : m_uploadedImages) {
            if (img.sampler != matcapSampler) continue;
            m_interactiveViewport.matcapImage = img;
            if (m_interactiveViewport.matcapDescSet != VK_NULL_HANDLE) {
                VkDescriptorImageInfo di{img.sampler, img.view,
                                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                wds.dstSet = m_interactiveViewport.matcapDescSet;
                wds.dstBinding = 0;
                wds.descriptorCount = 1;
                wds.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                wds.pImageInfo = &di;
                vkUpdateDescriptorSets(vkDevice, 1, &wds, 0, nullptr);
            }
            break;
        }
    }

    // Every other viewport consumer (material preview set, env slots, RayFusion
    // passes, IBL) re-resolves from m_uploadedImages when the generation stamp
    // (bumped above) moves.
}

} // namespace Backend
