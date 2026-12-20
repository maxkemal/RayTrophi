// Local to the two raster frame builders. The shadow atlas binds the same set
// as the sky. Updating even an unused binding after that bind invalidates the
// command buffer being recorded. Draining previous submissions cannot fix it.
const auto prepareCloudRasterBindings = [this](uint32_t targetWidth, uint32_t targetHeight) {
    m_cloudRasterWritten = false;
    if (!m_device || targetWidth == 0 || targetHeight == 0 || !m_cloudRtRendering ||
        m_camera.orthographic || m_viewportMode != ViewportMode::MaterialPreview ||
        m_device->m_cloudRasterPipeline == VK_NULL_HANDLE ||
        m_interactiveViewport.materialPreviewDescSet == VK_NULL_HANDLE) {
        return false;
    }
    const uint32_t div = static_cast<uint32_t>(
        std::clamp(m_cachedClouds.quality.realtime_resolution_divisor, 1, 8));
    const uint32_t w = (std::max)(1u, targetWidth / div), h = (std::max)(1u, targetHeight / div);
    const uint32_t interleave = static_cast<uint32_t>(
        std::clamp(m_cachedClouds.quality.realtime_interleave, 1, 4));
    const bool resize = w != m_device->m_cloudRasterW || h != m_device->m_cloudRasterH ||
        interleave != m_device->m_cloudInterleave || !m_device->m_cloudRasterOut.view ||
        !m_device->m_cloudFresh.view;
    if (resize || m_cloudBoundPreviewSet != m_interactiveViewport.materialPreviewDescSet) {
        // Retire readers before replacing their image views, not after allocation.
        drainInteractiveViewportInFlight("cloud_raster");
        if (g_vulkan_device_lost) {
            return false;
        }
    }
    const bool targetsRecreated = resize && m_device->ensureCloudRasterTargets(w, h, interleave);
    if (resize && !targetsRecreated) {
        m_cloudBoundPreviewSet = VK_NULL_HANDLE;
        m_cloudShadowBound = false;
        m_cloudRasterHistoryValid = false;
        return false;
    }
    // ★ The material-preview set is REALLOCATED when the viewport pipeline is
    //   rebuilt (a gas/fluid domain entering the scene does it). A new set has
    //   no bindings 25-27: the sky then read an unwritten descriptor and went
    //   black for the rest of the session. Rebind on either change.
    if (m_device->m_cloudRasterW != 0 &&
        (targetsRecreated || m_cloudBoundPreviewSet != m_interactiveViewport.materialPreviewDescSet)) {
        m_cloudShadowBound = false;
        VkDescriptorImageInfo ii{m_device->m_cloudRasterOut.sampler, m_device->m_cloudRasterOut.view,
                                 VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet wr{};
        wr.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wr.dstSet = m_interactiveViewport.materialPreviewDescSet;
        wr.dstBinding = 25;
        wr.descriptorCount = 1;
        wr.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        wr.pImageInfo = &ii;
        vkUpdateDescriptorSets(m_device->getDevice(), 1, &wr, 0, nullptr);
        // 26/27: cloud shadow map + the frame block (sun, map centre).
        if (m_device->m_cloudShadowMap.view) {
            VkDescriptorImageInfo si{m_device->m_cloudShadowMap.sampler, m_device->m_cloudShadowMap.view,
                                     VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorBufferInfo fb{m_device->m_cloudRasterFrameBuf.buffer, 0,
                                      VK_WHOLE_SIZE};
            VkWriteDescriptorSet sw[2]{};
            for (int i = 0; i < 2; ++i) {
                sw[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                sw[i].dstSet = m_interactiveViewport.materialPreviewDescSet;
                sw[i].dstBinding = 26u + uint32_t(i);
                sw[i].descriptorCount = 1;
            }
            sw[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            sw[0].pImageInfo = &si;
            sw[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            sw[1].pBufferInfo = &fb;
            vkUpdateDescriptorSets(m_device->getDevice(), 2, sw, 0, nullptr);
            m_cloudShadowBound = true;
        }
        m_cloudBoundPreviewSet = m_interactiveViewport.materialPreviewDescSet;
        m_cloudRasterHistoryValid = false;
    }
    if (!m_device->m_cloudRasterW) {
        m_cloudBoundPreviewSet = VK_NULL_HANDLE;
        m_cloudShadowBound = false;
        m_cloudRasterHistoryValid = false;
        return false;
    }
    return true;
};
