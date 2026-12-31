// Private RT hair AS publication and prepass. Included only by VulkanBackend.cpp.
bool VulkanBackendAdapter::uploadHairGuidesGPU(const std::vector<float>& guidePointsXYZR,
    const std::vector<VulkanRT::VulkanDevice::HairExpandPush>& dispatches,
    uint32_t worstCaseSegmentCount, bool anyDynamic,
    const std::vector<uint32_t>& guideCoatColors) {
    if (!hairGpuAvailable() || guidePointsXYZR.empty() || dispatches.empty() || worstCaseSegmentCount == 0)
        return false;
    std::lock_guard<std::recursive_mutex> lock(m_mutex);

    if (!m_device->prepareHairExpandBuffers(guidePointsXYZR, worstCaseSegmentCount, guideCoatColors)) return false;
    m_hairGpuDispatches = dispatches;
    // Re-base every dispatch onto the guide region just written.
    {
        const uint32_t base = m_device->hairGuideBasePoints();
        const uint32_t colorBase = m_device->hairGuideColorBase();
        for (auto& d : m_hairGpuDispatches) {
            d.guideOffset += base;
            d.guideColorOffset += colorBase;
        }
    }
    m_hairAnyDynamic    = anyDynamic;   // dynamic hair → force MODE_BUILD in the prepass refit

    auto partition=Hair::RtBlasSplit::state(m_device->getDevice());
    const bool allowSplit=partition->installedShaders&&!partition->rejected&&Hair::RtBlasSplit::requested()&&
        Hair::RtPhysicsUpload::split&&m_device->hasTonemapPipeline()&&m_vkInstances.size()<=4096;
    auto ranges=Hair::RtBlasSplit::plan(dispatches,Hair::RtBlasSplit::flags,worstCaseSegmentCount,anyDynamic,allowSplit);
    if(allowSplit&&partition->installedMicro&&Hair::RtBlasSplit::microRequested()){
        auto candidate=Hair::RtBlasSplit::microPlan(dispatches,Hair::RtBlasSplit::flags,worstCaseSegmentCount,anyDynamic,ranges);
        if(Hair::RtMicroBounds::prepare(*m_device,*partition,partition->microSource,m_device->hairAabbBuffer(),Hair::RtMicroBounds::required(candidate)))ranges=std::move(candidate);
    }
    const uint64_t limit=m_device->getCapabilities().maxTlasInstances;
    if(limit&&m_vkInstances.size()+ranges.size()>limit)ranges={{0,worstCaseSegmentCount,anyDynamic}};
    const bool layoutChanged=(ranges.size()!=partition->built.size())||
        (ranges.size()>1&&ranges!=partition->built)||
        (ranges.size()==1&&partition->built.size()==1&&ranges.front().micro!=partition->built.front().micro);
    const bool topologyChanged = layoutChanged || (!m_hairGpuActive)
                              || (worstCaseSegmentCount != m_hairGpuWorstSegments)
                              || m_hairVkInstances.empty();

    if (topologyChanged) {
        // Only the topology change carries a full drain — steady-state frames refit in the
        // ping-pong prepass. Run the compute ONCE here so the hair BLAS builds over real
        // (filled) AABBs rather than uninitialized memory.
        // clearHairGeometry() opens with its own vkDeviceWaitIdle, so drain here ONLY when
        // there is nothing to clear; doing both stalled the device twice per rebuild, which
        // matters when several rebuilds land in one frame (see the coalescing guard in
        // Renderer::uploadHairToGPU — the pause-transition TDR).
        if (!m_hairVkInstances.empty() || !m_hairGroomRegistry.empty()) {
            clearHairGeometry(false);
        } else {
            m_device->waitIdle();
        }

        VkCommandBuffer cmd = m_device->beginSingleTimeCommands();
        if (cmd == VK_NULL_HANDLE) return false;
        m_device->recordHairExpand(cmd, m_hairGpuDispatches);
        Hair::RtMicroBounds::record(cmd,*partition,ranges);
        VkMemoryBarrier b{}; b.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, 0, 1, &b, 0, nullptr, 0, nullptr);
        if(!m_device->endSingleTimeCommands(cmd))return false;

        // Borrow disjoint subranges of the one AABB allocation. Segment
        // indices in all three hit stages add the tagged instance base.
        auto buildRanges=[&](){
            for(const auto& r:ranges){
                auto view=r.micro?partition->microBuffer:m_device->hairAabbBuffer();
                const uint64_t offset=uint64_t(r.micro?r.microBase:r.base)*sizeof(VkAabbPositionsKHR);
                const uint32_t primitives=Hair::RtBlasSplit::primitiveCount(r);
                const uint64_t bytes=uint64_t(primitives)*sizeof(VkAabbPositionsKHR);
                if(offset>view.size||bytes>view.size-offset)return false;
                view.deviceAddress+=offset;view.size=bytes;
                uint32_t i=m_device->createHairAABB_BLAS_Device(view,primitives);
                if(i==UINT32_MAX)return false;
                VulkanRT::TLASInstance vi;
                vi.blasIndex=i;vi.transform=Matrix4x4();vi.materialIndex=0;
                vi.customIndex=Hair::RtBlasSplit::customIndex(r,ranges.size()>1);
                vi.mask=0xff;vi.frontFaceCCW=false;vi.sbtRecordOffset=m_device->getHairSbtOffset();
                m_hairVkInstances.push_back(vi);
            }
            return true;
        };
        if(!buildRanges()){
            clearHairGeometry(false);
            if(ranges.size()==1&&!ranges.front().micro)return false;
            partition->rejected=true;
            ranges={{0,worstCaseSegmentCount,anyDynamic}};
            if(!buildRanges()){clearHairGeometry(false);return false;}
        }
        auto publishTlas=[&](){
            VulkanRT::TLASCreateInfo ti;ti.instances=m_vkInstances;
            ti.instances.insert(ti.instances.end(),m_hairVkInstances.begin(),m_hairVkInstances.end());
            ti.allowUpdate=true;
            m_device->createTLAS(ti);
            return m_device->canUpdateTLAS(uint32_t(ti.instances.size()))&&
                m_device->motionActiveInstancesAddress()&&m_device->motionInstanceCount()==ti.instances.size();
        };
        if(!publishTlas()&&(ranges.size()>1||ranges.front().micro)){
            // No usable updatable TLAS: do not publish tagged split geometry.
            clearHairGeometry(false);partition->rejected=true;
            ranges={{0,worstCaseSegmentCount,anyDynamic}};
            if(!buildRanges()||!publishTlas()){clearHairGeometry(true);return false;}
        }
        partition->built=ranges;
        m_hairGroomRegistry.clear();
        m_hairGroomRegistry["combined_hair"] = 0;
        m_hairGpuWorstSegments  = worstCaseSegmentCount;
        m_hairGpuActive         = true;
        m_hairTopologySignature = 0;   // the CPU refit path and the GPU path do not mix

        SCENE_LOG_INFO("[Vulkan] Hair GPU path active: " + std::to_string(dispatches.size())
            + " grooms, worst-case " + std::to_string(worstCaseSegmentCount) + " segments (BLAS count="
            + std::to_string(m_hairVkInstances.size()) + ", micro AABB bytes="
            + std::to_string(Hair::RtMicroBounds::required(ranges)) + ")");
    }

    partition->built=ranges;
    m_hairDirtyGpu = true;   // a prepass is due this frame (guides moved)
    resetAccumulation();
    return true;
}

void VulkanBackendAdapter::recordHairPrepass(VkCommandBuffer cmd) {
    if (!hairGpuPrepassPending() || cmd == VK_NULL_HANDLE) return;
    if (!m_device || !m_device->hairExpandReady()) return;   // pipeline was torn down
    const auto partition=Hair::RtBlasSplit::state(m_device->getDevice());
    const bool split=Hair::RtBlasSplit::split(*partition);
    if(m_hairVkInstances.empty()||m_hairVkInstances.size()!=partition->built.size())return;
    for(size_t i=0;i<m_hairVkInstances.size();++i){
        const auto idx=m_hairVkInstances[i].blasIndex;const auto& r=partition->built[i];
        if(idx>=m_device->m_blasList.size())return;
        const auto& b=m_device->m_blasList[idx];
        const auto& view=r.micro?partition->microBuffer:m_device->hairAabbBuffer();
        if(!b.externalGeometry||b.aabbCount!=Hair::RtBlasSplit::primitiveCount(r)||!b.allowUpdate||!b.accel||!b.skinScratchBuffer.buffer||
           b.vertexBuffer.deviceAddress!=view.deviceAddress+uint64_t(r.micro?r.microBase:r.base)*sizeof(VkAabbPositionsKHR))return;
    }
    const uint32_t instanceCount=uint32_t(m_vkInstances.size()+m_hairVkInstances.size());
    if(split&&(!m_device->canUpdateTLAS(instanceCount)||!m_device->m_tlasScratchBuffer.buffer||
       !m_device->motionActiveInstancesAddress()||m_device->motionInstanceCount()!=instanceCount))return;

    // 1. Expand guides -> segment SSBO + AABB buffer (device-resident, no upload).
    const auto timing=Hair::RtPrepassTiming::begin(m_device->getDevice(),m_device->getPhysicalDevice(),m_device->getComputeQueueFamily(),cmd,m_hairGpuWorstSegments,uint32_t(m_hairGpuDispatches.size()),m_hairAnyDynamic,uint32_t(m_hairVkInstances.size()));
    m_device->recordHairExpand(cmd, m_hairGpuDispatches);
    Hair::RtMicroBounds::record(cmd,*partition,partition->built);
    Hair::RtPrepassTiming::expanded(cmd,timing);

    // 2. compute write -> AS build read.
    VkMemoryBarrier b1{}; b1.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b1.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    b1.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, 0, 1, &b1, 0, nullptr, 0, nullptr);

    // 3. Refit the hair BLAS in place (full MODE_BUILD every frame for dynamic hair, whose
    //    chaotic motion would otherwise degenerate a refit-only BVH — see recordHairBlasRefit).
    bool updated=true,full=false;
    for(size_t i=0;i<m_hairVkInstances.size();++i){
        const uint32_t idx=m_hairVkInstances[i].blasIndex;
        updated=m_device->recordHairBlasRefit(cmd,idx,partition->built[i].dynamic)&&updated;
        full|=m_device->m_blasList[idx].refitCount==0;
    }
    Hair::RtPrepassTiming::end(m_device->getDevice(),cmd,timing,updated,full);

    // The TLAS caches BLAS bounds, not just their addresses. Rebuild the
    // existing TLAS in-place AFTER all hair BLAS writes, with the current
    // instance array. No descriptor write, allocation or new AS in this cmd.
    bool tlasOk=true;
    if(split){
        VkMemoryBarrier bounds{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        bounds.srcAccessMask=VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
        bounds.dstAccessMask=VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR|VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                             VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,0,1,&bounds,0,nullptr,0,nullptr);
        tlasOk=m_device->recordTLASRebuildInPlace(cmd);
    }
    Hair::RtPrepassTiming::tlas(m_device->getDevice(),cmd,timing,tlasOk,split);

    VkMemoryBarrier b3{}; b3.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b3.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_SHADER_WRITE_BIT;
    b3.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR, 0, 1, &b3, 0, nullptr, 0, nullptr);

    m_hairDirtyGpu = !(updated&&tlasOk);
}
