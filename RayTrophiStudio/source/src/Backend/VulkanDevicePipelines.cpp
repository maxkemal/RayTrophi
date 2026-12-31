/*
 * VulkanDevice compute-pipeline creation helpers.
 * Extracted from VulkanBackend.cpp without changing the public backend API.
 */
#include "Backend/VulkanBackend.h"
#include "Backend/VulkanShapePass.h"
#include "../Hair/HairRtBindCache.h"
#include "Backend/AtmosphereLutParams.h"

namespace VulkanRT {
bool VulkanDevice::createSkinningPipeline(const std::vector<uint32_t>& computeSPV) {
    if (computeSPV.empty()) return false;

    // Recreate-safe: free previous skinning resources first.
    // Existing per-BLAS descriptor sets are allocated from the old pool/layout.
    // Invalidate all cached handles so dispatchSkinning reallocates safely.
    // ★ Raster mesh sets are NOT reachable from here (they live in the viewport
    // backend's RasterMeshBuffer), but the whole pool is destroyed below, so
    // their handles die with it and are re-allocated lazily on the next dispatch.
    for (auto& blas : m_blasList) {
        blas.skinningDescSet = VK_NULL_HANDLE;
    }
    releaseShapeDeviceCaches(*this);
    if (m_shapePipeline) { vkDestroyPipeline(m_device,m_shapePipeline,nullptr); m_shapePipeline=VK_NULL_HANDLE; }
    m_skinningDescSetsLive = 0;
    if (m_skinningPipeline) { vkDestroyPipeline(m_device, m_skinningPipeline, nullptr); m_skinningPipeline = VK_NULL_HANDLE; }
    if (m_skinningPipelineLayout) { vkDestroyPipelineLayout(m_device, m_skinningPipelineLayout, nullptr); m_skinningPipelineLayout = VK_NULL_HANDLE; }
    if (m_skinningDescLayout) { vkDestroyDescriptorSetLayout(m_device, m_skinningDescLayout, nullptr); m_skinningDescLayout = VK_NULL_HANDLE; }
    if (m_skinningDescPool) { vkDestroyDescriptorPool(m_device, m_skinningDescPool, nullptr); m_skinningDescPool = VK_NULL_HANDLE; }
    
    // Descriptor pool — one persistent set per skinned mesh, shared by the raster
    // viewport (RasterMeshBuffer) and the RT path (BLAS).
    //
    // ★★★★ FREE_DESCRIPTOR_SET_BIT is REQUIRED, and the old comment here
    // ("Pool is never reset; sets are allocated once per BLAS and reused every
    // frame — FREE_DESCRIPTOR_SET_BIT not needed") was the bug's charter. Sets
    // are NOT allocated once: every scene rebuild destroys the raster meshes and
    // the BLAS list and builds new ones, so a new set is allocated each time
    // while the previous one is merely dropped. Without the free bit there is no
    // way to give it back, so the pool bleeds one set per skinned mesh per
    // rebuild.
    //
    // Symptom, reported 2026-09-05: GPU compute skinning works, you add ONE
    // object to the scene, and from then on vertices are skinned on the CPU —
    // in the raster viewport AND in Vulkan RT, because they share this pool.
    // The failure is a `return false` inside dispatchSkinningToBuffers, whose
    // only trace was one INFO line printed once per process.
    //
    // The cap is raised as well: a rigged character routinely arrives as a dozen
    // skinned submeshes (body, hair, clothes), and 64 covered barely five of them
    // per rebuild even without the leak.
    const uint32_t kMaxSkinnedMeshes = 512;
    VkDescriptorPoolSize poolSizes[] = { {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kMaxSkinnedMeshes * 7} };
    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.poolSizeCount = 1;
    poolInfo.pPoolSizes = poolSizes;
    poolInfo.maxSets = kMaxSkinnedMeshes;
    poolInfo.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    if (vkCreateDescriptorPool(m_device, &poolInfo, nullptr, &m_skinningDescPool) != VK_SUCCESS) return false;
    m_skinningDescPoolCapacity = kMaxSkinnedMeshes;
    m_skinningDescSetsLive = 0;

    // Create descriptor set layout (7 storage bindings)
    std::vector<VkDescriptorSetLayoutBinding> bindings(7);
    for(int i=0; i<7; ++i){
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = 7;
    layoutInfo.pBindings = bindings.data();
    if (vkCreateDescriptorSetLayout(m_device, &layoutInfo, nullptr, &m_skinningDescLayout) != VK_SUCCESS) {
        vkDestroyDescriptorPool(m_device, m_skinningDescPool, nullptr);
        m_skinningDescPool = VK_NULL_HANDLE;
        return false;
    }

    // Create Pipeline Layout
    VkPushConstantRange pc{};
    pc.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pc.offset = 0;
    pc.size = 8; // 2 uints: vertexCount + boneCount

    VkPipelineLayoutCreateInfo plInfo{};
    plInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plInfo.setLayoutCount = 1;
    plInfo.pSetLayouts = &m_skinningDescLayout;
    plInfo.pushConstantRangeCount = 1;
    plInfo.pPushConstantRanges = &pc;
    if (vkCreatePipelineLayout(m_device, &plInfo, nullptr, &m_skinningPipelineLayout) != VK_SUCCESS) {
        vkDestroyDescriptorSetLayout(m_device, m_skinningDescLayout, nullptr);
        m_skinningDescLayout = VK_NULL_HANDLE;
        vkDestroyDescriptorPool(m_device, m_skinningDescPool, nullptr);
        m_skinningDescPool = VK_NULL_HANDLE;
        return false;
    }

    // Create shader module
    VkShaderModuleCreateInfo smInfo{};
    smInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smInfo.codeSize = computeSPV.size() * sizeof(uint32_t);
    smInfo.pCode = computeSPV.data();
    VkShaderModule compModule;
    if (vkCreateShaderModule(m_device, &smInfo, nullptr, &compModule) != VK_SUCCESS) {
        vkDestroyPipelineLayout(m_device, m_skinningPipelineLayout, nullptr);
        m_skinningPipelineLayout = VK_NULL_HANDLE;
        vkDestroyDescriptorSetLayout(m_device, m_skinningDescLayout, nullptr);
        m_skinningDescLayout = VK_NULL_HANDLE;
        vkDestroyDescriptorPool(m_device, m_skinningDescPool, nullptr);
        m_skinningDescPool = VK_NULL_HANDLE;
        return false;

    }

    VkComputePipelineCreateInfo cpInfo{};
    cpInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpInfo.layout = m_skinningPipelineLayout;
    cpInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpInfo.stage.module = compModule;
    cpInfo.stage.pName = "main";
    
    if (vkCreateComputePipelines(m_device, VK_NULL_HANDLE, 1, &cpInfo, nullptr, &m_skinningPipeline) != VK_SUCCESS) {
        vkDestroyShaderModule(m_device, compModule, nullptr);
        vkDestroyPipelineLayout(m_device, m_skinningPipelineLayout, nullptr);
        m_skinningPipelineLayout = VK_NULL_HANDLE;
        vkDestroyDescriptorSetLayout(m_device, m_skinningDescLayout, nullptr);
        m_skinningDescLayout = VK_NULL_HANDLE;
        vkDestroyDescriptorPool(m_device, m_skinningDescPool, nullptr);
        m_skinningDescPool = VK_NULL_HANDLE;
        return false;
    }

    vkDestroyShaderModule(m_device, compModule, nullptr);
    return true;
}

bool VulkanDevice::createSculptPipeline(const std::vector<uint32_t>& computeSPV) {
    if (computeSPV.empty()) return false;

    if (m_sculptPipeline) { vkDestroyPipeline(m_device, m_sculptPipeline, nullptr); m_sculptPipeline = VK_NULL_HANDLE; }
    if (m_sculptPipelineLayout) { vkDestroyPipelineLayout(m_device, m_sculptPipelineLayout, nullptr); m_sculptPipelineLayout = VK_NULL_HANDLE; }
    if (m_sculptDescLayout) { vkDestroyDescriptorSetLayout(m_device, m_sculptDescLayout, nullptr); m_sculptDescLayout = VK_NULL_HANDLE; }
    if (m_sculptDescPool) { vkDestroyDescriptorPool(m_device, m_sculptDescPool, nullptr); m_sculptDescPool = VK_NULL_HANDLE; }

    // Descriptor pool: allow up to 64 sets, 3 storage buffers each
    const uint32_t kMaxSculptSets = 64;
    VkDescriptorPoolSize poolSizes[] = { {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kMaxSculptSets * 3} };
    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.poolSizeCount = 1;
    poolInfo.pPoolSizes = poolSizes;
    poolInfo.maxSets = kMaxSculptSets;
    poolInfo.flags = 0;
    if (vkCreateDescriptorPool(m_device, &poolInfo, nullptr, &m_sculptDescPool) != VK_SUCCESS) return false;

    // Descriptor layout: 3 storage buffers (positions, normals, weights)
    std::vector<VkDescriptorSetLayoutBinding> bindings(3);
    for (int i = 0; i < 3; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = (uint32_t)bindings.size();
    layoutInfo.pBindings = bindings.data();
    if (vkCreateDescriptorSetLayout(m_device, &layoutInfo, nullptr, &m_sculptDescLayout) != VK_SUCCESS) {
        vkDestroyDescriptorPool(m_device, m_sculptDescPool, nullptr);
        m_sculptDescPool = VK_NULL_HANDLE;
        return false;
    }

    // Pipeline layout with optional push constants (up to 64 bytes)
    VkPushConstantRange pc{};
    pc.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pc.offset = 0;
    pc.size = 64;

    VkPipelineLayoutCreateInfo plInfo{};
    plInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plInfo.setLayoutCount = 1;
    plInfo.pSetLayouts = &m_sculptDescLayout;
    plInfo.pushConstantRangeCount = 1;
    plInfo.pPushConstantRanges = &pc;
    if (vkCreatePipelineLayout(m_device, &plInfo, nullptr, &m_sculptPipelineLayout) != VK_SUCCESS) {
        vkDestroyDescriptorSetLayout(m_device, m_sculptDescLayout, nullptr);
        m_sculptDescLayout = VK_NULL_HANDLE;
        vkDestroyDescriptorPool(m_device, m_sculptDescPool, nullptr);
        m_sculptDescPool = VK_NULL_HANDLE;
        return false;

    }

    // Create shader module
    VkShaderModuleCreateInfo smInfo{};
    smInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smInfo.codeSize = computeSPV.size() * sizeof(uint32_t);
    smInfo.pCode = computeSPV.data();
    VkShaderModule compModule;
    if (vkCreateShaderModule(m_device, &smInfo, nullptr, &compModule) != VK_SUCCESS) {
        vkDestroyPipelineLayout(m_device, m_sculptPipelineLayout, nullptr);
        m_sculptPipelineLayout = VK_NULL_HANDLE;
        vkDestroyDescriptorSetLayout(m_device, m_sculptDescLayout, nullptr);
        m_sculptDescLayout = VK_NULL_HANDLE;
        vkDestroyDescriptorPool(m_device, m_sculptDescPool, nullptr);
        m_sculptDescPool = VK_NULL_HANDLE;
        return false;
    }

    VkComputePipelineCreateInfo cpInfo{};
    cpInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpInfo.layout = m_sculptPipelineLayout;
    cpInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpInfo.stage.module = compModule;
    cpInfo.stage.pName = "main";

    if (vkCreateComputePipelines(m_device, VK_NULL_HANDLE, 1, &cpInfo, nullptr, &m_sculptPipeline) != VK_SUCCESS) {
        vkDestroyShaderModule(m_device, compModule, nullptr);
        vkDestroyPipelineLayout(m_device, m_sculptPipelineLayout, nullptr);
        m_sculptPipelineLayout = VK_NULL_HANDLE;
        vkDestroyDescriptorSetLayout(m_device, m_sculptDescLayout, nullptr);
        m_sculptDescLayout = VK_NULL_HANDLE;
        vkDestroyDescriptorPool(m_device, m_sculptDescPool, nullptr);
        m_sculptDescPool = VK_NULL_HANDLE;
        return false;
    }

    vkDestroyShaderModule(m_device, compModule, nullptr);
    return true;
}

// hair_expand.comp: 3 storage buffers (guide[in], segment[out], aabb[out]) + a 128-byte
// push-constant block (HairExpandPush). Mirrors createSculptPipeline exactly, only the
// binding count and push size differ.
bool VulkanDevice::createHairExpandPipeline(const std::vector<uint32_t>& computeSPV) {
    if (computeSPV.empty()) return false;

    destroyHairExpandPipeline();

    const uint32_t kMaxSets = 8;   // one groom = one descriptor set; a few grooms at once
    VkDescriptorPoolSize poolSizes[] = { {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kMaxSets * 5} };
    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.poolSizeCount = 1;
    poolInfo.pPoolSizes = poolSizes;
    poolInfo.maxSets = kMaxSets;
    if (vkCreateDescriptorPool(m_device, &poolInfo, nullptr, &m_hairExpandDescPool) != VK_SUCCESS) return false;

    std::vector<VkDescriptorSetLayoutBinding> bindings(5);
    for (int i = 0; i < 5; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = (uint32_t)bindings.size();
    layoutInfo.pBindings = bindings.data();
    if (vkCreateDescriptorSetLayout(m_device, &layoutInfo, nullptr, &m_hairExpandDescLayout) != VK_SUCCESS) {
        destroyHairExpandPipeline(); return false;
    }

    VkPushConstantRange pc{};
    pc.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pc.offset = 0;
    pc.size = 128;   // HairExpandPush is 116 bytes; round up
    VkPipelineLayoutCreateInfo plInfo{};
    plInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plInfo.setLayoutCount = 1;
    plInfo.pSetLayouts = &m_hairExpandDescLayout;
    plInfo.pushConstantRangeCount = 1;
    plInfo.pPushConstantRanges = &pc;
    if (vkCreatePipelineLayout(m_device, &plInfo, nullptr, &m_hairExpandPipelineLayout) != VK_SUCCESS) {
        destroyHairExpandPipeline(); return false;
    }

    VkShaderModuleCreateInfo smInfo{};
    smInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smInfo.codeSize = computeSPV.size() * sizeof(uint32_t);
    smInfo.pCode = computeSPV.data();
    VkShaderModule compModule = VK_NULL_HANDLE;
    if (vkCreateShaderModule(m_device, &smInfo, nullptr, &compModule) != VK_SUCCESS) {
        destroyHairExpandPipeline(); return false;
    }

    VkComputePipelineCreateInfo cpInfo{};
    cpInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpInfo.layout = m_hairExpandPipelineLayout;
    cpInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpInfo.stage.module = compModule;
    cpInfo.stage.pName = "main";
    if (vkCreateComputePipelines(m_device, VK_NULL_HANDLE, 1, &cpInfo, nullptr, &m_hairExpandPipeline) != VK_SUCCESS) {
        vkDestroyShaderModule(m_device, compModule, nullptr);
        destroyHairExpandPipeline(); return false;
    }
    vkDestroyShaderModule(m_device, compModule, nullptr);
    return true;
}

void VulkanDevice::destroyHairExpandPipeline() {
    Hair::RtBindCache::release(*this,m_device);
    if (m_hairExpandPipeline)       { vkDestroyPipeline(m_device, m_hairExpandPipeline, nullptr);            m_hairExpandPipeline = VK_NULL_HANDLE; }
    if (m_hairExpandPipelineLayout) { vkDestroyPipelineLayout(m_device, m_hairExpandPipelineLayout, nullptr); m_hairExpandPipelineLayout = VK_NULL_HANDLE; }
    if (m_hairExpandDescLayout)     { vkDestroyDescriptorSetLayout(m_device, m_hairExpandDescLayout, nullptr); m_hairExpandDescLayout = VK_NULL_HANDLE; }
    if (m_hairExpandDescPool)       { vkDestroyDescriptorPool(m_device, m_hairExpandDescPool, nullptr);        m_hairExpandDescPool = VK_NULL_HANDLE; }
    // The set is freed with the pool; drop the cached handle + buffer pointers so a later
    // recreate re-allocates and rewrites.
    m_hairExpandDescSet = VK_NULL_HANDLE;
    m_hairExpandDescBuffers[0] = m_hairExpandDescBuffers[1] = m_hairExpandDescBuffers[2] = m_hairExpandDescBuffers[3] = VK_NULL_HANDLE;
}

bool VulkanDevice::createInstancePreparePipeline(const std::vector<uint32_t>& spv) {
    if (spv.empty()) return false;
    destroyInstancePreparePipeline();
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4};
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.poolSizeCount = 1; pi.pPoolSizes = &ps; pi.maxSets = 2;
    if (vkCreateDescriptorPool(m_device, &pi, nullptr, &m_instancePrepareDescPool) != VK_SUCCESS) return false;
    VkDescriptorSetLayoutBinding b[2]{};
    for (uint32_t i=0;i<2;++i) { b[i].binding=i; b[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; b[i].descriptorCount=1; b[i].stageFlags=VK_SHADER_STAGE_COMPUTE_BIT; }
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    li.bindingCount=2; li.pBindings=b;
    if (vkCreateDescriptorSetLayout(m_device,&li,nullptr,&m_instancePrepareDescLayout)!=VK_SUCCESS) { destroyInstancePreparePipeline(); return false; }
    VkPushConstantRange pc{VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(uint32_t)};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount=1; pli.pSetLayouts=&m_instancePrepareDescLayout; pli.pushConstantRangeCount=1; pli.pPushConstantRanges=&pc;
    if (vkCreatePipelineLayout(m_device,&pli,nullptr,&m_instancePreparePipelineLayout)!=VK_SUCCESS) { destroyInstancePreparePipeline(); return false; }
    VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; si.codeSize=spv.size()*4; si.pCode=spv.data();
    VkShaderModule sm=VK_NULL_HANDLE;
    if (vkCreateShaderModule(m_device,&si,nullptr,&sm)!=VK_SUCCESS) { destroyInstancePreparePipeline(); return false; }
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO}; ci.layout=m_instancePreparePipelineLayout;
    ci.stage={VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}; ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT; ci.stage.module=sm; ci.stage.pName="main";
    VkResult result=vkCreateComputePipelines(m_device,VK_NULL_HANDLE,1,&ci,nullptr,&m_instancePreparePipeline);
    vkDestroyShaderModule(m_device,sm,nullptr);
    if (result!=VK_SUCCESS) { destroyInstancePreparePipeline(); return false; }
    return true;
}

void VulkanDevice::destroyInstancePreparePipeline() {
    if (m_instancePreparePipeline) vkDestroyPipeline(m_device,m_instancePreparePipeline,nullptr);
    if (m_instancePreparePipelineLayout) vkDestroyPipelineLayout(m_device,m_instancePreparePipelineLayout,nullptr);
    if (m_instancePrepareDescLayout) vkDestroyDescriptorSetLayout(m_device,m_instancePrepareDescLayout,nullptr);
    if (m_instancePrepareDescPool) vkDestroyDescriptorPool(m_device,m_instancePrepareDescPool,nullptr);
    m_instancePreparePipeline=VK_NULL_HANDLE; m_instancePreparePipelineLayout=VK_NULL_HANDLE;
    m_instancePrepareDescLayout=VK_NULL_HANDLE; m_instancePrepareDescPool=VK_NULL_HANDLE;
    for (uint32_t i=0;i<2;++i) { m_instancePrepareDescSets[i]=VK_NULL_HANDLE; m_instancePrepareBoundSources[i]=VK_NULL_HANDLE; }
    m_instancePrepareBoundOutputs[0]=m_instancePrepareBoundOutputs[1]=VK_NULL_HANDLE;
}

bool VulkanDevice::createTonemapPipeline(const std::vector<uint32_t>& computeSPV) {
    if (computeSPV.empty()) return false;

    releaseFaunaOverlay();
    if (m_tonemapPipeline)       { vkDestroyPipeline(m_device, m_tonemapPipeline, nullptr); m_tonemapPipeline = VK_NULL_HANDLE; }
    if (m_tonemapPipelineLayout) { vkDestroyPipelineLayout(m_device, m_tonemapPipelineLayout, nullptr); m_tonemapPipelineLayout = VK_NULL_HANDLE; }
    if (m_tonemapDescLayout)     { vkDestroyDescriptorSetLayout(m_device, m_tonemapDescLayout, nullptr); m_tonemapDescLayout = VK_NULL_HANDLE; }
    if (m_tonemapDescPool)       { vkDestroyDescriptorPool(m_device, m_tonemapDescPool, nullptr); m_tonemapDescPool = VK_NULL_HANDLE; }
    m_tonemapDescSet = VK_NULL_HANDLE;

    // Pool sized for a single persistent set. Aşama 2 binds the same set from both
    // frame slots — images don't change frame-to-frame, only on resize (at which point
    // fences are drained before updateTonemapDescriptors rewrites it).
    const uint32_t kMaxSets = 1;
    VkDescriptorPoolSize poolSizes[] = { {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kMaxSets * 6} };
    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.poolSizeCount = 1;
    poolInfo.pPoolSizes = poolSizes;
    poolInfo.maxSets = kMaxSets;
    if (vkCreateDescriptorPool(m_device, &poolInfo, nullptr, &m_tonemapDescPool) != VK_SUCCESS) return false;

    // Layout: 0 = HDR input, 1 = LDR output, 2-5 = Debug Visualizer AOVs
    // (albedo / normal / position / path-stats), all storage images.
    VkDescriptorSetLayoutBinding bindings[6]{};
    for (uint32_t i = 0; i < 6; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }

    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = 6;
    layoutInfo.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(m_device, &layoutInfo, nullptr, &m_tonemapDescLayout) != VK_SUCCESS) {
        vkDestroyDescriptorPool(m_device, m_tonemapDescPool, nullptr);
        m_tonemapDescPool = VK_NULL_HANDLE;
        return false;
    }

    VkPushConstantRange pc{};
    pc.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pc.offset = 0;
    // ★★ Bu sayi tonemap.comp'taki Push blogunun boyutuyla AYNI olmak zorunda
    //   ve o blok BURADA degil orada tanimli -- yani boyut IKI yerde yasiyor.
    //   40 -> 68: 7 post alani eklendi (exposure/gamma/saturation/temperature/
    //   vignetteStrength + toneMapping + vignetteEnabled). Burasi 40'ta
    //   kalsaydi shader post alanlarini HIC okumazdi ve belirti sifir olurdu.
    pc.size = 72; // w,h,view + exposure,heat,bounce,overlay + camXYZ + 8 post

    VkPipelineLayoutCreateInfo plInfo{};
    plInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plInfo.setLayoutCount = 1;
    if (!ensureLensWeatherLayout()) return false;
    const VkDescriptorSetLayout postLayouts[] = {m_tonemapDescLayout, lensWeatherLayout()};
    plInfo.setLayoutCount = 2;
    plInfo.pSetLayouts = postLayouts;
    plInfo.pushConstantRangeCount = 1;
    plInfo.pPushConstantRanges = &pc;
    if (vkCreatePipelineLayout(m_device, &plInfo, nullptr, &m_tonemapPipelineLayout) != VK_SUCCESS) {
        vkDestroyDescriptorSetLayout(m_device, m_tonemapDescLayout, nullptr); m_tonemapDescLayout = VK_NULL_HANDLE;
        vkDestroyDescriptorPool(m_device, m_tonemapDescPool, nullptr); m_tonemapDescPool = VK_NULL_HANDLE;
        return false;
    }

    VkShaderModuleCreateInfo smInfo{};
    smInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smInfo.codeSize = computeSPV.size() * sizeof(uint32_t);
    smInfo.pCode = computeSPV.data();
    VkShaderModule compModule;
    if (vkCreateShaderModule(m_device, &smInfo, nullptr, &compModule) != VK_SUCCESS) {
        vkDestroyPipelineLayout(m_device, m_tonemapPipelineLayout, nullptr); m_tonemapPipelineLayout = VK_NULL_HANDLE;
        vkDestroyDescriptorSetLayout(m_device, m_tonemapDescLayout, nullptr); m_tonemapDescLayout = VK_NULL_HANDLE;
        vkDestroyDescriptorPool(m_device, m_tonemapDescPool, nullptr); m_tonemapDescPool = VK_NULL_HANDLE;
        return false;
    }

    VkComputePipelineCreateInfo cpInfo{};
    cpInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpInfo.layout = m_tonemapPipelineLayout;
    cpInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpInfo.stage.module = compModule;
    cpInfo.stage.pName = "main";

    if (vkCreateComputePipelines(m_device, VK_NULL_HANDLE, 1, &cpInfo, nullptr, &m_tonemapPipeline) != VK_SUCCESS) {
        vkDestroyShaderModule(m_device, compModule, nullptr);
        vkDestroyPipelineLayout(m_device, m_tonemapPipelineLayout, nullptr); m_tonemapPipelineLayout = VK_NULL_HANDLE;
        vkDestroyDescriptorSetLayout(m_device, m_tonemapDescLayout, nullptr); m_tonemapDescLayout = VK_NULL_HANDLE;
        vkDestroyDescriptorPool(m_device, m_tonemapDescPool, nullptr); m_tonemapDescPool = VK_NULL_HANDLE;
        return false;
    }

    vkDestroyShaderModule(m_device, compModule, nullptr);

    // Pre-allocate the persistent descriptor set. Image views aren't known yet;
    // updateTonemapDescriptors() will populate them once the adapter has its targets.
    {
        VkDescriptorSetAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        allocInfo.descriptorPool = m_tonemapDescPool;
        allocInfo.descriptorSetCount = 1;
        allocInfo.pSetLayouts = &m_tonemapDescLayout;
        if (vkAllocateDescriptorSets(m_device, &allocInfo, &m_tonemapDescSet) != VK_SUCCESS) {
            VK_ERROR() << "[VulkanDevice] Failed to allocate persistent tonemap descriptor set." << std::endl;
            // Tear down the pipeline objects so hasTonemapPipeline() reports false.
            vkDestroyPipeline(m_device, m_tonemapPipeline, nullptr); m_tonemapPipeline = VK_NULL_HANDLE;
            vkDestroyPipelineLayout(m_device, m_tonemapPipelineLayout, nullptr); m_tonemapPipelineLayout = VK_NULL_HANDLE;
            vkDestroyDescriptorSetLayout(m_device, m_tonemapDescLayout, nullptr); m_tonemapDescLayout = VK_NULL_HANDLE;
            vkDestroyDescriptorPool(m_device, m_tonemapDescPool, nullptr); m_tonemapDescPool = VK_NULL_HANDLE;
            return false;
        }
    }
    return true;
}

bool VulkanDevice::updateTonemapDescriptors(const VulkanRT::ImageHandle& hdrImage, const VulkanRT::ImageHandle& ldrImage,
                                            const VulkanRT::ImageHandle* aovAlbedo,
                                            const VulkanRT::ImageHandle* aovNormal,
                                            const VulkanRT::ImageHandle* aovPosition,
                                            const VulkanRT::ImageHandle* aovStats) {
    acousticSurfacePosition = aovPosition ? aovPosition->view : VK_NULL_HANDLE;
    acousticSurfaceNormal = aovNormal ? aovNormal->view : VK_NULL_HANDLE;
    if (m_tonemapDescSet == VK_NULL_HANDLE) return false;
    if (!hdrImage.view || !ldrImage.view) return false;

    // 6 bindings: 0=HDR in, 1=LDR out, 2=albedo AOV, 3=normal AOV,
    // 4=position AOV, 5=path-stats AOV. AOVs fall back to the HDR view so
    // every layout binding is always valid (they're only read in debug views).
    VkDescriptorImageInfo infos[6]{};
    infos[0].imageView = hdrImage.view;
    infos[1].imageView = ldrImage.view;
    infos[2].imageView = (aovAlbedo   && aovAlbedo->view)   ? aovAlbedo->view   : hdrImage.view;
    infos[3].imageView = (aovNormal   && aovNormal->view)   ? aovNormal->view   : hdrImage.view;
    infos[4].imageView = (aovPosition && aovPosition->view) ? aovPosition->view : hdrImage.view;
    infos[5].imageView = (aovStats    && aovStats->view)    ? aovStats->view    : hdrImage.view;

    VkWriteDescriptorSet writes[6]{};
    for (uint32_t i = 0; i < 6; ++i) {
        infos[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = m_tonemapDescSet;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[i].pImageInfo = &infos[i];
    }
    vkUpdateDescriptorSets(m_device, 6, writes, 0, nullptr);
    return true;
}

bool VulkanDevice::createStylizePipeline(const std::vector<uint32_t>& computeSPV) {
    if (computeSPV.empty()) return false;

    if (m_stylizePipeline)       { vkDestroyPipeline(m_device, m_stylizePipeline, nullptr); m_stylizePipeline = VK_NULL_HANDLE; }
    if (m_stylizePipelineLayout) { vkDestroyPipelineLayout(m_device, m_stylizePipelineLayout, nullptr); m_stylizePipelineLayout = VK_NULL_HANDLE; }
    if (m_stylizeDescLayout)     { vkDestroyDescriptorSetLayout(m_device, m_stylizeDescLayout, nullptr); m_stylizeDescLayout = VK_NULL_HANDLE; }
    if (m_stylizeDescPool)       { vkDestroyDescriptorPool(m_device, m_stylizeDescPool, nullptr); m_stylizeDescPool = VK_NULL_HANDLE; }
    m_stylizeDescSet = VK_NULL_HANDLE;

    // Pool: one persistent set with 2 storage buffers (color + params) and 3 storage images (AOVs).
    const uint32_t kMaxSets = 1;
    VkDescriptorPoolSize poolSizes[] = {
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kMaxSets * 2 },
        { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  kMaxSets * 3 },
    };
    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.poolSizeCount = 2;
    poolInfo.pPoolSizes = poolSizes;
    poolInfo.maxSets = kMaxSets;
    if (vkCreateDescriptorPool(m_device, &poolInfo, nullptr, &m_stylizeDescPool) != VK_SUCCESS) return false;

    // Layout: 0=color SSBO, 1=position img, 2=albedo img, 3=normal img, 4=params SSBO.
    VkDescriptorSetLayoutBinding bindings[5]{};
    auto setBinding = [](VkDescriptorSetLayoutBinding& b, uint32_t idx, VkDescriptorType type) {
        b.binding = idx; b.descriptorType = type; b.descriptorCount = 1;
        b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    };
    setBinding(bindings[0], 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    setBinding(bindings[1], 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
    setBinding(bindings[2], 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
    setBinding(bindings[3], 3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
    setBinding(bindings[4], 4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);

    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = 5;
    layoutInfo.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(m_device, &layoutInfo, nullptr, &m_stylizeDescLayout) != VK_SUCCESS) {
        vkDestroyDescriptorPool(m_device, m_stylizeDescPool, nullptr); m_stylizeDescPool = VK_NULL_HANDLE;
        return false;
    }

    VkPipelineLayoutCreateInfo plInfo{};
    plInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plInfo.setLayoutCount = 1;
    plInfo.pSetLayouts = &m_stylizeDescLayout;
    if (vkCreatePipelineLayout(m_device, &plInfo, nullptr, &m_stylizePipelineLayout) != VK_SUCCESS) {
        vkDestroyDescriptorSetLayout(m_device, m_stylizeDescLayout, nullptr); m_stylizeDescLayout = VK_NULL_HANDLE;
        vkDestroyDescriptorPool(m_device, m_stylizeDescPool, nullptr); m_stylizeDescPool = VK_NULL_HANDLE;
        return false;
    }

    VkShaderModuleCreateInfo smInfo{};
    smInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smInfo.codeSize = computeSPV.size() * sizeof(uint32_t);
    smInfo.pCode = computeSPV.data();
    VkShaderModule compModule;
    if (vkCreateShaderModule(m_device, &smInfo, nullptr, &compModule) != VK_SUCCESS) {
        vkDestroyPipelineLayout(m_device, m_stylizePipelineLayout, nullptr); m_stylizePipelineLayout = VK_NULL_HANDLE;
        vkDestroyDescriptorSetLayout(m_device, m_stylizeDescLayout, nullptr); m_stylizeDescLayout = VK_NULL_HANDLE;
        vkDestroyDescriptorPool(m_device, m_stylizeDescPool, nullptr); m_stylizeDescPool = VK_NULL_HANDLE;
        return false;
    }

    VkComputePipelineCreateInfo cpInfo{};
    cpInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpInfo.layout = m_stylizePipelineLayout;
    cpInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpInfo.stage.module = compModule;
    cpInfo.stage.pName = "main";
    if (vkCreateComputePipelines(m_device, VK_NULL_HANDLE, 1, &cpInfo, nullptr, &m_stylizePipeline) != VK_SUCCESS) {
        vkDestroyShaderModule(m_device, compModule, nullptr);
        vkDestroyPipelineLayout(m_device, m_stylizePipelineLayout, nullptr); m_stylizePipelineLayout = VK_NULL_HANDLE;
        vkDestroyDescriptorSetLayout(m_device, m_stylizeDescLayout, nullptr); m_stylizeDescLayout = VK_NULL_HANDLE;
        vkDestroyDescriptorPool(m_device, m_stylizeDescPool, nullptr); m_stylizeDescPool = VK_NULL_HANDLE;
        return false;
    }
    vkDestroyShaderModule(m_device, compModule, nullptr);

    VkDescriptorSetAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocInfo.descriptorPool = m_stylizeDescPool;
    allocInfo.descriptorSetCount = 1;
    allocInfo.pSetLayouts = &m_stylizeDescLayout;
    if (vkAllocateDescriptorSets(m_device, &allocInfo, &m_stylizeDescSet) != VK_SUCCESS) {
        vkDestroyPipeline(m_device, m_stylizePipeline, nullptr); m_stylizePipeline = VK_NULL_HANDLE;
        vkDestroyPipelineLayout(m_device, m_stylizePipelineLayout, nullptr); m_stylizePipelineLayout = VK_NULL_HANDLE;
        vkDestroyDescriptorSetLayout(m_device, m_stylizeDescLayout, nullptr); m_stylizeDescLayout = VK_NULL_HANDLE;
        vkDestroyDescriptorPool(m_device, m_stylizeDescPool, nullptr); m_stylizeDescPool = VK_NULL_HANDLE;
        return false;
    }
    return true;
}

bool VulkanDevice::updateStylizeDescriptors(const VulkanRT::BufferHandle& colorBuf,
                                            const VulkanRT::BufferHandle& paramsBuf,
                                            VkImageView posView, VkImageView albView, VkImageView nrmView) {
    if (m_stylizeDescSet == VK_NULL_HANDLE) return false;
    if (!colorBuf.buffer || !paramsBuf.buffer || !posView || !albView || !nrmView) return false;

    VkDescriptorBufferInfo colorInfo{ colorBuf.buffer, 0, VK_WHOLE_SIZE };
    VkDescriptorBufferInfo paramsInfo{ paramsBuf.buffer, 0, VK_WHOLE_SIZE };
    VkDescriptorImageInfo posInfo{}; posInfo.imageView = posView; posInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    VkDescriptorImageInfo albInfo{}; albInfo.imageView = albView; albInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    VkDescriptorImageInfo nrmInfo{}; nrmInfo.imageView = nrmView; nrmInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

    VkWriteDescriptorSet w[5]{};
    for (int i = 0; i < 5; ++i) {
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = m_stylizeDescSet;
        w[i].dstBinding = (uint32_t)i;
        w[i].descriptorCount = 1;
    }
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[0].pBufferInfo = &colorInfo;
    w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;  w[1].pImageInfo  = &posInfo;
    w[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;  w[2].pImageInfo  = &albInfo;
    w[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;  w[3].pImageInfo  = &nrmInfo;
    w[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[4].pBufferInfo = &paramsInfo;
    vkUpdateDescriptorSets(m_device, 5, w, 0, nullptr);
    return true;
}

bool VulkanDevice::dispatchStylizeCompute(uint32_t w, uint32_t h, VkImage posImg, VkImage albImg, VkImage nrmImg) {
    if (m_stylizePipeline == VK_NULL_HANDLE || m_stylizeDescSet == VK_NULL_HANDLE) return false;

    VkCommandBuffer cmd = beginSingleTimeCommands();
    if (cmd == VK_NULL_HANDLE) return false;

    // Make the RT-frame AOV writes available to the compute read. Images stay in
    // GENERAL (they are storage images written by raygen). Coarse but safe.
    VkImageMemoryBarrier barriers[3]{};
    VkImage imgs[3] = { posImg, albImg, nrmImg };
    uint32_t bcount = 0;
    for (int i = 0; i < 3; ++i) {
        if (!imgs[i]) continue;
        VkImageMemoryBarrier& b = barriers[bcount++];
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = imgs[i];
        b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        b.subresourceRange.levelCount = 1;
        b.subresourceRange.layerCount = 1;
        b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    }
    if (bcount > 0) {
        vkCmdPipelineBarrier(cmd,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 0, nullptr, 0, nullptr, bcount, barriers);
    }

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_stylizePipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
        m_stylizePipelineLayout, 0, 1, &m_stylizeDescSet, 0, nullptr);
    const uint32_t gx = (w + 7) / 8;
    const uint32_t gy = (h + 7) / 8;
    vkCmdDispatch(cmd, gx, gy, 1);

    endSingleTimeCommands(cmd);   // submits + waits
    return true;
}

bool VulkanDevice::createAtmosphereLUTPipeline(const std::vector<uint32_t>& computeSPV) {
    if (computeSPV.empty()) return false;

    if (m_atmosphereLutPipeline)       { vkDestroyPipeline(m_device, m_atmosphereLutPipeline, nullptr); m_atmosphereLutPipeline = VK_NULL_HANDLE; }
    if (m_atmosphereLutPipelineLayout) { vkDestroyPipelineLayout(m_device, m_atmosphereLutPipelineLayout, nullptr); m_atmosphereLutPipelineLayout = VK_NULL_HANDLE; }
    if (m_atmosphereLutDescLayout)     { vkDestroyDescriptorSetLayout(m_device, m_atmosphereLutDescLayout, nullptr); m_atmosphereLutDescLayout = VK_NULL_HANDLE; }
    if (m_atmosphereLutDescPool)       { vkDestroyDescriptorPool(m_device, m_atmosphereLutDescPool, nullptr); m_atmosphereLutDescPool = VK_NULL_HANDLE; }
    m_atmosphereLutDescSet = VK_NULL_HANDLE;

    VkDescriptorPoolSize poolSizes[2] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 3},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}
    };
    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.poolSizeCount = 2;
    poolInfo.pPoolSizes = poolSizes;
    poolInfo.maxSets = 1;
    if (vkCreateDescriptorPool(m_device, &poolInfo, nullptr, &m_atmosphereLutDescPool) != VK_SUCCESS) return false;

    VkDescriptorSetLayoutBinding bindings[4]{};
    for (uint32_t i = 0; i < 3; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    bindings[3].binding = 3;
    bindings[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[3].descriptorCount = 1;
    bindings[3].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = 4;
    layoutInfo.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(m_device, &layoutInfo, nullptr, &m_atmosphereLutDescLayout) != VK_SUCCESS) {
        vkDestroyDescriptorPool(m_device, m_atmosphereLutDescPool, nullptr);
        m_atmosphereLutDescPool = VK_NULL_HANDLE;
        return false;
    }

    VkPushConstantRange pc{};
    pc.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pc.offset = 0;
    pc.size = 16; // phase, width, height, pad

    VkPipelineLayoutCreateInfo plInfo{};
    plInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plInfo.setLayoutCount = 1;
    plInfo.pSetLayouts = &m_atmosphereLutDescLayout;
    plInfo.pushConstantRangeCount = 1;
    plInfo.pPushConstantRanges = &pc;
    if (vkCreatePipelineLayout(m_device, &plInfo, nullptr, &m_atmosphereLutPipelineLayout) != VK_SUCCESS) {
        vkDestroyDescriptorSetLayout(m_device, m_atmosphereLutDescLayout, nullptr); m_atmosphereLutDescLayout = VK_NULL_HANDLE;
        vkDestroyDescriptorPool(m_device, m_atmosphereLutDescPool, nullptr); m_atmosphereLutDescPool = VK_NULL_HANDLE;
        return false;
    }

    VkShaderModuleCreateInfo smInfo{};
    smInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smInfo.codeSize = computeSPV.size() * sizeof(uint32_t);
    smInfo.pCode = computeSPV.data();
    VkShaderModule compModule = VK_NULL_HANDLE;
    if (vkCreateShaderModule(m_device, &smInfo, nullptr, &compModule) != VK_SUCCESS) {
        vkDestroyPipelineLayout(m_device, m_atmosphereLutPipelineLayout, nullptr); m_atmosphereLutPipelineLayout = VK_NULL_HANDLE;
        vkDestroyDescriptorSetLayout(m_device, m_atmosphereLutDescLayout, nullptr); m_atmosphereLutDescLayout = VK_NULL_HANDLE;
        vkDestroyDescriptorPool(m_device, m_atmosphereLutDescPool, nullptr); m_atmosphereLutDescPool = VK_NULL_HANDLE;
        return false;
    }

    VkComputePipelineCreateInfo cpInfo{};
    cpInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpInfo.layout = m_atmosphereLutPipelineLayout;
    cpInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpInfo.stage.module = compModule;
    cpInfo.stage.pName = "main";

    if (vkCreateComputePipelines(m_device, VK_NULL_HANDLE, 1, &cpInfo, nullptr, &m_atmosphereLutPipeline) != VK_SUCCESS) {
        vkDestroyShaderModule(m_device, compModule, nullptr);
        vkDestroyPipelineLayout(m_device, m_atmosphereLutPipelineLayout, nullptr); m_atmosphereLutPipelineLayout = VK_NULL_HANDLE;
        vkDestroyDescriptorSetLayout(m_device, m_atmosphereLutDescLayout, nullptr); m_atmosphereLutDescLayout = VK_NULL_HANDLE;
        vkDestroyDescriptorPool(m_device, m_atmosphereLutDescPool, nullptr); m_atmosphereLutDescPool = VK_NULL_HANDLE;
        return false;
    }
    vkDestroyShaderModule(m_device, compModule, nullptr);

    VkDescriptorSetAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocInfo.descriptorPool = m_atmosphereLutDescPool;
    allocInfo.descriptorSetCount = 1;
    allocInfo.pSetLayouts = &m_atmosphereLutDescLayout;
    if (vkAllocateDescriptorSets(m_device, &allocInfo, &m_atmosphereLutDescSet) != VK_SUCCESS) {
        vkDestroyPipeline(m_device, m_atmosphereLutPipeline, nullptr); m_atmosphereLutPipeline = VK_NULL_HANDLE;
        vkDestroyPipelineLayout(m_device, m_atmosphereLutPipelineLayout, nullptr); m_atmosphereLutPipelineLayout = VK_NULL_HANDLE;
        vkDestroyDescriptorSetLayout(m_device, m_atmosphereLutDescLayout, nullptr); m_atmosphereLutDescLayout = VK_NULL_HANDLE;
        vkDestroyDescriptorPool(m_device, m_atmosphereLutDescPool, nullptr); m_atmosphereLutDescPool = VK_NULL_HANDLE;
        return false;
    }
    return true;
}

bool VulkanDevice::updateAtmosphereLUTComputeDescriptors(const ImageHandle* lutImages) {
    if (m_atmosphereLutDescSet == VK_NULL_HANDLE || !lutImages) return false;
    if (!lutImages[0].view || !lutImages[1].view || !lutImages[2].view || !m_atmosphereLutParamsBuffer.buffer) return false;

    VkDescriptorImageInfo imageInfos[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        imageInfos[i].imageView = lutImages[i].view;
        imageInfos[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    }
    VkDescriptorBufferInfo paramInfo{};
    paramInfo.buffer = m_atmosphereLutParamsBuffer.buffer;
    paramInfo.offset = 0;
    paramInfo.range = sizeof(AtmosphereLUTParamsGPU);

    VkWriteDescriptorSet writes[4]{};
    for (uint32_t i = 0; i < 3; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = m_atmosphereLutDescSet;
        writes[i].dstBinding = i;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[i].descriptorCount = 1;
        writes[i].pImageInfo = &imageInfos[i];
    }
    writes[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[3].dstSet = m_atmosphereLutDescSet;
    writes[3].dstBinding = 3;
    writes[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[3].descriptorCount = 1;
    writes[3].pBufferInfo = &paramInfo;
    vkUpdateDescriptorSets(m_device, 4, writes, 0, nullptr);
    return true;
}

bool VulkanDevice::generateAtmosphereLUTGPU(const WorldData& world) {
    if (m_atmosphereLutPipeline == VK_NULL_HANDLE || m_atmosphereLutDescSet == VK_NULL_HANDLE) return false;

    const AtmosphereLUTParamsGPU params = makeAtmosphereLUTParamsGPU(world);
    if (m_atmosphereLutParamsBuffer.size < sizeof(params)) {
        if (m_atmosphereLutParamsBuffer.buffer) destroyBuffer(m_atmosphereLutParamsBuffer);
        BufferCreateInfo ci{};
        ci.size = sizeof(params);
        ci.usage = BufferUsage::STORAGE | BufferUsage::TRANSFER_DST;
        ci.location = MemoryLocation::CPU_TO_GPU;
        m_atmosphereLutParamsBuffer = createBuffer(ci);
    }
    if (!m_atmosphereLutParamsBuffer.buffer) return false;
    uploadBuffer(m_atmosphereLutParamsBuffer, &params, sizeof(params));

    constexpr VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    ImageHandle lutImgs[4]{};
    const bool reuseImages =
        m_lutImagesStorageCapable &&
        m_lutImages[0].image && m_lutImages[0].view && m_lutImages[0].sampler &&
        m_lutImages[1].image && m_lutImages[1].view && m_lutImages[1].sampler &&
        m_lutImages[2].image && m_lutImages[2].view && m_lutImages[2].sampler &&
        m_lutImages[0].width == TRANSMITTANCE_LUT_W &&
        m_lutImages[0].height == TRANSMITTANCE_LUT_H &&
        m_lutImages[1].width == SKYVIEW_LUT_W &&
        m_lutImages[1].height == SKYVIEW_LUT_H &&
        m_lutImages[2].width == MULTI_SCATTER_LUT_RES &&
        m_lutImages[2].height == MULTI_SCATTER_LUT_RES;

    if (reuseImages) {
        for (int i = 0; i < 4; ++i) lutImgs[i] = m_lutImages[i];
    } else {
        // Allocation/descriptor identity changes are rare (first use or device
        // recovery), so only this slow path drains. Slider edits reuse images.
        waitIdle();
        for (int i = 0; i < 4; ++i) {
            if (m_lutImages[i].image) destroyImage(m_lutImages[i]);
            m_lutImages[i] = {};
        }
        lutImgs[0] = createImage2D(TRANSMITTANCE_LUT_W, TRANSMITTANCE_LUT_H, VK_FORMAT_R32G32B32A32_SFLOAT, usage);
        lutImgs[1] = createImage2D(SKYVIEW_LUT_W, SKYVIEW_LUT_H, VK_FORMAT_R32G32B32A32_SFLOAT, usage);
        lutImgs[2] = createImage2D(MULTI_SCATTER_LUT_RES, MULTI_SCATTER_LUT_RES, VK_FORMAT_R32G32B32A32_SFLOAT, usage);
    }
    if (!lutImgs[0].image || !lutImgs[1].image || !lutImgs[2].image) {
        if (!reuseImages) for (auto& img : lutImgs) if (img.image) destroyImage(img);
        return false;
    }

    auto createSampler = [&](ImageHandle& img, bool wrapU) {
        VkSamplerCreateInfo sInfo{};
        sInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sInfo.magFilter = VK_FILTER_LINEAR;
        sInfo.minFilter = VK_FILTER_LINEAR;
        sInfo.addressModeU = wrapU ? VK_SAMPLER_ADDRESS_MODE_REPEAT : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sInfo.anisotropyEnable = VK_FALSE;
        sInfo.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK;
        sInfo.unnormalizedCoordinates = VK_FALSE;
        vkCreateSampler(m_device, &sInfo, nullptr, &img.sampler);
    };
    if (!reuseImages) {
        createSampler(lutImgs[0], false);
        createSampler(lutImgs[1], true);
        createSampler(lutImgs[2], false);
    }

    if (!updateAtmosphereLUTComputeDescriptors(lutImgs)) {
        if (!reuseImages) for (auto& img : lutImgs) if (img.image) destroyImage(img);
        return false;
    }

    VkCommandBuffer cmd = beginSingleTimeCommands();
    if (cmd == VK_NULL_HANDLE) {
        if (!reuseImages) for (auto& img : lutImgs) if (img.image) destroyImage(img);
        return false;
    }

    if (reuseImages) {
        for (int i = 0; i < 3; ++i) {
            VkImageMemoryBarrier writable{};
            writable.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            writable.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            writable.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            writable.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
            writable.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            writable.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            writable.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            writable.image = lutImgs[i].image;
            writable.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                0, nullptr, 0, nullptr, 1, &writable);
        }
    }

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_atmosphereLutPipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_atmosphereLutPipelineLayout, 0, 1, &m_atmosphereLutDescSet, 0, nullptr);

    struct PushConstants { uint32_t phase; uint32_t width; uint32_t height; uint32_t pad; } pc{};
    auto dispatchPhase = [&](uint32_t phase, uint32_t w, uint32_t h) {
        pc.phase = phase;
        pc.width = w;
        pc.height = h;
        vkCmdPushConstants(cmd, m_atmosphereLutPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (w + 7u) / 8u, (h + 7u) / 8u, 1);
    };
    dispatchPhase(0, TRANSMITTANCE_LUT_W, TRANSMITTANCE_LUT_H);

    // SkyView and multi-scatter consume the transmittance image produced by
    // phase 0. Besides making the dependency valid, this removes the former
    // nested 64 x 40 integration that could exceed the Windows GPU watchdog
    // during interactive Physical Sky edits.
    VkImageMemoryBarrier transmittanceReady{};
    transmittanceReady.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    transmittanceReady.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    transmittanceReady.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    transmittanceReady.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    transmittanceReady.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    transmittanceReady.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    transmittanceReady.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    transmittanceReady.image = lutImgs[0].image;
    transmittanceReady.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 0, nullptr, 0, nullptr, 1, &transmittanceReady);

    dispatchPhase(1, SKYVIEW_LUT_W, SKYVIEW_LUT_H);
    dispatchPhase(2, MULTI_SCATTER_LUT_RES, MULTI_SCATTER_LUT_RES);

    for (int i = 0; i < 3; ++i) {
        transitionImageLayout(cmd, lutImgs[i].image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    endSingleTimeCommands(cmd);

    if (!reuseImages) {
        updateAtmosphereLUTs(lutImgs);
        // updateAtmosphereLUTs is also the CPU-upload path's setter, so it
        // clears the flag. Re-arm it here: THESE images carry STORAGE usage.
        m_lutImagesStorageCapable = true;
    }
    return true;
}


// ═══════════════════════════════════════════════════════════════════════════
// Aerial perspective froxel (atmosphere_aerial_froxel.comp)
// ═══════════════════════════════════════════════════════════════════════════
// Atlas: 32 slices x 32x32 cells x 4 blocks -> 1024 x 128 (aerial_froxel.glsl).
namespace {
constexpr uint32_t kAerialFroxelAtlasW = 1024;
constexpr uint32_t kAerialFroxelAtlasH = 128;
constexpr uint32_t kAerialFroxelCells  = 32;
}

void VulkanDevice::destroyAerialFroxel() {
    if (m_aerialFroxelPipeline)       { vkDestroyPipeline(m_device, m_aerialFroxelPipeline, nullptr); m_aerialFroxelPipeline = VK_NULL_HANDLE; }
    if (m_aerialFroxelPipelineLayout) { vkDestroyPipelineLayout(m_device, m_aerialFroxelPipelineLayout, nullptr); m_aerialFroxelPipelineLayout = VK_NULL_HANDLE; }
    if (m_aerialFroxelDescLayout)     { vkDestroyDescriptorSetLayout(m_device, m_aerialFroxelDescLayout, nullptr); m_aerialFroxelDescLayout = VK_NULL_HANDLE; }
    if (m_aerialFroxelDescPool)       { vkDestroyDescriptorPool(m_device, m_aerialFroxelDescPool, nullptr); m_aerialFroxelDescPool = VK_NULL_HANDLE; }
    m_aerialFroxelDescSet = VK_NULL_HANDLE;
    if (m_aerialFroxel.image || m_aerialFroxel.view) destroyImage(m_aerialFroxel);
    m_aerialFroxel = {};
    if (m_aerialFroxelPlaceholderLut.image || m_aerialFroxelPlaceholderLut.view) destroyImage(m_aerialFroxelPlaceholderLut);
    m_aerialFroxelPlaceholderLut = {};
    if (m_aerialFroxelAtmosphereBuffer.buffer) destroyBuffer(m_aerialFroxelAtmosphereBuffer);
    m_aerialFroxelAtmosphereBuffer = {};
    if (m_aerialFroxelParamsBuffer.buffer) destroyBuffer(m_aerialFroxelParamsBuffer);
    m_aerialFroxelParamsBuffer = {};
    m_aerialFroxelPending = false;
    m_aerialFroxelBuilt = false;
}

bool VulkanDevice::createAerialFroxelPipeline(const std::vector<uint32_t>& computeSPV) {
    if (computeSPV.empty()) return false;
    destroyAerialFroxel();

    // 0,1 = transmittance / sky-view LUT (sampled), 2 = atmosphere params,
    // 3 = atlas (storage), 4 = froxel params.
    VkDescriptorSetLayoutBinding bindings[5]{};
    for (uint32_t i = 0; i < 5; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    bindings[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;

    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = 5;
    layoutInfo.pBindings = bindings;
    bool ok = vkCreateDescriptorSetLayout(m_device, &layoutInfo, nullptr, &m_aerialFroxelDescLayout) == VK_SUCCESS;

    if (ok) {
        VkDescriptorPoolSize poolSizes[3] = {
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1}
        };
        VkDescriptorPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        poolInfo.poolSizeCount = 3;
        poolInfo.pPoolSizes = poolSizes;
        poolInfo.maxSets = 1;
        ok = vkCreateDescriptorPool(m_device, &poolInfo, nullptr, &m_aerialFroxelDescPool) == VK_SUCCESS;
    }
    if (ok) {
        VkDescriptorSetAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        allocInfo.descriptorPool = m_aerialFroxelDescPool;
        allocInfo.descriptorSetCount = 1;
        allocInfo.pSetLayouts = &m_aerialFroxelDescLayout;
        ok = vkAllocateDescriptorSets(m_device, &allocInfo, &m_aerialFroxelDescSet) == VK_SUCCESS;
    }
    if (ok) {
        VkPipelineLayoutCreateInfo plInfo{};
        plInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plInfo.setLayoutCount = 1;
        plInfo.pSetLayouts = &m_aerialFroxelDescLayout;
        ok = vkCreatePipelineLayout(m_device, &plInfo, nullptr, &m_aerialFroxelPipelineLayout) == VK_SUCCESS;
    }
    if (ok) {
        VkShaderModuleCreateInfo smInfo{};
        smInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smInfo.codeSize = computeSPV.size() * sizeof(uint32_t);
        smInfo.pCode = computeSPV.data();
        VkShaderModule module = VK_NULL_HANDLE;
        ok = vkCreateShaderModule(m_device, &smInfo, nullptr, &module) == VK_SUCCESS;
        if (ok) {
            VkComputePipelineCreateInfo cpInfo{};
            cpInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            cpInfo.layout = m_aerialFroxelPipelineLayout;
            cpInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            cpInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            cpInfo.stage.module = module;
            cpInfo.stage.pName = "main";
            ok = vkCreateComputePipelines(m_device, VK_NULL_HANDLE, 1, &cpInfo, nullptr,
                                          &m_aerialFroxelPipeline) == VK_SUCCESS;
            vkDestroyShaderModule(m_device, module, nullptr);
        }
    }

    // Resources. createImage2D returns images already in GENERAL.
    auto makeSampler = [&](ImageHandle& img) {
        VkSamplerCreateInfo sInfo{};
        sInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sInfo.magFilter = VK_FILTER_LINEAR;
        sInfo.minFilter = VK_FILTER_LINEAR;
        sInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sInfo.maxLod = 0.0f;
        return vkCreateSampler(m_device, &sInfo, nullptr, &img.sampler) == VK_SUCCESS;
    };
    if (ok) {
        m_aerialFroxel = createImage2D(kAerialFroxelAtlasW, kAerialFroxelAtlasH, VK_FORMAT_R16G16B16A16_SFLOAT,
                                       VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        ok = m_aerialFroxel.image && m_aerialFroxel.view && makeSampler(m_aerialFroxel);
    }
    if (ok) {
        m_aerialFroxelPlaceholderLut = createImage2D(1, 1, VK_FORMAT_R32G32B32A32_SFLOAT,
                                                     VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT);
        ok = m_aerialFroxelPlaceholderLut.image && m_aerialFroxelPlaceholderLut.view &&
             makeSampler(m_aerialFroxelPlaceholderLut);
    }
    auto makeParamBuffer = [&](BufferHandle& buf, uint64_t size) {
        BufferCreateInfo ci{};
        ci.size = size;
        ci.usage = BufferUsage::STORAGE | BufferUsage::TRANSFER_DST;
        ci.location = MemoryLocation::GPU_ONLY;
        buf = createBuffer(ci);
        return buf.buffer != VK_NULL_HANDLE;
    };
    if (ok) ok = makeParamBuffer(m_aerialFroxelAtmosphereBuffer, sizeof(AtmosphereLUTParamsGPU));
    if (ok) ok = makeParamBuffer(m_aerialFroxelParamsBuffer, sizeof(AerialFroxelParamsGPU));

    if (!ok) {
        destroyAerialFroxel();
        return false;
    }

    // Fixed bindings: the two parameter buffers and the atlas never change.
    VkDescriptorBufferInfo atmoInfo{m_aerialFroxelAtmosphereBuffer.buffer, 0, sizeof(AtmosphereLUTParamsGPU)};
    VkDescriptorBufferInfo paramInfo{m_aerialFroxelParamsBuffer.buffer, 0, sizeof(AerialFroxelParamsGPU)};
    VkDescriptorImageInfo atlasInfo{};
    atlasInfo.imageView = m_aerialFroxel.view;
    atlasInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    VkWriteDescriptorSet writes[3]{};
    for (auto& w : writes) {
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = m_aerialFroxelDescSet;
        w.descriptorCount = 1;
    }
    writes[0].dstBinding = 2; writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[0].pBufferInfo = &atmoInfo;
    writes[1].dstBinding = 3; writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;  writes[1].pImageInfo = &atlasInfo;
    writes[2].dstBinding = 4; writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[2].pBufferInfo = &paramInfo;
    vkUpdateDescriptorSets(m_device, 3, writes, 0, nullptr);
    writeAerialFroxelLutDescriptors();

    // The RT set may already exist and be referenced by in-flight frames;
    // this happens once per device, so a full idle is the simple safe choice.
    if (m_rtDescriptorSet != VK_NULL_HANDLE) {
        waitIdle();
        writeRtAtmosphereDescriptors();
    }
    return true;
}

void VulkanDevice::writeAerialFroxelLutDescriptors() {
    if (m_aerialFroxelDescSet == VK_NULL_HANDLE || !m_aerialFroxelPlaceholderLut.view) return;
    VkDescriptorImageInfo infos[2]{};
    VkWriteDescriptorSet writes[2]{};
    for (uint32_t i = 0; i < 2; ++i) {
        const ImageHandle& lut = m_lutImages[i];
        const bool usable = lut.view != VK_NULL_HANDLE && lut.sampler != VK_NULL_HANDLE;
        const ImageHandle& img = usable ? lut : m_aerialFroxelPlaceholderLut;
        infos[i].sampler = img.sampler;
        infos[i].imageView = img.view;
        infos[i].imageLayout = usable ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL;
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = m_aerialFroxelDescSet;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[i].pImageInfo = &infos[i];
    }
    vkUpdateDescriptorSets(m_device, 2, writes, 0, nullptr);
}

void VulkanDevice::scheduleAerialFroxel(const AtmosphereLUTParamsGPU& atmosphere,
                                        const AerialFroxelParamsGPU& froxel) {
    m_aerialFroxelPendingAtmosphere = atmosphere;
    m_aerialFroxelPendingParams = froxel;
    m_aerialFroxelPending = true;
}

void VulkanDevice::recordAerialFroxelPass(VkCommandBuffer cmd) {
    if (!m_aerialFroxelPending || cmd == VK_NULL_HANDLE) return;
    m_aerialFroxelPending = false;
    if (!hasAerialFroxel() || m_aerialFroxelDescSet == VK_NULL_HANDLE) return;

    // WAR: earlier submissions on this queue may still be sampling the atlas
    // (raygen / raster post) or reading the parameter buffers. A pipeline
    // barrier's first scope covers every command submitted before it.
    VkMemoryBarrier before{};
    before.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    before.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    before.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &before, 0, nullptr, 0, nullptr);

    // In-command-buffer parameter upload: a mapped host write could land
    // while the previous frame's dispatch is still reading the buffer.
    vkCmdUpdateBuffer(cmd, m_aerialFroxelAtmosphereBuffer.buffer, 0,
                      sizeof(AtmosphereLUTParamsGPU), &m_aerialFroxelPendingAtmosphere);
    vkCmdUpdateBuffer(cmd, m_aerialFroxelParamsBuffer.buffer, 0,
                      sizeof(AerialFroxelParamsGPU), &m_aerialFroxelPendingParams);

    VkMemoryBarrier uploaded{};
    uploaded.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    uploaded.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    uploaded.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &uploaded, 0, nullptr, 0, nullptr);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_aerialFroxelPipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_aerialFroxelPipelineLayout,
                            0, 1, &m_aerialFroxelDescSet, 0, nullptr);
    const uint32_t groups = (kAerialFroxelCells + 7u) / 8u;
    vkCmdDispatch(cmd, groups, groups, 1);

    // Readers: RT raygen (binding 8) or the raster post compute pass.
    VkMemoryBarrier written{};
    written.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    written.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    written.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0, 1, &written, 0, nullptr, 0, nullptr);

    m_aerialFroxelBuilt = true;
    ++m_aerialFroxelDispatchCount;
}

} // namespace VulkanRT
