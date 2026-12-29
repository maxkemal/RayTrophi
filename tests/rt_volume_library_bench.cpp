// Headless Vulkan RT library cold-compile timer for real volume .spv binaries.
//
// Build (x64 VS Developer Prompt, repo root):
//   mkdir "%TEMP%\rt_vol_bench"
//   cl /nologo /std:c++20 /EHsc /W4 /I"%VULKAN_SDK%\Include" ^
//       tests\rt_volume_library_bench.cpp ^
//       /Fo"%TEMP%\rt_vol_bench\\" /Fe"%TEMP%\rt_vol_bench\vol_bench.exe" ^
//       /link /LIBPATH:"%VULKAN_SDK%\Lib" vulkan-1.lib
//
// Start a fresh process per measurement. See docs/dev/VOL_1.md for cache controls.
//   "%TEMP%\rt_vol_bench\vol_bench.exe" RayTrophiStudio\source\shaders\volume_closesthit.spv
//   "%TEMP%\rt_vol_bench\vol_bench.exe" RayTrophiStudio\source\shaders\volume_closesthit_vol1.spv
// Expected: OK ... library_s=... (module I/O, setup and destruction excluded).

#include <algorithm>
#include <filesystem>
#include <vulkan/vulkan.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

std::vector<uint32_t> loadSpv(const char* path, size_t& outBytes) {
    outBytes = 0;
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::fprintf(stderr, "ERROR: cannot open %s\n", path);
        return {};
    }
    const std::streamsize bytes = f.tellg();
    if (bytes < 20 || (bytes % 4) != 0) {
        std::fprintf(stderr, "ERROR: invalid SPV size (%lld) in %s\n",
                     static_cast<long long>(bytes), path);
        return {};
    }
    outBytes = static_cast<size_t>(bytes);
    std::vector<uint32_t> words(outBytes / 4);
    f.seekg(0);
    if (!f.read(reinterpret_cast<char*>(words.data()), bytes)) {
        std::fprintf(stderr, "ERROR: read failed for %s\n", path);
        return {};
    }
    if (words[0] != 0x07230203u) {
        std::fprintf(stderr, "ERROR: bad SPIR-V header in %s\n", path);
        return {};
    }
    return words;
}

bool createRtDescriptorLayout(VkDevice device, VkDescriptorSetLayout& outLayout) {
    // Set 0 subset statically used by the two volume entry points. Preserve
    // the real array sizes. Binding 6 is fixed-size even for runtime arrays.
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    auto add = [&](uint32_t slot, VkDescriptorType type, uint32_t count = 1) {
        VkShaderStageFlags flags = VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;
        if (slot == 9) flags |= VK_SHADER_STAGE_INTERSECTION_BIT_KHR;
        bindings.push_back({slot, type, count, flags, nullptr});
    };
    add(1, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR);
    for (uint32_t slot : {2u, 3u, 7u, 9u, 23u, 24u, 29u, 34u}) {
        add(slot, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    }
    add(6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2048);
    add(8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4);
    for (uint32_t slot : {30u, 31u, 32u, 33u, 35u, 36u, 37u}) {
        add(slot, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    }
    VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    ci.bindingCount = static_cast<uint32_t>(bindings.size());
    ci.pBindings = bindings.data();
    return vkCreateDescriptorSetLayout(device, &ci, nullptr, &outLayout) == VK_SUCCESS;
}

} // namespace

int main(int argc, char** argv) {
    std::vector<const char*> spvPaths;
    const char* rintPath = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--rint") == 0 && i + 1 < argc) {
            rintPath = argv[++i];
        } else {
            spvPaths.push_back(argv[i]);
        }
    }
    if (spvPaths.size() != 1) {
        std::fprintf(stderr, "Usage: vol_bench [--rint intersection.spv] <rchit.spv>\n");
        return 2;
    }
    const auto sibling = (std::filesystem::path(spvPaths.front()).parent_path() /
                          "volume_intersection.spv").string();
    if (!rintPath) rintPath = sibling.c_str();
    size_t rintBytes = 0;
    const auto rintWords = loadSpv(rintPath, rintBytes);
    if (rintWords.empty()) return 1;
    std::setvbuf(stdout, nullptr, _IONBF, 0);
#ifdef _WIN32
    // Best effort only. Driver-global caches can survive a process restart.
    _putenv_s("__GL_SHADER_DISK_CACHE", "0");
#endif

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance instance = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) {
        std::fprintf(stderr, "ERROR: vkCreateInstance failed\n");
        return 1;
    }

    uint32_t gpuCount = 0;
    vkEnumeratePhysicalDevices(instance, &gpuCount, nullptr);
    if (gpuCount == 0) {
        std::fprintf(stderr, "ERROR: no Vulkan devices found\n");
        vkDestroyInstance(instance, nullptr);
        return 1;
    }
    std::vector<VkPhysicalDevice> gpus(gpuCount);
    vkEnumeratePhysicalDevices(instance, &gpuCount, gpus.data());
    VkPhysicalDeviceProperties props{};
    const char* exts[] = {
        VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
        VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
        VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME,
        VK_KHR_RAY_QUERY_EXTENSION_NAME,
        VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
    };

    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.bufferDeviceAddress = VK_TRUE;
    f12.descriptorIndexing = VK_TRUE;
    f12.runtimeDescriptorArray = VK_TRUE;
    VkPhysicalDeviceRayQueryFeaturesKHR rayQuery{};
    rayQuery.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
    rayQuery.rayQuery = VK_TRUE;
    f12.pNext = &rayQuery;
    f12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
    f12.scalarBlockLayout = VK_TRUE;
    VkPhysicalDeviceAccelerationStructureFeaturesKHR fas{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    fas.pNext = &f12;
    fas.accelerationStructure = VK_TRUE;
    VkPhysicalDeviceRayTracingPipelineFeaturesKHR frt{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
    frt.pNext = &fas;
    frt.rayTracingPipeline = VK_TRUE;

    float priority = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    VkPhysicalDeviceFeatures core{};
    core.shaderInt64 = VK_TRUE;
    core.shaderSampledImageArrayDynamicIndexing = VK_TRUE;
    dci.pEnabledFeatures = &core;
    dci.pNext = &frt;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<uint32_t>(sizeof(exts) / sizeof(exts[0]));
    dci.ppEnabledExtensionNames = exts;

    VkDevice device = VK_NULL_HANDLE;
    for (auto gpu : gpus) {
        vkGetPhysicalDeviceProperties(gpu, &props);
        if (props.apiVersion < VK_API_VERSION_1_3 || props.limits.maxPushConstantsSize < 256 ||
            props.limits.maxPerStageDescriptorSamplers < 2059) continue;
        uint32_t extCount = 0;
        vkEnumerateDeviceExtensionProperties(gpu, nullptr, &extCount, nullptr);
        std::vector<VkExtensionProperties> supported(extCount);
        vkEnumerateDeviceExtensionProperties(gpu, nullptr, &extCount, supported.data());
        const auto hasExtension = [&](const char* name) {
            return std::any_of(supported.begin(), supported.end(), [&](const auto& e) {
                return std::strcmp(e.extensionName, name) == 0;
            });
        };
        if (!std::all_of(std::begin(exts), std::end(exts), hasExtension)) continue;
        uint32_t families = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &families, nullptr);
        std::vector<VkQueueFamilyProperties> queues(families);
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &families, queues.data());
        uint32_t family = 0;
        while (family < families && !(queues[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
            ++family;
        }
        if (family == families) continue;
        qci.queueFamilyIndex = family;
        if (vkCreateDevice(gpu, &dci, nullptr, &device) == VK_SUCCESS) break;
        device = VK_NULL_HANDLE;
    }
    if (!device) {
        std::fprintf(stderr, "ERROR: vkCreateDevice failed (missing RT/library extensions?)\n");
        vkDestroyInstance(instance, nullptr);
        return 1;
    }

    auto createRayTracingPipelines =
        reinterpret_cast<PFN_vkCreateRayTracingPipelinesKHR>(
            vkGetDeviceProcAddr(device, "vkCreateRayTracingPipelinesKHR"));
    if (!createRayTracingPipelines) {
        std::fprintf(stderr, "ERROR: vkCreateRayTracingPipelinesKHR unavailable\n");
        vkDestroyDevice(device, nullptr);
        vkDestroyInstance(instance, nullptr);
        return 1;
    }

    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    if (!createRtDescriptorLayout(device, dsl)) {
        std::fprintf(stderr, "ERROR: descriptor layout creation failed\n");
        vkDestroyDevice(device, nullptr);
        vkDestroyInstance(instance, nullptr);
        return 1;
    }

    VkPushConstantRange push{
        VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR |
            VK_SHADER_STAGE_MISS_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR,
        0, 256};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &push;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    if (vkCreatePipelineLayout(device, &plci, nullptr, &layout) != VK_SUCCESS) {
        std::fprintf(stderr, "ERROR: pipeline layout creation failed\n");
        vkDestroyDescriptorSetLayout(device, dsl, nullptr);
        vkDestroyDevice(device, nullptr);
        vkDestroyInstance(instance, nullptr);
        return 1;
    }

    VkShaderModule rintModule = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo intersection{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    intersection.codeSize = rintBytes;
    intersection.pCode = rintWords.data();
    if (vkCreateShaderModule(device, &intersection, nullptr, &rintModule) != VK_SUCCESS) {
        std::fprintf(stderr, "ERROR: vkCreateShaderModule failed for %s\n", rintPath);
        vkDestroyPipelineLayout(device, layout, nullptr);
        vkDestroyDescriptorSetLayout(device, dsl, nullptr);
        vkDestroyDevice(device, nullptr);
        vkDestroyInstance(instance, nullptr);
        return 1;
    }

    std::printf("DEVICE: %s | driver_raw=%u | cache=null | deferred=off | rint=%s\n",
                props.deviceName, props.driverVersion, rintPath);

    int exitCode = 0;
    for (const char* path : spvPaths) {
        size_t bytes = 0;
        const auto words = loadSpv(path, bytes);
        if (words.empty()) {
            exitCode = 1;
            continue;
        }
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = bytes;
        smci.pCode = words.data();
        VkShaderModule mod = VK_NULL_HANDLE;
        if (vkCreateShaderModule(device, &smci, nullptr, &mod) != VK_SUCCESS) {
            std::fprintf(stderr, "ERROR: vkCreateShaderModule failed for %s\n", path);
            exitCode = 1;
            continue;
        }

        std::vector<VkPipelineShaderStageCreateInfo> stages;
        VkPipelineShaderStageCreateInfo chit{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        chit.stage = VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;
        chit.module = mod;
        chit.pName = "main";
        stages.push_back(chit);

        VkRayTracingShaderGroupCreateInfoKHR grp{
            VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR};
        grp.generalShader = VK_SHADER_UNUSED_KHR;
        grp.closestHitShader = 0;
        grp.anyHitShader = VK_SHADER_UNUSED_KHR;
        VkPipelineShaderStageCreateInfo rint{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        rint.stage = VK_SHADER_STAGE_INTERSECTION_BIT_KHR;
        rint.module = rintModule;
        rint.pName = "main";
        stages.push_back(rint);
        grp.type = VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR;
        grp.intersectionShader = 1;

        VkRayTracingPipelineInterfaceCreateInfoKHR iface{
            VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_INTERFACE_CREATE_INFO_KHR};
        iface.maxPipelineRayPayloadSize = 128;
        iface.maxPipelineRayHitAttributeSize = 16;

        VkRayTracingPipelineCreateInfoKHR rci{
            VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR};
        VkPipelineCreationFeedback feedback{};
        VkPipelineCreationFeedbackCreateInfo feedbackInfo{};
        feedbackInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO;
        feedbackInfo.pPipelineCreationFeedback = &feedback;
        rci.pNext = &feedbackInfo;
        rci.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
        rci.stageCount = static_cast<uint32_t>(stages.size());
        rci.pStages = stages.data();
        rci.groupCount = 1;
        rci.pGroups = &grp;
        rci.maxPipelineRayRecursionDepth = 2;
        rci.pLibraryInterface = &iface;
        rci.layout = layout;

        VkPipeline pipeline = VK_NULL_HANDLE;
        const auto t0 = std::chrono::steady_clock::now();
        const VkResult res = createRayTracingPipelines(
            device, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &rci, nullptr, &pipeline);
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();

        if (res != VK_SUCCESS || pipeline == VK_NULL_HANDLE) {
            std::fprintf(stderr, "FAIL: %s | bytes=%zu | vkResult=%d | %.3f s\n",
                         path, bytes, static_cast<int>(res), sec);
            exitCode = 1;
        } else {
            std::printf("OK: %s | bytes=%zu | library_s=%.3f\n", path, bytes, sec);
            std::printf("feedback_flags=0x%x | driver_ns=%llu\n", feedback.flags,
                        static_cast<unsigned long long>(feedback.duration));
            vkDestroyPipeline(device, pipeline, nullptr);
        }
        vkDestroyShaderModule(device, mod, nullptr);
    }

    if (rintModule) {
        vkDestroyShaderModule(device, rintModule, nullptr);
    }
    vkDestroyPipelineLayout(device, layout, nullptr);
    vkDestroyDescriptorSetLayout(device, dsl, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);
    return exitCode;
}
