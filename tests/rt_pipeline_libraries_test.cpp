// x64 VS developer prompt, repository root, separate throwaway working directory:
// mkdir "%TEMP%\rt_claude_c8"
// powershell -NoProfile -File tests\rt_pipeline\compile_fixtures.ps1 "%TEMP%\rt_claude_c8"
// cl /nologo /std:c++20 /EHsc /W4 /I"%VULKAN_SDK%\Include" /IRayTrophiStudio\source\include tests\rt_pipeline_libraries_test.cpp RayTrophiStudio\source\src\Backend\VulkanRTPipelineLibraries.cpp /Fo"%TEMP%\rt_claude_c8\\" /Fe"%TEMP%\rt_claude_c8\probe.exe" /link /LIBPATH:"%VULKAN_SDK%\Lib" vulkan-1.lib
// cd /d "%TEMP%\rt_claude_c8"
// set VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation
// probe.exe --mono  then  probe.exe  then  probe.exe --deferred --aux-raygen
// Expected: matched GPU readback (A, A, B, B) and PASS, no validation errors.
// Run switches separately to isolate --aux-raygen, --deferred, --any-hit, --depth1.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "Backend/VulkanRTPipelineLibraries.h"
#include <cassert>
#include <cstdio>
#include <fstream>
#include "rt_pipeline/TraceProbe.h"

using VulkanRT::RTPipelineLibraries;
using Stage = VkPipelineShaderStageCreateInfo;
using Group = VkRayTracingShaderGroupCreateInfoKHR;
constexpr uint32_t unused = VK_SHADER_UNUSED_KHR;

Group group(VkRayTracingShaderGroupTypeKHR type, uint32_t general, uint32_t closest = unused,
            uint32_t any = unused, uint32_t intersection = unused) {
    Group g{};
    g.sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
    g.type = type;
    g.generalShader = general;
    g.closestHitShader = closest;
    g.anyHitShader = any;
    g.intersectionShader = intersection;
    return g;
}

int main(int argc, char** argv) {
    auto option = [&](const char* key) {
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], key) == 0) {
                return true;
            }
        }
        return false;
    };
    const bool mono = option("--mono");
    const bool deferred = option("--deferred");
    const bool deferredLink = option("--deferred-link"); // reproduces the driver crash
    const bool aux = option("--aux-raygen");
    const bool anyHit = option("--any-hit");
    const uint32_t depth = option("--depth1") ? 1u : 2u;
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo instanceInfo{};
    instanceInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instanceInfo.pApplicationInfo = &app;
    VkInstance instance{};
    assert(vkCreateInstance(&instanceInfo, nullptr, &instance) == VK_SUCCESS);
    uint32_t count = 0;
    assert(vkEnumeratePhysicalDevices(instance, &count, nullptr) == VK_SUCCESS && count);
    std::vector<VkPhysicalDevice> devices(count);
    assert(vkEnumeratePhysicalDevices(instance, &count, devices.data()) == VK_SUCCESS);
    const char* extensions[] = {VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
                                VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
                                VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
                                VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME};
    VkDevice device{};
    VkPhysicalDevice selected{};
    uint32_t family = 0;
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceRayTracingPipelinePropertiesKHR rt{};
    rt.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR;
    for (auto gpu : devices) {
        VkPhysicalDeviceProperties2 info{};
        info.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        info.pNext = &rt;
        vkGetPhysicalDeviceProperties2(gpu, &info);
        props = info.properties;
        if (!rt.shaderGroupHandleSize || props.apiVersion < VK_API_VERSION_1_2) {
            continue;
        }
        uint32_t families = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &families, nullptr);
        std::vector<VkQueueFamilyProperties> queues(families);
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &families, queues.data());
        for (family = 0; family < families; ++family) {
            if (queues[family].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                break;
            }
        }
        if (family == families || rt.maxRayRecursionDepth < depth) {
            continue;
        }
        float priority = 1;
        VkDeviceQueueCreateInfo queue{};
        queue.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        queue.queueFamilyIndex = family;
        queue.queueCount = 1;
        queue.pQueuePriorities = &priority;
        VkPhysicalDeviceBufferDeviceAddressFeatures bda{};
        bda.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
        bda.bufferDeviceAddress = VK_TRUE;
        VkPhysicalDeviceAccelerationStructureFeaturesKHR accel{};
        accel.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
        accel.pNext = &bda;
        accel.accelerationStructure = VK_TRUE;
        VkPhysicalDeviceRayTracingPipelineFeaturesKHR pipeline{};
        pipeline.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR;
        pipeline.pNext = &accel;
        pipeline.rayTracingPipeline = VK_TRUE;
        VkDeviceCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        ci.pNext = &pipeline;
        ci.queueCreateInfoCount = 1;
        ci.pQueueCreateInfos = &queue;
        ci.enabledExtensionCount = 4;
        ci.ppEnabledExtensionNames = extensions;
        if (vkCreateDevice(gpu, &ci, nullptr, &device) == VK_SUCCESS) {
            selected = gpu;
            break;
        }
    }
    if (!device) {
        vkDestroyInstance(instance, nullptr);
        std::puts("SKIP: no RT library device");
        return 77;
    }
    std::puts(props.deviceName);
    const auto create = reinterpret_cast<PFN_vkCreateRayTracingPipelinesKHR>(
        vkGetDeviceProcAddr(device, "vkCreateRayTracingPipelinesKHR"));
    const auto handles = reinterpret_cast<PFN_vkGetRayTracingShaderGroupHandlesKHR>(
        vkGetDeviceProcAddr(device, "vkGetRayTracingShaderGroupHandlesKHR"));
    assert(create && handles);
    VkDescriptorSetLayoutBinding bindings[] = {
        {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr}
    };
    VkDescriptorSetLayoutCreateInfo setInfo{};
    setInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    setInfo.bindingCount = 2;
    setInfo.pBindings = bindings;
    VkDescriptorSetLayout setLayout{};
    assert(vkCreateDescriptorSetLayout(device, &setInfo, nullptr, &setLayout) == VK_SUCCESS);
    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.setLayoutCount = 1;
    layoutInfo.pSetLayouts = &setLayout;
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VkPipelineLayout layout{};
    assert(vkCreatePipelineLayout(device, &layoutInfo, nullptr, &layout) == VK_SUCCESS);
    std::vector<Stage> stages;
    std::vector<uint64_t> hashes;
    auto add = [&](const char* file, VkShaderStageFlagBits bit) {
        std::ifstream in(file, std::ios::binary | std::ios::ate);
        assert(in);
        const auto bytes = static_cast<size_t>(in.tellg());
        std::vector<uint32_t> code(bytes / 4);
        assert(bytes % 4 == 0 && bytes > 0);
        in.seekg(0);
        in.read(reinterpret_cast<char*>(code.data()), static_cast<std::streamsize>(bytes));
        VkShaderModuleCreateInfo module{};
        module.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        module.codeSize = bytes;
        module.pCode = code.data();
        Stage stage{};
        stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stage.stage = bit;
        stage.pName = "main";
        assert(vkCreateShaderModule(device, &module, nullptr, &stage.module) == VK_SUCCESS);
        stages.push_back(stage);
        hashes.push_back(RTPipelineLibraries::digest(code));
    };
    add("a.rgen.spv", VK_SHADER_STAGE_RAYGEN_BIT_KHR);
    add("a.rmiss.spv", VK_SHADER_STAGE_MISS_BIT_KHR);
    add("a.rchit.spv", VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR);
    add("a.rahit.spv", VK_SHADER_STAGE_ANY_HIT_BIT_KHR);
    add("a.rint.spv", VK_SHADER_STAGE_INTERSECTION_BIT_KHR);
    add("a.rchit.spv", VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR);
    add("a.rcall.spv", VK_SHADER_STAGE_CALLABLE_BIT_KHR);
    add("b.rmiss.spv", VK_SHADER_STAGE_MISS_BIT_KHR);
    if (aux) {
        add("b.rgen.spv", VK_SHADER_STAGE_RAYGEN_BIT_KHR);
    }
    const auto general = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
    const auto procedural = VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR;
    Group groups[] = {
        group(general, 0), group(general, 1), group(general, 7),
        group(VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR, unused, 2, 3),
        group(procedural, unused, 5, anyHit ? 3u : unused, 4), group(procedural, unused, 5, 3, 4),
        group(procedural, unused, 2, 3, 4), group(general, 6), group(general, 8)
    };
    VkRayTracingPipelineCreateInfoKHR ci{};
    ci.sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR;
    ci.layout = layout;
    ci.stageCount = static_cast<uint32_t>(stages.size());
    ci.pStages = stages.data();
    ci.groupCount = aux ? 9u : 8u;
    ci.pGroups = groups;
    ci.maxPipelineRayRecursionDepth = depth;
    const auto makeOp = reinterpret_cast<PFN_vkCreateDeferredOperationKHR>(
        vkGetDeviceProcAddr(device, "vkCreateDeferredOperationKHR"));
    const auto joinOp = reinterpret_cast<PFN_vkDeferredOperationJoinKHR>(
        vkGetDeviceProcAddr(device, "vkDeferredOperationJoinKHR"));
    const auto resultOp = reinterpret_cast<PFN_vkGetDeferredOperationResultKHR>(
        vkGetDeviceProcAddr(device, "vkGetDeferredOperationResultKHR"));
    const auto freeOp = reinterpret_cast<PFN_vkDestroyDeferredOperationKHR>(
        vkGetDeviceProcAddr(device, "vkDestroyDeferredOperationKHR"));
    const unsigned buckets = anyHit ? 5u : 6u;
    bool second = false;
    auto run = [&](RTPipelineLibraries& libraries, unsigned expected) {
        RTPipelineLibraries::Result result;
        auto build = [&](auto& part, auto cache, auto& output, const auto& ids) {
            if (!mono) {
                assert(part.pLibraryInterface->maxPipelineRayPayloadSize == 128);
                assert(part.pLibraryInterface->maxPipelineRayHitAttributeSize == 16);
                assert(part.stageCount == ids.size());
            }
            assert(part.maxPipelineRayRecursionDepth == depth);
            VkDeferredOperationKHR op{};
            // The driver returns a broken pipeline when the link is deferred.
            if (deferred && (deferredLink || !part.pLibraryInfo)) {
                assert(makeOp && joinOp && resultOp && freeOp);
                assert(makeOp(device, nullptr, &op) == VK_SUCCESS);
            }
            VkResult r = create(device, op, cache, 1, &part, nullptr, &output);
            if (r == VK_OPERATION_DEFERRED_KHR) {
                while ((r = resultOp(device, op)) == VK_NOT_READY) {
                    const auto joined = joinOp(device, op);
                    assert(joined == VK_SUCCESS || joined == VK_THREAD_IDLE_KHR ||
                           joined == VK_THREAD_DONE_KHR);
                }
            } else if (r == VK_OPERATION_NOT_DEFERRED_KHR) {
                r = VK_SUCCESS;
            }
            if (op) {
                freeOp(device, op, nullptr);
            }
            return r;
        };
        auto timing = [](const auto& name, double seconds) {
            std::printf("%s %.6f\n", name.c_str(), seconds);
        };
        if (mono) {
            assert(build(ci, VK_NULL_HANDLE, result.pipeline, hashes) == VK_SUCCESS);
            for (uint32_t i = 0; i < ci.groupCount; ++i) {
                result.linkedIndex.push_back(i);
            }
        } else {
            auto status = libraries.build(device, props, "./smoke.bin", ci, hashes, build,
                                          timing, result);
            assert(status == VK_SUCCESS && result.compiled == expected);
            assert(result.reused == buckets - expected);
            RTPipelineLibraries::Indices order{0, 1, 2, 3, 5, 6, 4, 7};
            if (aux) {
                order.push_back(8);
            }
            assert(result.linkedIndex == order);
        }
        std::vector<uint8_t> records(ci.groupCount * rt.shaderGroupHandleSize);
        assert(handles(device, result.pipeline, 0, ci.groupCount, records.size(),
                       records.data()) == VK_SUCCESS);
        const auto words = traceProbe(selected, device, family, setLayout, layout,
                                      result.pipeline, result.linkedIndex, records, rt);
        constexpr uint32_t call = 0xc011ab1eu;
        constexpr std::array<uint32_t, 4> a{
            0xa1b2c3d4u, 0x01020304u ^ call, 0x55667788u, 0x90abcdefu ^ call ^ 0xa11ce001u};
        constexpr std::array<uint32_t, 4> b{
            0x55667788u, 0x90abcdefu ^ call, 0xa1b2c3d4u, 0x01020304u ^ call ^ 0xb11ce002u};
        std::printf("GPU %c: %08x %08x %08x %08x\n", second ? 'B' : 'A',
                    words[0], words[1], words[2], words[3]);
        assert(words == (second ? b : a));
        vkDestroyPipeline(device, result.pipeline, nullptr);
        return result.loadedBytes;
    };
    {
        RTPipelineLibraries libraries;
        run(libraries, buckets);
        run(libraries, 0);
        add("b.rgen.spv", VK_SHADER_STAGE_RAYGEN_BIT_KHR);
        assert(hashes.front() != hashes.back());
        std::swap(stages.front(), stages.back());
        hashes.front() = hashes.back();
        hashes.pop_back();
        ci.pStages = stages.data();
        second = true;
        run(libraries, 1);
    }
    {
        RTPipelineLibraries fresh;
        const auto loaded = run(fresh, buckets);
        assert(mono || loaded > 0);
    }
    for (const auto& stage : stages) {
        vkDestroyShaderModule(device, stage.module, nullptr);
    }
    vkDestroyPipelineLayout(device, layout, nullptr);
    vkDestroyDescriptorSetLayout(device, setLayout, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);
    std::puts("PASS");
}
