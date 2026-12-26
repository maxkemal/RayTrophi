// Standalone Vulkan smoke/benchmark for fauna_model_rt.comp.
// It deliberately uses the shader's buffer-reference ABI rather than Studio code.
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kWordsPerVertex = 6;

struct Pose {
    float place[4];
    float rotation[4];
    uint32_t ref[4];
    float blend[4];
};
struct Row {
    Pose now;
    Pose was;
};
struct Push {
    VkDeviceAddress herd, positions, normals, records;
    uint32_t firstCreature, creatureCount, firstVertex, bodyVertices;
    int32_t rings, sides;
};
static_assert(sizeof(Pose) == 64 && sizeof(Row) == 128 && sizeof(Push) == 56);

void check(VkResult result, const char *what) {
    if (result != VK_SUCCESS) {
        throw std::runtime_error(std::string(what) +
                                 " (VkResult=" + std::to_string(static_cast<int>(result)) + ")");
    }
}

uint32_t findMemory(VkPhysicalDevice gpu, uint32_t bits, VkMemoryPropertyFlags wanted) {
    VkPhysicalDeviceMemoryProperties props{};
    vkGetPhysicalDeviceMemoryProperties(gpu, &props);
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) && (props.memoryTypes[i].propertyFlags & wanted) == wanted) {
            return i;
        }
    }
    throw std::runtime_error("No compatible Vulkan memory type");
}

struct Buffer {
    VkDevice device = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void *mapped = nullptr;
    VkDeviceAddress address = 0;

    void destroy() {
        if (mapped)
            vkUnmapMemory(device, memory);
        if (buffer)
            vkDestroyBuffer(device, buffer, nullptr);
        if (memory)
            vkFreeMemory(device, memory, nullptr);
    }
};

Buffer makeBuffer(VkPhysicalDevice gpu, VkDevice device, VkDeviceSize size,
                  VkBufferUsageFlags extra = 0, bool local = false) {
    Buffer out{device, VK_NULL_HANDLE, VK_NULL_HANDLE, size};
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage =
        extra | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    check(vkCreateBuffer(device, &bi, nullptr, &out.buffer), "vkCreateBuffer");
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device, out.buffer, &req);
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.pNext = &flags;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = findMemory(gpu, req.memoryTypeBits,
                                    local ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                                          : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    check(vkAllocateMemory(device, &ai, nullptr, &out.memory), "vkAllocateMemory");
    check(vkBindBufferMemory(device, out.buffer, out.memory, 0), "vkBindBufferMemory");
    if (!local) {
        check(vkMapMemory(device, out.memory, 0, size, 0, &out.mapped), "vkMapMemory");
        std::memset(out.mapped, 0, static_cast<size_t>(size));
    }
    VkBufferDeviceAddressInfo address{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    address.buffer = out.buffer;
    out.address = vkGetBufferDeviceAddress(device, &address);
    if (!out.address)
        throw std::runtime_error("vkGetBufferDeviceAddress returned zero");
    return out;
}

} // namespace

int main(int argc, char **argv) try {
    if (argc != 2 && argc != 3)
        throw std::runtime_error("usage: creature_model_rt_probe.exe fauna_model_rt.spv [fixture directory]");
    const bool bird = argc == 3;
    constexpr unsigned frames[] = {0, 32, 96, 153, 201, 270, 303, 330};
    const uint32_t kCreatures = bird ? 8 : 60;
    const uint32_t kVerticesPerCreature = bird ? 14760 * 3 : 3000;
    const uint32_t kVertices = kCreatures * kVerticesPerCreature;
    std::ifstream fixture;
    std::vector<float> reference;
    if (bird) {
        const auto folder = std::string(argv[2]) + "/";
        fixture.open(folder + "sparrow.bin", std::ios::binary | std::ios::ate);
        std::ifstream exact(folder + "sparrow.ref", std::ios::binary);
        reference.resize(kVertices * 3);
        if (!fixture || !exact.read(reinterpret_cast<char*>(reference.data()),
                                   reference.size() * sizeof(float)))
            throw std::runtime_error("Run build_creature_model_gpu_test.bat first");
    }
    std::ifstream shaderFile(argv[1], std::ios::binary | std::ios::ate);
    if (!shaderFile || shaderFile.tellg() <= 0 || (shaderFile.tellg() % 4) != 0) {
        throw std::runtime_error("invalid fauna_model_rt.spv");
    }
    const size_t shaderBytes = static_cast<size_t>(shaderFile.tellg());
    std::vector<uint32_t> shader(shaderBytes / 4);
    shaderFile.seekg(0);
    shaderFile.read(reinterpret_cast<char *>(shader.data()),
                    static_cast<std::streamsize>(shaderBytes));

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "RayTrophi fauna model RT probe";
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance instance = VK_NULL_HANDLE;
    check(vkCreateInstance(&ici, nullptr, &instance), "vkCreateInstance");

    VkPhysicalDevice gpu = VK_NULL_HANDLE;
    uint32_t family = UINT32_MAX;
    uint32_t deviceCount = 0;
    check(vkEnumeratePhysicalDevices(instance, &deviceCount, nullptr),
          "vkEnumeratePhysicalDevices");
    std::vector<VkPhysicalDevice> devices(deviceCount);
    check(vkEnumeratePhysicalDevices(instance, &deviceCount, devices.data()),
          "vkEnumeratePhysicalDevices");
    for (VkPhysicalDevice candidate : devices) {
        uint32_t count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(candidate, &count, nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(candidate, &count, families.data());
        for (uint32_t i = 0; i < count; ++i) {
            if ((families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && families[i].timestampValidBits) {
                gpu = candidate;
                family = i;
                break;
            }
        }
        if (gpu)
            break;
    }
    if (!gpu)
        throw std::runtime_error("No Vulkan compute queue with timestamps");
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(gpu, &properties);
    std::cout << "GPU: " << properties.deviceName << "\n";

    float priority = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;
    VkPhysicalDeviceVulkan12Features features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    features.bufferDeviceAddress = VK_TRUE;
    features.scalarBlockLayout = VK_TRUE;
    VkPhysicalDeviceFeatures legacyFeatures{};
    vkGetPhysicalDeviceFeatures(gpu, &legacyFeatures);
    VkPhysicalDeviceAccelerationStructureFeaturesKHR asFeatures{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    asFeatures.accelerationStructure = VK_TRUE;
    features.pNext = &asFeatures;
    const char *extensions[] = {VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
                                VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &features;
    dci.enabledExtensionCount = 2;
    dci.ppEnabledExtensionNames = extensions;
    dci.pEnabledFeatures = &legacyFeatures;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    VkDevice device = VK_NULL_HANDLE;
    check(vkCreateDevice(gpu, &dci, nullptr, &device), "vkCreateDevice");
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, family, 0, &queue);

    const uint32_t stream = kVerticesPerCreature * kWordsPerVertex;
    const uint32_t words = 6u + 2u * stream + kVerticesPerCreature;
    const VkDeviceSize tableBytes = bird ? std::streamoff(fixture.tellg()) - 8 : words * 4;
    if (tableBytes < 24 || tableBytes > 128 * 1024 * 1024)
        throw std::runtime_error("Invalid table size");
    Buffer table = makeBuffer(gpu, device, tableBytes);
    Buffer models = makeBuffer(gpu, device, 32u * 80u + kCreatures * sizeof(Row));
    Buffer positions =
        makeBuffer(gpu, device, kVertices * 3u * sizeof(float),
                   VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR);
    Buffer normals =
        makeBuffer(gpu, device, static_cast<VkDeviceSize>(kVertices) * 3u * sizeof(float));
    Buffer records =
        makeBuffer(gpu, device, static_cast<VkDeviceSize>(kVertices) * 2u * 4u * sizeof(float));

    auto *tableWords = static_cast<uint32_t *>(table.mapped);
    if (bird) {
        fixture.seekg(8);
        if (!fixture.read(reinterpret_cast<char*>(tableWords), tableBytes) ||
            tableWords[4] - tableWords[3] != kVerticesPerCreature ||
            (tableWords[2] & 0xc0000000u) != 0xc0000000u)
            throw std::runtime_error("Invalid bird fixture");
    } else {
        tableWords[0] = kVerticesPerCreature;
        tableWords[1] = kVerticesPerCreature * kWordsPerVertex;      // colors, relative to data[]
        tableWords[2] = 0;                                           // poses, relative to data[]
        tableWords[3] = tableWords[4] = tableWords[5] = 2u * stream; // LOD offsets
        auto floatBits = [](float value) {
            uint32_t bits;
            std::memcpy(&bits, &value, sizeof(bits));
            return bits;
        };
        for (uint32_t v = 0; v < kVerticesPerCreature; ++v) {
            const uint32_t p = 6u + v * 6u;
            tableWords[p + 0] = floatBits(static_cast<float>(v) * 0.001f);
            tableWords[p + 1] = floatBits(v % 3 == 1 ? 0.15f : 0.1f);
            tableWords[p + 2] = floatBits(0.2f);
            tableWords[p + 3] = floatBits(0.0f);
            tableWords[p + 4] = floatBits(1.0f);
            tableWords[p + 5] = floatBits(0.0f);
            const uint32_t c = p + stream;
            const uint32_t index = 6u + tableWords[3] + v;
            if (index >= words || c + 5 >= index || p + 5 >= c) {
                throw std::runtime_error("invalid probe buffer offsets");
            }
            tableWords[index] = v;
            tableWords[c + 0] = floatBits(0.2f);
            tableWords[c + 1] = floatBits(0.4f);
            tableWords[c + 2] = floatBits(0.6f);
            tableWords[c + 3] = floatBits(0.48f);
        }
        for (uint32_t i = 0; i < kVerticesPerCreature; ++i) {
            if (tableWords[6u + tableWords[3] + i] >= tableWords[0]) {
                throw std::runtime_error("invalid probe vertex index");
            }
        }
    }
    auto *rowBytes = static_cast<unsigned char *>(models.mapped) + 32u * 80u;
    for (uint32_t i = 0; i < kCreatures; ++i) {
        Row row{};
        row.now.place[0] = static_cast<float>(i);
        row.now.place[1] = 1.0f;
        row.now.place[2] = static_cast<float>(i) * 0.5f;
        row.now.place[3] = 1.0f;
        row.now.rotation[1] = 1.0f;
        row.now.rotation[3] = 0.0f;
        row.now.ref[0] = static_cast<uint32_t>(table.address);
        row.now.ref[1] = static_cast<uint32_t>(table.address >> 32);
        row.now.ref[2] = 0;
        row.now.ref[3] = 0;
        if (bird) {
            row.now.ref[3] = frames[i] | (frames[i] << 16);
            row.now.place[0] = row.now.place[1] = row.now.place[2] = 0;
        }
        row.now.blend[2] = 1.0f;
        row.was = row.now;
        row.was.place[0] -= 0.1f;
        std::memcpy(rowBytes + i * sizeof(Row), &row, sizeof(row));
    }

    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = shaderBytes;
    smi.pCode = shader.data();
    VkShaderModule module = VK_NULL_HANDLE;
    check(vkCreateShaderModule(device, &smi, nullptr, &module), "vkCreateShaderModule");
    VkPushConstantRange pushRange{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push)};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pushRange;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    check(vkCreatePipelineLayout(device, &pli, nullptr, &layout), "vkCreatePipelineLayout");
    VkComputePipelineCreateInfo pci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pci.layout = layout;
    pci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pci.stage.module = module;
    pci.stage.pName = "main";
    VkPipeline pipeline = VK_NULL_HANDLE;
    check(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pci, nullptr, &pipeline),
          "vkCreateComputePipelines");
    VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpi.queryCount = 3;
    VkQueryPool query = VK_NULL_HANDLE;
    check(vkCreateQueryPool(device, &qpi, nullptr, &query), "vkCreateQueryPool");
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = family;
    VkCommandPool commandPool = VK_NULL_HANDLE;
    check(vkCreateCommandPool(device, &cpci, nullptr, &commandPool), "vkCreateCommandPool");
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = commandPool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer command = VK_NULL_HANDLE;
    check(vkAllocateCommandBuffers(device, &cbai, &command), "vkAllocateCommandBuffers");
    const auto getSizes = reinterpret_cast<PFN_vkGetAccelerationStructureBuildSizesKHR>(
        vkGetDeviceProcAddr(device, "vkGetAccelerationStructureBuildSizesKHR"));
    const auto createAS = reinterpret_cast<PFN_vkCreateAccelerationStructureKHR>(
        vkGetDeviceProcAddr(device, "vkCreateAccelerationStructureKHR"));
    const auto destroyAS = reinterpret_cast<PFN_vkDestroyAccelerationStructureKHR>(
        vkGetDeviceProcAddr(device, "vkDestroyAccelerationStructureKHR"));
    const auto buildAS = reinterpret_cast<PFN_vkCmdBuildAccelerationStructuresKHR>(
        vkGetDeviceProcAddr(device, "vkCmdBuildAccelerationStructuresKHR"));
    if (!getSizes || !createAS || !destroyAS || !buildAS)
        throw std::runtime_error("AS API missing");
    VkAccelerationStructureGeometryKHR geometry{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    auto &triangles = geometry.geometry.triangles;
    triangles.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
    triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    triangles.vertexData.deviceAddress = positions.address;
    triangles.vertexStride = 12;
    triangles.maxVertex = kVertices - 1;
    triangles.indexType = VK_INDEX_TYPE_NONE_KHR;
    VkAccelerationStructureBuildGeometryInfoKHR build{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    build.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    build.geometryCount = 1;
    build.pGeometries = &geometry;
    build.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                  VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
    VkAccelerationStructureBuildRangeInfoKHR range{};
    range.primitiveCount = kVertices / 3;
    VkAccelerationStructureBuildSizesInfoKHR sizes{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    getSizes(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &build, &range.primitiveCount,
             &sizes);
    auto storage = makeBuffer(gpu, device, sizes.accelerationStructureSize,
                              VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, true);
    VkAccelerationStructureCreateInfoKHR ci{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
    ci.type = build.type;
    ci.buffer = storage.buffer;
    ci.size = storage.size;
    check(createAS(device, &ci, nullptr, &build.dstAccelerationStructure), "create BLAS");
    VkPhysicalDeviceAccelerationStructurePropertiesKHR props{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
    VkPhysicalDeviceProperties2 properties2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    properties2.pNext = &props;
    vkGetPhysicalDeviceProperties2(gpu, &properties2);
    const VkDeviceSize mask = props.minAccelerationStructureScratchOffsetAlignment - 1;
    auto scratch = makeBuffer(gpu, device, sizes.buildScratchSize + mask, 0, true);
    build.scratchData.deviceAddress = (scratch.address + mask) & ~mask;
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    check(vkBeginCommandBuffer(command, &begin), "vkBeginCommandBuffer");
    vkCmdResetQueryPool(command, query, 0, 3);
    vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query, 0);
    vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    Push constants{models.address,
                   positions.address,
                   normals.address,
                   records.address,
                   0,
                   kCreatures,
                   0,
                   kVerticesPerCreature,
                   0,
                   0};
    vkCmdPushConstants(command, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(constants),
                       &constants);
    vkCmdDispatch(command, (kVertices + 63u) / 64u, 1, 1);
    vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, query, 1);
    VkMemoryBarrier verticesReady{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    verticesReady.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    verticesReady.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, 0, 1,
                         &verticesReady, 0, nullptr, 0, nullptr);
    const auto *ranges = &range;
    buildAS(command, 1, &build, &ranges);
    vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query, 2);
    VkMemoryBarrier readback{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    readback.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    readback.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &readback, 0, nullptr, 0, nullptr);
    check(vkEndCommandBuffer(command), "vkEndCommandBuffer");
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &command;
    std::vector<double> times, dispatch;
    for (int i = 0; i < 35; ++i) {
        check(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE), "vkQueueSubmit");
        check(vkQueueWaitIdle(queue), "vkQueueWaitIdle");
        uint64_t ticks[3]{};
        check(vkGetQueryPoolResults(device, query, 0, 3, sizeof(ticks), ticks, sizeof(uint64_t),
                                    VK_QUERY_RESULT_64_BIT),
              "timestamps");
        if (i >= 5) {
            const double us = properties.limits.timestampPeriod / 1000.0;
            dispatch.push_back((ticks[1] - ticks[0]) * us);
            times.push_back((ticks[2] - ticks[0]) * us);
        }
    }
    std::sort(times.begin(), times.end());
    std::sort(dispatch.begin(), dispatch.end());
    std::vector<float> outPositions(kVertices * 3), outNormals(kVertices * 3),
        outRecords(kVertices * 8);
    std::memcpy(outPositions.data(), positions.mapped, positions.size);
    std::memcpy(outNormals.data(), normals.mapped, normals.size);
    std::memcpy(outRecords.data(), records.mapped, records.size);
    uint32_t failures = 0;
    float peak = 0;
    for (uint32_t i = 0; i < kCreatures; ++i) {
        for (uint32_t v = 0; v < kVerticesPerCreature; ++v) {
            const uint32_t at = i * kVerticesPerCreature + v;
            if (bird) {
                float squared = 0;
                for (unsigned j = 0; j < 3; ++j) {
                    const float d = outPositions[at * 3 + j] - reference[at * 3 + j];
                    squared += d * d;
                }
                if (!std::isfinite(squared) || squared > .00005f * .00005f) ++failures;
                peak = (std::max)(peak, std::sqrt(squared));
                continue;
            }
            const float expectedX = static_cast<float>(i) + static_cast<float>(v) * 0.001f;
            const float expectedZ = static_cast<float>(i) * 0.5f + 0.2f;
            const bool ok =
                std::fabs(outPositions[at * 3 + 0] - expectedX) < 2e-5f &&
                std::fabs(outPositions[at * 3 + 1] - (v % 3 == 1 ? 1.15f : 1.1f)) < 2e-5f &&
                std::fabs(outPositions[at * 3 + 2] - expectedZ) < 2e-5f &&
                std::fabs(outNormals[at * 3 + 0]) < 2e-5f &&
                std::fabs(outNormals[at * 3 + 1] - 1.0f) < 2e-5f &&
                std::fabs(outNormals[at * 3 + 2]) < 2e-5f &&
                std::fabs(outRecords[at * 8 + 0] - 0.2f) < 2e-5f &&
                std::fabs(outRecords[at * 8 + 1] - 0.4f) < 2e-5f &&
                std::fabs(outRecords[at * 8 + 2] - 0.6f) < 2e-5f &&
                std::fabs(outRecords[at * 8 + 3] - 1.48f) < 2e-5f &&
                std::fabs(outRecords[at * 8 + 4] - (expectedX - 0.1f)) < 2e-5f;
            failures += ok ? 0u : 1u;
        }
    }
    if (bird) std::cout << "GPU skin peak_mm=" << peak * 1000 << std::endl;
    std::cout << std::fixed << std::setprecision(3)
              << "fauna_model_rt: " << (failures ? "FAIL" : "PASS") << " checked=" << kVertices
              << " dispatch_us=" << dispatch[15] << " with_BLAS_median_us=" << times[15]
              << " p95_us=" << times[28] << std::endl;
    destroyAS(device, build.dstAccelerationStructure, nullptr);
    scratch.destroy();
    storage.destroy();
    vkDestroyCommandPool(device, commandPool, nullptr);
    vkDestroyQueryPool(device, query, nullptr);
    vkDestroyPipeline(device, pipeline, nullptr);
    vkDestroyPipelineLayout(device, layout, nullptr);
    vkDestroyShaderModule(device, module, nullptr);
    table.destroy();
    models.destroy();
    positions.destroy();
    normals.destroy();
    records.destroy();
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);
    return failures ? 1 : 0;
} catch (const std::exception &error) {
    std::cerr << "creature_model_rt_probe: " << error.what() << '\n';
    return 2;
}
