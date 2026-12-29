#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <vector>
#include <vulkan/vulkan.h>

// All resources live until the queue is idle. No window or swap chain.
struct ProbeBuffer {
    VkDevice device;
    VkBuffer buffer{};
    VkDeviceMemory memory{};
    VkDeviceAddress address{};
    void* mapped{};

    ProbeBuffer(VkPhysicalDevice gpu, VkDevice dev, VkDeviceSize bytes,
                VkBufferUsageFlags usage, bool host = false) : device(dev) {
        VkBufferCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        ci.size = bytes;
        ci.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        assert(vkCreateBuffer(dev, &ci, nullptr, &buffer) == VK_SUCCESS);
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(dev, buffer, &req);
        VkPhysicalDeviceMemoryProperties mem{};
        vkGetPhysicalDeviceMemoryProperties(gpu, &mem);
        const VkMemoryPropertyFlags flags = host
            ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        uint32_t i = 0;
        for (; i < mem.memoryTypeCount; ++i) {
            if ((req.memoryTypeBits & (1u << i)) &&
                (mem.memoryTypes[i].propertyFlags & flags) == flags) {
                break;
            }
        }
        assert(i < mem.memoryTypeCount);
        VkMemoryAllocateFlagsInfo addressFlag{};
        addressFlag.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        addressFlag.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo allocation{};
        allocation.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocation.pNext = &addressFlag;
        allocation.memoryTypeIndex = i;
        allocation.allocationSize = req.size;
        assert(vkAllocateMemory(dev, &allocation, nullptr, &memory) == VK_SUCCESS);
        assert(vkBindBufferMemory(dev, buffer, memory, 0) == VK_SUCCESS);
        VkBufferDeviceAddressInfo info{};
        info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        info.buffer = buffer;
        address = vkGetBufferDeviceAddress(dev, &info);
        assert(address);
        if (host) {
            assert(vkMapMemory(dev, memory, 0, VK_WHOLE_SIZE, 0, &mapped) == VK_SUCCESS);
        }
    }

    ProbeBuffer(const ProbeBuffer&) = delete;
    ProbeBuffer& operator=(const ProbeBuffer&) = delete;

    ~ProbeBuffer() {
        if (mapped) {
            vkUnmapMemory(device, memory);
        }
        vkDestroyBuffer(device, buffer, nullptr);
        vkFreeMemory(device, memory, nullptr);
    }
};

inline VkDeviceSize probeAlign(VkDeviceSize value, VkDeviceSize alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

inline std::array<uint32_t, 4> traceProbe(
    VkPhysicalDevice gpu, VkDevice device, uint32_t family, VkDescriptorSetLayout setLayout,
    VkPipelineLayout layout, VkPipeline pipeline, const std::vector<uint32_t>& order,
    const std::vector<uint8_t>& handles, const VkPhysicalDeviceRayTracingPipelinePropertiesKHR& rt) {
#define PROBE_ENTRY(name) const auto name = reinterpret_cast<PFN_##name>( \
    vkGetDeviceProcAddr(device, #name)); assert(name)
    PROBE_ENTRY(vkGetAccelerationStructureBuildSizesKHR);
    PROBE_ENTRY(vkCreateAccelerationStructureKHR);
    PROBE_ENTRY(vkDestroyAccelerationStructureKHR);
    PROBE_ENTRY(vkCmdBuildAccelerationStructuresKHR);
    PROBE_ENTRY(vkCmdTraceRaysKHR);
#undef PROBE_ENTRY

    VkPhysicalDeviceAccelerationStructurePropertiesKHR properties{};
    properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR;
    VkPhysicalDeviceProperties2 props{};
    props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props.pNext = &properties;
    vkGetPhysicalDeviceProperties2(gpu, &props);
    const auto alignment = properties.minAccelerationStructureScratchOffsetAlignment;
    ProbeBuffer input(gpu, device, 80,
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR, true);
    std::memset(input.mapped, 0, 80);
    VkAccelerationStructureGeometryKHR geometry{};
    geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    auto& instances = geometry.geometry.instances;
    instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    instances.data.deviceAddress = probeAlign(input.address, 16);
    VkAccelerationStructureBuildGeometryInfoKHR build{};
    build.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    build.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    build.geometryCount = 1;
    build.pGeometries = &geometry;
    VkAccelerationStructureBuildSizesInfoKHR sizes{};
    sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    const uint32_t capacity = 1;
    vkGetAccelerationStructureBuildSizesKHR(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                            &build, &capacity, &sizes);
    ProbeBuffer storage(gpu, device, sizes.accelerationStructureSize,
                        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR);
    ProbeBuffer scratch(gpu, device, sizes.buildScratchSize + alignment,
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    VkAccelerationStructureCreateInfoKHR as{};
    as.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    as.buffer = storage.buffer;
    as.size = sizes.accelerationStructureSize;
    as.type = build.type;
    VkAccelerationStructureKHR tlas{};
    assert(vkCreateAccelerationStructureKHR(device, &as, nullptr, &tlas) == VK_SUCCESS);
    build.dstAccelerationStructure = tlas;
    build.scratchData.deviceAddress = probeAlign(scratch.address, alignment);

    ProbeBuffer output(gpu, device, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
    std::memset(output.mapped, 0, 16);
    VkDescriptorPoolSize counts[] = {{VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
                                     {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}};
    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.maxSets = 1;
    poolInfo.poolSizeCount = 2;
    poolInfo.pPoolSizes = counts;
    VkDescriptorPool pool{};
    assert(vkCreateDescriptorPool(device, &poolInfo, nullptr, &pool) == VK_SUCCESS);
    VkDescriptorSetAllocateInfo sets{};
    sets.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    sets.descriptorPool = pool;
    sets.descriptorSetCount = 1;
    sets.pSetLayouts = &setLayout;
    VkDescriptorSet set{};
    assert(vkAllocateDescriptorSets(device, &sets, &set) == VK_SUCCESS);
    VkWriteDescriptorSetAccelerationStructureKHR accel{};
    accel.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
    accel.accelerationStructureCount = 1;
    accel.pAccelerationStructures = &tlas;
    VkDescriptorBufferInfo dst{output.buffer, 0, 16};
    VkWriteDescriptorSet writes[2]{};
    for (uint32_t i = 0; i < 2; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set;
        writes[i].dstBinding = i;
        writes[i].descriptorType = counts[i].type;
        writes[i].descriptorCount = 1;
    }
    writes[0].pNext = &accel;
    writes[1].pBufferInfo = &dst;
    vkUpdateDescriptorSets(device, 2, writes, 0, nullptr);

    const auto stride = probeAlign(rt.shaderGroupHandleSize,
        (std::max)(rt.shaderGroupBaseAlignment, rt.shaderGroupHandleAlignment));
    assert(stride <= rt.maxShaderGroupStride && order.size() >= 8);
    ProbeBuffer sbt(gpu, device, stride * (order.size() + 1),
                    VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR, true);
    const auto base = probeAlign(sbt.address, rt.shaderGroupBaseAlignment);
    auto* records = static_cast<uint8_t*>(sbt.mapped) + (base - sbt.address);
    for (size_t i = 0; i < order.size(); ++i) {
        assert(order[i] < order.size());
        std::memcpy(records + i * stride, handles.data() + order[i] * rt.shaderGroupHandleSize,
                    rt.shaderGroupHandleSize);
    }
    VkStridedDeviceAddressRegionKHR raygen{base, stride, stride};
    VkStridedDeviceAddressRegionKHR miss{base + stride, stride, 2 * stride};
    VkStridedDeviceAddressRegionKHR hit{base + 3 * stride, stride, 4 * stride};
    VkStridedDeviceAddressRegionKHR callable{base + 7 * stride, stride, stride};

    VkCommandPoolCreateInfo commands{};
    commands.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    commands.queueFamilyIndex = family;
    VkCommandPool commandPool{};
    assert(vkCreateCommandPool(device, &commands, nullptr, &commandPool) == VK_SUCCESS);
    VkCommandBufferAllocateInfo allocate{};
    allocate.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocate.commandPool = commandPool;
    allocate.commandBufferCount = 1;
    VkCommandBuffer cmd{};
    assert(vkAllocateCommandBuffers(device, &allocate, &cmd) == VK_SUCCESS);
    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    assert(vkBeginCommandBuffer(cmd, &begin) == VK_SUCCESS);
    VkAccelerationStructureBuildRangeInfoKHR empty{};
    const auto* range = &empty;
    vkCmdBuildAccelerationStructuresKHR(cmd, 1, &build, &range);
    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    barrier.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, layout,
                            0, 1, &set, 0, nullptr);
    vkCmdTraceRaysKHR(cmd, &raygen, &miss, &hit, &callable, 1, 1, 1);
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
        VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    assert(vkEndCommandBuffer(cmd) == VK_SUCCESS);
    VkQueue queue{};
    vkGetDeviceQueue(device, family, 0, &queue);
    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    std::puts("Submitting vkCmdTraceRaysKHR");
    std::fflush(stdout);
    assert(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS);
    assert(vkQueueWaitIdle(queue) == VK_SUCCESS);
    std::array<uint32_t, 4> result{};
    std::memcpy(result.data(), output.mapped, sizeof(result));
    vkDestroyCommandPool(device, commandPool, nullptr);
    vkDestroyDescriptorPool(device, pool, nullptr);
    vkDestroyAccelerationStructureKHR(device, tlas, nullptr);
    return result;
}
