#pragma once

#include <vulkan/vulkan.h>
#include <cstdint>

namespace Backend::TransientVfxRaster {

// Owned by one viewport target. Descriptors stay immutable until its fence drain.
// The queue orders successive uses of the same scratch buffer via the first barrier.
struct VfxBloom {
    VkBuffer buffer{};
    VkDeviceMemory memory{};
    VkDescriptorPool pool{};
    VkDescriptorSetLayout bindings{};
    VkDescriptorSet set{};
    VkPipelineLayout layout{};
    VkPipeline pipeline{};
    VkDeviceSize bytes{};
    bool attempted = false;

    struct Level {
        int32_t width;
        int32_t height;
        int32_t base;
    };

    struct Pass {
        int32_t srcWidth, srcHeight;
        int32_t dstWidth, dstHeight;
        int32_t srcBase, dstBase;
        float gain;
    };
    static_assert(sizeof(Pass) == 28);

    void clear(VkDevice device) {
        vkDestroyPipeline(device, pipeline, nullptr);
        vkDestroyPipelineLayout(device, layout, nullptr);
        vkDestroyDescriptorPool(device, pool, nullptr);
        vkDestroyDescriptorSetLayout(device, bindings, nullptr);
        vkDestroyBuffer(device, buffer, nullptr);
        vkFreeMemory(device, memory, nullptr);
        *this = {};
    }

    static VkDeviceSize levels(VkExtent2D size, Level (&out)[5]) {
        out[0] = {int32_t(size.width), int32_t(size.height), -1};
        int32_t offset = 0;
        for (int i = 1; i <= 4; ++i) {
            out[i] = {(out[i - 1].width + 1) / 2, (out[i - 1].height + 1) / 2, offset};
            offset += out[i].width * out[i].height;
        }
        return VkDeviceSize(offset) * 8;
    }

    bool create(VkDevice device, VkPhysicalDevice physical, VkImageView target,
                VkExtent2D size, VkShaderModule shader) {
        Level chain[5];
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = levels(size, chain);
        info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(physical, &props);
        if (info.size > props.limits.maxStorageBufferRange ||
            vkCreateBuffer(device, &info, nullptr, &buffer) != VK_SUCCESS) {
            return false;
        }
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, buffer, &req);
        VkPhysicalDeviceMemoryProperties types{};
        vkGetPhysicalDeviceMemoryProperties(physical, &types);
        for (uint32_t i = 0; i < types.memoryTypeCount; ++i) {
            if ((req.memoryTypeBits & (1u << i)) &&
                (types.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
                VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                alloc.allocationSize = req.size;
                alloc.memoryTypeIndex = i;
                if (vkAllocateMemory(device, &alloc, nullptr, &memory) == VK_SUCCESS) {
                    break;
                }
            }
        }
        if (!memory || vkBindBufferMemory(device, buffer, memory, 0) != VK_SUCCESS) {
            return false;
        }
        bytes = req.size;
        constexpr auto stage = VK_SHADER_STAGE_COMPUTE_BIT;
        constexpr auto imageType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        constexpr auto bufferType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        VkDescriptorSetLayoutBinding entries[] = {
            {0, imageType, 1, stage, nullptr}, {1, bufferType, 1, stage, nullptr}
        };
        VkDescriptorSetLayoutCreateInfo bi{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        bi.bindingCount = 2;
        bi.pBindings = entries;
        VkDescriptorPoolSize sizes[] = {{imageType, 1}, {bufferType, 1}};
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pi.maxSets = 1;
        pi.poolSizeCount = 2;
        pi.pPoolSizes = sizes;
        if (vkCreateDescriptorSetLayout(device, &bi, nullptr, &bindings) != VK_SUCCESS ||
            vkCreateDescriptorPool(device, &pi, nullptr, &pool) != VK_SUCCESS) {
            return false;
        }
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &bindings;
        if (vkAllocateDescriptorSets(device, &ai, &set) != VK_SUCCESS) {
            return false;
        }
        VkDescriptorImageInfo hdr{VK_NULL_HANDLE, target, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorBufferInfo scratch{buffer, 0, info.size};
        VkWriteDescriptorSet writes[] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 0, 0, 1,
             imageType, &hdr, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 1, 0, 1,
             bufferType, nullptr, &scratch, nullptr}
        };
        vkUpdateDescriptorSets(device, 2, writes, 0, nullptr);
        VkPushConstantRange range{stage, 0, sizeof(Pass)};
        VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        li.setLayoutCount = 1;
        li.pSetLayouts = &bindings;
        li.pushConstantRangeCount = 1;
        li.pPushConstantRanges = &range;
        if (vkCreatePipelineLayout(device, &li, nullptr, &layout) != VK_SUCCESS) {
            return false;
        }
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.layout = layout;
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = stage;
        ci.stage.module = shader;
        ci.stage.pName = "main";
        return vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr,
                                        &pipeline) == VK_SUCCESS;
    }

    void record(VkCommandBuffer cmd, VkExtent2D size, float gain, bool low) const {
        Level chain[5];
        levels(size, chain);
        constexpr auto compute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        constexpr auto all = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        const auto barrier = [&](VkPipelineStageFlags from, VkPipelineStageFlags to) {
            VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
            b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, from, to, 0, 1, &b, 0, nullptr, 0, nullptr);
        };
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1,
                                &set, 0, nullptr);
        const auto dispatch = [&](Level a, Level b, float strength) {
            barrier(a.base < 0 ? all : compute, compute);
            Pass pass{a.width, a.height, b.width, b.height, a.base, b.base, strength};
            vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pass), &pass);
            vkCmdDispatch(cmd, (b.width + 7) / 8, (b.height + 7) / 8, 1);
        };
        const int depth = low ? 2 : 4;
        for (int i = 0; i < depth; ++i) {
            dispatch(chain[i], chain[i + 1], 0.f);
        }
        for (int i = depth; i > 0; --i) {
            dispatch(chain[i], chain[i - 1], gain);
        }
        barrier(compute, all);
    }
};

} // namespace Backend::TransientVfxRaster
