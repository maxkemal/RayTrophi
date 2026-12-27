#include "Backend/VulkanShapePass.h"
#include <cstring>
#include <fstream>

namespace VulkanRT {
std::shared_ptr<ShapeBinding> bindShapes(const std::shared_ptr<DNA::GeometryDetail>& source,
                                         bool corners) {
    if (!source || source->shapes.empty()) return {};
    auto result = std::make_shared<ShapeBinding>();
    result->source = source;
    result->corners = corners;
    return result;
}

namespace {
bool pipeline(VulkanDevice& device) {
    if (device.m_shapePipeline) return true;
    if (!device.m_skinningPipelineLayout) return false;
    std::ifstream file(device.shapeShaderPath, std::ios::binary | std::ios::ate);
    if (!file) return false;
    const auto bytes = static_cast<std::streamoff>(file.tellg());
    if (bytes <= 0 || bytes > 1024 * 1024 || bytes % 4) return false;
    std::vector<uint32_t> code(static_cast<size_t>(bytes / 4));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(code.data()), bytes)) return false;
    VkShaderModuleCreateInfo moduleInfo{};
    moduleInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    moduleInfo.codeSize = static_cast<size_t>(bytes);
    moduleInfo.pCode = code.data();
    VkShaderModule module{};
    const VkDevice vk = device.getDevice();
    if (vkCreateShaderModule(vk, &moduleInfo, nullptr, &module) != VK_SUCCESS) return false;
    VkComputePipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    info.layout = device.m_skinningPipelineLayout;
    info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.module = module;
    info.stage.pName = "main";
    const auto status = vkCreateComputePipelines(vk, VK_NULL_HANDLE, 1, &info, nullptr,
                                                 &device.m_shapePipeline);
    vkDestroyShaderModule(vk, module, nullptr);
    return status == VK_SUCCESS;
}

void put(uint32_t* dst, const Vec3& v) {
    std::memcpy(dst, &v.x, 4);
    std::memcpy(dst + 1, &v.y, 4);
    std::memcpy(dst + 2, &v.z, 4);
}

bool dispatch(VulkanDevice& device, const std::vector<uint32_t>& words, BufferHandle& p,
              BufferHandle& n, uint32_t count) {
    if (!pipeline(device)) return false;
    VkDescriptorSetAllocateInfo alloc{};
    alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    alloc.descriptorPool = device.m_skinningDescPool;
    alloc.descriptorSetCount = 1;
    alloc.pSetLayouts = &device.m_skinningDescLayout;
    VkDescriptorSet set{};
    const auto vk = device.getDevice();
    if (vkAllocateDescriptorSets(vk, &alloc, &set) != VK_SUCCESS) return false;
    BufferCreateInfo info{};
    info.size = words.size() * sizeof(uint32_t);
    info.location = MemoryLocation::GPU_ONLY;
    info.usage = BufferUsage::STORAGE | BufferUsage::TRANSFER_DST;
    auto input = device.createBuffer(info);
    bool ok = false;
    if (input.buffer) {
        device.uploadBuffer(input, words.data(), info.size);
        VkDescriptorBufferInfo buffers[] = {
            {input.buffer, 0, info.size}, {p.buffer, 0, count * 12ull},
            {n.buffer, 0, count * 12ull}
        };
        VkWriteDescriptorSet writes[3]{};
        for (uint32_t i = 0; i < 3; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = set;
            writes[i].dstBinding = i == 0 ? 0 : i + 4;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].descriptorCount = 1;
            writes[i].pBufferInfo = &buffers[i];
        }
        vkUpdateDescriptorSets(vk, 3, writes, 0, nullptr);
        if (auto cmd = device.beginSingleTimeCommands()) {
            VkMemoryBarrier barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
            barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, device.m_shapePipeline);
            const auto layout = device.m_skinningPipelineLayout;
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout,
                                    0, 1, &set, 0, nullptr);
            constexpr uint32_t chunk = 65535 * 128;
            for (uint32_t first = 0; first < count; first += chunk) {
                const uint32_t params[] = {count, first};
                vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, params);
                vkCmdDispatch(cmd, ((std::min)(chunk, count - first) + 127) / 128, 1, 1);
            }
            barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
            ok = device.endSingleTimeCommands(cmd);
        }
        device.destroyBuffer(input);
    }
    vkFreeDescriptorSets(vk, alloc.descriptorPool, 1, &set);
    return ok;
}
}

void updateShapeBase(VulkanDevice& device, ShapeBinding& binding, BufferHandle& positions,
                     BufferHandle& normals, uint32_t count) {
    auto g = binding.source.lock();
    if (!g || !positions.buffer || !normals.buffer || !count) return;
    const auto signature = DNA::shapeHash(*g, 1469598103934665603ull);
    if (signature == binding.applied) return;
    const size_t size = g->get_vertex_count();
    if (count != (binding.corners ? g->indices.size() : size) ||
        g->get_core_attribute_count(DNA::Attr::P_orig) < size ||
        g->get_core_attribute_count(DNA::Attr::N_orig) < size) return;
    const Vec3* p = g->get_positions_orig();
    const Vec3* n = g->get_normals_orig();
    std::vector<size_t> offsets(size + 1);
    for (const auto& shape : g->shapes) {
        if (shape.weight == 0) continue;
        for (const auto& d : shape.deltas) {
            if (d.vertex < size) offsets[d.vertex + 1] += 7;
        }
    }
    offsets[0] = size_t(count) * 8;
    for (size_t i = 1; i <= size; ++i) offsets[i] += offsets[i - 1];
    const auto index = [&](size_t i) { return binding.corners ? g->indices[i] : i; };
    // 128 MiB is the portable Vulkan storage buffer range.
    bool gpu = offsets.back() <= 32u * 1024u * 1024u;
    if (gpu) {
        std::vector<uint32_t> words(offsets.back());
        for (size_t i = 0; i < count; ++i) {
            const size_t v = index(i);
            if (v >= size) return;
            auto* row = words.data() + 8 * i;
            put(row, p[v]);
            put(row + 3, n[v]);
            row[6] = static_cast<uint32_t>(offsets[v]);
            row[7] = static_cast<uint32_t>(offsets[v + 1]);
        }
        for (const auto& shape : g->shapes) {
            if (shape.weight == 0) continue;
            for (const auto& d : shape.deltas) {
                if (d.vertex >= size) continue;
                auto* row = words.data() + offsets[d.vertex];
                offsets[d.vertex] += 7;
                std::memcpy(row, &shape.weight, 4);
                put(row + 1, d.position);
                put(row + 4, d.normal);
            }
        }
        gpu = dispatch(device, words, positions, normals, count);
    }
    if (!gpu) {
        DNA::ShapeBase base;
        base.evaluate(*g, p, n);
        std::vector<uint32_t> data(size_t(count) * 3);
        for (size_t i = 0; i < count; ++i) {
            if (index(i) >= size) return;
            put(data.data() + i * 3, p[index(i)]);
        }
        device.uploadBuffer(positions, data.data(), data.size() * 4);
        for (size_t i = 0; i < count; ++i) put(data.data() + i * 3, n[index(i)]);
        device.uploadBuffer(normals, data.data(), data.size() * 4);
    }
    binding.applied = signature;
}
}
