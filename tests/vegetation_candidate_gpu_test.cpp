// Standalone GPU check of the actual terrain shader, without Studio or Player.
#include "GpuFoliageScatter.h"
#include <vulkan/vulkan.hpp>
#include <algorithm>
#include <array>
#include <vector>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace FoliageGPU;

int main(int argc, char** argv) try {
    if (argc != 2) throw std::runtime_error("Expected terrain shader SPIR-V path");
    std::ifstream file(argv[1], std::ios::binary | std::ios::ate);
    const auto size = file.tellg();
    if (size <= 0 || size % 4 != 0) throw std::runtime_error("Invalid shader file");
    std::vector<uint32_t> code(size / 4);
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(code.data()), size)) return 1;

    auto instance = vk::createInstanceUnique({});
    vk::PhysicalDevice gpu;
    uint32_t family = 0;
    for (auto device : instance->enumeratePhysicalDevices()) {
        const auto queues = device.getQueueFamilyProperties();
        for (family = 0; family < queues.size(); ++family) {
            if (queues[family].queueFlags & vk::QueueFlagBits::eCompute) {
                gpu = device;
                break;
            }
        }
        if (gpu) break;
    }
    if (!gpu) throw std::runtime_error("No Vulkan compute device");
    std::cout << gpu.getProperties().deviceName.data() << '\n';
    const float priority = 1;
    vk::DeviceQueueCreateInfo queueInfo({}, family, 1, &priority);
    auto device = gpu.createDeviceUnique({{}, 1, &queueInfo});
    auto queue = device->getQueue(family, 0);

    // Each binding occupies a separate aligned range. A partial workgroup exercises
    // the shader's index guard. The final word after the output is a sentinel.
    constexpr uint32_t count = 65539;
    constexpr uint32_t stride = 4096;
    constexpr uint32_t bytes = 6 * stride + (count + 1) * sizeof(uint32_t);
    vk::UniqueDeviceMemory memory;
    auto buffer = device->createBufferUnique({{}, bytes, vk::BufferUsageFlagBits::eStorageBuffer});
    const auto req = device->getBufferMemoryRequirements(*buffer);
    const auto props = gpu.getMemoryProperties();
    const auto flags = vk::MemoryPropertyFlagBits::eHostVisible |
                       vk::MemoryPropertyFlagBits::eHostCoherent;
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        if ((req.memoryTypeBits & (1u << i)) &&
            (props.memoryTypes[i].propertyFlags & flags) == flags) {
            memory = device->allocateMemoryUnique({req.size, i});
            break;
        }
    }
    if (!memory) throw std::runtime_error("No host-coherent storage memory");
    device->bindBufferMemory(*buffer, *memory, 0);
    auto base = static_cast<char*>(device->mapMemory(*memory, 0, bytes));
    std::memset(base, 0, bytes);
    constexpr auto storage = vk::DescriptorType::eStorageBuffer;
    constexpr auto compute = vk::ShaderStageFlagBits::eCompute;
    std::array<vk::DescriptorSetLayoutBinding, 7> bindings;
    for (uint32_t i = 0; i < bindings.size(); ++i) {
        bindings[i] = vk::DescriptorSetLayoutBinding(i, storage, 1, compute);
    }
    auto layout = device->createDescriptorSetLayoutUnique({{}, bindings});
    vk::DescriptorPoolSize poolSize(storage, 7);
    auto pool = device->createDescriptorPoolUnique({{}, 1, 1, &poolSize});
    auto set = device->allocateDescriptorSets({*pool, 1, &*layout}).front();
    for (uint32_t i = 0; i < bindings.size(); ++i) {
        vk::DescriptorBufferInfo info(*buffer, i * stride, i == 6 ? bytes - 6 * stride : stride);
        vk::WriteDescriptorSet write(set, i, 0, 1, storage, nullptr, &info);
        device->updateDescriptorSets(write, {});
    }
    const vk::PushConstantRange range(compute, 0, 16);
    auto pipeLayout = device->createPipelineLayoutUnique({{}, 1, &*layout, 1, &range});
    auto shader = device->createShaderModuleUnique({{}, code});
    vk::PipelineShaderStageCreateInfo stage({}, compute, *shader, "main");
    auto pipe = device->createComputePipelineUnique({}, {{}, stage, *pipeLayout}).value;
    auto cmdPool = device->createCommandPoolUnique({{}, family});
    auto cmd = device->allocateCommandBuffers({*cmdPool, vk::CommandBufferLevel::ePrimary, 1})[0];
    cmd.begin(vk::CommandBufferBeginInfo{});
    cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *pipe);
    cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *pipeLayout, 0, set, {});
    const uint32_t push[] = {count, 0, 0, 0};
    cmd.pushConstants(*pipeLayout, compute, 0, sizeof(push), push);
    cmd.dispatch((count + 255) / 256, 1, 1);
    vk::MemoryBarrier barrier(vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eHostRead);
    cmd.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                        vk::PipelineStageFlagBits::eHost, {}, barrier, {}, {});
    cmd.end();

    ScatterSettingsGPU s{};
    s.meta[1] = s.meta[3] = count;
    s.terrain[0] = s.terrain[1] = 5;
    s.terrain[3] = AllowFlats | HasDensityMask | HasSplatInclude | HasSplatExclusion;
    s.maskSlots[2] = s.maskSlots[3] = 5;
    s.offsetMask[2] = 0.5f;
    s.heightSlopeEdge[2] = 90;
    s.rotation[2] = s.rotation[3] = s.scale[3] = 1;
    auto decisions = reinterpret_cast<uint32_t*>(base + 6 * stride);
    uint32_t checked = 0;
    for (uint32_t seed : {0u, 42u, 0xffffffffu}) {
        s.meta[2] = seed;
        std::memcpy(base, &s, sizeof(s));
        for (float density : {1.f, 0.375f}) {
            for (bool masked : {false, true}) {
                // Flat grid, binary-exact density, asymmetric nearest-neighbour splats.
                auto splat = reinterpret_cast<float*>(base + 5 * stride);
                for (int i = 0; i < 25; ++i) {
                    reinterpret_cast<float*>(base + 2 * stride)[i] = density;
                    splat[2 * i] = masked ? (i % 4) * 0.25f : 1.f;
                    splat[2 * i + 1] = masked && i % 3 == 1 ? 1.f : 0.f;
                }
                std::fill_n(decisions, count + 1, 0xdeadbeefu);
                vk::SubmitInfo submit(0, nullptr, nullptr, 1, &cmd);
                queue.submit(submit);
                queue.waitIdle();
                if (decisions[count] != 0xdeadbeefu) return 1;
                for (uint32_t id = 0; id < count; ++id) {
                    const float u = candidateRandom01(seed, id, 2);
                    const float v = candidateRandom01(seed, id, 3);
                    const int i = int((1.f - v) * 4) * 5 + int(u * 4);
                    const bool keep = splat[2 * i + 1] < 0.5f &&
                        candidateRandom01(seed, id, 0) <= density * splat[2 * i];
                    if (decisions[id] == 0xdeadbeefu || keep != bool(decisions[id] >> 31)) {
                        std::cerr << "Mismatch seed=" << seed << " id=" << id
                                  << " density=" << density << " masked=" << masked << '\n';
                        return 1;
                    }
                    ++checked;
                }
            }
        }
    }
    device->unmapMemory(*memory);
    std::cout << "PASS terrain CPU/Vulkan: " << checked << " candidate decisions matched\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
