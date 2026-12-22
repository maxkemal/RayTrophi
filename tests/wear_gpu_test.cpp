// Runs shaders/wear_open_sky.spv on the graphics card outside the engine and compares it with the
// processor. Build and run: scripts\test\build_wear_gpu_test.bat
#include "Wear/WearCore.h"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>

static void must(bool ok, const char* what) {
    if (ok) return;
    std::printf("FAIL %s\n", what);
    std::exit(1);
}
static double since(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); }

struct Gpu {
    VkInstance instance{};
    VkPhysicalDevice card{};
    VkDevice device{};
    VkQueue queue{};
    uint32_t family = 0;
    VkPhysicalDeviceMemoryProperties memory{};

    Gpu() {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ii{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ii.pApplicationInfo = &app;
        must(vkCreateInstance(&ii, nullptr, &instance) == VK_SUCCESS, "instance");
        uint32_t n = 8;
        VkPhysicalDevice cards[8];
        vkEnumeratePhysicalDevices(instance, &n, cards);
        must(n > 0, "a graphics card");
        card = cards[0];
        VkPhysicalDeviceProperties p;
        for (uint32_t i = 0; i < n; ++i) {
            vkGetPhysicalDeviceProperties(cards[i], &p);
            if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { card = cards[i]; break; }
        }
        vkGetPhysicalDeviceProperties(card, &p);
        std::printf("%s\n", p.deviceName);
        VkQueueFamilyProperties families[16];
        n = 16;
        vkGetPhysicalDeviceQueueFamilyProperties(card, &n, families);
        while (family < n && !(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++family;
        const float one = 1;
        VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qi.queueFamilyIndex = family, qi.queueCount = 1, qi.pQueuePriorities = &one;
        VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        di.queueCreateInfoCount = 1, di.pQueueCreateInfos = &qi;
        must(vkCreateDevice(card, &di, nullptr, &device) == VK_SUCCESS, "device");
        vkGetDeviceQueue(device, family, 0, &queue);
        vkGetPhysicalDeviceMemoryProperties(card, &memory);
    }

    struct Buffer { VkBuffer buffer; VkDeviceMemory memory; void* mapped; VkDeviceSize size; };
    Buffer make(VkDeviceSize size, bool host) {
        Buffer b{};
        b.size = size;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = size, bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        must(vkCreateBuffer(device, &bi, nullptr, &b.buffer) == VK_SUCCESS, "buffer");
        VkMemoryRequirements r;
        vkGetBufferMemoryRequirements(device, b.buffer, &r);
        const VkMemoryPropertyFlags want = host ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        uint32_t type = 0;
        while (type < memory.memoryTypeCount && !((r.memoryTypeBits >> type & 1) && (memory.memoryTypes[type].propertyFlags & want) == want)) ++type;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = r.size, ai.memoryTypeIndex = type;
        must(vkAllocateMemory(device, &ai, nullptr, &b.memory) == VK_SUCCESS, "memory");
        vkBindBufferMemory(device, b.buffer, b.memory, 0);
        if (host) vkMapMemory(device, b.memory, 0, size, 0, &b.mapped);
        return b;
    }

    void run(Wear::Rays& rays, const char* spv) {
        std::ifstream file(spv, std::ios::binary);
        std::vector<char> code((std::istreambuf_iterator<char>(file)), {});
        must(!code.empty(), "shader file");
        const auto t0 = std::chrono::steady_clock::now();
        const uint32_t points = uint32_t(rays.count());
        const void* data[3] = {rays.nodes.data(), rays.triangles.data(), rays.points.data()};
        const VkDeviceSize sizes[4] = {rays.nodes.size() * 4, rays.triangles.size() * 4, rays.points.size() * 4, VkDeviceSize(points) * 4};
        Buffer local[4], host[4];
        VkDescriptorSetLayoutBinding slots[4]{};
        for (uint32_t i = 0; i < 4; ++i) {
            local[i] = make(sizes[i], false), host[i] = make(sizes[i], true);
            if (i < 3) std::memcpy(host[i].mapped, data[i], size_t(sizes[i]));
            slots[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        li.bindingCount = 4, li.pBindings = slots;
        VkDescriptorSetLayout setLayout;
        vkCreateDescriptorSetLayout(device, &li, nullptr, &setLayout);
        struct Push { uint32_t first, count; float lift, limit; };
        const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push)};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1, pl.pSetLayouts = &setLayout, pl.pushConstantRangeCount = 1, pl.pPushConstantRanges = &range;
        VkPipelineLayout layout;
        vkCreatePipelineLayout(device, &pl, nullptr, &layout);
        VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        si.codeSize = code.size(), si.pCode = reinterpret_cast<const uint32_t*>(code.data());
        VkShaderModule module;
        must(vkCreateShaderModule(device, &si, nullptr, &module) == VK_SUCCESS, "shader");
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, module, "main", nullptr};
        ci.layout = layout;
        VkPipeline pipeline;
        must(vkCreateComputePipelines(device, {}, 1, &ci, nullptr, &pipeline) == VK_SUCCESS, "pipeline");
        const VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4};
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pi.maxSets = 1, pi.poolSizeCount = 1, pi.pPoolSizes = &ps;
        VkDescriptorPool pool;
        vkCreateDescriptorPool(device, &pi, nullptr, &pool);
        VkDescriptorSetAllocateInfo sa{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        sa.descriptorPool = pool, sa.descriptorSetCount = 1, sa.pSetLayouts = &setLayout;
        VkDescriptorSet set;
        vkAllocateDescriptorSets(device, &sa, &set);
        for (uint32_t i = 0; i < 4; ++i) {
            const VkDescriptorBufferInfo bi{local[i].buffer, 0, VK_WHOLE_SIZE};
            VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.dstSet = set, w.dstBinding = i, w.descriptorCount = 1, w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, w.pBufferInfo = &bi;
            vkUpdateDescriptorSets(device, 1, &w, 0, nullptr);
        }
        VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cp.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, cp.queueFamilyIndex = family;
        VkCommandPool commands;
        vkCreateCommandPool(device, &cp, nullptr, &commands);
        VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ca.commandPool = commands, ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, ca.commandBufferCount = 1;
        VkCommandBuffer cmd;
        vkAllocateCommandBuffers(device, &ca, &cmd);
        const auto submit = [&](auto&& record) {
            VkCommandBufferBeginInfo b{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            vkBeginCommandBuffer(cmd, &b);
            record();
            vkEndCommandBuffer(cmd);
            VkSubmitInfo s{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            s.commandBufferCount = 1, s.pCommandBuffers = &cmd;
            must(vkQueueSubmit(queue, 1, &s, {}) == VK_SUCCESS && vkQueueWaitIdle(queue) == VK_SUCCESS, "submit");
        };
        submit([&] {
            for (int i = 0; i < 3; ++i) {
                const VkBufferCopy c{0, 0, sizes[i]};
                vkCmdCopyBuffer(cmd, host[i].buffer, local[i].buffer, 1, &c);
            }
        });
        const double ready = since(t0);
        double longest = 0, total = 0;
        for (uint32_t first = 0; first < points; first += 1u << 15) { // the pieces the engine uses
            const Push push{first, std::min(1u << 15, points - first), rays.lift, rays.limit};
            const auto t = std::chrono::steady_clock::now();
            submit([&] {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
                vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
                vkCmdDispatch(cmd, (push.count + 63) / 64, 1, 1);
            });
            longest = std::max(longest, since(t)), total += since(t);
        }
        submit([&] {
            const VkBufferCopy c{0, 0, sizes[3]};
            vkCmdCopyBuffer(cmd, local[3].buffer, host[3].buffer, 1, &c);
        });
        rays.open.resize(points);
        std::memcpy(rays.open.data(), host[3].mapped, size_t(sizes[3]));
        std::printf("  gpu: prepare %.0f ms, rays %.1f ms (longest piece %.1f), all %.0f ms\n", ready, total, longest, since(t0));
        for (int i = 0; i < 4; ++i)
            for (const Buffer& b : {local[i], host[i]}) vkDestroyBuffer(device, b.buffer, nullptr), vkFreeMemory(device, b.memory, nullptr);
        vkDestroyCommandPool(device, commands, nullptr);
        vkDestroyDescriptorPool(device, pool, nullptr);
        vkDestroyPipeline(device, pipeline, nullptr);
        vkDestroyShaderModule(device, module, nullptr);
        vkDestroyPipelineLayout(device, layout, nullptr);
        vkDestroyDescriptorSetLayout(device, setLayout, nullptr);
    }
};

// A waffle plate: deep pits between ribs, so open and closed places both occur.
static Wear::Mesh waffle(int cells) {
    Wear::Mesh m;
    const auto quad = [&](std::array<float, 3> a, std::array<float, 3> b, std::array<float, 3> c, std::array<float, 3> d, float u, float v, float s) {
        const float e1[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, e2[3] = {d[0] - a[0], d[1] - a[1], d[2] - a[2]};
        float n[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
        const float l = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        const uint32_t at = uint32_t(m.materials.size());
        const float uv[8] = {u, v, u + s, v, u + s, v + s, u, v + s};
        int k = 0;
        for (const auto& p : {a, b, c, d}) {
            m.positions.insert(m.positions.end(), p.begin(), p.end());
            m.normals.insert(m.normals.end(), {n[0] / l, n[1] / l, n[2] / l});
            m.uvs.insert(m.uvs.end(), {uv[2 * k], uv[2 * k + 1]});
            m.materials.push_back(0);
            ++k;
        }
        m.indices.insert(m.indices.end(), {at, at + 1, at + 2, at, at + 2, at + 3});
    };
    const int side = int(std::ceil(std::sqrt(cells * cells * 5.0)));
    int patch = 0;
    const float s = 1.0f / side;
    for (int i = 0; i < cells; ++i)
        for (int j = 0; j < cells; ++j) {
            const float x0 = float(i) / cells, x1 = float(i + 1) / cells, z0 = float(j) / cells, z1 = float(j + 1) / cells;
            const float h = (i + j) % 2 ? 0.0f : 0.15f * float(1 + (i * 7 + j * 3) % 4) / 4;
            const auto next = [&] { const int p = patch++; return std::pair{(p % side) * s + s * 0.05f, (p / side) * s + s * 0.05f}; };
            auto [u, v] = next();
            quad({x0, h, z1}, {x1, h, z1}, {x1, h, z0}, {x0, h, z0}, u, v, s * 0.9f);
            if (h > 0) {
                const std::array<float, 3> low[4] = {{x0, 0, z1}, {x1, 0, z1}, {x1, 0, z0}, {x0, 0, z0}};
                for (int k = 0; k < 4; ++k) {
                    auto a = low[k], b = low[(k + 1) % 4], c = b, d = a;
                    c[1] = d[1] = h;
                    auto [p, q] = next();
                    quad(a, b, c, d, p, q, s * 0.9f);
                }
            }
        }
    return m;
}

int main(int argc, char** argv) {
    must(argc > 1, "arguments: shader file");
    Gpu gpu;
    bool good = true;
    for (int cells : {10, 80})
        for (int size : {1024, 2048}) {
            const Wear::Mesh mesh = waffle(cells);
            Wear::Settings settings;
            const Wear::Painter painter(mesh, {}, settings);
            Wear::Look look;
            const auto a = painter.begin(0, look, size), b = painter.begin(0, look, size);
            must(painter.rays(*a).count() > 0, "rays to cast");
            std::printf("%zu triangles, %d pixels, %zu points\n", mesh.indices.size() / 3, size, painter.rays(*a).count());
            const auto t = std::chrono::steady_clock::now();
            painter.trace(*a);
            std::printf("  cpu: %.0f ms\n", since(t));
            gpu.run(painter.rays(*b), argv[1]);
            const auto &x = painter.rays(*a).open, &y = painter.rays(*b).open;
            double sum = 0, mean = 0, low = 2, high = -1;
            size_t off = 0;
            for (size_t i = 0; i < x.size(); ++i) {
                const double e = std::fabs(double(x[i]) - y[i]);
                sum += e, off += e > 0.01, mean += x[i];
                low = std::min(low, double(x[i])), high = std::max(high, double(x[i]));
            }
            std::printf("  open sky %.2f..%.2f, mean %.3f; mean difference %.6f, %.4f%% of points differ by more than 0.01\n", low, high, mean / x.size(), sum / x.size(), 100.0 * off / x.size());
            const auto la = painter.finish(*a), lb = painter.finish(*b);
            size_t pixels = 0, changed = 0;
            for (size_t l = 0; l < la.size(); ++l)
                for (int c = 0; c < Wear::ChannelCount; ++c)
                    for (size_t i = 0; i < la[l].pixels[c].size(); ++i) {
                        int most = 0;
                        for (int k = 0; k < 4; ++k) most = std::max(most, std::abs(la[l].pixels[c][i][k] - lb[l].pixels[c][i][k]));
                        ++pixels, changed += most > 2;
                    }
            std::printf("  painted pixels that differ by more than 2 of 255: %.4f%%\n", 100.0 * changed / std::max<size_t>(1, pixels));
            const bool ok = low < 0.7 && high > 0.95 && sum / x.size() < 1e-3 && off < x.size() / 200 && !la.empty() && changed < pixels / 200;
            std::printf("  %s\n", ok ? "PASS" : "FAIL");
            good &= ok;
        }
    return good ? 0 : 1;
}
