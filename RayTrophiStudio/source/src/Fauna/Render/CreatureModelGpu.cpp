#include "CreatureModelGpu.h"
#include "CreatureModelSweep.h"
#include "CreatureResidency.h"
#include "CreatureModelBake.h"
#include "../ModelSpec.h"
#include "LiveWorld/WorldState.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <future>
#include <unordered_map>

namespace Fauna::Render {
namespace {
struct Table {
    VkBuffer buffer{};
    VkDeviceMemory memory{};
    VkDeviceAddress address{};
    Residency life;
    uint64_t scheduled = 0;

    void clear(VkDevice device) {
        if (buffer) vkDestroyBuffer(device, buffer, nullptr);
        if (memory) vkFreeMemory(device, memory, nullptr);
        *this = {};
    }

    bool upload(VkDevice device, VkPhysicalDevice physical, const ModelBake& bake) {
        // This extension is removed from the device list when BDA wasn't enabled.
        auto getAddress = reinterpret_cast<PFN_vkGetBufferDeviceAddressKHR>(
            vkGetDeviceProcAddr(device, "vkGetBufferDeviceAddressKHR"));
        if (!getAddress) return false;
        VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        ci.size = bake.byteSize();
        ci.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        if (vkCreateBuffer(device, &ci, nullptr, &buffer) != VK_SUCCESS) return false;
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, buffer, &req);
        VkPhysicalDeviceMemoryProperties props{};
        vkGetPhysicalDeviceMemoryProperties(physical, &props);
        VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        info.pNext = &flags;
        info.allocationSize = req.size;
        // Immutable coherent writes are published by queue submission. Prefer BAR
        // memory when available. No copy targets an in-flight allocation.
        for (int local = 1; local >= 0 && !memory; --local) {
            for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
                const auto bits = props.memoryTypes[i].propertyFlags;
                const auto need = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
                if (!(req.memoryTypeBits & (1u << i)) || (bits & need) != need ||
                    bool(bits & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != bool(local)) continue;
                info.memoryTypeIndex = i;
                VkDeviceMemory candidate{};
                if (vkAllocateMemory(device, &info, nullptr, &candidate) == VK_SUCCESS) {
                    memory = candidate;
                    break;
                }
            }
        }
        if (!memory || vkBindBufferMemory(device, buffer, memory, 0) != VK_SUCCESS) return false;
        void* mapped{};
        if (vkMapMemory(device, memory, 0, ci.size, 0, &mapped) != VK_SUCCESS) return false;
        bake.pack(mapped);
        vkUnmapMemory(device, memory);
        VkBufferDeviceAddressInfo addressInfo{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        addressInfo.buffer = buffer;
        address = getAddress(device, &addressInfo);
        return address != 0;
    }
};

struct Instance {
    PoseCursor cursor;
    PoseSelection pose;
    Vec3 last;
    double seconds = -1;
    uint64_t seen = 0;
};
struct Asset {
    std::shared_ptr<const ModelSpec> spec;
    CreatureKind kind{};
    std::future<ModelBake> work;
    ModelBake baked;
    ModelStatus status;
    std::unordered_map<VkDevice, Table> tables;
    std::unordered_map<uint64_t, Instance> entities;
};

// Lookups and Vulkan operations are render-thread only. The worker never sees
// scene objects, device handles or the catalog's lifetime.
std::vector<std::unique_ptr<Asset>> assets;
std::unordered_map<VkDevice, VkPhysicalDevice> devices;
uint64_t revision = 0;
struct Sweep {
    VkBuffer records{};
    VkFence fence{};
    VkCommandPool pool{};
    bool invalidated = false;

    void clear(VkDevice device) {
        if (pool) {
            vkDestroyCommandPool(device, pool, nullptr);
            pool = VK_NULL_HANDLE;
        }
        if (fence) {
            vkDestroyFence(device, fence, nullptr);
            fence = VK_NULL_HANDLE;
        }
    }

    // After switching to raster an old RT surface can still hold atlas addresses
    // indefinitely. Remove them on the rendering queue before releasing the tables.
    bool submit(VkDevice device, VkQueue queue, uint32_t family, bool detach) {
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        VkCommandBuffer cmd{};
        if (detach) {
            if (!records) {
                return false;
            }
            VkCommandPoolCreateInfo ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
            ci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
            ci.queueFamilyIndex = family;
            if (vkCreateCommandPool(device, &ci, nullptr, &pool) != VK_SUCCESS) {
                return false;
            }
            VkCommandBufferAllocateInfo alloc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            alloc.commandPool = pool;
            alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            alloc.commandBufferCount = 1;
            VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            if (vkAllocateCommandBuffers(device, &alloc, &cmd) != VK_SUCCESS ||
                vkBeginCommandBuffer(cmd, &begin) != VK_SUCCESS) {
                return false;
            }
            VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            barrier.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier,
                                 0, nullptr, 0, nullptr);
            vkCmdFillBuffer(cmd, records, 0, VK_WHOLE_SIZE, 0);
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &barrier,
                                 0, nullptr, 0, nullptr);
            if (vkEndCommandBuffer(cmd) != VK_SUCCESS) {
                return false;
            }
            submit.commandBufferCount = 1;
            submit.pCommandBuffers = &cmd;
        }
        VkFenceCreateInfo ci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        if (vkCreateFence(device, &ci, nullptr, &fence) != VK_SUCCESS ||
            vkQueueSubmit(queue, 1, &submit, fence) != VK_SUCCESS) {
            return false;
        }
        invalidated |= detach;
        return true;
    }
};
std::unordered_map<VkDevice, Sweep> sweeps;
unsigned pending = 0;
uint64_t epoch = 0;

Asset& request(CreatureKind kind, const std::shared_ptr<const ModelSpec>& spec) {
    // A catalog reload can replace its shared_ptr without changing the asset.
    for (auto& entry : assets) {
        auto& a = *entry;
        if (a.kind == kind && a.spec->path == spec->path && a.spec->scale == spec->scale &&
            a.spec->forward == spec->forward && a.spec->clips == spec->clips &&
            a.spec->lods == spec->lods &&
            // Recipes have no path: without this every recipe species would share one body.
            (a.spec->edits == spec->edits ||
             (a.spec->edits && spec->edits && *a.spec->edits == *spec->edits)) &&
            (a.spec->recipe == spec->recipe ||
             (a.spec->recipe && spec->recipe && *a.spec->recipe == *spec->recipe))) return a;
    }
    auto& a = *assets.emplace_back(std::make_unique<Asset>());
    a.spec = spec;
    a.kind = kind;
    try {
        a.work = std::async(std::launch::async, [spec, kind] {
            return bakeModelAsset(*spec, kind);
        });
        a.status.state = "baking";
        ++pending;
    } catch (const std::exception& e) {
        a.status.state = "error";
        a.status.error = e.what();
    }
    return a;
}

void poll() {
    if (!pending) return;
    for (auto& entry : assets) {
        auto& a = *entry;
        if (!a.work.valid() ||
            a.work.wait_for(std::chrono::seconds(0)) != std::future_status::ready) continue;
        --pending;
        ++revision;
        try {
            a.baked = a.work.get();
            // The shaders follow these offsets unchecked: a wild one loses the GPU device.
            if (a.baked.error.empty()) {
                if (auto bad = a.baked.addressError(); !bad.empty()) a.baked.error = "model table: " + bad;
            }
            if (!a.baked.error.empty()) {
                a.status.state = "error";
                a.status.error = a.baked.error;
                continue;
            }
            for (unsigned i = 0; i < 3; ++i) {
                const auto count = a.baked.corners(i);
                a.status.triangles[i] = static_cast<uint32_t>(count / 3);
            }
            a.status.poseBytes = a.baked.poseWords.size() * sizeof(uint32_t);
            a.status.textureBytes = a.baked.model.textureWords.size() * sizeof(uint32_t);
            for (const auto& level : a.baked.levels) {
                a.status.poseBytes += level.poseWords.size() * sizeof(uint32_t);
                a.status.textureBytes += level.model.textureWords.size() * sizeof(uint32_t);
            }
            a.status.bytes = a.baked.byteSize();
            a.status.cache = a.baked.cache;
            a.status.state = "ready";
        } catch (const std::exception& e) {
            a.status.state = "error";
            a.status.error = e.what();
        }
    }
}
} // namespace

uint32_t ModelDraw::level(float metres, uint32_t projected) const {
    if (distances[1] <= 0) return projected;
    return metres < distances[0] ? 0 : metres < distances[1] ? 1 : 2;
}

GpuBeast ModelDraw::at(uint32_t lod) const {
    auto copy = row;
    // Integer part is LOD. The 16 fractional bits are exact for all three levels.
    if (offsets[lod]) {
        uint64_t address;
        std::memcpy(&address, copy.up, sizeof(address));
        address += offsets[lod];
        std::memcpy(copy.up, &address, sizeof(address));
        lod = 0; // each authored table has its own full mesh, maps and pose samples
    }
    copy.mood[3] = float(lod) + float(tint) / 65536.f;
    return copy;
}

ModelStatus modelStatus(CreatureKind kind, const std::shared_ptr<const ModelSpec>& spec) {
    if (!spec || !spec->present) return {};
    poll();
    const auto& asset = request(kind, spec);
    auto result = asset.status;
    const auto now = Residency::Clock::now();
    for (const auto& [device, table] : asset.tables) {
        if (!table.address) {
            continue;
        }
        result.gpuBytes += asset.baked.byteSize();
        result.retiring |= table.scheduled && table.scheduled == table.life.generation;
        result.rtReferenced |= table.life.rayReader;
        result.idleSeconds = std::chrono::duration<double>(now - table.life.lastUse).count();
    }
    return result;
}

uint64_t modelMark() {
    poll();
    if (assets.empty()) return 0;
    // Include the simulation clock only for models that have a live pose.
    uint64_t time = 0;
    for (const auto& a : assets) {
        if (!a->entities.empty()) {
            const auto seconds = LiveWorld::worldState().clock.seconds;
            std::memcpy(&time, &seconds, sizeof(time));
            break;
        }
    }
    return revision * 0x9e3779b97f4a7c15ULL ^ time;
}

void prepareModels(VkDevice device, VkPhysicalDevice physical) {
    if (!devices.contains(device)) devices.emplace(device, physical);
    if (++epoch % 256 == 0) {
        for (auto& a : assets) {
            std::erase_if(a->entities, [](const auto& pair) {
                return epoch - pair.second.seen > 256;
            });
        }
    }
    poll();
}

void beginModelReaders(VkDevice device, VkBuffer records) {
    if (devices.empty()) {
        return;
    }
    sweeps[device].records = records;
    for (auto& a : assets) {
        auto it = a->tables.find(device);
        if (it != a->tables.end()) {
            it->second.life.rayReader = false;
        }
    }
}

void retainModelReader(VkDevice device, const float* address) {
    VkDeviceAddress target{};
    std::memcpy(&target, address, sizeof(target));
    for (auto& a : assets) {
        auto it = a->tables.find(device);
        if (it != a->tables.end() && target >= it->second.address &&
            target - it->second.address < a->baked.byteSize()) {
            it->second.life.rayReader = true;
            break;
        }
    }
}

bool consumeModelInvalidation(VkDevice device) {
    auto it = sweeps.find(device);
    if (it == sweeps.end() || !it->second.invalidated) {
        return false;
    }
    it->second.invalidated = false;
    return true;
}

void collectModels(VkDevice device, VkQueue queue, uint32_t family, bool tracing) {
    if (devices.empty() || !devices.contains(device) || !queue) {
        return;
    }
    auto& sweep = sweeps[device];
    if (sweep.fence) {
        if (vkGetFenceStatus(device, sweep.fence) != VK_SUCCESS) {
            return;
        }
        for (auto& a : assets) {
            auto it = a->tables.find(device);
            if (it == a->tables.end() || !it->second.scheduled) {
                continue;
            }
            auto& table = it->second;
            if (table.life.canRelease(table.scheduled, true)) {
                table.clear(device);
                a->tables.erase(it);
                ++revision;
            } else {
                table.scheduled = 0;
            }
        }
        sweep.clear(device);
    }

    const auto now = Residency::Clock::now();
    bool due = false, detach = false;
    for (auto& a : assets) {
        auto it = a->tables.find(device);
        if (it != a->tables.end() && it->second.life.expired(now, tracing)) {
            due = true;
            detach |= it->second.life.rayReader;
        }
    }
    if (!due) {
        return;
    }
    if (!sweep.submit(device, queue, family, detach)) {
        sweep.clear(device);
        return;
    }
    for (auto& a : assets) {
        auto it = a->tables.find(device);
        if (it == a->tables.end()) {
            continue;
        }
        auto& table = it->second;
        if (detach) {
            table.life.rayReader = false;
        }
        if (table.life.expired(now, tracing)) {
            table.scheduled = table.life.generation;
        }
    }
}

void releaseModels(VkDevice device) {
    // Device teardown has already drained the rendering queue.
    if (auto it = sweeps.find(device); it != sweeps.end()) {
        it->second.clear(device);
        sweeps.erase(it);
    }
    for (auto& a : assets) {
        auto it = a->tables.find(device);
        if (it == a->tables.end()) continue;
        it->second.clear(device);
        a->tables.erase(it);
    }
    devices.erase(device);
}

Vec3 flightUp(float yaw, float pitch) {
    pitch = std::clamp(pitch, -1.56f, 1.56f);
    return Vec3(-std::sin(yaw) * std::sin(pitch), std::cos(pitch),
                -std::cos(yaw) * std::sin(pitch));
}

bool bindModel(VkDevice device, ModelDraw& draw) {
    if (!draw.spec) {
        return false;
    }
    auto& a = request(draw.kind, draw.spec);
    if (a.status.state != "ready") {
        return false;
    }
    const auto found = devices.find(device);
    if (found == devices.end()) return false;
    auto& table = a.tables[device];
    if (!table.address && !table.upload(device, found->second, a.baked)) {
        table.clear(device);
        a.status = {};
        a.status.state = "error";
        a.status.error = "model GPU table unavailable (buffer device address or memory)";
        ++revision;
        return false;
    }
    table.life.touch(Residency::Clock::now());
    std::memcpy(draw.row.up, &table.address, sizeof(table.address));
    return true;
}

bool modelDraw(VkDevice device, const std::shared_ptr<const ModelSpec>& spec,
               uint64_t id, Vec3 at, float scale, Vec3 up, float yaw,
               CreatureMotion motion, ModelDraw& out, float strideM) {
    if (!device || !devices.contains(device) || !spec || !spec->present) {
        return false;
    }
    auto& a = request(motion.kind, spec);
    if (a.status.state != "ready") return false;
    auto& state = a.entities[id];
    const auto& clock = LiveWorld::worldState().clock;
    if (state.seconds != clock.seconds || state.cursor.to == Clip::Count) {
        if (clock.jumped || clock.seconds < state.seconds) state = {};
        if (state.seconds >= 0) {
            motion.dt = float(clock.seconds - state.seconds);
            const auto delta = at - state.last;
            motion.travelledM = motion.kind == CreatureKind::Bird
                ? std::hypot(delta.x, delta.z) : delta.length() / scale;
        }
        if (strideM > 0 && std::isfinite(strideM)) {
            motion.strideM = strideM / scale;
        }
        if (!selectPose(a.baked.model, motion, state.cursor, state.pose)) return false;
        state.last = at;
        state.seconds = clock.seconds;
    }
    state.seen = epoch;
    out.spec = spec;
    out.kind = motion.kind;
    auto& row = out.row;
    row = {{at.x, at.y, at.z, scale}, {up.x, up.y, up.z, yaw}, {},
           {state.pose.from.mix, state.pose.to.mix, state.pose.blend, 0}};
    const auto pack = [](FramePair pair) { return pair.first | (pair.second << 16); };
    const uint32_t refs[] = {0, 0,
                             pack(state.pose.from), pack(state.pose.to)};
    std::memcpy(row.up, refs, sizeof(refs));
    for (unsigned i = 0; i < 3; ++i) {
        out.corners[i] = a.status.triangles[i] * 3;
        out.offsets[i] = a.baked.offset(i);
    }
    if (spec->lod_distances_m.size() >= 2) {
        out.distances[0] = spec->lod_distances_m[0];
        out.distances[1] = spec->lod_distances_m[1];
    }
    out.radius = a.baked.radius * scale;
    out.maxFur = a.baked.maxFur * scale;
    return true;
}
} // namespace Fauna::Render
