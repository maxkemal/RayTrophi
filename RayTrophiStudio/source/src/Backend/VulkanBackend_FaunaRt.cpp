// The creatures of the living world as real geometry in the Vulkan path tracer.
//
// One triangle BLAS over buffers this file owns holds every creature worth a pixel, in world
// space. Its vertices are written by fauna_rt_shape.comp INSIDE the trace command buffer and the
// BLAS is rebuilt there, so creatures cast shadows, show in mirrors and water, and take the light
// of the scene like any object. The vertex source is a placeholder: a skinned model can write
// into the same buffers later without touching the rest.
//
// The layout follows VulkanBackend_WaterV4.cpp. Without a creature nothing is allocated and
// nothing recorded.

#include "Backend/VulkanBackend.h"
#include "../Fauna/Render/BirdDetail.h"
#include "Backend/ObjectRayVisibility.h"
#include "../Fauna/Render/CreatureModelPass.h"
#include "../Fauna/Render/InsectModelPass.h"
#include "../Fauna/Render/CreatureBudget.h"
#include "../Fauna/Render/CreatureModelSweep.h"
#include <unordered_set>
#include "../Fauna/Render/InsectRenderStats.h"
#include "globals.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <unordered_map>
#include <vector>

extern bool g_vulkan_rebuild_pending;

namespace Backend {

// VulkanBackend.cpp: re-points RT bindings 4 (geometry records) and 5
// (instance records) after a TLAS rebuild done outside updateGeometry.
void refreshVulkanRtLookupBindings(VulkanRT::VulkanDevice* device,
                                   const std::vector<VulkanRT::TLASInstance>& instances);

namespace {

using namespace Fauna::Render;

// TLAS customIndex flag, keep equal to FAUNA_RT_INSTANCE_FLAG (fauna_rt_surface.glsl).
constexpr uint32_t kFaunaRtInstanceFlag = 1u << 22;
constexpr uint32_t kMaxTriangles = rtTriangleCapacity;
constexpr uint32_t kMaxVertices = kMaxTriangles * 3u;
constexpr uint32_t kMaxCreatures = rtCreatureCapacity;
constexpr uint32_t kTimerSlots = 4; // more than the frames in flight
constexpr VkDeviceSize kLooksBytes = kMaxBeastLooks * sizeof(GpuBeastLook);

struct Row { // Creature in fauna_rt_shape.comp
    GpuBeast now, was;
};
static_assert(sizeof(Row) == 128 && kLooksBytes == 2560);

struct Batch { // one dispatch; Batch in fauna_rt_shape.comp follows the addresses
    uint32_t firstCreature, creatureCount, firstVertex, bodyVertices;
    int32_t rings, sides;
};

struct Push {
    VkDeviceAddress herd, positions, normals, records;
    Batch batch;
};
static_assert(sizeof(Push) == 56);

VkPipeline makePipeline(VkDevice device, VkPipelineLayout layout, const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() <= 0 || file.tellg() % 4) return VK_NULL_HANDLE;
    std::vector<uint32_t> code(static_cast<size_t>(file.tellg()) / 4u);
    if (!file.seekg(0).read(reinterpret_cast<char*>(code.data()), code.size() * 4u)) return VK_NULL_HANDLE;
    VkShaderModuleCreateInfo module{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    module.codeSize = code.size() * 4u;
    module.pCode = code.data();
    VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    info.layout = layout;
    info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.pName = "main";
    if (vkCreateShaderModule(device, &module, nullptr, &info.stage.module) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    if (vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline) != VK_SUCCESS) {
        pipeline = VK_NULL_HANDLE;
    }
    vkDestroyShaderModule(device, info.stage.module, nullptr);
    return pipeline;
}

} // namespace

struct VulkanBackendAdapter::FaunaRtState {
    VkDevice device = VK_NULL_HANDLE;
    bool failed = false;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipeline modelPipeline = VK_NULL_HANDLE;
    InsectDetail detail;
    BirdDetail birds;
    float builtFov = 0;
    int builtHeight = 0;
    bool triedModel = false;
    std::string modelPath;
    std::unordered_set<uint64_t> builtModels;
    VulkanRT::BufferHandle positions; // vec3 per vertex: BLAS vertex buffer
    VulkanRT::BufferHandle normals;   // vec3 per vertex
    // Two vec4 per vertex. Textured triangles also carry atlas address, block and
    // source indices in w. Their immutable BDA tables live through releaseModels().
    VulkanRT::BufferHandle records;
    VulkanRT::BufferHandle herd;      // looks, then one Row per creature
    uint32_t blasIndex = UINT32_MAX;  // m_device->m_blasList
    uint32_t tlasIndex = UINT32_MAX;  // m_vkInstances

    // This frame (syncFaunaRtFrame).
    std::vector<Row> rows;
    std::vector<uint64_t> ids; // parallel to rows
    std::vector<Batch> batches;
    uint32_t vertices = 0;
    GpuBeastLook looks[kMaxBeastLooks]{};
    bool due = false;

    // What the BLAS holds.
    uint64_t builtMark = 0;
    Vec3 builtEye = Vec3(0.0f, 0.0f, 0.0f);
    std::unordered_map<uint64_t, GpuBeast> built;
    bool builtMoving = false; // some creature still carries a previous position
    bool stale = true;        // the BLAS was made anew and is empty

    VkQueryPool timer = VK_NULL_HANDLE;
    double tickUs = 0.0;
    uint64_t recorded = 0;

    static bool ensure(VulkanBackendAdapter& a, const std::string& shaderDir);
    static bool addSurface(VulkanBackendAdapter& a, std::vector<VulkanRT::TLASInstance>& instances,
                           std::vector<std::shared_ptr<Hittable>>& sources);
    static void gather(VulkanBackendAdapter& a);
    bool blasValid(const VulkanRT::VulkanDevice& dev) const {
        return positions.buffer && blasIndex < dev.m_blasList.size() &&
               dev.m_blasList[blasIndex].accel != VK_NULL_HANDLE &&
               dev.m_blasList[blasIndex].vertexBuffer.buffer == positions.buffer;
    }
};

bool VulkanBackendAdapter::FaunaRtState::ensure(VulkanBackendAdapter& a, const std::string& shaderDir) {
    FaunaRtState& st = *a.m_faunaRt;
    if (st.failed) return false;
    if (st.pipeline) return true;
    VulkanRT::VulkanDevice& dev = *a.m_device;
    st.device = dev.getDevice();
    const auto fail = [&](const char* why) {
        st.failed = true;
        lastRtScene().issue = why;
        SCENE_LOG_ERROR(std::string("[Fauna] Creatures are missing from the ray traced view: ") + why);
        return false;
    };
    const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push)};
    VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layout.pushConstantRangeCount = 1;
    layout.pPushConstantRanges = &push;
    if (vkCreatePipelineLayout(st.device, &layout, nullptr, &st.layout) != VK_SUCCESS) {
        return fail("pipeline layout");
    }
    const VkPipeline pipeline = makePipeline(st.device, st.layout, shaderDir + "/fauna_rt_shape.spv");
    if (!pipeline) return fail("fauna_rt_shape.spv is missing or was refused");

    VulkanRT::BufferCreateInfo ci;
    ci.location = VulkanRT::MemoryLocation::GPU_ONLY;
    ci.category = VulkanRT::VramCategory::Geometry;
    ci.usage = VulkanRT::BufferUsage::STORAGE | VulkanRT::BufferUsage::TRANSFER_DST;
    ci.size = uint64_t(kMaxVertices) * 12u;
    st.normals = dev.createBuffer(ci);
    ci.usage = ci.usage | VulkanRT::BufferUsage::ACCELERATION;
    st.positions = dev.createBuffer(ci);
    ci.usage = VulkanRT::BufferUsage::STORAGE | VulkanRT::BufferUsage::TRANSFER_DST;
    ci.size = uint64_t(kMaxVertices) * 32u;
    st.records = dev.createBuffer(ci);
    ci.size = kLooksBytes + uint64_t(kMaxCreatures) * sizeof(Row);
    st.herd = dev.createBuffer(ci);
    if (!st.positions.deviceAddress || !st.normals.deviceAddress || !st.records.deviceAddress ||
        !st.herd.deviceAddress) {
        vkDestroyPipeline(st.device, pipeline, nullptr);
        return fail("out of memory for the creature geometry");
    }
    // The first build reads all of it, before any shader has written a vertex.
    const std::vector<float> zero(size_t(kMaxVertices) * 3u, 0.0f);
    dev.uploadBuffer(st.positions, zero.data(), zero.size() * sizeof(float));
    st.pipeline = pipeline;
    st.modelPath = shaderDir + "/fauna_model_rt.spv";

    uint32_t families = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(dev.getPhysicalDevice(), &families, nullptr);
    std::vector<VkQueueFamilyProperties> family(families);
    vkGetPhysicalDeviceQueueFamilyProperties(dev.getPhysicalDevice(), &families, family.data());
    const bool timed = !family.empty() && std::all_of(family.begin(), family.end(), [](const auto& f) {
        return !(f.queueFlags & VK_QUEUE_COMPUTE_BIT) || f.timestampValidBits == 64u;
    });
    if (timed) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(dev.getPhysicalDevice(), &props);
        st.tickUs = props.limits.timestampPeriod / 1000.0;
        VkQueryPoolCreateInfo pool{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        pool.queryType = VK_QUERY_TYPE_TIMESTAMP;
        pool.queryCount = 2u * kTimerSlots;
        if (vkCreateQueryPool(st.device, &pool, nullptr, &st.timer) != VK_SUCCESS) st.timer = VK_NULL_HANDLE;
    }
    return true;
}

bool VulkanBackendAdapter::FaunaRtState::addSurface(
    VulkanBackendAdapter& a, std::vector<VulkanRT::TLASInstance>& instances,
    std::vector<std::shared_ptr<Hittable>>& sources) {
    FaunaRtState& st = *a.m_faunaRt;
    VulkanRT::VulkanDevice& dev = *a.m_device;
    st.blasIndex = st.tlasIndex = UINT32_MAX;
    uint32_t blas = dev.createTriangleBLAS_Device(st.positions, kMaxVertices, 12u, {}, 0u, nullptr,
                                                  /*allowUpdate*/ true);
    if (blas == UINT32_MAX) {
        st.failed = true;
        lastRtScene().issue = "acceleration structure build failed";
        SCENE_LOG_ERROR("[Fauna] The creature acceleration structure could not be built.");
        return false;
    }
    dev.m_blasList[blas].normalBuffer = st.normals; // borrowed, like the positions
    dev.m_blasList[blas].waterBuffer = st.records;
    st.blasIndex = blas = a.placeBlasBeforeHair(blas);

    VulkanRT::TLASInstance instance;
    instance.blasIndex = blas;
    instance.transform = Matrix4x4::identity();
    instance.materialIndex = 0;
    instance.customIndex = kFaunaRtInstanceFlag;
    // The shared BLAS is opaque by default. Route this instance through any-hit
    // for camera, bounce and shadow rays without changing the BLAS build flags.
    instance.opacityOverride = 2;
    instance.mask = RayVisibility::kMaskBoth;
    st.tlasIndex = static_cast<uint32_t>(instances.size());
    instances.push_back(instance);
    sources.push_back(nullptr);
    st.stale = true;
    return true;
}

// Every creature of at least a pixel, near ones in more detail. Nothing is culled by the view:
// a deer behind the camera still throws its shadow and stands in the mirror.
void VulkanBackendAdapter::FaunaRtState::gather(VulkanBackendAdapter& a) {
    FaunaRtState& st = *a.m_faunaRt;
    const float fov = std::clamp(a.m_camera.fov, 1.0f, 170.0f) * 3.14159265f / 180.0f;
    const float pixels = 0.5f * static_cast<float>((std::max)(a.m_imageHeight, 1)) / std::tan(0.5f * fov);
    struct Seen {
        const CreatureInstance* creature;
        float px;
    };
    const auto device = a.m_device->getDevice();
    struct Selected {
        uint64_t id;
        GpuBeast row;
        uint32_t corners;
    };
    std::vector<Selected> models;
    std::vector<Seen> seen;
    st.birds.select(Fauna::birdPoses(), Fauna::birdSpecies(), a.m_camera.origin, pixels,
                    [](Vec3, float) { return true; });
    for (const CreatureInstance& c : creatureInstances()) {
        if (c.kind == CreatureKind::Bird && c.modelPose != UINT32_MAX &&
            st.birds.levels[c.modelPose] == InsectDetail::hidden) continue;
        const float px = pixels * c.size_m / (std::max)((c.at - a.m_camera.origin).length(), 0.1f);
        if (px >= 1.0f && std::isfinite(c.at.x + c.at.y + c.at.z)) seen.push_back({&c, px});
    }
    std::vector<const CreatureInstance*> bins[3][kCreatureLevels];
    uint32_t vertices = 0, count = 0, dropped = 0;
    const bool authored = std::any_of(seen.begin(), seen.end(), [](const Seen& s) {
        return s.creature->modelPose != UINT32_MAX;
    });
    if (!authored) {
        // Keep the original priority and bins for scenes without authored models.
        std::stable_sort(seen.begin(), seen.end(), [](const Seen& x, const Seen& y) {
            return x.px > y.px;
        });
        for (const auto& s : seen) {
            const auto kind = s.creature->kind;
            uint32_t level = creatureLevel(kind, s.px);
            while (level + 1u < kCreatureLevels &&
                   creatureVertices(kind, level) > kMaxVertices - vertices) ++level;
            if (count == kMaxCreatures || creatureVertices(kind, level) > kMaxVertices - vertices) {
                ++dropped;
                continue;
            }
            vertices += creatureVertices(kind, level);
            ++count;
            bins[static_cast<int>(kind)][level].push_back(s.creature);
        }
    } else {
        prepareModels(device, a.m_device->getPhysicalDevice());
        std::vector<ModelDraw> draws(seen.size());
        std::vector<BudgetItem> budget;
        budget.reserve(seen.size());
        for (uint32_t i = 0; i < seen.size(); ++i) {
            const auto& c = *seen[i].creature;
            const float metres = (c.at - a.m_camera.origin).length();
            const auto level = creatureLevel(c.kind, seen[i].px);
            auto& draw = draws[i];
            if (instanceModel(device, c, draw)) {
                if (!st.triedModel) {
                    st.triedModel = true;
                    st.modelPipeline = makePipeline(device, st.layout, st.modelPath);
                }
                if (!st.modelPipeline) draw = {};
            }
            // RT keeps the last real geometry for sub-five-pixel birds.
            const unsigned desired = c.kind == CreatureKind::Bird && c.modelPose != UINT32_MAX
                ? (std::min)(2u, st.birds.levels[c.modelPose]) : draw.level(metres, level);
            BudgetItem item{metres, i, {}, desired,
                            creatureVertices(c.kind, 2) / 3u};
            for (unsigned lod = 0; lod < 3; ++lod) {
                const auto n = draw.corners[lod];
                item.triangles[lod] = (n ? n : creatureVertices(c.kind, lod)) / 3u;
            }
            budget.push_back(item);
        }
        auto used = fitCreatures(budget);
        // Allocate only after visibility, row limit and triangle budget selection.
        // If one upload fails, fit its procedural fallback before emitting any rows.
        bool retry;
        do {
            retry = false;
            for (auto& item : budget) {
                auto& draw = draws[item.source];
                if (item.chosen >= 3 || !draw.spec || bindModel(device, draw)) {
                    continue;
                }
                draw = {};
                const auto kind = seen[item.source].creature->kind;
                for (unsigned lod = 0; lod < 3; ++lod) {
                    item.triangles[lod] = creatureVertices(kind, lod) / 3u;
                }
                retry = true;
            }
            if (retry) {
                used = fitCreatures(budget);
            }
        } while (retry);
        vertices = used.triangles * 3u;
        count = used.drawn;
        dropped = used.dropped;
        for (const auto& item : budget) {
            if (item.chosen == 4) continue;
            const auto* c = seen[item.source].creature;
            const auto& draw = draws[item.source];
            const uint32_t lod = (std::min)(item.chosen, 2u);
            if (item.chosen < 3 && draw.corners[lod]) {
                models.push_back({c->id, draw.at(lod), draw.corners[lod]});
            } else {
                bins[static_cast<int>(c->kind)][lod].push_back(c);
            }
        }
    }

    struct Pending {
        uint64_t id;
        unsigned level;
        ModelDraw draw;
    };
    std::vector<Pending> pending;
    uint64_t minimum = 0;
    insectModels(st.detail, Fauna::drawFrame(), device, a.m_device->getPhysicalDevice(),
        a.m_camera.origin, pixels, [](Vec3, float) { return true; },
        [&](const InsectDetail::Choice& c, ModelDraw& draw) {
            if (!st.triedModel) {
                st.triedModel = true;
                st.modelPipeline = makePipeline(device, st.layout, st.modelPath);
            }
            if (!st.modelPipeline || count + pending.size() >= kMaxCreatures ||
                minimum + draw.corners[2] > kMaxVertices - vertices || !bindModel(device, draw)) {
                ++dropped;
                return;
            }
            minimum += draw.corners[2];
            pending.push_back({c.id, c.level, std::move(draw)});
        });
    // Keep room for every admitted insect before spending spare triangles on close ones.
    for (const auto& item : pending) {
        const auto& draw = item.draw;
        minimum -= draw.corners[2];
        unsigned lod = item.level;
        while (lod < 2 && minimum + draw.corners[lod] > kMaxVertices - vertices) ++lod;
        models.push_back({item.id, draw.at(lod), draw.corners[lod]});
        vertices += draw.corners[lod];
        ++count;
    }

    st.rows.clear();
    st.ids.clear();
    st.batches.clear();
    st.vertices = 0;
    for (uint32_t kind = 0; kind < 3u; ++kind) {
        for (uint32_t level = 0; level < kCreatureLevels; ++level) {
            const auto& bin = bins[kind][level];
            if (bin.empty()) continue;
            const uint32_t each = creatureVertices(static_cast<CreatureKind>(kind), level);
            const auto n = static_cast<uint32_t>(bin.size());
            st.batches.push_back({static_cast<uint32_t>(st.rows.size()), n, st.vertices, each,
                                  static_cast<int32_t>(kCreatureDetails[level].rings),
                                  static_cast<int32_t>(kCreatureDetails[level].sides)});
            st.vertices += n * each;
            for (const CreatureInstance* c : bin) {
                const auto was = st.built.find(c->id);
                const bool reset = was == st.built.end() || st.builtModels.count(c->id);
                st.rows.push_back({c->body, reset ? c->body : was->second});
                st.ids.push_back(c->id);
            }
        }
    }
    std::stable_sort(models.begin(), models.end(), [](const Selected& x, const Selected& y) {
        return x.corners < y.corners;
    });
    for (const auto& item : models) {
        if (st.batches.empty() || st.batches.back().rings ||
            st.batches.back().bodyVertices != item.corners) {
            st.batches.push_back({static_cast<uint32_t>(st.rows.size()), 0, st.vertices,
                                  item.corners, 0, 0});
        }
        ++st.batches.back().creatureCount;
        const auto was = st.built.find(item.id);
        const bool same = was != st.built.end() && st.builtModels.count(item.id) &&
                          std::memcmp(was->second.up, item.row.up, sizeof(uint64_t)) == 0;
        st.rows.push_back({item.row, same ? was->second : item.row});
        st.ids.push_back(item.id);
        st.vertices += item.corners;
    }
    creatureLooks(st.looks);
    auto& stats = lastRtScene();
    stats.creatures = count;
    stats.triangles = vertices / 3u;
    stats.dropped = dropped;
}

uint32_t VulkanBackendAdapter::placeBlasBeforeHair(uint32_t blas) {
    if (m_hairVkInstances.empty()) return blas;
    // Hair owns the contiguous BLAS tail (see appendProceduralSphereCloud).
    uint32_t firstHair = UINT32_MAX;
    for (const auto& hair : m_hairVkInstances) firstHair = (std::min)(firstHair, hair.blasIndex);
    auto& list = m_device->m_blasList;
    if (firstHair >= blas || blas >= list.size()) return blas;
    std::rotate(list.begin() + firstHair, list.begin() + blas, list.begin() + blas + 1u);
    for (auto& hair : m_hairVkInstances) {
        if (hair.blasIndex >= firstHair && hair.blasIndex < blas) ++hair.blasIndex;
    }
    m_meshBlasCount = firstHair + 1u;
    return firstHair;
}

void VulkanBackendAdapter::rebuildTlasOutOfBand() {
    if (m_hairVkInstances.empty()) {
        // placeBlasBeforeHair moved the count itself when a hair tail exists.
        m_meshBlasCount = static_cast<uint32_t>(m_device->m_blasList.size());
    }
    VulkanRT::TLASCreateInfo info;
    info.instances = m_vkInstances;
    info.instances.insert(info.instances.end(), m_hairVkInstances.begin(), m_hairVkInstances.end());
    info.allowUpdate = true;
    m_device->createTLAS(info);
    refreshVulkanRtLookupBindings(m_device.get(), m_vkInstances);
    resetAccumulation();
}

void VulkanBackendAdapter::appendFaunaRtSurface(std::vector<VulkanRT::TLASInstance>& instances,
                                                std::vector<std::shared_ptr<Hittable>>& sources) {
    if (!m_faunaRt) return; // the first creature adds itself, see syncFaunaRtFrame
    // updateGeometry released every BLAS: the indices are stale, the buffers live.
    m_faunaRt->blasIndex = m_faunaRt->tlasIndex = UINT32_MAX;
    m_faunaRt->due = false;
    if (m_faunaRt->pipeline && !m_faunaRt->failed && m_device && m_device->hasHardwareRT()) {
        FaunaRtState::addSurface(*this, instances, sources);
    }
}

bool VulkanBackendAdapter::faunaRtMoved() const {
    // A picture that is being rendered to a file keeps the poses of its first sample.
    if (rendering_in_progress || !m_device || !m_device->hasHardwareRT()) return false;
    if (!m_faunaRt) return creatureMark() != 0; // the first creature
    if (m_faunaRt->failed) return false;
    return creaturesEasing() || creatureMark() != m_faunaRt->builtMark;
}

void VulkanBackendAdapter::syncFaunaRtFrame(const std::string& shaderDir) {
    if (!m_device || !m_device->hasHardwareRT()) return;
    if (!m_faunaRt) {
        if (creatureInstances().empty() && !hasModelInsects()) return;
        m_faunaRt = std::make_shared<FaunaRtState>();
    }
    FaunaRtState& st = *m_faunaRt;
    collectModels(m_device->getDevice(), m_device->getComputeQueue(),
                  m_device->getComputeQueueFamily(), true);
    if (consumeModelInvalidation(m_device->getDevice())) {
        st.built.clear();
        st.builtModels.clear();
        st.stale = true;
    }
    st.due = false;
    if (!FaunaRtState::ensure(*this, shaderDir)) return;

    const auto rowValid = [&] {
        return st.tlasIndex < m_vkInstances.size() &&
               m_vkInstances[st.tlasIndex].customIndex == kFaunaRtInstanceFlag &&
               m_vkInstances[st.tlasIndex].blasIndex == st.blasIndex;
    };
    if (st.blasIndex != UINT32_MAX && !rowValid()) {
        // Scatter groups that grow or shrink move the rows behind them.
        const auto row = std::find_if(m_vkInstances.begin(), m_vkInstances.end(), [](const auto& i) {
            return i.customIndex == kFaunaRtInstanceFlag;
        });
        st.tlasIndex = static_cast<uint32_t>(row - m_vkInstances.begin());
    }
    if (st.blasIndex != UINT32_MAX && (!st.blasValid(*m_device) || !rowValid())) {
        // It died outside updateGeometry: only a full rebuild lays the list out safely.
        g_vulkan_rebuild_pending = true;
        st.blasIndex = st.tlasIndex = UINT32_MAX;
        return;
    }
    if (st.blasIndex == UINT32_MAX) {
        if (creatureInstances().empty() && !hasModelInsects()) {
            st.builtMark = creatureMark(); // nothing to draw is up to date
            return;
        }
        if (!m_device->hasTLAS() || g_vulkan_rebuild_pending) return;
        drainInFlightTraces();
        m_device->waitIdle();
        if (!FaunaRtState::addSurface(*this, m_vkInstances, m_instanceSources)) return;
        rebuildTlasOutOfBand();
        ++lastRtScene().tlas_rebuilds;
    }

    const uint64_t mark = creatureMark();
    const bool eyeMoved = st.builtFov != m_camera.fov || st.builtHeight != m_imageHeight ||
                          (m_camera.origin - st.builtEye).length() > 1e-4f;
    const bool frozen = rendering_in_progress && m_currentSamples > 0;
    if (!st.stale && (frozen || !(mark != st.builtMark || creaturesEasing() || eyeMoved || st.builtMoving))) {
        return;
    }
    FaunaRtState::gather(*this);
    st.builtMark = mark;
    st.builtEye = m_camera.origin;
    st.builtFov = m_camera.fov;
    st.builtHeight = m_imageHeight;
    st.due = true;
}

bool VulkanBackendAdapter::faunaRtPrepassDue() const {
    return m_faunaRt && m_faunaRt->due;
}

bool VulkanBackendAdapter::recordFaunaRtPrepass(VkCommandBuffer cmd) {
    if (!faunaRtPrepassDue() || cmd == VK_NULL_HANDLE || !m_device) return false;
    FaunaRtState& st = *m_faunaRt;
    st.due = false;
    st.stale = true; // until the build below is recorded
    if (!st.blasValid(*m_device)) return false;

    const uint32_t timer = static_cast<uint32_t>(st.recorded % kTimerSlots) * 2u;
    if (st.timer) {
        uint64_t ticks[2]{};
        if (st.recorded >= kTimerSlots &&
            vkGetQueryPoolResults(st.device, st.timer, timer, 2, sizeof(ticks), ticks, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            lastRtScene().gpu_us = static_cast<double>(ticks[1] - ticks[0]) * st.tickUs;
        }
        vkCmdResetQueryPool(cmd, st.timer, timer, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, st.timer, timer);
    }

    // The previous trace (the other slot, earlier on this queue) may still read all of this.
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                            VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                             VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                         VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier,
                         0, nullptr, 0, nullptr);
    if (st.rows.empty()) {
        vkCmdFillBuffer(cmd, st.positions.buffer, 0, 36, 0); // one triangle without an area
    } else {
        vkCmdUpdateBuffer(cmd, st.herd.buffer, 0, kLooksBytes, st.looks);
        const auto* bytes = reinterpret_cast<const uint8_t*>(st.rows.data());
        const VkDeviceSize size = st.rows.size() * sizeof(Row);
        for (VkDeviceSize at = 0; at < size; at += 65536u) {
            vkCmdUpdateBuffer(cmd, st.herd.buffer, kLooksBytes + at,
                              (std::min)(size - at, VkDeviceSize(65536u)), bytes + at);
        }
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                             &barrier, 0, nullptr, 0, nullptr);
        VkPipeline last = VK_NULL_HANDLE;
        for (const Batch& batch : st.batches) {
            const auto current = batch.rings ? st.pipeline : st.modelPipeline;
            if (last != current) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, current);
                last = current;
            }
            const Push push{st.herd.deviceAddress, st.positions.deviceAddress, st.normals.deviceAddress,
                            st.records.deviceAddress, batch};
            vkCmdPushConstants(cmd, st.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
            vkCmdDispatch(cmd, (batch.creatureCount * batch.bodyVertices + 63u) / 64u, 1, 1);
        }
    }
    // Vertex input of a build is a SHADER_READ at the build stage.
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                            VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
                             VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
                         0, 1, &barrier, 0, nullptr, 0, nullptr);
    // Sized for kMaxVertices; a build may use less. Creatures walk away from any tree a refit
    // could keep, so it is always a full build.
    auto& blas = m_device->m_blasList[st.blasIndex];
    blas.vertexCount = (std::max)(st.vertices, 3u);
    blas.refitCount = 32u;
    const bool built = m_device->recordTriangleBLASRefit(cmd, st.blasIndex);
    if (st.timer) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, st.timer, timer + 1u);
    ++st.recorded;
    auto& stats = lastRtScene();
    stats.issue = built ? "" : "acceleration structure rebuild could not be recorded";
    stats.frames = st.recorded;
    if (!built) return false;

    st.stale = false;
    auto& traced = tracedInsects[st.device];
    traced.clear();
    for (const auto& [id, level] : st.detail.previous) {
        if (level == InsectDetail::hidden) traced.insert(id);
    }
    for (auto id : st.ids) {
        if ((id & 3u) == 3u) traced.insert(id);
    }
    st.builtMoving = false;
    st.built.clear();
    st.builtModels.clear();
    beginModelReaders(st.device, st.records.buffer);
    for (const Batch& batch : st.batches) {
        if (batch.rings) continue;
        for (unsigned i = 0; i < batch.creatureCount; ++i) {
            st.builtModels.insert(st.ids[batch.firstCreature + i]);
            retainModelReader(st.device, st.rows[batch.firstCreature + i].now.up);
        }
    }
    for (size_t i = 0; i < st.rows.size(); ++i) {
        st.builtMoving |= std::memcmp(&st.rows[i].now, &st.rows[i].was, sizeof(GpuBeast)) != 0;
        st.built.emplace(st.ids[i], st.rows[i].now);
    }
    return true;
}

void VulkanBackendAdapter::retryFaunaRt() {
    if (!m_faunaRt) return;
    m_faunaRt->stale = true;
    lastRtScene().issue = "top level rebuild could not be recorded";
}

void VulkanBackendAdapter::releaseFaunaRtResources() {
    if (m_device) tracedInsects.erase(m_device->getDevice());
    if (m_device) releaseModels(m_device->getDevice());
    if (m_faunaRt && m_device && m_faunaRt->device == m_device->getDevice()) {
        // The BLAS borrows these buffers and dies with the BLAS list.
        for (auto* buffer : {&m_faunaRt->positions, &m_faunaRt->normals, &m_faunaRt->records, &m_faunaRt->herd}) {
            if (buffer->buffer) m_device->destroyBuffer(*buffer);
        }
        vkDestroyQueryPool(m_faunaRt->device, m_faunaRt->timer, nullptr);
        vkDestroyPipeline(m_faunaRt->device, m_faunaRt->modelPipeline, nullptr);
        vkDestroyPipeline(m_faunaRt->device, m_faunaRt->pipeline, nullptr);
        vkDestroyPipelineLayout(m_faunaRt->device, m_faunaRt->layout, nullptr);
    }
    if (m_faunaRt) lastRtScene() = {};
    m_faunaRt.reset();
}

} // namespace Backend
