// Water V4 W3a: the mesh-less ocean/lake in the Vulkan path tracer.
//
// Before W3a a V4 body had no ray-traceable geometry (B1): the raster
// clipmap is a vertex shader, so Rendered mode and render.start simply did
// not contain the sea. This file owns the RT side:
//
//   * one grid BLAS per RT body (the raster clipmap + a skirt to the horizon,
//     Water/WaterRtSurface.h), over buffers this file owns;
//   * the TLAS instance of each grid (camera rays only, customIndex =
//     kWaterRtInstanceFlag | body slot, read by water_rt_surface.glsl);
//   * a prepass recorded INTO the trace command buffer: this device's own FFT
//     (WaterVulkanRenderer::forRayTracing()), the grid displacement
//     (water_rt_displace.spv), a full BLAS build per grid and an in-place TLAS
//     rebuild. Nothing waits on the CPU; queue order + barriers order it
//     after the other frame slot's trace.
//
// ★ The RT backend has its OWN VkDevice (Studio). The viewport's water
// renderer lives on the raster device, so until W3a the RT bindings 41..43
// always received the 1x1 fallback: the RT sea was flat AND absent. The
// FFT here is a second instance of the same pure function of (time, layout).

#include "Backend/VulkanBackend.h"
#include "Backend/ObjectRayVisibility.h"
#include "Water/WaterInteractionQueue.h"
#include "Water/WaterRtSurface.h"
#include "Water/WaterRiverMesh.h"
#include "Water/WaterVulkanRenderer.h"
#include "Water/WaterWaveSet.h"
#include "Water/WaterWorld.h"

#include <algorithm>
#include <cmath>
#include <limits>

extern bool g_vulkan_rebuild_pending;

namespace Backend {

struct VulkanBackendAdapter::WaterRtState {
    struct Grid {
        VulkanRT::BufferHandle positions; // vec3 per vertex (scalar): BLAS vertex buffer
        VulkanRT::BufferHandle restXZ;    // vec2 per vertex: geometry UV stream
        VulkanRT::BufferHandle riverIndices;
        VulkanRT::BufferHandle riverVertices; // WaterRiverVertex stream for closest-hit
        uint32_t blasIndex = UINT32_MAX;  // m_device->m_blasList
        uint32_t tlasIndex = UINT32_MAX;  // m_vkInstances
        Water::WaterRtSurfaceBody body;

        void release(VulkanRT::VulkanDevice& dev) {
            for (auto* buffer : {&positions, &restXZ, &riverIndices, &riverVertices}) {
                if (buffer->buffer) {
                    dev.destroyBuffer(*buffer);
                }
            }
        }
    };

    VkDevice device = VK_NULL_HANDLE;
    VulkanRT::BufferHandle restVertices; // vec4 per vertex (x, z, ring, morph), static
    VulkanRT::BufferHandle indices;      // uint32, static
    uint32_t vertexCount = 0;
    uint32_t indexCount = 0;
    std::vector<Grid> grids;             // index = RT body index of the plan
    uint32_t activeGrids = 0;            // grids[0 .. activeGrids) are in the TLAS, visible
    uint64_t tlasTopologyKey = 0;        // plan key the current TLAS's water instances encode

    // This frame (syncWaterRtFrame).
    Water::WaterRtSurfacePlan plan;
    bool rendererReady = false;
    bool prepassDue = false;
    Vec3 camera = Vec3(0.0f, 0.0f, 0.0f);
    float origin[2] = {0.0f, 0.0f};

    // What the RT wave textures and BLASes currently hold.
    double builtTime = std::numeric_limits<double>::quiet_NaN();
    uint64_t builtLayout = 0;
    uint64_t builtShoreVersion = 0;  // W4a: the displace shoals and runs up on this field
    float builtOrigin[2] = {std::numeric_limits<float>::quiet_NaN(),
                            std::numeric_limits<float>::quiet_NaN()};
    bool forceDisplace = true;
    bool displaceReady = false;

    uint64_t riverBlasBuilds = 0;
    uint64_t prepassCount = 0;
    uint64_t tlasRebuilds = 0;
    double lastPrepassTime = 0.0;
    std::string issue;

    // The static grid mesh, uploaded once per device.
    static bool ensureStaticMesh(VulkanBackendAdapter& a);
    // Buffers + BLAS + TLAS instance of grid `i` (plan body i); the instance
    // is appended to `instances`. False: nothing was appended (issue set).
    static bool buildGrid(VulkanBackendAdapter& a, uint32_t i,
                          std::vector<VulkanRT::TLASInstance>& instances,
                          std::vector<std::shared_ptr<Hittable>>& instanceSources);
    void publish(const VulkanRT::VulkanDevice& device) const;
    // The grid's BLAS still exists and still borrows this grid's buffer.
    static bool gridBlasValid(const VulkanRT::VulkanDevice& device, const Grid& g);
};

bool VulkanBackendAdapter::WaterRtState::gridBlasValid(const VulkanRT::VulkanDevice& device,
                                                      const Grid& g) {
    return g.positions.buffer != VK_NULL_HANDLE &&
           g.blasIndex < device.m_blasList.size() &&
           device.m_blasList[g.blasIndex].accel != VK_NULL_HANDLE &&
           device.m_blasList[g.blasIndex].vertexBuffer.buffer == g.positions.buffer;
}

bool VulkanBackendAdapter::WaterRtState::ensureStaticMesh(VulkanBackendAdapter& a) {
    WaterRtState& st = *a.m_waterRt;
    if (st.device != a.m_device->getDevice()) {
        // A new device: the old handles belong to a destroyed device (the
        // adapter's teardown freed them through releaseWaterRtResources).
        st.grids.clear();
        st.restVertices = {};
        st.indices = {};
        st.activeGrids = 0;
        st.tlasTopologyKey = 0;
        st.device = a.m_device->getDevice();
    }
    if (st.restVertices.buffer && st.indices.buffer) {
        return true;
    }
    const Water::WaterRtSurfaceMesh& mesh = Water::waterRtSurfaceMesh();
    static_assert(sizeof(Water::WaterClipmapVertex) == 16, "rest vertex = vec4");
    VulkanRT::BufferCreateInfo ci;
    ci.size = mesh.vertices.size() * sizeof(Water::WaterClipmapVertex);
    ci.usage = VulkanRT::BufferUsage::STORAGE | VulkanRT::BufferUsage::TRANSFER_DST;
    ci.location = VulkanRT::MemoryLocation::GPU_ONLY;
    ci.category = VulkanRT::VramCategory::Geometry;
    if (!st.restVertices.buffer) {
        st.restVertices = a.m_device->createBuffer(ci);
        if (st.restVertices.buffer) {
            a.m_device->uploadBuffer(st.restVertices, mesh.vertices.data(), ci.size);
        }
    }
    ci.size = mesh.indices.size() * sizeof(uint32_t);
    ci.usage = VulkanRT::BufferUsage::STORAGE | VulkanRT::BufferUsage::ACCELERATION |
               VulkanRT::BufferUsage::TRANSFER_DST;
    if (!st.indices.buffer) {
        st.indices = a.m_device->createBuffer(ci);
        if (st.indices.buffer) {
            a.m_device->uploadBuffer(st.indices, mesh.indices.data(), ci.size);
        }
    }
    st.vertexCount = static_cast<uint32_t>(mesh.vertices.size());
    st.indexCount = static_cast<uint32_t>(mesh.indices.size());
    if (!st.restVertices.buffer || !st.indices.buffer) {
        st.issue = "static water grid buffers could not be allocated";
        return false;
    }
    return true;
}

bool VulkanBackendAdapter::WaterRtState::buildGrid(
    VulkanBackendAdapter& a, uint32_t i,
    std::vector<VulkanRT::TLASInstance>& instances,
    std::vector<std::shared_ptr<Hittable>>& instanceSources) {
    WaterRtState& st = *a.m_waterRt;
    VulkanRT::VulkanDevice& dev = *a.m_device;
    if (i >= st.plan.bodies.size()) {
        return false;
    }
    if (st.grids.size() <= i) {
        st.grids.resize(i + 1u);
    }
    Grid& slot = st.grids[i];
    const auto& body = st.plan.bodies[i];
    const bool reuseSlot = gridBlasValid(dev, slot) && slot.tlasIndex < instances.size() &&
                           instances[slot.tlasIndex].blasIndex == slot.blasIndex;
    if (reuseSlot && ((!body.river && !slot.body.river) ||
        (body.river && slot.body.river && body.bodyId == slot.body.bodyId &&
         body.river->hash == slot.body.river->hash))) {
        slot.body = body;
        auto& instance = instances[slot.tlasIndex];
        instance.customIndex = Water::kWaterRtInstanceFlag | body.bodySlot;
        instance.mask = RayVisibility::kMaskCameraOnly;
        return true;
    }

    // Build off to the side. A failed edit leaves the previous (masked) BLAS
    // and its borrowed streams intact until the next successful replacement.
    Grid g;
    g.body = body;
    uint32_t vertices = st.vertexCount;
    uint32_t indices = st.indexCount;
    if (body.river) {
        const auto mesh = Water::buildRiverRibbonMesh(*body.river);
        if (!mesh.valid()) {
            st.issue = "river ribbon has no triangles";
            return false;
        }
        vertices = static_cast<uint32_t>(mesh.vertices.size());
        indices = static_cast<uint32_t>(mesh.indices.size());
        std::vector<float> xyz;
        xyz.reserve(mesh.vertices.size() * 3u);
        for (const auto& v : mesh.vertices) {
            xyz.insert(xyz.end(), {v.posX, v.posY, v.posZ});
        }
        auto upload = [&](VulkanRT::BufferHandle& dst, const void* data, size_t bytes) {
            VulkanRT::BufferCreateInfo ci;
            ci.location = VulkanRT::MemoryLocation::GPU_ONLY;
            ci.category = VulkanRT::VramCategory::Geometry;
            ci.size = bytes;
            ci.usage = VulkanRT::BufferUsage::STORAGE | VulkanRT::BufferUsage::TRANSFER_DST |
                       VulkanRT::BufferUsage::ACCELERATION;
            dst = dev.createBuffer(ci);
            if (!dst.buffer || !dst.deviceAddress) {
                return false;
            }
            dev.uploadBuffer(dst, data, bytes);
            return true;
        };
        if (!upload(g.positions, xyz.data(), xyz.size() * sizeof(float)) ||
            !upload(g.riverIndices, mesh.indices.data(), mesh.indices.size() * sizeof(uint32_t)) ||
            !upload(g.riverVertices, mesh.vertices.data(),
                    mesh.vertices.size() * sizeof(Water::WaterRiverVertex))) {
            g.release(dev);
            st.issue = "river RT stream allocation failed";
            return false;
        }
    } else {
        // Flat rest positions at the body elevation: a valid first BLAS;
        // the first prepass displaces and rebuilds it.
        const Water::WaterRtSurfaceMesh& mesh = Water::waterRtSurfaceMesh();
        std::vector<float> flat(static_cast<size_t>(st.vertexCount) * 3u);
        std::vector<float> rest(static_cast<size_t>(st.vertexCount) * 2u);
        for (uint32_t v = 0; v < st.vertexCount; ++v) {
            flat[v * 3u + 0u] = mesh.vertices[v].x;
            flat[v * 3u + 1u] = g.body.elevation;
            flat[v * 3u + 2u] = mesh.vertices[v].z;
            rest[v * 2u + 0u] = mesh.vertices[v].x;
            rest[v * 2u + 1u] = mesh.vertices[v].z;
        }
        VulkanRT::BufferCreateInfo ci;
        ci.location = VulkanRT::MemoryLocation::GPU_ONLY;
        ci.category = VulkanRT::VramCategory::Geometry;
        if (!g.positions.buffer) {
            ci.size = flat.size() * sizeof(float);
            ci.usage = VulkanRT::BufferUsage::STORAGE | VulkanRT::BufferUsage::ACCELERATION |
                       VulkanRT::BufferUsage::TRANSFER_DST;
            g.positions = dev.createBuffer(ci);
            if (g.positions.buffer) dev.uploadBuffer(g.positions, flat.data(), ci.size);
        }
        if (!g.restXZ.buffer) {
            ci.size = rest.size() * sizeof(float);
            ci.usage = VulkanRT::BufferUsage::STORAGE | VulkanRT::BufferUsage::TRANSFER_DST;
            g.restXZ = dev.createBuffer(ci);
            if (g.restXZ.buffer) dev.uploadBuffer(g.restXZ, rest.data(), ci.size);
        }
    }
    if (!g.positions.buffer || (!body.river && !g.restXZ.buffer)) {
        g.release(dev);
        st.issue = "water grid buffers could not be allocated";
        return false;
    }

    uint32_t blas = dev.createTriangleBLAS_Device(
        g.positions, vertices, sizeof(float) * 3u, body.river ? g.riverIndices : st.indices,
        indices, nullptr, /*allowUpdate*/ !body.river);
    if (blas == UINT32_MAX) {
        g.release(dev);
        st.issue = "water grid BLAS build failed";
        return false;
    }
    // The geometry record's UV stream carries the rest XZ (closest-hit reads
    // it for the FFT normal/foam lookups). Borrowed, like the positions.
    dev.m_blasList[blas].uvBuffer = g.restXZ;

    if (body.river) {
        dev.m_blasList[blas].waterBuffer = g.riverVertices;
        dev.finishPendingBlasCompactions();
        ++st.riverBlasBuilds;
    }
    if (reuseSlot) {
        // device idle here. Retire only the replaced AS at the just-appended
        // tail, preserving every other index, including the hair range.
        std::swap(dev.m_blasList[blas], dev.m_blasList[slot.blasIndex]);
        dev.destroyOwnedBLASRange(blas, 1u);
        blas = slot.blasIndex;
    } else {
        blas = a.placeBlasBeforeHair(blas);
    }
    g.blasIndex = blas;

    VulkanRT::TLASInstance instance;
    instance.blasIndex = blas;
    instance.transform = Matrix4x4::identity();
    instance.materialIndex = 0;
    instance.customIndex = Water::kWaterRtInstanceFlag | g.body.bodySlot;
    // Camera and bounce rays see the sea; shadow rays do not. The medium in
    // raygen stands for the light the water column takes; a hard shadow of
    // the surface on its own sea floor would be the wrong answer.
    instance.mask = RayVisibility::kMaskCameraOnly;
    instance.frontFaceCCW = true;
    instance.sbtRecordOffset = 0;
    if (reuseSlot) {
        g.tlasIndex = slot.tlasIndex;
        instances[g.tlasIndex] = instance;
    } else {
        g.tlasIndex = static_cast<uint32_t>(instances.size());
        instances.push_back(instance);
        instanceSources.push_back(nullptr);
    }
    slot.release(dev);
    slot = std::move(g);
    return true;
}

void VulkanBackendAdapter::WaterRtState::publish(const VulkanRT::VulkanDevice& device) const {
    Water::WaterRtSurfaceStats stats;
    stats.hardwareRt = device.hasHardwareRT();
    stats.wavesLive = rendererReady && std::isfinite(builtTime);
    stats.displaceReady = displaceReady;
    for (uint32_t i = 0; i < activeGrids && i < grids.size(); ++i) {
        stats.bodies.push_back(grids[i].body.bodyId);
        if (grids[i].body.river) {
            ++stats.riverCount;
        }
    }
    stats.skippedBodies = plan.skippedBodies;
    stats.vertexCountPerBody = vertexCount;
    stats.triangleCountPerBody = indexCount / 3u;
    stats.riverBlasBuilds = riverBlasBuilds;
    stats.prepassCount = prepassCount;
    stats.tlasRebuilds = tlasRebuilds;
    stats.lastPrepassWaterTime = lastPrepassTime;
    stats.lastIssue = issue;
    Water::publishWaterRtSurfaceStats(stats);
}

void VulkanBackendAdapter::releaseWaterRtResources() {
    if (m_device) {
        if (m_waterRt && m_waterRt->device == m_device->getDevice()) {
            WaterRtState& st = *m_waterRt;
            // The BLASes borrow these buffers (externalGeometry) and die with
            // the BLAS list; only the buffers are ours.
            for (auto& g : st.grids) {
                g.release(*m_device);
            }
            if (st.restVertices.buffer) m_device->destroyBuffer(st.restVertices);
            if (st.indices.buffer) m_device->destroyBuffer(st.indices);
        }
        Water::WaterVulkanRenderer::forRayTracing().shutdownIfDevice(m_device->getDevice());
    }
    m_waterRt.reset();
    Water::publishWaterRtSurfaceStats(Water::WaterRtSurfaceStats{});
}

void VulkanBackendAdapter::appendWaterRtSurfaces(
    std::vector<VulkanRT::TLASInstance>& instances,
    std::vector<std::shared_ptr<Hittable>>& instanceSources) {
    if (m_waterRt) {
        // updateGeometry released every BLAS: indices are stale, buffers live.
        for (auto& g : m_waterRt->grids) {
            g.blasIndex = UINT32_MAX;
            g.tlasIndex = UINT32_MAX;
        }
        m_waterRt->activeGrids = 0;
        m_waterRt->tlasTopologyKey = 0;
        m_waterRt->forceDisplace = true;
    }
    if (!m_device || !m_device->hasHardwareRT()) {
        return;
    }
    const Water::WaterWorld& world = Water::WaterWorld::global();
    if (world.bodies().empty()) {
        return;
    }
    if (!m_waterRt) {
        m_waterRt = std::make_shared<WaterRtState>();
    }
    WaterRtState& st = *m_waterRt;
    st.plan = Water::planWaterRtSurfaces(world, *Water::acquireWaterWaveSets(world));
    if (st.plan.bodies.empty() || !WaterRtState::ensureStaticMesh(*this)) {
        return;
    }
    for (uint32_t i = 0; i < st.plan.bodies.size(); ++i) {
        if (!WaterRtState::buildGrid(*this, i, instances, instanceSources)) {
            break;
        }
        st.activeGrids = i + 1u;
    }
    st.tlasTopologyKey =
        st.activeGrids == st.plan.bodies.size() ? st.plan.topologyKey : 0ull;
}

void VulkanBackendAdapter::syncWaterRtFrame(const std::string& shaderDir) {
    if (!m_device) {
        return;
    }
    const Water::WaterWorld& world = Water::WaterWorld::global();
    if (world.bodies().empty() && (!m_waterRt || m_waterRt->activeGrids == 0)) {
        // Zero cost without water: no FFT instance, no prepass.
        if (m_waterRt) m_waterRt->prepassDue = false;
        return;
    }
    if (!m_waterRt) {
        m_waterRt = std::make_shared<WaterRtState>();
    }
    WaterRtState& st = *m_waterRt;
    Water::WaterVulkanRenderer& renderer = Water::WaterVulkanRenderer::forRayTracing();
    st.rendererReady = !world.bodies().empty() &&
                       renderer.ensureInitialized(m_device->getDevice(),
                                                  m_device->getPhysicalDevice(), shaderDir);
    st.plan = Water::planWaterRtSurfaces(world, *Water::acquireWaterWaveSets(world));
    st.camera = m_camera.origin;
    const bool wantsWater = !st.plan.bodies.empty() && m_device->hasHardwareRT();

    bool gridsValid = true;
    for (uint32_t i = 0; i < st.activeGrids; ++i) {
        if (i >= st.grids.size() || !WaterRtState::gridBlasValid(*m_device, st.grids[i]) ||
            st.grids[i].tlasIndex >= m_vkInstances.size() ||
            m_vkInstances[st.grids[i].tlasIndex].blasIndex != st.grids[i].blasIndex) {
            gridsValid = false;
        }
    }
    const uint64_t wantedKey = wantsWater ? st.plan.topologyKey : 0ull;
    if (!gridsValid) {
        // A grid's BLAS died outside updateGeometry: only a full rebuild can
        // re-lay the BLAS list safely (instances still name the old indices).
        g_vulkan_rebuild_pending = true;
        st.activeGrids = 0;
        st.issue = "water grid BLAS lost; full geometry rebuild requested";
    } else if (wantedKey != st.tlasTopologyKey && m_device->hasTLAS() &&
               (wantsWater || st.activeGrids > 0)) {
        // The SET of RT bodies changed (added, removed, disabled,
        // re-slotted): rebuild the water part of the TLAS out of band.
        // Grids are re-used in place; missing ones are appended; surplus
        // ones stay in the TLAS masked out until the next full rebuild.
        drainInFlightTraces();
        m_device->waitIdle();
        for (uint32_t i = 0; i < st.activeGrids; ++i) {
            m_vkInstances[st.grids[i].tlasIndex].mask = 0u;
        }
        uint32_t live = 0;
        bool ok = !wantsWater || WaterRtState::ensureStaticMesh(*this);
        for (uint32_t i = 0; ok && wantsWater && i < st.plan.bodies.size(); ++i) {
            const auto id = st.plan.bodies[i].bodyId;
            for (size_t j = i; j < st.grids.size(); ++j) {
                if (st.grids[j].body.bodyId == id) {
                    if (j != i) {
                        std::swap(st.grids[i], st.grids[j]);
                    }
                    break;
                }
            }
            if (!WaterRtState::buildGrid(*this, i, m_vkInstances, m_instanceSources)) {
                break;
            }
            live = i + 1u;
        }
        // Surplus grids keep their (masked) instance; remember them as
        // inactive by trimming the active count only.
        st.activeGrids = live;
        st.tlasTopologyKey = live == st.plan.bodies.size() ? wantedKey : 0ull;
        rebuildTlasOutOfBand();
        ++st.tlasRebuilds;
        st.forceDisplace = true;
    } else if (gridsValid) {
        // Same set of bodies: parameters may still have changed.
        for (uint32_t i = 0; i < st.activeGrids && i < st.plan.bodies.size(); ++i) {
            st.grids[i].body = st.plan.bodies[i];
        }
    }

    // Is a prepass due? The wave textures follow (water time, layout); the
    // grids also follow the camera (snapped to one 16 m-cascade texel).
    const uint32_t fftRes = (std::max)(renderer.fftResolution(), 1u);
    const float texel = 64.0f / static_cast<float>(fftRes);
    st.origin[0] = std::floor(st.camera.x / texel) * texel;
    st.origin[1] = std::floor(st.camera.z / texel) * texel;
    const uint64_t shoreVersion = Water::WaterInteractionQueue::global().shoreFieldVersion();
    const bool waveStale = !(world.timeSeconds() == st.builtTime) ||
                           world.layoutVersion() != st.builtLayout ||
                           shoreVersion != st.builtShoreVersion;
    const bool movingGrid = std::any_of(st.plan.bodies.begin(), st.plan.bodies.end(),
        [](const auto& body) { return !body.river; });
    const bool gridStale = movingGrid && st.activeGrids > 0 &&
                           (st.forceDisplace || waveStale ||
                            !(st.origin[0] == st.builtOrigin[0]) ||
                            !(st.origin[1] == st.builtOrigin[1]));
    st.prepassDue = st.rendererReady && (waveStale || gridStale);
    st.publish(*m_device);
}

bool VulkanBackendAdapter::waterRtPrepassDue() const {
    return m_waterRt && m_waterRt->prepassDue;
}

bool VulkanBackendAdapter::recordWaterRtPrepass(VkCommandBuffer cmd) {
    if (!m_waterRt || !m_waterRt->prepassDue || cmd == VK_NULL_HANDLE || !m_device) {
        return false;
    }
    bool tlasRecorded = false;
    WaterRtState& st = *m_waterRt;
    Water::WaterVulkanRenderer& renderer = Water::WaterVulkanRenderer::forRayTracing();
    const Water::WaterWorld& world = Water::WaterWorld::global();

    // 1. This device's FFT (its own barriers order it after the other frame
    //    slot's ray tracing reads of the wave array).
    renderer.recordWaveComputePass(cmd, st.camera);
    st.builtTime = world.timeSeconds();
    st.builtLayout = world.layoutVersion();
    st.builtShoreVersion = Water::WaterInteractionQueue::global().shoreFieldVersion();

    // 2. Grid displacement + BLAS builds + TLAS rebuild.
    if (st.activeGrids > 0 && std::any_of(st.plan.bodies.begin(), st.plan.bodies.end(),
            [](const auto& body) { return !body.river; })) {
        std::vector<Water::WaterRtSurfaceTarget> targets;
        targets.reserve(st.activeGrids);
        for (uint32_t i = 0; i < st.activeGrids && i < st.grids.size(); ++i) {
            const WaterRtState::Grid& g = st.grids[i];
            if (g.body.river || !WaterRtState::gridBlasValid(*m_device, g)) {
                continue;
            }
            Water::WaterRtSurfaceTarget t;
            t.restVertices = st.restVertices.deviceAddress;
            t.positions = g.positions.deviceAddress;
            t.restXZ = g.restXZ.deviceAddress;
            t.vertexCount = st.vertexCount;
            t.body = g.body;
            targets.push_back(t);
        }
        st.displaceReady = !targets.empty() &&
            renderer.recordRtSurfacePass(cmd, st.camera, targets.data(),
                                         static_cast<uint32_t>(targets.size()));
        if (st.displaceReady) {
            // The previous trace (other slot, earlier in queue order) may
            // still traverse these BLASes and the TLAS; the TLAS scratch may
            // still be in use by an earlier build.
            VkMemoryBarrier asBar{};
            asBar.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            asBar.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                                  VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR |
                                  VK_ACCESS_SHADER_READ_BIT;
            asBar.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                                  VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
            vkCmdPipelineBarrier(cmd,
                                 VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR |
                                     VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                                 0, 1, &asBar, 0, nullptr, 0, nullptr);
            bool built = true;
            for (uint32_t i = 0; i < st.activeGrids && i < st.grids.size(); ++i) {
                const WaterRtState::Grid& g = st.grids[i];
                if (g.body.river || !WaterRtState::gridBlasValid(*m_device, g)) {
                    continue;
                }
                // The grid follows the camera (hundreds of metres per
                // second when flying): a refit of a tree built elsewhere
                // degrades fast, and a full build of ~14k triangles is
                // cheap. Force recordTriangleBLASRefit's MODE_BUILD branch.
                m_device->m_blasList[g.blasIndex].refitCount = 32u;
                built = m_device->recordTriangleBLASRefit(cmd, g.blasIndex) && built;
            }
            tlasRecorded = m_device->recordTLASRebuildInPlace(cmd);
            if (!built || !tlasRecorded) {
                st.issue = "water BLAS/TLAS rebuild could not be recorded";
            } else {
                st.builtOrigin[0] = st.origin[0];
                st.builtOrigin[1] = st.origin[1];
                st.forceDisplace = false;
            }
        } else if (st.issue.empty()) {
            st.issue = "water_rt_displace.spv unavailable: RT grid not displaced";
        }
    }
    ++st.prepassCount;
    st.lastPrepassTime = st.builtTime;
    st.prepassDue = false;
    st.publish(*m_device);
    return tlasRecorded;
}

} // namespace Backend

namespace VulkanRT {

bool VulkanDevice::recordTLASRebuildInPlace(VkCommandBuffer cmd) {
    if (cmd == VK_NULL_HANDLE || !fpCmdBuildAccelerationStructuresKHR ||
        m_tlas.accel == VK_NULL_HANDLE || !m_tlasScratchBuffer.buffer ||
        m_motionActiveInstances == 0 || m_tlasInstanceCount == 0 ||
        m_motionLastCount != m_tlasInstanceCount ||
        !canUpdateTLAS(m_tlasInstanceCount)) {
        return false;
    }
    VkAccelerationStructureGeometryInstancesDataKHR instances{};
    instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    instances.arrayOfPointers = VK_FALSE;
    instances.data.deviceAddress = m_motionActiveInstances;
    VkAccelerationStructureGeometryKHR geometry{};
    geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geometry.geometry.instances = instances;
    VkAccelerationStructureBuildGeometryInfoKHR build{};
    build.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    build.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    // Same flags as createTLAS / createGpuTLAS with allowUpdate (required by
    // canUpdateTLAS above), so the object's size and the scratch still fit.
    build.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                  VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
    build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    build.srcAccelerationStructure = VK_NULL_HANDLE;
    build.dstAccelerationStructure = m_tlas.accel;
    build.geometryCount = 1;
    build.pGeometries = &geometry;
    build.scratchData.deviceAddress = m_tlasScratchBuffer.deviceAddress;
    VkAccelerationStructureBuildRangeInfoKHR range{};
    range.primitiveCount = m_tlasInstanceCount;
    const VkAccelerationStructureBuildRangeInfoKHR* pRange = &range;
    fpCmdBuildAccelerationStructuresKHR(cmd, 1, &build, &pRange);
    VkMemoryBarrier built{};
    built.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    built.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    built.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                         VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR |
                             VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                         0, 1, &built, 0, nullptr, 0, nullptr);
    return true;
}

} // namespace VulkanRT
