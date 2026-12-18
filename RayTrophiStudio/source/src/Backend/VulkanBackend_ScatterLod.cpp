// ============================================================================
// VulkanBackend_ScatterLod.cpp
//
// Scatter LOD chain on the raster viewport (docs/dev/SCATTER_LOD_SHADOW_POLICY.md):
//   * ensureScatterLodMeshes   -- builds the thinned LOD1/LOD2 raster meshes of
//                                 one scatter source (ScatterLodBuilder)
//   * fillScatterLodBinding    -- writes the owner's LOD fields into its GPU
//                                 cull binding (raster_cull.comp)
//   * rasterCullBindingsSignature -- what the bindings depend on, so a preset
//                                 or LOD-setting edit rebuilds them
// ============================================================================

#include "Backend/VulkanBackend.h"
#include "FoliageWindSystem.h"
#include "InstanceManager.h"
#include "Viewport/ScatterLod.h"
#include "Viewport/ScatterLodBuilder.h"
#include "Viewport/ScatterLodCache.h"
#include "globals.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>

namespace Backend {

namespace {

bool isFoliage(const InstanceGroup& group) {
    return !group.transient && group.wind_settings.enabled;
}

// Template: RasterMeshBuffer is a protected nested type of the adapter.
template <class Mesh>
uint32_t meshTriangles(const Mesh& mesh) {
    return (mesh.indexBuffer.buffer && mesh.indexCount > 0) ? mesh.indexCount / 3u
                                                            : mesh.vertexCount / 3u;
}

} // namespace

uint64_t VulkanBackendAdapter::rasterCullBindingsSignature() const {
    uint64_t h = 1469598103934665603ull;
    h = (h ^ static_cast<uint64_t>(::render_settings.raster_viewport_quality_preset)) *
        1099511628211ull;
    h = (h ^ (FoliageWindSystem::isRasterGpuWindEnabled() ? 1ull : 0ull)) * 1099511628211ull;
    const float minHierH = FoliageWindSystem::hierarchicalWindMinHeight();
    uint32_t minHierBits = 0u;
    std::memcpy(&minHierBits, &minHierH, sizeof(minHierBits));
    h = (h ^ static_cast<uint64_t>(minHierBits)) * 1099511628211ull;
    for (const auto& group : InstanceManager::getInstance().getGroups()) {
        // Simulation pools come and go every frame and are LOD-exempt anyway;
        // hashing them would rebuild (and drain) the bindings every frame.
        if (group.transient) continue;
        h = ScatterLod::bindingSignature(h, group.id,
                                         ScatterLod::resolve(group.lod, isFoliage(group)));
        // Wind values are NOT hashed: the wind group table is uploaded every
        // frame (updateFoliageWindGroups), so a wind edit never rebinds. Only
        // which groups are wind foliage changes the tables.
        h = (h ^ (isFoliage(group) ? 2ull : 0ull)) * 1099511628211ull;
    }
    return h;
}

void VulkanBackendAdapter::ensureScatterLodMeshes(const std::string& sourceMeshKey,
                                                  const InstanceGroup& group,
                                                  const uint32_t* indices,
                                                  size_t indexCount) {
    auto srcIt = m_rasterMeshes.find(sourceMeshKey);
    if (srcIt == m_rasterMeshes.end()) return;
    {
        RasterMeshBuffer& src = srcIt->second;
        src.scatterGroupId = group.id;
        src.lodMeshKeys = {};
        if (group.transient || src.hasSkinning || src.cpuPositions.empty()) return;
    }

    // Built in every mode (also Off), so turning the chain on or editing a
    // threshold only rebinds. Only the keep fractions need a mesh rebuild.
    const ScatterLod::Resolved lod = ScatterLod::resolve(group.lod, isFoliage(group));

    // Copy what the builder reads: m_rasterMeshes gains entries below, and
    // although node references survive a rehash, nothing here should depend
    // on that.
    const RasterMeshBuffer& src = srcIt->second;
    const size_t vertexCount = src.cpuPositions.size() / 3u;
    const bool indexed = src.indexBuffer.buffer && src.indexCount > 0;
    if (indexed && (!indices || indexCount != src.indexCount)) {
        // The raster mesh is indexed but its CPU index list was not supplied
        // (or does not match): building from the vertex order would read
        // WRONG triangles without any error (CLAUDE.md, indices rule).
        SCENE_LOG_WARN("[ScatterLod] '" + sourceMeshKey + "': indexed source without a matching "
                       "CPU index list (" + std::to_string(indexCount) + " vs " +
                       std::to_string(src.indexCount) + "); no LOD meshes.");
        return;
    }
    if (!indexed && src.vertexCount != vertexCount) return;

    const std::vector<float> positions = src.cpuPositions;
    const std::vector<float> normals =
        src.cpuNormals.size() >= vertexCount * 3u ? src.cpuNormals : std::vector<float>{};
    const std::vector<float> uvs =
        src.cpuUVs.size() >= vertexCount * 2u ? src.cpuUVs : std::vector<float>{};
    const std::vector<uint32_t> matIds =
        src.cpuMatIds.size() >= vertexCount ? src.cpuMatIds : std::vector<uint32_t>{};

    ScatterLodBuilder::Input in;
    in.positions = positions.data();
    in.normals = normals.empty() ? nullptr : normals.data();
    in.uvs = uvs.empty() ? nullptr : uvs.data();
    in.matIds = matIds.empty() ? nullptr : matIds.data();
    in.vertexCount = vertexCount;
    in.indices = indexed ? indices : nullptr;
    in.indexCount = indexed ? indexCount : 0u;

    const size_t sourceTris = indexed ? indexCount / 3u : vertexCount / 3u;
    // Stable across sessions (no pointers): the same source thins the same way.
    const uint32_t seed = 0x5CA77E2Du ^ static_cast<uint32_t>(sourceTris);

    std::array<std::string, 2> builtKeys{};
    std::string report = "[ScatterLod] '" + group.name + "' " + sourceMeshKey + ": " +
                         std::to_string(sourceTris) + " tris";
    size_t previousTris = sourceTris;
    for (int level = 1; level <= 2; ++level) {
        const float keep = level == 1 ? lod.lod1_keep : lod.lod2_keep;
        ScatterLodBuilder::Output out;
        std::string why;
        const std::uint64_t cacheKey = ScatterLodCache::computeKey(in, keep, seed);
        bool cacheHit = ScatterLodCache::load(cacheKey, out);
        if (!cacheHit) {
            if (!ScatterLodBuilder::build(in, keep, seed, out, &why)) {
                report += " | lod" + std::to_string(level) + " none (" + why + ", " +
                          std::to_string(out.components) + " comps)";
                if (why != "no_saving" && why != "qem_no_saving") break;
                continue;
            }
            ScatterLodCache::save(cacheKey, out);
        }
        if (out.triangles > static_cast<size_t>(ScatterLodBuilder::kMaxTriangleRatio *
                                                static_cast<float>(previousTris))) {
            report += " | lod" + std::to_string(level) + " none (no_saving_vs_previous)";
            continue;
        }

        RasterMeshBuffer m;
        m.vertexCount = static_cast<uint32_t>(out.positions.size() / 3u);
        auto makeBuffer = [&](size_t bytes, VulkanRT::BufferUsage usage, const void* data) {
            VulkanRT::BufferCreateInfo ci{};
            ci.size = bytes;
            ci.usage = usage;
            ci.location = VulkanRT::MemoryLocation::GPU_ONLY;
            ci.initialData = nullptr;
            ci.category = VulkanRT::VramCategory::Geometry;
            VulkanRT::BufferHandle handle = m_device->createBuffer(ci);
            if (handle.buffer) m_device->uploadBuffer(handle, data, bytes, 0);
            return handle;
        };
        using U = VulkanRT::BufferUsage;
        m.vertexBuffer = makeBuffer(out.positions.size() * sizeof(float),
                                    U::VERTEX | U::TRANSFER_DST | U::STORAGE, out.positions.data());
        m.normalBuffer = makeBuffer(out.normals.size() * sizeof(float),
                                    U::VERTEX | U::TRANSFER_DST | U::STORAGE, out.normals.data());
        if (out.uvs.size() == static_cast<size_t>(m.vertexCount) * 2u)
            m.uvBuffer = makeBuffer(out.uvs.size() * sizeof(float), U::VERTEX | U::TRANSFER_DST,
                                    out.uvs.data());
        if (out.matIds.size() == m.vertexCount)
            m.matIdBuffer = makeBuffer(out.matIds.size() * sizeof(uint32_t),
                                       U::VERTEX | U::TRANSFER_DST, out.matIds.data());
        m.indexBuffer = makeBuffer(out.indices.size() * sizeof(uint32_t),
                                   U::INDEX | U::TRANSFER_DST, out.indices.data());
        if (!m.vertexBuffer.buffer || !m.normalBuffer.buffer || !m.indexBuffer.buffer) {
            destroyRasterMesh(m);
            report += " | lod" + std::to_string(level) + " none (buffer_alloc)";
            break;
        }
        m.indexCount = static_cast<uint32_t>(out.indices.size());
        m.isScatterProxy = true;
        m.scatterLodLevel = static_cast<uint8_t>(level);
        m.scatterLodOwnerKey = sourceMeshKey;
        // Material coverage/transmission gates read the CPU material IDs.
        m.cpuMatIds = out.matIds;
        m.materialUsage.invalidate();
        m.matIdsHashValid = false;

        Vec3 lo(1e18f, 1e18f, 1e18f), hi(-1e18f, -1e18f, -1e18f);
        for (size_t i = 0; i + 2 < out.positions.size(); i += 3) {
            lo.x = (std::min)(lo.x, out.positions[i]);
            lo.y = (std::min)(lo.y, out.positions[i + 1]);
            lo.z = (std::min)(lo.z, out.positions[i + 2]);
            hi.x = (std::max)(hi.x, out.positions[i]);
            hi.y = (std::max)(hi.y, out.positions[i + 1]);
            hi.z = (std::max)(hi.z, out.positions[i + 2]);
        }
        const std::string key = sourceMeshKey + "::lod" + std::to_string(level);
        m_rasterMeshBBoxes[key] = AABB(lo, hi);
        // Different scatter groups can share one source mesh. The rebuild
        // drains the device before visiting groups. A plain move assignment
        // here would orphan the first group's raw Vulkan handles.
        auto [slot, inserted] = m_rasterMeshes.try_emplace(key);
        if (!inserted) {
            destroyRasterMesh(slot->second);
        }
        slot->second = std::move(m);
        // The wind bake reads the thinned geometry once (nearest-vertex
        // transfer of the owner's skeleton), then drops it.
        if (isFoliage(group))
            m_foliageWindLodGeometry[key] = FoliageWindLodGeometry{out.positions, out.indices};
        builtKeys[level - 1] = key;
        previousTris = out.triangles;

        char buf[192];
        const char* kind = out.usedSimplifier ? "qem" : "thin";
        const char* srcTag = cacheHit ? ", cache" : "";
        std::snprintf(buf, sizeof(buf), " | lod%d %zu tris (%s%s, %zu/%zu comps, keep %.2f, widen %.2f)",
                      level, out.triangles, kind, srcTag, out.keptComponents, out.components,
                      static_cast<double>(out.keptAreaShare), static_cast<double>(out.widen));
        report += buf;
    }

    auto ownerIt = m_rasterMeshes.find(sourceMeshKey);
    if (ownerIt != m_rasterMeshes.end()) ownerIt->second.lodMeshKeys = builtKeys;
    SCENE_LOG_INFO(report);
}

void VulkanBackendAdapter::fillScatterLodBinding(const RasterMeshBuffer& owner,
                                                 RasterGpuCull::MeshBinding& b) const {
    if (!owner.isScatterGroup || owner.scatterLodExempt || owner.scatterGroupId < 0) return;
    const InstanceGroup* group = InstanceManager::getInstance().getGroup(owner.scatterGroupId);
    if (!group || group->transient) return;

    const uint32_t ownerTris = meshTriangles(owner);
    float ownerRadius = 0.0f;
    for (const auto& [k, m] : m_rasterMeshes) {
        if (&m == &owner) {
            auto bbIt = m_rasterMeshBBoxes.find(k);
            if (bbIt != m_rasterMeshBBoxes.end() && bbIt->second.is_valid()) {
                const Vec3 ext = bbIt->second.max - bbIt->second.min;
                ownerRadius = 0.5f * std::sqrt(ext.x * ext.x + ext.y * ext.y + ext.z * ext.z);
            }
            break;
        }
    }
    const ScatterLod::Resolved lod =
        ScatterLod::resolve(group->lod, isFoliage(*group), ownerTris, ownerRadius);
    if (!lod.enabled) return;

    auto level = [&](const std::string& key, uint32_t& slot, uint32_t& elements,
                     uint32_t& flags, uint32_t& outBase) {
        if (key.empty()) return;
        auto it = m_rasterMeshes.find(key);
        if (it == m_rasterMeshes.end()) return;
        const RasterMeshBuffer& m = it->second;
        if (m.cullDrawSlot == UINT32_MAX || !m.vertexBuffer.buffer) return;
        // Never demote to a level that costs as much as the source.
        if (meshTriangles(m) >= ownerTris) return;
        const bool idx = m.indexBuffer.buffer && m.indexCount > 0;
        slot = m.cullDrawSlot;
        elements = idx ? m.indexCount : m.vertexCount;
        flags = idx ? RasterGpuCull::kFlagIndexed : 0u;
        outBase = m.cullOutBase;
    };
    level(owner.lodMeshKeys[0], b.lod1DrawSlot, b.lod1ElementCount, b.lod1Flags, b.lod1OutBase);
    level(owner.lodMeshKeys[1], b.lod2DrawSlot, b.lod2ElementCount, b.lod2Flags, b.lod2OutBase);

    b.flags |= RasterGpuCull::kFlagScreenLod;
    b.lod1Px = lod.lod1_px;
    b.lod2Px = lod.lod2_px;
    // The proxy card answers proxy_px only when the binding already carries a
    // usable (cheaper) proxy; rebuildRasterCullBindings decided that.
    b.proxyPx = (b.flags & RasterGpuCull::kFlagHasProxy) ? lod.proxy_px : 0.0f;
    b.cullPx = lod.cull_px;
    // windGroup is assigned by buildFoliageWindTables, independent of LOD.
}

bool VulkanBackendAdapter::uploadMeshletToMegaBuffer(const std::string& key,
                                                     const MeshletBuilder::DagOutput& dag,
                                                     const float worldMatrix16[16]) {
    if (!m_device) return false;
    if (!m_meshletMegaBuffer) {
        m_meshletMegaBuffer = std::make_unique<MeshletMegaBuffer>();
    }
    std::string shaderDir = "shaders";
    if (!std::filesystem::exists(shaderDir + "/meshlet_cull.spv")) {
        if (std::filesystem::exists("source/shaders/meshlet_cull.spv")) {
            shaderDir = "source/shaders";
        } else if (std::filesystem::exists("../shaders/meshlet_cull.spv")) {
            shaderDir = "../shaders";
        }
    }
    if (!m_meshletMegaBuffer->ensure(*m_device, shaderDir, 128u)) {
        return false;
    }
    static uint64_t s_uploadSerial = 0;
    return m_meshletMegaBuffer->uploadDag(key, dag, worldMatrix16, ++s_uploadSerial);
}

bool VulkanBackendAdapter::setMeshletMegaBufferLive(bool enabled) {
    if (!m_meshletMegaBuffer) {
        if (!enabled) return true;
        if (!m_device) return false;
        m_meshletMegaBuffer = std::make_unique<MeshletMegaBuffer>();
        std::string shaderDir = "shaders";
        if (!std::filesystem::exists(shaderDir + "/meshlet_cull.spv")) {
            if (std::filesystem::exists("source/shaders/meshlet_cull.spv")) {
                shaderDir = "source/shaders";
            } else if (std::filesystem::exists("../shaders/meshlet_cull.spv")) {
                shaderDir = "../shaders";
            }
        }
        if (!m_meshletMegaBuffer->ensure(*m_device, shaderDir, 128u)) {
            return false;
        }
    }
    m_meshletMegaBuffer->setLiveDrawEnabled(enabled);
    return true;
}

bool VulkanBackendAdapter::setMeshletVisBufferMode(const std::string& mode) {
    bool ok = false;
    const VisBufferMode parsed = MeshletVisibilityBuffer::parseMode(mode, &ok);
    if (!ok) return false;
    if (!m_meshletVisBuffer) {
        if (parsed == VisBufferMode::Off) return true;
        m_meshletVisBuffer = std::make_unique<MeshletVisibilityBuffer>();
    }
    m_meshletVisBuffer->setMode(parsed);
    return true;
}

} // namespace Backend
