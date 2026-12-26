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
#include "TriangleMesh.h"
#include "../Viewport/TreeLod.h"
#include "Viewport/TreeCardBake.h"
#include "Viewport/ScatterLodReport.h"
#include "../Viewport/PlantVertexTint.h"
#include "../Viewport/ScatterLodBounds.h"
#include "Viewport/ScatterLodSource.h"
#include "../Viewport/ScatterLodSlices.h"
#include "../Viewport/ScatterDagProbe.h"
#include "FoliageWindSystem.h"
#include "InstanceManager.h"
#include "Viewport/ScatterLod.h"
#include "Viewport/ScatterLodBuilder.h"
#include "Viewport/ScatterLodCache.h"
#include "Viewport/MeshletCache.h"
#include "Viewport/ScatterPageCache.h"
#include "Viewport/ScatterPageControls.h"
#include "globals.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>

namespace Backend {

namespace {

#include "../Viewport/ScatterPageBuild.inl"

bool isFoliage(const InstanceGroup& group) {
    return ScatterLod::foliageSource(group);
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
        src.scatterCut = {};
        if (group.transient || src.hasSkinning || src.cpuPositions.empty()) return;
    }

    // Built in every mode (also Off), so turning the chain on or editing a
    // threshold only rebinds. Only the keep fractions need a mesh rebuild.
    const ScatterLod::Resolved lod = ScatterLod::resolve(group.lod, isFoliage(group));

    // This synchronous builder borrows the owner's arrays. unordered_map inserts
    // can invalidate iterators but preserve references to the source element.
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

    const auto& matIds = src.cpuMatIds;
    ScatterLodBuilder::Input in;
    in.positions = src.cpuPositions.data();
    in.normals = src.cpuNormals.size() >= vertexCount * 3u ? src.cpuNormals.data() : nullptr;
    in.uvs = src.cpuUVs.size() >= vertexCount * 2u ? src.cpuUVs.data() : nullptr;
    in.matIds = matIds.size() >= vertexCount ? matIds.data() : nullptr;
    in.vertexCount = vertexCount;
    in.indices = indexed ? indices : nullptr;
    in.indexCount = indexed ? indexCount : 0u;
    in.foliage = isFoliage(group);
    if (!in.foliage) {
        // Unknown, cutout or multi-material assemblies keep source geometry.
        // In particular never simplify glass, fences or separate building parts.
        if (!in.matIds ||
            std::any_of(matIds.begin(),matIds.end(),
                        [&](uint32_t id) { return id != matIds.front(); })) return;
        // Material upload can follow mesh construction. Check again at binding.
        if (matIds.front() < m_cachedGpuMaterials.size()) {
            const auto& mat = m_cachedGpuMaterials[matIds.front()];
            if ((mat.flags & MATERIAL_FLAGS_PREVIEW_CUTOUT) || mat.opacity_tex ||
                !(mat.opacity >= 1.f) || mat.transmission_tex || mat.transmission != 0.f) return;
        }
    }

    const size_t sourceTris = indexed ? indexCount / 3u : vertexCount / 3u;
    // Stable across sessions (no pointers): the same source thins the same way.
    const uint32_t seed = 0x5CA77E2Du ^ static_cast<uint32_t>(sourceTris);

    std::array<std::string, 2> builtKeys{};
    std::string report = "[ScatterLod] '" + group.name + "' " + sourceMeshKey + ": " +
                         std::to_string(sourceTris) + " tris";
    if (const char* probe = std::getenv("RAYTROPHI_SCATTER_DAG_PROBE");
        probe && std::strcmp(probe, "1") == 0) {
        double stretch = 0;
        for (const auto& instance : group.instances) {
            const auto& scale = instance.scale;
            stretch = (std::max)({stretch, std::abs(double(scale.x)),
                                  std::abs(double(scale.y)), std::abs(double(scale.z))});
        }
        report += ScatterDagProbe::inspect(in, group.instances.empty() ? 1.0 : stretch);
    }
    else if (probe && std::strcmp(probe, "2") == 0) {
        auto& cut = srcIt->second.scatterCut;
        const char* draw = std::getenv("RAYTROPHI_SCATTER_CUT_DRAW");
        const bool retain = draw && std::strcmp(draw,"1")==0 && in.normals && in.uvs && in.matIds;
        const bool exact = retain && (isFoliage(group) ||
            std::any_of(matIds.begin(),matIds.end(),[&](uint32_t id) {
                return id != matIds.front() || (id < m_cachedGpuMaterials.size() &&
                       (m_cachedGpuMaterials[id].flags & MATERIAL_FLAGS_PREVIEW_CUTOUT));
            }));
        std::string detail;
        // Exact foliage produces the same triangles as the classic draw.
        // Keep the full mask comparison available in audit mode only.
        const char* audit = std::getenv("RAYTROPHI_SCATTER_CUT_CHECK");
        if (exact && !(audit && std::strcmp(audit,"1")==0)) {
            cut = {};
            report += " | source_coverage";
        }
        else if (sourceTris < 128 || sourceTris > 250000 || vertexCount > 750000)
            report += " | regroup=outside_probe_limits";
        else if (buildScatterPages(in, cut, retain, exact, detail))
            report += " | regroup_levels=" + detail + " nodes=" + std::to_string(cut.words.size()/8);
        else report += " | regroup=" + detail;
    }
    size_t previousTris = sourceTris;
    // The cache hashes the entire vertex stream, including colour-only edits.
    // Keep material classification and meshlet probes above on the plain IDs.
    const auto tinted = PlantVertexTint::lodStream(group, in.indices, matIds);
    if (!tinted.empty()) {
        in.matIds = tinted.data();
    }
    PlantCard::Plan plan;
    if (in.foliage && indices) {
        for (const auto& source : group.sources) {
            // Library trees are drawn as one joined mesh, not as their source parts.
            const auto parts = TreeCard::rasterParts(source, group);
            for (const auto& mesh : parts) {
                if (!mesh || !mesh->geometry) {
                    continue;
                }
                if (mesh->geometry->indices.data() == indices) {
                    plan = parts.size() == 1 ? PlantCard::plan(mesh) : nullptr;
                    const bool tall = source.has_local_bbox &&
                        source.local_bbox.max.y - source.local_bbox.min.y >= 3.f;
                    const bool imported = !source.asset_relative_path.empty() ||
                        !source.asset_id.starts_with("plant:");
                    in.tree = plan || (tall && imported &&
                                       sourceTris >= ScatterLod::kAutoTreeMinTriangles);
                }
            }
        }
    }
    auto sourceKey = ScatterLodCache::sourceKey(in, seed);
    if (plan) {
        for (auto word : *plan) {
            sourceKey = (sourceKey ^ word) * 1099511628211ull;
        }
    }
    ScatterLodReport::Entry entry{sourceTris, {}, plan ? "generator" : "components"};
    for (int level = 1; level <= 2; ++level) {
        if (level == 2 && lod.lod2_keep == lod.lod1_keep) {
            break;
        }
        const float keep = level == 1 ? lod.lod1_keep : lod.lod2_keep;
        ScatterLodBuilder::Output out;
        std::string why;
        const auto cacheKey = ScatterLodCache::levelKey(sourceKey, keep);
        bool cacheHit = ScatterLodCache::load(cacheKey, out);
        if (!cacheHit) {
            bool ok = plan && TreeLod::generate(in, *plan, keep, out);
            if (!ok) {
                if (plan) {
                    // The mesh no longer matches its plan. Thin it by pieces instead of
                    // drawing the full tree at every distance.
                    report += " | plan mismatch";
                    entry.kind = "components";
                    out = {};
                }
                ok = ScatterLodBuilder::build(in, keep, seed, out, &why);
            }
            if (!ok) {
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
        // Ordinary draws, RT and the shadow atlas keep the original vertex
        // cache order. Only partial draws index the second, sorted range.
        std::vector<uint32_t> drawIndices;
#if !defined(__ANDROID__)
        if (in.foliage && !out.usedSimplifier && out.indices.size() >= 2048u * 3u && out.indices.size() <= 3000000u) {
            drawIndices = out.indices;
            ScatterSlices::partition(out, m.scatterBands.data());
            if (m.scatterBands[3] > 0.f) {
                drawIndices.insert(drawIndices.end(), out.indices.begin(), out.indices.end());
            }
        }
#endif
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
        const auto& uploadIndices = drawIndices.empty() ? out.indices : drawIndices;
        m.indexBuffer = makeBuffer(uploadIndices.size() * sizeof(uint32_t),
                                   U::INDEX | U::TRANSFER_DST, uploadIndices.data());
        if (!m.indexBuffer.buffer && m.scatterBands[3] > 0.f) {
            m.scatterBands.fill(0.f);
            m.indexBuffer = makeBuffer(out.indices.size() * sizeof(uint32_t),
                                       U::INDEX | U::TRANSFER_DST, uploadIndices.data());
        }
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
        if (!tinted.empty()) {
            m.packedPlantIds = true;
            for (auto& id : out.matIds) {
                id = PlantVertexTint::material(id);
            }
        }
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
        static std::atomic<uint64_t> nextGeneration{1};
        m.shadowLodGeneration = nextGeneration.fetch_add(1, std::memory_order_relaxed);
        m.shadowOwnerRevision = src.shadowGeometryRevision;
        // Both cuts must fit the very same local box before we can bound
        // the shadow of their union with the placement's world box.
        const auto bounds = m_rasterMeshBBoxes.find(sourceMeshKey);
        if (!in.foliage && !group.transient && level == 1 && bounds != m_rasterMeshBBoxes.end() &&
            bounds->second.is_valid() && out.matIds.size() == m.vertexCount &&
            std::all_of(out.matIds.begin(), out.matIds.end(),
                        [&](uint32_t id) { return id == matIds.front(); }) &&
            std::all_of(out.positions.begin(), out.positions.end(),
                        [](float x) { return std::isfinite(x); })) {
            const auto& box = bounds->second;
            if (lo.x >= box.min.x && lo.y >= box.min.y && lo.z >= box.min.z &&
                hi.x <= box.max.x && hi.y <= box.max.y && hi.z <= box.max.z) {
                m.shadowRigidMaterial = matIds.front();
            }
        }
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
        if (group.wind_settings.enabled)
            m_foliageWindLodGeometry[key] = FoliageWindLodGeometry{out.positions, out.indices};
        builtKeys[level - 1] = key;
        entry.levels[level - 1] = out.triangles;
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
    if (ownerIt != m_rasterMeshes.end()) {
        ownerIt->second.lodMeshKeys = builtKeys;
        if (!in.foliage && builtKeys[0].empty() && builtKeys[1].empty())
            ownerIt->second.scatterCut = {};
    }
    ScatterLodReport::publish(group.id, sourceMeshKey, entry);
    SCENE_LOG_INFO(report);
}

void VulkanBackendAdapter::fillScatterLodBinding(const RasterMeshBuffer& owner,
                                                 RasterGpuCull::MeshBinding& b) const {
    if (!owner.isScatterGroup || owner.scatterLodExempt || owner.scatterGroupId < 0) return;
    const InstanceGroup* group = InstanceManager::getInstance().getGroup(owner.scatterGroupId);
    if (!group || group->transient) return;

    if (!isFoliage(*group)) {
        if (owner.cpuMatIds.empty() || owner.cpuMatIds.front() >= m_cachedGpuMaterials.size()) return;
        const auto& mat = m_cachedGpuMaterials[owner.cpuMatIds.front()];
        if ((mat.flags & MATERIAL_FLAGS_PREVIEW_CUTOUT) || mat.opacity_tex ||
            !(mat.opacity >= 1.f) || mat.transmission_tex || mat.transmission != 0.f) return;
    }
    const uint32_t ownerTris = meshTriangles(owner);
    float ownerRadius = 0.0f;
    if (ScatterLod::modeOf(group->lod) == ScatterLod::Mode::Auto) {
        ownerRadius = ScatterLod::enableAutoFit(b.autoHalfExtent);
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
        const size_t offset = (&slot == &b.lod1DrawSlot) ? 0 : 40;
        if (idx && m.indexBuffer.size >= uint64_t(m.indexCount) * 2 * sizeof(uint32_t)) {
            std::copy(m.scatterBands.begin(), m.scatterBands.end(), b.bands + offset);
        }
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
    // The binding compares the card with LOD0. A thinned LOD can already
    // cost less than the ribbon mesh. Keep that level at long distances.
    // Budget splitting has a separate fallback policy and keeps its slots.
    uint32_t lastTriangles = ownerTris;
    if (lod.lod1_px > 0.f && b.lod1DrawSlot != RasterGpuCull::kNoSlot) {
        lastTriangles = b.lod1ElementCount / 3u;
    }
    if (lod.lod2_px > 0.f) {
        if (b.lod2DrawSlot != RasterGpuCull::kNoSlot) {
            lastTriangles = b.lod2ElementCount / 3u;
        } else if (b.lod1DrawSlot != RasterGpuCull::kNoSlot) {
            lastTriangles = b.lod1ElementCount / 3u;
        }
    }
    const bool cheaperCard = (b.flags & RasterGpuCull::kFlagHasProxy) &&
                             b.proxyElementCount > 0 && b.proxyElementCount / 3u < lastTriangles;
    b.proxyPx = cheaperCard ? lod.proxy_px : 0.f;
    b.cullPx = lod.cull_px;
    // windGroup is assigned by buildFoliageWindTables, independent of LOD.
}

bool VulkanBackendAdapter::uploadMeshletToMegaBuffer(const std::string& key,
                                                     const MeshletBuilder::DagOutput& dag,
                                                     const float worldMatrix16[16]) {
    std::scoped_lock pages(m_meshletPageMutex, m_mutex);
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
    static std::atomic<uint64_t> s_uploadSerial{0};
    return m_meshletMegaBuffer->uploadDag(key, dag, worldMatrix16, ++s_uploadSerial);
}

bool VulkanBackendAdapter::setMeshletMegaBufferLive(bool enabled) {
    std::scoped_lock pages(m_meshletPageMutex, m_mutex);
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

} // namespace Backend
