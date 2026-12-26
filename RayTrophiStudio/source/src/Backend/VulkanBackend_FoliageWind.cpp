// ============================================================================
// VulkanBackend_FoliageWind.cpp
//
// Hierarchical foliage wind on the raster viewport:
//   * bakeFoliageWindSource   -- skeleton per scatter source (FoliageWindBake),
//                                records for its meshes, LOD levels, proxy card
//   * buildFoliageWindTables  -- plants, src -> plant, mesh -> records, and the
//                                per-binding wind group (raster_cull.comp)
//   * updateFoliageWindGroups -- per-frame effective wind of each group
//   * ensureFoliageWindDescriptors -- material preview set bindings 30/31
//
// Layout of the static table and the plant state: shaders/foliage_wind.glsl.
// ============================================================================

#include "Backend/VulkanBackend.h"
#include "../Viewport/RayFusionScatterRevision.h"
#include "../Viewport/ScatterLodSlices.h"
#include "FoliageWindSystem.h"
#include "Vegetation/PlantWind.h"
#include "InstanceManager.h"
#include "Viewport/FoliageWindBake.h"
#include "Viewport/RayFusionShoreBinding.h"
#include "globals.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace Backend {

struct VulkanBackendAdapter::FoliageWindSkeletonEntry {
    FoliageWindBake::Skeleton skel;
};

namespace {

constexpr uint32_t kNone = 0xFFFFFFFFu;
// Default height threshold lives in FoliageWindSystem::hierarchicalWindMinHeight() (1.2 m).

bool isWindFoliage(const InstanceGroup& g) {
    return !g.transient && g.wind_settings.enabled;
}

FoliageWindBake::Affine toAffine(const Matrix4x4& m) {
    FoliageWindBake::Affine a;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 4; ++c) a.m[r * 4 + c] = m.m[r][c];
    return a;
}

uint32_t fbits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
float ffrom(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint32_t hash32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// A derived level with no per-vertex data moves with the trunk only: copy the
// owner's header, drop branches and vertices.
std::vector<uint32_t> headerOnlyFrom(const std::vector<uint32_t>& owner) {
    std::vector<uint32_t> r(owner.begin(),
                            owner.begin() + (std::min<size_t>)(owner.size(), FoliageWindBake::kHeaderWords));
    r.resize(FoliageWindBake::kHeaderWords, 0u);
    r[0] = 0u;
    r[1] = 0u;
    r[10] |= FoliageWindBake::kFlagHeaderOnly;
    return r;
}

} // namespace

void VulkanBackendAdapter::bakeFoliageWindSource(const InstanceGroup& group, size_t sourceIndex,
                                                 const std::vector<FoliageWindSourceMesh>& meshes) {
    if (!isWindFoliage(group) || meshes.empty()) return;
    const bool assetOrigin = group.id < -1 ||
        (sourceIndex < group.sources.size() && group.sources[sourceIndex].asset_origin);

    // Only meshes with CPU positions take part; the key says which ones and
    // in what space, so an edited source transform re-bakes.
    std::vector<const FoliageWindSourceMesh*> used;
    std::string key = std::to_string(group.id) + "/" + std::to_string(sourceIndex);
    for (const auto& m : meshes) {
        auto it = m_rasterMeshes.find(m.meshKey);
        if (it == m_rasterMeshes.end() || it->second.cpuPositions.empty()) continue;
        used.push_back(&m);
        key += "|" + m.meshKey + "#" + std::to_string(it->second.cpuPositions.size());
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 4; ++c)
                key += "," + std::to_string(std::lround(m.toPlant.m[r][c] * 1.0e4f));
    }
    if (used.empty()) return;

    bool cached = true;
    if (assetOrigin) key += "|asset-origin";
    // Applying another seed can change every pivot without changing vertex count.
    std::shared_ptr<FoliageWindSkeletonEntry> fresh;
    auto& entry = group.id < -1 ? fresh : m_foliageWindSkeletons[key];
    if (!entry) {
        cached = false;
        std::vector<FoliageWindBake::MeshIn> in;
        for (const auto* m : used) {
            const RasterMeshBuffer& rmb = m_rasterMeshes.find(m->meshKey)->second;
            FoliageWindBake::MeshIn mi;
            mi.positions = rmb.cpuPositions.data();
            mi.vertexCount = rmb.cpuPositions.size() / 3u;
            const bool indexed = rmb.indexBuffer.buffer && rmb.indexCount > 0;
            if (indexed && m->indices && m->indexCount == rmb.indexCount) {
                mi.indices = m->indices;
                mi.indexCount = m->indexCount;
            } else if (indexed) {
                // Indexed raster mesh without its CPU index list: reading the
                // vertex order as triangles would be WRONG triangles (CLAUDE.md
                // indices rule) -- bake from positions only (every vertex its
                // own island, so everything reads as leaves/synthetic).
                mi.indices = nullptr;
                mi.indexCount = 0;
                mi.vertexCount = 0;
            }
            mi.toPlant = toAffine(m->toPlant);
            mi.assetOrigin = assetOrigin;
            in.push_back(mi);
        }
        entry = std::make_shared<FoliageWindSkeletonEntry>();
        entry->skel = FoliageWindBake::build(in);
    }
    const FoliageWindBake::Skeleton& skel = entry->skel;

    FoliageWindSourceStats st;
    st.group = group.name;
    st.group_id = group.id;
    st.source = static_cast<int>(sourceIndex);
    st.cached = cached;
    const auto& r = skel.report;
    st.mode = skel.valid ? r.mode : "invalid";
    st.meshes = static_cast<uint32_t>(r.meshes);
    st.vertices = static_cast<uint32_t>(r.vertices);
    st.islands = static_cast<uint32_t>(r.islands);
    st.leaf_islands = static_cast<uint32_t>(r.leafIslands);
    st.wood_islands = static_cast<uint32_t>(r.woodIslands);
    st.branches = static_cast<uint32_t>(r.branches);
    st.synthetic_branches = static_cast<uint32_t>(r.syntheticBranches);
    st.trunk_vertices = static_cast<uint32_t>(r.trunkVertices);
    st.branch_vertices = static_cast<uint32_t>(r.branchVertices);
    st.leaf_vertices = static_cast<uint32_t>(r.leafVertices);
    st.height = r.height;
    st.trunk_radius = r.trunkRadius;
    st.canopy_factor = r.canopyFactor;
    st.build_ms = r.buildMs;

    if (skel.valid) {
        for (size_t i = 0; i < used.size(); ++i) {
            const FoliageWindSourceMesh& m = *used[i];
            const FoliageWindBake::Affine toPlant = toAffine(m.toPlant);
            auto ownerRec = FoliageWindBake::makeRecord(
                skel, toPlant, i < skel.vertexWords.size() ? skel.vertexWords[i] : std::vector<uint32_t>{});
            if (ownerRec.empty()) continue;
            ownerRec[11] = fbits(skel.canopyFactor);
            m_foliageWindRecords[m.meshKey] = ownerRec;

            auto ownerIt = m_rasterMeshes.find(m.meshKey);
            if (ownerIt == m_rasterMeshes.end()) continue;
            for (const std::string& lodKey : ownerIt->second.lodMeshKeys) {
                if (lodKey.empty()) continue;
                auto geoIt = m_foliageWindLodGeometry.find(lodKey);
                if (geoIt == m_foliageWindLodGeometry.end()) continue;
                FoliageWindBake::MeshIn mi;
                mi.positions = geoIt->second.positions.data();
                mi.vertexCount = geoIt->second.positions.size() / 3u;
                mi.indices = geoIt->second.indices.empty() ? nullptr : geoIt->second.indices.data();
                mi.indexCount = geoIt->second.indices.size();
                mi.toPlant = toPlant;
                mi.assetOrigin = assetOrigin;
                auto rec = FoliageWindBake::makeRecord(skel, toPlant, FoliageWindBake::encodeNearest(skel, mi));
                if (!rec.empty()) {
                    rec[11] = fbits(skel.canopyFactor);
                    auto level = m_rasterMeshes.find(lodKey);
                    if (level != m_rasterMeshes.end()) {
                        ScatterSlices::windBounds(geoIt->second, rec, level->second.scatterBands.data());
                    }
                    m_foliageWindRecords[lodKey] = std::move(rec);
                    ++st.lod_records;
                }
                m_foliageWindLodGeometry.erase(geoIt);
            }
            const std::string& proxyKey = ownerIt->second.proxyMeshKey;
            if (!proxyKey.empty()) m_foliageWindRecords[proxyKey] = headerOnlyFrom(ownerRec);
        }
    }

    auto sIt = std::find_if(m_foliageWindSourceStats.begin(), m_foliageWindSourceStats.end(),
                            [&](const FoliageWindSourceStats& x) {
                                return x.group_id == st.group_id && x.source == st.source;
                            });
    if (sIt != m_foliageWindSourceStats.end()) *sIt = st;
    else m_foliageWindSourceStats.push_back(st);
    m_rasterCullBindingsDirty = true;

    SCENE_LOG_INFO("[FoliageWind] '" + group.name + "' src " + std::to_string(sourceIndex) + ": " +
                   st.mode + ", " + std::to_string(st.branches) + " branches + " +
                   std::to_string(st.synthetic_branches) + " synthetic, " +
                   std::to_string(st.leaf_islands) + " leaf islands, H " + std::to_string(st.height) +
                   (cached ? " (cached)" : ", " + std::to_string(st.build_ms) + " ms"));
}

void VulkanBackendAdapter::buildFoliageWindTables(std::vector<RasterGpuCull::MeshBinding>& bindings) {
    m_foliageWindGroupIds.clear();
    m_foliageWindPlantKeys.clear();
    m_foliageWindPlantOf.clear();
    m_foliageWindPlantInfo.clear();
    RayFusionScatter::windTables.fetch_add(1, std::memory_order_relaxed);
    m_foliageWindStaticWords.clear();
    m_foliageWindPlantCount = 0;
    m_foliageWindGrassInstances = 0;
    m_foliageWindRecordCount = 0;
    m_foliageWindHeaderOnlyRecords = 0;

    // Records of meshes that no longer exist are dropped here.
    for (auto it = m_foliageWindRecords.begin(); it != m_foliageWindRecords.end();) {
        if (m_rasterMeshes.find(it->first) == m_rasterMeshes.end()) it = m_foliageWindRecords.erase(it);
        else ++it;
    }
    if (!FoliageWindSystem::isRasterGpuWindEnabled()) return;

    const uint32_t srcCount = static_cast<uint32_t>(m_rasterInstanceBounds.size() / 4u);
    const uint32_t meshCount = static_cast<uint32_t>(bindings.size());
    std::vector<uint32_t> srcEntries(size_t(srcCount) * 2u, kNone);
    std::vector<uint32_t> meshRec(size_t(meshCount) * 4u, kNone);
    std::vector<uint32_t> records;
    std::vector<uint32_t> plantDesc;
    std::unordered_map<int, uint32_t> groupSlot;
    auto& im = InstanceManager::getInstance();

    auto append = [&](const std::vector<uint32_t>& rec) {
        const uint32_t off = static_cast<uint32_t>(records.size());
        records.insert(records.end(), rec.begin(), rec.end());
        ++m_foliageWindRecordCount;
        if (rec.size() > 10 && (rec[10] & FoliageWindBake::kFlagHeaderOnly)) ++m_foliageWindHeaderOnlyRecords;
        return off;
    };

    for (const auto& [key, mesh] : m_rasterMeshes) {
        const uint32_t ci = mesh.cullMeshIndex;
        if (ci == UINT32_MAX || ci >= meshCount) continue;
        const auto direct = mesh.scatterGroupId < -1
            ? PlantWind::lookup(mesh.scatterGroupId) : nullptr;
        if (!direct && (!mesh.isScatterGroup || mesh.scatterLodExempt || mesh.scatterGroupId < 0)) {
            continue;
        }
        const InstanceGroup* group = direct ? direct.get() : im.getGroup(mesh.scatterGroupId);
        if (!group || !isWindFoliage(*group)) continue;

        auto gs = groupSlot.find(group->id);
        if (gs == groupSlot.end()) {
            gs = groupSlot.emplace(group->id, static_cast<uint32_t>(m_foliageWindGroupIds.size())).first;
            m_foliageWindGroupIds.push_back(group->id);
        }
        bindings[ci].windGroup = gs->second;

        std::vector<uint32_t> fallback;
        const std::vector<uint32_t>* ownerRec = nullptr;
        if (auto r = m_foliageWindRecords.find(key); r != m_foliageWindRecords.end()) ownerRec = &r->second;
        if (!ownerRec) {
            // No skeleton (legacy triangle source, or bake skipped): +Y up in
            // the mesh's own space, trunk motion only.
            float lo[3] = {0, 0, 0}, hi[3] = {0, 1, 0};
            if (auto bb = m_rasterMeshBBoxes.find(key); bb != m_rasterMeshBBoxes.end() && bb->second.is_valid()) {
                lo[0] = bb->second.min.x; lo[1] = bb->second.min.y; lo[2] = bb->second.min.z;
                hi[0] = bb->second.max.x; hi[1] = bb->second.max.y; hi[2] = bb->second.max.z;
            }
            fallback = FoliageWindBake::makeHeaderOnlyRecord(lo, hi);
            ownerRec = &fallback;
        }
        meshRec[size_t(ci) * 4u + 0u] = append(*ownerRec);
        const std::string* levelKeys[3] = {&mesh.lodMeshKeys[0], &mesh.lodMeshKeys[1], &mesh.proxyMeshKey};
        for (int lv = 0; lv < 3; ++lv) {
            const std::string& lk = *levelKeys[lv];
            if (lk.empty() || m_rasterMeshes.find(lk) == m_rasterMeshes.end()) continue;
            auto r = m_foliageWindRecords.find(lk);
            meshRec[size_t(ci) * 4u + 1u + lv] =
                append(r != m_foliageWindRecords.end() ? r->second : headerOnlyFrom(*ownerRec));
        }

        // Plants: one per scatter instance, shared by all its meshes (bark +
        // leaves) so they cannot drift apart.
        const float Hl = ffrom((*ownerRec)[8]);
        const Vec3 baseL(ffrom((*ownerRec)[2]), ffrom((*ownerRec)[3]), ffrom((*ownerRec)[4]));
        const Vec3 upL(ffrom((*ownerRec)[5]), ffrom((*ownerRec)[6]), ffrom((*ownerRec)[7]));
        float canopy = ffrom((*ownerRec)[11]);
        if (!(canopy > 0.0f)) canopy = 1.0f;
        const float minHierHeight = FoliageWindSystem::hierarchicalWindMinHeight();
        for (size_t i = 0; i < mesh.instanceIndices.size(); ++i) {
            const uint32_t src = mesh.firstInstance + static_cast<uint32_t>(i);
            if (src >= srcCount) break;
            const uint32_t riIdx = mesh.instanceIndices[i];
            if (riIdx >= m_rasterInstances.size()) continue;
            const RasterInstance& ri = m_rasterInstances[riIdx];
            srcEntries[size_t(src) * 2u + 1u] = ci;
            const Matrix4x4& M = ri.transform;
            const Vec3 upW(M.m[0][0] * upL.x + M.m[0][1] * upL.y + M.m[0][2] * upL.z,
                           M.m[1][0] * upL.x + M.m[1][1] * upL.y + M.m[1][2] * upL.z,
                           M.m[2][0] * upL.x + M.m[2][1] * upL.y + M.m[2][2] * upL.z);
            const float Hw = upW.length() * Hl;
            if (!(Hw >= minHierHeight)) { ++m_foliageWindGrassInstances; continue; }
            // Copies of one directly placed plant (spawned objects) sway on their own.
            const uint32_t instance = direct ? static_cast<uint32_t>(i) : ri.scatterInstanceIndex;
            const uint64_t pkey = instance != UINT32_MAX
                ? ((uint64_t(uint32_t(group->id)) << 32) | instance)
                : ((1ull << 63) | src);
            auto pIt = m_foliageWindPlantOf.find(pkey);
            uint32_t plant;
            if (pIt == m_foliageWindPlantOf.end()) {
                plant = m_foliageWindPlantCount++;
                m_foliageWindPlantOf.emplace(pkey, plant);
                m_foliageWindPlantKeys.emplace_back(group->id, instance);
                const float bx = M.m[0][0] * baseL.x + M.m[0][1] * baseL.y + M.m[0][2] * baseL.z + M.m[0][3];
                const float bz = M.m[2][0] * baseL.x + M.m[2][1] * baseL.y + M.m[2][2] * baseL.z + M.m[2][3];
                // Natural sway frequency falls with height (tall tree ~0.3 Hz,
                // shrub ~1.3 Hz); compliance = trunk tilt at load 1, smaller
                // for tall trees, scaled by how much the crown catches.
                const float safeH = (std::max)(Hw, 0.05f);
                const float hz = (std::min)(1.8f, (std::max)(0.25f, 1.6f / std::pow(safeH, 0.6f)));
                const float compliance =
                    0.22f * (std::min)(1.6f, (std::max)(0.6f, 4.0f / safeH)) * canopy;
                const float rphase = static_cast<float>(hash32(plant * 747796405u + 1u) >> 8) *
                                     (6.2831853f / 16777216.0f);
                const uint32_t d[8] = {fbits(bx), fbits(bz), fbits(Hw), gs->second,
                                       fbits(6.2831853f * hz), fbits(compliance), 0u, fbits(rphase)};
                plantDesc.insert(plantDesc.end(), d, d + 8);
                m_foliageWindPlantInfo.insert(m_foliageWindPlantInfo.end(), {Hw, hz, compliance});
            } else {
                plant = pIt->second;
            }
            srcEntries[size_t(src) * 2u] = plant;
        }
    }
    if (m_foliageWindGroupIds.empty()) return;

    const uint32_t hdr = RasterGpuCull::kWindStaticHeaderWords;
    const uint32_t plantBase = hdr;
    const uint32_t srcBase = plantBase + static_cast<uint32_t>(plantDesc.size());
    const uint32_t meshRecBase = srcBase + static_cast<uint32_t>(srcEntries.size());
    const uint32_t recordBase = meshRecBase + static_cast<uint32_t>(meshRec.size());
    for (uint32_t& r : meshRec)
        if (r != kNone) r += recordBase;
    auto& w = m_foliageWindStaticWords;
    w.reserve(size_t(recordBase) + records.size());
    const uint32_t header[8] = {m_foliageWindPlantCount, plantBase, srcBase, srcCount,
                                meshRecBase, meshCount, 0u, 1u};
    w.insert(w.end(), header, header + 8);
    w.insert(w.end(), plantDesc.begin(), plantDesc.end());
    w.insert(w.end(), srcEntries.begin(), srcEntries.end());
    w.insert(w.end(), meshRec.begin(), meshRec.end());
    w.insert(w.end(), records.begin(), records.end());
}

void VulkanBackendAdapter::uploadFoliageWindTables() {
    if (!m_rasterGpuCull) return;
    m_rasterGpuCull->setWindStatic(m_foliageWindStaticWords, m_foliageWindPlantCount);
    m_foliageWindTablesDirty = false;
    ensureFoliageWindDescriptors(true);
}

void VulkanBackendAdapter::updateFoliageWindGroups() {
    if (!m_rasterGpuCull) return;
    std::vector<RasterGpuCull::WindGroupGPU> table(m_foliageWindGroupIds.size());
    auto& im = InstanceManager::getInstance();
    for (size_t i = 0; i < table.size(); ++i) {
        RasterGpuCull::WindGroupGPU& g = table[i];
        const int id = m_foliageWindGroupIds[i];
        const auto direct = id < -1 ? PlantWind::lookup(id) : nullptr;
        const InstanceGroup* group = direct ? direct.get() : (id < -1 ? nullptr : im.getGroup(id));
        if (!group || !isWindFoliage(*group)) { g.strength = 0.0f; g.speed = 0.0f; continue; }
        const auto& authored = group->wind_settings;
        const InstanceGroup::WindSettings eff = FoliageWindSystem::effectiveSettings(authored);
        const float h = std::sqrt(eff.direction.x * eff.direction.x + eff.direction.z * eff.direction.z);
        g.dirX = h > 1e-6f ? eff.direction.x / h : 1.0f;
        g.dirZ = h > 1e-6f ? eff.direction.z / h : 0.0f;
        g.strength = (std::max)(0.0f, eff.strength);
        g.speed = (std::max)(0.0f, eff.speed);
        g.turbulence = (std::max)(0.0f, eff.turbulence);
        g.waveSize = eff.wave_size > 0.1f ? eff.wave_size : 50.0f;
        g.trunkScale = (std::max)(0.0f, authored.trunk_bend);
        g.branchScale = (std::max)(0.0f, authored.branch_bend);
        g.leafScale = (std::max)(0.0f, authored.leaf_flutter);
        g.frequencyScale = (std::max)(0.05f, authored.sway_frequency);
    }
    m_rasterGpuCull->setWindGroups(table);
}

void VulkanBackendAdapter::ensureFoliageWindDescriptors(bool drained, bool newSet) {
    auto& vp = m_interactiveViewport;
    if (!m_device || vp.materialPreviewDescSet == VK_NULL_HANDLE) return;
    VkBuffer st = VK_NULL_HANDLE, sb = VK_NULL_HANDLE;
    if (m_rasterGpuCull) {
        st = static_cast<VkBuffer>(m_rasterGpuCull->windPlantStateBuffer());
        sb = static_cast<VkBuffer>(m_rasterGpuCull->windStaticBuffer());
    }
    if (!st || !sb) {
        if (!m_foliageWindDummy.buffer) {
            // Zero header = 0 plants, 0 src: every lookup returns at once.
            VulkanRT::BufferCreateInfo ci{};
            ci.size = 64;
            ci.usage = VulkanRT::BufferUsage::STORAGE | VulkanRT::BufferUsage::TRANSFER_DST;
            ci.location = VulkanRT::MemoryLocation::GPU_ONLY;
            m_foliageWindDummy = m_device->createBuffer(ci);
            if (!m_foliageWindDummy.buffer) return;
            const uint32_t zeros[16] = {};
            m_device->uploadBuffer(m_foliageWindDummy, zeros, sizeof(zeros), 0);
        }
        st = sb = m_foliageWindDummy.buffer;
    }
    // Binding 32 (W4a-3 wet sand, the water shore field) rides along: its view
    // appears once per device, so this rewrites the set at most once more.
    const VkDevice device = m_device->getDevice();
    const bool shoreStale =
        Backend::rayFusionShoreBindingStale(device, vp.materialPreviewDescSet, newSet);
    if (!newSet && !shoreStale && st == m_foliageWindBoundState && sb == m_foliageWindBoundStatic &&
        vp.materialPreviewDescSet == m_foliageWindBoundSet) {
        return;
    }
    // Rewriting a set a pending command buffer still uses is undefined.
    if (!newSet && !drained) drainInteractiveViewportInFlight("foliage_wind_descriptors");
    VkDescriptorBufferInfo bi[2] = {{st, 0, VK_WHOLE_SIZE}, {sb, 0, VK_WHOLE_SIZE}};
    VkWriteDescriptorSet w[2]{};
    for (uint32_t i = 0; i < 2; ++i) {
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = vp.materialPreviewDescSet;
        w[i].dstBinding = 30 + i;
        w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[i].pBufferInfo = &bi[i];
    }
    vkUpdateDescriptorSets(device, 2, w, 0, nullptr);
    if (shoreStale) {
        Backend::writeRayFusionShoreBinding(device, vp.materialPreviewDescSet);
    }
    m_foliageWindBoundState = st;
    m_foliageWindBoundStatic = sb;
    m_foliageWindBoundSet = vp.materialPreviewDescSet;
}

FoliageWindStats VulkanBackendAdapter::foliageWindStats() const {
    FoliageWindStats s;
    s.gpu_wind = FoliageWindSystem::isRasterGpuWindEnabled();
    s.active = m_rasterGpuCull && m_rasterGpuCull->windPlantCount() == m_foliageWindPlantCount &&
               !m_foliageWindStaticWords.empty() && !m_foliageWindTablesDirty;
    s.plants = m_foliageWindPlantCount;
    s.grass_instances = m_foliageWindGrassInstances;
    s.groups = static_cast<uint32_t>(m_foliageWindGroupIds.size());
    s.records = m_foliageWindRecordCount;
    s.header_only_records = m_foliageWindHeaderOnlyRecords;
    s.static_bytes = uint64_t(m_foliageWindStaticWords.size()) * 4u;
    s.sources = m_foliageWindSourceStats;
    return s;
}

void VulkanBackendAdapter::setFoliageWindProbe(uint32_t first, uint32_t count) {
    if (m_rasterGpuCull) m_rasterGpuCull->setWindProbe(first, count);
}

bool VulkanBackendAdapter::readFoliageWindProbe(std::vector<FoliageWindProbe>& out) const {
    out.clear();
    if (!m_rasterGpuCull) return false;
    std::vector<RasterGpuCull::WindProbeSample> raw;
    if (!m_rasterGpuCull->readWindProbe(raw)) return false;
    for (const auto& r : raw) {
        FoliageWindProbe p;
        p.plant = r.plant;
        if (r.plant < m_foliageWindPlantKeys.size()) {
            p.group_id = m_foliageWindPlantKeys[r.plant].first;
            p.instance = m_foliageWindPlantKeys[r.plant].second;
        }
        p.theta[0] = r.theta[0]; p.theta[1] = r.theta[1];
        p.omega[0] = r.omega[0]; p.omega[1] = r.omega[1];
        p.load = r.load; p.phase = r.phase; p.gust = r.gust; p.cross_gust = r.crossGust;
        p.force_dir[0] = r.forceDir[0]; p.force_dir[1] = r.forceDir[1];
        p.last_time = r.lastTime;
        p.initialized = r.initialized;
        if (size_t(r.plant) * 3u + 2u < m_foliageWindPlantInfo.size()) {
            p.height = m_foliageWindPlantInfo[r.plant * 3u];
            p.natural_hz = m_foliageWindPlantInfo[r.plant * 3u + 1u];
            p.compliance = m_foliageWindPlantInfo[r.plant * 3u + 2u];
        }
        out.push_back(p);
    }
    return true;
}

bool VulkanBackendAdapter::foliageWindPlant(int groupId, uint32_t instance, uint32_t& outPlant) const {
    auto it = m_foliageWindPlantOf.find((uint64_t(uint32_t(groupId)) << 32) | instance);
    if (it == m_foliageWindPlantOf.end()) return false;
    outPlant = it->second;
    return true;
}

} // namespace Backend
