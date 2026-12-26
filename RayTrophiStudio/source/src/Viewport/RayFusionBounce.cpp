#include "Backend/PreviewBakeCounters.h"
#include "Backend/VulkanBackend.h"
#include "PerfProfile.h"
#include "RayFusion/ProbeBounce.h"
#include "SpotLight.h"
#include "RayFusion/RayFusionHairBounce.h"
#include "RayFusionProbeBridge.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <unordered_map>
#include <utility>

namespace Backend {

// The Physical Sky sun is NOT a bounce light of its own. It was added here
// on 2026-09-15 after measuring a blue RayFusion ceiling against a warm RT
// one -- in a scene with NO directional light (directionals were always in
// the table below). With a directional present and sun sync on, that entry
// counted the sun twice. The sun now reaches surfaces only through a
// directional scene light, as in Vulkan RT (closesthit.rchit), and switching
// to Nishita adds one when missing (rtapi::ensureWorldSunLight).

class RayFusionBounceResources {
public:
    RayFusion::BounceStatus status;
    VulkanRT::BufferHandle buffers[4]{};  // hits, materials, lights, emissive triangles
    // ★★★★★ EMISSIVE TARAMASI ONBELLEGI. Olculdu 2026-09-15: bu tarama tek
    //   basina 8,89 ms/kare -- toplam hazirligin %96,5'i -- ve bu sahnede
    //   SIFIR emissive ucgen buluyordu. Her karede butun ucgenleri gezip
    //   "hicbiri" demenin bedeli buydu.
    // ★★★ Neden mevcut imza kapisi bunu kurtaramiyordu: o imza KURULAN
    //   dizilerin hash'i, yani onu ureten isi yapisal olarak atlayamaz.
    //   Bu kapi GIRDILERDEN kuruluyor ve is yapilmadan ONCE bakiliyor.
    std::vector<RayFusion::EmissiveTriangle> cachedEmissives;
    std::vector<uint8_t> cachedMaterialInNee;
    uint64_t emissiveInputSignature = 0;
    bool emissiveCacheValid = false;
    // Taramanin status'e yazdigi sayaclar da onbellege girer, yoksa cache
    // isabetinde SIFIRLANIRLAR ve panel "emissive yok" der -- olculmus bir
    // degeri olcumun YOKLUGUNA cevirmek tam olarak kacindigimiz hata.
    uint32_t cachedEmissiveTriangles = 0, cachedEmissiveDropped = 0;
    uint32_t cachedEmissiveSkippedIndexed = 0, cachedEmissiveRejectedTransparent = 0;
    float cachedEmissiveArea = 0.0f;
    uint64_t cachedEmissivesHash = 0;
    uint64_t uploadedHitsHash = 0; // hit table bytes currently in buffers[0]

    // Cached BounceMaterial table keyed by raw material/texture/terrain/NEE inputs.
    // HitInstance holds live GPU VkDeviceAddress pointers and must always be
    // resolved fresh via getRayFusionHitInstances() (see RayFusionSceneAS.cpp).
    std::vector<RayFusion::BounceMaterial> cachedMaterials;
    uint64_t cachedMaterialsInputSig = 0;
    uint64_t cachedMaterialsHash = 0;
    uint32_t cachedSupportedMaterials = 0;
    uint32_t cachedUnsupportedMaterials = 0;
    uint32_t cachedRejectedTextured = 0;
    uint32_t cachedRejectedTransparent = 0;
    uint32_t cachedRejectedLayered = 0;
    uint32_t cachedRejectedFlagged = 0;
    uint32_t cachedRejectedFlagBits = 0;
    uint32_t cachedHairMaterials = 0;
    bool materialsCacheValid = false;

    // Local light strengths, to tell the probe field where light changed.
    struct LightTrack {
        float position[3]{};
        float settled = 0.0f;   // strength the probes were told about
        float current = 0.0f;
        std::chrono::steady_clock::time_point since{};
        bool seen = false;
    };
    std::unordered_map<const Light*, LightTrack> lightTracks;
    std::vector<BounceLightChange> lightChanges;
};

std::vector<BounceLightChange> takeBounceLightChanges(RayFusionBounceResources& bounce) {
    return std::exchange(bounce.lightChanges, {});
}
namespace {
// 8-byte chunked FNV-1a mix (~8x faster than byte-by-byte on 1.7 MB hit tables).
uint64_t hashBytes(uint64_t h, const void* data, size_t bytes) {
    const auto* p = static_cast<const unsigned char*>(data);
    size_t i = 0;
    for (; i + 8 <= bytes; i += 8) {
        uint64_t word = 0;
        std::memcpy(&word, p + i, sizeof(word));
        h = (h ^ word) * 1099511628211ull;
    }
    for (; i < bytes; ++i) {
        h = (h ^ p[i]) * 1099511628211ull;
    }
    return h;
}
float finitePositive(float f) { return std::isfinite(f) ? std::max(f, 0.0f) : 0.0f; }

// Shorter than this is a flash (muzzle, impact): the probes would chase it and
// arrive after it is gone.
constexpr auto kLightSettleTime = std::chrono::milliseconds(80);

void trackLightChanges(RayFusionBounceResources& s,
                       const std::vector<std::shared_ptr<Light>>& lights) {
    const auto now = std::chrono::steady_clock::now();
    const bool first = s.lightTracks.empty(); // scene just opened: nothing "changed"
    for (auto& entry : s.lightTracks) entry.second.seen = false;
    const auto observe = [&](RayFusionBounceResources::LightTrack& track, float strength) {
        const auto differs = [](float a, float b) {
            return std::abs(a - b) > 0.35f * std::max(a, b) + 0.01f;
        };
        if (differs(strength, track.current)) track.since = now;
        track.current = strength;
        if (!differs(strength, track.settled) || now - track.since < kLightSettleTime) return;
        s.lightChanges.push_back({{track.position[0], track.position[1], track.position[2]},
                                  std::abs(strength - track.settled)});
        track.settled = strength;
    };
    for (const auto& light : lights) {
        if (!light || (light->type() != LightType::Point && light->type() != LightType::Spot))
            continue;
        const float strength = light->visible ? finitePositive(light->intensity) *
            (0.2126f * finitePositive(light->color.x) + 0.7152f * finitePositive(light->color.y) +
             0.0722f * finitePositive(light->color.z)) : 0.0f;
        const auto [it, added] = s.lightTracks.try_emplace(light.get());
        auto& track = it->second;
        track.seen = true;
        track.position[0] = light->position.x;
        track.position[1] = light->position.y;
        track.position[2] = light->position.z;
        if (added) {
            track.since = now;
            track.current = strength;
            if (first) track.settled = strength;
        }
        observe(track, strength);
    }
    for (auto it = s.lightTracks.begin(); it != s.lightTracks.end();) {
        if (!it->second.seen) {
            observe(it->second, 0.0f); // deleted from the scene: fades like a switch-off
            if (it->second.settled <= 0.01f) { it = s.lightTracks.erase(it); continue; }
        }
        ++it;
    }
}
}

bool VulkanBackendAdapter::setRayFusionProbeBounce(bool enabled) {
    if (!m_device || !m_device->hasHardwareRT() ||
        !m_device->getCapabilities().supportsRayQuery) return false;
    if (!m_rayFusionBounce) m_rayFusionBounce = std::make_shared<RayFusionBounceResources>();
    m_rayFusionBounce->status.requested = enabled;
    // ★★★★★ RASTER VIEWPORT'UN KAPISI `m_interactiveViewport.dirty`, ve bu
    //   satirin yoklugu 2026-09-15'te OLCULDU: `set_probe_bounce` "applied:
    //   True, requested: True" donuyor, sonra HICBIR SEY olmuyordu --
    //   `traced_publishes` 1201'de, ekran GI isimasi bes ondaliga kadar ayni,
    //   `bounce_active` False. Bir ayar uygulanmis ve kimse cizmemisti.
    //
    // ★★★★ Onceki partide bu, API katmaninda `g_ctx->start_render` ile
    //   "duzeltilmisti" -- YANLIS KOL. O bayrak yol izleyiciyi surer;
    //   raster viewport'un kendi kapisi `needsViewportRender()` ona hic
    //   bakmaz. Iki farkli "yeniden ciz" kavramini ayni isimle dusunmek,
    //   duzeltmenin kendisini gorunmez bir no-op yapti.
    //
    // ★★★ Tek kare de YETMEZ ama gerekli: alan butceyle sinirli izlendigi
    //   icin yakinsamasi cok kare surer. Onu `pump` tasiyor (pending > 0
    //   oldugu surece viewport cizmeye devam eder) -- ama pump ancak bir kare
    //   cizilip alan gecersiz kilindiktan SONRA kalkar. Bu satir o ilk kareyi
    //   uretir; zincirin geri kalani zaten calisiyordu.
    m_interactiveViewport.dirty = true;
    return true;
}

uint64_t VulkanBackendAdapter::prepareRayFusionBounce() {
    if (!m_rayFusionBounce) m_rayFusionBounce = std::make_shared<RayFusionBounceResources>();
    auto& s = *m_rayFusionBounce;
    auto& status = s.status;
    status.active = false;
    if (!m_device || !m_device->hasHardwareRT() ||
        !m_device->getCapabilities().supportsRayQuery) return 0;
    // Timed because this runs on EVERY raster frame and scales with the scene,
    // not with what the bounce is asked to do. An unmeasured per-frame cost is
    // how this path came to own the frame without appearing anywhere.
    const auto prepareStart = std::chrono::steady_clock::now();

    constexpr uint64_t kFnvOffset = 1469598103934665603ull;
    RayFusionSceneASStatus asStatus{};
    const bool asOk = getRayFusionSceneASStatus(asStatus) && asStatus.ready;

    // Faz saatleri. Tek bir toplam "pahali" der, hangi fazin kapiya ihtiyaci
    // oldugunu soylemez -- ve yanlis faza kapi koymak bayatlama uretir.
    const auto phaseInstances = std::chrono::steady_clock::now();
    // Always resolve HitInstance GPU device addresses fresh so reallocated
    // vertex/index/UV/materialId buffers can never leave a stale VkDeviceAddress
    // (which causes VK_ERROR_DEVICE_LOST / MMU fault in ray-query shaders).
    std::vector<RayFusion::HitInstance> instances;
    const bool geometryReady = getRayFusionHitInstances(instances);
    if (instances.empty()) instances.emplace_back();
    uint64_t hitsHash = hashBytes(
        kFnvOffset, instances.data(), instances.size() * sizeof(instances[0]));
    hitsHash = hashBytes(hitsHash, &geometryReady, sizeof(geometryReady));
    status.prepareInstancesMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - phaseInstances).count();

    const auto phaseEmissive = std::chrono::steady_clock::now();
    // Only Screen GI and RT reflections bind RfEmissiveTable (binding 12);
    // probe_trace_beta evaluates emissive surfaces directly on hit without
    // NEE suppression, so skip the ~1 ms per-frame emissive scan when neither
    // Screen GI nor reflections are enabled.
    const bool emissivesWanted = m_screenGiSettings.enabled ||
                                 m_reflectionSettings.enabled;
    uint64_t emissiveInputs = hashBytes(kFnvOffset,
                                        &asStatus.geometry_signature,
                                        sizeof(asStatus.geometry_signature));
    emissiveInputs = hashBytes(emissiveInputs, &asStatus.instance_signature,
                               sizeof(asStatus.instance_signature));
    uint64_t rawMaterialsHash = kFnvOffset;
    if (!m_cachedGpuMaterials.empty()) {
        rawMaterialsHash = hashBytes(
            rawMaterialsHash, m_cachedGpuMaterials.data(),
            m_cachedGpuMaterials.size() * sizeof(m_cachedGpuMaterials[0]));
    }
    if (emissivesWanted) {
        emissiveInputs = hashBytes(emissiveInputs, &rawMaterialsHash, sizeof(rawMaterialsHash));
    }
    const bool emissiveCacheHit =
        emissivesWanted && s.emissiveCacheValid && emissiveInputs == s.emissiveInputSignature;
    static const std::vector<RayFusion::EmissiveTriangle> kEmptyEmissive(1u);
    if (!emissivesWanted) {
        s.cachedMaterialInNee.assign(m_cachedGpuMaterials.size(), 0u);
        s.cachedEmissives.assign(1u, RayFusion::EmissiveTriangle{});
        s.cachedEmissivesHash = hashBytes(
            kFnvOffset, s.cachedEmissives.data(), sizeof(s.cachedEmissives[0]));
        s.emissiveCacheValid = false;
        status.emissiveTriangles = 0;
        status.emissiveDropped = 0;
        status.emissiveSkippedIndexed = 0;
        status.emissiveRejectedTransparent = 0;
        status.emissiveArea = 0.0f;
    } else if (emissiveCacheHit) {
        status.emissiveTriangles = s.cachedEmissiveTriangles;
        status.emissiveDropped = s.cachedEmissiveDropped;
        status.emissiveSkippedIndexed = s.cachedEmissiveSkippedIndexed;
        status.emissiveRejectedTransparent = s.cachedEmissiveRejectedTransparent;
        status.emissiveArea = s.cachedEmissiveArea;
    } else {
        RTPERF_FRAME_SCOPE("rayfusion.emissive_scan");
        s.cachedEmissives.clear();
        s.cachedMaterialInNee.clear();
        getRayFusionEmissiveTriangles(s.cachedEmissives, s.cachedMaterialInNee, status);
        if (s.cachedEmissives.empty()) s.cachedEmissives.emplace_back();
        s.cachedEmissivesHash = hashBytes(
            kFnvOffset, s.cachedEmissives.data(),
            s.cachedEmissives.size() * sizeof(s.cachedEmissives[0]));
        s.cachedEmissiveTriangles = status.emissiveTriangles;
        s.cachedEmissiveDropped = status.emissiveDropped;
        s.cachedEmissiveSkippedIndexed = status.emissiveSkippedIndexed;
        s.cachedEmissiveRejectedTransparent = status.emissiveRejectedTransparent;
        s.cachedEmissiveArea = status.emissiveArea;
        s.emissiveInputSignature = emissiveInputs;
        s.emissiveCacheValid = true;
    }
    const auto& emissives = s.cachedEmissives.empty() ? kEmptyEmissive : s.cachedEmissives;
    const auto& materialInNee = s.cachedMaterialInNee;
    const uint64_t emissivesHash = s.cachedEmissivesHash;
    status.emissiveCached = emissiveCacheHit;
    status.prepareEmissiveMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - phaseEmissive).count();
    const auto phaseMaterials = std::chrono::steady_clock::now();

    const uint64_t texGen = textureCacheGeneration();
    const size_t uploadedImgCount = m_uploadedImages.size();
    const VkBuffer terrainBuf = m_device->m_terrainLayerBuffer.buffer;
    const uint32_t terrainCnt = m_device->m_terrainLayerCount;
    uint64_t matInputSig = hashBytes(kFnvOffset, &rawMaterialsHash, sizeof(rawMaterialsHash));
    if (!m_cachedHairGpuMaterials.empty()) {
        matInputSig = hashBytes(
            matInputSig, m_cachedHairGpuMaterials.data(),
            m_cachedHairGpuMaterials.size() * sizeof(m_cachedHairGpuMaterials[0]));
    }
    if (!materialInNee.empty()) {
        matInputSig = hashBytes(matInputSig, materialInNee.data(), materialInNee.size());
    }
    matInputSig = hashBytes(matInputSig, &texGen, sizeof(texGen));
    matInputSig = hashBytes(matInputSig, &uploadedImgCount, sizeof(uploadedImgCount));
    matInputSig = hashBytes(matInputSig, &terrainBuf, sizeof(terrainBuf));
    matInputSig = hashBytes(matInputSig, &terrainCnt, sizeof(terrainCnt));

    if (s.materialsCacheValid && s.cachedMaterialsInputSig == matInputSig) {
        status.supportedMaterials = s.cachedSupportedMaterials;
        status.unsupportedMaterials = s.cachedUnsupportedMaterials;
        status.rejectedTextured = s.cachedRejectedTextured;
        status.rejectedTransparent = s.cachedRejectedTransparent;
        status.rejectedLayered = s.cachedRejectedLayered;
        status.rejectedFlagged = s.cachedRejectedFlagged;
        status.rejectedFlagBits = s.cachedRejectedFlagBits;
        status.hairMaterials = s.cachedHairMaterials;
    } else {
        auto& materials = s.cachedMaterials;
        materials.clear();
        materials.reserve(m_cachedGpuMaterials.size() + m_cachedHairGpuMaterials.size() + 1u);
        status.supportedMaterials = 0;
        status.unsupportedMaterials = 0;
        status.rejectedTextured = 0;
        status.rejectedTransparent = 0;
        status.rejectedLayered = 0;
        status.rejectedFlagged = 0;
        status.rejectedFlagBits = 0;
        auto textureResident = [&](uint32_t slot) {
            if (slot == 0u) return true;
            const auto found = m_uploadedImages.find(slot);
            return found != m_uploadedImages.end() && found->second.view && found->second.sampler;
        };
        for (const auto& m : m_cachedGpuMaterials) {
            RayFusion::BounceMaterial packed{};
            const uint32_t bounceAlbedo = m.paint_base_tex != 0u ? m.paint_base_tex : m.albedo_tex;
            const bool textured = m.transmission_tex != 0u ||
                !textureResident(bounceAlbedo) || !textureResident(m.emission_tex) ||
                !textureResident(m.opacity_tex) || !textureResident(m.metallic_tex) ||
                !textureResident(m.specular_tex);
            const bool cutout = (m.flags & MATERIAL_FLAGS_PREVIEW_CUTOUT) != 0u;
            const bool transparent = !std::isfinite(m.opacity) ||
                (!cutout && !(m.opacity >= 0.999f)) || !(m.transmission <= 0.001f);
            const bool thinFoliage = cutout && std::isfinite(m.subsurface_amount) &&
                std::isfinite(m.translucent) && std::isfinite(m.clearcoat);
            const bool layered = !thinFoliage && (!(m.subsurface_amount <= 0.001f) ||
                !(m.translucent <= 0.001f) || !(m.clearcoat <= 0.001f));
            constexpr uint32_t kDisqualifyingFlags =
                VulkanRT::VK_MAT_FLAG_WATER |
                VulkanRT::VK_MAT_FLAG_WATER_FFT_READY | VulkanRT::VK_MAT_FLAG_BUBBLE |
                VulkanRT::VK_MAT_FLAG_MARBLE_VOLUME | VulkanRT::VK_MAT_FLAG_WATER_LAKE |
                VulkanRT::VK_MAT_FLAG_WATER_RIVER | VulkanRT::VK_MAT_FLAG_VOLUME;
            const bool isTerrain = (m.flags & VulkanRT::VK_MAT_FLAG_TERRAIN) != 0u;
            const bool terrainReady = isTerrain && terrainBuf != VK_NULL_HANDLE && terrainCnt > 0u;
            const uint32_t disqualifying = (m.flags & kDisqualifyingFlags) |
                ((isTerrain && !terrainReady) ? VulkanRT::VK_MAT_FLAG_TERRAIN : 0u);
            const bool flagged = disqualifying != 0u;
            const bool supported = !textured && !transparent && !layered && !flagged;
            if (!supported) {
                if (textured) ++status.rejectedTextured;
                if (transparent) ++status.rejectedTransparent;
                if (layered) ++status.rejectedLayered;
                if (flagged) { ++status.rejectedFlagged; status.rejectedFlagBits |= disqualifying; }
            }
            packed.diffuse[0] = std::min(finitePositive(m.albedo_r), 1.0f);
            packed.diffuse[1] = std::min(finitePositive(m.albedo_g), 1.0f);
            packed.diffuse[2] = std::min(finitePositive(m.albedo_b), 1.0f);
            packed.diffuse[3] = supported ? 1.0f : 0.0f;
            packed.emission[0] = finitePositive(m.emission_r) * finitePositive(m.emission_strength);
            packed.emission[1] = finitePositive(m.emission_g) * finitePositive(m.emission_strength);
            packed.emission[2] = finitePositive(m.emission_b) * finitePositive(m.emission_strength);
            packed.emission[3] = std::isfinite(m.opacity) ? std::clamp(m.opacity, 0.0f, 1.0f) : 1.0f;
            packed.emissive[0] = materials.size() < materialInNee.size() &&
                materialInNee[materials.size()] ? 1.0f : 0.0f;
            packed.textures[0] = bounceAlbedo;
            packed.textures[1] = m.emission_tex;
            packed.textures[2] = textureResident(m.opacity_tex) ? m.opacity_tex : UINT32_MAX;
            packed.textures[3] = m.metallic_tex;
            packed.textures2[0] = m.specular_tex;
            packed.textures2[1] = m.flags;
            packed.textures2[2] = m.uv_wrap_mode;
            auto nonZero = [](float v) { return (std::isfinite(v) && v != 0.0f) ? v : 1.0f; };
            packed.uvScaleOffset[0] = nonZero(m.uv_scale_x);
            packed.uvScaleOffset[1] = nonZero(m.uv_scale_y);
            packed.uvScaleOffset[2] = std::isfinite(m.uv_offset_x) ? m.uv_offset_x : 0.0f;
            packed.uvScaleOffset[3] = std::isfinite(m.uv_offset_y) ? m.uv_offset_y : 0.0f;
            packed.uvTiling[0] = nonZero(m.uv_tiling_x);
            packed.uvTiling[1] = nonZero(m.uv_tiling_y);
            packed.uvTiling[2] = std::isfinite(m.uv_rotation_degrees) ? m.uv_rotation_degrees : 0.0f;
            packed.uvTiling[3] = std::clamp(m.metallic, 0.0f, 1.0f);
            packed.scalars[0] = std::clamp(finitePositive(m.specular), 0.0f, 4.0f);
            packed.scalars[1] = 0.5f;
            // Thin foliage cards transmit at least a gentle 25% of sunlit
            // canopy light downward so shaded forest floors do not crush black.
            packed.scalars[2] = thinFoliage
                ? std::clamp((std::max)(m.translucent, 0.25f), 0.0f, 1.0f)
                : 0.0f;
            packed.scalars[3] = thinFoliage ? std::clamp(m.clearcoat, 0.0f, 1.0f) : 0.0f;
            packed.textures2[3] = terrainReady ? m._terrain_layer_idx : (thinFoliage ? 1u : 0u);
            if (supported) ++status.supportedMaterials; else ++status.unsupportedMaterials;
            materials.push_back(packed);
        }
        status.hairMaterials = 0;
        if (!m_cachedHairGpuMaterials.empty()) {
            auto hairBounce = RayFusion::hairMaterialsToBounce(m_cachedHairGpuMaterials);
            for (auto& hm : hairBounce) {
                ++status.supportedMaterials;
                materials.push_back(hm);
            }
            status.hairMaterials = static_cast<uint32_t>(hairBounce.size());
        }
        if (materials.empty()) materials.emplace_back();
        s.cachedMaterialsHash = hashBytes(
            kFnvOffset, materials.data(), materials.size() * sizeof(materials[0]));
        s.cachedMaterialsInputSig = matInputSig;
        s.cachedSupportedMaterials = status.supportedMaterials;
        s.cachedUnsupportedMaterials = status.unsupportedMaterials;
        s.cachedRejectedTextured = status.rejectedTextured;
        s.cachedRejectedTransparent = status.rejectedTransparent;
        s.cachedRejectedLayered = status.rejectedLayered;
        s.cachedRejectedFlagged = status.rejectedFlagged;
        s.cachedRejectedFlagBits = status.rejectedFlagBits;
        s.cachedHairMaterials = status.hairMaterials;
        s.materialsCacheValid = true;
    }
    const auto& materials = s.cachedMaterials;
    const uint64_t materialsHash = s.cachedMaterialsHash;
    trackLightChanges(s, m_cachedLights);
    std::vector<RayFusion::BounceLight> lights;
    status.unsupportedLights = 0;
    for (const auto& light : m_cachedLights) {
        if (!light || !light->visible) continue;
        const bool directional = light->type() == LightType::Directional;
        const auto* spot = light->type() == LightType::Spot
            ? dynamic_cast<const SpotLight*>(light.get()) : nullptr;
        if ((!directional && !spot && light->type() != LightType::Point) || lights.size() >= 64u) {
            ++status.unsupportedLights;
            continue;
        }
        RayFusion::BounceLight packed{};
        packed.position[0] = light->position.x;
        packed.position[1] = light->position.y;
        packed.position[2] = light->position.z;
        packed.position[3] = directional ? 1.0f : 0.0f;
        packed.radiance[0] = finitePositive(light->color.x) * finitePositive(light->intensity);
        packed.radiance[1] = finitePositive(light->color.y) * finitePositive(light->intensity);
        packed.radiance[2] = finitePositive(light->color.z) * finitePositive(light->intensity);
        packed.direction[0] = -light->direction.x;
        packed.direction[1] = -light->direction.y;
        packed.direction[2] = -light->direction.z;
        if (spot) {
            // Type 3 as in the raster light table; cone cosines as in setLights().
            // direction is the way the light travels, unlike the directional row.
            const float outer = spot->getAngleDegrees() * (3.14159265358979323846f / 180.0f);
            const float length = light->direction.length();
            const float scale = length > 1e-6f ? 1.0f / length : 0.0f;
            packed.position[3] = 3.0f;
            packed.radiance[3] = std::cos(outer * 0.8f);
            packed.direction[0] = light->direction.x * scale;
            packed.direction[1] = light->direction.y * scale;
            packed.direction[2] = light->direction.z * scale;
            packed.direction[3] = std::cos(outer);
        }
        lights.push_back(packed);
    }
    status.instances = static_cast<uint32_t>(instances.size());
    status.materials = static_cast<uint32_t>(materials.size());
    status.lights = static_cast<uint32_t>(lights.size());
    if (lights.empty()) lights.emplace_back();
    uint64_t lightsHash = hashBytes(
        kFnvOffset, lights.data(), lights.size() * sizeof(lights[0]));
    lightsHash = hashBytes(lightsHash, &status.lights, sizeof(status.lights));
    // Gunes yonu/siddeti imzaya girer: yoksa gunes hareket ettiginde sicrama
    // tablosu bayat kalir ve dolayli isik ESKI gunesten gelmeye devam ederdi.
    uint64_t sunHash = hashBytes(
        kFnvOffset, &m_cachedWorld.nishita.sun_direction,
        sizeof(m_cachedWorld.nishita.sun_direction));
    sunHash = hashBytes(
        sunHash, &m_cachedWorld.nishita.sun_intensity,
        sizeof(m_cachedWorld.nishita.sun_intensity));
    {
        auto& counters = previewBakeCounters();
        counters.cur_bounce_hits.store(hitsHash, std::memory_order_relaxed);
        counters.cur_bounce_materials.store(materialsHash, std::memory_order_relaxed);
        counters.cur_bounce_lights.store(lightsHash, std::memory_order_relaxed);
        counters.cur_bounce_emissives.store(emissivesHash, std::memory_order_relaxed);
        counters.cur_bounce_sun.store(sunHash, std::memory_order_relaxed);
    }
    uint64_t signature = hashBytes(kFnvOffset, &hitsHash, sizeof(hitsHash));
    signature = hashBytes(signature, &materialsHash, sizeof(materialsHash));
    signature = hashBytes(signature, &lightsHash, sizeof(lightsHash));
    signature = hashBytes(signature, &status.requested, sizeof(status.requested));
    signature = hashBytes(signature, &sunHash, sizeof(sunHash));
    signature = hashBytes(signature, &emissivesHash, sizeof(emissivesHash));
    status.prepareMaterialsMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - phaseMaterials).count();
    const auto phaseUpload = std::chrono::steady_clock::now();
    status.uploadSkipped = (signature == status.signature) && s.buffers[0].buffer;
    const void* data[4] = {instances.data(), materials.data(), lights.data(), emissives.data()};
    const uint64_t bytes[4] = {instances.size() * sizeof(instances[0]), materials.size() * sizeof(materials[0]), lights.size() * sizeof(lights[0]), emissives.size() * sizeof(emissives[0])};
    if (signature != status.signature || !s.buffers[0].buffer) {
        // ★★★★ Drain ONLY when a buffer is (re)allocated (2026-11-19). It used to
        //   drain on every signature change, and the signature hashes the
        //   material table: each colour edit (and each frame a colour picker is
        //   held) waited for the in-flight viewport frame (~20 ms), throwing away
        //   the frame ring's overlap -- measured resource_drains +8 for 10 albedo
        //   sets and loop.viewport_render ~22 ms each.
        //   Destroying a buffer an in-flight frame reads is a device loss, so a
        //   reallocation still drains. Rewriting a host-visible table in place
        //   cannot fault: reads stay inside the buffer and the in-flight frame
        //   keeps its own counts (push constants); at worst that one frame's
        //   bounce light mixes the edited entry's old and new value, and the
        //   next frame (the edit marked the viewport dirty) uses the new table.
        bool reallocate = false;
        for (uint32_t i = 0; i < 4; ++i) {
            reallocate = reallocate || !s.buffers[i].buffer || s.buffers[i].size < bytes[i];
        }
        // The hit table is the exception to the in-place rule above: it holds
        // DEVICE ADDRESSES and is indexed by the TLAS customIndex. The TLAS
        // refresh is ordered on the GPU queue, this host write is not, so an
        // in-flight trace could hit the old TLAS, read another mesh's row and
        // run past the end of its buffer (device lost 2026-12-26, twice: read
        // ~20-38 KB past a live mesh buffer while NPC meshes came and went).
        // Rare: the row set changes with the mesh roster, not with motion.
        const bool hitsChanged = s.uploadedHitsHash != hitsHash;
        if (reallocate || hitsChanged) drainInteractiveViewportInFlight();
        for (uint32_t i = 0; i < 4; ++i) {
            if (!s.buffers[i].buffer || s.buffers[i].size < bytes[i]) {
                if (s.buffers[i].buffer) m_device->destroyBuffer(s.buffers[i]);
                VulkanRT::BufferCreateInfo ci;
                ci.size = bytes[i];
                ci.usage = VulkanRT::BufferUsage::STORAGE;
                ci.location = VulkanRT::MemoryLocation::CPU_TO_GPU;
                s.buffers[i] = m_device->createBuffer(ci);
            }
            if (!s.buffers[i].buffer) {
                status.ready = false;
                status.signature = 0;
                status.reason = "bounce table allocation failed";
                status.prepareMs = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - prepareStart).count();
                return 0;
            }
            m_device->uploadBuffer(s.buffers[i], data[i], bytes[i]);
        }
        s.uploadedHitsHash = hitsHash;
        status.signature = signature;
    }
    status.prepareUploadMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - phaseUpload).count();
    status.ready = geometryReady && status.materials > 0;
    if (!status.ready) {
        status.reason = "hit geometry/material table is not ready";
    } else if (status.supportedMaterials == 0u && status.materials > 0u) {
        // ★★★ The honest sentence when the slice matches nothing. "N materials
        //   unsupported" reads like a defect; what it actually means is that
        //   the bounce cannot change a single pixel of THIS scene, and that is
        //   what has to be said out loud -- otherwise enabling the checkbox
        //   produces an image identical to 1b-alpha and looks like a bug.
        status.reason = "No material in this scene is inside the 1b-beta subset, "
            "so no covered hit returns bounced light. Cutout holes still pass rays. "
            "Supported: textured opaque and thin cutout diffuse/emission.";
    } else {
        status.reason = "Textured opaque, terrain splat/macro and two-sided cutout diffuse/emission; cutout SSS approximated by diffuse, translucency by a thin diffuse lobe, coat by energy attenuation. No refractive transmission, volumes or area-light bounce.";
    }
    status.prepareMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - prepareStart).count();
    return status.requested ? status.signature : 0;
}

RayFusion::BounceStatus VulkanBackendAdapter::rayFusionBounceStatus() const {
    RayFusion::BounceStatus out =
        m_rayFusionBounce ? m_rayFusionBounce->status : RayFusion::BounceStatus{};
    // The GPU counters live with the trace resources, not with the tables --
    // they answer a different question and must not be inferred from the table
    // sizes. Merged here so one read reports both what the slice CAN shade and
    // what it ACTUALLY shaded.
    const RayFusion::BounceCounters counters = rayFusionBounceCounters();
    out.hits = counters.hits;
    out.shadedHits = counters.shaded;
    out.alphaTested = counters.alphaTested;
    out.alphaOccluded = counters.alphaPassed;
    out.backFaceShaded = counters.backFaceShaded;
    out.skippedBounceDisabled = counters.skippedBounceDisabled;
    out.rejectedUnresolved = counters.rejectedUnresolved;
    out.rejectedUnsupported = counters.rejectedUnsupported;
    out.rejectedDegenerate = counters.rejectedDegenerate;
    return out;
}
bool VulkanBackendAdapter::rayFusionBounceBuffers(VulkanRT::BufferHandle (&buffers)[4]) const {
    if (!m_rayFusionBounce) return false;
    for (uint32_t i = 0; i < 4; ++i) {
        buffers[i] = m_rayFusionBounce->buffers[i];
        if (!buffers[i].buffer) return false;
    }
    return true;
}
void VulkanBackendAdapter::destroyRayFusionBounce() {
    if (m_rayFusionBounce && m_device) {
        drainInteractiveViewportInFlight();
        for (auto& b : m_rayFusionBounce->buffers) if (b.buffer) m_device->destroyBuffer(b);
    }
    m_rayFusionBounce.reset();
}
}
