#include "FoliageWindSystem.h"
#include "../Vegetation/PlantWindClock.h"

#include "Backend/IBackend.h"
#include "Viewport/LowPowerGpuPolicy.h"
#include "HittableInstance.h"
#include "InstanceManager.h"
#include "globals.h"
#include "scene_data.h"
#include "Atmosphere/AtmosphereClimate.h"
#include "PerfProfile.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>

namespace {

struct WindSignature {
    Vec3 direction = Vec3(1.0f, 0.0f, 0.0f);
    float speed = 1.0f;
    float strength = 0.0f;
    float turbulence = 1.5f;
    float wave_size = 50.0f;
    bool use_source_profiles = false;
};

static bool nearlyEqual(float a, float b, float epsilon = 1e-3f) {
    return std::fabs(a - b) <= epsilon;
}

static bool nearlyEqualVec3(const Vec3& a, const Vec3& b, float epsilon = 1e-3f) {
    return nearlyEqual(a.x, b.x, epsilon) &&
           nearlyEqual(a.y, b.y, epsilon) &&
           nearlyEqual(a.z, b.z, epsilon);
}

} // namespace

InstanceGroup::WindSettings FoliageWindSystem::effectiveSettings(
    const InstanceGroup::WindSettings& authored) {
    if (!authored.inherit_atmosphere) return authored;
    InstanceGroup::WindSettings s = authored;
    const Vec3 wind = atmosphere::ambientWindMps();
    const float v = std::sqrt(wind.x * wind.x + wind.z * wind.z);
    const float ratio = v / InstanceGroup::kFoliageReferenceWindMps;
    if (v > 1e-4f) s.direction = Vec3(wind.x / v, 0.0f, wind.z / v);
    s.speed = authored.speed * ratio;
    s.strength = authored.strength * ratio * ratio;
    return s;
}

namespace {

static WindSignature makeSignature(const InstanceGroup::WindSettings& settings) {
    WindSignature signature;
    signature.direction = settings.direction.normalize();
    signature.speed = settings.speed;
    signature.strength = settings.strength;
    signature.turbulence = settings.turbulence;
    signature.wave_size = settings.wave_size > 0.1f ? settings.wave_size : 50.0f;
    signature.use_source_profiles = settings.use_source_profiles;
    return signature;
}

static bool sameSignature(const WindSignature& a, const WindSignature& b) {
    return nearlyEqualVec3(a.direction, b.direction) &&
           nearlyEqual(a.speed, b.speed) &&
           nearlyEqual(a.strength, b.strength) &&
           nearlyEqual(a.turbulence, b.turbulence) &&
           nearlyEqual(a.wave_size, b.wave_size) &&
           a.use_source_profiles == b.use_source_profiles;
}

static bool sourceHasCustomWindProfile(const ScatterSource::SourceSettings& settings) {
    return !nearlyEqual(settings.wind_strength_scale, 1.0f) ||
           !nearlyEqual(settings.wind_speed_scale, 1.0f) ||
           !nearlyEqual(settings.wind_turbulence_scale, 1.0f) ||
           !nearlyEqual(settings.wind_bend_limit_scale, 1.0f) ||
           !nearlyEqual(settings.wind_phase_offset, 0.0f);
}

static Vec3 estimateGroupCenter(const InstanceGroup& group) {
    const auto& source_instances = !group.initial_instances.empty() ? group.initial_instances : group.instances;
    if (source_instances.empty()) {
        return Vec3(0.0f);
    }

    Vec3 sum(0.0f);
    for (const auto& inst : source_instances) {
        sum += inst.position;
    }
    return sum / static_cast<float>(source_instances.size());
}

static void matrixToBackendTransform(const Matrix4x4& m, float out[12]) {
    out[0] = m.m[0][0];
    out[1] = m.m[0][1];
    out[2] = m.m[0][2];
    out[3] = m.m[0][3];
    out[4] = m.m[1][0];
    out[5] = m.m[1][1];
    out[6] = m.m[1][2];
    out[7] = m.m[1][3];
    out[8] = m.m[2][0];
    out[9] = m.m[2][1];
    out[10] = m.m[2][2];
    out[11] = m.m[2][3];
}

static bool backendSupportsCudaFoliage(Backend::IBackend* backend) {
    if (!backend) return false;
    return backend->getInfo().type == Backend::BackendType::OPTIX;
}

// Smooth, deterministic value noise. Adjacent tufts share a passing gust
// without storing noise tables or sampling a random number per frame.
static float gustNoise(float x, float z) {
    if (!(std::abs(x) < 9.0e18f && std::abs(z) < 9.0e18f)) {
        return 0.0f;
    }
    const auto sample = [](uint32_t a, uint32_t b) {
        uint32_t h = a * 0x8da6b343u + b * 0xd8163841u + 0x9e3779b9u;
        h ^= h >> 16;
        h *= 0x7feb352du;
        h ^= h >> 15;
        h *= 0x846ca68bu;
        h ^= h >> 16;
        return static_cast<float>(h >> 8) * (2.0f / 16777215.0f) - 1.0f;
    };
    const float ix = std::floor(x);
    const float iz = std::floor(z);
    const auto a = static_cast<uint32_t>(static_cast<int64_t>(ix));
    const auto b = static_cast<uint32_t>(static_cast<int64_t>(iz));
    const float u = x - ix;
    const float v = z - iz;
    const float sx = u * u * (3.0f - 2.0f * u);
    const float sz = v * v * (3.0f - 2.0f * v);
    const float left = sample(a, b);
    const float right = sample(a, b + 1u);
    const float low = left + sx * (sample(a + 1u, b) - left);
    const float high = right + sx * (sample(a + 1u, b + 1u) - right);
    return low + sz * (high - low);
}

// Wind LOD amplitude: 1 inside `distance`, smoothstep down to 0 at
// distance + fade. distance <= 0 disables the gate. Fading the bend (after
// limiting it) keeps storm gusts from overriding the fade. Pure function of
// camera distance, so turning the camera never changes it.
static constexpr float lodDistanceWeight(float dist, float distance, float fade) {
    if (!(distance > 0.0f)) return 1.0f;
    if (dist <= distance) return 1.0f;
    if (!(fade > 1e-4f) || dist >= distance + fade) return 0.0f;
    const float t = (dist - distance) / fade;
    return 1.0f - t * t * (3.0f - 2.0f * t);
}

// Projected height as a fraction of screen height vs. the threshold: 0 at or
// below `min_size`, 1 at twice that (smoothstep), so small plants fade rather
// than snap. min_size <= 0 disables the gate.
static constexpr float lodScreenWeight(float size, float min_size) {
    if (!(min_size > 0.0f)) return 1.0f;
    if (size <= min_size) return 0.0f;
    if (size >= 2.0f * min_size) return 1.0f;
    const float t = (size - min_size) / min_size;
    return t * t * (3.0f - 2.0f * t);
}

static_assert(lodDistanceWeight(0, 35, 10) == 1 && lodDistanceWeight(35, 35, 10) == 1 &&
              lodDistanceWeight(45, 35, 10) == 0 && lodDistanceWeight(1e9f, 0, 10) == 1);
static_assert(lodDistanceWeight(38, 35, 10) > lodDistanceWeight(42, 35, 10) &&
              lodDistanceWeight(42, 35, 10) > 0);
static_assert(lodScreenWeight(0.005f, 0.01f) == 0 && lodScreenWeight(0.02f, 0.01f) == 1 &&
              lodScreenWeight(1.0f, 0.0f) == 1);

struct WindLodCounts {
    int animated = 0;
    int skipped = 0;
    int written = 0;
};

// Legacy sinusoidal CPU motion is disabled for Vulkan raster, including far
// cards. update() returns before this path. Only the separate CUDA renderer
// can request this fallback for profiles its deformation path cannot handle.
static bool applyCpuWindToGroup(
    InstanceGroup& group,
    float time,
    const Vec3* eye,
    float vfov_degrees,
    Backend::IBackend* backend,
    WindLodCounts& counts)
{
    // One read of the authored settings, resolved against the climate.
    const InstanceGroup::WindSettings wind = FoliageWindSystem::effectiveSettings(group.wind_settings);
    if (!wind.enabled || group.instances.empty()) {
        return false;
    }

    if (group.initial_instances.empty() && !group.instances.empty()) {
        group.initial_instances = group.instances;
    }
    if (group.initial_instances.size() != group.instances.size()) {
        group.initial_instances = group.instances;
    }

    const float speed = wind.speed;
    const float strength = wind.strength;
    const float turbulence = wind.turbulence;
    const float wave = wind.wave_size > 0.1f ? wind.wave_size : 50.0f;
    const Vec3 dir = wind.direction.normalize();

    if (dir.length() < 0.001f) {
        return false;
    }

    const float max_bend_angle = 25.0f;
    // Wind LOD needs a camera; transient groups (spawned effects) keep full motion.
    const bool useLod = eye && !group.transient &&
        (wind.lod_distance > 0.0f || wind.lod_min_screen_size > 0.0f);
    const float tan_half_fov = std::tan(
        0.5f * (vfov_degrees > 1.0f ? vfov_degrees : 45.0f) * (3.14159265f / 180.0f));
    // Bounding radius per source, so the screen-size test costs one lookup per plant.
    std::vector<float> source_radius;
    if (useLod && wind.lod_min_screen_size > 0.0f) {
        source_radius.reserve(group.sources.size());
        for (const auto& src : group.sources) {
            float r = 1.0f; // unknown extent: assume a 1 m plant
            if (src.has_local_bbox) {
                const float d = 0.5f * src.local_bbox.diagonal().length();
                if (d > 1e-4f) r = d;
            }
            source_radius.push_back(r);
        }
    }
    const bool has_active_links = (group.active_hittables.size() == group.instances.size());
    bool group_changed = false;

    for (size_t i = 0; i < group.instances.size(); ++i) {
        const auto& init = group.initial_instances[i];
        auto& curr = group.instances[i];
        float weight = 1.0f;
        if (useLod) {
            const float dx = init.position.x - eye->x;
            const float dy = init.position.y - eye->y;
            const float dz = init.position.z - eye->z;
            const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
            weight = lodDistanceWeight(dist, wind.lod_distance, wind.lod_fade);
            if (weight > 0.0f && wind.lod_min_screen_size > 0.0f) {
                const size_t si = init.source_index >= 0 ? static_cast<size_t>(init.source_index) : 0;
                const float radius = si < source_radius.size() ? source_radius[si] : 1.0f;
                const float s = (std::max)((std::max)(std::fabs(init.scale.x), std::fabs(init.scale.y)),
                                           std::fabs(init.scale.z));
                const float size = radius * s / ((std::max)(dist, 1e-3f) * tan_half_fov);
                weight *= lodScreenWeight(size, wind.lod_min_screen_size);
            }
            // At rest and still beyond the gate: no evaluation, no write, so the
            // plant is not a changed caster. A plant still bent falls through with
            // weight 0 and settles to the rest pose in one final write.
            if (weight == 0.0f && curr.rotation.x == init.rotation.x &&
                curr.rotation.z == init.rotation.z) {
                ++counts.skipped;
                continue;
            }
        }
        ++counts.animated;
        const ScatterSource::SourceSettings* source_settings = nullptr;
        if (wind.use_source_profiles &&
            init.source_index >= 0 &&
            init.source_index < static_cast<int>(group.sources.size())) {
            source_settings = &group.sources[static_cast<size_t>(init.source_index)].settings;
        }

        const float source_speed = source_settings ? speed * source_settings->wind_speed_scale : speed;
        const float source_strength = source_settings ? strength * source_settings->wind_strength_scale : strength;
        const float source_turbulence = source_settings ? turbulence * source_settings->wind_turbulence_scale : turbulence;
        const float source_bend_limit = source_settings ? max_bend_angle * source_settings->wind_bend_limit_scale : max_bend_angle;
        const float source_phase_offset = source_settings ? source_settings->wind_phase_offset : 0.0f;

        const float along = (init.position.x * dir.x + init.position.z * dir.z) / wave;
        const float pos_phase = (wind.inherit_atmosphere ? -along : along) + source_phase_offset;
        const bool profiled = source_settings && wind.inherit_atmosphere;
        float t_phase = time * (profiled ? (std::min)(source_speed, 6.0f) : source_speed);
        float gust = 0.0f;
        float crosswind = 0.0f;
        if (wind.inherit_atmosphere && source_turbulence > 0.0f && source_strength > 0.0f) {
            const float across = (init.position.z * dir.x - init.position.x * dir.z) / wave;
            // Advect at group speed. Source profiles may respond at different
            // frequencies, but a patch of wind must reach them together.
            const float travel = time * (std::min)(speed, 5.0f) * 0.38f;
            const float amount = (std::min)(source_turbulence, 1.0f);
            gust = amount * gustNoise(along - travel, across);
            crosswind = amount * gustNoise(1.7f * (along - travel) + 8.3f,
                                           1.7f * across - 3.6f);
            t_phase += gust * 1.5f;
        }

        const float wave_primary = std::sin(pos_phase + t_phase);
        const float wave_secondary = std::sin(pos_phase * 2.3f + t_phase * 1.7f) * 0.35f;
        const float wave_tertiary = std::sin(pos_phase * 4.1f + t_phase * 2.9f * source_turbulence) * 0.15f;
        const float oscillation = (wave_primary + wave_secondary + wave_tertiary) / 1.5f;

        // A hard clamp after oscillation pins profiled foliage at its maximum
        // tilt in strong wind. Limit the peak first so the trough can relax.
        const float peak = profiled
            ? (std::min)(source_strength, source_bend_limit) : source_strength;
        const float response = 0.6f + oscillation * 0.4f;
        const float bend = weight * peak * std::clamp(response + 0.55f * gust, 0.0f, 1.0f);
        float local_x = dir.x;
        float local_z = dir.z;
        if (wind.inherit_atmosphere) {
            // InstanceTransform composes Y * X * Z. Undo the instance yaw
            // before applying the shared world-space wind to its local axes.
            const float yaw = init.rotation.y * (3.14159265f / 180.0f);
            const float c = std::cos(yaw);
            const float s = std::sin(yaw);
            const float lateral = 0.65f * crosswind;
            const float norm = 1.0f / std::sqrt(1.0f + lateral * lateral);
            const float world_x = (dir.x - lateral * dir.z) * norm;
            const float world_z = (dir.z + lateral * dir.x) * norm;
            local_x = c * world_x - s * world_z;
            local_z = s * world_x + c * world_z;
        }
        float final_rot_x = init.rotation.x + local_z * bend;
        float final_rot_z = init.rotation.z - local_x * bend;

        const float bend_x = final_rot_x - init.rotation.x;
        const float bend_z = final_rot_z - init.rotation.z;
        const float total_bend = std::sqrt(bend_x * bend_x + bend_z * bend_z);
        if (total_bend > source_bend_limit) {
            const float scale = source_bend_limit / total_bend;
            final_rot_x = init.rotation.x + bend_x * scale;
            final_rot_z = init.rotation.z + bend_z * scale;
        }

        if (curr.rotation.x == final_rot_x && curr.rotation.z == final_rot_z) {
            continue;
        }
        curr.rotation.x = final_rot_x;
        curr.rotation.z = final_rot_z;
        ++counts.written;

        const Matrix4x4 new_mat = curr.toMatrix();
        if (has_active_links) {
            if (auto hittable = group.active_hittables[i].lock()) {
                if (auto instance = std::dynamic_pointer_cast<HittableInstance>(hittable)) {
                    instance->setTransform(new_mat);

                    if (backend && !instance->optix_instance_ids.empty()) {
                        float packed[12];
                        matrixToBackendTransform(new_mat, packed);
                        for (int instance_id : instance->optix_instance_ids) {
                            backend->updateInstanceTransform(instance_id, packed);
                        }
                    }
                }
            }
        }

        group_changed = true;
    }

    if (group_changed) {
        group.markTransformsDirty();
    }
    return group_changed;
}

} // namespace

namespace {

std::atomic<bool> g_rasterGpuWindEnabled{true};
std::atomic<float> g_rasterGpuWindTime{0.0f};
#ifdef __ANDROID__
std::atomic<float> g_hierarchicalWindMinHeight{1.2f};
#else
std::atomic<float> g_hierarchicalWindMinHeight{0.0f};
#endif
std::atomic<bool> g_hierarchicalWindMinHeightOverride{false};

} // namespace

void FoliageWindSystem::setRasterGpuWindEnabled(bool enabled) {
    g_rasterGpuWindEnabled.store(enabled, std::memory_order_release);
}

bool FoliageWindSystem::isRasterGpuWindEnabled() {
    return g_rasterGpuWindEnabled.load(std::memory_order_acquire);
}

void FoliageWindSystem::setHierarchicalWindMinHeight(float minHeightMeters) {
    if (!std::isfinite(minHeightMeters) || minHeightMeters < 0.0f) {
        minHeightMeters = 0.0f;
    }
    g_hierarchicalWindMinHeight.store(minHeightMeters, std::memory_order_release);
    g_hierarchicalWindMinHeightOverride.store(true, std::memory_order_release);
}

float FoliageWindSystem::hierarchicalWindMinHeight() {
    if (!g_hierarchicalWindMinHeightOverride.load(std::memory_order_acquire) &&
        Backend::LowPowerGpuPolicy::instance().isCompatActive()) {
        return 1.2f;
    }
    return g_hierarchicalWindMinHeight.load(std::memory_order_acquire);
}

float FoliageWindSystem::currentWindTime() {
    const float preview = Vegetation::WindClock::frameTime.load(std::memory_order_relaxed);
    if (preview >= 0.0f) {
        return preview;
    }
    return g_rasterGpuWindTime.load(std::memory_order_acquire);
}

FoliageWindUpdateStats FoliageWindSystem::update(SceneData& scene, float time, Backend::IBackend* backend) {

    FoliageWindUpdateStats stats;
    g_rasterGpuWindTime.store(time, std::memory_order_release);
    auto& groups = InstanceManager::getInstance().getGroups();

    // Raster owns wind in the GPU plant tables. Disabling that pass must not
    // animate instance matrices on the CPU or invalidate the shared TLAS.
    // The independent CUDA renderer still needs its unsupported-profile fallback.
    if (!backendSupportsCudaFoliage(backend)) {
        if (!isRasterGpuWindEnabled()) {
            return stats;
        }
        for (const auto& group : groups) {
            if (!group.transient && group.wind_settings.enabled && !group.instances.empty()) {
                ++stats.enabled_group_count;
            }
        }
        stats.gpu_deform_applied = stats.enabled_group_count > 0;
        return stats;
    }

    bool can_use_cuda_deform = true;
    bool mixed_profiles = false;
    bool has_disabled_populated_group = false;
    bool has_custom_source_profiles = false;
    bool exceeds_gpu_budget = false;
    WindSignature shared_signature;
    bool shared_signature_initialized = false;
    const std::shared_ptr<Camera> active_camera = scene.getActiveCamera();
    const Vec3 camera_position = active_camera ? active_camera->lookfrom : Vec3(0.0f);
    bool has_camera = (active_camera != nullptr);
    int total_gpu_candidate_instances = 0;
    int shared_gpu_instance_budget = std::numeric_limits<int>::max();
    float shared_gpu_distance_budget = std::numeric_limits<float>::max();

    for (const auto& group : groups) {
        if (!group.wind_settings.enabled) {
            if (!group.instances.empty()) {
                has_disabled_populated_group = true;
                can_use_cuda_deform = false;
            }
            continue;
        }

        ++stats.enabled_group_count;
        const WindSignature signature =
            makeSignature(FoliageWindSystem::effectiveSettings(group.wind_settings));
        if (!shared_signature_initialized) {
            shared_signature = signature;
            shared_signature_initialized = true;
        } else if (!sameSignature(shared_signature, signature)) {
            mixed_profiles = true;
            can_use_cuda_deform = false;
        }

        if (!group.wind_settings.allow_gpu_deform) {
            can_use_cuda_deform = false;
        }

        shared_gpu_instance_budget = (std::min)(shared_gpu_instance_budget,
            (std::max)(group.wind_settings.gpu_deform_max_instances, 1));
        shared_gpu_distance_budget = (std::min)(shared_gpu_distance_budget,
            (std::max)(group.wind_settings.gpu_deform_max_distance, 0.0f));

        total_gpu_candidate_instances += static_cast<int>(group.instances.size());

        if (!has_camera) {
            exceeds_gpu_budget = true;
            can_use_cuda_deform = false;
        } else {
            const Vec3 group_center = estimateGroupCenter(group);
            const float distance_to_camera = (group_center - camera_position).length();
            if (distance_to_camera > shared_gpu_distance_budget) {
                exceeds_gpu_budget = true;
                can_use_cuda_deform = false;
            }
        }

        if (group.wind_settings.use_source_profiles) {
            for (const auto& source : group.sources) {
                if (sourceHasCustomWindProfile(source.settings)) {
                    has_custom_source_profiles = true;
                    can_use_cuda_deform = false;
                    break;
                }
            }
        }
    }

    if (total_gpu_candidate_instances > shared_gpu_instance_budget) {
        exceeds_gpu_budget = true;
        can_use_cuda_deform = false;
    }

    WindLodCounts lod_counts;
    const float vfov = active_camera ? active_camera->vfov : 45.0f;
    for (auto& group : groups) {
        if (applyCpuWindToGroup(group, time, has_camera ? &camera_position : nullptr,
                                vfov, backend, lod_counts)) {
            stats.any_cpu_update = true;
        }
    }
    stats.plants_animated = lod_counts.animated;
    stats.plants_skipped = lod_counts.skipped;
    stats.plants_written = lod_counts.written;
    // Counters ride the ms slot (value = plants this tick); read via perf.list.
    rtperf::recordFast("foliage_wind.plants_animated", static_cast<double>(lod_counts.animated));
    rtperf::recordFast("foliage_wind.plants_skipped", static_cast<double>(lod_counts.skipped));
    rtperf::recordFast("foliage_wind.plants_written", static_cast<double>(lod_counts.written));

    stats.used_cpu_fallback = stats.any_cpu_update;

    if (can_use_cuda_deform && shared_signature_initialized && stats.enabled_group_count > 0) {
        backend->setWindParams(
            shared_signature.direction,
            shared_signature.strength / 25.0f,
            shared_signature.speed,
            time);
        stats.gpu_deform_applied = true;
    } else if (backendSupportsCudaFoliage(backend) && (mixed_profiles || has_disabled_populated_group || has_custom_source_profiles || exceeds_gpu_budget)) {
        static bool logged_mixed_profile_warning = false;
        if (!logged_mixed_profile_warning) {
            SCENE_LOG_WARN("[FoliageWind] CUDA deform disabled because foliage groups exceed safe hero-foliage limits or do not share one safe global wind profile. CPU fallback remains active.");
            logged_mixed_profile_warning = true;
        }
    }

    return stats;
}
