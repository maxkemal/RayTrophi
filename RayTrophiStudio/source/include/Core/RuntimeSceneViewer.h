#pragma once

#include "Core/RuntimeProjectHost.h"
#include "Viewport/RasterFrameTelemetry.h"
#include "Core/VulkanSceneSync.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

struct SDL_Surface;
struct SDL_Texture;
class SceneHistory;
namespace Backend {
class IViewportBackend;
}

namespace AppRuntime {

// First Player scene slice: static flat meshes, materials, camera, lights and
// environment through the same project parser and Vulkan raster implementation.
// Unsupported authoring-derived systems are rejected before scene mutation.
class RuntimeSceneViewer final : public ProjectHost {
public:
    RuntimeSceneViewer(UIContext& context, SceneHistory& history);
    ~RuntimeSceneViewer() override;

    rtapi::Result openProject(const std::string& path) override;
    rtapi::Result beginOpenProjectAsync(const std::string& path) override;
    bool pollAsyncOpenProject(rtapi::Result* finished_result) override;
    bool asyncOpenInFlight() const override { return async_open_in_flight_; }
    nlohmann::json status() const override;
    nlohmann::json simulationStatus() const;
    std::uint64_t aliveParticles() const;
    static std::uint64_t scatterInstanceCount();
    bool needsFrame() const;
    bool deviceLost() const;
    void requestFrame();
    // Measurement mode: make the backend record and submit a real frame. A plain
    // requestFrame() on a converged raster frame returns without recording
    // (measured: 0 frames drawn, cpu_record 0 ms, while "continuous" was on).
    void forceRedraw();
    // Drive the shared simulation clock in live mode and apply its write-back
    // (deformed bodies, moved instances) to the raster scene. Called once per
    // Player loop iteration; a scene without simulation runtime costs nothing.
    void advanceRuntime(float dt_seconds);
    bool render(SDL_Surface* surface, SDL_Texture* texture);
    // Milliseconds of the last render() call: backend frame (GPU + readback
    // into the CPU surface) and SDL texture upload.
    double lastRenderMs() const { return last_render_ms_; }
    double lastUploadMs() const { return last_upload_ms_; }
    // Backend telemetry of the last drawn frame (CPU record, submit, slot wait).
    const Backend::RasterFrameTelemetry& lastTelemetry() const { return last_telemetry_; }
    // Frame-loop telemetry owned by the executable, reported under "loop".
    void setLoopStatus(nlohmann::json status) { loop_status_ = std::move(status); }
    bool hasScene() const {
        return scene_ready_;
    }

    bool hasFrame() const {
        return scene_ready_ && frame_available_;
    }

    rtapi::Result initializeBackend();

private:
    rtapi::Result prepareOpenState(const std::string& path);
    rtapi::Result finalizeOpenedProject(const std::string& path, bool load_ok);
    rtapi::Result prepareScene();
    void releaseBackend() noexcept;
    void rebuildDirectRtGeometry();
    bool syncRenderPresentation();

    UIContext& context_;
    SceneHistory& history_;
    Backend::IViewportBackend* backend_ = nullptr;
    bool scene_ready_ = false;
    bool direct_rt_geometry_dirty_ = true;
    unsigned direct_rt_unpublished_attempts_ = 0;
    bool frame_available_ = false;
    bool refresh_requested_ = false;
    bool default_material_used_ = false;
    uint32_t loader_api_ = 0;
    uint32_t device_api_ = 0;
    bool material_buffer_ready_ = false;
    std::string simulation_error_;
    std::uint64_t raster_refits_ = 0;
    std::uint64_t raster_rebuilds_ = 0;
    std::uint64_t raster_refit_nodes_ = 0;
    double raster_refit_total_ms_ = 0.0;
    std::uint64_t raster_transform_batches_ = 0;
    std::uint64_t direct_rt_geometry_rebuilds_ = 0;
    std::uint64_t direct_rt_blas_refit_nodes_ = 0;
    std::uint64_t direct_rt_transform_batches_ = 0;
    std::uint64_t particle_draws_ = 0;
    double last_render_ms_ = 0.0;
    // Clouds evolve on the game clock (Studio uses its timeline frame).
    float cloud_time_s_ = 0.0f;
    // Scene audio transport runs on the game clock from project open.
    double audio_time_s_ = 0.0;
    double animation_time_s_ = 0.0;
    std::uint64_t animation_ticks_ = 0;
    std::uint64_t animation_updates_ = 0;
    std::uint64_t animation_skin_sync_calls_ = 0;
    std::uint64_t audio_ticks_ = 0;
    std::uint64_t cloud_pushes_ = 0;
    std::uint64_t module_publishes_ = 0;
    std::uint64_t world_syncs_ = 0;
    CloudPushState cloud_push_{};
    double last_upload_ms_ = 0.0;
    Backend::RasterFrameTelemetry last_telemetry_{};
    nlohmann::json loop_status_ = nlohmann::json::object();
    std::uint64_t particle_uploads_ = 0;
    std::string project_path_;
    std::string error_;
    std::string last_open_error_;
    std::uint64_t scene_revision_ = 0;
    std::uint64_t frames_rendered_ = 0;
    std::uint64_t consumed_baseline_ = 0;
    std::uint64_t frame_scene_revision_ = 0;
    std::uint64_t flat_meshes_ = 0;
    std::uint64_t triangles_ = 0;
    std::uint64_t pixel_signature_ = 0;
    int width_ = 0;
    int height_ = 0;
    std::vector<std::uint32_t> framebuffer_;
    std::thread async_open_thread_;
    std::atomic<bool> async_open_done_{false};
    bool async_open_in_flight_ = false;
    bool async_open_ok_ = false;
    std::string async_open_path_;
    std::string async_open_exception_;
};

} // namespace AppRuntime
