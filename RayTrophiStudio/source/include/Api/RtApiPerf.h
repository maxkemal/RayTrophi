#pragma once
/*
* RtApiPerf.h - rtapi facade, rt.perf timing values.
* One of the domain slices RtApi.h was split into (docs/dev/RTAPI_HEADER_SPLIT.md):
* include only the slices you use; add new capabilities to their own slice, never
* to a catch-all header. Rules for every function: see Api/RtApiCore.h.
*/
#include "Api/RtApiResult.h"

#include <cstdint>
#include <string>
#include <vector>

namespace rtapi {

// ── rt.perf: where the time went, as values ─────────────────────────────────
//
// ★★★ A timing that only reaches the Scene Log is not a measurement this project
// can use. The single maintainer cannot sit in front of every build, and an
// agent driving the app over IPC cannot read the log at all — so the previous
// mesh profiler (MeshProfileTimer.h, macro compiled out to `((void)0)`) produced
// exactly zero readable numbers. Sections are values now.
//
// ★ Section names are stable strings written by whoever performs the work, so a
// caller reads a phase by name rather than by guessing at ordering:
//   terrain.graph.evaluate / .height / .aux_outputs / .finalize_mesh
//   terrain.mesh_fill / .create / .update / .publish_fields
//   terrain.splat_resize
//   Renderer::rebuildBVH(...) / Renderer::rebuildBackendGeometry(GPU)
//
// ★★ Reading does NOT go through the frame-loop queue (see PerfProfile.h): the
// most useful moment to ask what a build is spending its time on is while the
// UI thread is busy, and an enqueued read would wait behind that exact work.
struct PerfSection {
    std::string name;
    double   last_ms = 0.0;
    double   total_ms = 0.0;
    double   max_ms = 0.0;
    uint64_t count = 0;
    double   last_rss_delta_mb = 0.0;   // working-set delta across the scope
    double   rss_after_mb = 0.0;
    // ★ false ise iki rss alani da YOKLUKTUR, "0 MB olctum" DEGIL. Kare basina
    //   kosan bolumler (loop.*) calisma setini bilerek olcmez: olcumun kendi
    //   maliyeti olculen bolumun anlamli bir yuzdesi olurdu.
    bool     rss_measured = true;
    uint64_t seq = 0;                   // monotonic write order, newest highest
};
// Newest write first.
std::vector<PerfSection> perfSections();
bool perfSection(const std::string& name, PerfSection& out);
Result perfReset();
// Mirror completed sections into the Scene Log as well. Off by default.
Result perfSetLogging(bool enabled);
bool perfLogging();

// -- GPU kernel timing: what the solver actually spends on the device ---------
//
// ★★★ THE ROWS ABOVE MEASURE THE CPU, AND FOR THE SIMULATION THAT STOPPED
// BEING THE SAME THING. When the gas chain became device-resident the stages
// stopped calling synchronize(), so a host timer around a stage now measures
// how long it took to ENQUEUE that stage, not how long the GPU spent on it.
// The work does not disappear — it is billed to whichever later stage happens
// to synchronize. The observed shape was a body-force row reading 0.03 ms while
// the pressure row grew by the same amount, which reads like a ranking and is
// not one.
//
// These numbers come from timestamps the DEVICE writes around each dispatch,
// so they stay true wherever the submission boundary falls. Keyed by kernel
// name and summed over every dispatch since the last reset.
//
// ★ Off by default. Enable, step the frames you care about, then read with
//   reset=true. Do NOT read in the same batch as the frame that feeds it: the
//   counter you read would be the previous interval's.
struct GpuKernelTime {
    std::string kernel;
    double   ms = 0.0;      // total device time since the last reset
    uint32_t calls = 0;     // dispatches that produced `ms`
    std::vector<double> samples_ms; // Bounded samples for Player compute passes.
};
struct GpuKernelTimingReport {
    bool supported = false;   // false = the compute queue has no timestamps,
                              // which is ABSENCE, not "measured zero"
    bool enabled = false;
    std::vector<GpuKernelTime> kernels;  // descending by ms
    double total_ms = 0.0;
};
GpuKernelTimingReport gpuKernelTimings(bool reset, bool wetPaintFallback = false);
Result setGpuKernelTiming(bool enabled, bool wetPaintFallback = false);

// -- GPU memory: who holds the VRAM ------------------------------------------
//
// *** The driver's number (vram_usage_bytes) is process-wide: with a dedicated
// viewport VkDevice and a render VkDevice on one card it cannot say which of
// them is full. These are the app's own allocation records per device and per
// purpose. untracked_bytes = usage - tracked: CUDA/OptiX, simulation compute,
// the exposure meter and driver overhead live there. It is only a reading when
// vram_measured is true.
struct GpuMemoryCategory {
    std::string name;             // geometry, accel_struct, scratch, texture, render_target, other
    uint64_t device_local_bytes = 0;
    uint64_t host_bytes = 0;      // host-visible heaps (staging, readback)
    uint32_t allocations = 0;
};
struct GpuMemoryDevice {
    std::string role;             // "render" or "viewport"
    std::string backend;          // "vulkan", or the backend name when not Vulkan
    bool tracked = false;         // false: no VulkanDevice, categories are absent
    uint64_t device_local_bytes = 0;
    uint64_t host_bytes = 0;
    uint32_t allocations = 0;
    std::vector<GpuMemoryCategory> categories;
    bool compaction_supported = false;
    uint64_t compacted = 0;
    uint64_t compaction_skipped_skinned = 0;   // skinned BLAS rebuild in place; left at build size
    uint64_t compaction_failures = 0;
    uint64_t compaction_bytes_before = 0;   // of the compacted BLAS only
    uint64_t compaction_bytes_after = 0;
};
struct GpuMemoryReport {
    std::string simulation_memory_json = "{}";
    bool vram_measured = false;
    uint64_t vram_usage_bytes = 0;
    uint64_t vram_budget_bytes = 0;
    uint64_t tracked_device_local_bytes = 0;
    int64_t untracked_bytes = 0;
    bool blas_compaction_enabled = true;
    std::vector<GpuMemoryDevice> devices;
};
// Touches the backends: call on the frame-loop thread.
GpuMemoryReport gpuMemoryReport();
// Process-wide; applies to BLAS built from now on (rebuild to see the effect).
Result setBlasCompaction(bool enabled);

void initSimulationNodes();   // register types + install the attribute resolver

} // namespace rtapi
