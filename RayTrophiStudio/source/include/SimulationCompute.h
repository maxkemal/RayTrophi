#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace RayTrophiSim {

enum class ComputeBackendType {
    CPU,
    CUDA,
    VulkanCompute
};

enum class ComputeBufferUsage : uint32_t {
    None = 0u,
    Storage = 1u << 0,
    Upload = 1u << 1,
    Download = 1u << 2,
    Uniform = 1u << 3,
    ReadOnly = 1u << 4,
    ReadWrite = 1u << 5,
    // Phase 3d zero-copy: also usable as RT acceleration-structure build input
    // (vertex/index) on a backend sharing the RT VkDevice. Adds the accel-input +
    // vertex + shader-device-address usages and an address-capable allocation so the
    // RT backend can build a BLAS straight from this buffer (no host round-trip).
    AccelInput = 1u << 6,
    Indirect = 1u << 7
};

ComputeBufferUsage operator|(ComputeBufferUsage lhs, ComputeBufferUsage rhs);
ComputeBufferUsage operator&(ComputeBufferUsage lhs, ComputeBufferUsage rhs);
ComputeBufferUsage& operator|=(ComputeBufferUsage& lhs, ComputeBufferUsage rhs);
bool hasComputeBufferUsage(ComputeBufferUsage usage, ComputeBufferUsage flag);

struct ComputeBufferDesc {
    std::string debug_name;
    std::size_t size_bytes = 0;
    ComputeBufferUsage usage = ComputeBufferUsage::Storage;
};

struct ComputeBufferHandle {
    uint64_t id = 0;
    ComputeBackendType backend = ComputeBackendType::CPU;

    bool valid() const { return id != 0; }
};

struct ComputeDispatchSize {
    uint32_t groups_x = 1;
    uint32_t groups_y = 1;
    uint32_t groups_z = 1;
};

// One compute kernel invocation: a backend-resolved kernel name, the thread-group
// counts, the storage buffers bound by slot index, and a small push-constant blob
// (the kernel parameters). The CUDA / Vulkan-compute backends resolve `kernel` to
// a registered launcher; the CPU backend leaves dispatch unimplemented (the CPU
// solver runs its own direct path instead).
struct ComputeDispatch {
    const char* kernel = nullptr;
    ComputeDispatchSize groups;
    const ComputeBufferHandle* buffers = nullptr;
    std::size_t buffer_count = 0;
    const void* constants = nullptr;
    std::size_t constants_size = 0;
    // Optional GPU timestamp row. Pipeline lookup still uses kernel.
    const char* timing_label = nullptr;
    // When present, three uint32_t group counts replace groups.
    ComputeBufferHandle indirect_groups;
    std::size_t indirect_offset = 0;
};

// ── GPU kernel timing (timestamp queries) ───────────────────────────────────
//
// ★★★ WHY THIS EXISTS. Once the solver stages stopped calling synchronize()
// after every dispatch, the CPU-side timers around them stopped measuring GPU
// work and started measuring ENQUEUE time. The symptom was a body-force row
// reporting 0.03 ms while the work itself had simply moved into whichever later
// row happened to synchronize. Totals stayed honest; per-stage rows became
// incomparable, which is worse than having no rows at all because they still
// look like a ranking. A GPU timestamp is taken by the device around the
// dispatch itself, so it stays true no matter where the submission boundary is.
//
// Accumulates per kernel name across every submission while enabled; the caller
// reads and clears. `calls` is the dispatch count that produced `ms`.
struct GpuKernelTiming {
    std::string kernel;
    double      ms    = 0.0;
    uint32_t    calls = 0;
    std::vector<double> samples_ms;
};

struct ComputeBackendCaps {
    bool available = false;
    bool supports_async = false;
    bool supports_shared_graphics_interop = false;
    std::size_t max_storage_buffer_bytes = 0;
    uint32_t max_threads_per_group = 1;
};

struct ComputeMemoryAllocation {
    std::string name;
    uint64_t requested_bytes = 0;
    uint64_t allocation_bytes = 0;
    bool device_local = false;
    bool host_visible = false;
};

struct ComputeMemoryReport {
    bool supported = false;
    uint64_t requested_bytes = 0;
    uint64_t allocation_bytes = 0;
    uint64_t device_local_bytes = 0;
    std::vector<ComputeMemoryAllocation> buffers;
};

class ISimulationComputeBackend {
public:
    virtual ~ISimulationComputeBackend() = default;

    virtual ComputeBackendType type() const = 0;
    virtual const char* name() const = 0;
    virtual ComputeBackendCaps caps() const = 0;

    virtual ComputeBufferHandle createBuffer(const ComputeBufferDesc& desc) = 0;
    virtual bool destroyBuffer(ComputeBufferHandle handle) = 0;
    virtual bool resizeBuffer(ComputeBufferHandle handle, std::size_t size_bytes) = 0;
    virtual std::size_t getBufferSize(ComputeBufferHandle handle) const = 0;

    virtual bool uploadBuffer(ComputeBufferHandle handle,
                              const void* data,
                              std::size_t size_bytes,
                              std::size_t dst_offset_bytes = 0) = 0;
    virtual bool downloadBuffer(ComputeBufferHandle handle,
                                void* data,
                                std::size_t size_bytes,
                                std::size_t src_offset_bytes = 0) const = 0;

    virtual void beginFrame(uint64_t frame_index) { (void)frame_index; }
    virtual void endFrame() {}
    // A frame owner that submits once at the end of ITS frame (submitAsync)
    // asks endFrame() to leave the recording open, so the simulation step and
    // the work recorded after it (wet paint) go out as ONE submission. On a
    // single queue a second submission's host wait would sit behind the render
    // frame queued ahead of it. Default: no-op (endFrame keeps its behaviour).
    virtual void setDeferFrameSubmit(bool defer) { (void)defer; }
    virtual void synchronize() {}

    // Transfer batching. Between begin/end, uploadBuffer/downloadBuffer MAY be
    // deferred by the backend (single submission at end); downloaded data is
    // only valid after endTransferBatch() returns true. Defaults are no-ops so
    // immediate backends (CPU/CUDA — where every copy is already cheap) keep
    // their semantics. The Vulkan backend uses this to collapse N staged
    // copies (each a vkQueueSubmit + fence wait) into one submission.
    virtual void beginTransferBatch() {}
    virtual bool endTransferBatch() { return true; }

    // Delayed readback (2026-11-18). submitWithReadback records a copy of
    // [offset, offset + size) of `handle` after everything recorded so far,
    // hands the work to the queue WITHOUT waiting and returns a ticket.
    // collectReadback copies those bytes out once that submission completed:
    // false while it still runs (wait = false) or for an unknown ticket; a
    // ticket is collected once. Ticket 0 = unsupported or failed: the caller
    // takes synchronize() + downloadBuffer() instead (the CPU/CUDA default).
    // Why: on a single-queue device a synchronize() waits for the RENDER frame
    // queued ahead of it; read one frame later the result is already there.
    virtual uint64_t submitWithReadback(ComputeBufferHandle handle, std::size_t size_bytes,
                                        std::size_t src_offset_bytes) {
        (void)handle; (void)size_bytes; (void)src_offset_bytes;
        return 0;
    }
    virtual bool collectReadback(uint64_t ticket, void* data, std::size_t size_bytes, bool wait) {
        (void)ticket; (void)data; (void)size_bytes; (void)wait;
        return false;
    }
    // Hands the recorded work to the queue without waiting for it (a consumer
    // on the same queue orders itself with a barrier). Default: synchronize().
    virtual void submitAsync() { synchronize(); }

    // Returns the raw backend pointer for a buffer (CUDA device pointer, etc.) or
    // nullptr if unsupported. Lets a backend-aware caller interop directly.
    virtual void* nativeBufferPtr(ComputeBufferHandle handle) const {
        (void)handle;
        return nullptr;
    }

    // The API device the buffers live on (VkDevice for Vulkan), or nullptr.
    // A consumer on another device must not bind nativeBufferPtr handles: this
    // process can run two VkDevices (see render.volume_tables).
    virtual void* nativeDevice() const { return nullptr; }

    // GPU device address of a buffer created with ComputeBufferUsage::AccelInput, for
    // zero-copy interop with the RT backend's BLAS build (Phase 3d; both share one
    // VkDevice). Returns 0 when unsupported or the buffer is not address-capable.
    virtual uint64_t bufferDeviceAddress(ComputeBufferHandle handle) const {
        (void)handle;
        return 0;
    }

    // Dispatch a registered compute kernel. Default: unsupported (CPU path).
    virtual bool dispatch(const ComputeDispatch& cmd) {
        (void)cmd;
        return false;
    }

    virtual bool supportsDispatch() const { return false; }
    virtual ComputeMemoryReport memoryReport() const { return {}; }

    // GPU timestamp timing. Off by default: a timestamp pair per dispatch costs
    // a little device time and a query-pool readback per submission, so it is a
    // diagnostic, not a permanent tax. Backends without timestamp support on
    // the compute queue report false from supportsGpuTimestamps() and ignore
    // the rest.
    virtual bool supportsGpuTimestamps() const { return false; }
    virtual void setGpuTimestampsEnabled(bool enabled) { (void)enabled; }
    virtual bool gpuTimestampsEnabled() const { return false; }
    virtual void resetGpuTimings() {}
    // Returns the accumulated per-kernel table. `reset` clears the accumulator
    // so the next call measures a fresh interval. False when unsupported.
    virtual bool fetchGpuTimings(std::vector<GpuKernelTiming>& out, bool reset) {
        (void)out;
        (void)reset;
        return false;
    }
};

class CpuSimulationComputeBackend final : public ISimulationComputeBackend {
public:
    ComputeBackendType type() const override;
    const char* name() const override;
    ComputeBackendCaps caps() const override;

    ComputeBufferHandle createBuffer(const ComputeBufferDesc& desc) override;
    bool destroyBuffer(ComputeBufferHandle handle) override;
    bool resizeBuffer(ComputeBufferHandle handle, std::size_t size_bytes) override;
    std::size_t getBufferSize(ComputeBufferHandle handle) const override;

    bool uploadBuffer(ComputeBufferHandle handle,
                      const void* data,
                      std::size_t size_bytes,
                      std::size_t dst_offset_bytes = 0) override;
    bool downloadBuffer(ComputeBufferHandle handle,
                        void* data,
                        std::size_t size_bytes,
                        std::size_t src_offset_bytes = 0) const override;

private:
    struct CpuBuffer {
        ComputeBufferDesc desc;
        std::vector<uint8_t> bytes;
    };

    uint64_t next_id_ = 1;
    std::unordered_map<uint64_t, CpuBuffer> buffers_;
};

class SimulationComputeContext {
public:
    SimulationComputeContext();

    void setBackend(std::unique_ptr<ISimulationComputeBackend> backend);
    // Called by setBackend BEFORE the current backend is released, so state
    // that lives only in its buffers (device-resident particles) can be pulled
    // home first. The owner is re-armed by SimulationWorld::compute().
    using BackendChangeCallback = void (*)(void* owner, SimulationComputeContext& context);
    void setBackendChangeCallback(BackendChangeCallback callback, void* owner);
    ISimulationComputeBackend& backend();
    const ISimulationComputeBackend& backend() const;

    ComputeBackendType backendType() const;
    const char* backendName() const;
    ComputeBackendCaps caps() const;

    ComputeBufferHandle createBuffer(const ComputeBufferDesc& desc);
    bool destroyBuffer(ComputeBufferHandle handle);
    bool resizeBuffer(ComputeBufferHandle handle, std::size_t size_bytes);
    std::size_t getBufferSize(ComputeBufferHandle handle) const;

    bool uploadBuffer(ComputeBufferHandle handle,
                      const void* data,
                      std::size_t size_bytes,
                      std::size_t dst_offset_bytes = 0);
    bool downloadBuffer(ComputeBufferHandle handle,
                        void* data,
                        std::size_t size_bytes,
                        std::size_t src_offset_bytes = 0) const;

    void beginFrame(uint64_t frame_index);
    void endFrame();
    // See ISimulationComputeBackend::setDeferFrameSubmit.
    void setDeferFrameSubmit(bool defer);
    void synchronize();
    void beginTransferBatch();
    bool endTransferBatch();
    // See ISimulationComputeBackend::submitWithReadback.
    uint64_t submitWithReadback(ComputeBufferHandle handle, std::size_t size_bytes,
                                std::size_t src_offset_bytes = 0);
    bool collectReadback(uint64_t ticket, void* data, std::size_t size_bytes, bool wait);
    void submitAsync();

    void* nativeBufferPtr(ComputeBufferHandle handle) const;
    void* nativeDevice() const;
    uint64_t bufferDeviceAddress(ComputeBufferHandle handle) const;
    bool dispatch(const ComputeDispatch& cmd);
    bool supportsDispatch() const;  // true when the backend can run kernels (GPU)
    ComputeMemoryReport memoryReport() const;

    bool supportsGpuTimestamps() const;
    void setGpuTimestampsEnabled(bool enabled);
    bool gpuTimestampsEnabled() const;
    void resetGpuTimings();
    bool fetchGpuTimings(std::vector<GpuKernelTiming>& out, bool reset);

    struct TransferStats {
        bool measured = false;
        uint64_t upload_bytes = 0;
        uint64_t download_bytes = 0;
        uint32_t upload_calls = 0;
        uint32_t download_calls = 0;
        uint32_t dispatch_calls = 0;
        uint32_t batch_end_calls = 0;
        uint32_t synchronize_calls = 0;
        double upload_call_ms = 0.0;
        double download_call_ms = 0.0;
        double dispatch_call_ms = 0.0;
        double batch_end_ms = 0.0;
        double synchronize_ms = 0.0;
        // Host waits on the GPU caused by READS (G3): a transfer batch that
        // ended with at least one download queued, a download outside any
        // batch, and a blocking collectReadback. Counted from the calls that
        // happened, not from intent. synchronize() calls are separate
        // (synchronize_calls): they may or may not wait.
        uint32_t fence_waits = 0;
    };

    TransferStats* setTransferProbe(TransferStats* probe);

private:
    std::unique_ptr<ISimulationComputeBackend> backend_;
    mutable TransferStats* transfer_probe_ = nullptr;
    // Mirrors the backend's batch so fence_waits can tell a fencing batch
    // (downloads queued) from an upload-only one (no submission).
    bool batch_open_ = false;
    mutable uint32_t batch_downloads_ = 0;
    BackendChangeCallback backend_change_callback_ = nullptr;
    void* backend_change_owner_ = nullptr;
};

class SimulationTransferProbeScope {
public:
    SimulationTransferProbeScope(SimulationComputeContext* compute,
                                 SimulationComputeContext::TransferStats& stats)
        : compute_(compute) {
        stats = {};
        stats.measured = true;
        if (compute_) {
            previous_ = compute_->setTransferProbe(&stats);
        }
    }

    ~SimulationTransferProbeScope() {
        if (compute_) {
            compute_->setTransferProbe(previous_);
        }
    }

    SimulationTransferProbeScope(const SimulationTransferProbeScope&) = delete;
    SimulationTransferProbeScope& operator=(const SimulationTransferProbeScope&) = delete;

private:
    SimulationComputeContext* compute_ = nullptr;
    SimulationComputeContext::TransferStats* previous_ = nullptr;
};

// Implemented in the CUDA backend translation unit (SimulationComputeCuda.cu).
// Returns nullptr when no CUDA device is available.
std::unique_ptr<ISimulationComputeBackend> createCudaSimulationComputeBackend();

// Implemented in SimulationComputeVulkan.cpp.
// ctx.device / physical_device / compute_queue must be valid VkDevice /
// VkPhysicalDevice / VkQueue handles cast to void*. Returns nullptr on failure.
struct SimulationComputeVulkanContext;
std::unique_ptr<ISimulationComputeBackend>
createVulkanSimulationComputeBackend(const SimulationComputeVulkanContext& ctx);

// Lazily-created, process-wide compute backend shared by non-simulation GPU work
// (e.g. mesh subdivision), independent of any active GPU simulation domain. Created
// once from g_vulkan_sim_compute_ctx on first use; returns nullptr (caller falls
// back to CPU) when no Vulkan compute device is available. Implemented in
// SimulationComputeVulkan.cpp.
ISimulationComputeBackend* acquireSharedMeshComputeBackend();

// Serializes complete multi-dispatch transactions on the process-wide Vulkan
// compute backend. The backend owns a single command buffer/descriptor pool, so
// callers must hold this lock from their first buffer creation through cleanup.
std::recursive_mutex& sharedMeshComputeMutex();

// Tear down the shared mesh compute backend. Call while its VkDevice is still valid
// (before vkDestroyDevice on a backend switch / shutdown); acquire rebuilds on next use.
void releaseSharedMeshComputeBackend();

void logSimulationComputeInfo(const std::string& message);
void logSimulationComputeWarning(const std::string& message);
void logSimulationComputeError(const std::string& message);

} // namespace RayTrophiSim
