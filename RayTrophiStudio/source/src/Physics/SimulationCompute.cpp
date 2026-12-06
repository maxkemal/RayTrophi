#include "SimulationCompute.h"
#include "globals.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <utility>

namespace RayTrophiSim {

namespace {

uint32_t usageBits(ComputeBufferUsage usage) {
    return static_cast<uint32_t>(usage);
}

bool rangeFits(std::size_t capacity, std::size_t offset, std::size_t size) {
    return offset <= capacity && size <= capacity - offset;
}

} // namespace

ComputeBufferUsage operator|(ComputeBufferUsage lhs, ComputeBufferUsage rhs) {
    return static_cast<ComputeBufferUsage>(usageBits(lhs) | usageBits(rhs));
}

ComputeBufferUsage operator&(ComputeBufferUsage lhs, ComputeBufferUsage rhs) {
    return static_cast<ComputeBufferUsage>(usageBits(lhs) & usageBits(rhs));
}

ComputeBufferUsage& operator|=(ComputeBufferUsage& lhs, ComputeBufferUsage rhs) {
    lhs = lhs | rhs;
    return lhs;
}

bool hasComputeBufferUsage(ComputeBufferUsage usage, ComputeBufferUsage flag) {
    return (usageBits(usage) & usageBits(flag)) != 0u;
}

ComputeBackendType CpuSimulationComputeBackend::type() const {
    return ComputeBackendType::CPU;
}

const char* CpuSimulationComputeBackend::name() const {
    return "CPU Simulation Compute";
}

ComputeBackendCaps CpuSimulationComputeBackend::caps() const {
    ComputeBackendCaps result;
    result.available = true;
    result.supports_async = false;
    result.supports_shared_graphics_interop = false;
    result.max_storage_buffer_bytes = static_cast<std::size_t>(std::numeric_limits<uint32_t>::max());
    result.max_threads_per_group = 1;
    return result;
}

ComputeBufferHandle CpuSimulationComputeBackend::createBuffer(const ComputeBufferDesc& desc) {
    if (desc.size_bytes == 0) {
        return {};
    }

    const uint64_t id = next_id_++;
    CpuBuffer buffer;
    buffer.desc = desc;
    buffer.bytes.resize(desc.size_bytes, 0u);
    buffers_.emplace(id, std::move(buffer));

    ComputeBufferHandle handle;
    handle.id = id;
    handle.backend = type();
    return handle;
}

bool CpuSimulationComputeBackend::destroyBuffer(ComputeBufferHandle handle) {
    if (handle.backend != type() || !handle.valid()) {
        return false;
    }
    return buffers_.erase(handle.id) > 0;
}

bool CpuSimulationComputeBackend::resizeBuffer(ComputeBufferHandle handle, std::size_t size_bytes) {
    if (handle.backend != type() || !handle.valid() || size_bytes == 0) {
        return false;
    }

    auto it = buffers_.find(handle.id);
    if (it == buffers_.end()) {
        return false;
    }

    it->second.desc.size_bytes = size_bytes;
    it->second.bytes.resize(size_bytes, 0u);
    return true;
}

std::size_t CpuSimulationComputeBackend::getBufferSize(ComputeBufferHandle handle) const {
    if (handle.backend != type() || !handle.valid()) {
        return 0;
    }

    const auto it = buffers_.find(handle.id);
    if (it == buffers_.end()) {
        return 0;
    }
    return it->second.bytes.size();
}

bool CpuSimulationComputeBackend::uploadBuffer(ComputeBufferHandle handle,
                                               const void* data,
                                               std::size_t size_bytes,
                                               std::size_t dst_offset_bytes) {
    if (handle.backend != type() || !handle.valid() || (!data && size_bytes > 0)) {
        return false;
    }

    auto it = buffers_.find(handle.id);
    if (it == buffers_.end() || !rangeFits(it->second.bytes.size(), dst_offset_bytes, size_bytes)) {
        return false;
    }

    if (size_bytes > 0) {
        std::memcpy(it->second.bytes.data() + dst_offset_bytes, data, size_bytes);
    }
    return true;
}

bool CpuSimulationComputeBackend::downloadBuffer(ComputeBufferHandle handle,
                                                 void* data,
                                                 std::size_t size_bytes,
                                                 std::size_t src_offset_bytes) const {
    if (handle.backend != type() || !handle.valid() || (!data && size_bytes > 0)) {
        return false;
    }

    const auto it = buffers_.find(handle.id);
    if (it == buffers_.end() || !rangeFits(it->second.bytes.size(), src_offset_bytes, size_bytes)) {
        return false;
    }

    if (size_bytes > 0) {
        std::memcpy(data, it->second.bytes.data() + src_offset_bytes, size_bytes);
    }
    return true;
}

SimulationComputeContext::SimulationComputeContext()
    : backend_(std::make_unique<CpuSimulationComputeBackend>()) {
}

void SimulationComputeContext::setBackend(std::unique_ptr<ISimulationComputeBackend> backend) {
    // The old backend is still alive here: this is the last moment its buffers
    // can be read. Device-resident particle kinematics exist nowhere else.
    if (backend_ && backend_change_callback_) {
        backend_change_callback_(backend_change_owner_, *this);
    }
    if (backend_) {
        backend_->synchronize();
    }
    if (backend) {
        backend_ = std::move(backend);
    } else {
        backend_ = std::make_unique<CpuSimulationComputeBackend>();
    }
}

ISimulationComputeBackend& SimulationComputeContext::backend() {
    return *backend_;
}

const ISimulationComputeBackend& SimulationComputeContext::backend() const {
    return *backend_;
}

ComputeBackendType SimulationComputeContext::backendType() const {
    return backend_->type();
}

const char* SimulationComputeContext::backendName() const {
    return backend_->name();
}

ComputeBackendCaps SimulationComputeContext::caps() const {
    return backend_->caps();
}

ComputeBufferHandle SimulationComputeContext::createBuffer(const ComputeBufferDesc& desc) {
    return backend_->createBuffer(desc);
}

bool SimulationComputeContext::destroyBuffer(ComputeBufferHandle handle) {
    return backend_->destroyBuffer(handle);
}

bool SimulationComputeContext::resizeBuffer(ComputeBufferHandle handle, std::size_t size_bytes) {
    return backend_->resizeBuffer(handle, size_bytes);
}

std::size_t SimulationComputeContext::getBufferSize(ComputeBufferHandle handle) const {
    return backend_->getBufferSize(handle);
}

bool SimulationComputeContext::uploadBuffer(ComputeBufferHandle handle,
                                            const void* data,
                                            std::size_t size_bytes,
                                            std::size_t dst_offset_bytes) {
    if (!transfer_probe_) {
        return backend_->uploadBuffer(handle, data, size_bytes, dst_offset_bytes);
    }
    const auto start = std::chrono::steady_clock::now();
    const bool ok = backend_->uploadBuffer(handle, data, size_bytes, dst_offset_bytes);
    if (transfer_probe_) {
        ++transfer_probe_->upload_calls;
        transfer_probe_->upload_bytes += size_bytes;
        transfer_probe_->upload_call_ms +=
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
    }
    return ok;
}

bool SimulationComputeContext::downloadBuffer(ComputeBufferHandle handle,
                                              void* data,
                                              std::size_t size_bytes,
                                              std::size_t src_offset_bytes) const {
    if (batch_open_) {
        ++batch_downloads_;
    }
    if (!transfer_probe_) {
        return backend_->downloadBuffer(handle, data, size_bytes, src_offset_bytes);
    }
    const auto start = std::chrono::steady_clock::now();
    const bool ok = backend_->downloadBuffer(handle, data, size_bytes, src_offset_bytes);
    if (transfer_probe_) {
        if (!batch_open_) ++transfer_probe_->fence_waits; // immediate copy + fence
        ++transfer_probe_->download_calls;
        transfer_probe_->download_bytes += size_bytes;
        transfer_probe_->download_call_ms +=
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
    }
    return ok;
}

void SimulationComputeContext::beginFrame(uint64_t frame_index) {
    backend_->beginFrame(frame_index);
}

void SimulationComputeContext::endFrame() {
    backend_->endFrame();
}

void SimulationComputeContext::setDeferFrameSubmit(bool defer) {
    backend_->setDeferFrameSubmit(defer);
}

void SimulationComputeContext::synchronize() {
    if (!transfer_probe_) {
        backend_->synchronize();
        return;
    }
    const auto start = std::chrono::steady_clock::now();
    backend_->synchronize();
    if (transfer_probe_) {
        ++transfer_probe_->synchronize_calls;
        transfer_probe_->synchronize_ms +=
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
    }
}

uint64_t SimulationComputeContext::submitWithReadback(ComputeBufferHandle handle,
                                                      std::size_t size_bytes,
                                                      std::size_t src_offset_bytes) {
    return backend_->submitWithReadback(handle, size_bytes, src_offset_bytes);
}

bool SimulationComputeContext::collectReadback(uint64_t ticket, void* data,
                                               std::size_t size_bytes, bool wait) {
    if (!transfer_probe_ || !wait) return backend_->collectReadback(ticket, data, size_bytes, wait);
    const auto start = std::chrono::steady_clock::now();
    const bool ok = backend_->collectReadback(ticket, data, size_bytes, wait);
    ++transfer_probe_->synchronize_calls;
    ++transfer_probe_->fence_waits;
    transfer_probe_->synchronize_ms +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return ok;
}

void SimulationComputeContext::submitAsync() {
    backend_->submitAsync();
}

void SimulationComputeContext::beginTransferBatch() {
    batch_open_ = true;
    batch_downloads_ = 0;
    backend_->beginTransferBatch();
}

bool SimulationComputeContext::endTransferBatch() {
    const bool fenced = batch_downloads_ > 0;
    batch_open_ = false;
    batch_downloads_ = 0;
    if (!transfer_probe_) {
        return backend_->endTransferBatch();
    }
    const auto start = std::chrono::steady_clock::now();
    const bool ok = backend_->endTransferBatch();
    if (transfer_probe_) {
        if (fenced) ++transfer_probe_->fence_waits;
        ++transfer_probe_->batch_end_calls;
        transfer_probe_->batch_end_ms +=
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
    }
    return ok;
}

SimulationComputeContext::TransferStats* SimulationComputeContext::setTransferProbe(
    TransferStats* probe) {
    TransferStats* previous = transfer_probe_;
    transfer_probe_ = probe;
    return previous;
}

void SimulationComputeContext::setBackendChangeCallback(BackendChangeCallback callback,
                                                        void* owner) {
    backend_change_callback_ = callback;
    backend_change_owner_ = owner;
}

void* SimulationComputeContext::nativeBufferPtr(ComputeBufferHandle handle) const {
    return backend_->nativeBufferPtr(handle);
}

void* SimulationComputeContext::nativeDevice() const {
    return backend_->nativeDevice();
}

uint64_t SimulationComputeContext::bufferDeviceAddress(
    ComputeBufferHandle handle) const {
    return backend_->bufferDeviceAddress(handle);
}

bool SimulationComputeContext::dispatch(const ComputeDispatch& cmd) {
    if (!transfer_probe_) {
        return backend_->dispatch(cmd);
    }
    const auto start = std::chrono::steady_clock::now();
    const bool ok = backend_->dispatch(cmd);
    if (transfer_probe_) {
        ++transfer_probe_->dispatch_calls;
        transfer_probe_->dispatch_call_ms +=
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
    }
    return ok;
}

bool SimulationComputeContext::supportsDispatch() const {
    return backend_->supportsDispatch();
}

ComputeMemoryReport SimulationComputeContext::memoryReport() const {
    return backend_->memoryReport();
}

bool SimulationComputeContext::supportsGpuTimestamps() const {
    return backend_->supportsGpuTimestamps();
}

void SimulationComputeContext::setGpuTimestampsEnabled(bool enabled) {
    backend_->setGpuTimestampsEnabled(enabled);
}

bool SimulationComputeContext::gpuTimestampsEnabled() const {
    return backend_->gpuTimestampsEnabled();
}

void SimulationComputeContext::resetGpuTimings() {
    backend_->resetGpuTimings();
}

bool SimulationComputeContext::fetchGpuTimings(std::vector<GpuKernelTiming>& out, bool reset) {
    return backend_->fetchGpuTimings(out, reset);
}

void logSimulationComputeInfo(const std::string& message) {
    SCENE_LOG_INFO(message);
}

void logSimulationComputeWarning(const std::string& message) {
    SCENE_LOG_WARN(message);
}

void logSimulationComputeError(const std::string& message) {
    SCENE_LOG_ERROR(message);
}

} // namespace RayTrophiSim
