#include "Api/RtApiIndirectSource.h"
#include "Backend/VulkanBackend.h"
#include "ProjectManager.h"
#include "RtApiInternal.h"
#include "globals.h"
#include "imgui.h"

#include <atomic>
#include <memory>

extern std::unique_ptr<Backend::IBackend> g_backend;

namespace rtapi {
namespace {

std::atomic<int> g_indirectSource{static_cast<int>(IndirectSource::Path)};

} // namespace

IndirectSource indirectSource() {
    return static_cast<IndirectSource>(g_indirectSource.load(std::memory_order_acquire));
}

const char* indirectSourceName() {
    return indirectSource() == IndirectSource::Probe ? "probe" : "path";
}

void applyIndirectSource(const std::string& mode) {
    const IndirectSource next = (mode == "probe") ? IndirectSource::Probe : IndirectSource::Path;
    g_indirectSource.store(static_cast<int>(next), std::memory_order_release);
}

Result setIndirectSource(const std::string& mode) {
    if (!g_ctx) {
        return notBound();
    }
    if (mode != "path" && mode != "probe") {
        return Result::fail("indirect_source must be 'path' or 'probe'");
    }
    const IndirectSource previous = indirectSource();
    const IndirectSource next = (mode == "probe") ? IndirectSource::Probe : IndirectSource::Path;
    g_indirectSource.store(static_cast<int>(next), std::memory_order_release);
    if (next != previous) {
        ProjectManager::getInstance().markModified();
        if (auto* vk = dynamic_cast<Backend::VulkanBackendAdapter*>(g_backend.get())) {
            vk->resetAccumulation();
            vk->requestPresentRefresh();
        }
        g_ctx->start_render = true;
    }
    return Result::success();
}

void drawIndirectSourceControls() {
    int current = static_cast<int>(indirectSource());
    const char* items[] = {"Path (Full RT)", "Probe (1-Bounce Hybrid)"};
    if (ImGui::Combo("Indirect Source", &current, items, 2)) {
        (void)setIndirectSource(current == 1 ? "probe" : "path");
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Path: full path-traced indirect light (default, bit-identical). "
                          "Probe: terminates at bounce limit using the RayFusion probe field "
                          "(1-bounce game mode); smooth mirror/glass gets one extra ray.");
    }
}

} // namespace rtapi
