// Included once by RtApiStreaming.cpp, shared by Studio and Player.
#include "Viewport/ScatterPageControls.h"
#include "Api/RtApiViewport.h"
#include "ScatterPageApi.h"
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace Streaming::Pages {
namespace {
using Json = nlohmann::json;

bool flag(const char* key, const char* expected) {
    const char* value = std::getenv(key);
    return value && std::strcmp(value, expected) == 0;
}

bool supportedStartup() {
#ifdef __ANDROID__
    return false;
#else
    return flag("RAYTROPHI_SCATTER_DAG_PROBE", "2") &&
           flag("RAYTROPHI_SCATTER_CUT_DRAW", "1");
#endif
}

uint32_t envValue(const char* name, uint32_t fallback, uint32_t limit) {
    const char* text = std::getenv(name);
    if (!text || !*text) return fallback;
    uint32_t value = 0;
    for (; *text; ++text) {
        if (*text < '0' || *text > '9') return fallback;
        value = value * 10 + uint32_t(*text - '0');
        if (value > limit) return fallback;
    }
    return value ? value : fallback;
}

struct Snapshot {
    Config requested, bound;
    Telemetry counters;
    bool initialized = false;
    bool supported = false;
};

struct ControlState : Snapshot {
    std::mutex mutex;

    ControlState() {
        supported = supportedStartup();
        requested.enabled = supported && flag("RAYTROPHI_SCATTER_PAGES", "1");
        requested.pageKiB = flag("RAYTROPHI_SCATTER_PAGE_KIB", "128") ? 128 : 64;
        requested.vramMiB = envValue("RAYTROPHI_SCATTER_PAGE_VRAM_MIB", 64, 1024);
        requested.ramMiB = envValue("RAYTROPHI_SCATTER_PAGE_RAM_MIB", 32, 1024);
        requested.reads = envValue("RAYTROPHI_SCATTER_PAGE_READS", 4, 256);
        requested.uploads = envValue("RAYTROPHI_SCATTER_PAGE_UPLOADS", 4, 256);
    }
};

ControlState& controlState() {
    static ControlState state;
    return state;
}

Json configJson(const Config& c) {
    return {{"enabled", c.enabled}, {"page_kib", c.pageKiB}, {"vram_mib", c.vramMiB},
            {"ram_mib", c.ramMiB}, {"reads", c.reads}, {"uploads", c.uploads}};
}

// Main-thread API calls share the spatial index with viewport.streaming_status.
// The generation check lives there. Never scan scene data from config() or publish().
Json snapshot(const Snapshot& state, const rtapi::StreamingStatusInfo& cells) {
    const auto& r = state.requested;
    auto b = state.bound;
    b.reads = r.reads;
    b.uploads = r.uploads;
    const bool pending = !state.initialized ? r.enabled :
        (r.enabled != b.enabled || r.pageKiB != b.pageKiB ||
         r.ramMiB != b.ramMiB || r.vramMiB != b.vramMiB);
    const auto& t = state.counters;
    std::string reason = t.reason;
    if (!state.supported) reason = "requires desktop probe=2 and cut_draw=1 at startup";
    else if (pending) reason = "binding rebuild required";
    else if (!b.enabled) reason = "disabled";
    else if (!t.assets && reason.empty()) reason = "no paged assets";
    return {{"config", configJson(r)}, {"bound", configJson(b)},
            {"index_generation", cells.index_generation}, {"total_cells", cells.total_cells},
            {"fine_cells", cells.fine_cells}, {"coarse_cells", cells.coarse_cells},
            {"startup_supported", state.supported}, {"binding_pending", pending},
            {"active", state.initialized && b.enabled && t.assets > 0 && t.vramBytes > 0},
            {"reason", reason}, {"generation", t.generation}, {"assets", t.assets},
            {"resident", t.resident}, {"pinned", t.pinned}, {"requests", t.requests},
            {"hits", t.hits}, {"evictions", t.evictions}, {"pending", t.pending},
            {"failures", t.failures}, {"uploaded_bytes", t.uploadedBytes},
            {"ram_bytes", t.ramBytes}, {"vram_bytes", t.vramBytes},
            {"fallbacks", t.fallbacks}, {"triangles", t.triangles},
            {"original", t.original}, {"overflows", t.overflows}, {"culled", t.culled},
            {"missing", t.missing}, {"peak_ram_bytes", t.peakRamBytes},
            {"reloads", t.reloads}, {"read_bytes", t.readBytes},
            {"pending_evictions", t.pendingEvictions}, {"as_bytes", t.asBytes},
            {"scratch_bytes", t.scratchBytes}, {"peak_tracked_bytes", t.peakTrackedBytes},
            {"io_latency_us", t.ioLatencyUs}, {"shadow_requests", t.shadowRequests},
            {"pool_overflows", t.poolOverflows}, {"used_slots", t.usedSlots},
            {"capacity_slots", t.capacitySlots}, {"level0", t.level0}, {"level1", t.level1},
            {"level2_plus", t.level2Plus}};
}

} // namespace

Config config() {
    auto& s = controlState();
    std::lock_guard<std::mutex> lock(s.mutex);
    return s.requested;
}

void applied(const Config& settings) {
    auto& s = controlState();
    std::lock_guard<std::mutex> lock(s.mutex);
    s.bound = settings;
    s.initialized = true;
    s.counters = {};
}

void publish(const Telemetry& telemetry) {
    auto& s = controlState();
    std::lock_guard<std::mutex> lock(s.mutex);
    s.counters = telemetry;
}

rtapi::Result status(Json& out) {
    rtapi::StreamingStatusInfo info{};
    const auto result = rtapi::getStreamingStatus(info);
    if (!result.ok) return result;
    auto& s = controlState();
    Snapshot copy{};
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        copy = static_cast<const Snapshot&>(s);
    }
    out = snapshot(copy, info);
    return rtapi::Result::success();
}

rtapi::Result configure(const Json& patch, Json& out) {
    using rtapi::Result;
    if (!patch.is_object() || patch.empty())
        return Result::fail("expected at least one geometry setting");
    // All API writes are serialized on the main thread. Validate before touching
    // the cell index or committing any changes. No JSON work under the mutex.
    Config next = config();
    for (auto it = patch.begin(); it != patch.end(); ++it) {
        const auto& key = it.key();
        const auto& value = it.value();
        if (key == "enabled") {
            if (!value.is_boolean()) return Result::fail("enabled must be boolean");
            next.enabled = value.get<bool>();
            continue;
        }
        if (key != "page_kib" && key != "vram_mib" && key != "ram_mib" &&
            key != "reads" && key != "uploads")
            return Result::fail("unknown geometry setting: " + key);
        const uint32_t limit = (key == "reads" || key == "uploads") ? 256 : 1024;
        if (!value.is_number_integer() ||
            (!value.is_number_unsigned() && value.get<int64_t>() <= 0) ||
            !value.get<uint64_t>() || value.get<uint64_t>() > limit)
            return Result::fail(key + " must be an integer from 1 to " + std::to_string(limit));
        const auto n = value.get<uint32_t>();
        if (key == "page_kib") {
            if (n != 64 && n != 128) return Result::fail("page_kib must be 64 or 128");
            next.pageKiB = n;
        } else if (key == "vram_mib") next.vramMiB = n;
        else if (key == "ram_mib") next.ramMiB = n;
        else if (key == "reads") next.reads = n;
        else if (key == "uploads") next.uploads = n;
    }
    auto& s = controlState();
    if (next.enabled && !s.supported)
        return Result::fail("requires desktop probe=2 and cut_draw=1 at startup");
    rtapi::StreamingStatusInfo info{};
    const auto result = rtapi::getStreamingStatus(info);
    if (!result.ok) return result;
    Snapshot copy{};
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        s.requested = next;
        copy = static_cast<const Snapshot&>(s);
    }
    out = snapshot(copy, info);
    return Result::success();
}
} // namespace Streaming::Pages
