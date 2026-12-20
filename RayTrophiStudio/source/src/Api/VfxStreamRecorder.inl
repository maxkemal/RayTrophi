// Studio-only. Called under MatterBake::mutex by the shared script/IPC command.
#include "Game/VfxStreamFormat.h"

namespace rtapi::vfxbake::stream5 {
namespace fs = std::filesystem;
namespace Fx = Game::TransientVfx;
namespace Wire = Game::TransientVfx::Wire5;
namespace Bake = RayTrophiSim::MatterBake;

struct Recording {
    std::string project;
    std::string path;
    fs::path target;
    fs::path temporary;
    fs::path directory;
    std::ofstream file;
    Wire::Header header{};
    std::string metadata;
    std::vector<uint8_t> index;
    Json recipe;
    uint64_t id{};
    uint64_t position{};
    uint32_t frames{};
    uint32_t written{};
    std::weak_ptr<RayTrophiSim::ParticleSimulationSystem> owner;

    ~Recording() {
        file.close();
        std::error_code ec;
        if (!temporary.empty()) {
            fs::remove(temporary, ec);
        }
        if (!directory.empty()) {
            fs::remove(directory, ec);
        }
    }

    const char* start(const Bake::Request& job, const Json& cfg) {
        const bool named = cfg.contains("clip_name");
        const char* key = named ? "clip_name" : "cache_asset";
        if (cfg.size() != 4 || !cfg.contains(key) ||
            !cfg[key].is_string() || !cfg.contains("loop") ||
            !cfg["loop"].is_boolean() || !cfg.contains("frames") ||
            !cfg["frames"].is_number_integer() || cfg["frames"] < 2 ||
            cfg["frames"] > Wire::maxFrames) {
            return "vfx_stream_config";
        }
        frames = cfg["frames"].get<uint32_t>();
        const auto& pc = job.push;
        const float duration = frames * pc.dt;
        if (!std::isfinite(duration) || duration <= 0 || duration > 600.f) {
            return "vfx_asset_duration";
        }
        path = cfg[key].get<std::string>();
        if (named) {
            if (path.empty() || path.size() > 96 || path.find_first_not_of(
                    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")
                    != std::string::npos) {
                return "vfx_stream_clip_name";
            }
            auto upper = path;
            for (auto& ch : upper) {
                if (ch >= 'a' && ch <= 'z') {
                    ch = static_cast<char>(ch - 'a' + 'A');
                }
            }
            if (upper == "CON" || upper == "PRN" || upper == "AUX" || upper == "NUL" ||
                (upper.size() == 4 && (upper.substr(0, 3) == "COM" ||
                                       upper.substr(0, 3) == "LPT") &&
                 upper.back() >= '1' && upper.back() <= '9')) {
                return "vfx_stream_clip_name";
            }
            path = std::string("fx/") + job.lane() + "/" + path + ".rtvfx";
        }
        if (!Fx::validAssetPath(path)) {
            return "vfx_asset_path";
        }
        project = rtapi::currentProjectPath();
        if (project.empty()) {
            return "vfx_asset_project_required";
        }
        const auto root = fs::canonical(AppRuntime::projectPathFromUtf8(project)).parent_path();
        target = root / path;
        auto parent = root;
        for (const auto& part : fs::path(path).parent_path()) {
            if (part.empty() || part == "." || part == "..") {
                return "vfx_asset_path";
            }
            parent /= part;
            if (!fs::exists(parent)) {
                fs::create_directory(parent);
            }
            if (!fs::is_directory(parent) || fs::canonical(parent) != parent) {
                return "vfx_asset_outside_project";
            }
        }
        if (fs::exists(target)) {
            return "vfx_stream_exists";
        }
        const auto temp = parent / (".rtvfx-" + std::to_string(Bake::Clock::now()
            .time_since_epoch().count()) + "-" + std::to_string(job.ticket));
        if (!fs::create_directory(temp)) {
            return "vfx_stream_temp";
        }
        directory = temp;
        temporary = directory / "clip.part";
        file.open(temporary, std::ios::binary | std::ios::out);
        if (!file) {
            return "vfx_stream_create";
        }
        id = job.ticket;
        owner = job.owner;
        recipe = describe(job);
        const bool loop = cfg["loop"].get<bool>();
        metadata = Json{{"kind", job.dem ? "dem" : "liquid"}, {"codec", "blosc-lz4"},
                        {"duration_s", duration}, {"recipe", recipe}}.dump();
        if (metadata.size() > 16384) {
            return "vfx_asset_metadata";
        }
        std::memcpy(header.data(), "RTVFX005", 8);
        Wire::put(header.data() + 8, pc.edge);
        Wire::put(header.data() + 12, frames);
        Wire::put(header.data() + 20, job.dem ? 9 : 8);
        Wire::put(header.data() + 24, loop ? 65538u : 2u);
        Wire::put(header.data() + 28, static_cast<uint32_t>(metadata.size()));
        index.resize(Wire::entryBytes * frames);
        position = header.size() + metadata.size() + index.size();
        file.seekp(static_cast<std::streamoff>(position));
        return file ? nullptr : "vfx_stream_seek";
    }

    static Json describe(const Bake::Request& job) {
        const auto& p = job.push;
        return {{"source", "gpu_matter"}, {"domain", job.domain},
                {"lane", job.lane()}, {"edge", p.edge},
                {"center", {p.center[0], p.center[1], p.center[2]}},
                {"half_extent_m", p.half}, {"radius_m", p.radius},
                {"dt", p.dt}, {"isolated", job.isolated}};
    }

    const char* append(const Bake::Request& job) {
        if (written >= frames || owner.expired() || owner.lock() != job.owner.lock() ||
            describe(job) != recipe || job.push.mode != 0) {
            return "vfx_stream_mismatch";
        }
        const auto& raw = job.bytes;
        if (raw.size() != size_t(job.push.edge) * job.push.edge * 8 ||
            !Wire::validPoints(raw, job.push.count)) {
            return "vfx_stream_points";
        }
        std::vector<uint8_t> packed(raw.size() + BLOSC_MAX_OVERHEAD);
        const int size = blosc_compress_ctx(1, BLOSC_SHUFFLE, 16, raw.size(), raw.data(),
                                            packed.data(), packed.size(), "lz4", 0, 1);
        if (size <= 0) {
            return "vfx_stream_compress";
        }
        if (!file.write(reinterpret_cast<const char*>(packed.data()), size)) {
            return "vfx_stream_write";
        }
        auto* row = index.data() + written * Wire::entryBytes;
        Wire::put(row, static_cast<uint32_t>(position));
        Wire::put(row + 4, static_cast<uint32_t>(position >> 32));
        Wire::put(row + 8, static_cast<uint32_t>(size));
        Wire::put(row + 12, Fx::assetCrc(raw.data(), raw.size()));
        Wire::put(row + 16, job.push.count);
        Wire::put(row + 20, Fx::assetCrc(packed.data(), size));
        position += size;
        ++written;
        return nullptr;
    }

    const char* finish() {
        Wire::put(header.data() + 16, Wire::checksum(header, metadata, index));
        file.seekp(0);
        file.write(reinterpret_cast<const char*>(header.data()), header.size());
        file.write(metadata.data(), metadata.size());
        file.write(reinterpret_cast<const char*>(index.data()), index.size());
        file.close();
        if (!file) {
            return "vfx_stream_write";
        }
        // Publish completely written data without racing an existing file.
        std::error_code ec;
        fs::create_hard_link(temporary, target, ec);
        if (ec) {
            return fs::exists(target) ? "vfx_stream_exists" : "vfx_stream_publish";
        }
        return nullptr;
    }
};

inline Result command(const std::string& op, const Json& cfg, Json& out, Bake::Request& job) {
    static std::unique_ptr<Recording> current;
    const bool begin = op == "stream_begin";
    const bool append = op == "stream_append";
    if (begin && current) {
        return Result::fail("vfx_stream_busy");
    }
    const bool discover = op == "stream_status" && cfg.empty();
    if (discover && !current) {
        out = {{"recording", 0}};
        return Result::success();
    }
    if (!begin && !discover && (!current || cfg.size() != (append ? 2u : 1u) ||
                   !cfg.contains("recording") || !cfg["recording"].is_number_integer() ||
                   cfg["recording"] != current->id)) {
        return Result::fail("vfx_stream_invalid_recording");
    }
    if (op == "stream_cancel") {
        current.reset();
        out = {{"cancelled", true}};
        return Result::success();
    }
    if (current && current->project != rtapi::currentProjectPath()) {
        current.reset();
        return Result::fail("vfx_stream_project_changed");
    }
    if (begin || append) {
        if (!job.ticket || !cfg.contains("ticket") || !cfg["ticket"].is_number_integer() ||
            cfg["ticket"] != job.ticket) {
            return Result::fail("vfx_matter_invalid_ticket");
        }
        if (!job.done || !job.error.empty() || job.push.mode != 0 || job.owner.expired()) {
            return Result::fail(job.error.empty() ? "vfx_stream_requires_completed_points" : job.error);
        }
        if (begin) {
            auto next = std::make_unique<Recording>();
            if (auto issue = next->start(job, cfg)) {
                return Result::fail(issue);
            }
            if (auto issue = next->append(job)) {
                return Result::fail(issue);
            }
            current = std::move(next);
        } else if (auto issue = current->append(job)) {
            if (!current->file) {
                current.reset();
            }
            return Result::fail(issue);
        }
        out = {{"count", job.push.count}, {"dispatch_readback_ms", job.ms}};
        job = {};
    } else if (op != "stream_finish" && op != "stream_status") {
        return Result::fail("vfx_stream_operation");
    }
    out["recording"] = current->id;
    out["frames"] = current->frames;
    out["written"] = current->written;
    out["cache_asset"] = current->path;
    out["file_bytes"] = current->position;
    if (op == "stream_finish") {
        if (current->written != current->frames) {
            return Result::fail("vfx_stream_incomplete");
        }
        auto last = std::move(current);
        if (auto issue = last->finish()) {
            return Result::fail(issue);
        }
        out["crc32"] = Wire::get(last->header.data() + 16);
    }
    return Result::success();
}
} // namespace rtapi::vfxbake::stream5
