#include "RtIpcSecurity.h"

#include "json.hpp"
#include "Utils/Sha256.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <cwctype>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>

#include "Platform/Platform.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <aclapi.h>
#include <sddl.h>
#endif

using json = nlohmann::json;

namespace rtipc_security {
namespace {

struct StoredToken : TokenInfo {
    std::string digest;
};

std::mutex g_mutex;
std::vector<StoredToken> g_tokens;
std::filesystem::path g_store_path;
bool g_initialized = false;

int64_t unixNow() {
    return std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

std::string hex(const unsigned char* bytes, size_t count) {
    static constexpr char digits[] = "0123456789abcdef";
    std::string result(count * 2, '0');
    for (size_t i = 0; i < count; ++i) {
        result[i * 2] = digits[bytes[i] >> 4u];
        result[i * 2 + 1] = digits[bytes[i] & 0x0fu];
    }
    return result;
}

bool randomHex(size_t bytes, std::string& out) {
    std::vector<unsigned char> buffer(bytes);
    if (!Platform::secureRandomBytes(buffer.data(), buffer.size())) return false;
    out = hex(buffer.data(), buffer.size());
    return true;
}

bool sha256(const std::string& value, std::string& out) {
    out = rtutil::Sha256::hexDigest(value);
    return true;
}

bool constantTimeEqual(const std::string& lhs, const std::string& rhs) {
    const size_t size = (std::max)(lhs.size(), rhs.size());
    unsigned char difference = static_cast<unsigned char>(lhs.size() ^ rhs.size());
    for (size_t i = 0; i < size; ++i) {
        const unsigned char a = i < lhs.size() ? static_cast<unsigned char>(lhs[i]) : 0;
        const unsigned char b = i < rhs.size() ? static_cast<unsigned char>(rhs[i]) : 0;
        difference |= static_cast<unsigned char>(a ^ b);
    }
    return difference == 0;
}

std::filesystem::path defaultStorePath() {
    const auto directory = Platform::appDataRoot();
    if (!directory.empty()) {
        return directory / "ipc_tokens.json";
    }
    return std::filesystem::current_path() / "ipc_tokens.json";
}

#ifdef _WIN32
bool protectFileForCurrentUser(const std::filesystem::path& path, std::string& error) {
    HANDLE token = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token)) {
        error = "cannot query current Windows token"; return false;
    }
    DWORD bytes = 0;
    GetTokenInformation(token, TokenUser, nullptr, 0, &bytes);
    std::vector<unsigned char> storage(bytes);
    if (bytes == 0 || !GetTokenInformation(token, TokenUser, storage.data(), bytes, &bytes)) {
        CloseHandle(token); error = "cannot read current Windows SID"; return false;
    }
    CloseHandle(token);
    LPWSTR sid = nullptr;
    if (!ConvertSidToStringSidW(reinterpret_cast<TOKEN_USER*>(storage.data())->User.Sid, &sid)) {
        error = "cannot format current Windows SID"; return false;
    }
    const std::wstring sddl = L"D:P(A;;GA;;;SY)(A;;GA;;;BA)(A;;GA;;;" +
                              std::wstring(sid) + L")";
    LocalFree(sid);
    PSECURITY_DESCRIPTOR descriptor = nullptr;
    if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(
            sddl.c_str(), SDDL_REVISION_1, &descriptor, nullptr)) {
        error = "cannot build token-store ACL"; return false;
    }
    BOOL present = FALSE, defaulted = FALSE;
    PACL dacl = nullptr;
    const BOOL got_dacl = GetSecurityDescriptorDacl(descriptor, &present, &dacl, &defaulted);
    const DWORD status = got_dacl && present
        ? SetNamedSecurityInfoW(const_cast<LPWSTR>(path.c_str()), SE_FILE_OBJECT,
                                DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION,
                                nullptr, nullptr, dacl, nullptr)
        : ERROR_INVALID_SECURITY_DESCR;
    LocalFree(descriptor);
    if (status != ERROR_SUCCESS) {
        error = "cannot protect token store ACL (error " + std::to_string(status) + ")";
        return false;
    }
    return true;
}
#endif

bool validCidr(const std::string& cidr);

json tokenJson(const StoredToken& token) {
    return json{{"id", token.id}, {"display_name", token.display_name},
                {"digest_sha256", token.digest}, {"capabilities", token.capabilities},
                {"created_at", token.created_at}, {"expires_at", token.expires_at},
                {"last_used_at", token.last_used_at}, {"revoked", token.revoked},
                {"allowed_cidrs", token.allowed_cidrs}};
}

bool saveLocked(std::string& error) {
    json root{{"version", 1}, {"tokens", json::array()}};
    for (const auto& token : g_tokens) root["tokens"].push_back(tokenJson(token));
    std::error_code ec;
    std::filesystem::create_directories(g_store_path.parent_path(), ec);
    std::filesystem::path temporary = g_store_path;
    temporary += L".tmp";
    {
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        if (!output) { error = "cannot write IPC token store temporary file"; return false; }
        output << root.dump(2);
        output.flush();
        if (!output) { error = "cannot flush IPC token store"; return false; }
    }
#ifdef _WIN32
    if (!MoveFileExW(temporary.c_str(), g_store_path.c_str(),
                     MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        DeleteFileW(temporary.c_str());
        error = "cannot atomically replace IPC token store (error " +
                std::to_string(GetLastError()) + ")";
        return false;
    }
    return protectFileForCurrentUser(g_store_path, error);
#else
    std::filesystem::rename(temporary, g_store_path, ec);
    if (ec) { error = "cannot replace IPC token store: " + ec.message(); return false; }
    return true;
#endif
}

bool loadLocked(std::string& error) {
    g_tokens.clear();
    if (!std::filesystem::exists(g_store_path)) return true;
    try {
        std::ifstream input(g_store_path, std::ios::binary);
        if (!input) { error = "cannot open IPC token store"; return false; }
        json root; input >> root;
        if (root.value("version", 0) != 1 || !root.contains("tokens") || !root["tokens"].is_array())
            throw std::runtime_error("unsupported token-store format");
        for (const auto& value : root["tokens"]) {
            StoredToken token;
            token.id = value.at("id").get<std::string>();
            token.display_name = value.value("display_name", token.id);
            token.digest = value.at("digest_sha256").get<std::string>();
            token.capabilities = value.value("capabilities", 0u);
            token.created_at = value.value("created_at", int64_t{0});
            token.expires_at = value.value("expires_at", int64_t{0});
            token.last_used_at = value.value("last_used_at", int64_t{0});
            token.revoked = value.value("revoked", false);
            token.allowed_cidrs = value.value("allowed_cidrs", std::vector<std::string>{});
            if (token.id.empty() || token.digest.size() != 64)
                throw std::runtime_error("invalid token record");
            if (!std::all_of(token.allowed_cidrs.begin(), token.allowed_cidrs.end(), validCidr))
                throw std::runtime_error("invalid token CIDR record");
            g_tokens.push_back(std::move(token));
        }
        return true;
    } catch (const std::exception& e) {
        error = std::string("invalid IPC token store: ") + e.what();
        g_tokens.clear(); return false;
    }
}

uint32_t requiredCapabilities(const std::string& method) {
    // Operator command includes local folder discovery and owned camera processes.
    if (method == "player.operator") return Admin | SceneWrite | FilesRead | FilesWrite;
    if (method == "game.android_release") return SceneWrite | FilesRead | FilesWrite;
    if (method == "uv.capabilities" || method == "uv.targets" ||
        method == "uv.info" || method == "uv.layout") return Read;
    if (method == "gas.get_source_materials") return Read;
    if (method == "gas.set_source_materials") return SceneWrite;
    if (method == "camera.sample_lens_weather") return Read;
    if (method.rfind("audio.", 0) == 0) {
        if (method == "audio.analysis_get" || method == "audio.physical_catalogue") return Read;
        if (method == "audio.physical_bake_status") return Read;
        if (method == "audio.physical_history_status") return Read;
        if (method == "audio.physical_replay_status") return Read;
        if (method == "audio.physical_bake_start" || method == "audio.physical_bake_apply" ||
            method == "audio.physical_bake_cancel" || method == "audio.physical_history_finish") {
            return SceneWrite | FilesRead | FilesWrite;
        }
        if (method == "audio.acoustics_get" || method == "audio.acoustics_preview_status") return Read;
        if (method == "audio.acoustics_update" || method == "audio.acoustics_reset_sources") {
            return SceneWrite;
        }
        if (method == "audio.acoustics_boundary") return Read;
        if (method == "audio.acoustics_debug") return Read;
        if (method == "audio.acoustics_trace") return Read;
        if (method == "audio.design_status" || method == "audio.design_catalogue" ||
            method == "audio.design_analyze" || method == "audio.design_effect_visual") {
            return Read;
        }
        if (method == "audio.design_destination" || method == "audio.design_waveform") {
            return Read | FilesRead;
        }
        if (method == "audio.design_job_start" || method == "audio.design_render" || method == "audio.design_undo" ||
            method == "audio.design_redo" || method == "audio.design_reuse") {
            return SceneWrite | FilesRead;
        }
        if (method == "audio.design_save") {
            return SceneWrite | FilesRead | FilesWrite;
        }
        if (method == "audio.telemetry_get") {
            return Read;
        }
        if (method == "audio.synth_presets") {
            return Read;
        }
        if (method == "audio.synth_generate") {
            return SceneWrite | FilesRead | FilesWrite;
        }
        if (method == "audio.design_job_status") return Read;
        if (method == "audio.workspace_get") return Read;
        if (method == "audio.capture_status") return Read;
        if (method == "audio.capture_start" || method == "audio.capture_finish")
            return SceneWrite | FilesRead;
        if (method == "audio.waveform") return Read | FilesRead;
        if (method == "audio.export_start") return Read | FilesRead | FilesWrite;
        if (method == "audio.arrange_status" || method == "audio.track_list" || method == "audio.export_status" || method == "audio.clip_list") return Read;
        if (method == "audio.export_cancel") return Read | FilesWrite;
        if (method == "audio.list" || method == "audio.get" || method == "audio.status" ||
            method == "audio.domains" || method == "audio.mixer_get") return Read;
        if (method == "audio.arrange_preview" || method == "audio.track_create" || method == "audio.track_update" ||
            method == "audio.track_remove" || method == "audio.track_reorder" ||
            method == "audio.append" || method == "audio.asset_import" || method == "audio.asset_relink" ||
            method == "audio.play" || method == "audio.play_all" ||
            method == "audio.transport_batch" || method == "audio.preview" ||
            method == "audio.preview_file" || method == "audio.environment_setup" ||
            method == "audio.create" || method == "audio.update" || method == "audio.duplicate" ||
            method == "audio.thunder_setup" || method == "audio.thunder_update" ||
            method == "audio.thunder_event" || method == "audio.resume_automatic" ||
            method == "audio.clip_batch" || method == "audio.playback_update" || method == "audio.clip_create" ||
            method == "audio.clip_update" || method == "audio.clip_duplicate" ||
            method == "audio.clip_trim" || method == "audio.clip_split" ||
            method == "audio.clip_resize")
            return SceneWrite | FilesRead;
        return SceneWrite;
    }
    // ★ The two agent.* methods that WRITE. The discovery plan says agent.* is
    // read-only; rather than quietly break that rule they get their own
    // capability. send_prompt queues work for another agent, so a Read token
    // must not reach it either.
    if (method == "agent.chat_send" || method == "agent.send_prompt") return AgentChat;
    if (method == "ipc.admin.audit.export") return Admin | FilesWrite;
    if (method.rfind("ipc.admin.", 0) == 0) return Admin;
    if (method == "script.run_file") return Scripts | FilesRead;
    if (method == "addons.enable" || method == "addons.disable" || method == "addons.reload")
        return Addons;
    // project.new discards the current scene like project.open replaces it.
    if (method == "project.new") return SceneWrite;
    // scene.load only queues a project open for the Player's frame loop (Studio
    // defers it), so it carries the same authority as project.open.
    // Progress saves live in the per-game pref folder, never a caller path:
    // writing/deleting them is FilesWrite, restoring them also reads the file
    // and rewrites Blackboard state (and may queue a scene load).
    if (method == "game.save_progress" || method == "game.delete_progress")
        return FilesWrite;
    // Configure reads scene-relative GIF and PNG sources before replacing the display list.
    if (method == "game.load_progress" || method == "game.dynamic_textures")
        return FilesRead | SceneWrite;
    // game.input_record is ONE method whose `operation` field picks save/load, and the
    // capability is per method: grade the whole method for the worst operation.
    if (method == "game.input_record") return SceneWrite | FilesRead | FilesWrite;
    if (method == "project.open" || method == "scene.load" || method == "scene.import_model" ||
        method == "scene.import_vdb" ||
        method == "terrain.import_heightmap" || method == "paint.import_channel")
        return FilesRead | SceneWrite;
    // ★ scene.export_gltf lives in the `scene.` namespace but does NOT write the
    // scene - it reads it and writes a file. Without this line the namespace
    // table below would demand SceneWrite, so a read+files-write agent could not
    // export, and a scene-write agent could export without a file capability.
    // autosave_set persists a preference that decides when the app writes
    // the recovery file, so it is gated like the write itself.
    // Text models: build and patch place an object and can write a picture of it.
    if (method == "model.build" || method == "model.patch" || method == "model.add" || method == "model.set") return SceneWrite | FilesWrite;
    if (method == "wear.apply" || method == "wear.clear") return SceneWrite;
    if (method == "wear.get" || method == "wear.presets") return Read;
    if (method == "model.view" || method == "model.save") return Read | FilesWrite;
    if (method == "model.inspect" || method == "model.help" || method == "model.library") return Read;
    // Plant generator: build writes library files and may place the result in the scene.
    if (method == "vegetation.build") return SceneWrite | FilesWrite;
    if (method == "vegetation.repair") return SceneWrite | FilesRead | FilesWrite;
    if (method == "vegetation.add_to_scene") return SceneWrite | FilesRead;
    if (method == "vegetation.scene_apply") return SceneWrite;
    if (method == "terrain.get_lod") return Read;
    if (method == "terrain.set_lod") return SceneWrite;
    if (method == "vegetation.scatter") return SceneWrite;
    if (method == "vegetation.draft") return SceneWrite;
    if (method == "vegetation.catalog_preferences") return FilesRead | FilesWrite;
    if (method == "vegetation.presets") return FilesRead;
    if (method == "vegetation.load_preset") return SceneWrite | FilesRead;
    if (method == "vegetation.save_preset") return SceneWrite | FilesWrite;
    if (method.rfind("vegetation.", 0) == 0) return Read;
    if (method == "project.texture_bake_status") return Read;
    if (method == "project.texture_bake") return SceneWrite | FilesRead | FilesWrite;
    if (method == "project.save_player") return FilesRead | FilesWrite;
    if (method == "project.save" ||
        method == "project.autosave_now" ||
        method == "project.autosave_set" ||
        method == "terrain.export_heightmap" ||
        method == "paint.export_channel" || method == "scene.export_gltf" ||
        method == "scene.export_usd") return FilesWrite;
    // render.rt_pipeline_status only reports whether the RT pipeline is still
    // compiling (minutes after a shader change). Like sim.control_state it
    // changes nothing, and a Read-only agent must be able to tell "compiling"
    // from "broken" before it trusts samples == 0.
    if (method == "render.rt_pipeline_status") return Read;
    if (method == "render.gpu_timing_stats") return Read;
    if (method == "render.rt_sampling") return Read;
    // Cache size/slot report only; render.set_volume_light_cache stays Render.
    if (method == "render.volume_light_cache") return Read;
    // LOD report only; render.set_volume_march_lod stays Render.
    if (method == "render.volume_march_lod") return Read;
    // Denoiser settings/cost reports only; set_denoiser and
    // reset_denoiser_stats stay Render.
    if (method == "render.get_denoiser" || method == "render.denoiser_stats") return Read;
    // Motion profile report only; set_motion_profile stays Render.
    if (method == "render.get_motion_profile") return Read;
    // Motion AOV report (its optional sample is a read-back, it changes nothing);
    // render.set_motion stays Render.
    if (method == "render.motion_stats") return Read;
    if (method == "render.realtime_denoiser_stats") return Read;
    if (method == "render.restir_gi_stats") return Read;
    if (method == "render.upscale_stats") return Read;
    if (method.rfind("render.", 0) == 0) {
        if (method == "render.start" || method == "render.start_sequence")
            return Render | FilesWrite;
        return Render;
    }
    // ★ viewport.* drives and measures the ENGINE; it is not the `rt.ui`
    // exception, which covers panel DRAWING only. Nothing here writes to the
    // scene, so Render is the whole requirement — and authorize() is
    // fail-closed, so a namespace missing from this table is silently refused.
    // This includes the raster main-pass GPU samples in viewport.frame_timings.
    if (method.rfind("viewport.", 0) == 0) return Render;
    if (method.rfind("streaming.geometry.", 0) == 0) return Render;
    // player.* sets and measures the Player's display surface (window mode,
    // render resolution, pacing, frame timing) - the same class as viewport.*.
    if (method.rfind("player.", 0) == 0) return Render;
    // sim.control_state only reports WHO is driving the solvers and an epoch
    // counter. It changes nothing, and an agent has to be able to read it to
    // know whether its own measurement was invalidated - gating it any higher
    // would make the honest path the privileged one.
    if (method == "sim.control_state") return Read;
    // Scheduler status only reports; config/policy/wake/sleep fall to the "sim." prefix (SceneWrite).
    if (method == "sim.runtime_status") return Read;
    // sim.probe registers a transient probe but changes no scene state.
    if (method == "sim.probe") return Read;
    if (method == "timeline.transport" || method == "sim.get_mode") return Read;
    if (method == "timeline.play" || method == "timeline.pause" ||
        method == "sim.set_mode") return SceneWrite;
    if (method == "fluid.matter_models") return Read;
    if (method == "fluid.visual_samples") return Read;
    if (method == "fluid.set_visual_samples" || method == "fluid.reset_visual_samples")
        return SceneWrite;
    if (method == "fluid.get_lanes") return Read;
    if (method == "fluid.inspect_fog_fields") return Read;
    if (method == "fluid.grain_reference") return Read;
    if (method == "fluid.grain_settings") return Read;
    if (method == "fluid.particle_extremes") return Read;
    if (method == "fluid.surface_parity") return Read;
    if (method == "fluid.gas_cell_extremes") return Read;
    if (method == "fluid.sample_solid_phi") return Read;
    if (method == "fluid.set_pore_exchange") return SceneWrite;
    if (method == "fluid.set_grain_settings") return SceneWrite;
    if (method == "fluid.settle") return SceneWrite;
    if (method == "fluid.run") return SceneWrite;
    // Runtime physics queries against the live Jolt world; the writers (add/remove_constraint,
    // set_constraint_motor, apply_impulse, set_velocity) stay in the physics. namespace class.
    // list_constraints is Read through the ".list" heuristic; the two below need naming.
    if (method == "physics.raycast" || method == "physics.overlap_sphere" ||
        method == "physics.get_fluid_coupling") return Read;
    if (method == "physics.collider.proxy_set.list" ||
        method == "physics.collider.proxy_set.get" ||
        method == "physics.collider.proxy_set.sample" ||
        method == "physics.collider.proxy_set.solver_stamps") return Read;
    if (method == "rayfusion.core_status" || method == "rayfusion.validate_core" ||
        method == "rayfusion.probe_field" || method == "rayfusion.scene_as" ||
        method == "rayfusion.bake_counters") return Read;
    // Choosing the probe producer changes what the viewport renders, so it is
    // Render and not Read -- it is a measurement lever, but the measurement is
    // taken on the live image.
    if (method == "rayfusion.set_probe_producer") return Render;
    if (method == "rayfusion.screen_gi") return Read;
    if (method == "rayfusion.set_screen_gi") return Render;
    // ★ authorize() FAIL-CLOSED: bu iki satir olmadan metotlar sessizce
    //   reddedilir -- hata yok, ipucu yok.
    if (method == "rayfusion.reflections") return Read;
    if (method == "rayfusion.set_reflections") return Render;
    if (method == "rayfusion.raster_controls") return Read;
    if (method == "rayfusion.set_raster_controls") return Render;
    if (method == "rayfusion.set_probe_bounce") return Render;
    if (method == "rayfusion.set_probe_shadow_fill") return Render;
    if (method == "rayfusion.set_probe_cascades") return Render;
    if (method == "rayfusion.set_probe_overlay" || method == "rayfusion.set_probe_follow_camera") return Render;
    // The probe window decides WHERE indirect light is measured, so moving it
    // changes the image. Render, not Read: this is a measurement lever, but the
    // measurement is taken on the live viewport.
    if (method == "rayfusion.set_probe_grid") return Render;
    // sim_graph.* builds and inspects the simulation graph. Reads are harmless,
    // but building/connecting alters what the graph will drive, so the whole
    // namespace takes SceneWrite. Queries are still gated by Read below via the
    // caller's token, and authorize() is fail-closed either way.
    if (method == "sim_graph.nodes" || method == "sim_graph.evaluate" ||
        method == "sim_graph.couplings" ||
        // Bounding-volume overlap of a domain against forces/colliders. A
        // measurement, same shape as couplings above -- reads the scene,
        // changes nothing.
        method == "sim_graph.domain_intersections" ||
        // Enumerating which scoped graphs exist reads the scene and changes
        // nothing. create/delete/clear stay SceneWrite via the prefix below.
        method == "sim_graph.list") return Read;
    if (method.rfind("sim_graph.", 0) == 0) return SceneWrite;
    // sim_cache.* — status is a read; baking and clearing rewrite simulation
    // state and drop cached frames, so they take SceneWrite via the namespace
    // table below. A bake also WRITES FILES, but the directory is the caller's
    // own argument and the path gate (authorizePath) governs where it may land.
    //
    // ★ Classified through `namespaces[]` rather than a local prefix check on
    // purpose: audit_ipc_capabilities.py mirrors requiredCapabilities by parsing
    // that array, so a namespace handled only here is invisible to the audit and
    // reads as unclassified. That is how this very method pair was caught.
    if (method == "sim_cache.status") return Read;
    // perf.* — build/render timing counters. `perf.list` / `perf.get` fall
    // through to Read via the substring heuristics below; the two mutators are
    // named here because they change nothing a caller could observe as state:
    // reset zeroes a diagnostic counter and set_logging only mirrors sections
    // into the Scene Log. Neither touches the scene, the render, or a file.
    //
    // ★ Named `perf.` and NOT `profile.`: `mesh.profile.sweep.*` already exists
    // and means a profile CURVE. Two unrelated meanings of one word in one
    // method table is a reading trap, not a naming preference.
    if (method == "perf.reset" || method == "perf.set_logging") return Read;
    // GPU kernel timing: a pure diagnostic pair. Reading returns an accumulator
    // and the toggle only makes the compute backend write timestamps around its
    // own dispatches — it changes no scene, render or file state. Named here
    // rather than left to the substring heuristics because neither name ends in
    // .get/.list and "set_" would otherwise read as a mutator.
    if (method == "perf.gpu_kernel_timings" ||
        method == "perf.set_gpu_kernel_timing") return Read;
    // Changes how the NEXT acceleration structures are allocated: a render
    // setting, not a diagnostic toggle. (perf.get_gpu_memory is Read via .get.)
    if (method == "perf.set_blas_compaction") return Render;
    if (method == "spline.animation.self_test") return Read;
    // scene.raycast measures what is under a ray and mutates nothing. Without
    // this line the "scene." namespace below would classify it as SceneWrite and
    // a read-capability agent could not use the one method that tells it where a
    // surface actually is.
    if (method == "scene.usd_status") return Read;
    if (method == "scene.raycast") return Read;
    if (method == "blueprint.patch" || method == "blueprint.export" ||
        method == "blueprint.from_yaml" ||
        method == "prefab.list") return Read;
    // Teshis, yalnizca OKUR: kamera isinini kurar, iki secim yolunu ayri ayri
    // sorar ve cevaplarini raporlar. Hicbir secimi DEGISTIRMEZ -- degistirseydi
    // olctugu durumu bozan bir enstruman olurdu.
    if (method == "scene.pick_ray") return Read;
    // GPU secimi de yalnizca OKUR: bir obje-ID hedefi cizip tek piksel geri
    // okur, secimi DEGISTIRMEZ.
    if (method == "scene.pick_gpu") return Read;
    // Outliner eye. get_visible only reads flags and backend masks; set_visible
    // changes what renders and marks the project modified.
    if (method == "scene.get_visible") return Read;
    if (method == "scene.set_visible") return SceneWrite;
    if (method == "scene.get_ray_visibility") return Read;
    if (method == "scene.set_ray_visibility") return SceneWrite;
    // scene.export_estimate writes NOTHING - not the scene, not a file. It only
    // reports what an export WOULD cost, so it must not demand FilesWrite the
    // way scene.export_gltf does, and must not fall through to SceneWrite.
    if (method == "scene.export_estimate") return Read;
    if (method == "geometry_cache.self_test") return Read;
    if (method == "request_render" || method == "reset_accumulation") return Render;
    // Profile sweep preview/self-test only allocate transient flat geometry; they
    // do not publish to the scene and are therefore safe for read-capability IPC.
    if (method == "mesh.profile.sweep.preview" ||
        method == "mesh.profile.sweep.self_test" ||
        method == "mesh.profile.revolve.preview" ||
        method == "mesh.profile.revolve.self_test" ||
        method == "mesh.profile.loft.preview" ||
        method == "mesh.profile.loft.self_test") return Read;
    if (method == "mesh.profile.sweep.commit" ||
        method == "mesh.profile.revolve.commit" ||
        method == "mesh.profile.loft.commit") return SceneWrite;
    if (method == "mesh.asset.validate" || method == "mesh.operation.plan" ||
        method == "mesh.operation.self_test" || method == "mesh.tools.describe") return Read;
    if (method == "anim.physical.secondary") return SceneWrite;
    if (method == "rig.face.get") return Read;
    if (method == "rig.face.set") return SceneWrite;
    if (method == "rig.anatomy.get") return Read;
    if (method == "rig.anatomy.set") return SceneWrite;
    if (method == "mesh.shapes.list") return Read;
    if (method == "mesh.shapes.add" || method == "mesh.shapes.set_weight") return SceneWrite;
    if (method == "mesh.operation.commit_positions") return SceneWrite;
    // Polygon editing. Selection and state are reads; every operator rebuilds
    // topology and records undo, so they are SceneWrite.
    //
    // ★ mesh.edit.get_state / get_selection build the editable cache to answer,
    // but they REPORT topology and selection rather than changing either, so
    // they stay Read -- a read-only agent must be able to ask which faces an
    // operator would touch without being able to run one.
    if (method == "mesh.edit.get_state" || method == "mesh.edit.get_selection") return Read;
    // The selection setters change what the next operator will act on, which
    // is effectively staging a scene edit, so they carry SceneWrite with the
    // operators rather than a weaker grade of their own.
    if (method == "mesh.edit.begin" || method == "mesh.edit.select" ||
        method == "mesh.edit.select_by_normal" || method == "mesh.edit.select_by_box" ||
        method == "mesh.edit.clear_selection") return SceneWrite;
    if (method == "mesh.extrude" || method == "mesh.inset" || method == "mesh.bevel" ||
        method == "mesh.loop_cut" || method == "mesh.dissolve_edges" ||
        method == "mesh.dissolve_vertices" || method == "mesh.merge_vertices" ||
        method == "mesh.weld_vertices" || method == "mesh.boolean") return SceneWrite;
    if (method == "rig.preview_bind" || method == "rig.preview_fit" ||
        method == "rig.preflight" || method == "rig.weight_stats" ||
        method == "rig.suggest_joint_profile" ||
        method == "rig.preview_envelope_weights" || method == "rig.preview_rom_test" ||
        method == "rig.preview_motion" || method == "rig.list_motions" || method == "rig.list_bodies" ||
        method == "rig.auto_landmarks" || method == "rig.preview_geodesic_weights")
        return Read;
#ifndef RT_PLAYER
    if (method == "rig.studio" || method == "rig.set_studio_stage") return SceneWrite;
#endif
    if (method == "control.list" || method == "control.get") return Read;
    if (method == "control.set" || method == "control.select" ||
        method == "control.reset" || method == "control.mirror")
        return SceneWrite;
    if (method == "terrain.tracks.get" || method == "terrain.tracks.stats") return Read;
    if (method == "terrain.tracks.set" || method == "terrain.tracks.clear") return SceneWrite;
    if (method == "mech.get" || method == "mech.get_channels" || method == "mech.state" ||
        method == "mech.get_chase_camera")
        return Read;
    if (method == "mech.load") return SceneWrite | FilesRead;
    if (method == "mech.save") return SceneWrite | FilesWrite;
    if (method == "mech.create" || method == "mech.set_part" ||
        method == "mech.set_channel" || method == "mech.remove" ||
        method == "mech.set_mode" || method == "mech.set_driver" || method == "mech.reset" ||
        method == "mech.set_chase_camera")
        return SceneWrite;
    // Read-only methods whose names miss the substring heuristics below.
    if (method == "material.info" || method == "material.of_object" ||
        method == "anim.preview_clip_binding" || method == "anim.sample_clip_binding" ||
        method == "material.memory" || method == "material.textures" || method == "nodes.graphs" ||
        // Attribute measurement (rt.attr.stats): "stats" does not match the
        // ".status" substring heuristic below, so it needs an explicit entry
        // the same way particle.stats does.
        method == "attr.stats" ||
        // Erosion mass ledger and drainage diagnostics: read-only, and the
        // name matches none of the substring heuristics below, so without this
        // entry it would fall through to the terrain. namespace and be graded
        // SceneWrite -- a measurement that needs write authority is a
        // measurement scripts stop taking.
        method == "terrain.erosion_stats" ||
        // Landform shape statistics, measured on the baked heightfield.
        // Same reason as erosion_stats: "stats" matches none of the
        // substring heuristics, so without this line it falls through to
        // the terrain. namespace and is graded SceneWrite.
        method == "terrain.landform_stats" ||
        // Live analysis-field measurement; reads published scalar arrays and
        // changes neither graph nor terrain state.
        method == "terrain.field_stats" ||
        // Live gas-field measurement (plume extent, cap height, fill). Reads
        // the stepped grid and changes nothing. Same reason as the terrain
        // stats above: "measure_plume" matches none of the substring
        // heuristics below, so without this line it falls through to the
        // gas. namespace and is graded SceneWrite -- and a measurement that
        // needs write authority is a measurement scripts stop taking.
        method == "gas.measure_plume" ||
        // Same reason: it reads the stepped grid and writes nothing.
        method == "gas.field_stats" ||
        // Same reason: "step_stats" matches none of the substring heuristics
        // below, so it would fall through to the gas. namespace and be
        // graded SceneWrite. It reads last step's timers and mutates nothing.
        method == "gas.step_stats" ||
        // GPU wet paint measurements: the last tick's counters and the atlas
        // coverage reduction. Neither writes paint; "wet_status" / "wet_coverage"
        // match none of the substring heuristics, so without this line they
        // would fall through to the paint. namespace as SceneWrite.
        method == "input.body_poses" || method == "input.body_proxies" ||
        method == "perception.status" ||
        method == "game.rules" || method == "game.modules" ||
        method == "game.surface_query" || method == "game.list_progress" ||
        method == "anim.external_poses" ||
        method == "paint.wet_status" || method == "paint.wet_coverage" ||
        method == "paint.wet_design" ||
        method == "forcefield.evaluate" || method == "particle.stats" ||
        method == "particle.emitters" || method == "anim.characters" ||
        method == "anim.character" || method == "anim.clips" ||
        method == "anim.graph_status" ||
        method == "anim.physical.status" ||
        // Live state machine snapshot: current state, transition progress and
        // whether each state's pose input actually resolves. Read-only, and
        // "state_machines" matches none of the substring heuristics below, so
        // without this line it falls through to the anim. namespace and is
        // graded SceneWrite -- a measurement that needs write authority is a
        // measurement scripts stop taking.
        method == "anim.state_machines" ||
        // Raw imported-clip counters. Read-only, and neither name matches the
        // .get/.list/.status substring heuristics below.
        method == "anim.source_clips" || method == "anim.source_channels" ||
        method == "matter.exchanges" ||
        method == "msf.fields" ||
        method == "msf.water_budget" ||
        method == "templates.refresh" || method == "templates.validate" ||
        method == "templates.prepare" ||
        // Atmosphere measurements: pure reads whose names match none of the
        // substring heuristics below, so the world. namespace would grade them
        // SceneWrite.
        method == "world.atmosphere_stats" || method == "world.sample_climate" ||
        method == "world.cloud_stats" || method == "world.sample_clouds" ||
        method == "world.spawned" || method == "world.changes" || method == "world.plants" ||
        method == "fauna.species" || method == "fauna.sample" ||
        method == "fauna.behavior.probe" ||
        method == "fauna.habitat_regions.get" ||
        method == "fauna.birds.around" || method == "fauna.fish.around" ||
        method == "fauna.animals.around" || method == "fauna.around" ||
        method == "ecosystem.preview" || method == "ecosystem.why" ||
        method == "world.sample_weather_local" || method == "world.local_weather_stats" ||
        method == "observe.spatial" || method == "observe.check_invariants")
        return Read;
    // Drafts live in memory; no scene or project change.
    if (method == "fauna.author.families" || method == "fauna.author.build" ||
        method == "fauna.author.preview") return Read;
    if (method == "fauna.author.capture_edits") return Read;
    if (method == "fauna.author.add_editable" || method == "fauna.author.apply_edits")
        return SceneWrite;
    if (method == "fauna.author.export") return Read | FilesWrite;
    if (method == "asset.sources" || method == "asset.search" || method == "asset.info" ||
        method == "asset.jobs" || method == "asset.credits") return Read;
    if (method == "asset.fetch" || method == "asset.cancel" || method == "asset.settings")
        return Read | FilesWrite;
    if (method == "asset.add") return SceneWrite | FilesRead | FilesWrite;
    // Writes a JPEG to the caller's path, so it carries FilesWrite like render.start.
    if (method == "observe.snapshot") return Read | FilesWrite;
    if (method == "sim.domain_snapshot") return SceneWrite | FilesRead | FilesWrite;
    // Foliage wind diagnostics: bake report and plant spring readback. The
    // probe only arms a GPU copy (no scene state), so both are Read.
    if (method == "scatter.wind_hierarchy" || method == "scatter.wind_probe") return Read;
    // Water reads that the substring heuristics miss. The wave probe only arms
    // a GPU copy (no scene state), like scatter.wind_probe.
    if (method == "water.query" || method == "water.query_batch" || method == "water.cascade_info" ||
        method == "water.shore_status" || method == "water.wave_probe" ||
        method == "water.dynamic_status" || method == "water.river_flow" ||
        method == "water.rt_status")
        return Read;
    const bool read_method = method == "version" || method == "project.path" ||
        method == "undo_description" || method == "redo_description" ||
        method.find(".get") != std::string::npos || method.find(".list") != std::string::npos ||
        method.find(".status") != std::string::npos || method.find(".types") != std::string::npos ||
        method.find(".object_exists") != std::string::npos ||
        method.find(".sample_height") != std::string::npos ||
        method.rfind("agent.", 0) == 0;
    if (read_method) return Read;
    // These MUST be the namespaces RtIpc.cpp::dispatchMethod actually uses —
    // a name that is here but never dispatched is dead, and a dispatched name
    // that is missing here silently fail-closes in authorize(). They were once
    // singular ("light.", "node.", "modifier.") while every method was plural,
    // which cost 14 write methods; scripts/audit_ipc_capabilities.py now diffs
    // the two files so the pair cannot drift apart again.
    static const char* namespaces[] = {
        "input.", "perception.", "game.", "hud.", "blueprint.", "prefab.",
        "uv.",
        "scene.", "select.", "material.", "lights.", "timeline.", "camera.", "spline.", "geometry_cache.", "mesh.profile.",
        "world.", "fauna.", "asset.", "inventory.", "ecosystem.", "post.", "anim.", "rig.", "nodes.", "modifiers.",
        "scatter.", "physics.", "forcefield.", "particle.", "fluid.", "gas.", "msf.", "terrain.", "water.",
        // Substance library: list/get are Read by the heuristics above;
        // derive/set/remove edit project substances (SceneWrite).
        "substance.",
        // Shared simulation colliders (rt.collider parity). `collider.list` and
        // `collider.get` fall through to Read above; create/update/remove/
        // rebuild_sdf land here as SceneWrite.
        "collider.",
        // Emitters. `flow_source.list`/`.get` fall through to Read above via the
        // substring heuristics; create/update/remove land here as SceneWrite.
        "flow_source.",
        // ★ Domain-level simulation verbs that belong to NEITHER gas nor fluid,
        //   because both share one grid-domain descriptor. `sim.control_state`
        //   falls through to Read above; `sim.move_domain` lands here as
        //   SceneWrite. Without this prefix authorize() fails closed and the
        //   method is rejected with no diagnostic at all.
        "sim.",
        // Editor view state. `editor.get_state` falls through to Read above via
        // the `.get` heuristic; set_bottom_editor/set_node_domain land here.
        // ★ Named `editor.` and NOT `ui.` on purpose: rt.ui draws your own panel
        // and stays in-process, rt.editor reports which editor is showing and is
        // a value. One namespace for both would blur the only line that makes
        // the drawing exemption defensible.
        // ★★ Do not put quoted text in a comment inside this array —
        // audit_ipc_capabilities.py scrapes string literals out of it and read
        // the quoted phrases above as two dead namespaces.
        "editor.",
        // Bake and cache control. `sim_cache.status` falls through to Read above
        // via the `.status` heuristic; bake/clear land here as SceneWrite.
        "sim_cache.",
        "hair.", "paint.", "sculpt.", "debris.", "templates.", "project.", "undo", "redo"
    };
    for (const char* prefix : namespaces)
        if (method.rfind(prefix, 0) == 0) return SceneWrite;
    return 0;
}

bool parseIpv4(const std::string& text, uint32_t& output) {
    std::istringstream stream(text);
    int a = -1, b = -1, c = -1, d = -1;
    char dot1 = 0, dot2 = 0, dot3 = 0, extra = 0;
    if (!(stream >> a >> dot1 >> b >> dot2 >> c >> dot3 >> d) ||
        (stream >> extra) || dot1 != '.' || dot2 != '.' || dot3 != '.' ||
        a < 0 || a > 255 || b < 0 || b > 255 ||
        c < 0 || c > 255 || d < 0 || d > 255) return false;
    output = (static_cast<uint32_t>(a) << 24u) |
             (static_cast<uint32_t>(b) << 16u) |
             (static_cast<uint32_t>(c) << 8u) | static_cast<uint32_t>(d);
    return true;
}

bool addressAllowed(const std::string& address, const std::vector<std::string>& cidrs) {
    if (cidrs.empty()) return true;
    uint32_t candidate = 0;
    if (!parseIpv4(address, candidate)) return false;
    for (const auto& rule : cidrs) {
        const size_t slash = rule.find('/');
        const std::string network_text = rule.substr(0, slash);
        int bits = 32;
        try { if (slash != std::string::npos) bits = std::stoi(rule.substr(slash + 1)); }
        catch (...) { continue; }
        uint32_t network = 0;
        if (bits < 0 || bits > 32 || !parseIpv4(network_text, network)) continue;
        const uint32_t mask = bits == 0 ? 0u : 0xffffffffu << (32 - bits);
        if ((candidate & mask) == (network & mask)) return true;
    }
    return false;
}

bool validCidr(const std::string& cidr) {
    const size_t slash = cidr.find('/');
    uint32_t ignored = 0;
    int bits = 32;
    try { if (slash != std::string::npos) bits = std::stoi(cidr.substr(slash + 1)); }
    catch (...) { return false; }
    return bits >= 0 && bits <= 32 && parseIpv4(cidr.substr(0, slash), ignored);
}

bool pathWithin(const std::filesystem::path& candidate,
                const std::filesystem::path& root) {
    auto candidate_it = candidate.begin();
    for (auto root_it = root.begin(); root_it != root.end(); ++root_it, ++candidate_it) {
        if (candidate_it == candidate.end()) return false;
#ifdef _WIN32
        std::wstring lhs = candidate_it->wstring(), rhs = root_it->wstring();
        std::transform(lhs.begin(), lhs.end(), lhs.begin(), ::towlower);
        std::transform(rhs.begin(), rhs.end(), rhs.begin(), ::towlower);
        if (lhs != rhs) return false;
#else
        if (*candidate_it != *root_it) return false;
#endif
    }
    return true;
}

} // namespace

bool initialize(const std::string& bootstrap_token, uint32_t bootstrap_capabilities,
                const std::vector<std::string>& bootstrap_allowed_cidrs,
                const std::string& optional_store_path, std::string& error) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!std::all_of(bootstrap_allowed_cidrs.begin(), bootstrap_allowed_cidrs.end(), validCidr)) {
        error = "invalid bootstrap IPv4 CIDR rule"; return false;
    }
    g_store_path = optional_store_path.empty() ? defaultStorePath()
                                               : std::filesystem::path(optional_store_path);
    if (!loadLocked(error)) return false;
    if (!bootstrap_token.empty()) {
        std::string digest;
        if (!sha256(bootstrap_token, digest)) { error = "cannot hash bootstrap IPC token"; return false; }
        auto existing = std::find_if(g_tokens.begin(), g_tokens.end(), [&](const StoredToken& value) {
            return constantTimeEqual(value.digest, digest);
        });
        if (existing == g_tokens.end()) {
            StoredToken token;
            if (!randomHex(8, token.id)) { error = "cannot create IPC token id"; return false; }
            token.display_name = "Environment bootstrap";
            token.digest = std::move(digest);
            token.capabilities = bootstrap_capabilities;
            token.allowed_cidrs = bootstrap_allowed_cidrs;
            token.created_at = unixNow();
            g_tokens.push_back(std::move(token));
        } else {
            existing->capabilities = bootstrap_capabilities;
            existing->allowed_cidrs = bootstrap_allowed_cidrs;
            existing->revoked = false;
        }
        if (!saveLocked(error)) return false;
    }
    g_initialized = true;
    return true;
}

void shutdown() noexcept {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_initialized) { std::string ignored; saveLocked(ignored); }
    g_tokens.clear(); g_store_path.clear(); g_initialized = false;
}

Authentication authenticate(const std::string& raw_token,
                            const std::string& remote_address) {
    Authentication result;
    std::string digest;
    if (!sha256(raw_token, digest)) { result.error = "token hashing failed"; return result; }
    const int64_t now = unixNow();
    std::lock_guard<std::mutex> lock(g_mutex);
    for (auto& token : g_tokens) {
        if (!constantTimeEqual(token.digest, digest)) continue;
        if (token.revoked) { result.error = "token revoked"; return result; }
        if (token.expires_at > 0 && token.expires_at <= now) {
            result.error = "token expired"; return result;
        }
        if (!addressAllowed(remote_address, token.allowed_cidrs)) {
            result.error = "source address denied"; return result;
        }
        token.last_used_at = now;
        result.ok = true; result.token_id = token.id; result.capabilities = token.capabilities;
        return result;
    }
    result.error = "authentication failed";
    return result;
}

bool editsProject(const std::string& method) {
    if (method == "vegetation.build" || method == "vegetation.save_preset" ||
        method == "vegetation.scatter") return false; // library files; the scatter actions mark themselves
    for (const char* prefix : {"scene.", "terrain.", "nodes.", "material.", "scatter.",
                               "vegetation.", "water.", "world.", "lights."}) {
        if (method.rfind(prefix, 0) == 0) return (requiredCapabilities(method) & SceneWrite) != 0;
    }
    if (method == "mesh.shapes.add" || method == "mesh.shapes.set_weight") return true;
    if (method == "rig.face.set" || method == "rig.anatomy.set") return true;
    return false;
}

bool authorize(uint32_t capabilities, const std::string& method, std::string& error) {
    if (method == "asset.add" || method == "asset.settings") {
        error = "method requires an unrestricted local Studio session: " + method;
        return false;
    }
    const uint32_t required = requiredCapabilities(method);
    if (required == 0) {
        error = "method is not enabled for remote IPC: " + method; return false;
    }
    if ((capabilities & required) != required) {
        error = "token lacks capability for method: " + method; return false;
    }
    return true;
}

bool authorizePath(const std::string& method, const std::string& path,
                   std::string& error) {
    const bool output = method == "scene.export_usd" || method == "project.save" || method == "project.save_player" ||
                        method == "terrain.export_heightmap" ||
                        method == "paint.export_channel" || method == "render.start" ||
                        method == "render.start_sequence" || method == "ipc.admin.audit.export" ||
                        method == "observe.snapshot";
    const char* root_text = std::getenv(output ? "RAYTROPHI_REMOTE_IPC_EXPORT_ROOT"
                                               : "RAYTROPHI_REMOTE_IPC_WORKSPACE_ROOT");
    if (!root_text || !*root_text) return true;
    std::error_code ec;
    const auto root = std::filesystem::weakly_canonical(std::filesystem::path(root_text), ec);
    if (ec) { error = "configured IPC path root is invalid"; return false; }
    std::filesystem::path requested(path);
    if (method == "scene.import_model") {
        auto extension = requested.extension().string();
        for (char& c : extension) {
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
        if (extension == ".usd" || extension == ".usda" ||
            extension == ".usdc" || extension == ".usdz") {
            error = "USD references require an unrestricted local Studio session";
            return false;
        }
    }
    if (method == "project.save_player" && !requested.is_absolute()) {
        error = "remote Player export requires an absolute path under the export root";
        return false;
    }
    if (requested.is_relative()) requested = root / requested;
    const auto canonical = std::filesystem::weakly_canonical(requested, ec);
    if (ec || !pathWithin(canonical, root)) {
        error = "path is outside the configured IPC root"; return false;
    }
    return true;
}

bool createToken(const std::string& display_name, uint32_t capabilities,
                 const std::vector<std::string>& allowed_cidrs,
                 int64_t expires_at, TokenInfo& out_info,
                 std::string& out_raw_token, std::string& error) {
    constexpr uint32_t all_capabilities = Read | SceneWrite | Render | FilesRead |
                                          FilesWrite | Scripts | Addons | Admin |
                                          AgentChat;
    if (display_name.empty() || capabilities == 0 || (capabilities & ~all_capabilities) != 0) {
        error = "token name and valid capabilities are required"; return false;
    }
    if (expires_at > 0 && expires_at <= unixNow()) {
        error = "token expiry must be in the future"; return false;
    }
    if (!std::all_of(allowed_cidrs.begin(), allowed_cidrs.end(), validCidr)) {
        error = "invalid IPv4 CIDR rule"; return false;
    }
    StoredToken token;
    std::string secret;
    if (!randomHex(8, token.id) || !randomHex(32, secret)) { error = "secure token generation failed"; return false; }
    out_raw_token = "rt_" + secret;
    if (!sha256(out_raw_token, token.digest)) { out_raw_token.clear(); error = "token hashing failed"; return false; }
    token.display_name = display_name; token.capabilities = capabilities;
    token.allowed_cidrs = allowed_cidrs;
    token.created_at = unixNow(); token.expires_at = expires_at;
    std::lock_guard<std::mutex> lock(g_mutex);
    g_tokens.push_back(token);
    if (!saveLocked(error)) { g_tokens.pop_back(); out_raw_token.clear(); return false; }
    out_info = token; return true;
}

bool revokeToken(const std::string& token_id, std::string& error) {
    std::lock_guard<std::mutex> lock(g_mutex);
    auto token = std::find_if(g_tokens.begin(), g_tokens.end(), [&](const StoredToken& value) { return value.id == token_id; });
    if (token == g_tokens.end()) { error = "token not found"; return false; }
    token->revoked = true;
    return saveLocked(error);
}

bool updateToken(const std::string& token_id, uint32_t capabilities,
                 const std::vector<std::string>& allowed_cidrs,
                 int64_t expires_at, std::string& error) {
    constexpr uint32_t all = Read | SceneWrite | Render | FilesRead | FilesWrite |
                             Scripts | Addons | Admin | AgentChat;
    if (capabilities == 0 || (capabilities & ~all) != 0 ||
        (expires_at > 0 && expires_at <= unixNow()) ||
        !std::all_of(allowed_cidrs.begin(), allowed_cidrs.end(), validCidr)) {
        error = "invalid token policy"; return false;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    const auto found = std::find_if(g_tokens.begin(), g_tokens.end(),
        [&](const StoredToken& token) { return token.id == token_id; });
    if (found == g_tokens.end() || found->revoked) {
        error = "active token not found"; return false;
    }
    const auto previous = *found;
    found->capabilities = capabilities; found->allowed_cidrs = allowed_cidrs;
    found->expires_at = expires_at;
    if (!saveLocked(error)) { *found = previous; return false; }
    return true;
}

bool rotateToken(const std::string& token_id, TokenInfo& out_info,
                 std::string& out_raw_token, std::string& error) {
    std::lock_guard<std::mutex> lock(g_mutex);
    auto old = std::find_if(g_tokens.begin(), g_tokens.end(), [&](const StoredToken& value) { return value.id == token_id; });
    if (old == g_tokens.end()) { error = "token not found"; return false; }
    StoredToken replacement;
    std::string secret;
    if (!randomHex(8, replacement.id) || !randomHex(32, secret)) {
        error = "secure token generation failed"; return false;
    }
    out_raw_token = "rt_" + secret;
    if (!sha256(out_raw_token, replacement.digest)) {
        out_raw_token.clear(); error = "token hashing failed"; return false;
    }
    replacement.display_name = old->display_name;
    replacement.capabilities = old->capabilities;
    replacement.allowed_cidrs = old->allowed_cidrs;
    replacement.created_at = unixNow();
    replacement.expires_at = old->expires_at;
    const size_t old_index = static_cast<size_t>(std::distance(g_tokens.begin(), old));
    const bool previous_revoked = old->revoked;
    g_tokens[old_index].revoked = true;
    g_tokens.push_back(replacement);
    if (!saveLocked(error)) {
        g_tokens.pop_back(); g_tokens[old_index].revoked = previous_revoked;
        out_raw_token.clear(); return false;
    }
    out_info = replacement; return true;
}

std::vector<TokenInfo> listTokens() {
    std::lock_guard<std::mutex> lock(g_mutex);
    std::vector<TokenInfo> result;
    result.reserve(g_tokens.size());
    for (const auto& token : g_tokens) result.push_back(token);
    return result;
}

} // namespace rtipc_security
