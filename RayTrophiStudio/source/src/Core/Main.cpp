#ifndef RT_PLAYER
#include "../Hair/HairUploadPolicy.h"
#include "../Hair/HairRasterPoseHandoff.h"
#include "Import/StudioUsd.h"
#endif
#include "Core/StudioLaunchOptions.h"
#include "Core/AppWindow.h"
#include "Core/AppFrame.h"
#include "Core/VulkanSceneSync.h"
#include "Paint/WetPaintGpu.h"
#include "Core/StudioPlayPaint.h"
#include "PostProcess/PostSurface.h"
#include "Core/FatalSignalTrace.h"
#include "Backend/VulkanRecoveryPolicy.h"
#include "Backend/VulkanRTOptimizer.h"
#include "Viewport/ViewportGpuWorkPolicy.h"
#include "Game/GameRuntime.h"
#include "Mech/MechScene.h"
#include "Mech/MechChaseCamera.h"
#include "Game/DynamicTextures.h"
#include "Viewport/ViewportPresentationStats.h"
#include "PostProcess/PostService.h"
#include <OpenImageDenoise/oidn.h>
#include <SDL_main.h> 
#include <fstream>
#include <locale>
#include <chrono>
#include <vector>
#include <atomic>
#include <thread>
#include <future>
#include <algorithm>
#include <cmath>
#include <execution>
#include <numeric>
#include <exception>
#include <csignal>
#include <cstring>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <string_view>
#include <SDL_image.h>
#include "Renderer.h"
#include "Autosave.h"
#include "VolumetricRenderer.h"
#include "PerfProfile.h"
#include "UI/UvEditorUI.h"
#include "Backend/IBackend.h"
#include "Backend/OptixBackend.h"
#include "Backend/VulkanBackend.h"
#include "Backend/MeshTopologyEdits.h"
#include "LiveWorld/SceneSpawns.h"
#include "LiveWorld/WorldState.h"
#include "Backend/IViewportBackend.h"
#include "Backend/VulkanViewportBackend.h"
#include "Core/RenderStateManager.h"
#include "CPUInfo.h"

#include "imgui.h"
#include "ImGuizmo.h"
#include "imgui_impl_sdl2.h"
#include "imgui_impl_sdlrenderer2.h"  // De�i�tirildi: sdlrenderer2
#include <scene_ui.h>
#include "Animation/RigPoseView.h"
#include "Animation/DeferredCpuSkinning.h"
#include "Api/RtApiViewport.h"
#include "Api/RtApiRender.h"
#include "Api/RtApiCore.h"
#include "Api/RtApiCamera.h"
#include "Api/RtApiPerf.h"
#include "Api/RtApiProject.h"
#include "Api/RtApiRealtimeDenoiser.h"
#include "Api/RtApiDenoiser.h"
#include "Api/RtPython.h"
#include "Api/RtIpc.h"

#include "EmbreeBVH.h"
#ifndef RT_PLAYER
#include "Vegetation/VegetationScene.h"
#include "../Vegetation/PlantWindClock.h"
#include "Vegetation/PlantWind.h"
#endif
#include "ParallelBVHNode.h"
#include "scene_ui_guides.hpp"  // Viewport guides (safe areas, letterbox, grids)
#include "Template/TemplateSession.h"
#include "ColorProcessingParams.h"
#include "Stylize/StylizePostProcess.h"
#include "Stylize/StylizeKernel.h"
#include "CameraPresets.h"
#include "Jolt/JoltSmokeTest.h"  // Faz 0: --jolt-selftest link/runtime proof
#include "MeshEdit/HalfEdgeMesh.h"  // edit mode Faz 1: --hemesh-selftest
#include "MeshEdit/MeshTool.h"      // shared edit tool discovery registry
#include "scene_data.h"       // Added explicit include
#include "AnimationNodes.h"
#include "OptixWrapper.h"     // Added explicit include
#include "SceneSelection.h"   // Added explicit include
#include "Triangle.h"         // Added for CPU sync
#include "HittableInstance.h" // Added for instance CPU sync
#include "MaterialManager.h"
#include "PrincipledBSDF.h"
#include "Volumetric.h"
#include "TerrainManager.h"
#include "WaterSystem.h"      // Added for WaterManager
#include "Water/WaterInteractionQueue.h"
#include "Water/WaterRiverFlowBake.h"
#include "Water/WaterShoreBake.h"
#include "Water/WaterWorld.h"
#include "VDBVolumeManager.h"

#include <filesystem>
#include <windows.h>
#include <commdlg.h>
#include <malloc.h>
#include "SplashScreen.h"  // Splash screen support
#include <cstdlib>
// stb_image / stb_image_write / tinyexr implementations: Utils/ImageCodecs.cpp
#include "stb_image.h"
#include "stb_image_write.h"
// Fix Windows.h min/max macro conflicts
#ifdef min
#undef min
#endif
#ifdef max
#undef max
#endif
#define NOMINMAX
#include "tinyexr.h"
#include <InstanceManager.h>
#include "DllLoadPolicy.h"
#include "Atmosphere/AtmosphereLocalWeather.h"
#include "../Atmosphere/StudioAtmosphere.h"
#include "Atmosphere/LightningStrikeResolver.h"

// ★★★ Ilk CUDA hatasi mandali (OptixWrapper.cpp). Cokme kaydina DURUM olarak
//   basilir: "std::terminate" ile "CUDA 719"dan hangisinin once oldugunu
//   iki ayri satiri saat saat karsilastirarak degil, TEK satirda okuyabilmek
//   icin. Cokme sirasinda hangisinin SEBEP oldugu tam olarak bu siraya bagli.
#ifdef _WIN32
#include <dbghelp.h>
#pragma comment(lib, "dbghelp.lib")   // vcxproj'a dokunmadan baglanir
#endif

int rtOptixFirstCudaError();
std::string rtOptixFirstCudaErrorSite();

namespace {
bool g_startupDiagVerbose = false;
// main() left through its catch. The atexit cleanup below must not take the
// report with it: "no crash log" would then read as "a clean exit".
bool g_fatalExitLogged = false;
constexpr const char* kStartupDiagVersion = "startup_diag_v3_2026_03_01";

constexpr DWORD kMsCppException = 0xE06D7363;
constexpr DWORD kDbgPrintExceptionC = 0x40010006;
constexpr DWORD kDbgPrintExceptionWideC = 0x4001000A;

bool isBenignStatusException(DWORD code) {
    return code == kDbgPrintExceptionC ||
           code == kDbgPrintExceptionWideC ||
           code == EXCEPTION_BREAKPOINT ||
           code == EXCEPTION_SINGLE_STEP;
}

bool isFatalExceptionCode(DWORD code) {
    return code == EXCEPTION_ACCESS_VIOLATION ||
           code == EXCEPTION_STACK_OVERFLOW ||
           code == EXCEPTION_ILLEGAL_INSTRUCTION ||
           code == EXCEPTION_IN_PAGE_ERROR ||
           code == EXCEPTION_ARRAY_BOUNDS_EXCEEDED ||
           code == EXCEPTION_DATATYPE_MISALIGNMENT ||
           code == EXCEPTION_INT_DIVIDE_BY_ZERO ||
           code == EXCEPTION_PRIV_INSTRUCTION ||
           code == 0xC0000374; // STATUS_HEAP_CORRUPTION
}

const char* exceptionSeverityTag(DWORD code) {
    if (isFatalExceptionCode(code)) return "FATAL";
    if (code == kMsCppException) return "WARN";  // often first-chance, may be handled safely
    return "WARN";
}

bool shouldLogExceptionOnce(DWORD code, const void* address) {
    static std::mutex seenLock;
    static std::unordered_set<std::string> seen;

    std::ostringstream key;
    key << std::hex << code << "@" << address;
    const std::string keyStr = key.str();

    std::lock_guard<std::mutex> guard(seenLock);
    auto [it, inserted] = seen.insert(keyStr);
    return inserted;
}

bool hasArg(int argc, char* argv[], std::string_view arg) {
    for (int i = 1; i < argc; ++i) {
        if (argv[i] && std::string_view(argv[i]) == arg) {
            return true;
        }
    }
    return false;
}

}

extern std::unique_ptr<Backend::IBackend> g_backend;

namespace {
Backend::ViewportMode viewportModeFromShadingMode(int shadingMode) {
    switch (shadingMode) {
        case 0: return Backend::ViewportMode::Solid;
        case 1: return Backend::ViewportMode::MaterialPreview;
        case 3: return Backend::ViewportMode::Matcap;
        case 2:
        default:
            return Backend::ViewportMode::Rendered;
    }
}

bool isInteractiveViewportShadingMode(int shadingMode) {
    return shadingMode != 2;
}

bool isVulkanInteractiveViewportActive(bool viewportBackendActive, int shadingMode) {
    // Interactive viewport shading modes use a dedicated viewport backend that is
    // intentionally separate from the selected render device for Rendered mode.
    return viewportBackendActive && isInteractiveViewportShadingMode(shadingMode);
}

bool isActiveRenderBackendVulkan() {
    return dynamic_cast<Backend::VulkanBackendAdapter*>(g_backend.get()) != nullptr;
}

bool isActiveRenderBackendOptix() {
    return dynamic_cast<Backend::OptixBackend*>(g_backend.get()) != nullptr;
}

bool isActiveRenderBackendGpu() {
    return isActiveRenderBackendVulkan() || isActiveRenderBackendOptix();
}

void prepareCpuPickingState(SceneData& scene, SceneUI& ui) {
    ui.rebuildMeshCache(scene.world.objects);
    ui.syncAllTransformedVertices(scene);
    ui.picking_vertices_synced = true;
}

#ifdef _WIN32
bool canLoadRuntimeDll(const char* dllName) {
    if (!dllName || !dllName[0]) return false;

    HMODULE h = LoadLibraryExA(dllName, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!h) {
        h = LoadLibraryExA(dllName, nullptr, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    }
    if (!h) {
        h = LoadLibraryA(dllName);
    }
    if (!h) {
        return false;
    }

    FreeLibrary(h);
    return true;
}

bool g_vcRuntimeMissing = false;
std::string g_vcRuntimeMissingList;

void checkVcRuntimeRedistributable() {
    static const char* kRequiredDlls[] = {
        "vcruntime140.dll",
        "vcruntime140_1.dll",
        "msvcp140.dll"
    };

    std::vector<std::string> missing;
    for (const char* dll : kRequiredDlls) {
        if (!canLoadRuntimeDll(dll)) {
            missing.emplace_back(dll);
        }
    }

    if (!missing.empty()) {
        g_vcRuntimeMissing = true;
        g_vcRuntimeMissingList.clear();
        for (size_t i = 0; i < missing.size(); ++i) {
            if (i > 0) g_vcRuntimeMissingList += ", ";
            g_vcRuntimeMissingList += missing[i];
        }
    }
}

void notifyIfVcRuntimeMissing() {
    if (!g_vcRuntimeMissing) return;

    const std::string warn =
        "Visual C++ Redistributable may be missing or corrupted. Missing DLL(s): " +
        g_vcRuntimeMissingList +
        ". Please install Microsoft Visual C++ 2015-2022 Redistributable (x64).";

    SCENE_LOG_WARN(warn);

    std::string msg =
        "Visual C++ Redistributable may be missing or corrupted.\n\n"
        "Missing DLL(s): " + g_vcRuntimeMissingList +
        "\n\nInstall Microsoft Visual C++ 2015-2022 Redistributable (x64).";

    MessageBoxA(nullptr, msg.c_str(), "RayTrophi - Dependency Warning", MB_OK | MB_ICONWARNING | MB_TOPMOST);
}
#endif

std::string startupCrashLogPath() {
    // Deliberately does NOT touch std::filesystem.
    //
    // This runs from the top-level crash handler, and the crash it most needs to survive
    // is a STACK OVERFLOW. Windows does not restore the stack guard page automatically:
    // once it is consumed, the next call that needs a few KB of stack faults. std::filesystem
    // ::path is exactly that call — it converts through MultiByteToWideChar — so the process
    // died with an access violation INSIDE the logger and the real reason was never written
    // down. Plain char arithmetic on a fixed buffer keeps this handler shallow.
    char exePath[MAX_PATH] = {};
    DWORD len = GetModuleFileNameA(nullptr, exePath, MAX_PATH);
    if (len == 0 || len >= MAX_PATH) return "StartupCrash.log";
    for (DWORD i = len; i-- > 0;) {
        if (exePath[i] == '\\' || exePath[i] == '/') {
            exePath[i] = '\0';
            return std::string(exePath) + "\\StartupCrash.log";
        }
    }
    return "StartupCrash.log";
}

void removeStartupCrashLogIfExists() {
    if (g_fatalExitLogged) {
        return;
    }
    try {
        std::string p = startupCrashLogPath();
        if (!p.empty() && std::filesystem::exists(p)) {
            std::error_code ec;
            std::filesystem::remove(p, ec);
            if (!ec) {
                SCENE_LOG_INFO("StartupCrash.log removed on clean shutdown.");
            } else {
                SCENE_LOG_WARN(std::string("Failed to remove StartupCrash.log: ") + ec.message());
            }
        }
    } catch (...) {
        // best-effort, never throw from cleanup
    }
}

void emergencyStartupLog(const std::string& message) {
    try {
        std::ofstream file(startupCrashLogPath(), std::ios::out | std::ios::app);
        if (file.is_open()) {
            SYSTEMTIME st{};
            GetLocalTime(&st);
            file << "["
                 << st.wYear << "-"
                 << st.wMonth << "-"
                 << st.wDay << " "
                 << st.wHour << ":"
                 << st.wMinute << ":"
                 << st.wSecond
                 << "] " << message << std::endl;
            file.flush();
        }
    } catch (...) {
    }
}

void startupDiagLog(const std::string& message) {
    if (g_startupDiagVerbose) {
        emergencyStartupLog(message);
    }
}

LONG WINAPI topLevelExceptionHandler(EXCEPTION_POINTERS* exceptionInfo) {
    DWORD code = exceptionInfo && exceptionInfo->ExceptionRecord
        ? exceptionInfo->ExceptionRecord->ExceptionCode
        : 0;
    const void* address = (exceptionInfo && exceptionInfo->ExceptionRecord)
        ? exceptionInfo->ExceptionRecord->ExceptionAddress
        : nullptr;

    std::ostringstream ss;
    ss << "[" << exceptionSeverityTag(code) << "] Unhandled SEH exception at startup. code=0x"
       << std::hex << code << " address=0x" << address;
    emergencyStartupLog(ss.str());
    return EXCEPTION_EXECUTE_HANDLER;
}

LONG CALLBACK vectoredExceptionHandler(PEXCEPTION_POINTERS exceptionInfo) {
    if (!exceptionInfo || !exceptionInfo->ExceptionRecord) {
        return EXCEPTION_CONTINUE_SEARCH;
    }

    const auto* rec = exceptionInfo->ExceptionRecord;

    // Ignore common non-fatal debug/status exceptions.
    if (isBenignStatusException(rec->ExceptionCode)) {
        return EXCEPTION_CONTINUE_SEARCH;
    }

    // Most C++ exceptions are first-chance and eventually handled; only log them in verbose mode.
    if (rec->ExceptionCode == kMsCppException && !g_startupDiagVerbose) {
        return EXCEPTION_CONTINUE_SEARCH;
    }

    // Re-entrancy guard: if logging itself triggers another exception, do not recurse.
    static thread_local bool handlingException = false;
    if (handlingException) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    handlingException = true;

    if (!shouldLogExceptionOnce(rec->ExceptionCode, rec->ExceptionAddress)) {
        handlingException = false;
        return EXCEPTION_CONTINUE_SEARCH;
    }

    std::ostringstream ss;
    ss << "[" << exceptionSeverityTag(rec->ExceptionCode) << "] Vectored exception. code=0x"
       << std::hex << rec->ExceptionCode
       << " address=0x" << rec->ExceptionAddress;

    if (rec->ExceptionCode == EXCEPTION_ACCESS_VIOLATION && rec->NumberParameters >= 2) {
        const auto accessType = static_cast<unsigned long long>(rec->ExceptionInformation[0]);
        const auto faultAddr = static_cast<unsigned long long>(rec->ExceptionInformation[1]);
        ss << " av_type=" << std::dec << accessType << " fault_addr=0x" << std::hex << faultAddr;
    }

    emergencyStartupLog(ss.str());
    handlingException = false;
    return EXCEPTION_CONTINUE_SEARCH;
}

[[noreturn]] void terminateHandler() {
    try {
        auto current = std::current_exception();
        if (current) {
            try {
                std::rethrow_exception(current);
            } catch (const std::exception& e) {
                emergencyStartupLog(std::string("[FATAL] std::terminate: ") + e.what());
            } catch (...) {
                emergencyStartupLog("[FATAL] std::terminate: unknown exception");
            }
        } else {
            emergencyStartupLog("[FATAL] std::terminate called without active exception");
        }
        // ★★★★★ YIGIN IZI. "join/detach edilmeden yok edilen std::thread"
        //   teshisi dogru ama ADRESSIZ: bu kod tabaninda onlarca iplik var.
        //   Sembollu iz, hangi ipligin sahibinin yikildigini ADIYLA soyler --
        //   tahmin turlarini tamamen ortadan kaldirir.
        //   `_Exit` cagrilmadan ONCE yazilmali; sonrasi yok.
#ifdef _WIN32
        try {
            void* frames[48] = {};
            const USHORT n = CaptureStackBackTrace(0, 48, frames, nullptr);
            HANDLE proc = GetCurrentProcess();
            static bool symReady = false;
            if (!symReady) {
                SymSetOptions(SYMOPT_DEFERRED_LOADS | SYMOPT_UNDNAME | SYMOPT_LOAD_LINES);
                symReady = (SymInitialize(proc, nullptr, TRUE) != FALSE);
            }
            emergencyStartupLog("[STACK] terminate backtrace (" + std::to_string(n) + " frames):");
            alignas(SYMBOL_INFO) char buf[sizeof(SYMBOL_INFO) + 512] = {};
            auto* sym = reinterpret_cast<SYMBOL_INFO*>(buf);
            sym->SizeOfStruct = sizeof(SYMBOL_INFO);
            sym->MaxNameLen = 511;
            for (USHORT i = 0; i < n; ++i) {
                std::string line = "  #" + std::to_string(i) + " ";
                DWORD64 disp = 0;
                if (symReady && SymFromAddr(proc, (DWORD64)frames[i], &disp, sym)) {
                    line += sym->Name;
                    IMAGEHLP_LINE64 li{}; li.SizeOfStruct = sizeof(li);
                    DWORD lineDisp = 0;
                    if (SymGetLineFromAddr64(proc, (DWORD64)frames[i], &lineDisp, &li) && li.FileName) {
                        line += std::string(" (") + li.FileName + ":" + std::to_string(li.LineNumber) + ")";
                    }
                } else {
                    char addr[32] = {};
                    std::snprintf(addr, sizeof(addr), "0x%p", frames[i]);
                    line += addr;
                }
                emergencyStartupLog(line);
            }
        } catch (...) {
            emergencyStartupLog("[STACK] backtrace unavailable");
        }
#endif

        // ★★★★ SIRAYI BURADA CEVAPLA. Bu dosya temizlenemeden cokuldugu icin
        //   kayit kaliyor, ama iki olayin sirasini saatten okumak zor. Mandal
        //   durumu terminate ANINDA basilirsa soru ortadan kalkar:
        //   "none" ise CUDA hatasi terminate'ten SONRA olmus ya da hic olmamis;
        //   bir deger varsa CUDA hatasi ONCE olmus ve muhtemelen SEBEP odur.
        {
            const int firstErr = rtOptixFirstCudaError();
            if (firstErr != 0) {
                emergencyStartupLog("[STATE] a CUDA error was ALREADY latched at terminate: code=" +
                                    std::to_string(firstErr) + " site='" + rtOptixFirstCudaErrorSite() +
                                    "' -> the CUDA error came FIRST; terminate is most likely a CONSEQUENCE.");
            } else {
                emergencyStartupLog("[STATE] no CUDA error latched at terminate. This does NOT prove the "
                                    "fault is CUDA-independent: a silent tripwire proves nothing. Read the "
                                    "[STACK] frames above and find what called std::terminate -- a joinable "
                                    "std::thread destroyed without join/detach is only one of the candidates.");
            }
        }
    } catch (...) {
        emergencyStartupLog("[FATAL] std::terminate logging failed");
    }
    std::_Exit(EXIT_FAILURE);
}

void signalHandler(int sig) {
    emergencyStartupLog("[FATAL] Signal received: " + std::to_string(sig));
    writeFatalSignalTrace(sig);
    const int firstErr = rtOptixFirstCudaError();
    if (firstErr != 0) {
        emergencyStartupLog("[STATE] CUDA error latched at signal: code=" + std::to_string(firstErr) +
                            " site='" + rtOptixFirstCudaErrorSite() + "'");
    }
    std::_Exit(EXIT_FAILURE);
}

// ★★★ Cekirdek disi modullerin (OptixWrapper) AYNI zaman damgali cokme
//   dosyasina yazabilmesi icin kopru. `emergencyStartupLog` anonim
//   namespace'te, yani ic baglantili; disaridan cagrilamaz.
//   Gerekcesi: iki olayin sirasini okumak, iki AYRI dosyayi saat saat
//   karsilastirmaktan cok daha guvenilir olmali.
} // namespace

void rtEmergencyLog(const std::string& message) {
    emergencyStartupLog(message);
}

namespace {

void installEarlyCrashHandlers() {
    AddVectoredExceptionHandler(1, vectoredExceptionHandler);
    SetUnhandledExceptionFilter(topLevelExceptionHandler);
    std::set_terminate(terminateHandler);
    std::signal(SIGABRT, signalHandler);
    std::signal(SIGSEGV, signalHandler);
    std::signal(SIGFPE, signalHandler);
    std::signal(SIGILL, signalHandler);
    std::signal(SIGTERM, signalHandler);
}
}

bool SaveSurface(SDL_Surface* surface, const char* file_path, bool transparent_background = false) {
    const Uint32 output_format = transparent_background
        ? SDL_PIXELFORMAT_RGBA32
        : SDL_PIXELFORMAT_RGB24;
    SDL_Surface* surface_to_save = SDL_ConvertSurfaceFormat(surface, output_format, 0);
    if (!surface_to_save) {
        SCENE_LOG_ERROR("Couldn't convert surface: " + std::string(SDL_GetError()));
        return false;
    }

    int result = IMG_SavePNG(surface_to_save, file_path);
    SDL_FreeSurface(surface_to_save);

    if (result != 0) {
        SCENE_LOG_ERROR("Failed to save image: " + std::string(IMG_GetError()));
        return false;
    }

    SCENE_LOG_INFO("Image saved to: " + std::string(file_path));
    return true;
}

std::string saveFileDialogW(const wchar_t* filter = L"PNG Files\0*.png\0") {
    wchar_t filename[MAX_PATH] = L"";
    OPENFILENAMEW ofn = { 0 };
    ofn.lStructSize = sizeof(ofn);
    ofn.lpstrFilter = filter;
    ofn.lpstrFile = filename;
    ofn.nMaxFile = MAX_PATH;
    ofn.Flags = OFN_OVERWRITEPROMPT;
    ofn.lpstrTitle = L"Save Image";
    ofn.hwndOwner = GetActiveWindow();

    if (GetSaveFileNameW(&ofn)) {
        int size_needed = WideCharToMultiByte(CP_UTF8, 0, filename, -1, nullptr, 0, nullptr, nullptr);
        std::string utf8_path(size_needed, 0);
        WideCharToMultiByte(CP_UTF8, 0, filename, -1, utf8_path.data(), size_needed, nullptr, nullptr);

        if (!utf8_path.empty() && utf8_path.back() == '\0')
            utf8_path.pop_back();

        std::string lower = utf8_path;
        std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
        if (lower.find(".png") == std::string::npos)
            utf8_path += ".png";

        SCENE_LOG_INFO("Save dialog returned: " + utf8_path);
        return utf8_path;
    }

    SCENE_LOG_ERROR("Save dialog canceled or failed.");
    return "";
}



constexpr float to_radians(float degrees) { return degrees * 3.1415926535f / 180.0f; }
int sample_per_pass = 1;
float animation_duration = 1.0f;
float animation_fps = 24;
bool start_render = false;
bool quit = false;
bool apply_tonemap = false;
bool reset_tonemap = false;
bool mouse_control_enabled = true;
bool camera_moved = false;
bool use_denoiser = false;
bool camera_moved_recently = false;
auto last_camera_move_time = std::chrono::steady_clock::now();
float denoiser_blend_factor = 0.9f;
bool use_optix = true;
bool UI_use_embree = true;
int sample_count = 1;
float yaw = -90.0f;
float pitch = 0.0f;
bool dragging = false;
int last_mouse_x = 0;
int last_mouse_y = 0;
float current_nav_depth = 10.0f; // Focal depth for screen-correct panning
float move_speed = 0.5f;
HitRecord hit_record;
Ray ray;
int mx = 0;
int my = 0;
float u;
float v;
bool rayhit = false;

// Render/scene dirty flags, deferred-rebuild flags and sequence-save state are
// defined in Core/RuntimeState.cpp (shared with the Player); see globals.h.
// The ones globals.h does not declare (Main-loop bookkeeping) are declared here.
extern bool stylize_redisplay;
extern bool g_original_surface_needs_sync;
extern bool g_render_backend_refit_pending;
extern bool g_vulkan_device_cc_refit_pending;
extern bool g_viewport_raster_scatter_update_pending;
extern bool g_vulkan_scatter_refresh_pending;
extern bool g_optix_scatter_refresh_pending;
extern bool g_cpu_sync_pending;
extern uint64_t g_cpu_bvh_requested_generation;
extern uint64_t g_cpu_bvh_future_generation;
extern int g_backend_switch_cooldown_frames;
extern bool        g_seq_save_active;
extern int         g_seq_save_frame;
extern int         g_seq_save_end;
extern std::string g_seq_save_dir;
extern bool        g_seq_save_denoise;

// Helper to ensure original_surface matches main surface dimensions
// This prevents tonemap accumulation issues by giving us a clean "Raw" buffer
void EnsureOriginalSurface(SDL_Surface* reference) {
    if (!reference) return;
    extern SDL_Surface* original_surface;
    
    if (!original_surface || original_surface->w != reference->w || original_surface->h != reference->h) {
        if (original_surface) SDL_FreeSurface(original_surface);
        original_surface = SDL_CreateRGBSurfaceWithFormat(0, reference->w, reference->h, 32, reference->format->format);
        // [FIX] Initialize pixels to black — prevents random black/white/garbage
        // when VulkanRT pipeline isn't ready yet and renderProgressiveImpl early-returns
        if (original_surface) SDL_FillRect(original_surface, nullptr, SDL_MapRGBA(original_surface->format, 0, 0, 0, 255));
    }
}

// Scene loading flags: Core/RuntimeState.cpp.
extern std::atomic<bool> g_deferred_render_backend_prepare_pending;
extern int g_deferred_render_backend_prepare_delay_frames;

// Async OptiX rebuild handle/state. Kept at file scope so backend switch can safely wait.
std::future<void> g_optix_future;
bool g_optix_rebuilding = false;




// ★ `hasNoOpColorProcessing` SILINDI. Tek kullanicisi, "post varsayilan mi"
//   diye sorup GPU'nun urettigi kareyi oldugu gibi gecirme karariydi. Artik GPU
//   post'u HER ZAMAN uyguladigi icin o soru anlamsiz: cevabi ne olursa olsun
//   CPU gecisi kosmamali. Iki kod yolunu "her ihtimale karsi" yasatmak bu
//   depoda tekrar tekrar sessiz ariza uretti.
void copySurfacePixelsOrBlit(SDL_Surface* dst, SDL_Surface* src) {
    if (!dst || !src || !dst->pixels || !src->pixels) return;

    const bool canMemcpy =
        dst->w == src->w &&
        dst->h == src->h &&
        dst->format &&
        src->format &&
        dst->format->format == src->format->format &&
        dst->pitch == src->pitch;

    if (canMemcpy) {
        std::memcpy(dst->pixels, src->pixels, (size_t)src->pitch * (size_t)src->h);
        return;
    }

    SDL_BlitSurface(src, nullptr, dst, nullptr);
}

const void* transparencyPreviewPixels(SDL_Surface* source,
                                      bool enabled,
                                      std::vector<Uint32>& preview) {
    if (!enabled || !source || !source->pixels || !source->format) {
        return source ? source->pixels : nullptr;
    }

    const size_t count = static_cast<size_t>(source->w) * static_cast<size_t>(source->h);
    preview.resize(count);
    const Uint32* src = static_cast<const Uint32*>(source->pixels);
    const int src_stride = source->pitch / static_cast<int>(sizeof(Uint32));
    constexpr int checker_size = 16;
    constexpr Uint8 checker_dark = 82;
    constexpr Uint8 checker_light = 132;
    const SDL_PixelFormat* fmt = source->format;
    const Uint32 r_mask = fmt->Rmask, g_mask = fmt->Gmask;
    const Uint32 b_mask = fmt->Bmask, a_mask = fmt->Amask;
    const Uint8 r_shift = fmt->Rshift, g_shift = fmt->Gshift;
    const Uint8 b_shift = fmt->Bshift, a_shift = fmt->Ashift;

    for (int y = 0; y < source->h; ++y) {
        const Uint32* src_row = src + static_cast<size_t>(y) * src_stride;
        Uint32* dst_row = preview.data() + static_cast<size_t>(y) * source->w;
        for (int x = 0; x < source->w; ++x) {
            const Uint32 pixel = src_row[x];
            const Uint8 r = static_cast<Uint8>((pixel & r_mask) >> r_shift);
            const Uint8 g = static_cast<Uint8>((pixel & g_mask) >> g_shift);
            const Uint8 b = static_cast<Uint8>((pixel & b_mask) >> b_shift);
            const Uint8 a = a_mask
                ? static_cast<Uint8>((pixel & a_mask) >> a_shift)
                : 255;
            const Uint8 checker = (((x / checker_size) + (y / checker_size)) & 1)
                ? checker_light : checker_dark;
            const unsigned alpha = a;
            const Uint8 out_r = static_cast<Uint8>((r * alpha + checker * (255u - alpha) + 127u) / 255u);
            const Uint8 out_g = static_cast<Uint8>((g * alpha + checker * (255u - alpha) + 127u) / 255u);
            const Uint8 out_b = static_cast<Uint8>((b * alpha + checker * (255u - alpha) + 127u) / 255u);
            dst_row[x] = (static_cast<Uint32>(out_r) << r_shift)
                | (static_cast<Uint32>(out_g) << g_shift)
                | (static_cast<Uint32>(out_b) << b_shift)
                | a_mask;
        }
    }
    return preview.data();
}

// GLOBAL
// window / renderer / surface / original_surface / raytrace_texture are owned
// by the shared runtime window module (Core/AppWindow.cpp).
extern SDL_Window* window;
extern SDL_Renderer* renderer;
extern SDL_Surface* surface;
extern SDL_Surface* original_surface;
extern SDL_Texture* raytrace_texture;
int saved_viewport_width = -1;
int saved_viewport_height = -1;
bool saved_window_maximized = false;
std::mutex surface_mutex;  // Surface eri�imi i�in mutex
SceneUI ui;
SceneData scene;
Renderer ray_renderer(image_width, image_height, 1, 1);
extern std::unique_ptr<Backend::IBackend> g_backend;  // Core/RuntimeState.cpp
// OptiX core residency cache. Scene-sized allocations are released when the
// backend is suspended, but its context/modules/pipeline survive so repeated
// Vulkan RT <-> OptiX switches do not continually grow the CUDA driver JIT cache.
static std::unique_ptr<Backend::IBackend> g_suspended_optix_backend;
extern std::unique_ptr<Backend::IViewportBackend> g_viewport_backend;  // Core/RuntimeState.cpp
extern ColorProcessor color_processor;  // Core/RuntimeState.cpp
extern bool g_project_textures_replaced;  // Core/RuntimeState.cpp
extern bool g_rebuild_keeps_textures;     // Core/RuntimeState.cpp

// Sync material data to the raster viewport backend. Walks Texture::vulkan_dirty
// so paint strokes refresh the material preview descriptor in-place. When the
// render device is Vulkan RT there is no dedicated g_viewport_backend — the same
// VulkanBackendAdapter serves both RT render and raster viewport, so fall back
// to g_backend in that case. Without this fallback, material preview mode on
// Vulkan RT never tazelenmez and paint strokes appear frozen.

// ── Material State Field -> Vulkan render bridge ─────────────────────────────
// Uploads each burning object's char/heat mask and installs the per-instance
// resolver the backend calls while building its instance SSBO.
//
// KNOWN COST: the mask lives on the GPU (that is the whole point of MSF), but it
// has to reach a sampled VkImage on the RT side, and the two live in different
// contexts. So this path reads the state back and re-uploads. It is throttled to
// objects that actually changed, and the price is visible in the panel's
// "readback" row rather than hidden. A compute-writes-the-image path that skips
// the round trip is the follow-up, not a silent assumption.
static void syncMaterialStateFieldMasks(SceneData& scene,
                                        Backend::VulkanBackendAdapter* vulkanBackend) {
    if (!vulkanBackend) return;

    struct MaskSlot {
        int64_t handle = 0;
        uint64_t revision = ~0ull;
        int resolution = 0;
    };
    static std::unordered_map<std::string, MaskSlot> s_slots;
    // Resolved bindless indices handed to the backend. Rebuilt every frame so a
    // deleted object cannot keep a stale index alive.
    static std::unordered_map<std::string, std::pair<uint32_t, uint32_t>> s_resolved;
    s_resolved.clear();

    // Single per-frame reset point for the whole bridge chain, including the
    // counters the backend accumulates into from its several upload sites.
    auto& tel = RayTrophiSim::materialStateFieldBridgeStats();
    tel.fields_seen = 0; tel.masks_ready = 0;
    tel.textures_live = 0; tel.indices_resolved = 0;
    tel.instances_seen = 0; tel.instances_bound = 0;
    tel.instances_unnamed = 0;
    tel.unmatched_example[0] = 0;
    tel.instance_lists_seen = 0;
    tel.instance_lists_empty = 0;

    bool anyField = false;
    for (auto& system : scene.particle_systems) {
        if (!system.runtime || !system.runtime->hasMaterialStateFields()) continue;
        anyField = true;
        // The host mirror only exists after a readback; ask for the next one.
        system.runtime->requestMaterialStateFieldReadback();

        for (const auto& entry : system.runtime->materialStateFields()) {
            const auto& field = entry.second;
            tel.fields_seen += 1u;
            if (field.mask_resolution <= 0 || field.char_mask.empty()) continue;
            tel.masks_ready += 1u;

            MaskSlot& slot = s_slots[entry.first];
            const bool sizeChanged = slot.resolution != field.mask_resolution;
            if (slot.handle != 0 && sizeChanged) {
                vulkanBackend->destroyTexture(slot.handle);
                slot.handle = 0;
            }
            if (slot.handle == 0) {
                slot.handle = vulkanBackend->uploadTexture2D(
                    field.char_mask.data(),
                    static_cast<uint32_t>(field.mask_resolution),
                    static_cast<uint32_t>(field.mask_resolution),
                    static_cast<uint32_t>(RayTrophiSim::MaterialStateField::kMaskChannels),
                    /*sRGB=*/false);
                slot.resolution = field.mask_resolution;
                slot.revision = field.mask_revision;
            } else if (slot.revision != field.mask_revision) {
                // In-place: recreating the VkImage every frame would thrash the
                // allocator and force a descriptor rewrite (the same reason the
                // paint pipeline updates in place per dab).
                if (!vulkanBackend->updateTexture2DInPlace(
                        slot.handle, field.char_mask.data(),
                        static_cast<uint32_t>(field.mask_resolution),
                        static_cast<uint32_t>(field.mask_resolution),
                        static_cast<uint32_t>(RayTrophiSim::MaterialStateField::kMaskChannels),
                        /*sRGB=*/false)) {
                    vulkanBackend->destroyTexture(slot.handle);
                    slot.handle = 0;
                    continue;
                }
                slot.revision = field.mask_revision;
            }
            if (slot.handle == 0) continue;
            tel.textures_live += 1u;

            const uint32_t bindless = vulkanBackend->resolveTextureHandle(
                slot.handle, /*textureType=*/0, /*forceLinear=*/true);
            if (bindless == 0u) continue;
            tel.indices_resolved += 1u;
            tel.last_index = bindless;

            // char colour + molten emission come from the substance the object is
            // made of, so the shader needs no substance table of its own.
            const auto& profile = RayTrophiSim::findSubstance(field.substance_name);
            auto q = [](float v) -> uint32_t {
                return static_cast<uint32_t>(std::clamp(v, 0.0f, 1.0f) * 255.0f + 0.5f);
            };
            // High byte: low six bits are molten emission in 1/8 steps; the
            // top two bits select the cheap erosion model. Keeping this packed
            // avoids growing the instance/shader ABI.
            const bool paperErosion = field.substance_name == "Paper";
            const bool woodErosion = field.substance_name.rfind("Wood", 0u) == 0u;
            const uint32_t renderFlags = (paperErosion ? 0x80u : 0u) |
                                         (woodErosion ? 0x40u : 0u);
            const uint32_t emission = static_cast<uint32_t>(std::clamp(
                profile.molten_emission * 8.0f, 0.0f, 63.0f));
            const uint32_t packed =
                 q(profile.char_color[0])        |
                (q(profile.char_color[1]) <<  8) |
                (q(profile.char_color[2]) << 16) |
                ((renderFlags | emission) << 24);
            s_resolved[entry.first] = { bindless, packed };
        }
    }

    if (!anyField && s_slots.empty()) {
        vulkanBackend->setMaterialStateFieldMaskResolver(nullptr);
    } else {
        vulkanBackend->setMaterialStateFieldMaskResolver(
            [](const std::string& name, uint32_t& tex, uint32_t& packed) -> bool {
                auto it = s_resolved.find(name);
                if (it == s_resolved.end()) return false;
                tex = it->second.first;
                packed = it->second.second;
                return true;
            });
    }

    // Push the resolved indices into the instance SSBO. Every other refresh site
    // in the backend is event driven (scene rebuild, material assignment, hair
    // append) and none of them fires again once the sim is running — but a field
    // is only born after the sim runs. So without this per-frame call the
    // resolver was installed and never consulted, and the shader read index 0.
    // The call is a no-op past the frame the index changes.
    vulkanBackend->syncMaterialStateFieldBindings();
}

// Whether the textures on the graphics card still serve the scene after a geometry change. They do
// not once a project was opened, one of them went away, or a new texture took the name of an older
// one: the texture pool finds images by name and would show the old picture.
static bool sceneTexturesStillServe(SceneData& scene) {
    static std::unordered_map<uint64_t, std::string> known; // texture id to pool name
    std::unordered_map<uint64_t, std::string> now;
    const auto add = [&](const std::shared_ptr<Texture>& texture) {
        if (texture) now[texture->m_uid] = texture->name.empty() ? "ptr:" + std::to_string(reinterpret_cast<uintptr_t>(texture.get())) : texture->name;
    };
    for (const auto& material : MaterialManager::getInstance().getAllMaterials()) {
        if (!material || material->type() != MaterialType::PrincipledBSDF) continue;
        const auto& m = static_cast<const PrincipledBSDF&>(*material);
        for (const auto* p : {&m.albedoProperty, &m.roughnessProperty, &m.metallicProperty, &m.specularProperty, &m.normalProperty,
                              &m.opacityProperty, &m.transmissionProperty, &m.emissionProperty, &m.heightProperty})
            add(p->texture);
        add(m.paintBaseTexture);
    }
    for (const auto& terrain : TerrainManager::getInstance().getTerrains()) {
        add(terrain.splatMap);
        add(terrain.surfaceSemanticMap);
        add(terrain.macroColorMap);
    }
    bool serve = !g_project_textures_replaced && !g_texture_pool_dirty;
    std::unordered_set<std::string> names;
    for (const auto& [id, name] : known) {
        serve = serve && now.count(id) != 0;
        names.insert(name);
    }
    for (const auto& [id, name] : now)
        if (!known.count(id) && names.count(name)) serve = false;
    known = std::move(now);
    g_project_textures_replaced = false;
    return serve;
}

// Rebuilds the ray traced scene; the textures stay on the graphics card when they can.
static void rebuildAccelerationForGeometry(Backend::IBackend& backend, SceneData& scene) {
    g_rebuild_keeps_textures = sceneTexturesStillServe(scene);
    backend.rebuildAccelerationStructure();
    g_rebuild_keeps_textures = false;
}

static void syncMaterialBufferToViewportBackend(SceneData& scene, Renderer& renderer) {
    if (g_viewport_backend) {
        renderer.updateBackendMaterials(scene, g_viewport_backend.get());
        return;
    }
    if (auto* vkAdapter = dynamic_cast<Backend::VulkanBackendAdapter*>(g_backend.get())) {
        renderer.updateBackendMaterials(scene, vkAdapter);
    }
}

// New materials need a bigger table; changed ones were sent by whoever changed them.
static void syncNewMaterials(SceneData& scene, Renderer& renderer, size_t& known) {
    const size_t count = MaterialManager::getInstance().getMaterialCount();
    if (count == known) return;
    known = count;
    renderer.updateBackendMaterials(scene);
    syncMaterialBufferToViewportBackend(scene, renderer);
}

static bool rasterChainReaches(const Backend::IViewportBackend& backend, uint64_t generation) {
    const auto& chain = Backend::MeshTopologyEdits::rasterChain;
    return chain.active && chain.to == generation && backend.hasValidRasterCache(chain.from);
}

// Swaps the edited meshes in the viewport's raster copy. False: build the scene.
static bool swapEditedRasterMeshes(Backend::VulkanBackendAdapter& backend, SceneData& scene, Renderer& renderer) {
    const uint64_t generation = g_scene_geometry_generation.load(std::memory_order_acquire);
    if (!rasterChainReaches(backend, generation)) return false;
    const std::vector<std::string> nodes(Backend::MeshTopologyEdits::raster.begin(), Backend::MeshTopologyEdits::raster.end());
    for (const std::string& node : nodes) {
        const TriangleMesh* mesh = scene.getFlatNodeMesh(node);
        if (!mesh || !static_cast<Backend::IViewportBackend&>(backend).updateRasterMeshFromMeshSoA(node, mesh)) return false;
    }
    static size_t materials = 0;
    syncNewMaterials(scene, renderer, materials);
    if (!backend.adoptRasterGeometryGeneration(Backend::MeshTopologyEdits::rasterChain.from, generation)) return false;
    Backend::MeshTopologyEdits::rasterChain = {};
    return true;
}

// The same for the Vulkan ray tracer, with the ledger of in-place edits.
static bool swapEditedRenderMeshes(Backend::VulkanBackendAdapter& backend, SceneData& scene, Renderer& renderer) {
    const InPlaceMeshEditLedger ledger = g_render_mesh_edit_ledger;
    const uint64_t generation = g_scene_geometry_generation.load(std::memory_order_acquire);
    if (!ledger.active || ledger.toGeneration != generation || g_geometry_dirty ||
        ledger.fromGeneration != g_render_backend_synced_geometry_generation.load(std::memory_order_acquire)) return false;
    for (const std::string& node : ledger.objects)
        if (!backend.refitFlatMeshBLAS(node)) return false;
    static size_t materials = 0;
    syncNewMaterials(scene, renderer, materials);
    adoptRenderMeshEditGeneration(ledger.fromGeneration, generation);
    g_render_mesh_edit_ledger = InPlaceMeshEditLedger{};
    return true;
}

static void releaseCudaSceneResidencyForBackendSwitch() {
    if (!g_hasCUDA) return;

    // One device-wide fence, then release every unique Texture without paying
    // another synchronization per material slot.
    try { cudaDeviceSynchronize(); } catch (...) {}
    std::unordered_set<Texture*> released;
    const auto releaseTexture = [&](const std::shared_ptr<Texture>& texture) {
        if (texture && released.insert(texture.get()).second) {
            texture->cleanup_gpu(false);
        }
    };

    for (const auto& material : MaterialManager::getInstance().getAllMaterials()) {
        if (!material) continue;
        releaseTexture(material->albedoProperty.texture);
        releaseTexture(material->roughnessProperty.texture);
        releaseTexture(material->metallicProperty.texture);
        releaseTexture(material->specularProperty.texture);
        releaseTexture(material->normalProperty.texture);
        releaseTexture(material->opacityProperty.texture);
        releaseTexture(material->transmissionProperty.texture);
        releaseTexture(material->emissionProperty.texture);
        releaseTexture(material->heightProperty.texture);
    }

    // Terrain splat maps are not necessarily referenced by a Material slot.
    for (TerrainObject& terrain : TerrainManager::getInstance().getTerrains()) {
        releaseTexture(terrain.splatMap);
        releaseTexture(terrain.surfaceSemanticMap);
        releaseTexture(terrain.macroColorMap);
    }
}

// The dedicated raster viewport backend, when it runs on its OWN VkDevice.
// Null when there is none or when the render backend doubles as the viewport.
static Backend::VulkanBackendAdapter* dedicatedVulkanViewportBackend() {
    if (!g_viewport_backend ||
        static_cast<Backend::IBackend*>(g_viewport_backend.get()) == g_backend.get()) {
        return nullptr;
    }
    return dynamic_cast<Backend::VulkanBackendAdapter*>(g_viewport_backend.get());
}

// Process-wide device-local VRAM as the driver reports it, for log lines at
// the points where GBs change hands. "unmeasured" is not zero.
static std::string vramReadingForLog() {
    auto* vk = dynamic_cast<Backend::VulkanBackendAdapter*>(g_backend.get());
    if (!vk) vk = dedicatedVulkanViewportBackend();
    uint64_t usage = 0, budget = 0;
    if (!vk || !vk->getVulkanDevice() ||
        !vk->getVulkanDevice()->queryDeviceLocalMemory(usage, budget)) {
        return "vram=unmeasured";
    }
    return "vram=" + std::to_string(usage / (1024ull * 1024ull)) + "/" +
           std::to_string(budget / (1024ull * 1024ull)) + " MB";
}

// Frees what the viewport device holds but cannot use while the viewport
// shows Rendered. Both GPU backends live on the same card; without this the
// render backend's upload hits VK_ERROR_OUT_OF_DEVICE_MEMORY next to a
// multi-GB AS nobody traces.
static void yieldViewportVramToRenderBackend(const char* reason, bool allowReuse = true) {
    auto* vp = dedicatedVulkanViewportBackend();
    if (!vp || (allowReuse && vp->isRayFusionSceneASYielded())) return;
    const std::string before = vramReadingForLog();
    // ★★★★★ The simulation compute context is bound to THIS (viewport) device,
    //   and while the timeline is playing it dispatches on it every frame. The
    //   live-volume bridge hands the RT consumer raw VkDeviceAddresses borrowed
    //   from those dispatches. Yielding the AS underneath in-flight compute --
    //   and leaving the borrowed addresses published while an Adaptive domain
    //   reallocates its dense grids -- is a TDR, and the TDR resets the whole
    //   Vulkan driver, so it surfaces as VK_ERROR_DEVICE_LOST on the FIRST
    //   trace submit of the backend we just switched TO. That is why the log
    //   blames Vulkan RT for something the viewport device did.
    //
    // ★★★ shutdownAndResetBackendSafe() already does exactly this, and its own
    //   comment names the hazard ("a later Vulkan RT activation cannot traverse
    //   stale addresses"). This path reaches that same activation WITHOUT going
    //   through the teardown, so it needs the same two guarantees: drain the
    //   compute work, then invalidate the addresses while the buffers it points
    //   at are still alive. Order matters -- invalidating first would leave the
    //   in-flight dispatch writing to fields nothing is allowed to read.
    try {
        scene.simulation_world.compute().synchronize();
    } catch (const std::exception& e) {
        SCENE_LOG_WARN(std::string("[Viewport] simulation compute synchronize failed before yield (") +
                       reason + "): " + e.what());
    } catch (...) {
        SCENE_LOG_WARN(std::string("[Viewport] simulation compute synchronize failed before yield (") +
                       reason + ").");
    }
    vp->waitForCompletion();
    // The consumer on the other device would suppress these addresses anyway
    // (simDeviceIsMine=0 -> NanoVDB fallback); clearing them here is what makes
    // that fallback start from a grid nobody is still writing to.
    scene.invalidateSimulationDenseGpuAddresses();
    vp->yieldRayFusionSceneAS(allowReuse);
    SCENE_LOG_INFO(std::string("[Viewport] VRAM yielded to render backend (") + reason +
                   "): " + before + " -> " + vramReadingForLog());
}

// Set by the memory-pressure handler: the next backend switch must really tear
// down and recreate even though the requested backend is the active one.
// Cleared only once the teardown has happened -- a switch deferred by an
// active render must not lose it.
static bool g_vulkan_pressure_recreate_forced = false;

static void shutdownAndResetBackendSafe(const char* reason) {
    if (!g_backend) return;
    RTPERF_FRAME_SCOPE("backend.shutdown");
    try {
        scene.simulation_world.compute().synchronize();
    } catch (const std::exception& e) {
        SCENE_LOG_WARN(std::string("[Backend] simulation compute synchronize failed during reset (") +
                       (reason ? reason : "unknown") + "): " + e.what());
    } catch (...) {
        SCENE_LOG_WARN(std::string("[Backend] simulation compute synchronize failed during reset (") +
                       (reason ? reason : "unknown") + ").");
    }

    try {
        g_backend->waitForCompletion();
    } catch (const std::exception& e) {
        SCENE_LOG_WARN(std::string("[Backend] waitForCompletion failed during reset (") +
                       (reason ? reason : "unknown") + "): " + e.what());
    } catch (...) {
        SCENE_LOG_WARN(std::string("[Backend] waitForCompletion failed during reset (") +
                       (reason ? reason : "unknown") + ").");
    }
    // A Vulkan simulation backend borrows the render backend's VkDevice and
    // queues. Destroy it while that device is still alive; otherwise switching
    // Vulkan RT -> OptiX leaves SimulationWorld holding a backend whose next
    // createBuffer() calls vkCreateBuffer on a dead VkDevice.
    if (scene.simulation_world.compute().backendType() ==
        RayTrophiSim::ComputeBackendType::VulkanCompute) {
        // The live-volume bridge stores raw device addresses borrowed from this
        // compute backend. Invalidate them while the VkDevice/buffers are still
        // alive so a later Vulkan RT activation cannot traverse stale addresses.
        scene.invalidateSimulationDenseGpuAddresses();
        scene.simulation_world.compute().setBackend(nullptr);
    }
    // These resources live outside g_backend but reference or duplicate its
    // CUDA scene. Release them before destroying the backend/context so CPU
    // mode returns close to viewport-only VRAM and the next backend starts from
    // a clean residency baseline.
    ray_renderer.releaseGpuDenoiserResources();
    WaterManager::getInstance().releaseRuntimeGPUResources();
    releaseCudaSceneResidencyForBackendSwitch();

    const bool suspendOptix =
        std::string_view(reason ? reason : "") == "backend_switch" &&
        dynamic_cast<Backend::OptixBackend*>(g_backend.get()) != nullptr;

    try {
        if (suspendOptix) {
            auto* optixBackend = static_cast<Backend::OptixBackend*>(g_backend.get());
            optixBackend->suspendForBackendSwitch();
            if (g_suspended_optix_backend) {
                g_suspended_optix_backend->shutdown();
                g_suspended_optix_backend.reset();
            }
            g_suspended_optix_backend = std::move(g_backend);
        } else {
            g_backend->shutdown();
            g_backend.reset();
        }
    } catch (const std::exception& e) {
        SCENE_LOG_WARN(std::string("[Backend] shutdown failed during reset (") +
                       (reason ? reason : "unknown") + "): " + e.what());
        g_backend.reset();
    } catch (...) {
        SCENE_LOG_WARN(std::string("[Backend] shutdown failed during reset (") +
                       (reason ? reason : "unknown") + ").");
        g_backend.reset();
    }

    // Release all VDB CUDA memory immediately when tearing down the backend.
    // This prevents VRAM double allocation leaks when switching to Vulkan or CPU rendering.
    if (g_hasCUDA) {
        VDBVolumeManager::getInstance().freeAllGPU();
    }
#ifdef _WIN32
    // Heavy Vulkan scene rebuild/switch patterns can leave large freed pages in
    // process working set and CRT heap caches. Trim once after backend teardown
    // so repeated Vulkan<->OptiX switches do not show runaway RAM growth.
    (void)_heapmin();
    HANDLE hProc = GetCurrentProcess();
    if (!SetProcessWorkingSetSize(hProc, (SIZE_T)-1, (SIZE_T)-1)) {
        SCENE_LOG_WARN("[Backend] SetProcessWorkingSetSize trim request failed.");
    }
#endif
}

// Art arda kac cihaz kaybindan sonra otomatik kurtarma birakilir.
// 3: ilki kaza olabilir, ikincisi tesaduf olabilir, ucuncusu bir DESENDIR.
static constexpr int  kViewportRecoveryMaxStreak = 3;
// Yeniden kurulan viewport bu kadar sure ayakta kalirsa seri SIFIRLANIR.
// Yoksa saatler sonraki ilgisiz bir TDR, bir onceki seriye eklenip kurtarmayi
// haksiz yere birakirdi.
static constexpr long long kViewportRecoverySettleMs = 30000;

// TDR kurtarma kapisi: cihaz kaybindan sonra surucunun sifirlanmasi icin
// gecmesi gereken sure dolmadan yeni bir VkDevice acmayiz.
static bool viewportRebuildGateOpen() {
    const long long notBefore = g_viewport_rebuild_not_before_ms.load(std::memory_order_acquire);
    if (notBefore == 0) return true;
    const long long nowMs = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    return nowMs >= notBefore;
}

static bool initializeViewportBackendIfAvailable() {
    if (g_viewport_backend) return true;
    if (g_vulkan_device_lost || !viewportRebuildGateOpen() ||
        g_viewport_recovery_given_up.load()) return false;
    if (!g_hasVulkan) return false;
    try {
        auto backend = std::make_unique<Backend::VulkanViewportBackend>();
        if (!backend->initialize()) {
            SCENE_LOG_WARN("Viewport Vulkan backend initialization returned false.");
            return false;
        }
        g_viewport_backend = std::move(backend);
        return true;
    } catch (const std::exception& e) {
        SCENE_LOG_WARN(std::string("Viewport Vulkan initialization failed: ") + e.what());
        return false;
    } catch (...) {
        SCENE_LOG_WARN("Viewport Vulkan initialization failed with unknown exception.");
        return false;
    }
}

static Backend::IViewportBackend* getRasterViewportBackend() {
    if (g_viewport_backend) {
        return g_viewport_backend.get();
    }
    if (auto* viewportBackend = dynamic_cast<Backend::IViewportBackend*>(g_backend.get())) {
        return viewportBackend;
    }
    return nullptr;
}

static bool syncStudioPlayPaintShading(int& shading) {
    return AppRuntime::studioPlayPaintActive() && AppRuntime::usePaintRasterShading(
        shading, g_backend.get(), getRasterViewportBackend(),
        Paint::wetPaintGpu().publicationDevice());
}

static Backend::IBackend* getActiveViewportBackendForShading(int shadingMode) {
    if (isInteractiveViewportShadingMode(shadingMode)) {
        if (auto* vk = getRasterViewportBackend()) return vk;
    }
    return g_backend.get();
}

static void applyPendingDeleteVisibilityToBackend(SceneData& scene, Backend::IBackend* backend) {
    if (!backend || scene.editor_pending_delete_object_names.empty()) {
        return;
    }

    for (const auto& nodeName : scene.editor_pending_delete_object_names) {
        if (!nodeName.empty()) {
            backend->setVisibilityByNodeName(nodeName, false);
        }
    }
}

static std::vector<std::shared_ptr<Hittable>> collectVisibleSceneObjects(SceneData& scene) {
    std::vector<std::shared_ptr<Hittable>> visibleObjects;
    visibleObjects.reserve(scene.world.objects.size());

    for (const auto& obj : scene.world.objects) {
        if (!obj || !obj->visible) {
            continue;
        }
        visibleObjects.push_back(obj);
    }

    return visibleObjects;
}

extern std::string active_model_path;  // Core/RuntimeState.cpp
SceneSelection scene_selection;  // Scene selection manager
UIContext ui_ctx{
   scene,
   ray_renderer,
    nullptr, // optix_gpu_ptr will be set later during initialization
   nullptr, // backend_ptr (assigned later)
   color_processor,
   render_settings,
   scene_selection,  // Add selection reference
   &ui,              // scene_ui_ptr
   sample_count,
   start_render,
   active_model_path,
   apply_tonemap,
   reset_tonemap,
   mouse_control_enabled
};
void reset_render_resolution(int w, int h)
{
    // ------------------------------------------------------------------
    // 1. SDL Pencere Boyutunu G�ncelle
    // ------------------------------------------------------------------
    // ------------------------------------------------------------------
    // 1. SDL Pencere Boyutunu G�ncelle - IPTAL (Kullan�c� pencere boyutu de�i�sin istemiyor)
    // ------------------------------------------------------------------
    // SDL_SetWindowSize(window, w, h);
    
    // ------------------------------------------------------------------
    // 2. SDL kaynaklar�n� s�f�rla (DESTROY)
    // ------------------------------------------------------------------
    // 2-3. Shared runtime: destroy + recreate surfaces/presentation texture,
    // clear to black and present it.
    if (!AppRuntime::recreatePresentationTargets(w, h)) {
        return;
    }
    g_original_surface_needs_sync = true;

    // ------------------------------------------------------------------
    // 4. Aspect ratio ve global de�i�kenleri g�ncelle
    // ------------------------------------------------------------------
    aspect_ratio = (float)w / h;
    
    // ------------------------------------------------------------------
    // 5. Di�er Bile�enleri G�ncelle
    // ------------------------------------------------------------------
    ray_renderer.resetResolution(w, h);
    // Always resize OptiX buffers if available
    if (g_backend) {
        Backend::RenderParams rp = {};
        rp.imageWidth = w;
        rp.imageHeight = h;
        rp.samplesPerPixel = render_settings.samples_per_pixel;
        rp.minSamples = render_settings.min_samples;
        rp.maxBounces = std::max(1, render_settings.max_bounces); // min 1: sıfır = primary ray only
        rp.diffuseBounces = std::clamp(render_settings.diffuse_bounces, 1, rp.maxBounces);
        rp.transmissionBounces = std::clamp(render_settings.transmission_bounces, 1, rp.maxBounces);
        rp.rrStartBounce = render_settings.rr_start_bounce;
        rp.useAdaptiveSampling = render_settings.use_adaptive_sampling;
        rp.adaptiveThreshold = render_settings.variance_threshold;
        rp.causticsEnabled = render_settings.caustics_enabled;
        rp.causticsDebug = render_settings.caustics_debug;
        rp.causticsPhotons = render_settings.caustics_photons;
        rp.causticsCellSize = render_settings.caustics_cell_size;
        rp.causticsEnergy = render_settings.caustics_energy;
        rp.causticsVolumetric = render_settings.caustics_volumetric;
        rp.causticsVolDebug = render_settings.caustics_vol_debug;
        rp.causticsVolStrength = render_settings.caustics_vol_strength;
        rp.causticsVolDirect = render_settings.caustics_vol_direct;
        rp.causticsVolNoise = render_settings.caustics_vol_noise;
        rp.debugView = render_settings.debug_view;
        rp.realtimeDepthOfField = render_settings.realtime_depth_of_field;
        rp.realtimeTaa = render_settings.realtime_taa;
        rp.realtimeTaaSamples = render_settings.realtime_taa_samples;
        rp.realtimeDofMaxCoC = render_settings.realtime_dof_max_coc;
        rp.realtimeDofMaxTaps = render_settings.realtime_dof_max_taps;
        rp.debugExposure = render_settings.debug_exposure;
        rp.debugOverlay = render_settings.debug_overlay;
        g_backend->setRenderParams(rp);
    }
    color_processor.resize(w, h);

    // CRITICAL: Ensure Camera aspect ratio matches new resolution for correct ray generation (AF, Picking)
    if (scene.camera) {
        scene.camera->aspect_ratio = aspect_ratio;
        scene.camera->update_camera_vectors();
        if (g_backend) {
            ray_renderer.syncCameraToBackend(*scene.camera);
        }
    }

    SCENE_LOG_INFO("Render resolution updated: " + std::to_string(w) + "x" + std::to_string(h));
}
// Check if GPU has RT Cores (hardware ray tracing)
static bool hasRTCores(int major, int minor)
{
    // RTX donan�m� SM 7.5 ile ba�lad�.
    if (major > 7) return true;            // SM 8.x, 9.x, 10.x � yeni RTX mimarileri
    if (major == 7 && minor >= 5) return true; // SM 7.5 � Turing
    return false;
}

// Check if GPU can run OptiX (SM 5.0+ required)
// Non-RTX GPUs will use compute-based BVH traversal (slower but works)
static bool isOptixCapable(int major, int minor)
{
    // OptiX 7.x requires SM 5.0 minimum (Maxwell and newer)
    // SM 5.0+ = GTX 9xx, GTX 10xx, GTX 16xx, RTX 20xx, RTX 30xx, RTX 40xx
    return major >= 5;
}

// Global GPU info for HUD display
std::string g_gpu_name = "";
bool g_has_rt_cores = false;

// ---------------------------------------------------------------------------
// Async OptiX backend init state (Blender-style non-blocking compile).
// When user switches to OptiX from the combo, we DON'T call initializeOptixIfAvailable
// synchronously on the UI thread (it blocks for 1-3 min on cold-cache first launches).
// Instead a worker thread builds the new OptiX backend while the current backend keeps
// rendering. Main thread polls the future each frame and hot-swaps when ready.
// ---------------------------------------------------------------------------
static std::atomic<bool> g_optix_async_in_progress{false};
static std::future<std::unique_ptr<Backend::IBackend>> g_optix_async_future;
static std::chrono::steady_clock::time_point g_optix_async_start_time;
static bool g_optix_async_cache_likely_warm = false;
// Pending result stash: once future.get() consumes the worker's output we hold the
// new backend here until rendering_in_progress is false so we can swap without
// tearing down GPU resources mid-animation/render frame.
static std::unique_ptr<Backend::IBackend> g_optix_async_built_pending;

static bool isOptixDiskCacheLikelyWarm()
{
#ifdef _WIN32
    wchar_t exeBufW[MAX_PATH] = {};
    const DWORD exeLen = GetModuleFileNameW(nullptr, exeBufW, MAX_PATH);
    if (exeLen == 0 || exeLen >= MAX_PATH) return false;

    std::error_code ec;
    const std::filesystem::path cacheDir = std::filesystem::path(exeBufW).parent_path() / "optix_cache";
    if (!std::filesystem::exists(cacheDir, ec) || !std::filesystem::is_directory(cacheDir, ec)) {
        return false;
    }

    for (const auto& entry : std::filesystem::directory_iterator(cacheDir, ec)) {
        if (ec) return false;
        if (entry.is_regular_file(ec) && entry.file_size(ec) > 0) {
            return true;
        }
    }
#endif
    return false;
}

static const char* optixAsyncHudMessage()
{
    return g_optix_async_cache_likely_warm
        ? "Preparing OptiX backend from shader cache. Renderer keeps running."
        : "OptiX shaders compiling on GPU (~1-3 min on first launch). Renderer keeps running.";
}

static float optixAsyncHudDuration(bool stillWantsOptix)
{
    if (!stillWantsOptix) return 0.05f;
    return g_optix_async_cache_likely_warm ? 5.0f : 999.0f;
}

void detectOptixHardware()
{
    SCENE_LOG_INFO("--- Hardware Detection ---");
#ifdef _WIN32
    // Prefer using the CUDA Driver API dynamically via nvcuda.dll so we never
    // rely on delay-load imports. This avoids SEH crashes when the driver is
    // missing. We'll query device count and compute capability from the driver.
    HMODULE hDriver = Platform::Dll::loadModuleWithPolicy("nvcuda.dll", Platform::Dll::DllCategory::Driver, false);
    if (!hDriver) {
        g_hasOptix = false;
        g_hasCUDA = false;
        g_gpu_name = "CPU Only";
        SCENE_LOG_WARN("NVIDIA Driver (nvcuda.dll) not found. GPU Rendering disabled.");
        return;
    }

    using PFN_cuInit = int(*)(unsigned int);
    using PFN_cuDeviceGetCount = int(*)(int*);
    using PFN_cuDeviceGet = int(*)(int*, int);
    using PFN_cuDeviceGetName = int(*)(char*, int, int);
    using PFN_cuDeviceComputeCapability = int(*)(int*, int*, int);

    PFN_cuInit pcuInit = (PFN_cuInit)GetProcAddress(hDriver, "cuInit");
    PFN_cuDeviceGetCount pcuDeviceGetCount = (PFN_cuDeviceGetCount)GetProcAddress(hDriver, "cuDeviceGetCount");
    PFN_cuDeviceGet pcuDeviceGet = (PFN_cuDeviceGet)GetProcAddress(hDriver, "cuDeviceGet");
    PFN_cuDeviceGetName pcuDeviceGetName = (PFN_cuDeviceGetName)GetProcAddress(hDriver, "cuDeviceGetName");
    PFN_cuDeviceComputeCapability pcuDevComputeCap = (PFN_cuDeviceComputeCapability)GetProcAddress(hDriver, "cuDeviceComputeCapability");

    if (!pcuInit || !pcuDeviceGetCount) {
        // Driver lacks expected symbols
        g_hasOptix = false;
        g_hasCUDA = false;
        g_gpu_name = "CPU Only";
        SCENE_LOG_WARN("CUDA Driver API symbols not found in nvcuda.dll. GPU Rendering disabled.");
        return;
    }

    int cuRes = pcuInit(0);
    if (cuRes != 0) {
        g_hasOptix = false;
        g_hasCUDA = false;
        g_gpu_name = "CPU Only";
        SCENE_LOG_WARN("cuInit failed. GPU Rendering disabled.");
        return;
    }

    int deviceCount = 0;
    cuRes = pcuDeviceGetCount(&deviceCount);
    if (cuRes != 0 || deviceCount == 0) {
        g_hasOptix = false;
        g_hasCUDA = false;
        g_gpu_name = "CPU Only";
        SCENE_LOG_WARN("CUDA Detection Failed: no driver devices found. Falling back to CPU mode.");
        return;
    }

    g_hasCUDA = true;
    SCENE_LOG_INFO("Found " + std::to_string(deviceCount) + " CUDA device(s).");

    bool foundOptix = false;
    for (int i = 0; i < deviceCount; ++i) {
        int dev = 0;
        if (pcuDeviceGet) pcuDeviceGet(&dev, i);

        int major = 0, minor = 0;
        if (pcuDevComputeCap) pcuDevComputeCap(&major, &minor, dev);

        char nameBuf[128] = "";
        if (pcuDeviceGetName) pcuDeviceGetName(nameBuf, sizeof(nameBuf), dev);

        bool capable = isOptixCapable(major, minor);
        std::string devName = nameBuf[0] ? std::string(nameBuf) : ("CUDA Device " + std::to_string(i));

        SCENE_LOG_INFO("Device [" + std::to_string(i) + "]: " + devName +
                       " (SM " + std::to_string(major) + "." + std::to_string(minor) + ") - " +
                       (capable ? "OptiX Capable" : "OptiX NOT Capable"));

        if (capable && !foundOptix) {
            g_gpu_name = devName;
            foundOptix = true;
            g_has_rt_cores = hasRTCores(major, minor);
            if (g_has_rt_cores) {
                SCENE_LOG_INFO("Selected: " + devName + " (Hardware RT enabled)");
            } else {
                SCENE_LOG_INFO("Selected: " + devName + " (OptiX Compute mode)");
            }

            // OptiX 9.0.0 SDK officially supports up to Ada (SM 8.9).
            // Blackwell (SM 10.0+) may work but JIT can take minutes on first run,
            // or initialization may fail outright. The user will get a CPU fallback.
            if (major >= 10) {
                SCENE_LOG_WARN("[GPU Compat] " + devName + " is SM " +
                    std::to_string(major) + "." + std::to_string(minor) +
                    " (Blackwell or newer). OptiX 9.0.0 SDK may not officially support this "
                    "architecture. First-time JIT compilation may take several minutes "
                    "— the splash screen WILL appear frozen during this time, that is normal. "
                    "If initialization ultimately fails, the app will fall back to CPU rendering. "
                    "Upgrade to OptiX 9.1+ for full Blackwell support.");
            }
        }
    }

    g_hasOptix = foundOptix;
    if (!g_hasOptix) {
        SCENE_LOG_WARN("No OptiX-compatible GPU (Maxwell SM 5.0+) found. GPU Rendering will be disabled.");
    }

    SCENE_LOG_INFO("--------------------------");
#else
    // Non-Windows platforms rely on standard CUDA runtime checks elsewhere
    g_hasCUDA = false;
    g_hasOptix = false;
    g_gpu_name = "CPU Only";
#endif
}
std::string WStringToString(const std::wstring& wstr) {
    if (wstr.empty()) return {};
    int size_needed = WideCharToMultiByte(CP_UTF8, 0, wstr.data(), (int)wstr.size(), nullptr, 0, nullptr, nullptr);
    std::string strTo(size_needed, 0);
    WideCharToMultiByte(CP_UTF8, 0, wstr.data(), (int)wstr.size(), strTo.data(), size_needed, nullptr, nullptr);
    return strTo;
}
bool initializeOptixIfAvailable() {
    if (!g_hasOptix) return false;

    try {
        // Create an OWNING backend (it will create its own OptixWrapper internally)
        auto backend = std::make_unique<Backend::OptixBackend>();
        g_backend = std::move(backend);
        
        // Initialize the backend
        if (!g_backend->initialize()) {
            SCENE_LOG_ERROR("OptiX backend initialize() returned false.");
            shutdownAndResetBackendSafe("optix_initialize_failed");
            // Initialization failed - mark OptiX as unavailable so UI/backends
            // won't continue to present it as a selectable runtime.
            g_hasOptix = false;
            return false;
        }
        
        // Set backend to renderer and UI
        ray_renderer.setBackend(g_backend.get());
        ui_ctx.backend_ptr = g_backend.get();
        if (auto* optixBackend = dynamic_cast<Backend::OptixBackend*>(g_backend.get())) {
            ui_ctx.optix_gpu_ptr = optixBackend->getOptixWrapper();
        } else {
            ui_ctx.optix_gpu_ptr = nullptr;
        }

        auto load_ptx = [](const std::wstring& filename) -> std::string {
            std::filesystem::path ptx_path = std::filesystem::path(L"ptx") / filename;
            if (!std::filesystem::exists(ptx_path)) ptx_path = filename; // legacy: PTX directly in exe dir
            std::ifstream file(ptx_path, std::ios::binary);
            if (!file.is_open()) {
                throw std::runtime_error("Failed to open PTX file: " + WStringToString(ptx_path));
            }
            return std::string((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        };

        Backend::ShaderProgramData shader_data;
        std::string raygen_ptx = load_ptx(L"raygen.ptx");
        std::string miss_ptx = load_ptx(L"miss_kernels.ptx");
        std::string hitgroup_ptx = load_ptx(L"hitgroup_kernels.ptx");

        shader_data.raygen = raygen_ptx;
        shader_data.miss = miss_ptx;
        shader_data.hitgroup = hitgroup_ptx;

        g_backend->loadShaders(shader_data);
    }
    catch (const std::exception& e) {
        SCENE_LOG_ERROR(std::string("OptiX initialization failed: ") + e.what());
        shutdownAndResetBackendSafe("optix_initialize_exception");
        g_hasOptix = false;
        return false;
    }
    catch (...) {
        SCENE_LOG_ERROR("OptiX initialization failed with unknown exception.");
        shutdownAndResetBackendSafe("optix_initialize_unknown_exception");
        g_hasOptix = false;
        return false;
    }

    return true;
}

// Worker-thread-safe OptiX backend builder.
// Returns a fully-initialized OptixBackend with shaders loaded, or nullptr on failure.
// Does NOT touch g_backend, ray_renderer, ui_ctx, or any other shared globals —
// installation is the main thread's job (see installPrebuiltOptixBackend below).
// CUDA/OptiX context creation and module compile on a worker thread is supported
// by the API; the primary CUDA context is shared across threads in the same process,
// and OptixDeviceContext is documented as thread-safe.
std::unique_ptr<Backend::IBackend> buildOptixBackendWorker() {
    if (!g_hasOptix) return nullptr;
    try {
        auto backend = std::make_unique<Backend::OptixBackend>();
        if (!backend->initialize()) {
            SCENE_LOG_ERROR("[OptiX async] backend->initialize() returned false on worker thread.");
            return nullptr;
        }

        auto load_ptx = [](const std::wstring& filename) -> std::string {
            std::filesystem::path ptx_path = std::filesystem::path(L"ptx") / filename;
            if (!std::filesystem::exists(ptx_path)) ptx_path = filename; // legacy: PTX directly in exe dir
            std::ifstream file(ptx_path, std::ios::binary);
            if (!file.is_open()) {
                throw std::runtime_error("Failed to open PTX file: " + WStringToString(ptx_path));
            }
            return std::string((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        };

        Backend::ShaderProgramData shader_data;
        shader_data.raygen = load_ptx(L"raygen.ptx");
        shader_data.miss = load_ptx(L"miss_kernels.ptx");
        shader_data.hitgroup = load_ptx(L"hitgroup_kernels.ptx");
        backend->loadShaders(shader_data);
        return backend;
    } catch (const std::exception& e) {
        SCENE_LOG_ERROR(std::string("[OptiX async] worker exception: ") + e.what());
        return nullptr;
    } catch (...) {
        SCENE_LOG_ERROR("[OptiX async] worker unknown exception.");
        return nullptr;
    }
}

// Main-thread installer for a pre-built OptiX backend. Tears down the currently
// active backend (whatever it is) and swaps in the new one, then wires up the
// renderer + UI pointers. Must run on the UI/main thread — touches globals.
// IMPORTANT: caller must guarantee rendering_in_progress is false and detach the
// renderer before calling. We do the detach defensively here too.
bool installPrebuiltOptixBackend(std::unique_ptr<Backend::IBackend> new_backend) {
    if (!new_backend) {
        g_hasOptix = false;
        return false;
    }
    // Detach the renderer/UI from the live backend before destroying it. The async
    // path's caller has typically already done this, but redo it as a safety net so
    // the renderer can't dereference a dangling pointer between shutdown and swap.
    ray_renderer.setBackend(nullptr);
    ui_ctx.backend_ptr = nullptr;
    ui_ctx.optix_gpu_ptr = nullptr;

    shutdownAndResetBackendSafe("optix_async_swap");
    g_backend = std::move(new_backend);
    ray_renderer.setBackend(g_backend.get());
    ui_ctx.backend_ptr = g_backend.get();
    if (auto* optixBackend = dynamic_cast<Backend::OptixBackend*>(g_backend.get())) {
        ui_ctx.optix_gpu_ptr = optixBackend->getOptixWrapper();
    } else {
        ui_ctx.optix_gpu_ptr = nullptr;
    }
    return true;
}

bool initializeVulkanIfAvailable() {
    RTPERF_FRAME_SCOPE("backend.vulkan.initialize");
    if (g_vulkan_device_lost || !viewportRebuildGateOpen()) {
        SCENE_LOG_WARN("[VulkanTransition] RT initialization deferred: device recovery gate.");
        return false;
    }
    SCENE_LOG_INFO("[VulkanTransition] begin render device initialization");
#ifdef _WIN32
    HMODULE vulkanDll = Platform::Dll::loadModuleWithPolicy("vulkan-1.dll", Platform::Dll::DllCategory::Driver, false);
    if (!vulkanDll) {
        SCENE_LOG_WARN("Vulkan Driver (vulkan-1.dll) not found. Vulkan Backend disabled.");
        return false;
    }
#endif
    try {
        auto backend = std::make_unique<Backend::VulkanBackendAdapter>();
        if (!backend->initialize()) {
            SCENE_LOG_ERROR("Vulkan backend initialization returned false.");
            return false;
        }
        
        g_backend = std::move(backend);
        ray_renderer.setBackend(g_backend.get());
        ui_ctx.backend_ptr = g_backend.get();
        ui_ctx.optix_gpu_ptr = nullptr;
        SCENE_LOG_INFO("[VulkanTransition] render device initialized; first RT frame pending.");
        return true;
    }
    catch (const std::exception& e) {
        SCENE_LOG_ERROR(std::string("Vulkan initialization failed: ") + e.what());
        return false;
    }
    catch (...) {
        SCENE_LOG_ERROR("Vulkan initialization failed with unknown exception.");
        return false;
    }
}



void init_RayTrophi_Pro_Dark_Thema()
{
    ImGuiStyle& style = ImGui::GetStyle();
    ImVec4* c = style.Colors;

    // Modern yumu�akl�k
    style.FrameRounding = 6.0f;
    style.WindowRounding = 5.0f;
    style.ScrollbarRounding = 6.0f;
    style.GrabRounding = 6.0f;
    style.TabRounding = 5.0f;
    style.PopupRounding = 4.0f;

    // Daha d�z ve net border
    style.WindowBorderSize = 1.0f;
    style.FrameBorderSize = 1.0f;
    style.PopupBorderSize = 1.0f;

    // Accent Color (marka rengi)
    ImVec4 accent = ImVec4(0.05f, 0.75f, 0.65f, 1.0f);

    // Arkaplanlar
    c[ImGuiCol_WindowBg] = ImVec4(0.10f, 0.10f, 0.11f, ui.panel_alpha);
    c[ImGuiCol_ChildBg] = ImVec4(0.10f, 0.10f, 0.11f, 0.95f);
    c[ImGuiCol_PopupBg] = ImVec4(0.11f, 0.11f, 0.13f, 1.0f);

    // Yaz�lar
    c[ImGuiCol_Text] = ImVec4(0.95f, 0.97f, 0.99f, 1.0f);
    c[ImGuiCol_TextDisabled] = ImVec4(0.45f, 0.45f, 0.48f, 1.0f);

    // �er�eveler
    c[ImGuiCol_FrameBg] = ImVec4(0.17f, 0.17f, 0.19f, 1);
    c[ImGuiCol_FrameBgHovered] = ImVec4(0.23f, 0.23f, 0.26f, 1);
    c[ImGuiCol_FrameBgActive] = accent;

    // Butonlar
    c[ImGuiCol_Button] = ImVec4(0.21f, 0.21f, 0.23f, 1);
    c[ImGuiCol_ButtonHovered] = accent;
    c[ImGuiCol_ButtonActive] = ImVec4(0.03f, 0.63f, 0.55f, 1.0f);

    // Header / se�ili elemanlar
    c[ImGuiCol_Header] = ImVec4(0.19f, 0.19f, 0.21f, 1);
    c[ImGuiCol_HeaderHovered] = accent;
    c[ImGuiCol_HeaderActive] = ImVec4(0.03f, 0.63f, 0.55f, 1);

    // Slider
    c[ImGuiCol_SliderGrab] = accent;
    c[ImGuiCol_SliderGrabActive] = ImVec4(0.03f, 0.63f, 0.55f, 1);

    // Border
    c[ImGuiCol_Border] = ImVec4(0.0f, 0.0f, 0.0f, 0.60f);
    c[ImGuiCol_BorderShadow] = ImVec4(0, 0, 0, 0);

    // Separator'lar (daha belirgin, modern �izgi)
    style.SeparatorTextPadding = ImVec2(10.0f, 8.0f);
    style.SeparatorTextAlign = ImVec2(0.0f, 0.5f); // 
    style.SeparatorTextBorderSize = 2.0f;  // default 1.0f
	// Accent renkli separator
    c[ImGuiCol_Separator] = ImVec4(0.25f, 0.75f, 0.70f, 0.60f); // accent soft
    c[ImGuiCol_SeparatorHovered] = ImVec4(0.25f, 0.80f, 0.75f, 1.00f);
    c[ImGuiCol_SeparatorActive] = ImVec4(0.20f, 0.90f, 0.85f, 1.00f);
   
    style.ItemSpacing = ImVec2(8, 6);   // 
    style.ItemInnerSpacing = ImVec2(6, 6);
}

int main(int argc, char* argv[]) try {
    // Short GPU-driven playback jobs must not spin all OMP workers between frames.
    if(!std::getenv("OMP_WAIT_POLICY"))SDL_setenv("OMP_WAIT_POLICY","PASSIVE",0);
    g_main_thread_id = std::this_thread::get_id();
    const int optimizer = VulkanRT::runRTOptimizerIfRequested(argc, argv);
    if (optimizer >= 0) return optimizer;
    installEarlyCrashHandlers();

    // Optional diagnostics:
    //   --startup-diagnostics : verbose startup breadcrumb logs
    //   --no-startup-diagnostics : suppress breadcrumb logs (default behavior)
    g_startupDiagVerbose = hasArg(argc, argv, "--startup-diagnostics") &&
                           !hasArg(argc, argv, "--no-startup-diagnostics");

    emergencyStartupLog(std::string("[Startup] main() entered ver=") +
                        kStartupDiagVersion +
                        " pid=" + std::to_string(GetCurrentProcessId()) +
                        " verbose=" + (g_startupDiagVerbose ? "1" : "0"));

    // Faz 0 Jolt Physics integration self-test. Runs a tiny standalone Jolt
    // world (sphere dropped onto a floor) and exits — proves Jolt links and
    // runs before any adapter/runtime wiring exists. Normal launches skip this.
    // Result goes to SceneLog.txt so it is visible even with the console closed.
    if (hasArg(argc, argv, "--jolt-selftest")) {
        auto logResult = [](const char* tag, const RayTrophiSim::JoltIntegration::SmokeTestResult& r) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "[Jolt][%s] init=%d stepped=%d steps=%d start_y=%.3f final_y=%.3f (expected ~0.5)",
                          tag, r.initialized ? 1 : 0, r.stepped ? 1 : 0, r.steps, r.start_y, r.final_y);
            const bool ok = r.initialized && r.stepped && r.final_y > 0.2f && r.final_y < 0.8f;
            if (ok) SCENE_LOG_INFO(std::string(buf) + " -> PASS");
            else    SCENE_LOG_ERROR(std::string(buf) + " -> FAIL");
        };
        // Raw-Jolt link/runtime proof (Faz 0) + JoltWorld wrapper proof (Faz 1).
        logResult("SmokeTest", RayTrophiSim::JoltIntegration::runSmokeTest());
        logResult("WorldTest", RayTrophiSim::JoltIntegration::runWorldTest());
        return 0;
    }

    // Half-edge mesh core self-test (edit mode Faz 1). Builds reference
    // topologies (cube, grid plane, tetrahedron, non-manifold fans), runs the
    // Euler operators and full structural validation, then exits. Result goes
    // to SceneLog.txt so it is visible even with the console closed.
    if (hasArg(argc, argv, "--hemesh-selftest")) {
        std::string report;
        const bool pass = MeshEdit::runHalfEdgeSelfTest(report);
        if (pass) SCENE_LOG_INFO("[HalfEdge]\n" + report);
        else      SCENE_LOG_ERROR("[HalfEdge]\n" + report);
        return pass ? 0 : 1;
    }

    // Register clean-shutdown cleanup: remove StartupCrash.log when the
    // application exits normally. Crashes will not run this handler.
    std::atexit(removeStartupCrashLogIfExists);

#ifdef _WIN32
    checkVcRuntimeRedistributable();
#endif

    setlocale(LC_ALL, "Turkish");
    startupDiagLog("[Startup] locale set");
    
    auto options = StudioShell::parseLaunchOptions(argc, argv);
    auto& project_to_load = options.project_to_load;
    auto& script_to_run = options.script_to_run;
    auto& cli_render_output = options.cli_render_output;
    auto& cli_render_spp = options.cli_render_spp;
    auto& cli_render_frame = options.cli_render_frame;
    auto& cli_seq_start_frame = options.cli_seq_start_frame;
    auto& cli_seq_end_frame = options.cli_seq_end_frame;
    auto& cli_seq_output_dir = options.cli_seq_output_dir;
    auto& cli_argument_error = options.cli_argument_error;
    auto& cli_argument_errors = options.cli_argument_errors;
    auto& cli_render_mode = options.cli_render_mode;
    auto& cli_seq_mode = options.cli_seq_mode;
    auto& run_hidden = options.run_hidden;
    int app_exit_code = cli_argument_error ? 2 : 0;
    startupDiagLog("[Startup] argv parsed");
    
#ifdef _WIN32
    // Konsolu tamamen kapat
    FreeConsole();
    startupDiagLog("[Startup] FreeConsole done");
    
    char exePath[MAX_PATH];
    GetModuleFileNameA(NULL, exePath, MAX_PATH);
    std::filesystem::current_path(std::filesystem::path(exePath).parent_path());
    startupDiagLog("[Startup] current_path set (win32)");
#else
    if (argc > 0) {
        std::filesystem::current_path(std::filesystem::path(argv[0]).parent_path());
    }
    startupDiagLog("[Startup] current_path set (non-win32)");
#endif

    // Ensure logger is firmly bound to the application directory (prevent wandering logs)
    g_sceneLog.initLogLocation();
    startupDiagLog("[Startup] g_sceneLog.initLogLocation done");

#ifdef _WIN32
    notifyIfVcRuntimeMissing();
#endif

    // Shared runtime: SDL platform first (splash needs it).
    if (!AppRuntime::initPlatform(startupDiagLog)) {
        return 1;
    }
    // ===========================================================================
    // SPLASH SCREEN - Frameless startup screen with loading status
    // ===========================================================================
    SplashScreen splash;
    startupDiagLog("[Startup] SplashScreen constructed");
    bool splashOk = !run_hidden && splash.init("RayTrophi_image.png", 900, 700);
    startupDiagLog(std::string("[Startup] splash.init done, ok=") + (splashOk ? "1" : "0"));
    if (splashOk) {
        splash.setStatus("Initializing...");
        splash.render();
        startupDiagLog("[Startup] splash first render done");
    }
    
    // Detect GPU Hardware
    if (splashOk) { splash.setStatus("Detecting CUDA/OptiX hardware..."); splash.render(); }
        startupDiagLog("[Startup] before g_sceneLog.clear");
    g_sceneLog.clear();
    for (const std::string& argument_error : cli_argument_errors) {
        SCENE_LOG_ERROR("[CLI] " + argument_error);
    }
        startupDiagLog("[Startup] g_sceneLog.clear done");
    detectOptixHardware();
        startupDiagLog("[Startup] detectOptixHardware done");

    // Create main window (shared runtime). Studio owns the title and splash status.
    if (splashOk) { splash.setStatus("Creating main window..."); splash.render(); }
    {
        AppRuntime::WindowConfig window_config;
        window_config.title = "RayTrophi Studio";
        window_config.width = image_width;
        window_config.height = image_height;
        window_config.startup_log = startupDiagLog;
        AppRuntime::createMainWindow(window_config);
    }

    // Initialize ImGui (shared runtime). Studio: Segoe UI with Turkish glyphs,
    // keyboard navigation and internal docking for the panel layout.
    if (splashOk) { splash.setStatus("Initializing ImGui..."); splash.render(); }
    {
        AppRuntime::ImGuiConfig imgui_config;
        imgui_config.font_path = "C:\\Windows\\Fonts\\segoeui.ttf";
        imgui_config.font_size = 16.0f;
        imgui_config.enable_keyboard_nav = true;
        imgui_config.enable_docking = true;
        imgui_config.startup_log = startupDiagLog;
        AppRuntime::initImGui(imgui_config);
    }
    ImGuiIO& io = ImGui::GetIO();

    // Initialize Theme using ThemeManager (prevents style overriding issues)
    if (!ThemeManager::instance().loadThemeSettings("theme.cfg", ui.panel_alpha)) {
        ThemeManager::instance().setTheme("RayTrophi Pro Dark");
    }
    ThemeManager::instance().applyCurrentTheme(ui.panel_alpha); 
    startupDiagLog("[Startup] ThemeManager init done");

    auto attachActiveBackendStatusCallback = [&]() {
        if (!g_backend) {
            return;
        }
        g_backend->setStatusCallback([&](const std::string& msg, int type) {
            ImVec4 color = ImVec4(1, 1, 1, 1);
            float  duration = 4.0f;
            if (type == 1) { color = ImVec4(1, 1, 0, 1);         duration = 6.0f; }
            if (type == 2) { color = ImVec4(1, 0.2f, 0.2f, 1);   duration = 8.0f; }
            ui.addViewportMessage(msg, duration, color);
        });
    };

    // -----------------------------------------------------------------------
    // syncActiveRenderBackendScene — GRANULAR version
    // Only re-uploads subsystems whose dirty flag is set. Falls back to full
    // sync when forceFullSync is true (e.g. first sync after backend create).
    // -----------------------------------------------------------------------
    // ★★★★★ TEK Vulkan dunya-senkron govdesi. ESKIDEN ortam dokusu yuklemesi
    //   (`setEnvironmentMap`) YALNIZCA `syncWorldDataToBackend` icindeydi, ama
    //   acilis / backend-degisimi / Solid->Rendered yollarinin HEPSI dogrudan
    //   bu lambdayi cagiriyordu. Sonuc: raster viewport adapter'i dunya
    //   verisini aliyor ama HDRI dokusunu ALMIYORDU -> `m_envTexID == 0` ->
    //   sceneGlobals.flags bit 2 bos -> `material_preview_sky.frag` HDRI dalini
    //   atlayip DUZ RENGE dusuyordu. Ayni projede Vulkan RT dogru aciyordu
    //   cunku env yuklemesini alan tek yol oydu.
    //   Kural: bir adapter'a dunya verisi yaziliyorsa ortam dokusu de AYNI
    //   govdede yazilir; ikisini ayirmak "panelin yalan soylemesi" sinifidir.
    // allowLutRegen=false: ortam dokusu + dunya buffer'i yazilir, ama pahali
    // SkyView/transmittance yeniden uretimi ATLANIR. Physical Sky slider'i
    // surulurken ~15 Hz'e sinirlanan tek sey odur; dokuyu de birlikte atlamak
    // HDRI'yi hicbir zaman yuklememek demekti.
    auto syncVulkanWorldToBackend = [&](Backend::VulkanBackendAdapter* backend, WorldData& data,
                                       bool allowLutRegen = true) {
        AppRuntime::syncVulkanWorld(backend, ray_renderer.world, data, allowLutRegen);
    };

    auto syncWorldDataToBackend = [&](Backend::IBackend* backend, bool allowLutRegen = true) {
        if (!backend) {
            return;
        }

        std::unique_ptr<ScopedCudaTextureUpload> allowCudaWorldTextureUpload;
        if (g_hasCUDA && g_hasOptix && dynamic_cast<Backend::OptixBackend*>(backend) != nullptr) {
            allowCudaWorldTextureUpload = std::make_unique<ScopedCudaTextureUpload>();
        }

        WorldData wd = ray_renderer.world.getGPUData();
        if (auto* vulkanBackend = dynamic_cast<Backend::VulkanBackendAdapter*>(backend)) {
            // Ortam dokusu + atmosfer + dunya buffer'i TEK govdede -- bkz.
            // syncVulkanWorldToBackend basindaki not.
            syncVulkanWorldToBackend(vulkanBackend, wd, allowLutRegen);
        } else {
            // Mirror the Vulkan branch's lazy LUT flush for OptiX/CPU backends: World::reset()
            // and World::deserialize() no longer bake the atmosphere LUT synchronously — they
            // only mark it dirty. Without this flush, an OptiX viewport in Nishita mode would
            // re-enter the world-sync gate every frame (needsLUTUpdate() never clears) and
            // render from a stale LUT.
            if (allowLutRegen && wd.mode == WORLD_MODE_NISHITA && ray_renderer.world.needsLUTUpdate() &&
                ray_renderer.world.flushLUT()) {
                wd = ray_renderer.world.getGPUData();
            }
            backend->setWorldData(&wd);
        }
    };

    auto syncActiveRenderBackendScene = [&](bool forceFullSync = false) -> bool {
        RTPERF_FRAME_SCOPE("backend.scene_sync");
        if (!g_backend) {
            return false;
        }

        bool did_geometry = false;
        if (forceFullSync || g_geometry_dirty) {
            ray_renderer.rebuildBackendGeometry(scene);
            if (!render_settings.use_vulkan && !ray_renderer.finalBoneMatrices.empty())
                g_backend->updateSceneGeometry(scene.world.objects, ray_renderer.finalBoneMatrices);
            applyPendingDeleteVisibilityToBackend(scene, g_backend.get());
            g_geometry_dirty = false;
            did_geometry = true;
            g_render_backend_synced_geometry_generation.store(
                g_scene_geometry_generation.load(std::memory_order_acquire),
                std::memory_order_release);
            g_render_mesh_edit_ledger = InPlaceMeshEditLedger{};
        }

        if (forceFullSync || g_materials_dirty || g_texture_pool_dirty || did_geometry) {
            ray_renderer.updateBackendMaterials(scene);
            syncMaterialBufferToViewportBackend(scene, ray_renderer);
            g_materials_dirty = false;
            // Clear after both backends have evicted their pools (each backend checks
            // g_texture_pool_dirty inside uploadMaterials after vkDeviceWaitIdle).
            g_texture_pool_dirty = false;
        }

        if (forceFullSync || g_gas_volumes_dirty) {
            ray_renderer.updateBackendGasVolumes(scene);
            g_gas_volumes_dirty = false;
        }

        if (forceFullSync || g_world_dirty) {
            syncWorldDataToBackend(g_backend.get());
            g_world_dirty = false;
        }

        if (forceFullSync || g_lights_dirty) {
            g_backend->setLights(scene.lights);
            g_lights_dirty = false;
        }

        if (forceFullSync || g_camera_dirty) {
            if (scene.camera) {
                ray_renderer.syncCameraToBackend(*scene.camera);
            }
            g_camera_dirty = false;
        }

        g_backend->resetAccumulation();
        if (forceFullSync || did_geometry) {
            // A full geometry sync has already rebuilt/refreshed the active
            // backend. Drop stale rebuild/refit requests that may have been
            // raised by live fluid/foam while a backend switch was in flight.
            g_optix_rebuild_pending = false;
            // EXCEPTION — Vulkan: rebuildBackendGeometry() above does NOT build for
            // Vulkan; it only RAISES g_vulkan_rebuild_pending so the heavy
            // updateGeometry()/createTLAS runs later in the deferred pending-block.
            // Clearing it here (correct for the SYNCHRONOUS OptiX path) silently
            // cancels that rebuild — after switching back to Vulkan RT the TLAS is
            // never built, so geometry is invisible and accumulation is stuck at
            // pass 0 (the reported bug; only Vulkan RT, because OptiX/CPU rebuild
            // synchronously). Keep the full-rebuild flag for Vulkan; the lighter
            // append/refit requests below are subsumed by it and safe to drop.
            if (!render_settings.use_vulkan) {
                g_vulkan_rebuild_pending = false;
            }
            g_vulkan_geometry_append_pending = false;
            g_gpu_refit_pending = false;
        }
        g_needs_optix_sync.store(false, std::memory_order_release);
        return true;
    };

    auto resolveRequestedRenderBackend = [&](bool allowAutoSelect, bool showHudWarnings) {
        bool requestedOptix = render_settings.use_optix;
        bool requestedVulkan = render_settings.use_vulkan;
        std::string fallbackMessage;

        if (requestedOptix && requestedVulkan) {
            // Vulkan RT is the recommended primary backend when hardware RT is
            // available — it outperforms OptiX in interactive viewport scenarios
            // across mesh / hair / volume after the async ping-pong + GPU tonemap +
            // LSS + persistent NanoVDB accessor refactor. Fall back to OptiX only
            // when Vulkan RT hardware support is absent.
            if (g_hasVulkanRT) {
                requestedOptix = false;
                SCENE_LOG_INFO("Both OptiX and Vulkan requested. Preferring Vulkan RT (recommended primary backend).");
            } else {
                requestedVulkan = false;
                SCENE_LOG_WARN("Both OptiX and Vulkan requested but no hardware Vulkan RT. Preferring OptiX.");
            }
        }

        if (requestedOptix && !g_hasOptix) {
            requestedOptix = false;
            if (g_hasVulkan) {
                requestedVulkan = true;
                fallbackMessage = "OptiX unsupported on this machine. Falling back to Vulkan.";
            } else {
                requestedVulkan = false;
                fallbackMessage = "OptiX unsupported on this machine. Falling back to CPU rendering.";
            }
        }

        if (requestedVulkan && !g_hasVulkan) {
            requestedVulkan = false;
            if (g_hasOptix) {
                requestedOptix = true;
                fallbackMessage = "Vulkan unsupported on this machine. Falling back to OptiX.";
            } else {
                fallbackMessage = "Vulkan unsupported on this machine. Falling back to CPU rendering.";
            }
        }

        if (!requestedOptix && !requestedVulkan && allowAutoSelect) {
            // Auto-select priority: Vulkan RT (hardware) → OptiX (CUDA) → CPU (Reference).
            // RTX / RT-capable cards naturally support Vulkan RT too, so when both are
            // available Vulkan wins the default slot; OptiX remains available but is
            // no longer auto-selected. Vulkan without hardware RT is NOT auto-selected
            // for rendering — it falls through to OptiX or CPU.
            if (g_hasVulkanRT) {
                requestedVulkan = true;
            } else if (g_hasOptix) {
                requestedOptix = true;
            }
        }

        render_settings.use_optix = requestedOptix;
        render_settings.use_vulkan = requestedVulkan;
        ui_ctx.render_settings.use_optix = requestedOptix;
        ui_ctx.render_settings.use_vulkan = requestedVulkan;

        if (!fallbackMessage.empty()) {
            SCENE_LOG_WARN(fallbackMessage);
            if (showHudWarnings) {
                ui.addViewportMessage(fallbackMessage, 7.0f, ImVec4(1.0f, 0.5f, 0.2f, 1.0f));
            }
        }
    };

    auto runSplashBusyTask = [&](const std::string& status, auto&& task) {
        if (!splashOk) {
            task();
            return;
        }

        splash.beginBusyStatus(status);
        auto future = std::async(std::launch::async, [&task]() {
            task();
        });

        while (future.wait_for(std::chrono::milliseconds(16)) != std::future_status::ready) {
            splash.tick();
            SDL_Delay(16);
        }

        future.get();
        splash.stopBusyStatus();
    };

    // ===========================================================================
    // VULKAN BACKEND TEST & CAPABILITY CHECK
    // ===========================================================================
    if (splashOk) { splash.setStatus("Checking Vulkan capabilities..."); splash.render(); }
    
    g_hasVulkan = false;
#ifdef _WIN32
    HMODULE testVulkan = Platform::Dll::loadModuleWithPolicy("vulkan-1.dll", Platform::Dll::DllCategory::Driver, false);
    if (testVulkan) {
        try {
            auto vulkanTest = std::make_unique<Backend::VulkanBackendAdapter>();
            if (vulkanTest->initialize()) {
                g_hasVulkan = true;
                // Query whether the device supports hardware ray-tracing
                if (auto* dev = vulkanTest->getVulkanDevice()) {
                    g_hasVulkanRT = dev->hasHardwareRT();
                } else {
                    g_hasVulkanRT = false;
                }
                SCENE_LOG_INFO(std::string("Vulkan capabilities checked and supported! Hardware RT: ") + (g_hasVulkanRT ? "yes" : "no"));
                vulkanTest->shutdown();
            }
        } catch (...) {
            SCENE_LOG_WARN("Vulkan test threw an exception, disabled.");
        }
    } else {
        SCENE_LOG_WARN("vulkan-1.dll not found. Vulkan capabilities disabled.");
    }
#else
    auto vulkanTest = std::make_unique<Backend::VulkanBackendAdapter>();
    if (vulkanTest->initialize()) {
        g_hasVulkan = true; // 
        SCENE_LOG_INFO("Vulkan capabilities checked and supported!");
        vulkanTest->shutdown();
    } else {
        g_hasVulkan = false; // 
    }
#endif

    if (g_hasVulkan) {
        (void)initializeViewportBackendIfAvailable();
    }

    // Load Project or Create Default Scene
    if (!project_to_load.empty() && std::filesystem::exists(project_to_load)) {
        if (splashOk) { splash.setStatus("Loading Project..."); splash.render(); }
        const bool project_opened = ProjectManager::getInstance().openProject(project_to_load, scene, render_settings, ray_renderer, g_backend.get(),
            [&](int progress, const std::string& msg) {
                if (splashOk) {
                    splash.setStatus(msg);
                    splash.render();
                }
            });
        if (cli_render_mode && !project_opened) {
            SCENE_LOG_ERROR("CLI project could not be loaded: " + project_to_load);
            cli_argument_error = true;
            app_exit_code = 2;
        }
        // ★★★ ESKIDEN: `= g_hasVulkan ? 1 : 2;` — yani her acilis Material'i
        //   ZORLUYORDU. Kural artik bunu yasakliyor (bkz. scene_ui.h).
        //   Vulkan varsa Solid, yoksa Rendered zaten tek secenek.
        ui.viewport_settings.shading_mode = g_hasVulkan ? 0 : 2;
    } else {
        if (splashOk) { splash.setStatus("Creating General Scene template..."); splash.render(); }
        const auto template_result = raytrophi::templates::TemplateSession::instance().open(
            "raytrophi.start.general_scene", "discard", ui_ctx, ui, &ui.history);
        if (!template_result.opened) {
            SCENE_LOG_ERROR("General Scene startup template failed: " + template_result.code);
        }
        // ★★★ Ayni kural: acilis template'i de Material'i zorlayamaz.
        //   TemplateUiStateAdapter zaten agir modu Solid'e kisitliyor; buradaki
        //   satir onu EZIYORDU, o yuzden burada da duzeltilmesi sart.
        ui.viewport_settings.shading_mode = g_hasVulkan ? 0 : 2;
    }
    resolveRequestedRenderBackend(true, false);
    ui_ctx.render_settings.use_optix = render_settings.use_optix;
    ui_ctx.render_settings.use_vulkan = render_settings.use_vulkan;
    ui_ctx.render_settings.backend_changed = render_settings.backend_changed;
    ui.invalidateCache(); // Ensure procedural objects are listed/selectable
    prepareCpuPickingState(scene, ui);
    
    // Build initial BVH and OptiX structures
    if (splashOk) { splash.setStatus("Building BVH structures..."); splash.render(); }
    ray_renderer.world.initializeLUT(); // Essential for Nishita Sky performance
    ray_renderer.rebuildBVH(scene, UI_use_embree);
    if (g_viewport_backend) {
        WorldData wd = ray_renderer.world.getGPUData();
        if (auto* vkViewport = dynamic_cast<Backend::VulkanBackendAdapter*>(g_viewport_backend.get())) {
            syncVulkanWorldToBackend(vkViewport, wd);
        } else {
            g_viewport_backend->setWorldData(&wd);
        }
        g_viewport_backend->setLights(scene.lights);
        if (scene.camera) {
            g_viewport_backend->syncCamera(*scene.camera);
        }
        if (ui.viewport_settings.shading_mode != 2) {
            g_viewport_raster_rebuild_pending = true;
        }
    }
    if (render_settings.use_optix || render_settings.use_vulkan) {
        // Always allow deferred prepare so the render backend gets created.
        // The granular syncActiveRenderBackendScene and generation-based
        // buildRasterGeometry will prevent redundant heavy work.
        g_deferred_render_backend_prepare_pending.store(true, std::memory_order_release);
        g_deferred_render_backend_prepare_delay_frames = 2;
        g_needs_optix_sync.store(true, std::memory_order_release);
    } else {
        g_deferred_render_backend_prepare_pending.store(false, std::memory_order_release);
        g_deferred_render_backend_prepare_delay_frames = 0;
        g_needs_optix_sync.store(false, std::memory_order_release);
    }
    g_needs_geometry_rebuild.store(false, std::memory_order_release);
    // Update initial camera vectors
    if (scene.camera) scene.camera->update_camera_vectors();

    // First-run PTX JIT / backend creation can block for a long time on a new
    // machine. Do the initial backend prepare before the main window is shown
    // so the app waits behind the splash instead of looking frozen in Solid mode.
    if (g_deferred_render_backend_prepare_pending.load(std::memory_order_acquire) &&
        !render_settings.backend_changed &&
        !ui_ctx.render_settings.backend_changed &&
        !rendering_in_progress.load()) {
        resolveRequestedRenderBackend(false, false);

        const bool currentIsVulkan = (dynamic_cast<Backend::VulkanBackendAdapter*>(g_backend.get()) != nullptr);
        const bool currentIsOptix = (dynamic_cast<Backend::OptixBackend*>(g_backend.get()) != nullptr);
        const bool requestedVulkan = render_settings.use_vulkan;
        const bool requestedOptix = render_settings.use_optix;
        const bool matchingBackendReady =
            (requestedVulkan && currentIsVulkan) ||
            (requestedOptix && currentIsOptix);

        if ((requestedVulkan || requestedOptix) && !matchingBackendReady) {
            bool success = true;
            if (requestedVulkan) {
                const std::string status =
                    "Vulkan JIT compile on " + g_gpu_name +
                    " (first launch, ~1-3 min)";
                runSplashBusyTask(status, [&]() {
                    success = initializeVulkanIfAvailable();
                    if (!success) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(180));
                        success = initializeVulkanIfAvailable();
                    }
                    if (!success) {
                        SCENE_LOG_ERROR("Startup fallback to CPU. Vulkan failed.");
                        render_settings.use_vulkan = false;
                        ui_ctx.render_settings.use_vulkan = false;
                    }
                });
            } else if (requestedOptix) {
                const std::string status =
                    "OptiX JIT compile on " + g_gpu_name +
                    " (first launch, ~1-3 min)";
                runSplashBusyTask(status, [&]() {
                    success = initializeOptixIfAvailable();
                    if (!success) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(180));
                        success = initializeOptixIfAvailable();
                    }
                    if (!success) {
                        SCENE_LOG_ERROR("Startup fallback to CPU. OptiX failed.");
                        render_settings.use_optix = false;
                        ui_ctx.render_settings.use_optix = false;
                    }
                });
            }

            if (success && g_backend) {
                attachActiveBackendStatusCallback();
                const std::string uploadStatus =
                    std::string("Uploading render scene to ") +
                    (requestedOptix ? "OptiX" : "Vulkan") +
                    " on GPU: " + g_gpu_name;
                runSplashBusyTask(uploadStatus, [&]() {
                    (void)syncActiveRenderBackendScene(true);
                });
            } else {
                extern bool g_cpu_sync_pending;
                g_cpu_sync_pending = true;
            }

            ui_ctx.render_settings.use_optix = render_settings.use_optix;
            ui_ctx.render_settings.use_vulkan = render_settings.use_vulkan;
            render_settings.backend_changed = false;
            ui_ctx.render_settings.backend_changed = false;
            g_deferred_render_backend_prepare_pending.store(false, std::memory_order_release);
            g_deferred_render_backend_prepare_delay_frames = 0;
        } else if (matchingBackendReady && g_needs_optix_sync.load(std::memory_order_acquire)) {
            const std::string uploadStatus =
                std::string("Uploading render scene to active GPU backend: ") + g_gpu_name;
            runSplashBusyTask(uploadStatus, [&]() {
                (void)syncActiveRenderBackendScene(true);
            });
            g_deferred_render_backend_prepare_pending.store(false, std::memory_order_release);
            g_deferred_render_backend_prepare_delay_frames = 0;
        }
    }

    // ===========================================================================
    // SPLASH COMPLETE - Auto-close with fade out (no more waiting for click)
    // ===========================================================================
    if (splashOk) {
        splash.setStatus("Ready!");
        splash.render();
        SDL_Delay(300);  // Brief pause to show "Ready!" status
        splash.fadeOut(400);  // Quick fade out animation
        splash.close();
    }
    
    // Show main window now that loading is complete
    if (!run_hidden) {
        SDL_ShowWindow(window);
        SDL_MaximizeWindow(window);
    }
    
    // ===========================================================================
    // GPU MODE HUD NOTIFICATION - Inform user about rendering backend
    // ===========================================================================
    // Prefer render_settings flags (they may be set before backend object exists)
    bool activeOptix = render_settings.use_optix || ui_ctx.render_settings.use_optix ||
                       (dynamic_cast<Backend::OptixBackend*>(g_backend.get()) != nullptr);
    bool activeVulkan = render_settings.use_vulkan || ui_ctx.render_settings.use_vulkan ||
                        (dynamic_cast<Backend::VulkanBackendAdapter*>(g_backend.get()) != nullptr);

    if (activeOptix) {
        if (g_has_rt_cores) {
            ui.addViewportMessage("GPU: " + g_gpu_name + " (RTX - Hardware Ray Tracing)", 5.0f, ImVec4(0.3f, 1.0f, 0.5f, 1.0f));
        } else {
            ui.addViewportMessage("GPU: " + g_gpu_name + " (Compute Mode - No RT Cores)", 6.0f, ImVec4(1.0f, 0.8f, 0.2f, 1.0f));
            ui.addViewportMessage("Performance may be slower than RTX cards", 6.0f, ImVec4(0.8f, 0.8f, 0.8f, 1.0f));
        }
    } else if (activeVulkan) {
        ui.addViewportMessage("GPU: " + g_gpu_name + " (Vulkan Path Tracing)", 5.0f, ImVec4(0.45f, 0.8f, 1.0f, 1.0f));
    } else {
        ui.addViewportMessage("CPU Rendering Mode (No compatible GPU found)", 6.0f, ImVec4(1.0f, 0.5f, 0.3f, 1.0f));
    }

    // ===========================================================================
    // FORCE INITIAL RESOLUTION APPLY
    // Ensures rendering bounds, surfaces, and CPU buffers perfectly align 
    // down to the exact pixel, bypassing Windows DPI/Window-Frame issues.
    // ===========================================================================
    pending_width = image_width;
    pending_height = image_height;
    pending_resolution_change = true;

    // Scripting/API facade: bind once, drain queued API work once per frame
    // below (skipped while a scene load is in flight). See
    // docs/API_SCRIPTING_ROADMAP.md.
    rtapi::bind(&ui_ctx, &ui.history);
    // Simulation node types + the attribute resolver they read through. Must
    // follow bind(): the resolver reaches the scene via rtapi's context.
    rtapi::initSimulationNodes();
    // Register only implemented mesh tools. Planned operations remain hidden from
    // UI/IPC/agents until their canonical flat-SoA operation is complete.
    MeshEdit::registerBuiltInMeshTools();

    std::string python_error;
    if (!rtpython::initialize(python_error)) {
        SCENE_LOG_ERROR("Embedded Python initialization failed: " + python_error);
        ui.addViewportMessage("Python runtime failed to initialize. See SceneLog.txt.", 8.0f,
                              ImVec4(1.0f, 0.35f, 0.3f, 1.0f));
        if (cli_render_mode && !script_to_run.empty()) {
            cli_argument_error = true;
            app_exit_code = 2;
        }
    } else {
        // The API smoke test (scripts/rt_api_smoke_test.py) is no longer run
        // automatically at startup — the Python Console can now load and run it
        // (or any script) on demand, so the auto-run only added launch cost.
        // The explicit --script CLI path below stays for automation/render-farm.
        if (!script_to_run.empty()) {
            const rtapi::Result script_result = rtapi::runScriptFile(script_to_run);
            if (!script_result.ok) {
                SCENE_LOG_ERROR("Startup Python script failed: " + script_to_run + "\n" + script_result.error);
                ui.show_python_console = true;
                if (cli_render_mode) {
                    cli_argument_error = true;
                    app_exit_code = 2;
                }
            }
        }
    }

    // IPC/JSON gate (Faz 4c): start the named-pipe server thread after Python
    // init so that external processes can send JSON commands to rtapi.
    {
        std::string ipc_error;
        if (rtipc::start(ipc_error)) {
            SCENE_LOG_INFO("IPC server started on \\\\.\\pipe\\RayTrophiStudio");
            if (rtipc::isRemoteRunning())
                SCENE_LOG_INFO("Secure remote IPC TLS listener started");
        } else {
            SCENE_LOG_WARN("IPC server failed to start: " + ipc_error);
        }
    }

    if (cli_argument_error) {
        quit = true;
    } else if (cli_render_mode) {
        if (cli_render_frame >= 0) {
            const rtapi::Result frame_result = rtapi::setFrame(cli_render_frame);
            if (!frame_result.ok) {
                SCENE_LOG_ERROR("CLI frame setup failed: " + frame_result.error);
                app_exit_code = 2;
                quit = true;
            }
        }
        if (!quit) {
            const rtapi::Result render_result = rtapi::renderFrame(cli_render_output, cli_render_spp);
            if (!render_result.ok) {
                SCENE_LOG_ERROR("CLI final render failed to start: " + render_result.error);
                app_exit_code = 2;
                quit = true;
            } else {
                SCENE_LOG_INFO("[CLI Render] Started: " + rtapi::renderOutputPath() +
                               " | spp=" + std::to_string(cli_render_spp) +
                               (cli_render_frame >= 0
                                    ? " | frame=" + std::to_string(cli_render_frame)
                                    : std::string()));
            }
        }
    } else if (cli_seq_mode) {
        // Multi-frame sequence render via the g_seq_save_active state machine.
        const rtapi::Result seq_result = rtapi::renderSequence(
            cli_seq_output_dir, cli_render_spp,
            cli_seq_start_frame, cli_seq_end_frame);
        if (!seq_result.ok) {
            SCENE_LOG_ERROR("CLI sequence render failed to start: " + seq_result.error);
            app_exit_code = 2;
            quit = true;
        } else {
            SCENE_LOG_INFO("[CLI Sequence] Started: " + cli_seq_output_dir +
                           " | frames=" + std::to_string(cli_seq_start_frame) +
                           "-" + std::to_string(cli_seq_end_frame) +
                           " | spp=" + std::to_string(cli_render_spp));
        }
    }

    SDL_Event e;
    AppRuntime::FrameCycle frame_cycle;
    while (!quit) {
        frame_cycle.beginIteration();
        // ★★★ ANA DONGU OLCUMU (2026-09-03).
        // Buraya kadar yalnizca backend'in `renderProgressive`'i ve ekran
        // yolunun iki kopyasi olculuyordu. Olcum sunu gosterdi: surekli kamera
        // hareketinde backend karesi ~1.2 ms iken dongu ~26 ms -- yani karenin
        // %95'i HICBIR ALETIN BAKMADIGI yerdeydi. "142 ms" gibi bir sayiyi
        // bilesenlere ayirmak bu yuzden imkansizdi.
        //
        // ★★ Bolumler `loop.*` adiyla rt.perf kaydina yazilir: perf.reset ile
        // pencere acilir, perf.list ile okunur. `max_ms` NADIR yavas kareyi
        // yakalar -- ortalama onu eritir, ve aranan sey zaten nadir olandir.
        //
        // ★ Kapsamlar RTPERF_FRAME_SCOPE: calisma seti OLCULMEZ. Kare basina
        // iki GetProcessMemoryInfo cagrisi, 0.5 ms'lik bir bolumde olctugu seyi
        // bozardi. rss alanlari bu yuzden `rss_measured=false` ile YOKLUK
        // olarak raporlanir, sifir olarak degil.
        RTPERF_FRAME_SCOPE("loop.frame");
        // One dynamics tick token per viewport frame. updateAllTransforms runs more than once
        // per frame (animation update + UI draw); this lets rigid-dynamic hair integrate its
        // Verlet at most once per frame while still settling after the object stops.
        ray_renderer.getHairSystem().beginDynamicsFrame();

        // Aralikli autosave. `busy` iken hicbir sey yapmaz: sahne yuklenirken
        // yazmak yarim bir sahneyi kurtarma dosyasi diye kaydetmek olurdu.
        // ★ Playback is busy too: the save runs on this thread, so even the
        //   byte-copy path stalls a playing sim for the time it takes to write
        //   the whole .bin (1.2 GB in the wax scene). A due save fires on the
        //   first tick after pause instead.
        raytrophi::autosave::tick(
            scene, render_settings, ray_renderer,
            ui.scene_loading.load() || g_scene_loading_in_progress.load() ||
                rendering_in_progress.load() || ui.timeline.isPlaying());

        // ★★★★★ TDR'den AYNI OTURUMDA donus. `backend_changed` blogu yalnizca
        //   kullanici mod degistirince kosar; cihaz kaybindan sonra onu
        //   bekleyemeyiz, cunku o blok da ayni kapiya takilir ve kullanici
        //   "raster'a da RT'ye de donsem ayaga kalkmiyor" durumunda kalir.
        //   Kapi acilinca dongu KENDISI bir kez daha dener.
        // ★★★ "Biraktim" durumundan CIKIS YOLU. Otomatik kurtarma butcesi
        //   dolunca kendiliginden tekrar denemeyiz -- ama kullanicinin viewport
        //   modunu elle degistirmesi acik bir "tekrar dene" niyetidir, ve tek
        //   cikis yolu IPC olsaydi panel basindaki kullanici uygulamayi yeniden
        //   baslatmak zorunda kalirdi.
        {
            static int s_prevShadingMode = -1;
            const int mode = ui.viewport_settings.shading_mode;
            if (s_prevShadingMode != -1 && mode != s_prevShadingMode &&
                g_viewport_recovery_given_up.load(std::memory_order_acquire)) {
                g_viewport_recovery_given_up.store(false, std::memory_order_release);
                VulkanRecoveryPolicy::resetAttempts();
                g_viewport_recovery_consecutive_losses.store(0, std::memory_order_release);
                g_viewport_rebuild_pending_after_loss.store(true, std::memory_order_release);
                g_viewport_rebuild_not_before_ms.store(0, std::memory_order_release);
                SCENE_LOG_INFO("[Viewport] Recovery re-armed by a manual viewport mode change.");
            }
            s_prevShadingMode = mode;
        }

        // Yeniden kurulan viewport yeterince uzun ayakta kaldiysa seriyi sifirla.
        if (g_viewport_backend &&
            g_viewport_recovery_consecutive_losses.load(std::memory_order_acquire) > 0) {
            const long long recoveredAt = g_viewport_recovered_at_ms.load(std::memory_order_acquire);
            if (recoveredAt != 0) {
                const long long nowMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now().time_since_epoch()).count();
                if (nowMs - recoveredAt >= kViewportRecoverySettleMs) {
                    g_viewport_recovery_consecutive_losses.store(0, std::memory_order_release);
                    g_viewport_recovered_at_ms.store(0, std::memory_order_release);
                }
            }
        }

        if (g_viewport_rebuild_pending_after_loss.load(std::memory_order_acquire) &&
            !g_viewport_recovery_given_up.load(std::memory_order_acquire) &&
            !g_viewport_backend && g_hasVulkan && viewportRebuildGateOpen() &&
            !ui.scene_loading.load() && !g_scene_loading_in_progress.load()) {
            g_viewport_rebuild_attempts.fetch_add(1, std::memory_order_acq_rel);
            SCENE_LOG_INFO("[VulkanRecovery] begin viewport device initialization");
            if (initializeViewportBackendIfAvailable()) {
                VulkanRecoveryPolicy::resetAttempts();
                g_viewport_rebuild_pending_after_loss.store(false, std::memory_order_release);
                g_viewport_rebuild_not_before_ms.store(0, std::memory_order_release);
                // ★★ Seri BURADA sifirlanmaz. "Kuruldu" hayatta kaldigi anlamina
                //   gelmez -- tam da olculmek istenen sey, kurulan seyin bir
                //   sonraki karede yine olup olmadigi. Sifirlama, viewport
                //   kViewportRecoverySettleMs kadar ayakta kalirsa yapilir.
                g_viewport_recovered_at_ms.store(
                    std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now().time_since_epoch()).count(),
                    std::memory_order_release);
                g_viewport_raster_rebuild_pending = true;
                render_settings.backend_changed = true;   // sahne/isik/kamera yeniden baglansin
                ui.addViewportMessage("Vulkan viewport recovered after device loss.", 5.0f,
                                      ImVec4(0.4f, 1.0f, 0.5f, 1.0f));
                SCENE_LOG_INFO("[Viewport] Rebuilt after device loss (attempt " +
                               std::to_string(g_viewport_rebuild_attempts.load()) + ").");
            } else {
                // Basarisizsa kapiyi ileri at; her karede yeniden denemek
                // surucuyu daha da dovmekten baska bir sey yapmaz.
                const long long nowMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now().time_since_epoch()).count();
                g_viewport_rebuild_not_before_ms.store(nowMs + 2500, std::memory_order_release);
                VulkanRecoveryPolicy::recordFailedAttempt();
            }
        }

        frame_cycle.pumpMainThreadWork(
            !ui.scene_loading.load() && !g_scene_loading_in_progress.load());
        // If Vulkan reported memory pressure (typically OOM/shared-memory exhaustion),
        // schedule a safe backend recreate using the already hardened switch path.
        // ★★★ This used to be a NO-OP that looked like a recovery: it only set
        //   backend_changed, the switch block saw "Vulkan requested, Vulkan
        //   active" and skipped the teardown, then re-synced the dirty scene into
        //   the same full GPU -- which raised pressure again, every frame. With a
        //   36M-triangle scene each lap is seconds of upload into an
        //   oversubscribed card: the app reads as hung. Now: free what the
        //   viewport device holds, recreate FOR REAL, and at most once per
        //   minute -- a second OOM right after a clean recreate means the scene
        //   does not fit, and retrying cannot change that.
        if (isActiveRenderBackendVulkan() &&
            g_vulkan_trim_recreate_requested.exchange(false, std::memory_order_acq_rel)) {
            if (!ui.scene_loading.load() && !g_scene_loading_in_progress.load()) {
                static int s_pressureRecreates = 0;
                static long long s_lastPressureRecreateMs = 0;
                const long long nowMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now().time_since_epoch()).count();
                if (nowMs - s_lastPressureRecreateMs > 60000) s_pressureRecreates = 0;
                yieldViewportVramToRenderBackend("memory_pressure", false);
                if (s_pressureRecreates >= 1) {
                    SCENE_LOG_ERROR("[Vulkan] Memory pressure persists after a clean backend recreate (" +
                                    vramReadingForLog() + "). Not recreating again: the scene does not fit "
                                    "in VRAM. Switch to OptiX or reduce the scene.");
                    ui.addViewportMessage("Vulkan RT: scene does not fit in VRAM. Switch to OptiX or reduce the scene.",
                                          10.0f, ImVec4(1.0f, 0.4f, 0.2f, 1.0f));
                } else {
                    ++s_pressureRecreates;
                    s_lastPressureRecreateMs = nowMs;
                    SCENE_LOG_WARN("Vulkan memory pressure detected (" + vramReadingForLog() +
                                   "). Recreating the Vulkan render backend.");
                    ui.addViewportMessage("Vulkan memory pressure detected. Recreating the Vulkan backend.", 5.0f, ImVec4(1.0f, 0.8f, 0.2f, 1.0f));
                    g_vulkan_pressure_recreate_forced = true;
                    render_settings.backend_changed = true;
                    ui_ctx.render_settings.backend_changed = true;
                    // Force a fresh accumulation after device recreate.
                    start_render = true;
                }
            } else {
                // Loader is active; defer to next safe loop iteration.
                g_vulkan_trim_recreate_requested.store(true, std::memory_order_release);
            }
        }

        if (g_deferred_render_backend_prepare_pending.load(std::memory_order_acquire) &&
            !render_settings.backend_changed &&
            !ui_ctx.render_settings.backend_changed &&
            !ui.scene_loading.load() &&
            !g_scene_loading_in_progress.load() &&
            !rendering_in_progress.load() &&
            !g_viewport_raster_rebuild_pending) {
            if (g_deferred_render_backend_prepare_delay_frames > 0) {
                --g_deferred_render_backend_prepare_delay_frames;
            } else {
                resolveRequestedRenderBackend(false, false);

                const bool currentIsVulkan = (dynamic_cast<Backend::VulkanBackendAdapter*>(g_backend.get()) != nullptr);
                const bool currentIsOptix = (dynamic_cast<Backend::OptixBackend*>(g_backend.get()) != nullptr);
                const bool requestedVulkan = render_settings.use_vulkan;
                const bool requestedOptix = render_settings.use_optix;
                const bool matchingBackendReady =
                    (requestedVulkan && currentIsVulkan) ||
                    (requestedOptix && currentIsOptix);

                if ((requestedVulkan || requestedOptix) && !matchingBackendReady) {
                    render_settings.backend_changed = true;
                    ui_ctx.render_settings.backend_changed = true;
                } else if (matchingBackendReady && g_needs_optix_sync.load(std::memory_order_acquire)) {
                    (void)syncActiveRenderBackendScene();
                    g_deferred_render_backend_prepare_pending.store(false, std::memory_order_release);
                } else {
                    g_deferred_render_backend_prepare_pending.store(false, std::memory_order_release);
                }
            }
        }

        if (render_settings.backend_changed || g_vulkan_device_lost) {
            // Avoid backend destruction/recreation while a scene load thread is active.
            // The switch will be processed immediately after loading completes.
            if (ui.scene_loading.load() || g_scene_loading_in_progress.load()) {
                SDL_Delay(1);
            } else {
            if (!g_vulkan_device_lost) resolveRequestedRenderBackend(false, true);
            // If user re-selects the already active backend, skip costly teardown/recreate.
            const bool currentIsVulkan = (dynamic_cast<Backend::VulkanBackendAdapter*>(g_backend.get()) != nullptr);
            const bool currentIsOptix  = (dynamic_cast<Backend::OptixBackend*>(g_backend.get()) != nullptr);
            const bool requestedVulkan = render_settings.use_vulkan;
            const bool requestedOptix  = render_settings.use_optix;
            const bool sameBackendRequested = !g_vulkan_device_lost &&
                !g_vulkan_pressure_recreate_forced && (
                (requestedVulkan && currentIsVulkan) ||
                (requestedOptix && currentIsOptix) ||
                ((!requestedVulkan && !requestedOptix) && !g_backend));

            if (sameBackendRequested) {
                if (g_backend) {
                    attachActiveBackendStatusCallback();
                    // Re-selecting the active Vulkan backend may still need a scene
                    // sync because New Project/initialization paths can mark the
                    // backend dirty without a teardown/recreate. But gate it on an
                    // ACTUAL dirty signal — an accidental re-select of the already
                    // active backend with nothing dirty must be a no-op, NOT a forced
                    // full geometry rebuild (the heavy deferred Vulkan TLAS build for
                    // nothing). OptiX already behaves this way; this brings Vulkan in
                    // line. The g_*_dirty set below is exactly what syncActiveRender-
                    // BackendScene consumes, so it's complete.
                    const bool sceneDirty =
                        g_geometry_dirty || g_materials_dirty || g_texture_pool_dirty ||
                        g_gas_volumes_dirty || g_world_dirty || g_lights_dirty ||
                        g_camera_dirty || g_vulkan_rebuild_pending;
                    const bool needsSync = g_needs_optix_sync.load(std::memory_order_acquire);
                    const bool geometryStale = currentIsVulkan &&
                        (g_geometry_dirty || g_vulkan_rebuild_pending ||
                         g_render_backend_synced_geometry_generation.load(std::memory_order_acquire) !=
                         g_scene_geometry_generation.load(std::memory_order_acquire));
                    if (geometryStale || needsSync || (currentIsVulkan && sceneDirty)) {
                        (void)syncActiveRenderBackendScene(geometryStale || (currentIsVulkan && needsSync));
                    }
                }
                render_settings.backend_changed = false;
                ui_ctx.render_settings.backend_changed = false;
                ui_ctx.render_settings.use_optix = render_settings.use_optix;
                ui_ctx.render_settings.use_vulkan = render_settings.use_vulkan;
                if (g_backend) g_backend->resetAccumulation();
                g_deferred_render_backend_prepare_pending.store(false, std::memory_order_release);
                g_deferred_render_backend_prepare_delay_frames = 0;
                continue;
            }


            // ┌─────────────────────────────────────────────────────────────────────┐
            // │ Async path: user switching TO OptiX from a different live backend.  │
            // │ Don't destroy the current backend here — it must keep rendering     │
            // │ during the 1-3 min JIT compile. Kick off a worker thread to build a │
            // │ new OptixBackend, then fall through to the end of the switch block. │
            // │ The polling block below this `if (backend_changed)` hot-swaps when  │
            // │ the future is ready (typically <5s post-cache, up to 3min on cold). │
            // └─────────────────────────────────────────────────────────────────────┘
            bool asyncOptixHandled = false;
            if (!g_vulkan_device_lost && requestedOptix && !currentIsOptix) {
                if (g_suspended_optix_backend) {
                    // Reuse the already-compiled OptiX core. Its scene resources
                    // were dropped on suspension and are rebuilt by the full sync.
                    if (rendering_in_progress.load()) {
                        ui.addViewportMessage("OptiX gecisi render/animasyon bitince uygulanacak.", 3.0f,
                                              ImVec4(1.0f, 0.85f, 0.3f, 1.0f));
                        SDL_Delay(1);
                    } else if (installPrebuiltOptixBackend(std::move(g_suspended_optix_backend))) {
                        ui.addViewportMessage("OptiX ready (cached pipeline).", 3.0f,
                                              ImVec4(0.45f, 0.95f, 0.45f, 1.0f));
                        ui_ctx.render_settings.use_optix = true;
                        ui_ctx.render_settings.use_vulkan = false;
                        render_settings.use_optix = true;
                        render_settings.use_vulkan = false;
                        attachActiveBackendStatusCallback();
                        (void)syncActiveRenderBackendScene(true);
                        g_backend_switch_cooldown_frames = 3;
                        g_anim_backend_needs_full_rebuild.store(true);
                        render_settings.backend_changed = false;
                        ui_ctx.render_settings.backend_changed = false;
                        g_deferred_render_backend_prepare_pending.store(false, std::memory_order_release);
                        g_deferred_render_backend_prepare_delay_frames = 0;
                    } else {
                        SCENE_LOG_ERROR("[OptiX] Cached backend resume failed.");
                        render_settings.use_optix = false;
                        ui_ctx.render_settings.use_optix = false;
                    }
                } else if (!g_optix_async_in_progress.load(std::memory_order_acquire)) {
                    g_optix_async_cache_likely_warm = isOptixDiskCacheLikelyWarm();
                    g_optix_async_in_progress.store(true, std::memory_order_release);
                    g_optix_async_start_time = std::chrono::steady_clock::now();
                    g_optix_async_future = std::async(std::launch::async, &buildOptixBackendWorker);
                    SCENE_LOG_INFO("[OptiX async] worker launched; current backend keeps rendering.");
                }
                if (!g_suspended_optix_backend &&
                    g_optix_async_in_progress.load(std::memory_order_acquire)) {
                    ui.addViewportMessage(
                        optixAsyncHudMessage(),
                        optixAsyncHudDuration(true), ImVec4(1.0f, 0.85f, 0.3f, 1.0f));
                    render_settings.backend_changed = false;
                    ui_ctx.render_settings.backend_changed = false;
                    g_deferred_render_backend_prepare_pending.store(false, std::memory_order_release);
                    g_deferred_render_backend_prepare_delay_frames = 0;
                }
                asyncOptixHandled = true;
            }

            if (!asyncOptixHandled) {

            bool success = true;

            // If an async OptiX rebuild is still running, wait for it before backend teardown.
            if (g_optix_rebuilding && g_optix_future.valid()) {
                try {
                    g_optix_future.get();
                } catch (const std::exception& e) {
                    SCENE_LOG_WARN(std::string("OptiX async rebuild join failed during backend switch: ") + e.what());
                } catch (...) {
                    SCENE_LOG_WARN("OptiX async rebuild join failed during backend switch (unknown exception).");
                }
                g_optix_rebuilding = false;
                g_optix_rebuild_in_progress.store(false, std::memory_order_release);
            }

            if (!g_vulkan_device_lost) {
            // Detach renderer from current backend first to avoid renderer using a destroyed backend
            ray_renderer.setBackend(nullptr);
            ui_ctx.backend_ptr = nullptr;
            ui_ctx.optix_gpu_ptr = nullptr;

            // Never switch backend while a render/animation pass is still active.
            // The previous timeout-based behavior could tear down GPU objects while
            // animation thread was still touching backend resources (race/crash).
            if (rendering_in_progress.load()) {
                ui.addViewportMessage("Backend degisimi render/animasyon bitince uygulanacak.", 3.0f, ImVec4(1.0f, 0.85f, 0.3f, 1.0f));
                SDL_Delay(1);
                continue;
            }

            // Now safe to destroy existing backend
            RTPERF_FRAME_SCOPE("backend.switch_setup");
            shutdownAndResetBackendSafe(g_vulkan_pressure_recreate_forced
                                            ? "memory_pressure_recreate" : "backend_switch");
            g_vulkan_pressure_recreate_forced = false;

            if (render_settings.use_vulkan) {
                if (g_hasCUDA) {
                    cudaDeviceSynchronize();
                    cudaGetLastError();
                }
                success = initializeVulkanIfAvailable();
                if (!success) {
                    // After OptiX shutdown, WDDM/driver residency updates may lag briefly.
                    // Retry once after a short settle delay before CPU fallback.
                    if (g_hasCUDA) {
                        cudaDeviceSynchronize();
                        cudaGetLastError();
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(350));
                    success = initializeVulkanIfAvailable();
                }
                if (!success) {
                    SCENE_LOG_ERROR("Fallback to CPU. Vulkan failed.");
                    render_settings.use_vulkan = false;
                    ui_ctx.render_settings.use_vulkan = false;
                    ui.addViewportMessage("Vulkan not available on this machine. Switched to CPU rendering.", 7.0f, ImVec4(1.0f, 0.5f, 0.2f, 1.0f));
                    // Keep capability flag intact so user can retry Vulkan later
                    // without restarting the application.
                }
            } else if (render_settings.use_optix) {
                // Async OptiX path is handled by the early-skip block above this big
                // if/else chain; if we somehow reach here it's a logic error — fall
                // through with success=true so we don't accidentally drop into CPU.
                SCENE_LOG_WARN("[OptiX] Sync init path reached unexpectedly; async should have handled the switch.");
                success = true;
            }

            } // A lost device goes directly to autosave/teardown/backoff below.

            // If Vulkan reported a runtime device loss, ensure the user sees a HUD message
            // and force a CPU fallback immediately.
            if (g_vulkan_device_lost) {
                VulkanRecoveryPolicy::resetAttempts();
                try {
                    SCENE_LOG_ERROR(std::string("Vulkan device lost detected: ") + g_vulkan_device_lost_msg);
                } catch (...) {}
                // ★★★★★ ONCE KAYDET, SONRA YIK. Cihaz kaybi kullanicinin isini
                //   kaybettigi an degil, kaybedebilecegi andir: sahne verisi
                //   CPU'da saglam duruyor ve `saveProject` GPU'ya HIC dokunmuyor
                //   (dogrulandi). Yikimdan sonraya birakmak, yikim sirasinda bir
                //   cokme olursa isi tamamen kaybetmek demekti.
                const bool autosaved = raytrophi::autosave::writeNow(
                    scene, render_settings, ray_renderer, "vulkan_device_lost");
                ui.addViewportMessage(
                    autosaved
                        ? "Vulkan device lost — session autosaved, switched to CPU rendering."
                        : "Vulkan device lost — AUTOSAVE FAILED, switched to CPU rendering.",
                    8.0f,
                    autosaved ? ImVec4(1.0f, 0.4f, 0.2f, 1.0f) : ImVec4(1.0f, 0.2f, 0.2f, 1.0f));
                // ★★★ Kaybedilen cihaz DEDIKE VIEWPORT backend'ine ait olabilir:
                //   Solid/Matcap/MaterialPreview kendi VulkanBackendAdapter'i ve
                //   KENDI VkDevice'i uzerinde kosuyor. Yalnizca render backend'ini
                //   yikmak, viewport backend'ini olu bir cihazla ayakta birakiyordu
                //   -- her karede kare edinimi basarisiz oluyor, hicbir kurtarma
                //   onu hedeflemiyordu. waitForCompletion CAGRILMAZ: olu bir cihazda
                //   idle beklemenin anlami yok.
                if (g_viewport_backend) {
                    try { g_viewport_backend->shutdown(); } catch (...) {}
                    g_viewport_backend.reset();
                }
                // ★★★★ RENDER backend'i de kaybedilmis olabilir. Eskiden yalnizca
                //   viewport yikiliyordu; Vulkan RT ayni surucu sifirlamasindan
                //   gecmis bir VkDevice uzerinde AYAKTA kaliyor ve kullanici
                //   "RT'ye donunce de calismiyor" diyordu -- cunku donulen sey
                //   olu backend'in ta kendisiydi.
                if (dynamic_cast<Backend::VulkanBackendAdapter*>(g_backend.get())) {
                    shutdownAndResetBackendSafe("vulkan_device_lost");
                }
                // ★★★★★ AYNI ITERASYONDA YENIDEN KURMA. Bu blogun asagisinda
                //   kosulsuz bir initializeViewportBackendIfAvailable() var ve
                //   arada continue/return YOK: surucu daha sifirlanirken yeni
                //   bir VkDevice aciliyordu. Kurulum "basarili" donup zehirli
                //   bir backend saklarsa, o fonksiyon bundan sonra
                //   `if (g_viewport_backend) return true` ile kisa devre yapar
                //   ve hicbir manuel mod gecisi onu bir daha kurmaz.
                {
                    const long long nowMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now().time_since_epoch()).count();
                    g_viewport_device_lost_count.fetch_add(1, std::memory_order_acq_rel);
                    const int streak =
                        g_viewport_recovery_consecutive_losses.fetch_add(1, std::memory_order_acq_rel) + 1;

                    // ★★★★★ TDR'yi raster'in KENDISI uretiyorsa, yeniden kurmak
                    //   onu yeniden uretir. Zaman kapisi bunu yavaslatir ama
                    //   durdurmaz, yani sonsuz bir TDR dongusu olur -- ve her
                    //   tur surucuyu bir kez daha sifirlar. Bu yuzden butce var.
                    if (streak >= kViewportRecoveryMaxStreak) {
                        g_viewport_recovery_given_up.store(true, std::memory_order_release);
                        g_viewport_rebuild_pending_after_loss.store(false, std::memory_order_release);
                        g_viewport_rebuild_not_before_ms.store(0, std::memory_order_release);
                        ui.addViewportMessage(
                            "Vulkan viewport lost repeatedly - automatic recovery stopped. "
                            "Switch viewport mode manually to try again.",
                            12.0f, ImVec4(1.0f, 0.35f, 0.25f, 1.0f));
                        SCENE_LOG_ERROR(
                            "[Viewport] Device lost " + std::to_string(streak) +
                            " times in a row; automatic recovery GIVEN UP. Rebuilding would "
                            "most likely reset the driver again. Re-arm with a manual viewport "
                            "mode switch or viewport.retry_device_recovery.");
                    } else {
                        // Ustel geri cekilme: 2.5s, 5s, 10s.
                        const long long backoff = 2500LL * (1LL << (streak - 1));
                        g_viewport_rebuild_not_before_ms.store(nowMs + backoff, std::memory_order_release);
                        g_viewport_rebuild_pending_after_loss.store(true, std::memory_order_release);
                    }
                }
                render_settings.use_vulkan = false;
                ui_ctx.render_settings.use_vulkan = false;
                success = false;
                render_settings.use_optix = false;
                ui_ctx.render_settings.use_optix = false;
                // clear the flag so we don't spam messages
                g_vulkan_device_lost = false;
                g_vulkan_device_lost_msg.clear();
            }

            if (!success && (!render_settings.use_optix && !render_settings.use_vulkan)) {
                // Now falling back to CPU
                extern bool g_cpu_sync_pending;
                g_cpu_sync_pending = true;
                ui_ctx.render_settings.use_optix = false;
                ui_ctx.render_settings.use_vulkan = false;
            }

            // Also handle explicit GPU -> CPU switch (successful path with no backend requested).
            // Without this, CPU may render with stale geometry/BVH after leaving GPU mode.
            if (!render_settings.use_optix && !render_settings.use_vulkan && !g_backend) {
                extern bool g_cpu_sync_pending;
                g_cpu_sync_pending = true;
                g_bvh_rebuild_pending = true;
                start_render = true;
            }

            if (g_backend) {
                // Reattach renderer to the new backend
                ray_renderer.setBackend(g_backend.get());
                ui_ctx.backend_ptr = g_backend.get();
                if (auto* optixBackend = dynamic_cast<Backend::OptixBackend*>(g_backend.get())) {
                    ui_ctx.optix_gpu_ptr = optixBackend->getOptixWrapper();
                } else {
                    ui_ctx.optix_gpu_ptr = nullptr;
                }
                attachActiveBackendStatusCallback();
                (void)syncActiveRenderBackendScene(true); // New backend — full sync required
            }

            if (g_hasVulkan && viewportRebuildGateOpen()) {
                (void)initializeViewportBackendIfAvailable();
            }
            if (g_viewport_backend) {
                auto wdViewport = ray_renderer.world.getGPUData();
                if (auto* vkViewport = dynamic_cast<Backend::VulkanBackendAdapter*>(g_viewport_backend.get())) {
                    syncVulkanWorldToBackend(vkViewport, wdViewport);
                } else {
                    g_viewport_backend->setWorldData(&wdViewport);
                }
                g_viewport_backend->setLights(scene.lights);
                if (scene.camera) {
                    g_viewport_backend->syncCamera(*scene.camera);
                }
                if (ui.viewport_settings.shading_mode != 2 &&
                    !g_viewport_backend->hasValidRasterCache(
                        g_scene_geometry_generation.load(std::memory_order_acquire))) {
                    g_viewport_raster_rebuild_pending = true;
                }
                applyPendingDeleteVisibilityToBackend(scene, g_viewport_backend.get());
            }

            // Let backend/device settle for a few frames before animation-driven GPU updates
            // (dispatchSkinning/updateSceneGeometry) to avoid switch-edge races.
            g_backend_switch_cooldown_frames = 3;

            ui_ctx.render_settings.use_optix = render_settings.use_optix;
            ui_ctx.render_settings.use_vulkan = render_settings.use_vulkan;
            render_settings.backend_changed = false;
            ui_ctx.render_settings.backend_changed = false;
            g_deferred_render_backend_prepare_pending.store(false, std::memory_order_release);
            g_deferred_render_backend_prepare_delay_frames = 0;

            // [ANIM-SWAP FIX] Backend was just torn down and rebuilt. Next animation
            // start must do a full RT rebuild — the granular sync above with
            // forceFullSync=true at line 2211 already covered current viewport
            // needs, but an animation triggered immediately after swap can still
            // race with the cooldown window. Mark explicitly so the animation
            // start path doesn't trust stale granular dirty flags.
            g_anim_backend_needs_full_rebuild.store(true);

            } // end of if (!asyncOptixHandled)
            }
        }

        // ─────────────────────────────────────────────────────────────────────────
        // Async OptiX init poll. Runs every frame regardless of backend_changed.
        // When the worker thread finishes building the new OptixBackend, we install
        // it here on the main thread (tear down current backend + assign new).
        // ─────────────────────────────────────────────────────────────────────────
        if (g_optix_async_in_progress.load(std::memory_order_acquire)) {
            const bool stillWantsOptix = render_settings.use_optix;
            const float hudDuration = optixAsyncHudDuration(stillWantsOptix);
            ui.addViewportMessage(
                optixAsyncHudMessage(),
                hudDuration, ImVec4(1.0f, 0.85f, 0.3f, 1.0f));

            // Step 1: drain the worker future once it's ready, stash result.
            if (g_optix_async_future.valid() &&
                g_optix_async_future.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
                try {
                    g_optix_async_built_pending = g_optix_async_future.get();
                } catch (const std::exception& e) {
                    SCENE_LOG_ERROR(std::string("[OptiX async] future.get() threw: ") + e.what());
                    g_optix_async_built_pending.reset();
                } catch (...) {
                    SCENE_LOG_ERROR("[OptiX async] future.get() threw unknown exception.");
                    g_optix_async_built_pending.reset();
                }
            }

            // Step 2: install (or discard) once the worker has been drained AND no
            // other render pass is using GPU resources. Otherwise wait next frame.
            const bool drainedFuture = !g_optix_async_future.valid();

            if (drainedFuture && !rendering_in_progress.load()) {
                const float elapsed = std::chrono::duration<float>(
                    std::chrono::steady_clock::now() - g_optix_async_start_time).count();

                // Expire the "compiling" HUD line on next render regardless of branch.
                ui.addViewportMessage(
                    optixAsyncHudMessage(),
                    0.05f, ImVec4(1.0f, 0.85f, 0.3f, 1.0f));

                if (!stillWantsOptix) {
                    g_optix_async_built_pending.reset();
                    SCENE_LOG_INFO("[OptiX async] result discarded (user switched away during compile).");
                    ui.addViewportMessage(
                        "OptiX compile cancelled (user switched backend).",
                        5.0f, ImVec4(0.6f, 0.85f, 1.0f, 1.0f));
                } else if (g_optix_async_built_pending && installPrebuiltOptixBackend(std::move(g_optix_async_built_pending))) {
                    SCENE_LOG_INFO("[OptiX async] swap complete (" + std::to_string(elapsed) + "s).");
                    ui.addViewportMessage(
                        "OptiX ready (" + std::to_string((int)std::round(elapsed)) + "s).",
                        5.0f, ImVec4(0.45f, 0.95f, 0.45f, 1.0f));
                    ui_ctx.render_settings.use_optix = true;
                    ui_ctx.render_settings.use_vulkan = false;
                    render_settings.use_optix = true;
                    render_settings.use_vulkan = false;
                    attachActiveBackendStatusCallback();
                    (void)syncActiveRenderBackendScene(true);
                    g_backend_switch_cooldown_frames = 3;
                    g_anim_backend_needs_full_rebuild.store(true);
                } else {
                    SCENE_LOG_ERROR("[OptiX async] build failed; staying on previous backend.");
                    ui.addViewportMessage(
                        "OptiX init failed — staying on previous backend.",
                        7.0f, ImVec4(1.0f, 0.5f, 0.2f, 1.0f));
                    render_settings.use_optix = false;
                    ui_ctx.render_settings.use_optix = false;
                }
                g_optix_async_built_pending.reset();
                g_optix_async_in_progress.store(false, std::memory_order_release);
            }
        }

        rtpost::tick(ui_ctx);
        bool did_render_this_frame = false;
        bool post_processing_happened = false;
        // =========================================================================
        // POWER MANAGEMENT - Prevent sleep during render but allow screen off
        // =========================================================================
        static bool last_sleep_state = false;
        bool busy_rendering = rendering_in_progress.load() || (ui_ctx.render_settings.is_rendering_active && ui_ctx.render_settings.is_final_render_mode);
        if (busy_rendering != last_sleep_state) {
            if (busy_rendering) {
                SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED);
            } else {
                SetThreadExecutionState(ES_CONTINUOUS);
            }
            last_sleep_state = busy_rendering;
        }

        // =========================================================================
        // INPUT & EVENT HANDLING (CRITICAL: MUST BE AT TOP FOR RESPONSIVENESS)
        // =========================================================================
        // ANIMATION RENDER LOCK: Block camera/viewport input during animation render
        bool input_locked = ui_ctx.render_settings.animation_render_locked || 
                           (rendering_in_progress && ui_ctx.is_animation_mode);

        // [FIX] Master guard: Skip ALL GPU backend calls when animation thread
        // is actively using the Vulkan/OptiX backend.  VulkanBackendAdapter
        // methods acquire m_mutex — if the main thread calls any of them while
        // renderProgressiveImpl holds the mutex, the main thread blocks for the
        // entire GPU trace duration, freezing the UI.
        // !g_seq_save_active: a viewport-driven sequence save keeps both flags set
        // for the UI, but it RENDERS through the live backend, so it must NOT skip it.
        const bool skip_backend_for_anim =
            rendering_in_progress.load() && ui_ctx.is_animation_mode && !g_seq_save_active;

        bool window_focus_gained_event = false;
        {
        RTPERF_FRAME_SCOPE("loop.events");
        AppRuntime::EventInfo event_info;
        while (frame_cycle.pollEvent(e, event_info)) {
            // Studio shell: quit goes through the save prompt.
            if (event_info.quit_requested) ui.tryExit();
            if (event_info.focus_gained) {
                window_focus_gained_event = true;
            }
            const bool python_console_captures_input =
                rtpython::wantsInputCapture() || rtapi::renderOutputPending();
            if (!ui.scene_loading.load() &&
                Game::routeStudioPlaytestInput(e, input_locked || python_console_captures_input ||
                    ((e.type == SDL_KEYDOWN || e.type == SDL_KEYUP)
                        ? ImGui::GetIO().WantCaptureKeyboard : ImGui::GetIO().WantCaptureMouse))) {
                continue;
            }

            if (e.type == SDL_KEYDOWN) {
                // ===================================================================
                // ANIMATION RENDER SHORTCUTS - Always active, even during render!
                // ===================================================================
                if (rendering_in_progress && ui_ctx.is_animation_mode) {
                    if (e.key.keysym.sym == SDLK_ESCAPE) {
                        rendering_stopped_cpu = true;
                        rendering_stopped_gpu = true;
                        SCENE_LOG_WARN("Animation render stopped by ESC key.");
                        ui.addViewportMessage("Render Stopped (ESC)", 3.0f, ImVec4(1.0f, 0.4f, 0.4f, 1.0f));
                    }
                    if (e.key.keysym.sym == SDLK_p || e.key.keysym.sym == SDLK_SPACE) {
                        rendering_paused = !rendering_paused.load();
                        if (rendering_paused.load()) {
                             SCENE_LOG_INFO("Animation render PAUSED (press P or Space to resume)");
                             ui.addViewportMessage("PAUSED (P to resume)", 0.0f, ImVec4(1.0f, 0.8f, 0.2f, 1.0f));
                        } else {
                             SCENE_LOG_INFO("Animation render RESUMED");
                             ui.addViewportMessage("Resumed", 2.0f, ImVec4(0.4f, 1.0f, 0.4f, 1.0f));
                        }
                    }
                }
                
                if (!python_console_captures_input &&
                    e.key.keysym.sym == SDLK_s && (e.key.keysym.mod & KMOD_CTRL)) {
                     ui_ctx.render_settings.save_image_requested = true;
                }
                
                if (e.key.keysym.sym == SDLK_DELETE) {
                    // Gate on WantTextInput (typing) not WantCaptureKeyboard (any focused
                    // panel) so shortcuts work whenever the app is focused, only blocked
                    // while editing a text field. SDL already delivers keys to the focused
                    // window only, so "app focused" is implicit.
                    // EXCEPTION: while the Geometry Graph node editor is focused, Delete is
                    // claimed by NodeEditorUIV2 for node/link deletion (see scene_ui.cpp's
                    // handleEditorShortcuts for the matching guard on the other Delete listener).
                    if (!python_console_captures_input && !UvEditorUI::capturesShortcuts() &&
                        !ImGui::GetIO().WantTextInput &&
                        !ui.terrain_graph_focused && !ui.geometry_graph_focused && !ui.material_graph_focused &&
                        !ui.anim_graph_focused && !ui.node_editor_focused &&
                        !ui.timeline.panel_focused) {
                        ui.triggerDelete(ui_ctx);
                    }
                }

                if (e.key.keysym.sym == SDLK_h) {
                    if (!python_console_captures_input && !UvEditorUI::capturesShortcuts() &&
                        !ImGui::GetIO().WantTextInput) {
                        for (auto& obj : scene.world.objects) {
                            if (!obj) continue;

                            bool visible = true;
                            if (auto tri = std::dynamic_pointer_cast<Triangle>(obj)) {
                                visible = !scene.isEditorPendingDeleteObjectName(tri->getNodeName());
                            } else if (auto inst = std::dynamic_pointer_cast<HittableInstance>(obj)) {
                                visible = !scene.isEditorPendingDeleteObjectName(inst->node_name);
                            }

                            obj->visible = visible;
                        }
                        for (auto& light : scene.lights) light->visible = true;
                        for (auto& vdb : scene.vdb_volumes) vdb->visible = true;
                        for (auto& gas : scene.gas_volumes) gas->visible = true;
                        if (g_hasOptix) {
                        if (g_backend) {
                            g_backend->showAllInstances();
                            applyPendingDeleteVisibilityToBackend(scene, g_backend.get());
                            g_backend->setLights(scene.lights);
                        }
                        }
                        if (g_viewport_backend) {
                            applyPendingDeleteVisibilityToBackend(scene, g_viewport_backend.get());
                            g_viewport_backend->resetAccumulation();
                        }
                        ray_renderer.resetCPUAccumulation();
                        SCENE_LOG_INFO("All objects and lights are now visible.");
                        ui.addViewportMessage("All objects visible", 2.0f, ImVec4(0.4f, 1.0f, 0.6f, 1.0f));
                    }
                }

                // ===================================================================
                // NUMPAD VIEW SHORTCUTS (Blender standard) - viewport nav only
                // ===================================================================
                if (!python_console_captures_input && !UvEditorUI::capturesShortcuts() &&
                    !ImGui::GetIO().WantTextInput && scene.camera) {
                    const bool ctrl = (e.key.keysym.mod & KMOD_CTRL) != 0;
                    Camera& cam = *scene.camera;

                    // Sync camera to the interactive viewport backend immediately.
                    // g_camera_dirty alone races with other consumers (see scene_ui_viewport.cpp).
                    auto refreshNumpadView = [&]() {
                        g_camera_dirty = true;
                        start_render   = true;
                        if (auto* vb = getRasterViewportBackend()) {
                            vb->syncCamera(cam);
                            vb->resetAccumulation();
                        }
                        ray_renderer.resetCPUAccumulation();
                        ProjectManager::getInstance().markModified();
                    };

                    // Snap to a standard axis-aligned view (orthographic).
                    // ★ Snaps around the NAVIGATION pivot, not around `lookat`:
                    //   with a selection lock the standard views must re-centre
                    //   on the locked object, which is the whole point of the lock.
                    auto snap_view = [&](Camera::StandardView sv, const char* label) {
                        rtapi::refreshPivotFromSelection();
                        cam.setStandardView(sv, cam.effectivePivot(), cam.navDistance(), true);
                        refreshNumpadView();
                        ui.addViewportMessage(label, 1.2f, ImVec4(0.6f, 0.8f, 1.0f, 1.0f));
                    };

                    // Orbit around the navigation pivot (world-Y yaw, cam.u pitch, degrees).
                    // ★ The Rodrigues body moved into Camera::orbitAroundPivot so the
                    //   numpad, the ViewCube, the mouse and camera.orbit are ONE code
                    //   path. Two orbit implementations is how the ViewCube and the
                    //   numpad drifted apart before.
                    auto orbit_cam = [&](float dyaw_deg, float dpitch_deg) {
                        rtapi::refreshPivotFromSelection();
                        cam.orbitAroundPivot(dyaw_deg, dpitch_deg);
                        refreshNumpadView();
                    };

                    // Blender-style Frame Selected (Numpad .).
                    // ★★★ The body moved to rtapi::frameSelected so the keyboard and
                    //   `camera.frame_selected` are the SAME code. It also arms the
                    //   selection pivot lock, which is what stops the next
                    //   middle-click from silently re-anchoring the view somewhere
                    //   else -- the failure that made framing feel like it "didn't
                    //   stick".
                    auto frame_selected = [&]() {
                        rtapi::Result r = rtapi::frameSelected(true);
                        if (!r.ok) {
                            ui.addViewportMessage("Nothing selected", 1.2f,
                                ImVec4(1.0f, 0.65f, 0.35f, 1.0f));
                            return;
                        }
                        current_nav_depth = cam.navDistance();
                        refreshNumpadView();
                        // ★ Refocusing is a SEPARATE act from framing: AF re-reads the
                        //   centre of the newly framed view and writes focus_dist. It
                        //   is a no-op unless the user chose AF-C, which is the point
                        //   -- framing no longer drags the focal plane with it.
                        ui.updateAutofocus(ui_ctx);
                        ui.addViewportMessage("Frame Selected", 1.2f,
                            ImVec4(0.6f, 0.8f, 1.0f, 1.0f));
                    };

                    switch (e.key.keysym.scancode) {
                        case SDL_SCANCODE_KP_1:
                            snap_view(ctrl ? Camera::StandardView::Back  : Camera::StandardView::Front,
                                      ctrl ? "Back"  : "Front"); break;
                        case SDL_SCANCODE_KP_3:
                            snap_view(ctrl ? Camera::StandardView::Left  : Camera::StandardView::Right,
                                      ctrl ? "Left"  : "Right"); break;
                        case SDL_SCANCODE_KP_7:
                            snap_view(ctrl ? Camera::StandardView::Bottom : Camera::StandardView::Top,
                                      ctrl ? "Bottom" : "Top"); break;
                        case SDL_SCANCODE_KP_5: {
                            if (cam.orthographic) {
                                Vec3 pivot = cam.lookat;
                                float dist = (cam.lookfrom - pivot).length();
                                if (dist < 1e-3f) dist = 10.0f;
                                cam.setStandardView(Camera::StandardView::Perspective, pivot, dist, false);
                                ui.addViewportMessage("Perspective", 1.2f, ImVec4(0.6f, 0.8f, 1.0f, 1.0f));
                            } else {
                                Vec3 pivot = cam.lookat;
                                float dist = (cam.lookfrom - pivot).length();
                                if (dist < 1e-3f) dist = 10.0f;
                                const float theta = (cam.vfov > 1.0f ? cam.vfov : 45.0f) * 3.14159265f / 180.0f;
                                cam.ortho_height = 2.0f * dist * std::tan(theta * 0.5f);
                                cam.orthographic = true;
                                cam.update_camera_vectors();
                                cam.markDirty();
                                ui.addViewportMessage("Orthographic", 1.2f, ImVec4(0.6f, 0.8f, 1.0f, 1.0f));
                            }
                            refreshNumpadView();
                            break;
                        }
                        case SDL_SCANCODE_KP_4: orbit_cam( 15.0f,  0.0f); break; // orbit left
                        case SDL_SCANCODE_KP_6: orbit_cam(-15.0f,  0.0f); break; // orbit right
                        case SDL_SCANCODE_KP_8: orbit_cam( 0.0f,  15.0f); break; // orbit up
                        case SDL_SCANCODE_KP_2: orbit_cam( 0.0f, -15.0f); break; // orbit down
                        case SDL_SCANCODE_KP_PERIOD:
                        case SDL_SCANCODE_KP_DECIMAL:
                            frame_selected();
                            break;
                        default: break;
                    }
                }
            }

            if (e.type == SDL_MOUSEBUTTONDOWN && e.button.button == SDL_BUTTON_MIDDLE &&
                !input_locked && !python_console_captures_input) {
                dragging = true;
                last_mouse_x = e.button.x;
                last_mouse_y = e.button.y;

                // --- Navigation Distance Calibration ---
                // We raycast on middle-click to determine what the user is interacting with.
                // This updates the focal depth used for distance-correct panning.
                if (scene.initialized && scene.camera && scene.bvh &&
                    (!ImGui::GetIO().WantCaptureMouse || (ImGuizmo::IsOver() && !ImGuizmo::IsUsing()))) {
                    int win_w, win_h;
                    SDL_GetWindowSize(window, &win_w, &win_h);
                    
                    // Convert screen pixels to NDC-like coordinates [0, 1] for get_ray
                    float u = (float)e.button.x / (float)win_w;
                    float v = (float)(win_h - e.button.y) / (float)win_h;
                    
                    // ★★★★★ get_viewport_ray, NOT get_ray. `get_ray` is the RENDER
                    //   ray: it applies lens distortion and SAMPLES THE APERTURE
                    //   DISK AT RANDOM. With depth of field on, every middle-click
                    //   fired from a randomly offset origin and hit a different
                    //   surface, so the navigation anchor jumped somewhere
                    //   unrelated -- intermittently, which is why it read as "the
                    //   camera is being weird" rather than as a bug.
                    //   ★★ Every other picker in the repo already uses the
                    //   deterministic ray (scene_ui.cpp x2, scene_ui_selection.cpp,
                    //   RtApi.cpp), and scene_ui_selection.cpp:746 spells out the
                    //   hazard. The navigation raycast simply never inherited it.
                    Ray r = scene.camera->get_viewport_ray(u, v);
                    HitRecord rec;

                    // FIX: Always sync current yaw/pitch from camera direction to prevent "one-time snap" 
                    // if the camera was moved by presets or other logic since last drag.
                    Vec3 dir = (scene.camera->lookat - scene.camera->lookfrom).normalize();
                    pitch = asinf(std::clamp(dir.y, -0.999f, 0.999f)) * 180.0f / 3.1415926535f;
                    // Derive yaw from the camera RIGHT vector (cam.u), NOT from dir.
                    // atan2(dir.z,dir.x) is undefined when looking straight up/down, so
                    // the old code preserved the stale yaw there — but that stale yaw did
                    // not match a Top/Bottom view's actual roll (up=(0,0,-1)), so the very
                    // first rotation snapped the view ~90°. cam.u stays well-defined at the
                    // pole and encodes the true azimuth: u = (-sin yaw, 0, cos yaw), hence
                    // yaw = atan2(u.z, u.x) - 90°. This matches the old dir-based value away
                    // from the pole, so non-pole behaviour is unchanged.
                    yaw = atan2f(scene.camera->u.z, scene.camera->u.x) * 180.0f / 3.1415926535f - 90.0f;

                    // ★★ A gesture starts here, so re-derive the locked pivot. In
                    //   selection mode the anchor is a DERIVED value recomputed per
                    //   gesture, never stored state — that is what makes it
                    //   impossible for it to go stale (see RtApiCameraNav.cpp).
                    rtapi::refreshPivotFromSelection();
                    const bool pivot_locked = scene.camera->pivot_valid;

                    if (scene.bvh->hit(r, 0.001f, 10000.0f, rec)) {
                        const float hit_dist = std::max(rec.t, 0.05f);

                        // ★★★★★ AUTOFOCUS AND NAVIGATION SPLIT HERE (2026-09-23).
                        //   This block used to write `focus_dist` AND `lookat` from
                        //   one raycast, under one `focus_mode` gate. That welded the
                        //   lens focal plane to the orbit radius: clicking on
                        //   something close pulled the navigation anchor onto it, and
                        //   from then on pan and dolly — both proportional to that
                        //   radius — crawled. The gate belongs to the LENS only.
                        if (ui.viewport_settings.focus_mode != 0) {
                            scene.camera->focus_dist = hit_dist;
                            scene.camera->update_camera_vectors();
                            g_camera_dirty = true;
                        }

                        if (pivot_locked) {
                            // Locked: the anchor is the object, so pan speed is the
                            // framing distance and stays put no matter what the
                            // cursor happens to be over. This is the property that
                            // makes panning predictable.
                            current_nav_depth = scene.camera->navDistance();
                        } else {
                            // Free: screen-correct panning anchors on whatever is
                            // under the cursor, using the TRUE (uncapped) hit
                            // distance so a far camera pans briskly. The anchor is
                            // placed along the VIEW direction, not along the cursor
                            // ray, or the next dolly would rotate the view.
                            current_nav_depth = hit_dist;
                            scene.camera->lookat = scene.camera->lookfrom + dir * hit_dist;
                            scene.camera->update_camera_vectors();
                            g_camera_dirty = true;
                        }
                    } else {
                        // Background: there is nothing to anchor on, so fall back to
                        // the navigation radius. ★ It is no longer max(focus_dist, …):
                        // the focal plane has no business setting pan speed, and
                        // navDistance() already reports a sane default when the
                        // anchor has collapsed onto the camera.
                        current_nav_depth = scene.camera->navDistance();
                    }
                }
            }
            if (e.type == SDL_MOUSEBUTTONDOWN && e.button.button == SDL_BUTTON_LEFT &&
                !input_locked && !python_console_captures_input) {
                if (!ImGui::GetIO().WantCaptureMouse) {
                    int win_w, win_h;
                    SDL_GetWindowSize(window, &win_w, &win_h);
                    rayhit = true;
                    mx = e.button.x;
                    my = win_h - e.button.y; 
                    u = (mx + 0.5f) / (float)win_w;
                    v = (my + 0.5f) / (float)win_h;
                }
            }
            if (e.type == SDL_MOUSEBUTTONUP && e.button.button == SDL_BUTTON_MIDDLE) {
                dragging = false;
                if (mouse_control_enabled && !input_locked)
                    start_render = true;
            }

            if (e.type == SDL_MOUSEMOTION && dragging && scene.camera && mouse_control_enabled &&
                !input_locked && !python_console_captures_input) {
                if (!ImGui::GetIO().WantCaptureMouse || (ImGuizmo::IsOver() && !ImGuizmo::IsUsing())) {
                    int dx = e.motion.x - last_mouse_x;
                    int dy = e.motion.y - last_mouse_y;
                    const Uint8* state = SDL_GetKeyboardState(NULL);
                    bool is_shift_pressed = state[SDL_SCANCODE_LSHIFT] || state[SDL_SCANCODE_RSHIFT];

                    if (is_shift_pressed) {
                        // Screen-space-correct panning: the world point under the cursor stays
                        // glued to the cursor at any distance. The old code log-compressed
                        // distances >100 and capped the depth at 500, so panning far from the
                        // scene crawled. pan-per-pixel = (visible world height at the focal
                        // depth) / window_height, applied equally to both axes.
                        int pan_w = 0, pan_h = 0;
                        SDL_GetWindowSize(window, &pan_w, &pan_h);
                        if (pan_h < 1) pan_h = 1;

                        float pan_per_pixel;
                        if (scene.camera->orthographic) {
                            pan_per_pixel = scene.camera->ortho_height / (float)pan_h;
                        } else {
                            const float vfov_rad = scene.camera->vfov * 3.14159265f / 180.0f;
                            pan_per_pixel = (2.0f * tanf(vfov_rad * 0.5f) * current_nav_depth) / (float)pan_h;
                        }
                        // Keep the established 2.4x screen-tracking gain, but decouple
                        // world-space pan from angular look sensitivity. Large-scene
                        // navigation and the user's pan fine-tune compose explicitly.
                        const float pan_scale = render_settings.navigation_scale * render_settings.pan_sensitivity;
                        pan_per_pixel *= 2.4f * pan_scale;

                        // Clamp per-event pixel deltas so a framerate hitch can't fling the camera.
                        int safe_dx = std::clamp(dx, -50, 50);
                        int safe_dy = std::clamp(dy, -50, 50);

                        Vec3 offset = scene.camera->u * -(float)safe_dx * pan_per_pixel
                                    + scene.camera->v *  (float)safe_dy * pan_per_pixel;
                        // ★ panWorld carries the pivot along, so the lock survives the
                        //   pan and the navigation radius cannot drift mid-drag (a
                        //   drifting radius makes pan speed change under the hand).
                        scene.camera->panWorld(offset);
                    }
                    else {
                        bool is_ctrl_pressed = state[SDL_SCANCODE_LCTRL] || state[SDL_SCANCODE_RCTRL];
                        if (is_ctrl_pressed) {
                            const float zoom_scale = render_settings.navigation_scale * render_settings.zoom_sensitivity;
                            const float exponent = std::clamp((float)dy * 0.005f * zoom_scale, -4.0f, 4.0f);
                            // ★ Dollies toward the PIVOT and no longer writes focus_dist.
                            //   Zooming used to drag the depth-of-field plane with it,
                            //   which is why a careful focus pull never survived a
                            //   navigation nudge.
                            scene.camera->dollyToPivot(exponent);
                        }
                        else if (scene.camera->pivot_valid) {
                            // ★★★ LOCKED: rotation ORBITS the object instead of turning
                            //   the camera in place. Turning in place is what made
                            //   Frame Selected feel like it did nothing — the object
                            //   was centred, and the first drag swung it off screen.
                            float rot_speed = 0.1f + (render_settings.mouse_sensitivity * 0.05f);
                            scene.camera->orbitAroundPivot(-dx * rot_speed, dy * rot_speed);
                            // Keep the fly-look angles in step, so releasing the lock
                            // does not snap the view on the next free rotation.
                            Vec3 d2 = (scene.camera->lookat - scene.camera->lookfrom).normalize();
                            pitch = asinf(std::clamp(d2.y, -0.999f, 0.999f)) * 180.0f / 3.1415926535f;
                            yaw = atan2f(scene.camera->u.z, scene.camera->u.x) * 180.0f / 3.1415926535f - 90.0f;
                        }
                        else {
                            // Rotation: Pan/Zoom can be fast, but rotation speed is strictly dampened
                            // so that high sensitivity doesn't lead to uncontrollable spinning.
                            float rot_speed = 0.1f + (render_settings.mouse_sensitivity * 0.05f);
                            yaw += dx * rot_speed;
                            pitch -= dy * rot_speed;
                            pitch = std::clamp(pitch, -89.9f, 89.9f);
                            float rad_yaw = yaw * 3.14159265f / 180.0f;
                            float rad_pitch = pitch * 3.14159265f / 180.0f;
                            Vec3 direction;
                            direction.x = cosf(rad_yaw) * cosf(rad_pitch);
                            direction.y = sinf(rad_pitch);
                            direction.z = sinf(rad_yaw) * cosf(rad_pitch);
                            scene.camera->vup = Vec3(0.0f, 1.0f, 0.0f);
                            // Free rotation leaves an ALIGNED standard view (so the grid plane
                            // falls back to the ground), but keeps the current PROJECTION.
                            // Rotating in ortho stays ortho — switching to perspective is left
                            // to the user (numpad 5 / ViewCube). orthographic is untouched.
                            scene.camera->standard_view = Camera::StandardView::Perspective;
                            scene.camera->setLookDirection(direction.normalize());
                        }
                    }
                    last_mouse_x = e.motion.x;
                    last_mouse_y = e.motion.y;
                    last_camera_move_time = std::chrono::steady_clock::now();
                    start_render = true;
                    g_camera_dirty = true;
                }
            }

            if (e.type == SDL_MOUSEWHEEL && mouse_control_enabled && scene.camera &&
                !input_locked && !python_console_captures_input) {
                if (!ImGui::GetIO().WantCaptureMouse || (ImGuizmo::IsOver() && !ImGuizmo::IsUsing())) {
                    float scroll_amount = static_cast<float>(e.wheel.y);
                    const Uint8* k_state = SDL_GetKeyboardState(NULL);
                    bool is_shift = k_state[SDL_SCANCODE_LSHIFT] || k_state[SDL_SCANCODE_RSHIFT];
                    const float wheel_boost = is_shift ? 3.0f : 1.0f;
                    const float zoom_scale = render_settings.navigation_scale * render_settings.zoom_sensitivity;
                    const float exponent = std::clamp(-scroll_amount * 0.10f * wheel_boost * zoom_scale, -4.0f, 4.0f);
                    // ★★★ One dolly body for wheel, Ctrl-drag and camera.dolly. It
                    //   handles the orthographic case (extent, not distance) and it
                    //   does NOT write focus_dist. Zooming is not refocusing — AF
                    //   below still gets the last word when the user asked for it.
                    rtapi::refreshPivotFromSelection();
                    scene.camera->dollyToPivot(exponent);
                    ui.updateAutofocus(ui_ctx);
                    last_camera_move_time = std::chrono::steady_clock::now();
                    camera_moved = true;
                    start_render = true;
                    g_camera_dirty = true;
                }
            }
        }
        }  // loop.events

        static bool window_was_focused =
            (SDL_GetWindowFlags(window) & SDL_WINDOW_INPUT_FOCUS) != 0;
        const bool window_is_focused =
            (SDL_GetWindowFlags(window) & SDL_WINDOW_INPUT_FOCUS) != 0;
        const bool window_focus_regained =
            window_focus_gained_event || (!window_was_focused && window_is_focused);
        window_was_focused = window_is_focused;

        // A dormant/background frame deliberately skips SDL texture uploads. When
        // focus returns after accumulation has already converged, there may be no
        // new render sample to rebuild the display, leaving the stale raw texture
        // visible. Re-apply the persistent display transform without restarting
        // accumulation; post_processing_happened will force the texture upload.
        if (window_focus_regained && ui_ctx.render_settings.persistent_tonemap) {
            apply_tonemap = true;
        }

        // --- AUTO RESIZE FOR FINAL RENDER ---
        // Final render (F12) now uses the current viewport resolution — the
        // separate final_render_width/height fields and their auto-resize
        // dance have been retired. Keep the field synced for backward
        // compatibility with save files / panels that still display it.
        ui_ctx.render_settings.final_render_width = image_width;
        ui_ctx.render_settings.final_render_height = image_height;
        render_settings.final_render_width = image_width;
        render_settings.final_render_height = image_height;
        bool is_final_mode = ui_ctx.render_settings.is_final_render_mode;
        (void)is_final_mode; // no longer triggers a resize
        // If a previous version of this code switched to a separate final
        // render resolution, restore the saved viewport size on exit.
        if (saved_viewport_width != -1) {
             if ((image_width != saved_viewport_width || image_height != saved_viewport_height) && !pending_resolution_change) {
                 pending_width = saved_viewport_width;
                 pending_height = saved_viewport_height;
                 pending_resolution_change = true;
                 SCENE_LOG_INFO("Restoring Viewport Resolution.");
             } else if (image_width == saved_viewport_width && image_height == saved_viewport_height) {
                 saved_viewport_width = -1; // Restoration done
             }
        }
        // ------------------------------------

        camera_moved = false;

        // Update Texture if rendering is happening in background (for visualization)
        if (rendering_in_progress && scene.initialized) {
            static auto last_tex_update = std::chrono::steady_clock::now();
            auto now = std::chrono::steady_clock::now();
            // 10 FPS visual update for animation
            if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_tex_update).count() > 100) { 
                SDL_LockSurface(surface);
                static std::vector<Uint32> transparency_preview;
                const void* display_pixels = transparencyPreviewPixels(
                    surface, ui_ctx.render_settings.transparent_background,
                    transparency_preview);
                const int display_pitch = ui_ctx.render_settings.transparent_background
                    ? surface->w * 4 : surface->pitch;
                SDL_UpdateTexture(raytrace_texture, nullptr, display_pixels, display_pitch);
                SDL_UnlockSurface(surface);
                last_tex_update = now;
            }
            
            // --- ANIMATION PREVIEW UPDATE ---
            if (ui_ctx.animation_preview_ready) {
                std::lock_guard<std::mutex> lock(ui_ctx.animation_preview_mutex);
                int w = ui_ctx.animation_preview_width;
                int h = ui_ctx.animation_preview_height;
                
                if (w > 0 && h > 0) {
                    // Check if texture needs (re)creation
                    int tw = 0, th = 0;
                    if (ui_ctx.animation_preview_texture) {
                        SDL_QueryTexture(ui_ctx.animation_preview_texture, nullptr, nullptr, &tw, &th);
                    }
                    
                    if (!ui_ctx.animation_preview_texture || tw != w || th != h) {
                        if (ui_ctx.animation_preview_texture) SDL_DestroyTexture(ui_ctx.animation_preview_texture);
                        ui_ctx.animation_preview_texture = SDL_CreateTexture(renderer, SDL_PIXELFORMAT_RGBA32, SDL_TEXTUREACCESS_STREAMING, w, h);
                    }
                    
                    if (ui_ctx.animation_preview_texture) {
                        SDL_UpdateTexture(ui_ctx.animation_preview_texture, nullptr, ui_ctx.animation_preview_buffer.data(), w * sizeof(uint32_t));
                    }
                }
                ui_ctx.animation_preview_ready = false;
            }
        }
        // =========================================================================
        // TIME & ANIMATION UPDATE
        // =========================================================================
        static auto last_sim_time = std::chrono::steady_clock::now();
        auto current_sim_time = std::chrono::steady_clock::now();
        float dt = std::chrono::duration<float>(current_sim_time - last_sim_time).count();
        last_sim_time = current_sim_time;
        
        bool timeline_playing = ui.timeline.isPlaying();
        bool timeline_has_manual_keyframes = false;
        bool timeline_has_water_keyframes = false;
        bool timeline_has_transform_keyframes = false;
        bool timeline_has_material_keyframes = false;
        bool timeline_has_light_keyframes = false;
        bool timeline_has_camera_keyframes = false;
        bool timeline_has_world_keyframes = false;
        static size_t cached_timeline_track_count = std::numeric_limits<size_t>::max();
        static size_t cached_timeline_keyframe_count = std::numeric_limits<size_t>::max();
        static bool cached_has_manual_keyframes = false;
        static bool cached_has_water_keyframes = false;
        static bool cached_has_transform_keyframes = false;
        static bool cached_has_material_keyframes = false;
        static bool cached_has_light_keyframes = false;
        static bool cached_has_camera_keyframes = false;
        static bool cached_has_world_keyframes = false;

        // A project load rebuilds the scene containers on its worker thread.
        // Walking them here meanwhile is a data race: a std::map iterator
        // stepped through scene.timeline.tracks while the loader cleared it
        // (read access violation opening a hair project, 2026-11-03). While a
        // load runs, keep last frame's cached flags and touch no container.
        const bool sceneLoadActive = ui.scene_loading.load(std::memory_order_acquire) ||
            g_scene_loading_in_progress.load(std::memory_order_acquire);
        size_t current_timeline_keyframe_count = 0;
        if (!sceneLoadActive) {
            for (const auto& [track_name, track] : scene.timeline.tracks) {
                (void)track_name;
                current_timeline_keyframe_count += track.keyframes.size();
            }
        }

        if (!sceneLoadActive && (!timeline_playing ||
            cached_timeline_track_count != scene.timeline.tracks.size() ||
            cached_timeline_keyframe_count != current_timeline_keyframe_count)) {
            cached_timeline_track_count = scene.timeline.tracks.size();
            cached_timeline_keyframe_count = current_timeline_keyframe_count;
            cached_has_manual_keyframes = false;
            cached_has_water_keyframes = false;
            cached_has_transform_keyframes = false;
            cached_has_material_keyframes = false;
            cached_has_light_keyframes = false;
            cached_has_camera_keyframes = false;
            cached_has_world_keyframes = false;

            for (const auto& [track_name, track] : scene.timeline.tracks) {
                (void)track_name;
                if (track.keyframes.empty()) continue;
                cached_has_manual_keyframes = true;
                for (const auto& kf : track.keyframes) {
                    cached_has_transform_keyframes |= kf.has_transform;
                    cached_has_material_keyframes |= kf.has_material;
                    cached_has_light_keyframes |= kf.has_light;
                    cached_has_camera_keyframes |= kf.has_camera;
                    cached_has_world_keyframes |= kf.has_world;
                    cached_has_water_keyframes |= kf.has_water;
                }
            }
        }

        timeline_has_manual_keyframes = cached_has_manual_keyframes;
        timeline_has_water_keyframes = cached_has_water_keyframes;
        timeline_has_transform_keyframes = cached_has_transform_keyframes;
        timeline_has_material_keyframes = cached_has_material_keyframes;
        timeline_has_light_keyframes = cached_has_light_keyframes;
        timeline_has_camera_keyframes = cached_has_camera_keyframes;
        timeline_has_world_keyframes = cached_has_world_keyframes;

        bool autonomous_anim_graph_playing = false;
        if (!sceneLoadActive) {
            for (const auto& modelCtx : scene.importedModelContexts) {
                auto activeGraph = modelCtx.runtimeGraph ? modelCtx.runtimeGraph : modelCtx.graph;
                if (RigAuthoring::isRestPoseView(scene,modelCtx.importName) || !modelCtx.useAnimGraph || !activeGraph || modelCtx.animGraphFollowTimeline) {
                    continue;
                }
                const auto playback = activeGraph->getPlaybackStatus();
                if (playback.isPlaying) {
                    autonomous_anim_graph_playing = true;
                    break;
                }
            }
        }
        if (autonomous_anim_graph_playing) {
            start_render = true;
        }
        
        // ===================================================================
        // VOLUMETRIC TIMELINE UPDATE (Gas & VDB)
        // ===================================================================
        static int last_volume_frame = -1;
        int current_volume_frame = ui.timeline.getCurrentFrame();

        // ===================================================================
        // WATER V4 CLOCK (W0): the ONE place Studio moves water time.
        // Realtime follows wall time; Timeline follows the frame being shown
        // or rendered (frame / fps, so a sequence frame always gets the same
        // waves); Static only moves when a script sets it. Renderers read it.
        // ===================================================================
        {
            Water::WaterWorld& water_world = Water::WaterWorld::global();
            if (!water_world.bodies().empty()) {
                // A stall (loading, breakpoint) must not fast-forward the sea.
                water_world.advanceRealtime(std::min(static_cast<double>(dt), 0.25));
                const double water_fps = static_cast<double>(std::max(1, render_settings.animation_fps));
                int water_frame = current_volume_frame;
                if (g_seq_save_active) {
                    water_frame = g_seq_save_frame;
                } else if (rendering_in_progress && ui_ctx.is_animation_mode) {
                    water_frame = render_settings.animation_current_frame;
                }
                water_world.syncTimeline(static_cast<double>(water_frame) / water_fps);
                // Compared with the time LAST SEEN here, not this frame's
                // start, so a script's water.set_time between frames redraws
                // too. Not WaterVulkanRenderer::wantsFrame(): that is the
                // viewport instance; the RT backend runs its own wave pass
                // (W3a) only when this time or the layout moved, so a static
                // sea keeps accumulating.
                static double water_time_seen = std::numeric_limits<double>::quiet_NaN();
                if (!(water_world.timeSeconds() == water_time_seen) ||
                    Water::WaterWaveProbeMailbox::global().pending()) {
                    water_time_seen = water_world.timeSeconds();
                    start_render = true;
                }
            }
            // A body edit (or deleting the last body) changes what the RT
            // grids and the body SSBO hold: redraw, even with no body left.
            static uint64_t water_layout_seen = 0;
            if (water_world.layoutVersion() != water_layout_seen) {
                water_layout_seen = water_world.layoutVersion();
                start_render = true;
            }
            // Bodies with inherit_atmosphere follow the climate's surface wind.
            {
                const atmosphere::ClimateState& climate = ray_renderer.world.getClimate();
                water_world.inheritAtmosphereWind(climate.wind_direction.x, climate.wind_direction.z,
                                                  climate.wind_speed_mps);
            }
            // W4a: the shore field follows the static scene (terrain, rocks,
            // piers) and the primary body; it re-bakes after a quiet period.
            Water::serviceShoreBake(scene,
                std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(),
                sceneLoadActive);
            // W6a: the flow of every river around its bed and rocks.
            Water::serviceRiverFlowBake(scene,
                std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(),
                sceneLoadActive);
            static uint64_t water_shore_seen = 0;
            // Both counters only grow, so their sum moves whenever either does.
            const uint64_t water_shore_version = Water::WaterInteractionQueue::global().shoreFieldVersion() +
                                                 Water::RiverFlowRegistry::global().version();
            if (water_shore_version != water_shore_seen) {
                water_shore_seen = water_shore_version;
                start_render = true;
            }
        }
        bool timeline_drives_volumes = false;
        if (!sceneLoadActive) {
            for (const auto& gas : scene.gas_volumes) {
                if (gas && gas->isLinkedToTimeline()) {
                    timeline_drives_volumes = true;
                    break;
                }
            }
        }
        if (!timeline_drives_volumes && !sceneLoadActive) {
            for (const auto& vdb : scene.vdb_volumes) {
                if (vdb && vdb->isAnimated() && vdb->isLinkedToTimeline()) {
                    timeline_drives_volumes = true;
                    break;
                }
            }
        }

        bool timeline_drives_water = timeline_has_water_keyframes;
        if (!timeline_drives_water) {
            for (const auto& surf : WaterManager::getInstance().getWaterSurfaces()) {
                const bool geometricMeshAnim = surf.params.use_geometric_waves && surf.animate_mesh;
                const bool fftMeshAnim = surf.params.use_fft_ocean && surf.params.use_fft_mesh_displacement;
                if (geometricMeshAnim || fftMeshAnim) {
                    timeline_drives_water = true;
                    break;
                }
            }
        }

        bool timeline_drives_wind = timeline_playing && !sceneLoadActive &&
            g_solid_viewport_active && PlantWind::active(
                scene.world.objects, g_scene_geometry_generation.load(std::memory_order_acquire));
        if (!sceneLoadActive) {
            for (const auto& group : InstanceManager::getInstance().getGroups()) {
                if (group.wind_settings.enabled && !group.instances.empty()) {
                    timeline_drives_wind = true;
                    break;
                }
            }
        }

        // Material Time/Cloud Shape is also real timeline work. Previously the
        // backend clock advanced only for water, foliage or scene animation, so
        // a volume graph could read a permanently-zero Time value and its Wind
        // advection appeared ineffective.
        bool timeline_drives_material_time = false;
        if (!sceneLoadActive) {
            for (const auto& material : MaterialManager::getInstance().getAllMaterials()) {
                const MaterialNodesV2::MaterialProgram* program = nullptr;
                if (material && material->type() == MaterialType::PrincipledBSDF) {
                    program = static_cast<PrincipledBSDF*>(material.get())->proceduralProgram.get();
                } else if (material && material->type() == MaterialType::Volumetric) {
                    program = static_cast<Volumetric*>(material.get())->proceduralProgram.get();
                }
                if (program && program->active && program->usesTime)
                    timeline_drives_material_time = true;
                if (timeline_drives_material_time) break;
            }
        }

        const bool timeline_has_runtime_work =
            timeline_has_manual_keyframes ||
            timeline_drives_volumes ||
            timeline_drives_water ||
            timeline_drives_wind ||
            timeline_drives_material_time ||
            (!sceneLoadActive && !scene.animationDataList.empty());
        
        // =========================================================================
        // EARLY SCENE LOADING GUARD
        // Prevent any scene/backend mutation while loader thread is active.
        // =========================================================================
        StudioUsd::poll(ui, ui_ctx);
        if (ui.scene_loading.load()) {
            frame_cycle.beginUiFrame();

            if (!ImGui::IsPopupOpen("Loading Scene...")) {
                ImGui::OpenPopup("Loading Scene...");
            }

            ImVec2 center = ImGui::GetMainViewport()->GetCenter();
            ImGui::SetNextWindowPos(center, ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
            ImGui::SetNextWindowSize(ImVec2(420, 160));

            if (ImGui::BeginPopupModal("Loading Scene...", nullptr,
                ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove)) {

                ImGui::Spacing();
                ImGui::TextColored(ImVec4(0.4f, 0.8f, 1.0f, 1.0f), "Loading / Saving...");
                ImGui::Spacing();

                int progress = ui.scene_loading_progress.load();
                float progress_f = progress / 100.0f;
                char overlay[32];
                snprintf(overlay, sizeof(overlay), "%d%%", progress);
                ImGui::ProgressBar(progress_f, ImVec2(-1, 22), overlay);

                ImGui::Spacing();
                const std::string loading_stage = ui.getSceneLoadingStage();
                ImGui::TextColored(ImVec4(0.7f, 0.9f, 0.7f, 1.0f), "%s", loading_stage.c_str());
                ImGui::EndPopup();
            }

            SDL_SetRenderDrawColor(renderer, 20, 20, 25, 255);
            SDL_RenderClear(renderer);
            if (raytrace_texture) {
                SDL_RenderCopy(renderer, raytrace_texture, nullptr, nullptr);
            }

            frame_cycle.endUiFrame();
            frame_cycle.drawUi();
            frame_cycle.present();

            SDL_Delay(10);
            continue;
        }

        if (current_volume_frame != last_volume_frame && !skip_backend_for_anim && timeline_drives_volumes) {
            bool volume_changed = false;
            
            // Update Gas Volumes
            for (auto& gas : scene.gas_volumes) {
                if (gas->isLinkedToTimeline()) {
                    void* stream = (g_hasOptix && g_backend) ? g_backend->getNativeCommandQueue() : nullptr;
                    gas->updateFromTimeline(current_volume_frame, stream);
                    volume_changed = true;
                }
            }
            
            // Update VDB Volumes
            for (auto& vdb : scene.vdb_volumes) {
                if (vdb->isAnimated() && vdb->isLinkedToTimeline()) {
                    void* stream = (g_hasOptix && g_backend) ? g_backend->getNativeCommandQueue() : nullptr;
                    vdb->updateFromTimeline(current_volume_frame, stream);
                    volume_changed = true;
                }
            }
            
            if (volume_changed) {
                // Sync to GPU
                ui.syncVDBVolumesToGPU(ui_ctx);
                ui_ctx.renderer.updateBackendGasVolumes(scene);
                
                // Break accumulation for new frame (OptiX or Vulkan)
                if (g_backend) g_backend->resetAccumulation();
                ray_renderer.resetCPUAccumulation();
                start_render = true;
            }
            last_volume_frame = current_volume_frame;
        }

        // Real-time Gas Simulation Step (sequential sim logic)
        bool gas_stepped = false;
        if (!skip_backend_for_anim) {
           for (auto& gas : scene.gas_volumes) {
               if (gas->getSettings().mode == FluidSim::SimulationMode::RealTime) {
                 if (gas->isPlaying() || (timeline_playing && gas->linked_to_timeline)) {
                     // Note: updateFromTimeline already handles catching up if linked.
                     // But if NOT linked, it only steps if isPlaying().
                     if (!gas->linked_to_timeline && gas->isPlaying()) {
                        void* stream = (g_hasOptix && g_backend) ? g_backend->getNativeCommandQueue() : nullptr;
                        gas->stepFrame(dt, stream);
                        gas_stepped = true;
                     }
                 }
             }
        }
        
        if (gas_stepped) {
            // CRITICAL: Sync both render paths (Legacy and Unified VDB)
            ui.syncVDBVolumesToGPU(ui_ctx); // Logic for Unified VDB path
            ui_ctx.renderer.updateBackendGasVolumes(scene); // Logic for Legacy path
            
            if (g_backend) g_backend->resetAccumulation(); // OptiX or Vulkan
            ray_renderer.resetCPUAccumulation();
            start_render = true;
        }

        if (timeline_playing && timeline_has_runtime_work) {
             // Use frame count from timeline (24 FPS assumption or settings)
             const float timeline_fps = static_cast<float>(std::max(1, render_settings.animation_fps));
             float time_seconds = current_volume_frame / timeline_fps;

             // Calculate wind transforms on CPU
            FoliageWindUpdateStats wind_stats;
            if (timeline_drives_wind) {
                wind_stats = InstanceManager::getInstance().updateWind(time_seconds, scene, g_backend.get());
            }

             // Update backend time only when something actually consumes timeline time.
             if (g_backend && (timeline_drives_water || timeline_drives_wind ||
                               timeline_drives_material_time || !scene.animationDataList.empty())) {
                 g_backend->setTime(time_seconds, time_seconds);
             }
             // A time-driven material changes the density field itself. Continuing
             // to accumulate samples from the previous timeline frame produces a
             // frozen/ghosted cloud even though Time advances correctly. Invalidate
             // once per new playback frame (scrubbing has the equivalent path below).
             static int last_playing_material_time_frame = -1;
             if (timeline_drives_material_time &&
                 current_volume_frame != last_playing_material_time_frame) {
                 if (g_backend) g_backend->resetAccumulation();
                 ray_renderer.resetCPUAccumulation();
                 last_playing_material_time_frame = current_volume_frame;
             }

             if (timeline_drives_water) {
                 const float water_time = WaterManager::getInstance().resolvePreviewWaterTime(
                     static_cast<float>(SDL_GetTicks()) / 1000.0f,
                     current_volume_frame, timeline_fps);
                 if (g_backend) g_backend->setTime(water_time, water_time);
                 WaterUpdateResult water_update = WaterManager::getInstance().update(water_time);
                 if (water_update.material_changed || water_update.mesh_changed) {
                     for (auto& water : WaterManager::getInstance().getWaterSurfaces()) {
                         if (water.material_id != MaterialManager::INVALID_MATERIAL_ID) {
                             WaterManager::getInstance().syncSurfaceMaterial(&water);
                             ray_renderer.updateBackendMaterial(scene, water.material_id);
                         }
                     }
                 }
                 if (water_update.mesh_changed) {
                     const bool interactiveViewportActive =
                         isVulkanInteractiveViewportActive(
                             getRasterViewportBackend() != nullptr,
                             ui.viewport_settings.shading_mode);

                     if (g_backend && !interactiveViewportActive) {
                         // Geometry Waves updates the existing flat mesh and
                         // refits its Vulkan BLAS inside WaterManager. Calling
                         // updateGeometry here rebuilt the whole scene a second
                         // time and defeated the modifier contract.
                         if (!dynamic_cast<Backend::VulkanBackendAdapter*>(g_backend.get())) {
                             g_backend->updateSceneGeometry(scene.world.objects, ray_renderer.finalBoneMatrices);
                         }
                         g_backend->resetAccumulation();
                     }

                     g_cpu_bvh_refit_pending = true;
                     ray_renderer.resetCPUAccumulation();
                 }
             }
             
             // Efficiently update instance transforms on GPU (no full rebuild)
             if (timeline_drives_wind && g_backend && (wind_stats.any_cpu_update || wind_stats.gpu_deform_applied)) {
                 g_backend->updateInstanceTransforms(scene.world.objects);
             }
             
             // Force redraw only when playback has scene work to show.
             start_render = true;
             if (timeline_drives_water || timeline_drives_wind ||
                 timeline_drives_material_time || !scene.animationDataList.empty()) {
                 g_needs_optix_sync.store(true, std::memory_order_release); // Signal that params changed
             }
             
        } else if (!timeline_playing) {
             // Scrubbing a paused timeline must still update procedural material
             // time and invalidate accumulation exactly once for the new frame.
             static int last_material_time_frame = -1;
             if (timeline_drives_material_time && current_volume_frame != last_material_time_frame) {
                 const float material_fps = static_cast<float>(std::max(1, render_settings.animation_fps));
                 const float material_time = current_volume_frame / material_fps;
                 if (g_backend) {
                     g_backend->setTime(material_time, 0.0f);
                     g_backend->resetAccumulation();
                 }
                 ray_renderer.resetCPUAccumulation();
                 start_render = true;
                 last_material_time_frame = current_volume_frame;
             }
             // Geometry-wave modifiers continue to support Realtime preview and
             // Timeline scrubbing while playback is stopped. Static resolves to
             // a frozen time and therefore becomes a no-op after the first frame.
             if (timeline_drives_water) {
                 const float water_fps = static_cast<float>(std::max(1, render_settings.animation_fps));
                 const float water_time = WaterManager::getInstance().resolvePreviewWaterTime(
                     static_cast<float>(SDL_GetTicks()) / 1000.0f,
                     current_volume_frame, water_fps);
                 if (g_backend) g_backend->setTime(water_time, water_time);
                 WaterUpdateResult water_update = WaterManager::getInstance().update(water_time);
                 if (water_update.material_changed) {
                     for (auto& water : WaterManager::getInstance().getWaterSurfaces()) {
                         if (water.material_id != MaterialManager::INVALID_MATERIAL_ID) {
                             WaterManager::getInstance().syncSurfaceMaterial(&water);
                             ray_renderer.updateBackendMaterial(scene, water.material_id);
                         }
                     }
                 }
                 if (water_update.mesh_changed) {
                     g_cpu_bvh_refit_pending = true;
                     ray_renderer.resetCPUAccumulation();
                     if (g_backend) g_backend->resetAccumulation();
                 }
                 if (WaterManager::getInstance().getPreviewTimeMode() == WaterPreviewTimeMode::Realtime) {
                     start_render = true;
                 }
             }
        }
        } // end skip_backend_for_anim guard (gas + timeline)

        // =========================================================================
        // SCENE LOADING STATE (PROTECT MAIN THREAD)
        // =========================================================================
        if (ui.scene_loading.load()) {
            // 1. DRAIN EVENTS (Done above)
            
            // 2. START NEW FRAME
            frame_cycle.beginUiFrame();

            // 3. DRAW LOADING POPUP
            if (!ImGui::IsPopupOpen("Loading Scene...")) {
                 ImGui::OpenPopup("Loading Scene...");
            }
            
            ImVec2 center = ImGui::GetMainViewport()->GetCenter();
            ImGui::SetNextWindowPos(center, ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
            ImGui::SetNextWindowSize(ImVec2(420, 160));
            
            if (ImGui::BeginPopupModal("Loading Scene...", nullptr, 
                ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove)) {
                
                ImGui::Spacing();
                ImGui::TextColored(ImVec4(0.4f, 0.8f, 1.0f, 1.0f), "Loading / Saving...");
                ImGui::Spacing();
                
                int progress = ui.scene_loading_progress.load();
                float progress_f = progress / 100.0f;
                char overlay[32];
                snprintf(overlay, sizeof(overlay), "%d%%", progress);
                ImGui::ProgressBar(progress_f, ImVec2(-1, 22), overlay);
                
                ImGui::Spacing();
                const std::string loading_stage = ui.getSceneLoadingStage();
                ImGui::TextColored(ImVec4(0.7f, 0.9f, 0.7f, 1.0f), "%s", loading_stage.c_str());
                ImGui::EndPopup();
            }

            // 4. RENDER & PRESENT
            SDL_SetRenderDrawColor(renderer, 20, 20, 25, 255); 
            SDL_RenderClear(renderer);
            
            // Draw last rendered frame behind the loading progress
            if (raytrace_texture) {
                SDL_RenderCopy(renderer, raytrace_texture, nullptr, nullptr);
            }
            
            frame_cycle.endUiFrame();
            frame_cycle.drawUi();
            frame_cycle.present();

            // 5. DO NOT HOG CPU - Give cycles to the loader thread
            SDL_Delay(10); 
            continue; // Skip the rest of the loop (Camera, Scene, UI Drawing)
        }
        // =========================================================================
        // SCENE LOADING COMPLETE (Finalize on Main Thread)
        // =========================================================================
        else if (ui.scene_loading_done.load()) {
            ui.scene_loading_done = false;
            
            // Refresh UI cache and start render
            ui.invalidateCache();

            // Prepare CPU-side picking data immediately after scene load so the
            // first Solid/CPU selection works without waiting for a transform edit.
            prepareCpuPickingState(scene, ui);
            
            // CPU BVH: defer to async path instead of blocking main thread.
            // The async BVH builder at g_bvh_rebuild_pending handles large scenes
            // without freezing the UI.
            if (g_needs_geometry_rebuild.exchange(false, std::memory_order_acq_rel)) {
                g_bvh_rebuild_pending = true;
            }
            
            ui_ctx.renderer.resetCPUAccumulation();
            const bool deferRenderBackendWarmup = isInteractiveViewportShadingMode(ui.viewport_settings.shading_mode);
            // GPU build was deferred from create_scene — force a full backend sync here.
            // forceFullSync=true bypasses dirty-flag guards (flags are set below, after
            // this call), ensuring geometry/materials/lights/world are all uploaded.
            if (g_backend && !skip_backend_for_anim &&
                !ui_ctx.render_settings.backend_changed &&
                !deferRenderBackendWarmup) {
                g_needs_optix_sync.store(true, std::memory_order_release);
                (void)syncActiveRenderBackendScene(true);
            }
            
            // Raster viewport rebuild only needed when in Solid/Matcap mode.
            // In Rendered mode (OptiX/Vulkan RT), defer raster rebuild until user
            // actually switches to Solid/Matcap — avoids a synchronous
            // buildRasterGeometry stall on 500K+ foliage instances at load time.
            if (isInteractiveViewportShadingMode(ui.viewport_settings.shading_mode)) {
                g_viewport_raster_rebuild_pending = true;
                // In interactive viewport mode the render backend is not visible.
                // Defer its heavy sync until the user switches to Rendered mode.
                // The granular dirty flags (g_geometry_dirty etc.) are already set
                // below, so the first Solid→Rendered transition will pick them up.
                if (render_settings.use_optix || render_settings.use_vulkan) {
                    g_needs_optix_sync.store(true, std::memory_order_release);
                }
                // Do NOT set g_deferred_render_backend_prepare_pending here.
                // That path can cascade into backend_changed→full teardown/recreate
                // which is wasted work while the user is in Solid mode.
            } else if (deferRenderBackendWarmup && (render_settings.use_optix || render_settings.use_vulkan || g_backend)) {
                g_deferred_render_backend_prepare_pending.store(true, std::memory_order_release);
                g_deferred_render_backend_prepare_delay_frames = 2;
                if (render_settings.use_optix || render_settings.use_vulkan) {
                    g_needs_optix_sync.store(true, std::memory_order_release);
                }
            } else if (dynamic_cast<Backend::VulkanBackendAdapter*>(g_backend.get()) != nullptr) {
                g_vulkan_rebuild_pending = true;
            }

            // Mark all buffers dirty for fresh scene
            g_camera_dirty = true;
            g_lights_dirty = true;
            markWorldDirty();
            g_geometry_dirty = true;
            g_materials_dirty = true;
            g_gas_volumes_dirty = true;
            g_scene_geometry_generation.fetch_add(1, std::memory_order_release);
            ui_ctx.start_render = true;
            SCENE_LOG_INFO("Project visualization ready.");

            // Notify scripting rt.on_scene_load() subscribers. Fires for UI-driven
            // opens; rtapi::openProject() raises this flag itself for API-driven ones.
            ui.timeline.reset();
            rtapi::notifySceneLoaded();
        }

        // =========================================================================
        // NORMAL UI & RENDER LOOP (Starts here)
        // =========================================================================
        Game::beginStudioPlaytestFrame(!rendering_in_progress.load() && !scene.isSimulationBaking());
        if (Game::tickStudioPlayer(scene, ImGui::GetIO().DeltaTime,
                input_locked || rtpython::wantsInputCapture() ||
                (SDL_GetWindowFlags(window) & SDL_WINDOW_INPUT_FOCUS) == 0)) {
            start_render = true;
        }
        frame_cycle.beginUiFrame();
        if (Game::playtestActive() && !Game::playtest().paused &&
            !Game::playtest().ejected && scene.camera) {
            Game::drawPlayerInteractionHint(*scene.camera);
        }
        ui_ctx.ray_texture = raytrace_texture;
        
        start_render |= syncStudioPlayPaintShading(ui.viewport_settings.shading_mode);
        ui_ctx.backend_ptr = getActiveViewportBackendForShading(ui.viewport_settings.shading_mode);

        // Sync the backend's viewport mode to the UI shading mode as soon as a backend instance
        // appears (startup, or after a backend recreation). The Vulkan backend defaults
        // m_viewportMode = Rendered, but the app opens in Solid — and setViewportMode otherwise
        // runs ONLY inside the start_render render block. Until then, needsViewportRender() for
        // the raster viewport falls through to `m_currentSamples < m_targetSamples` (0 < 1000 =
        // true), so the Solid idle gate below re-armed start_render EVERY frame and the viewport
        // rendered nonstop — a constant idle CPU draw until a Rendered round-trip happened to
        // sync the mode. Doing it on backend-pointer change keeps it one-shot per instance (no
        // per-frame setViewportMode side effects). Mode *switches* are still handled in-render.
        {
            static Backend::IBackend* s_lastViewportModeSyncedBackend = nullptr;
            if (ui_ctx.backend_ptr && ui_ctx.backend_ptr != s_lastViewportModeSyncedBackend) {
                ui_ctx.backend_ptr->setViewportMode(
                    viewportModeFromShadingMode(ui.viewport_settings.shading_mode));
                s_lastViewportModeSyncedBackend = ui_ctx.backend_ptr;
            }
        }
        // All non-Rendered modes use the interactive raster backend and share
        // its native SurfaceSDF volume table.
        {
            const bool raster_now =
                isInteractiveViewportShadingMode(ui.viewport_settings.shading_mode);
            // ★ Rendered -> raster on a PAUSED frame: the live GPU surface route
            // skipped the host readback, and nothing else runs the render sync
            // while the timeline is still. Without this the raster device kept
            // no composition (and an old proxy) until the next step
            // (GPU_YUZEY_LEVEL_SET.md, host_stale; measured 2026-11-04).
            if (raster_now && !g_solid_viewport_active)
                scene.requestSimulationTimelineRenderResync();
            g_solid_viewport_active = raster_now;
        }
        g_material_preview_viewport_active = ui.viewport_settings.shading_mode == 1;
        // ★ A dedicated raster viewport backend is a SECOND VkDevice, and the
        // live dense-gas addresses belong to whichever device owns the sim
        // compute context. Ask the producer for a host mirror only when such a
        // second consumer actually exists — a single-backend session must not
        // pay for a per-step grid readback it will never read.
        g_dense_gas_host_mirror_needed =
            (g_viewport_backend != nullptr) &&
            (static_cast<Backend::IBackend*>(g_viewport_backend.get()) != g_backend.get());
        {
            // Butun ImGui panellerinin INSA maliyeti (cizim degil -- cizim
            // loop.imgui_render'da). 60 nesneli sahne hiyerarsisi, node
            // editorleri ve inspector'lar burada toplanir.
            RTPERF_FRAME_SCOPE("loop.ui_draw");
            ui.draw(ui_ctx);
        }

        // ★★★★★ YUKLEME BU KARENIN ICINDE BASLADIYSA KARE BURADA BITER.
        //
        // Yukaridaki "EARLY SCENE LOADING GUARD" bir tur GEC kalir: yukleyici
        // ipligi ui.draw'in ICINDE (File menusu / Template Hub) dogar, ve o an
        // bu turun geri kalani -- render blogu, viewport submit, present --
        // yukleyicinin soktugu sahneye karsi calismaya devam eder. ui.draw kendi
        // tarafini menu cizimden hemen sonra kesiyor; kalan yari burasi.
        //
        // ★ Ozellikle GPU tarafi: `newProject` -> `resetForProjectReload`
        // viewport kaynaklarini yukleyici ipliginde yikarken bu kare hala raster
        // is kaydediyor olabilir. Frame'i ImGui acisindan duzgun kapat (bir
        // sonraki tur NewFrame cagiracak), submit etme, present etme.
        if (ui.scene_loading.load() || g_scene_loading_in_progress.load()) {
            ImGui::EndFrame();
            continue;
        }
        start_render |= syncStudioPlayPaintShading(ui.viewport_settings.shading_mode);

        // Cloud time (Faz 3) is a function of the CORE timeline frame, derived
        // here -- not in TimelineWidget::draw, which runs only while that panel is
        // drawn (IPC set_frame, a hidden timeline or a sequence save never moved
        // the sky). The world-sync gates do not run on every playback frame
        // either, so the state is pushed straight to both Vulkan adapters when
        // the time or the cloud revision changed. setCloudState resets their
        // accumulation, which also marks RayFusion for a redraw.
        {
            const float fps = static_cast<float>(std::max(1, render_settings.animation_fps));
            const float cloudTime = AppRuntime::studioAtmosphereFrame(
                ui_ctx, Game::playtestActive() ? Game::studioPlayerAnimationTime(
                    (render_settings.animation_playback_frame - render_settings.animation_start_frame) / fps)
                    : scene.timeline.current_frame / fps,
                ImGui::GetIO().DeltaTime, !timeline_playing &&
                !render_settings.is_final_render_mode && !Game::playtestActive(), start_render);
            // Body shared with the Player (Core/VulkanSceneSync::pushCloudState).
            static AppRuntime::CloudPushState s_cloudPush;
            const bool cloudsPushed = AppRuntime::pushCloudState(
                ray_renderer.world, scene, cloudTime,
                scene.camera ? scene.camera->lookfrom : Vec3(0.0f), s_cloudPush,
                g_backend.get(), g_viewport_backend.get());
            // GPU wet paint (Paint/WetPaintGpu.h): this frame's dirty tiles into the
            // bound base colour textures, device-to-device. The clock ticked it in ui.draw.
            auto* wetViewport = getActiveViewportBackendForShading(ui.viewport_settings.shading_mode);
            const int wetPublished = AppRuntime::publishStudioPaint(
                g_backend.get(), g_viewport_backend.get(), wetViewport);
            if (wetPublished & Paint::kWetPaintPublishedHost) {
                // Host pixels changed (the preview viewport is another VkDevice):
                // the brush's per-stroke sync - only the painted material's slot
                // and the dirty texture region, on both backends.
                for (const uint16_t material_id : Paint::wetPaintGpu().hostPublishedMaterials()) {
                    ray_renderer.updateBackendMaterial(scene, material_id);
                }
            }
            const auto litMaterials = Mech::takeChangedMaterials();
            for (const uint16_t material_id : litMaterials) ray_renderer.updateBackendMaterial(scene, material_id);
            if (Game::publishStudioDynamicTextures(scene, ray_renderer) || wetPublished || !litMaterials.empty()) {
                start_render = true;
                auto* resetBackend = AppRuntime::studioPlayPaintActive() ? wetViewport : g_backend.get();
                if (resetBackend) resetBackend->resetAccumulation();
            }
            // Wake RT here, before rendering, independently of the later playback-frame gate.
            if (cloudsPushed && ui.viewport_settings.shading_mode == 2) {
                if (auto* vk = dynamic_cast<Backend::VulkanBackendAdapter*>(g_backend.get());
                    vk && vk->cloudRtRendering()) {
                    start_render = true;
                }
            }
        }

        // Raster invalidation is event-driven and must wake presentation even
        // when progressive rendering is paused. The older wake-up lived only
        // inside the auto-accumulation gate (`!is_paused`), so selection,
        // add/delete and material edits correctly set backend dirty but no new
        // frame was requested until camera motion independently set
        // start_render. Consume the backend contract immediately after UI
        // mutations, before the render block for this frame.
        if (g_solid_viewport_active) {
            start_render |= Vegetation::WindClock::tick(AppRuntime::studioWindTime());
            Backend::IBackend* rasterWakeBackend =
                getActiveViewportBackendForShading(ui.viewport_settings.shading_mode);
            if (rasterWakeBackend && rasterWakeBackend->needsViewportRender()) {
                start_render = true;
            }
            // SurfaceSDF animation changes the volume packet without touching
            // raster mesh instances. Wake the viewport before the render block;
            // that block uploads the packet and clears the dirty flag.
            if (g_native_surface_sdf_viewport_available &&
                g_gas_volumes_dirty) {
                start_render = true;
            }
        }

        // Vulkan consumes native InstanceGroup data. CPU/OptiX retain the
        // compatibility batch until the native OptiX topology path is proven
        // transactional for every flat/multi-material source.
        if (!g_solid_viewport_active && !render_settings.use_vulkan) {
            bool materializedScatter = false;
            for (auto& group : InstanceManager::getInstance().getGroups()) {
                if (group.transient || group.instances.empty()) continue;
                if (group.active_hittables.size() == group.instances.size()) continue;
                SceneUI::syncInstancesToScene(ui_ctx, group, false, true);
                materializedScatter = true;
            }
            if (materializedScatter) {
                if (render_settings.use_optix) g_optix_rebuild_pending = true;
                else g_bvh_rebuild_pending = true;
                g_geometry_dirty = true;
                start_render = true;
            }
        }
        render_settings.stylize_enabled =
            ray_renderer.stylizeMode.enabled && ui.viewport_settings.shading_mode == 2;
        const bool viewport_transform_dragging = ui.is_dragging;

        if (viewport_transform_dragging) {
            start_render = true;
        }
        
        // ===========================================================================
        // CENTRALIZED CAMERA UPDATE (PHASE 1)
        // Checks if UI changed camera or if continuous effects (Shake/AF-C) are active
        //
        // [RENDER-LOCK RACE FIX] During an active sequence render the worker
        // thread owns scene.camera — Renderer::updateAnimationState writes
        // lookfrom/lookat/vfov/focus/lens_radius and calls update_camera_vectors
        // per animation frame (Renderer.cpp ~line 2336), then syncCameraToBackend
        // uploads the result. If the main thread also calls update_camera_vectors
        // here (e.g. AF-C mode keeps is_af_c=true and forces the block every
        // frame), the two threads mutate the same Camera u/v/w basis vectors
        // concurrently — the GPU reads a torn camera and traceRays hangs inside
        // the driver. The skip_backend_for_anim gate on syncCameraToBackend was
        // not enough; the mutation at update_camera_vectors() above the gate is
        // the actual race source.
        // ===========================================================================
        const bool anim_owns_camera = rendering_in_progress.load() && ui_ctx.is_animation_mode;
        if (scene.camera && !anim_owns_camera) {
            bool is_dirty = scene.camera->checkDirty();

            // Continuous effects require per-frame updates
            bool is_shaking = scene.camera->enable_camera_shake;
            bool is_af_c = (ui.viewport_settings.focus_mode == 2);

            if (is_dirty || is_shaking || is_af_c) {
                 // Ensure vectors are up to date
                 scene.camera->update_camera_vectors();
                 ray_renderer.world.setCameraY(scene.camera->lookfrom.y);

                    if (ui_ctx.backend_ptr && !skip_backend_for_anim) {
                        ui_ctx.renderer.syncCameraToBackend(*scene.camera);
                    }
                 ray_renderer.resetCPUAccumulation();
                 // ★★★★★ DO NOT CLEAR g_camera_dirty HERE (2026-09-24).
                 //   This block consumed a DIFFERENT flag — `Camera::is_dirty`,
                 //   via checkDirty() above — and it syncs only the RENDER
                 //   backend (Renderer::syncCameraToBackend -> m_backend).
                 //   The interactive RASTER viewport lives on its own device and
                 //   is synced much later, at the `g_camera_dirty` block further
                 //   down. Clearing the flag here starved that consumer: the
                 //   raster viewport kept drawing with a stale camera.
                 //
                 //   ★★★ The symptom was maddening precisely because it was
                 //   SELECTIVE. Gestures that call Camera::markDirty()
                 //   (panWorld, dollyToPivot, orbitAroundPivot) opened this
                 //   block and lost the flag, so pan and dolly froze the raster;
                 //   free-look rotation goes through setLookDirection(), which
                 //   does NOT markDirty, so it sailed past and kept working.
                 //   "Only rotate works" was the whole diagnosis, and it pointed
                 //   here rather than at anything in the camera itself.
                 //
                 //   ★★ The rule this violated: a consumer may only clear the
                 //   flag it actually serviced. Clearing someone else's flag is
                 //   indistinguishable from doing the work, and fails silently.
                 //
                 // ★★★★★ AND IT MUST RAISE IT, because this block is the ONLY
                 //   place that learns about a camera edit signalled through
                 //   `Camera::markDirty()` alone. The camera panel does exactly
                 //   that: the FOV slider (and ~17 sibling controls) call
                 //   cam.markDirty() and never touch g_camera_dirty, so the
                 //   render backend was updated here and the raster viewport was
                 //   never told — "the FOV slider does nothing in Solid mode but
                 //   works in Rendered mode", a long-standing complaint that
                 //   predates the orbit-pivot work.
                 //   Handing the signal on here fixes all of those call sites at
                 //   once, instead of pasting a flag write into each one — which
                 //   is the copy that would be forgotten in the eighteenth.
                 //   ★ Not wasteful: checkDirty() self-clears, so this fires once
                 //   per real change. Under camera shake / AF-C it fires every
                 //   frame, and there the camera really does change every frame.
                 g_camera_dirty = true;

                 start_render = true;
            }
        }
        // NOTE: handleMouseSelection is now called inside ui.draw() - removed duplicate call here
        
        // Scene Hierarchy panel now called inside ui.draw()
        
        // ===========================================================================
        // VIEWPORT GUIDES - Draw safe areas, letterbox, grids on viewport
        // ===========================================================================
        {
            // Get viewport bounds (full window for now)
            int win_w, win_h;
            SDL_GetWindowSize(window, &win_w, &win_h);
            
            ImVec2 viewport_min(0, 0);
            ImVec2 viewport_max((float)win_w, (float)win_h);
            
            // Convert GuideSettings to ViewportGuides format
            ViewportGuides::GuideSettings vg_settings;
            vg_settings.show_safe_areas = ui.guide_settings.show_safe_areas;
            vg_settings.safe_area_type = ui.guide_settings.safe_area_type;
            vg_settings.title_safe_percent = ui.guide_settings.title_safe_percent;
            vg_settings.action_safe_percent = ui.guide_settings.action_safe_percent;
            vg_settings.show_letterbox = ui.guide_settings.show_letterbox;
            vg_settings.aspect_ratio_index = ui.guide_settings.aspect_ratio_index;
            vg_settings.letterbox_opacity = ui.guide_settings.letterbox_opacity;
            vg_settings.show_grid = ui.guide_settings.show_grid;
            vg_settings.grid_type = ui.guide_settings.grid_type;
            vg_settings.show_center = ui.guide_settings.show_center;
            
            // Draw guides on background draw list (behind UI, on top of viewport texture)
            ImDrawList* draw_list = ImGui::GetBackgroundDrawList();
            ViewportGuides::drawAllGuides(draw_list, viewport_min, viewport_max, vg_settings);
        }
        
        // Handle resolution change - SKIP RENDERING THIS FRAME
        if (pending_resolution_change) {
            pending_resolution_change = false;
            
            // CRITICAL: Prevent any rendering during resolution change
            rendering_stopped_cpu = true;
            rendering_stopped_gpu = true;
            
            // Reset accumulation buffers BEFORE resolution change
            ray_renderer.resetCPUAccumulation();
            if (g_hasOptix && !skip_backend_for_anim) {
                if (g_backend) g_backend->resetAccumulation();
            }
            
            // Reset render state
            render_settings.is_rendering_active = false;
            render_settings.render_current_samples = 0;
            render_settings.render_progress = 0.0f;
            render_settings.render_elapsed_seconds = 0.0f;
            render_settings.render_estimated_remaining = 0.0f;
            render_settings.avg_sample_time_ms = 0.0f;
            render_settings.avg_total_frame_time_ms = 0.0f;
            render_settings.avg_total_frame_fps = 0.0f;
            
            // Change resolution
            image_width = pending_width;
            image_height = pending_height;
             reset_render_resolution(image_width, image_height);
             
             // Restore Maximize State if returning to saved viewport size
             if (saved_viewport_width != -1 && image_width == saved_viewport_width && image_height == saved_viewport_height) {
                 if (saved_window_maximized) {
                     SDL_MaximizeWindow(window);
                 }
             }

             // Reset stop flags and allow rendering
            rendering_stopped_cpu = false;
            rendering_stopped_gpu = false;
            render_settings.is_render_paused = false;
            start_render = true;  // Trigger fresh render at new resolution

            // Notify viewport raster backend about the new camera aspect ratio and
            // trigger a raster rebuild so Solid/Matcap mode updates without needing
            // a camera move first.
            g_camera_dirty = true;
            g_viewport_raster_rebuild_pending = true;

            SCENE_LOG_INFO("Resolution changed to " + std::to_string(image_width) + "x" + std::to_string(image_height));
            
            // Skip to next loop iteration - render starts next frame
            frame_cycle.endUiFrame();
            frame_cycle.drawUi();
            frame_cycle.present();
            continue;  // Skip rest of loop
        }
        const Uint8* key_state = SDL_GetKeyboardState(NULL);
        
        // W A S D drive a possessed vehicle in Playtest. Without this the same keys
        // also fly the viewport camera, so braking pushed the view backwards.
        const auto drivingVehicle = [] {
            if (!Game::playtestActive() || Game::playtest().paused || Game::playtest().ejected)
                return false;
            for (const auto& [name, item] : Mech::instances(scene))
                if (item.driver) return true;
            return false;
        };

        // Cycle vehicle chase camera mode (Chase -> Hood -> Free) with C while driving.
        {
            static bool s_prev_cam_cycle_key = false;
            const bool key_c_down = key_state[SDL_SCANCODE_C] != 0;
            if (key_c_down && !s_prev_cam_cycle_key && drivingVehicle() &&
                !ImGui::GetIO().WantTextInput && !rtpython::wantsInputCapture()) {
                Mech::chaseCamera().cycleMode();
            }
            s_prev_cam_cycle_key = key_c_down;
        }

        // Re-check input lock for keyboard controls (input_locked was inside event loop scope)
        bool keyboard_locked = ui_ctx.render_settings.animation_render_locked || 
                              (rendering_in_progress && ui_ctx.is_animation_mode);

        if (mouse_control_enabled && scene.camera && !keyboard_locked &&
            !Game::studioPlayerOwnsCamera() &&
            !drivingVehicle() &&
            !rtpython::wantsInputCapture() && !rtapi::renderOutputPending() &&
            !UvEditorUI::capturesShortcuts() &&
            !ImGui::GetIO().WantTextInput) {

            Vec3 forward = (scene.camera->lookat - scene.camera->lookfrom).normalize();
            Vec3 right = Vec3::cross(forward, scene.camera->vup).normalize();
            Vec3 up = scene.camera->vup;

            // Arrow Keys + WASDQE for Camera Movement
            const Uint8* s = SDL_GetKeyboardState(NULL);
            bool is_shift = s[SDL_SCANCODE_LSHIFT] || s[SDL_SCANCODE_RSHIFT];
            const float boost = is_shift ? 6.4f : 1.0f;
            const float effective_speed = move_speed * 2.0f * render_settings.navigation_scale *
                render_settings.fly_speed_multiplier * boost;

            if (key_state[SDL_SCANCODE_UP] || key_state[SDL_SCANCODE_W]) {
                scene.camera->lookfrom += forward * effective_speed;
                camera_moved = true;
            }
            if (key_state[SDL_SCANCODE_DOWN] || key_state[SDL_SCANCODE_S]) {
                scene.camera->lookfrom -= forward * effective_speed;
                camera_moved = true;
            }
            if (key_state[SDL_SCANCODE_LEFT] || key_state[SDL_SCANCODE_A]) {
                scene.camera->lookfrom -= right * effective_speed;
                camera_moved = true;
            }
            if (key_state[SDL_SCANCODE_RIGHT] || key_state[SDL_SCANCODE_D]) {
                scene.camera->lookfrom += right * effective_speed;
                camera_moved = true;
            }
            if (key_state[SDL_SCANCODE_PAGEUP] || key_state[SDL_SCANCODE_E]) {
                scene.camera->lookfrom += up * effective_speed;
                camera_moved = true;
            }
            if (key_state[SDL_SCANCODE_PAGEDOWN] || key_state[SDL_SCANCODE_Q]) {
                scene.camera->lookfrom -= up * effective_speed;
                camera_moved = true;
            }

            if (camera_moved) {
                Vec3 dir = (scene.camera->lookat - scene.camera->lookfrom).normalize();
                scene.camera->lookat = scene.camera->lookfrom + dir * scene.camera->focus_dist;
                scene.camera->update_camera_vectors();
                last_camera_move_time = std::chrono::steady_clock::now();
                start_render = true;
                g_camera_dirty = true;  // Mark camera buffer for GPU update
            }
            // hareket durmu�sa foveation seviyesi b�y�t
            if (camera_moved_recently &&
                std::chrono::steady_clock::now() - last_camera_move_time > std::chrono::milliseconds(50)) {
                camera_moved_recently = false;

            }

        }

        bool wind_active = false; // Declared here for wider scope
        auto now = std::chrono::steady_clock::now();
        auto delta_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_camera_move_time).count();
        camera_moved_recently = (delta_ms < 50);
        /*if (rayhit && scene.initialized) {
            rayhit = false;
            start_render = true;
            ray = scene.camera->get_ray(u, v);
            if (scene.bvh->hit(ray, 0.00001f, 1e10f, hit_record)) {
                scene.camera->focus_dist = hit_record.t;

            }

            else {
                SCENE_LOG_INFO("No hit detected.");
            }
        }*/
        // New Render Logic
        if (scene.initialized) {

            // 1. Handle Animation Render Request
            // Prioritize this over interactive loop
            if (ui_ctx.render_settings.start_animation_render) {

                if (rendering_in_progress) {
                     // Already running something heavy, ignore new request
                     SCENE_LOG_WARN("Cannot start animation: Rendering already in progress.");
                     ui_ctx.render_settings.start_animation_render = false;
                     render_settings.start_animation_render = false;
                }
                else if (([&]() -> bool {
                    // [SOLID-MODE FIX] Switch to Rendered viewport mode FIRST and
                    // defer the actual animation launch by a few frames. The
                    // solid→rendered transition block (~line 3760 below) needs to
                    // run rebuildAccelerationStructure + updateGeometry +
                    // uploadHairToGPU + materials/world sync on the RT backend
                    // before the animation worker can safely call
                    // updateSceneGeometry — otherwise BLASes don't exist yet and
                    // createTLAS crashes inside the NVIDIA driver.
                    //
                    // [FRAME-0 POSE FIX] Also pre-pin the timeline to the
                    // sequence's start frame here. SceneUI::processAnimations
                    // reads scene.timeline.current_frame each UI frame and
                    // applies keyframes via mesh_cache — which correctly
                    // handles HittableInstance wrappers (calls
                    // cached.instance->setTransform after setting the
                    // underlying triangle's TransformHandle). The animation
                    // worker's updateAnimationState only iterates raw
                    // Triangle objects in scene.world.objects, so
                    // HittableInstance wrappers (default scene cube et al)
                    // are NOT updated by the worker on frame 0 — they keep
                    // whatever transform they had when the user clicked
                    // Render. By pinning the timeline to the start frame
                    // BEFORE the worker spawns, processAnimations evaluates
                    // and applies the start-frame pose to every object
                    // (HittableInstance included) during the countdown
                    // window. By the time the worker takes over, the scene
                    // is already at the correct pose and Vulkan's frame 0
                    // matches OptiX.
                    static int s_anim_mode_switch_countdown = 0;
                    static bool s_anim_timeline_pinned = false;
                    const int pin_frame = ui_ctx.render_settings.animation_start_frame;
                    auto pinTimelineToStart = [&]() {
                        // Pin BOTH scene.timeline AND TimelineWidget's internal
                        // current_frame. The widget's draw() writes its own
                        // current_frame back into scene.timeline.current_frame
                        // every UI iteration (line ~348), which would otherwise
                        // immediately overwrite our pin with the user's pre-render
                        // scrub position.
                        scene.timeline.current_frame = pin_frame;
                        ui.timeline.setCurrentFrame(pin_frame);
                    };
                    if (ui.viewport_settings.shading_mode != 2) {
                        SCENE_LOG_INFO("[Anim] Auto-switching viewport from shading_mode=" +
                                       std::to_string(ui.viewport_settings.shading_mode) +
                                       " to Rendered (2); deferring sequence launch until RT rebuild settles.");
                        ui.viewport_settings.shading_mode = 2;
                        s_anim_mode_switch_countdown = 4; // wait ~4 frames for transition block + rebuild
                        pinTimelineToStart();
                        s_anim_timeline_pinned = true;
                        return true; // hold off launch this frame
                    }
                    // Already in Rendered mode — still need to pin the timeline
                    // to the sequence start frame and give processAnimations one
                    // UI frame to apply the start-frame pose before the worker
                    // takes over. Otherwise frame 0's TLAS uses whatever pose the
                    // scene happened to be in (last user scrub / playback frame),
                    // because the worker's updateAnimationState misses
                    // HittableInstance wrappers.
                    if (!s_anim_timeline_pinned &&
                        scene.timeline.current_frame != pin_frame) {
                        SCENE_LOG_INFO("[Anim] Pinning timeline to start frame " +
                                       std::to_string(pin_frame) +
                                       " before launch; waiting one frame for processAnimations to settle.");
                        pinTimelineToStart();
                        s_anim_timeline_pinned = true;
                        s_anim_mode_switch_countdown = std::max(s_anim_mode_switch_countdown, 2);
                        return true; // wait for processAnimations to apply
                    }
                    // Re-pin every wait iteration so TimelineWidget's per-frame
                    // sync-back can't drift us back to the user's scrub position.
                    if (s_anim_mode_switch_countdown > 0) {
                        pinTimelineToStart();
                    }
                    if (s_anim_mode_switch_countdown > 0) {
                        s_anim_mode_switch_countdown--;
                        if (s_anim_mode_switch_countdown == 0) {
                            SCENE_LOG_INFO("[Anim] Mode-switch settle complete, sequence will launch next frame.");
                        }
                        return true; // still waiting
                    }
                    // Reset pin flag for next sequence run.
                    s_anim_timeline_pinned = false;
                    return false; // good to launch
                })()) {
                    // Hold start_animation_render set; re-enter next frame.
                }
                else {
                    // Start Animation
                    ui_ctx.render_settings.start_animation_render = false;
                    render_settings.start_animation_render = false;
                    rendering_in_progress = true; // Set block flag immediately
                    ui_ctx.is_animation_mode = true; // Enable animation mode for UI status bar
                    
                    // Reset stop flags for new render
                    rendering_stopped_cpu = false;
                    rendering_stopped_gpu = false;
                    
                    start_render = false; // Cancel any pending interactive render
                    
                    SCENE_LOG_INFO("Starting animation render...");
                    std::string output_folder = ui_ctx.render_settings.animation_output_folder;
                    if (output_folder.empty()) output_folder = "render_animation";
                    SCENE_LOG_INFO("Output folder set to: " + output_folder);

                    // Capture local copies of settings to avoid thread race
                    // Sequence render uses the SAME sampling controls as the
                    // interactive viewport: max_samples as the per-frame cap,
                    // plus the adaptive sampling threshold + min_samples. The
                    // old "final_render_samples" / "animation_samples_per_frame"
                    // duplicates have been retired — one set of sliders drives
                    // viewport, single-frame final, and sequence.
                    int anim_sample_count = ui_ctx.render_settings.max_samples;
                    if (anim_sample_count <= 0) anim_sample_count = 128; // Fallback
                    // Keep legacy fields in sync so any save-file / progress UI
                    // that still references them shows the active value.
                    ui_ctx.render_settings.animation_samples_per_frame = anim_sample_count;
                    ui_ctx.render_settings.final_render_samples = anim_sample_count;
                    int anim_sample_per_pass = sample_per_pass;
                    int anim_fps = ui_ctx.render_settings.animation_fps;
                    float anim_duration = ui_ctx.render_settings.animation_duration;
                    bool anim_use_denoiser = ui_ctx.render_settings.use_denoiser;
                    float anim_denoiser_blend = ui_ctx.render_settings.denoiser_blend_factor;
                    bool anim_use_gpu = isActiveRenderBackendGpu();
                    int anim_start_frame = ui_ctx.render_settings.animation_start_frame;
                    int anim_end_frame = ui_ctx.render_settings.animation_end_frame;
                    
                    // VALIDATION: Ensure valid frame range
                    if (anim_end_frame < anim_start_frame) {
                        anim_end_frame = anim_start_frame; // At least 1 frame
                    }
                    if (anim_end_frame == 0 && anim_start_frame == 0) {
                        // Both zero - check if scene has animation data
                        if (!scene.animationDataList.empty() && scene.animationDataList[0]) {
                            anim_start_frame = scene.animationDataList[0]->startFrame;
                            anim_end_frame = scene.animationDataList[0]->endFrame;
                            SCENE_LOG_INFO("Frame range auto-detected from animation file: " + std::to_string(anim_start_frame) + " - " + std::to_string(anim_end_frame));
                        } else {
                            anim_end_frame = 250; // Default fallback for a new/empty timeline
                            SCENE_LOG_WARN("No frame range set, using default 0-250");
                        }
                    }
                    
                    // Update UI with validated values for progress display
                    ui_ctx.render_settings.animation_start_frame = anim_start_frame;
                    ui_ctx.render_settings.animation_end_frame = anim_end_frame;
                    ui_ctx.render_settings.animation_total_frames = anim_end_frame - anim_start_frame + 1;
                    
                    SCENE_LOG_INFO("Animation render: Frames " + std::to_string(anim_start_frame) + " - " + std::to_string(anim_end_frame) + " (" + std::to_string(ui_ctx.render_settings.animation_total_frames) + " total) @ " + std::to_string(anim_sample_count) + " samples/frame");

                    // [SIM PRE-BAKE] If the scene has a live simulation, bake it to
                    // the sequence START frame on the MAIN thread, BEFORE the backend
                    // sync below, and force that sync to be a FULL rebuild. The
                    // worker would otherwise discover a structural mismatch on its
                    // very first frame (the viewport was parked on a DIFFERENT frame,
                    // so the InstanceManager particle/foam pools + SurfaceSDF volume
                    // were sized for that frame) and fire a destructive Vulkan
                    // rebuildAccelerationStructure — which tears down every BLAS and
                    // sets m_rtPipelineReady=false — at the exact moment the viewport→
                    // render transition is still settling, so the RT geometry briefly
                    // (sometimes persistently) vanishes. Doing the structural rebuild
                    // here, where the main thread is the sole backend owner, removes
                    // the race; the worker then finds start_frame already cached
                    // (restoreSimFrame hit) and its first frame is a no-op refit.
                    bool sim_prebaked = false;
                    if (anim_use_gpu && g_backend && scene.anySimulationRuntimeEnabled()) {
                        scene.bakeSimulationForRenderFrame(
                            anim_start_frame,
                            static_cast<float>(std::max(1, anim_fps)),
                            /*enable_rt_geometry*/ true);
                        sim_prebaked = true;
                    }

                    // [BACKEND-STATE FIX] Force a FULL rebuild only when we have a
                    // concrete reason — either an aborted previous animation left
                    // partial TLAS/BLAS state, or a backend swap left dirty flags
                    // cleared. Forcing a full rebuild unconditionally was destroying
                    // a healthy already-built RT backend (Vulkan's rebuild is a
                    // pending operation, and the worker would launch before it
                    // finished → stuck at 1% with vanished geometry).
                    //
                    // For all other cases (user simply pressed Render Sequence
                    // while in Rendered mode), the granular sync path below
                    // handles the normal dirty-flag-driven updates without
                    // touching healthy state.
                    if (anim_use_gpu && g_backend) {
                        const bool needs_full =
                            sim_prebaked || g_anim_backend_needs_full_rebuild.exchange(false);
                        if (needs_full) {
                            SCENE_LOG_INFO("[Anim] Forcing full RT backend rebuild (sim pre-bake / previous animation aborted or backend was swapped).");
                            (void)syncActiveRenderBackendScene(/*forceFullSync=*/true);
                        } else {
                            (void)syncActiveRenderBackendScene(/*forceFullSync=*/false);
                        }
                        // The pre-bake + full sync above already pushed the start-frame
                        // sim geometry to the backend. Clear the bridge's rebuild-pending
                        // flags so the worker's first frame doesn't redundantly tear the
                        // freshly-built AS down again.
                        if (sim_prebaked) {
                            extern bool g_optix_rebuild_pending;
                            extern bool g_vulkan_rebuild_pending;
                            extern bool g_gpu_refit_pending;
                            g_optix_rebuild_pending = false;
                            g_vulkan_rebuild_pending = false;
                            g_gpu_refit_pending = false;
                        }
                    }

                    // [VIEWPORT-DRIVEN SEQUENCE SAVE] Instead of the separate
                    // render_Animation worker (which ran slower than and diverged
                    // from the interactive viewport — foam/TLAS/rebuild differences),
                    // drive the sequence through the SAME fast interactive viewport
                    // render. The main-loop state machine (g_seq_save_*) scrubs each
                    // frame, lets it converge to the interactive render-panel quality
                    // (max_samples + adaptive noise threshold), saves it, then
                    // advances. Quality + denoiser come from the interactive settings.
                    g_seq_save_active = true;
                    g_seq_save_frame = anim_start_frame;
                    g_seq_save_end = anim_end_frame;
                    g_seq_save_dir = output_folder;
                    g_seq_save_denoise = anim_use_denoiser;

                    // Keep BOTH rendering_in_progress and is_animation_mode true so
                    // the existing UI shows the render status + the "Stop Anim"
                    // button (no new UI needed). The worker-path gates that normally
                    // key off (rendering_in_progress && is_animation_mode) —
                    // skip_backend_for_anim, render_owns_sim, render_owns_timeline,
                    // and the interactive-render block — are each additionally guarded
                    // with `&& !g_seq_save_active`, so during a viewport-driven save
                    // the backend stays live and the UI keeps driving the per-frame
                    // sim/animation scrub.
                    rendering_in_progress = true;
                    ui_ctx.is_animation_mode = true;
                    ui_ctx.render_settings.animation_render_locked = true;
                    rendering_stopped_gpu = false;
                    rendering_stopped_cpu = false;

                    // Timeline is already pinned to the start frame (pinTimelineToStart
                    // above). Mirror it into the progress fields and reset accumulation
                    // so frame one renders clean.
                    ui.timeline.setCurrentFrame(anim_start_frame);
                    scene.timeline.current_frame = anim_start_frame;
                    render_settings.animation_current_frame = anim_start_frame;
                    ui_ctx.render_settings.animation_current_frame = anim_start_frame;
                    if (g_backend) g_backend->resetAccumulation();
                    start_render = true;
                    SCENE_LOG_INFO("[SeqSave] Viewport-driven sequence save started: frames " +
                                   std::to_string(anim_start_frame) + " - " +
                                   std::to_string(anim_end_frame) + " -> " + output_folder);
                }
            }

           
            // ★★★★ A post-processing edit must reach a CONVERGED frame too.
            //
            // The post panel deliberately raises ONLY apply_tonemap and never a
            // render request — post must not reset accumulation (that rule is
            // right and stays). But the whole GPU render block below is gated on
            // start_render, so once accumulation converged nothing re-entered it,
            // and the backend's tonemap-only refresh path was never reached. The
            // display block further down then takes the `gpu_already_posted`
            // branch (a GPU backend is assumed to have baked post in already) and
            // just re-copies the STALE original_surface. Net effect: the edit
            // lands in the core, and the screen never moves.
            //
            // MEASURED 2026-09-04 over IPC, Vulkan RT, 128 samples, converged:
            //   exposure 0.82 -> 4.00, no render request : mean luma 121.433, and
            //                                              the JPEG was BYTE-IDENTICAL
            //   same edit + one render request           : mean luma 246.094
            //
            // This does NOT reset accumulation and does NOT add a sample: the
            // converged branch of renderProgressiveImpl services it as a
            // tonemap-only refresh (m_tonemapRefreshPending), which re-runs the
            // tonemap dispatch over the EXISTING accumulation and re-presents.
            if (apply_tonemap && isActiveRenderBackendGpu()) {
                start_render = true;
            }

            // ★★★ A denoiser edit must reach a CONVERGED frame too - same failure
            // as the post edit above. The denoise block runs only inside the
            // start_render block, and a converged backend re-presents nothing, so
            // an edit landed in RenderSettings while the screen kept the old
            // image. Measured 2026-10-26 over IPC: quality change on a converged
            // frame -> 0 denoise calls in 2.5 s. Turning the denoiser OFF is the
            // worse half: the surface still holds the denoised pixels, so it
            // looks like the switch does nothing. Detected here, not in the
            // panel or the API, so every writer gets it.
            {
                static uint64_t s_lastDenoiserSig = 0;
                static bool s_haveDenoiserSig = false;
                uint32_t blendBits = 0;
                std::memcpy(&blendBits, &render_settings.denoiser_blend_factor, sizeof(blendBits));
                const uint64_t sig =
                    (uint64_t(render_settings.use_denoiser) << 0) |
                    (uint64_t(render_settings.render_use_denoiser) << 1) |
                    (uint64_t(render_settings.timeline_use_denoiser) << 2) |
                    (uint64_t(render_settings.denoiser_mode) << 3) |
                    (uint64_t(render_settings.denoiser_quality) << 5) |
                    (uint64_t(blendBits) << 32);
                if (s_haveDenoiserSig && sig != s_lastDenoiserSig && isActiveRenderBackendGpu()) {
                    start_render = true;
                    if (g_backend) g_backend->requestPresentRefresh();
                }
                s_lastDenoiserSig = sig;
                s_haveDenoiserSig = true;
            }

            // Motion bounce profile. Camera motion is detected from the pose
            // itself, not from g_camera_dirty: that flag has several consumers
            // and whichever runs first clears it. Active = enabled and the pose
            // changed within motion_settle_ms. A flip wakes the render block,
            // whose change detection then applies the effective budget (and
            // resets accumulation) - including the flip back to the authored
            // budget after the camera stops on an otherwise idle viewport.
            {
                static Vec3 s_lastFrom, s_lastAt;
                static float s_lastFov = -1.0f;
                static auto s_lastMotion = std::chrono::steady_clock::time_point{};
                const auto now = std::chrono::steady_clock::now();
                if (scene.camera) {
                    const Camera& c = *scene.camera;
                    const bool moved = s_lastFov >= 0.0f &&
                        (c.lookfrom.x != s_lastFrom.x || c.lookfrom.y != s_lastFrom.y ||
                         c.lookfrom.z != s_lastFrom.z || c.lookat.x != s_lastAt.x ||
                         c.lookat.y != s_lastAt.y || c.lookat.z != s_lastAt.z ||
                         c.vfov != s_lastFov);
                    if (moved) s_lastMotion = now;
                    s_lastFrom = c.lookfrom;
                    s_lastAt = c.lookat;
                    s_lastFov = c.vfov;
                }
                rtapi::updateRealtimeDenoiserPolicy(
                    s_lastMotion != std::chrono::steady_clock::time_point{} &&
                    now - s_lastMotion < std::chrono::milliseconds(150),
                    render_settings.is_final_render_mode);
                const bool active = render_settings.motion_profile_enabled &&
                    s_lastMotion != std::chrono::steady_clock::time_point{} &&
                    now - s_lastMotion < std::chrono::milliseconds(std::max(0, render_settings.motion_settle_ms));
                if (active != render_settings.motion_profile_active) {
                    render_settings.motion_profile_active = active;
                    if (isActiveRenderBackendGpu()) start_render = true;
                }
            }

            // Motion AOV options -> every Vulkan device. Pushed on change and
            // whenever a backend object is replaced (rebuild, device recovery).
            {
                static Backend::IBackend* s_motionRender = nullptr;
                static Backend::IBackend* s_motionViewport = nullptr;
                static int s_motionSig = -1;
                const int sig = (render_settings.motion_aov_enabled ? 1 : 0) |
                                (render_settings.motion_halton_jitter ? 2 : 0);
                Backend::IBackend* rb = g_backend.get();
                Backend::IBackend* vb = g_viewport_backend.get();
                if (sig != s_motionSig || rb != s_motionRender || vb != s_motionViewport) {
                    for (Backend::IBackend* b : {rb, vb}) {
                        if (auto* vk = dynamic_cast<Backend::VulkanBackendAdapter*>(b))
                            vk->setMotionAovOptions(render_settings.motion_aov_enabled,
                                                    render_settings.motion_halton_jitter);
                    }
                    if (sig != s_motionSig && s_motionSig >= 0 && isActiveRenderBackendGpu()) start_render = true;
                    s_motionSig = sig;
                    s_motionRender = rb;
                    s_motionViewport = vb;
                }
            }

            // 2. Handle Interactive Render (One Frame / Progressive)
            // ONLY if no background rendering is happening
            if (start_render && Viewport::allowGpuWork(
                    ui.viewport_settings.shading_mode == 0,
                    (SDL_GetWindowFlags(window) & SDL_WINDOW_INPUT_FOCUS) != 0,
                    (SDL_GetWindowFlags(window) & SDL_WINDOW_MINIMIZED) == 0,
                    g_seq_save_active, rtapi::viewportCaptureEnabled())) {
                 // CRITICAL INVARIANT:
                 // rendering_in_progress may remain true in some non-animation GPU flows.
                 // Only block interactive rendering while a WORKER animation render is
                 // active. A viewport-driven sequence save (g_seq_save_active) renders
                 // THROUGH this exact path, so it must NOT be blocked here.
                 if (rendering_in_progress && ui_ctx.is_animation_mode && !g_seq_save_active) {
                     // Block interactive render only while animation render thread is active
                     start_render = false;
                 }
                 else {
                     // Safe to start new render
                     did_render_this_frame = true;
                     start_render = false;

                     // Reset stop flags for new render — but NOT during a viewport
                     // driven sequence save: its "Stop Anim" sets these and the
                     // sequence state machine consumes them to cancel; resetting here
                     // every render iteration would swallow the cancel.
                     if (!g_seq_save_active) {
                         rendering_stopped_cpu = false;
                         rendering_stopped_gpu = false;
                     }// --- Animation State Update ---
                    float fps = static_cast<float>(ui_ctx.render_settings.animation_fps);
                    if (fps <= 0.0f) fps = 24.0f;
                    int start_f = ui_ctx.render_settings.animation_start_frame;
                    int current_f = ui_ctx.render_settings.animation_playback_frame;
                    float time = Game::studioPlayerAnimationTime((current_f - start_f) / fps);

                    // Allow GPU render path when:
                    // 1. A GPU backend is actually active, OR
                    // 2. Viewport is in Solid/Matcap mode and Vulkan raster backend is active
                    Backend::IBackend* activeViewportBackend = getActiveViewportBackendForShading(ui.viewport_settings.shading_mode);
                    const bool backendIsOptix = (dynamic_cast<Backend::OptixBackend*>(g_backend.get()) != nullptr);
                    const bool backendIsVulkan = (dynamic_cast<Backend::VulkanBackendAdapter*>(g_backend.get()) != nullptr);
                    auto* activeViewportRasterBackend = dynamic_cast<Backend::IViewportBackend*>(activeViewportBackend);
                    const bool activeViewportHasRasterBackend = (activeViewportRasterBackend != nullptr);
                    const Backend::ViewportMode requestedViewportMode =
                        viewportModeFromShadingMode(ui.viewport_settings.shading_mode);
                    const bool backendSupportsRequestedViewport =
                        activeViewportBackend && activeViewportBackend->supportsViewportMode(requestedViewportMode);
                    const bool vulkanRasterActive = isVulkanInteractiveViewportActive(
                        activeViewportHasRasterBackend,
                        ui.viewport_settings.shading_mode);
                    const bool pendingBackendSceneSync =
                        g_geometry_dirty ||
                        g_materials_dirty ||
                        g_texture_pool_dirty ||
                        g_gas_volumes_dirty ||
                        g_world_dirty ||
                        g_lights_dirty ||
                        g_camera_dirty;
                    // g_needs_optix_sync is also used by lightweight runtime updates
                    // (timeline/water/wind). Only upgrade it to a full backend scene
                    // sync when real scene dirty flags are still pending.
                    if (g_backend &&
                        g_needs_optix_sync.load(std::memory_order_acquire) &&
                        pendingBackendSceneSync &&
                        !g_optix_rebuilding &&
                        !g_optix_rebuild_in_progress.load(std::memory_order_acquire) &&
                        !(backendIsOptix && g_optix_rebuild_pending) &&
                        !render_settings.backend_changed &&
                        !ui_ctx.render_settings.backend_changed &&
                        (backendIsOptix || backendIsVulkan) &&
                        activeViewportBackend == g_backend.get()) {
                        (void)syncActiveRenderBackendScene();
                    }
                    // The sync above never runs while a raster view is on screen, so a request to
                    // empty the texture pools stayed open and every material upload served it again.
                    else if (g_texture_pool_dirty && vulkanRasterActive && !g_optix_rebuilding &&
                             !g_optix_rebuild_in_progress.load(std::memory_order_acquire)) {
                        ray_renderer.updateBackendMaterials(scene);
                        g_materials_dirty = false;
                    }

                    // Material State Field bridge. Deliberately OUTSIDE every dirty
                    // gate: the burn/heat mask changes on each simulated step and
                    // belongs to the sim runtime, not to the scene, so none of the
                    // g_*_dirty flags above ever describe it. It used to hang off
                    // the world-dirty gate, which closes as soon as the world stops
                    // changing — that is, precisely while an object is burning.
                    if (auto* msfBackend =
                            dynamic_cast<Backend::VulkanBackendAdapter*>(g_backend.get())) {
                        syncMaterialStateFieldMasks(scene, msfBackend);
                    }
                    // Phase 6c: connected melt surface flow. Driven from the same
                    // per-frame, sim-state-driven point as the mask upload rather
                    // than from a step site: a timeline scrub restores `melt`
                    // WITHOUT stepping, and geometry hung off a step site would
                    // stay un-melted until playback resumed — the same trap the
                    // mask hit in Phase 3c/4b. Both halves of "show this frame's
                    // melt" now happen together, so shading and shape agree.
                    scene.applyMeltDisplacement();

                    if (ui.viewport_settings.shading_mode != 2 &&
                        !vulkanRasterActive &&
                        !backendSupportsRequestedViewport) {
                        static uint32_t lastUnsupportedViewportWarnMs = 0;
                        const uint32_t nowMs = SDL_GetTicks();
                        ui.viewport_settings.shading_mode = 2;
                        if (nowMs - lastUnsupportedViewportWarnMs > 3000) {
                            ui.addViewportMessage(
                                "Selected viewport mode is not supported by the active backend. Switched to Rendered mode.",
                                3.0f,
                                ImVec4(1.0f, 0.75f, 0.25f, 1.0f));
                            lastUnsupportedViewportWarnMs = nowMs;
                        }
                    }
                    if (backendIsOptix || backendIsVulkan || vulkanRasterActive) {
                        if (render_settings.backend_changed || ui_ctx.render_settings.backend_changed) {
                            SDL_Delay(1);
                            continue;
                        }
                        if (g_backend_switch_cooldown_frames > 0) {
                            --g_backend_switch_cooldown_frames;
                            SDL_Delay(1);
                            continue;
                        }
                        // ============ SYNCHRONOUS GPU RENDER (No Thread) ============
                        // Each pass is ~10-50ms for 1 sample, fast enough for UI
                        
                        // [FIX] Skip ALL GPU state updates and rendering when animation render
                        // thread is using the same backend — concurrent Vulkan/GPU access causes
                        // contention, freezes, and T-pose artifacts.
                        // !g_seq_save_active: a viewport-driven sequence save keeps
                        // both anim flags set for the UI but renders THROUGH this very
                        // viewport path — it must NOT be treated as a worker owning
                        // the backend (that skipped the render → CPU spin, no output).
                        const bool anim_owns_backend = rendering_in_progress && ui_ctx.is_animation_mode
                            && !g_seq_save_active
                            && g_backend && (activeViewportBackend == g_backend.get());
                        if (anim_owns_backend) {
                            // Animation thread owns the GPU backend — skip viewport render this frame.
                            // UI stays responsive, animation preview is updated via animation_preview_buffer.
                            SDL_Delay(1);
                        }
                        else {

                        bool geometry_updated = false;
                        const bool has_file_animations = RigAuthoring::needsFileAnimationEvaluation(scene);
                        bool force_bind_pose = (ui.show_hair_tab && ui.active_properties_tab == 8);
                        const bool should_update_animation = has_file_animations ||
                            autonomous_anim_graph_playing ||
                            force_bind_pose;
                        const bool hairRaster=should_update_animation&&activeViewportHasRasterBackend&&activeViewportBackend!=g_backend.get()&&!force_bind_pose&&!ui.isAnyViewportToolActive();
                        const bool hairRt=should_update_animation&&timeline_playing&&activeViewportBackend==g_backend.get()&&dynamic_cast<Backend::VulkanBackendAdapter*>(activeViewportBackend)&&!force_bind_pose&&!ui.isAnyViewportToolActive();
                        Hair::RasterPoseHandoff::Scope hairPoseHandoff(hairRaster||hairRt,hairRaster&&timeline_playing,hairRt);
                        if (should_update_animation) {
                            RTPERF_FRAME_SCOPE("loop.scene_update");
                            auto* vkAuthor=dynamic_cast<Backend::VulkanBackendAdapter*>(activeViewportBackend);
                            auto* vkDevice=vkAuthor?vkAuthor->getVulkanDevice():nullptr;
                            hairPoseHandoff.frame.physicsDevice=vkDevice;
                            RigAuthoring::AuthoringGpuScope authorGpu(vkDevice&&vkDevice->isInitialized()&&vkDevice->hasSkinningPipeline()&&!force_bind_pose&&!ui.isAnyViewportToolActive());
                            geometry_updated = ray_renderer.updateAnimationState(scene, time, false, force_bind_pose);
                        }

                        // WIND ANIMATION (Independent of FBX animations)
                        // Checks if any InstanceGroup has wind enabled and updates matrices
                        static float last_wind_time = -1.0f;
                        

                        // Playtest: wind follows the game clock every frame like the
                        // Player (RuntimeFrameStep), not only while the timeline plays.
                        if ((should_update_animation || (timeline_playing && timeline_drives_wind) ||
                             Game::playtestActive()) &&
                            std::abs(time - last_wind_time) > 0.001f) {
                            FoliageWindUpdateStats wind_stats = ray_renderer.updateWind(scene, time);
                            wind_active = wind_stats.any_cpu_update || wind_stats.gpu_deform_applied;
                            
                            if (wind_active) {
                                // geometry_updated = true; // REMOVED: Managed by updateWind (Direct Instance Update + Refit)
                                // This prevents expensive updateTLASGeometry (BLAS Rebuild/Skinning) for simple wind sway
                            }
                            last_wind_time = time;
                        }
                        
                        if (geometry_updated) {
                            // SKINNING FIX: File-based animations may include skinning which deforms vertices.
                            // updateGeometry() in TLAS mode only updates matrices (transforms).
                            // For skinning, we need updateTLASGeometry() which rebuilds BLAS with new vertex data.
                            if (activeViewportBackend && activeViewportBackend == g_backend.get()) {
                                // Pass Calculated Bone Matrices for GPU Skinning
                                activeViewportBackend->updateSceneGeometry(scene.world.objects, ray_renderer.finalBoneMatrices);
                            }
                            // Solid/Matcap mode: update raster viewport skinning directly
                            // (don't use g_vulkan_rebuild_pending — that calls buildRasterGeometry
                            //  which uploads base-pose vertices and destroys skinning state)
                            if (activeViewportHasRasterBackend && activeViewportBackend != g_backend.get()) {
                                if (activeViewportRasterBackend) {
                                    activeViewportRasterBackend->syncRasterInstanceTransforms(scene.world.objects);
                                    if (!ray_renderer.finalBoneMatrices.empty()) {
                                        activeViewportRasterBackend->syncRasterSkinnedVertices(
                                            scene.world.objects, ray_renderer.finalBoneMatrices);
                                    }
                                }
                            }

                            
                            // Geometry change implies all buffers need refresh
                            g_camera_dirty = true;
                            g_lights_dirty = true;
                            markWorldDirty();
                        }

                        if(hairPoseHandoff.finish())ray_renderer.uploadHairToGPU(); // after same-frame skinning; otherwise CPU pose fallback
                        hairPoseHandoff.close();

                        // OPTIMIZATION: Only update GPU buffers when data has changed
                        // [CAMERA SYNC FIX] Force sync every frame if camera shake is enabled to allow real-time animation
                        bool needs_camera_sync = g_camera_dirty || (scene.camera && (scene.camera->enable_camera_shake));
                        if (needs_camera_sync && scene.camera) {
                            if (activeViewportBackend) {
                                activeViewportBackend->syncCamera(*scene.camera);
                                // Vulkan already resets in setCamera(), but OptiX needs explicit reset
                                // This ensures GPU accumulation buffer is cleared when camera/exposure changes
                                activeViewportBackend->resetAccumulation();
                            }
                            Vec3 dir = (scene.camera->lookat - scene.camera->lookfrom).normalize();
                            yaw = atan2f(dir.z, dir.x) * 180.0f / 3.14159265f;
                            pitch = asinf(dir.y) * 180.0f / 3.14159265f;
                            
                            // Set camera Y for volumetric cloud parallax
                            ray_renderer.world.setCameraY(scene.camera->lookfrom.y);
                            g_camera_dirty = false;
                        }
                        // Always call setLights when lights are dirty, even if the list
                        // is empty. This allows backends to clear GPU-side light state
                        // (e.g., the Nishita sun stored in WorldData) when the user
                        // deletes the last directional light.
                        if (g_lights_dirty) {
                            if (activeViewportBackend) {
                                activeViewportBackend->setLights(scene.lights);
                            }
                            g_lights_dirty = false;
                        }

                        if (g_gas_volumes_dirty) {
                            // Rendered consumes volumes through g_backend. Every
                            // interactive raster mode consumes the NanoVDB table
                            // through the shared native SurfaceSDF pass.
                            const bool nativeSdfRasterActive =
                                activeViewportBackend &&
                                isInteractiveViewportShadingMode(
                                    ui.viewport_settings.shading_mode) &&
                                g_native_surface_sdf_viewport_available;
                            if (activeViewportBackend &&
                                (activeViewportBackend == g_backend.get() ||
                                 nativeSdfRasterActive)) {
                                // A particle pool/source can change TLAS topology in
                                // the same tick that a gas flow source publishes its
                                // first volume. Do not build the Vulkan volume SSBO
                                // against the OLD TLAS customIndex order immediately
                                // before the deferred full rebuild. The rebuild block
                                // below first creates the final TLAS and then performs
                                // the volume sync, giving geometry and volume slots one
                                // atomic publication point.
                                const bool defer_for_vulkan_topology =
                                    backendIsVulkan && g_vulkan_rebuild_pending;
                                if (!defer_for_vulkan_topology) {
                                    ray_renderer.updateBackendGasVolumes(scene);
                                    activeViewportBackend->resetAccumulation();
                                    // Clear only after the RT backend actually consumed
                                    // the update. In Solid/Matcap the active viewport
                                    // backend is the raster adapter, not g_backend; the
                                    // old unconditional clear silently dropped an empty
                                    // cache-miss frame's dense-content gate. Returning to
                                    // Vulkan RT then reused the previous active volume
                                    // SSBO slot and rendered the domain as a black box.
                                    g_gas_volumes_dirty = false;
                                } else if (nativeSdfRasterActive) {
                                    // The dormant Rendered backend cannot accept a
                                    // volume table until its pending TLAS rebuild
                                    // establishes the final customIndex order. The
                                    // separate raster device has no such dependency:
                                    // publish the live SDF frame there now. The
                                    // pending Vulkan rebuild remains the Rendered
                                    // backend's durable synchronization obligation.
                                    WorldData wd = ray_renderer.world.getGPUData();
                                    VolumetricRenderer::syncVolumetricData(
                                        scene, activeViewportBackend, &wd);
                                    activeViewportBackend->resetAccumulation();
                                    g_gas_volumes_dirty = false;
                                }
                            }
                        }

                        static int last_timeline_lut_update_frame = std::numeric_limits<int>::min();
                        const int timeline_lut_interval_frames =
                            std::max(1, std::max(1, render_settings.animation_fps) / 6);
                        const bool nishitaWorldActive =
                            ray_renderer.world.getMode() == WORLD_MODE_NISHITA;
                        const bool allowTimelineLUTUpdate =
                            nishitaWorldActive &&
                            timeline_playing &&
                            ray_renderer.world.needsLUTUpdate() &&
                            std::abs(ui.timeline.getCurrentFrame() - last_timeline_lut_update_frame) >= timeline_lut_interval_frames;
                        const bool allowImmediateVulkanLUTUpdate =
                            nishitaWorldActive &&
                            timeline_playing &&
                            ray_renderer.world.needsLUTUpdate() &&
                            dynamic_cast<Backend::VulkanBackendAdapter*>(activeViewportBackend) != nullptr;

                        // Interactive raster shares the graphics/compute queue
                        // with its asynchronous presentation ring. Rebuilding a
                        // SkyView LUT for every mouse event starves those slots
                        // and can force a synchronous presentation fallback.
                        // Keep lightweight world-buffer edits immediate, but
                        // bound expensive LUT generation to about 15 Hz.
                        static uint32_t last_interactive_lut_update_ms = 0;
                        const uint32_t world_sync_now_ms = SDL_GetTicks();
                        const bool interactiveRasterLutPending =
                            vulkanRasterActive &&
                            nishitaWorldActive &&
                            !timeline_playing &&
                            ray_renderer.world.needsLUTUpdate();
                        const bool interactiveRasterLutDue =
                            !interactiveRasterLutPending ||
                            last_interactive_lut_update_ms == 0 ||
                            world_sync_now_ms - last_interactive_lut_update_ms >= 66u;

                        // ★★★★ Bu kapi VIEWPORT backend'ini besler. Hedef
                        //   `g_backend`'in KENDISI ise (Rendered modu) tuketilen
                        //   bayrak render bayragidir; ayri bir raster adapter'i
                        //   ise viewport bayragi. Eskiden ikisi de `g_world_dirty`
                        //   idi ve `syncActiveRenderBackendScene` bayragi ONCE
                        //   yutunca raster viewport dunyayi HIC almiyordu --
                        //   HDRI'da arka plan duz renge dusuyordu.
                        const bool viewportTargetIsRenderBackend =
                            (activeViewportBackend == g_backend.get());
                        bool& viewportWorldDirty = viewportTargetIsRenderBackend
                            ? g_world_dirty : g_viewport_world_dirty;

                        if (viewportWorldDirty ||
                            (nishitaWorldActive && !timeline_playing && ray_renderer.world.needsLUTUpdate()) ||
                            allowTimelineLUTUpdate ||
                            allowImmediateVulkanLUTUpdate) {
                            if (activeViewportBackend) {
                                const bool hadPendingLUT = ray_renderer.world.needsLUTUpdate();
                                if (interactiveRasterLutPending && !interactiveRasterLutDue) {
                                    // setWorldData uploads current sun/fog/etc.
                                    // without regenerating an already-ready LUT;
                                    // World keeps lut_dirty armed for the due tick.
                                    // ★ Ama ortam dokusu bir LUT DEGIL: bayrak
                                    //   kirliyse tam govdeyi kosturmak sart,
                                    //   yoksa HDRI dokusu bu ucuz dala takilip
                                    //   hicbir zaman yuklenmez.
                                    if (viewportWorldDirty) {
                                        syncWorldDataToBackend(activeViewportBackend, false);
                                    }
                                } else {
                                    syncWorldDataToBackend(activeViewportBackend);
                                }
                                if (hadPendingLUT && !ray_renderer.world.needsLUTUpdate() && timeline_playing) {
                                    last_timeline_lut_update_frame = ui.timeline.getCurrentFrame();
                                }
                                if (hadPendingLUT && !ray_renderer.world.needsLUTUpdate() &&
                                    interactiveRasterLutPending) {
                                    last_interactive_lut_update_ms = world_sync_now_ms;
                                }
                            }
                            viewportWorldDirty = false;
                        }


                        static std::vector<uint32_t> framebuffer;
                        if (framebuffer.size() != (size_t)image_width * image_height) {
                            framebuffer.resize((size_t)image_width * image_height);
                        }
                        
                        // Single pass render (1 sample) - fast, no UI blocking
                        auto sample_start = std::chrono::high_resolution_clock::now();
                        if (activeViewportBackend) {
                            static Backend::IBackend* last_backend = nullptr;
                            static int last_w = -1, last_h = -1, last_max = -1, last_min = -1, last_bounces = -1, last_diffuse_bounces = -1, last_transmission_bounces = -1;
                            static bool last_adaptive = false;
                            static float last_threshold = -1.0f;
                            static bool last_caustics = false, last_caustics_debug = false;
                            static int last_caustics_photons = -1;
                            static float last_caustics_cell = -1.0f, last_caustics_energy = -1.0f;
                            static bool last_caustics_volumetric = false, last_caustics_vol_debug = false;
                            static float last_caustics_vol_strength = -1.0f;
                            static bool last_caustics_vol_direct = false;
                            static float last_caustics_vol_noise = -1.0f;
                            static int last_debug_view = -1;
                            static float last_debug_exposure = -1.0f;
                            static float last_debug_overlay = -1.0f;
                            // ★★★★★ 2026-09-14: `realtime_taa`/`realtime_dof_*` UNUTULMUSTU. Checkbox
                            //   kapatinca `render_settings.realtime_taa` degisiyordu ama bu deger asagidaki
                            //   karsilastirmada YOKTU, yani baska hicbir sey degismedikce setRenderParams
                            //   bir daha cagrilmiyordu ve backend'deki m_taaEnabled eski degerinde donuyordu.
                            //   Belirti: "kapatsam da aktif kalir gibi" -- cunku ONE KEZ acildiktan sonra
                            //   kapatmak, o gorunmez listede olmadigi icin hic iletilmiyordu.
                            static bool last_taa = true;
                            static int last_taa_samples = -1;
                            static bool last_dof = true;
                            static float last_dof_max_coc = -1.0f;
                            static int last_dof_max_taps = -1;
                            static int last_rr_start_bounce = -1;
                            int current_max = render_settings.is_final_render_mode ? render_settings.final_render_samples : render_settings.max_samples;
                            // Effective bounce budget: the motion profile replaces the
                            // authored one while active (render_settings.max_bounces etc.
                            // are never overwritten). A flip of motion_profile_active is
                            // a budget change here, so the backend resets accumulation.
                            const bool motion_budget = render_settings.motion_profile_active;
                            const int eff_max_bounces = motion_budget ? render_settings.motion_max_bounces
                                                                      : render_settings.max_bounces;
                            const int eff_diffuse_bounces = motion_budget ? render_settings.motion_diffuse_bounces
                                                                          : render_settings.diffuse_bounces;
                            const int eff_transmission_bounces = motion_budget ? render_settings.motion_transmission_bounces
                                                                               : render_settings.transmission_bounces;

                            if (activeViewportBackend != last_backend ||
                                image_width != last_w || image_height != last_h ||
                                current_max != last_max ||
                                render_settings.min_samples != last_min ||
                                eff_max_bounces != last_bounces ||
                                eff_diffuse_bounces != last_diffuse_bounces ||
                                eff_transmission_bounces != last_transmission_bounces ||
                                render_settings.rr_start_bounce != last_rr_start_bounce ||
                                render_settings.use_adaptive_sampling != last_adaptive ||
                                std::abs(render_settings.variance_threshold - last_threshold) > 0.0001f ||
                                render_settings.caustics_enabled != last_caustics ||
                                render_settings.caustics_debug != last_caustics_debug ||
                                render_settings.caustics_photons != last_caustics_photons ||
                                std::abs(render_settings.caustics_cell_size - last_caustics_cell) > 1e-5f ||
                                std::abs(render_settings.caustics_energy - last_caustics_energy) > 1e-5f ||
                                render_settings.caustics_volumetric != last_caustics_volumetric ||
                                render_settings.caustics_vol_debug != last_caustics_vol_debug ||
                                std::abs(render_settings.caustics_vol_strength - last_caustics_vol_strength) > 1e-5f ||
                                render_settings.caustics_vol_direct != last_caustics_vol_direct ||
                                std::abs(render_settings.caustics_vol_noise - last_caustics_vol_noise) > 1e-5f ||
                                render_settings.debug_view != last_debug_view ||
                                std::abs(render_settings.debug_exposure - last_debug_exposure) > 1e-5f ||
                                std::abs(render_settings.debug_overlay - last_debug_overlay) > 1e-5f ||
                                render_settings.realtime_taa != last_taa ||
                                render_settings.realtime_taa_samples != last_taa_samples ||
                                render_settings.realtime_depth_of_field != last_dof ||
                                std::abs(render_settings.realtime_dof_max_coc - last_dof_max_coc) > 1e-5f ||
                                render_settings.realtime_dof_max_taps != last_dof_max_taps)
                            {
                                Backend::RenderParams rp = {};
                                rp.imageWidth = image_width;
                                rp.imageHeight = image_height;
                                rp.samplesPerPixel = current_max;
                                rp.minSamples = render_settings.min_samples;
                                rp.maxBounces = std::max(1, eff_max_bounces);
                                rp.diffuseBounces = std::clamp(eff_diffuse_bounces, 1, rp.maxBounces);
                                rp.transmissionBounces = std::clamp(eff_transmission_bounces, 1, rp.maxBounces);
                                rp.rrStartBounce = render_settings.rr_start_bounce;
                                rp.useAdaptiveSampling = render_settings.use_adaptive_sampling;
                                rp.adaptiveThreshold = render_settings.variance_threshold;
                                rp.causticsEnabled = render_settings.caustics_enabled;
                                rp.causticsDebug = render_settings.caustics_debug;
                                rp.causticsPhotons = render_settings.caustics_photons;
                                rp.causticsCellSize = render_settings.caustics_cell_size;
                                rp.causticsEnergy = render_settings.caustics_energy;
        rp.causticsVolumetric = render_settings.caustics_volumetric;
        rp.causticsVolDebug = render_settings.caustics_vol_debug;
        rp.causticsVolStrength = render_settings.caustics_vol_strength;
        rp.causticsVolDirect = render_settings.caustics_vol_direct;
        rp.causticsVolNoise = render_settings.caustics_vol_noise;
        rp.debugView = render_settings.debug_view;
        rp.realtimeDepthOfField = render_settings.realtime_depth_of_field;
        rp.realtimeTaa = render_settings.realtime_taa;
        rp.realtimeTaaSamples = render_settings.realtime_taa_samples;
        rp.realtimeDofMaxCoC = render_settings.realtime_dof_max_coc;
        rp.realtimeDofMaxTaps = render_settings.realtime_dof_max_taps;
        rp.debugExposure = render_settings.debug_exposure;
        rp.debugOverlay = render_settings.debug_overlay;
                                // ★★ NEDENI `last_*` guncellenmeden ONCE topla, yoksa
                                //    hepsi esitlenmis olur ve alet bos doner.
                                {
                                    std::string why;
                                    auto add = [&why](const char* n){ if(!why.empty()) why += ","; why += n; };
                                    if (activeViewportBackend != last_backend) add("backend");
                                    if (image_width != last_w || image_height != last_h) add("size");
                                    if (current_max != last_max) add("max_samples");
                                    if (render_settings.min_samples != last_min) add("min_samples");
                                    if (eff_max_bounces != last_bounces) add("max_bounces");
                                    if (eff_diffuse_bounces != last_diffuse_bounces) add("diffuse_bounces");
                                    if (eff_transmission_bounces != last_transmission_bounces) add("transmission_bounces");
                                    if (render_settings.rr_start_bounce != last_rr_start_bounce) add("rr_start_bounce");
                                    if (render_settings.use_adaptive_sampling != last_adaptive) add("adaptive");
                                    if (std::abs(render_settings.variance_threshold - last_threshold) > 0.0001f) add("variance_threshold");
                                    if (render_settings.caustics_enabled != last_caustics) add("caustics");
                                    if (render_settings.debug_view != last_debug_view) add("debug_view");
                                    if (std::abs(render_settings.debug_exposure - last_debug_exposure) > 1e-5f) add("debug_exposure");
                                    if (std::abs(render_settings.debug_overlay - last_debug_overlay) > 1e-5f) add("debug_overlay");
                                    if (render_settings.realtime_taa != last_taa) add("realtime_taa");
                                    if (render_settings.realtime_taa_samples != last_taa_samples) add("realtime_taa_samples");
                                    if (render_settings.realtime_depth_of_field != last_dof) add("realtime_dof");
                                    if (std::abs(render_settings.realtime_dof_max_coc - last_dof_max_coc) > 1e-5f) add("realtime_dof_max_coc");
                                    if (render_settings.realtime_dof_max_taps != last_dof_max_taps) add("realtime_dof_max_taps");
                                    if (why.empty()) why = "(karsilastirma disi bir alan)";
                                    g_set_render_params_reason = why;
                                    g_set_render_params_calls.fetch_add(1, std::memory_order_acq_rel);
                                }
                                activeViewportBackend->setRenderParams(rp);

                                last_backend = activeViewportBackend;
                                last_w = image_width;
                                last_h = image_height;
                                last_max = current_max;
                                last_min = render_settings.min_samples;
                                last_bounces = eff_max_bounces;
                                last_diffuse_bounces = eff_diffuse_bounces;
                                last_transmission_bounces = eff_transmission_bounces;
                                last_rr_start_bounce = render_settings.rr_start_bounce;
                                last_adaptive = render_settings.use_adaptive_sampling;
                                last_threshold = render_settings.variance_threshold;
                                last_caustics = render_settings.caustics_enabled;
                                last_caustics_debug = render_settings.caustics_debug;
                                last_caustics_photons = render_settings.caustics_photons;
                                last_caustics_cell = render_settings.caustics_cell_size;
                                last_caustics_energy = render_settings.caustics_energy;
                                last_caustics_volumetric = render_settings.caustics_volumetric;
                                last_caustics_vol_debug = render_settings.caustics_vol_debug;
                                last_caustics_vol_strength = render_settings.caustics_vol_strength;
                                last_caustics_vol_direct = render_settings.caustics_vol_direct;
                                last_caustics_vol_noise = render_settings.caustics_vol_noise;
                                last_debug_view = render_settings.debug_view;
                                last_debug_exposure = render_settings.debug_exposure;
                                last_debug_overlay = render_settings.debug_overlay;
                                // ★★★★★ 2026-09-17: BU BES SATIR EKSIKTI, ve eksikligi
                                //   2026-09-14'te bu alanlar karsilastirmaya EKLENIRKEN
                                //   dogdu. `last_taa_samples`/`last_dof_max_coc`/
                                //   `last_dof_max_taps` -1 baslatilip bir daha hic
                                //   yazilmadigi icin karsilastirma HER KARE "degisti"
                                //   diyordu -> setRenderParams her kare -> OptiX'te
                                //   resetBuffers() her kare -> birikim tamponu her kare
                                //   sifirlaniyordu. Belirti OptiX'te goruldu ama kapi
                                //   backend'den BAGIMSIZ: her kare bosuna is yapiliyordu.
                                //
                                //   ★★★ Ders: bir degisim karsilastirmasina alan eklemek
                                //   IKI yer degistirir. Yalnizca birini yapmak hata
                                //   vermez -- kapi ya hic acilmaz (eski hata) ya da hic
                                //   kapanmaz (bu hata). Ikisi de sessizdir.
                                last_taa = render_settings.realtime_taa;
                                last_taa_samples = render_settings.realtime_taa_samples;
                                last_dof = render_settings.realtime_depth_of_field;
                                last_dof_max_coc = render_settings.realtime_dof_max_coc;
                                last_dof_max_taps = render_settings.realtime_dof_max_taps;
                            }
                        }
                        // Enter GPU render block when selected engine is GPU OR when
                        // Vulkan raster pipeline is active for Solid/Matcap viewport
                        if (backendIsOptix || backendIsVulkan || vulkanRasterActive) {
                             static bool logged_gpu = false;
                             if (!logged_gpu) { SCENE_LOG_INFO("[DEBUG] Entering GPU Render block"); logged_gpu = true; }
                            // Check if we are playing animation
                            int loop_count = 1;
                            const Backend::ViewportMode viewportMode =
                                viewportModeFromShadingMode(ui.viewport_settings.shading_mode);
                            // Track viewport mode globally so solid→rendered transition is
                            // detected even when activeViewportBackend changes between modes
                            // (e.g. Vulkan raster in Solid → OptiX in Rendered).
                            static Backend::ViewportMode s_prevGlobalViewportMode = Backend::ViewportMode::Rendered;
                            // The active backend runs its own side effects (destroyInteractive,
                            // topology_dirty, resetAccumulation). Its setViewportMode body also
                            // propagates the value to Core::RenderStateManager so inactive
                            // backends can observe the authoritative mode passively.
                            if (activeViewportBackend) {
                                activeViewportBackend->setViewportMode(viewportMode);
                            }
                            // Switching solid/matcap → rendered: trigger rebuild for the
                            // active render backend so updated transforms are synced.
                            if (s_prevGlobalViewportMode != Backend::ViewportMode::Rendered &&
                                viewportMode == Backend::ViewportMode::Rendered) {
                                // [FIX] Clear shared framebuffer so Solid-mode grey pixels
                                // don't leak into the first Rendered frames while RT pipeline
                                // is still being built (lazy-init window).
                                if (!framebuffer.empty()) {
                                    std::fill(framebuffer.begin(), framebuffer.end(), 0u);
                                }
                                if (original_surface && original_surface->pixels) {
                                    SDL_FillRect(original_surface, nullptr, 0);
                                }
                                // ★★★★ The dedicated viewport device is NOT told about this
                                //   transition (activeViewportBackend is now the render
                                //   backend), so its scene AS stayed resident -- 2.5 GB on a
                                //   36M-triangle scene -- on the card the render backend is
                                //   about to fill. Measured: Vulkan RT upload then failed
                                //   with VK_ERROR_OUT_OF_DEVICE_MEMORY on a project that
                                //   opened fine before RayFusion existed.
                                yieldViewportVramToRenderBackend("enter_rendered");
                                if(auto* vp=dedicatedVulkanViewportBackend())vp->uploadHairViewportLines({},0);
                                // Track whether scene geometry actually changed while in Solid mode.
                                // If unchanged, skip the expensive full rebuild — just sync lightweight state.
                                const uint64_t currentGen = g_scene_geometry_generation.load(std::memory_order_acquire);
                                const uint64_t renderSyncedGen =
                                    g_render_backend_synced_geometry_generation.load(std::memory_order_acquire);
                                bool geometryChangedSinceSolid = (currentGen != renderSyncedGen)
                                    || g_geometry_dirty;
                                // ★★★ Behind ONLY by in-place mesh edits (sculpt in Solid):
                                //   refit those objects instead of rebuilding the scene.
                                //   Measured cost of the full path for a 32-triangle edit on a
                                //   36M-triangle scene: 5.8 s RT + 3.1 s Embree.
                                const InPlaceMeshEditLedger meshEditLedger = g_render_mesh_edit_ledger;
                                g_render_mesh_edit_ledger = InPlaceMeshEditLedger{};
                                if (geometryChangedSinceSolid && !g_geometry_dirty &&
                                    !g_vulkan_rebuild_pending &&
                                    meshEditLedger.active &&
                                    meshEditLedger.fromGeneration == renderSyncedGen &&
                                    meshEditLedger.toGeneration == currentGen &&
                                    dynamic_cast<Backend::VulkanBackendAdapter*>(g_backend.get()) != nullptr &&
                                    ui.catchUpRenderMeshEdits(ui_ctx, meshEditLedger.objects)) {
                                    SCENE_LOG_INFO("[MeshEdit] Vulkan RT caught up on " +
                                                   std::to_string(meshEditLedger.objects.size()) +
                                                   " in-place edited object(s); no scene rebuild.");
                                    geometryChangedSinceSolid = false;
                                }
                                // ★★★ A pending rebuild REQUEST is not the same thing as a
                                // detected geometry change, and this block used to clear the
                                // request (below) while deciding what to do from the detection
                                // alone — so any request raised while a raster viewport owned
                                // the screen was silently discarded at the mode switch.
                                // Measured: dropping a VDB asset raises g_vulkan_rebuild_pending
                                // but bumps neither g_scene_geometry_generation nor
                                // g_geometry_dirty (volumes carry no raster geometry). The
                                // deferred rebuild at the bottom of the frame loop is gated on
                                // !interactive_viewport_active, so it never ran either. Result:
                                // "SWITCHING to Vulkan RT (Rendered), geometryChanged=0", no
                                // updateGeometry, no TLAS slot for the new volume, and the VDB
                                // never rendered in Vulkan RT — with a gas domain already
                                // present the stale mapping even looked healthy.
                                // Captured BEFORE the clear below; a consumer must not drop a
                                // request it does not service.
                                const bool vulkanRebuildRequested = g_vulkan_rebuild_pending;
                                const bool materialsChangedSinceSolid =
                                    g_materials_dirty || g_texture_pool_dirty;

                                auto* vkRenderBackend = dynamic_cast<Backend::VulkanBackendAdapter*>(g_backend.get());
                                if (vkRenderBackend != nullptr) {
                                    // Solid may still have a raster submit in flight
                                    // while this block starts publishing deformed
                                    // mesh BLAS + molten SurfaceSDF resources to RT.
                                    // Drain both owners once at the mode boundary;
                                    // this is deliberately not a per-frame wait.
                                    if (g_viewport_backend &&
                                        g_viewport_backend.get() != g_backend.get()) {
                                        g_viewport_backend->waitForCompletion();
                                    }
                                    vkRenderBackend->waitForCompletion();
                                    // Timeline marker for the volume-gate capture:
                                    // every gate line after this one belongs to the
                                    // switch into Vulkan RT.
                                    static int s_switchCount = 0;
                                    SCENE_LOG_ON_CHANGE("viewport.toRendered", ++s_switchCount,
                                        "[VolumeGate ==] SWITCHING to Vulkan RT (Rendered), "
                                        "geometryChanged=" + std::string(geometryChangedSinceSolid ? "1" : "0") +
                                        " rebuildRequested=" + std::string(vulkanRebuildRequested ? "1" : "0"));
                                    // ★ CONSUME BEFORE SERVICING — this is the
                                    // transition the SDF bug is reported on
                                    // ("switching to Vulkan RT"). updateGeometry
                                    // and syncVDBVolumesToGPU below re-raise this
                                    // flag when a volume was skipped mid-regen;
                                    // the old unconditional clear at the end of
                                    // the block cancelled that retry at exactly
                                    // the moment it was needed.
                                    g_vulkan_rebuild_pending = false;
                                    if (geometryChangedSinceSolid || vulkanRebuildRequested) {
                                        Backend::MeshTopologyEdits::rt.clear();
                                        // Geometry changed while in Solid mode — full sync needed
                                        rebuildAccelerationForGeometry(*vkRenderBackend, scene);
                                        vkRenderBackend->updateGeometry(scene.world.objects);
                                        if (!ray_renderer.finalBoneMatrices.empty())
                                            vkRenderBackend->updateSceneGeometry(scene.world.objects, ray_renderer.finalBoneMatrices);
                                        ray_renderer.updateBackendMaterials(scene);
                                        syncMaterialBufferToViewportBackend(scene, ray_renderer);
                                        g_geometry_dirty = false;
                                        g_materials_dirty = false;
                                        g_gas_volumes_dirty = false;
                                        g_texture_pool_dirty = false;
                                        g_render_backend_refit_pending = false;
                                    } else {
                                        if (g_render_backend_refit_pending) {
                                            // Solid mode already updated the raster
                                            // transforms, but its consumption of the
                                            // shared refit request must not leave the
                                            // inactive Vulkan TLAS at its old poses.
                                            vkRenderBackend->updateInstanceTransforms(scene.world.objects);
                                            g_render_backend_refit_pending = false;
                                        }
                                        if (materialsChangedSinceSolid) {
                                            // Scalar/texture edits in Material Preview
                                            // do not invalidate geometry. Catch up the
                                            // inactive RT table without rebuilding BLAS.
                                            ray_renderer.updateBackendMaterials(scene);
                                            syncMaterialBufferToViewportBackend(scene, ray_renderer);
                                            g_materials_dirty = false;
                                            g_texture_pool_dirty = false;
                                        }
                                    }
                                    { Hair::UploadPolicy::ForceRT force; ray_renderer.uploadHairToGPU(); }
                                    // Cached/dense volume bindings can change while
                                    // Solid owns the viewport without changing mesh
                                    // topology. Republish them on every transition
                                    // back to Rendered. This refreshes the volume
                                    // table but does not force a BLAS/TLAS rebuild.
                                    ui.syncVDBVolumesToGPU(ui_ctx);
                                    ray_renderer.updateBackendGasVolumes(scene);
                                    g_gas_volumes_dirty = false;
                                    // Always sync lightweight state (camera/lights/world may have changed)
                                    if (scene.camera) {
                                        ray_renderer.syncCameraToBackend(*scene.camera);
                                    }
                                    vkRenderBackend->setLights(scene.lights);
                                    auto wd = ray_renderer.world.getGPUData();
                                    syncVulkanWorldToBackend(vkRenderBackend, wd);
                                    vkRenderBackend->resetAccumulation();
                                    g_camera_dirty = true;
                                    g_lights_dirty = true;
                                    markWorldDirty();
                                } else if (dynamic_cast<Backend::OptixBackend*>(g_backend.get()) != nullptr) {
                                    if (geometryChangedSinceSolid) {
                                        g_optix_rebuild_pending = true;
                                        g_geometry_dirty = false;
                                        g_gas_volumes_dirty = false;
                                        g_render_backend_refit_pending = false;
                                        // Preserve pending material uploads so the post-rebuild
                                        // g_needs_optix_sync pass refreshes OptiX texture handles.
                                    } else if (g_render_backend_refit_pending) {
                                        g_backend->updateInstanceTransforms(scene.world.objects);
                                        g_render_backend_refit_pending = false;
                                    } else if (materialsChangedSinceSolid) {
                                        ray_renderer.updateBackendMaterials(scene);
                                        syncMaterialBufferToViewportBackend(scene, ray_renderer);
                                        g_materials_dirty = false;
                                        g_texture_pool_dirty = false;
                                    } else if (g_needs_optix_sync.load(std::memory_order_acquire)) {
                                        (void)syncActiveRenderBackendScene();
                                    } else {
                                        // Only lightweight sync needed
                                        g_backend->resetAccumulation();
                                        g_camera_dirty = true;
                                        g_lights_dirty = true;
                                        markWorldDirty();
                                    }
                                } else {
                                    // CPU mode (no GPU render backend): synchronous vertex sync
                                    // so the first CPU frame renders with up-to-date geometry.
                                    extern bool g_cpu_sync_pending;
                                    g_cpu_sync_pending = true;
                                }
                                // CPU BVH only needs rebuild if geometry actually changed
                                if (geometryChangedSinceSolid) {
                                    g_bvh_rebuild_pending = true;
                                }
                                g_render_backend_synced_geometry_generation.store(
                                    currentGen, std::memory_order_release);
                            }
                            // Switching rendered → solid/matcap: only rebuild raster geometry
                            // if it doesn't exist yet or scene geometry has changed since last build.
                            if (s_prevGlobalViewportMode == Backend::ViewportMode::Rendered &&
                                viewportMode != Backend::ViewportMode::Rendered) {
                                auto* rasterBk = getRasterViewportBackend();
                                // The AS rebuilds lazily from the resident raster geometry.
                                if (auto* vp = dedicatedVulkanViewportBackend()) {
                                    vp->reclaimRayFusionSceneAS();
                                }
                                const uint64_t curGen = g_scene_geometry_generation.load(std::memory_order_acquire);
                                const bool rasterCacheValid = rasterBk && rasterBk->hasValidRasterCache(curGen);
                                // Meshes edited in place meanwhile are swapped in the frame tail.
                                if (!rasterCacheValid && !(rasterBk && rasterChainReaches(*rasterBk, curGen))) {
                                    g_viewport_raster_rebuild_pending = true;
                                } else {
                                    ray_renderer.uploadHairToGPU(); // refresh hair even when raster mesh cache survived
                                }
                                // [FIX] Rendered moddan raster moda geçilince eski renderer
                                // istatistikleri başlıkta ve HUD'da kalmamalı. Sıfırla ve
                                // başlığı raster mod adıyla güncelle.
                                render_settings.avg_total_frame_time_ms = 0.0f;
                                render_settings.avg_total_frame_fps    = 0.0f;
                                if (window) {
                                    std::string pn = active_model_path;
                                    if (pn.empty() || pn == "Untitled") {
                                        pn = "Untitled Project";
                                    } else {
                                        size_t sl = pn.find_last_of("\\/");
                                        if (sl != std::string::npos) pn = pn.substr(sl + 1);
                                        size_t dt = pn.find_last_of(".");
                                        if (dt != std::string::npos) pn = pn.substr(0, dt);
                                    }
                                    const char* modeName =
                                        (viewportMode == Backend::ViewportMode::Solid)   ? "Solid" :
                                        (viewportMode == Backend::ViewportMode::Matcap)  ? "Matcap" :
                                        "RayFusion";
                                    std::string t = "RayTrophi Studio [" + pn + "] - " + modeName;
                                    SDL_SetWindowTitle(window, t.c_str());
                                }
                            }
                            s_prevGlobalViewportMode = viewportMode;
                            // Held for as long as Rendered is shown, not only at the
                            // edge: a viewport backend recreated here (TDR recovery)
                            // starts un-yielded, and the UI warmers would rebuild its
                            // AS on the next frame. No-op once yielded.
                            if (viewportMode == Backend::ViewportMode::Rendered) {
                                yieldViewportVramToRenderBackend("rendered");
                            }
                            // Ensure we have a valid Raw Buffer (original_surface) for Backend output
                            EnsureOriginalSurface(surface);
                            
                            // [FIX] did_render_this_frame is set AFTER the render call below,
                            // only if the backend actually produced output. Setting it before
                            // caused uninitialized original_surface pixels to be blitted to
                            // the display when the RT pipeline wasn't ready yet.
      
                            if (timeline_playing) {
                                loop_count = std::max(1, render_settings.animation_samples_per_frame);
                            }
                            
                            for (int i = 0; i < loop_count; ++i) {
                                 // [CRITICAL FIX] Check if camera changed during render and reset accumulation
                                 // This prevents bright-while-moving artifacts by ensuring GPU accumulation
                                 // is cleared when camera parameters change mid-render
                                 if (g_camera_dirty && scene.camera && activeViewportBackend) {
                                     activeViewportBackend->syncCamera(*scene.camera);
                                     activeViewportBackend->resetAccumulation();
                                     g_camera_dirty = false;
                                 }
                                 
                                 // Render using the backend's generic progressive interface
                                 if (activeViewportBackend) {
                                     // [FIX] Do NOT skip the call just because accumulation is
                                     // done. renderProgressive's own "converged" branch is
                                     // already built to handle that cheaply (idle-deduped
                                     // re-present, or a tonemap-only refresh when a post-
                                     // processing/debug-view change is pending) — breaking
                                     // BEFORE calling it, as this used to, skipped that logic
                                     // entirely. The visible bug: post-processing edits (and
                                     // the debug-view toggle) took effect only while accumulation
                                     // was still running, and did nothing once it converged.
                                     const bool wasAccumulationComplete =
                                         activeViewportBackend->isAccumulationComplete();
                                     {
                                         RTPERF_FRAME_SCOPE("loop.viewport_render");
                                         activeViewportBackend->renderProgressive(
                                             original_surface, nullptr, renderer,
                                             image_width, image_height, &framebuffer, raytrace_texture);
                                     }
                                     // Backend always writes valid pixels to original_surface
                                     // (RT trace, background fallback, or cached re-present).
                                     // Flag as rendered so display pipeline blits to screen.
                                     did_render_this_frame = true;
                                     // Already converged: one call is enough to service any
                                     // pending refresh — looping loop_count times would just
                                     // repeat the same cheap no-op.
                                     if (wasAccumulationComplete) break;
                                 }
                            }
                        } else {
                            // CPU Rendering (Fallback)
                            const bool active_gpu_backend = backendIsOptix || backendIsVulkan || vulkanRasterActive;
                            // Check if camera changed during render
                            if (g_camera_dirty && scene.camera) {
                                ray_renderer.syncCameraToBackend(*scene.camera);
                                if (active_gpu_backend && activeViewportBackend) activeViewportBackend->resetAccumulation();
                                ray_renderer.resetCPUAccumulation();
                                g_camera_dirty = false;
                            }
                            
                            if (active_gpu_backend && activeViewportBackend) {
                                if (activeViewportBackend->isAccumulationComplete()) {
                                    // Done — but surface still has valid data from last render
                                    did_render_this_frame = true;
                                } else {
                                    {
                                        RTPERF_FRAME_SCOPE("loop.viewport_render");
                                        activeViewportBackend->renderProgressive(
                                            original_surface, nullptr, renderer,
                                            image_width, image_height, &framebuffer, raytrace_texture);
                                    }
                                    did_render_this_frame = true;
                                }
                            } else {
                                // Default legacy CPU Path
                                {
                                    RTPERF_FRAME_SCOPE("loop.viewport_render_cpu");
                                    ray_renderer.render_progressive_pass(original_surface, window, scene, 1);
                                }
                                did_render_this_frame = true;
                            }
                        }
                        
                        auto sample_end = std::chrono::high_resolution_clock::now();
                        float sample_time_ms = std::chrono::duration<float, std::milli>(sample_end - sample_start).count();

                        // [FIX v2] Raster (Solid/Matcap/RayFusion) için istatistikler
                        // GPU render süresinden (sample_time_ms) ölçülmez; VSync,
                        // ImGui build ve SDL present bu pencerededir. Sadece ham
                        // render süresini kısmi bir referans olarak sakla; gerçek
                        // frame-to-frame süresini SDL_RenderPresent sonrasında
                        // s_lastDisplayPublish delta'şıyla güncelliyoruz (aşağıda).
                        if (vulkanRasterActive && sample_time_ms > 0.0f) {
                            // Sadece ham GPU render süresini kısmi referans olarak sar
                            render_settings.avg_sample_time_ms =
                                render_settings.avg_sample_time_ms * 0.85f + sample_time_ms * 0.15f;
                        }

                        // Update progress for UI
                        const bool active_gpu_backend_for_stats = backendIsOptix || backendIsVulkan;
                        int prev_samples = render_settings.render_current_samples;
                        if (active_gpu_backend_for_stats && g_backend) {
                            render_settings.render_current_samples = g_backend->getCurrentSampleCount();
                        }
                        
                        int effective_max_samples = render_settings.is_final_render_mode ? render_settings.final_render_samples : render_settings.max_samples;
                        render_settings.render_target_samples = effective_max_samples > 0 ? effective_max_samples : 100;
                        
                        render_settings.render_progress = (float)render_settings.render_current_samples / render_settings.render_target_samples;
                        if (active_gpu_backend_for_stats && g_backend) {
                            render_settings.is_rendering_active = !g_backend->isAccumulationComplete();
                        }
                        
                        // Update progress for UI from GPU Backend
                        if (active_gpu_backend_for_stats && g_backend) {
                            render_settings.render_current_samples = g_backend->getCurrentSampleCount();
                            if (render_settings.render_target_samples > 0) {
                                render_settings.render_progress = (float)render_settings.render_current_samples / render_settings.render_target_samples;
                            }
                            render_settings.is_rendering_active = !g_backend->isAccumulationComplete();
                        }
                        
                        // ===== DENOISE LOGIC =====
                        // Priority: Final Render > Timeline Playback > Viewport
                        bool effective_denoiser = false;
                        if (render_settings.is_final_render_mode) {
                            effective_denoiser = render_settings.render_use_denoiser;
                        } else if (timeline_playing) {
                            effective_denoiser = render_settings.timeline_use_denoiser;
                        } else {
                            effective_denoiser = render_settings.use_denoiser;
                        }
                        const bool use_denoiser_aux = (ui_ctx.render_settings.denoiser_mode == DenoiserMode::Quality);
                        const int denoiser_sample_count = (g_backend ? g_backend->getCurrentSampleCount() : 0);
                        const bool allow_vulkan_viewport_denoiser = true;
                        const bool denoise_possible =
                            effective_denoiser &&
                            !rtapi::realtimeDenoiserOwnsViewport(g_backend.get()) &&
                            g_backend &&
                            denoiser_sample_count > 0 &&
                            allow_vulkan_viewport_denoiser &&
                            !g_viewport_rebuild_in_progress.load(std::memory_order_acquire) &&
                            !g_optix_rebuild_in_progress.load(std::memory_order_acquire);
                        const bool denoise_converged = denoise_possible && g_backend->isAccumulationComplete();

                        // ===== DENOISE SCHEDULE (viewport only) =====
                        // The last denoised display image is kept so a skipped sample can
                        // re-show it: the backend repaints original_surface with the raw
                        // tonemap on every sample. The cache is dropped on an accumulation
                        // reset, a size change, a denoiser-setting change or a pending
                        // post edit (apply_tonemap), so it never shows a stale look.
                        static std::vector<uint32_t> s_denoiseCache;
                        static int s_denoiseCacheW = 0, s_denoiseCacheH = 0, s_denoiseCacheSample = 0;
                        static uint64_t s_denoiseCacheKey = 0;
                        static uint64_t s_denoiseCacheEpoch = 0;
                        const uint64_t denoise_epoch = g_backend ? g_backend->accumulationEpoch() : 0;
                        const int denoise_w = original_surface ? original_surface->w : 0;
                        const int denoise_h = original_surface ? original_surface->h : 0;
                        uint64_t denoise_key = 0;
                        {
                            uint32_t blendBits = 0;
                            std::memcpy(&blendBits, &render_settings.denoiser_blend_factor, sizeof(blendBits));
                            denoise_key = uint64_t(render_settings.denoiser_mode) |
                                          (uint64_t(render_settings.denoiser_quality) << 2) |
                                          (uint64_t(blendBits) << 32);
                        }
                        // Epoch 0 = backend does not count resets: never trust the cache.
                        if (denoise_epoch == 0 || denoise_epoch != s_denoiseCacheEpoch || apply_tonemap ||
                            denoise_w != s_denoiseCacheW || denoise_h != s_denoiseCacheH ||
                            denoise_key != s_denoiseCacheKey) {
                            s_denoiseCacheSample = 0;   // invalid
                        }
                        const bool denoise_cache_usable =
                            s_denoiseCacheSample > 0 &&
                            s_denoiseCache.size() == size_t(denoise_w) * size_t(denoise_h);

                        bool denoise_run = true;
                        if (denoise_possible && !render_settings.is_final_render_mode && !timeline_playing) {
                            switch (render_settings.denoiser_schedule) {
                                case DenoiserSchedule::Progressive:
                                    // 1, 2, 4, 8, ... and completion. ">= 2x" rather than
                                    // "is a power of two": several samples can land per frame.
                                    denoise_run = !denoise_cache_usable || denoise_converged ||
                                                  denoiser_sample_count >= 2 * s_denoiseCacheSample;
                                    if (denoise_converged && denoise_cache_usable &&
                                        denoiser_sample_count == s_denoiseCacheSample)
                                        denoise_run = false;
                                    break;
                                case DenoiserSchedule::ConvergedOnly:
                                    denoise_run = denoise_converged &&
                                                  !(denoise_cache_usable && denoiser_sample_count == s_denoiseCacheSample);
                                    break;
                                case DenoiserSchedule::EverySample:
                                default:
                                    denoise_run = true;
                                    break;
                            }
                            if (!denoise_run) {
                                // Re-show the last denoised image; with nothing cached
                                // (ConvergedOnly before completion) the raw frame stays.
                                const bool reuse = denoise_cache_usable && original_surface && original_surface->pixels;
                                if (reuse) {
                                    const int row_stride = original_surface->pitch / 4;
                                    Uint32* dst = static_cast<Uint32*>(original_surface->pixels);
                                    for (int y = 0; y < denoise_h; ++y)
                                        std::memcpy(dst + size_t(y) * row_stride,
                                                    s_denoiseCache.data() + size_t(y) * denoise_w,
                                                    size_t(denoise_w) * sizeof(uint32_t));
                                }
                                rtapi::recordDenoiserSkip(reuse);
                            }
                        }

                        if (denoise_possible && denoise_run) {
                            RTPERF_FRAME_SCOPE("loop.denoise");
                            const auto denoise_t0 = std::chrono::high_resolution_clock::now();
                            bool surfacePathUsed = false;
                            bool gpuPathSucceeded = false;
                            bool cpuPathSucceeded = false;
                            bool anyFrameProvided = false;

                            // Exposure factor — hoisted so both the fused-GPU tonemap kernel
                            // and the CPU fallback loop share the same value.
                            // ★★★★ Ikinci kopya da SILINDI; tek tanim
                            //   Camera::exposureFactor(). Yorumda "hoisted so
                            //   both the fused-GPU tonemap kernel and the CPU
                            //   fallback share the same value" yaziyordu -- ama
                            //   ayni deger DORT ayri yerde yeniden hesaplaniyordu.
                            const float exposure_factor =
                                scene.camera ? scene.camera->exposureFactor() : 1.0f;

                            SDL_PixelFormat* fmt = original_surface ? original_surface->format : nullptr;
                            const Uint32 aMask = fmt ? fmt->Amask : 0u;
                            const Uint8 rShift = fmt ? fmt->Rshift : 0;
                            const Uint8 gShift = fmt ? fmt->Gshift : 8;
                            const Uint8 bShift = fmt ? fmt->Bshift : 16;

                            // GPU path — fused on-device tonemap, single 4 B/px D2H copy.
                            {
                                Backend::DenoiserFrameDataGPU gpuFrame;
                                std::vector<uint32_t> packedDenoised;
                                if (g_backend->getDenoiserFrameGPU(gpuFrame, use_denoiser_aux)) {
                                    anyFrameProvided = true;
                                    // ★★★ Full post_chain.glsl field set, read from the SAME
                                    //   ColorProcessingParams the non-denoised GPU path
                                    //   (tonemap.comp, see g_display_post fill at the display
                                    //   step below) uses — otherwise "post-process has no
                                    //   effect while the denoiser is on" comes right back.
                                    //   `exposure_factor` above is the CAMERA (ISO/shutter/
                                    //   aperture) term; `cp.global_exposure` is the SEPARATE
                                    //   post.* color-grading term. The old code fed only the
                                    //   camera term into the single "exposure" field and
                                    //   dropped every other post.* setting on the floor.
                                    const auto& cp = color_processor.params;
                                    Renderer::OIDNTonemapParams tm;
                                    tm.exposure         = g_display_post.exposure;
                                    tm.cameraExposure   = g_display_post.camera_exposure;
                                    tm.gamma            = cp.global_gamma;
                                    tm.saturation       = cp.saturation;
                                    tm.colorTemperature = cp.color_temperature;
                                    tm.vignetteStrength = cp.vignette_strength;
                                    tm.toneMapping       = static_cast<uint32_t>(cp.tone_mapping_type);
                                    tm.vignetteEnabled   = cp.enable_vignette ? 1u : 0u;
                                    tm.aMaskOr  = aMask;
                                    tm.rShift   = rShift;
                                    tm.gShift   = gShift;
                                    tm.bShift   = bShift;
                                    tm.flipY    = true;
                                    // OIDN model tier: user setting in the viewport,
                                    // forced to High for final renders.
                                    if (render_settings.is_final_render_mode) {
                                        tm.quality = OIDN_QUALITY_HIGH;
                                    } else {
                                        switch (ui_ctx.render_settings.denoiser_quality) {
                                            case DenoiserQuality::Balanced: tm.quality = OIDN_QUALITY_BALANCED; break;
                                            case DenoiserQuality::High:     tm.quality = OIDN_QUALITY_HIGH; break;
                                            case DenoiserQuality::Fast:
                                            default:                        tm.quality = OIDN_QUALITY_FAST; break;
                                        }
                                    }
                                    if (ray_renderer.applyOIDNDenoisingGPU(gpuFrame,
                                                                           ui_ctx.render_settings.denoiser_blend_factor,
                                                                           tm, packedDenoised)) {
                                        const int denoisedW = gpuFrame.width;
                                        const int denoisedH = gpuFrame.height;
                                        if (original_surface && original_surface->pixels &&
                                            original_surface->w == denoisedW && original_surface->h == denoisedH) {
                                            const int row_stride = original_surface->pitch / 4;
                                            Uint32* dst = static_cast<Uint32*>(original_surface->pixels);
                                            const uint32_t* src = packedDenoised.data();
                                            if (row_stride == denoisedW) {
                                                std::memcpy(dst, src,
                                                            static_cast<size_t>(denoisedW) *
                                                                static_cast<size_t>(denoisedH) *
                                                                sizeof(uint32_t));
                                            } else {
                                                for (int y = 0; y < denoisedH; ++y) {
                                                    std::memcpy(dst + static_cast<size_t>(y) * row_stride,
                                                                src + static_cast<size_t>(y) * denoisedW,
                                                                static_cast<size_t>(denoisedW) * sizeof(uint32_t));
                                                }
                                            }
                                        }
                                        gpuPathSucceeded = true;
                                    }
                                }
                            }

                            // CPU fallback — only if the GPU path didn't land (binding failed,
                            // shared memory not available, etc.). This is the ONLY denoise path
                            // AMD/Intel ever take: OIDN's own device cascade (Renderer::initOIDN,
                            // CUDA->HIP->SYCL->CPU) only governs ITS host-buffer path, and
                            // applyOIDNDenoisingGPU above hardcodes oidn::newCUDADevice — there is
                            // no HIP/SYCL zero-copy kernel, so non-NVIDIA GPUs fall through to here
                            // unconditionally. It used to carry the SAME bug the CUDA kernel just
                            // got fixed for (hardcoded exposure*Reinhard*gamma2.2, no post.*) — now
                            // reuses the canonical CPU chain (ColorProcessor::processColor +
                            // applyVignette, the same two calls the non-denoised CPU tonemap path
                            // uses) instead of a third hand-written copy of the math.
                            if (!gpuPathSucceeded) {
                                std::vector<float> denoised;
                                Backend::DenoiserFrameData denoiserFrame;
                                if (g_backend->getDenoiserFrame(denoiserFrame, use_denoiser_aux)) {
                                    anyFrameProvided = true;
                                    Renderer::OIDNFrameData frame;
                                    frame.width = denoiserFrame.width;
                                    frame.height = denoiserFrame.height;
                                    frame.color = denoiserFrame.color;
                                    frame.albedo = use_denoiser_aux ? denoiserFrame.albedo : nullptr;
                                    frame.normal = use_denoiser_aux ? denoiserFrame.normal : nullptr;
                                    // Same tier mapping as the GPU path so AMD/Intel (host
                                    // fallback) honor the viewport quality setting too.
                                    int host_quality = OIDN_QUALITY_FAST;
                                    if (render_settings.is_final_render_mode) {
                                        host_quality = OIDN_QUALITY_HIGH;
                                    } else {
                                        switch (ui_ctx.render_settings.denoiser_quality) {
                                            case DenoiserQuality::Balanced: host_quality = OIDN_QUALITY_BALANCED; break;
                                            case DenoiserQuality::High:     host_quality = OIDN_QUALITY_HIGH; break;
                                            case DenoiserQuality::Fast:
                                            default:                        host_quality = OIDN_QUALITY_FAST; break;
                                        }
                                    }
                                    if (ray_renderer.applyOIDNDenoising(frame, ui_ctx.render_settings.denoiser_blend_factor, denoised, host_quality)) {
                                        const int denoisedW = frame.width;
                                        const int denoisedH = frame.height;
                                        if (original_surface && original_surface->pixels &&
                                            original_surface->w == denoisedW && original_surface->h == denoisedH) {
                                            Uint32* pixels = static_cast<Uint32*>(original_surface->pixels);
                                            const int row_stride = original_surface->pitch / 4;
                                            const size_t pixelCount = (size_t)denoisedW * (size_t)denoisedH;
                                            Uint32* __restrict pxBase = pixels;
                                            const float* __restrict denoisedBase = denoised.data();
                                            const bool cpu_vignette_on = color_processor.params.enable_vignette;
                                            const float cpu_vignette_strength = color_processor.params.vignette_strength;
                                            std::for_each_n(std::execution::par_unseq,
                                                pxBase, pixelCount,
                                                [=](Uint32& px) {
                                                    // color_processor is the file-scope global (line
                                                    // ~714); a global needs no capture.
                                                    const size_t i = static_cast<size_t>(&px - pxBase);
                                                    const size_t idx = i * 3;
                                                    const int x = static_cast<int>(i % (size_t)denoisedW);
                                                    const int y = static_cast<int>(i / (size_t)denoisedW);
                                                    const int screen_y = denoisedH - 1 - y;
                                                    const size_t screen_index = (size_t)screen_y * (size_t)row_stride + (size_t)x;

                                                    Vec3 exposed(std::max(denoisedBase[idx], 0.0f),
                                                                 std::max(denoisedBase[idx + 1], 0.0f),
                                                                 std::max(denoisedBase[idx + 2], 0.0f));
                                                    Vec3 graded = color_processor.processColor(exposed, x, y);
                                                    if (cpu_vignette_on)
                                                        graded = applyVignette(graded, x, y, denoisedW, denoisedH, cpu_vignette_strength);

                                                    auto linearToSRGB = [](float c) -> float {
                                                        c = std::clamp(c, 0.0f, 1.0f);
                                                        return (c <= 0.0031308f) ? (12.92f * c)
                                                                                 : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
                                                    };
                                                    const Uint8 ri = static_cast<Uint8>(linearToSRGB(graded.x) * 255.0f + 0.5f);
                                                    const Uint8 gi = static_cast<Uint8>(linearToSRGB(graded.y) * 255.0f + 0.5f);
                                                    const Uint8 bi = static_cast<Uint8>(linearToSRGB(graded.z) * 255.0f + 0.5f);
                                                    const Uint32 alpha = pxBase[screen_index] & aMask;
                                                    pxBase[screen_index] = alpha
                                                        | ((Uint32)ri << rShift)
                                                        | ((Uint32)gi << gShift)
                                                        | ((Uint32)bi << bShift);
                                                });
                                        }
                                        cpuPathSucceeded = true;
                                    }
                                }
                            }

                            if (!gpuPathSucceeded && !cpuPathSucceeded && !anyFrameProvided) {
                                // Backend supplied no denoiser frame at all — fall back to SDL surface OIDN.
                                ray_renderer.applyOIDNDenoising(original_surface, 0, true, ui_ctx.render_settings.denoiser_blend_factor);
                                surfacePathUsed = true;
                            }

                            // Keep the denoised display image for the schedule above.
                            if ((gpuPathSucceeded || cpuPathSucceeded || surfacePathUsed) &&
                                original_surface && original_surface->pixels && denoise_w > 0 && denoise_h > 0) {
                                s_denoiseCache.resize(size_t(denoise_w) * size_t(denoise_h));
                                const int row_stride = original_surface->pitch / 4;
                                const Uint32* src = static_cast<const Uint32*>(original_surface->pixels);
                                for (int y = 0; y < denoise_h; ++y)
                                    std::memcpy(s_denoiseCache.data() + size_t(y) * denoise_w,
                                                src + size_t(y) * row_stride,
                                                size_t(denoise_w) * sizeof(uint32_t));
                                s_denoiseCacheW = denoise_w;
                                s_denoiseCacheH = denoise_h;
                                s_denoiseCacheSample = denoiser_sample_count;
                                s_denoiseCacheKey = denoise_key;
                                s_denoiseCacheEpoch = denoise_epoch;
                            }

                            // Includes frame fetch, OIDN, tonemap and the copy into the
                            // display surface; the GPU path ends in a synchronous D2H copy.
                            const double denoise_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::high_resolution_clock::now() - denoise_t0).count();
                            const char* denoise_path = gpuPathSucceeded ? "gpu"
                                                     : cpuPathSucceeded ? "cpu"
                                                     : surfacePathUsed ? "surface" : "failed";
                            rtapi::recordDenoiserCall(denoise_ms, denoise_path,
                                                      original_surface ? original_surface->w : 0,
                                                      original_surface ? original_surface->h : 0,
                                                      denoiser_sample_count, denoise_converged);
                        }

                        if (render_settings.render_current_samples > prev_samples) {
                            const auto total_frame_end = std::chrono::high_resolution_clock::now();
                            const float total_frame_time_ms = std::chrono::duration<float, std::milli>(total_frame_end - sample_start).count();

                            render_settings.avg_sample_time_ms = render_settings.avg_sample_time_ms * 0.8f + total_frame_time_ms * 0.2f;
                            render_settings.render_elapsed_seconds += total_frame_time_ms / 1000.0f;

                            const int remaining_samples = render_settings.render_target_samples - render_settings.render_current_samples;
                            render_settings.render_estimated_remaining = (remaining_samples * render_settings.avg_sample_time_ms) / 1000.0f;


                        }
                        } // end anim_owns_backend else
                        }
                    else {
                        // ============ SYNCHRONOUS CPU RENDER (Like OptiX) ============
                        static bool logged_cpu = false;
                        if (!logged_cpu) { SCENE_LOG_INFO("[DEBUG] Entering CPU Render block"); logged_cpu = true; }
                        // Each pass is 1 sample per pixel, accumulates progressively
                        
                        // ===============================================================
                        // GPU -> CPU MODE SYNC: Update CPU vertices from GPU state
                        // ===============================================================
                        if (g_cpu_sync_pending) {
                            RTPERF_FRAME_SCOPE("backend.cpu.geometry_sync");
                            ui.addViewportMessage("Syncing CPU data...", 5.0f);

                            // Update all CPU vertices from their Transform handles.
                            // Per-object work is independent (each writes only its own
                            // transform/AABB) so par_unseq is safe; foliage scenes with
                            // millions of HittableInstances were single-thread bound here.
                            std::unordered_set<const std::vector<std::shared_ptr<Triangle>>*> processed_sources;
                            for (auto& obj : scene.world.objects) {
                                if (!obj) continue;
                                auto tri = std::dynamic_pointer_cast<Triangle>(obj);
                                if (tri) {
                                    tri->updateTransformedVertices();
                                    continue;
                                }

                                auto inst = std::dynamic_pointer_cast<HittableInstance>(obj);
                                if (inst && inst->syncTransformFromSourceTriangles()) {
                                    continue;
                                }

                                if (inst && inst->source_triangles) {
                                    if (processed_sources.insert(inst->source_triangles.get()).second) {
                                        for (auto& srcTri : *inst->source_triangles) {
                                            if (srcTri) {
                                                srcTri->updateTransformedVertices();
                                            }
                                        }
                                    }
                                }
                            }

                            RigAuthoring::synchronizeCpuSkinning(scene, ray_renderer.finalBoneMatrices);

                            // Trigger CPU BVH rebuild (SYNCHRONOUS for safety)
                            // Async rebuild causes crashes if objects were deleted in GPU mode.
                            // skip_sync=true: we already did the per-object sync above,
                            // don't repeat the same serial-equivalent work inside rebuildBVH.
                            extern bool use_embree;
                            ray_renderer.rebuildBVH(scene, use_embree, /*skip_sync=*/true);
                            
                            g_bvh_rebuild_pending = false; // Cancel any pending async rebuilds
                            ray_renderer.resetCPUAccumulation();
                            g_cpu_sync_pending = false;
                            
                            SCENE_LOG_INFO("[CPU Sync] Updated vertices and performed SYNCHRONOUS BVH rebuild");
                        }
                        
                        // OPTIMIZATION: Only update animation state when timeline frame changed
                        // AND when we have file-based animations (not manual keyframes)
                        static int last_cpu_anim_frame = -1;
                        bool has_file_animations = RigAuthoring::needsFileAnimationEvaluation(scene);
                        if (has_file_animations) {
                             // CPU mode: apply CPU vertex skinning for ray-triangle intersection
                             bool force_bind_pose = (ui.show_hair_tab && ui.active_properties_tab == 8);
                             if (ray_renderer.updateAnimationState(scene, time, true, force_bind_pose)) {
                                 // Geometry changed (skinning applied), trigger BVH update
                                 g_cpu_bvh_refit_pending = true;
                                 // Note: resetCPUAccumulation already called inside updateAnimationWithGraph
                             }
                             last_cpu_anim_frame = current_f;
                        }
                        
                        // Set camera Y for volumetric cloud parallax
                        if (scene.camera) {
                            ray_renderer.world.setCameraY(scene.camera->lookfrom.y);
                        }

                        // Discrete sim particles moved this frame (bridge flagged it in
                        // ui.draw). Rebuild the particle-only BVH HERE — immediately before
                        // the CPU pass — so the render uses the CURRENT frame's particles
                        // with zero lag. Doing it in the post-render trigger instead left
                        // every pass one frame stale (and a converged/early-returned pass
                        // could skip the update entirely), so particles looked frozen until
                        // a backend round-trip forced a full rebuild. Cleared here; the
                        // post-render trigger only kicks start_render so this block runs.
                        if (g_particle_cpu_geometry_dirty) {
                            scene.rebuildParticleBVH(ui_ctx.render_settings.UI_use_embree);
                            ray_renderer.resetCPUAccumulation();
                            g_particle_cpu_geometry_dirty = false;
                        }

                        // Single pass render - uses accumulation internally
                        // Apply quality preset samples when timeline is playing
                        auto sample_start = std::chrono::high_resolution_clock::now();
                        
                        int loop_count = 1;
                        if (timeline_playing) {
                            loop_count = std::max(1, render_settings.animation_samples_per_frame);
                        }
                        
                        for (int i = 0; i < loop_count; ++i) {
                            if (!isActiveRenderBackendOptix()) {
                                // Forced to scalar for stability and brightness fix
                                // Ensure we have a valid Raw Buffer (original_surface) to render into
                                EnsureOriginalSurface(surface);
                                
                                // Mark frame as rendered so display update logic works
                                did_render_this_frame = true;
                                
                                // Render to original_surface (Raw LDR) instead of surface (Display/Tonemapped)
                                // This prevents "Accumulating Tonemap" corruption.
                                {
                                    RTPERF_FRAME_SCOPE("loop.viewport_render_cpu");
                                    ray_renderer.render_progressive_pass(original_surface, window, scene, 1);
                                }
                                /*
                                if (ui_ctx.render_settings.use_vectorized_renderer) {
                                    ray_renderer.render_progressive_pass_packet(surface, window, scene, 1);
                                } else {
                                    ray_renderer.render_progressive_pass(surface, window, scene, 1);
                                }
                                */
                            }
                        }
                        
                        auto sample_end = std::chrono::high_resolution_clock::now();
                        float sample_time_ms = std::chrono::duration<float, std::milli>(sample_end - sample_start).count();
                        
                        
                        // Update progress for UI
                        int prev_samples = render_settings.render_current_samples;
                        render_settings.render_current_samples = ray_renderer.getCPUAccumulatedSamples();
                        
                        int effective_max_samples = render_settings.is_final_render_mode ? render_settings.final_render_samples : render_settings.max_samples;
                        render_settings.render_target_samples = effective_max_samples > 0 ? effective_max_samples : 100;
                        
                        render_settings.render_progress = (float)render_settings.render_current_samples / render_settings.render_target_samples;
                        render_settings.is_rendering_active = !ray_renderer.isCPUAccumulationComplete();
                        
                        // ===== DENOISE LOGIC =====
                        // Priority: Final Render > Timeline Playback > Viewport
                        bool effective_denoiser = false;
                        if (render_settings.is_final_render_mode) {
                            effective_denoiser = render_settings.render_use_denoiser;
                        } else if (timeline_playing) {
                            effective_denoiser = render_settings.timeline_use_denoiser;
                        } else {
                            effective_denoiser = render_settings.use_denoiser;
                        }
                        
                        if (effective_denoiser &&
                            ray_renderer.getCPUAccumulatedSamples() > 0) {
                            ray_renderer.applyOIDNDenoisingToCPUAccumulation(
                                ui_ctx.render_settings.denoiser_blend_factor,
                                ui_ctx.render_settings.denoiser_mode == DenoiserMode::Quality);
                        } else {
                            ray_renderer.invalidateCPUDenoisedBuffer();
                        }

                        if (render_settings.render_current_samples > prev_samples) {
                            const auto total_frame_end = std::chrono::high_resolution_clock::now();
                            const float total_frame_time_ms = std::chrono::duration<float, std::milli>(total_frame_end - sample_start).count();

                            render_settings.avg_sample_time_ms = render_settings.avg_sample_time_ms * 0.8f + total_frame_time_ms * 0.2f;
                            render_settings.render_elapsed_seconds += total_frame_time_ms / 1000.0f;

                            const int remaining_samples = render_settings.render_target_samples - render_settings.render_current_samples;
                            render_settings.render_estimated_remaining = (remaining_samples * render_settings.avg_sample_time_ms) / 1000.0f;


                        }
                        }
                    }
                 }
            }

        // ===========================================================================
        // POST-PROCESSING: Tonemap & Color Grading
        // ===========================================================================
        
        // 1. Sync RAW copy (original_surface) logic REMOVED.
        // We now render directly to 'original_surface', preventing the feedback loop.
        // if (did_render_this_frame ...) { SDL_BlitSurface... } -> Removed.
        
        // Ensure original_surface exists for fallback logic
        if (!original_surface && surface) EnsureOriginalSurface(surface);

        // 2. Handle Tonemap Reset (F11/UI)
        if (reset_tonemap) {
            if (original_surface && surface) {
                copySurfacePixelsOrBlit(surface, original_surface);
            }
            reset_tonemap = false;
            post_processing_happened = true;
            SCENE_LOG_INFO("Tonemap reset applied.");
        }

        bool stylize_applied_by_tonemap = false;
        // True when the display surface was (re)built this frame — by a tonemap apply or a
        // fresh render. Stylize must re-run on any rebuild (e.g. a Stylize param change
        // requests a redisplay with no new render), not only when a render happened.
        bool surface_rebuilt = false;
        const bool stylize_post_active =
            ray_renderer.stylizeMode.enabled && ui.viewport_settings.shading_mode == 2;
        // A Stylize param change wants the post pass re-run on the existing render. Treat it
        // like a render for display purposes so the surface rebuild HONORS the tonemap
        // on/off setting (don't force tonemap), then the stylize block re-applies on top.
        const bool needs_redisplay = did_render_this_frame || stylize_redisplay;

        // ★★★ post.* ayarlarini GPU'nun gorebilecegi aynaya yansit. Sahibi
        //   hala color_processor; burasi tek yonlu kopya (bkz. globals.h).
        //   Bu satir olmadan shader'lar varsayilan degerleri kullanir ve
        //   panel ile goruntu SESSIZCE ayrisir.
        rtpost::syncDisplay(color_processor, scene.camera.get(), ui_ctx.render_settings.is_final_render_mode);

        // ★★★ Ekran yolunun maliyeti burada olculur. Backend telemetrisi
        // `renderProgressive` donunce biter; asagidaki iki gecis (display
        // surface'i yeniden kurmak + dokuyu yuklemek) onun DISINDA kalir ve
        // 4K'da her biri 31.6 MB'lik ayri bir tam-kare gecistir. Olculmeyen is,
        // olmayan is sanilir -- bu deponun tekrar eden hatasi.
        double display_post_ms = 0.0;
        bool   display_post_noop_copy = false;
        const auto display_post_start = std::chrono::steady_clock::now();

        // 3. Handle Tonemap Apply OR Display Update
        if (apply_tonemap || (ui_ctx.render_settings.persistent_tonemap && needs_redisplay)) {
            if (original_surface && surface) {
                // ★★★ Eskiden bu kosul `hasNoOpColorProcessing` istiyordu:
                //   yani post ayarlari VARSAYILAN degilse tam-kare CPU gecisi
                //   kosuyordu -- ve o gecis exposure'i zaten sRGB'ye kodlanmis
                //   8-bit degerlere uyguluyordu (cift kodlama, olculdu).
                //   Artik GPU zinciri (post_chain.glsl) butun post'u uyguluyor,
                //   yani CPU gecisine gerek yok VE dogru olan GPU'daki.
                //   Stylize hala CPU AOV'lerine muhtac, o yuzden disarida.
                const bool gpu_already_posted =
                    isActiveRenderBackendGpu() &&
                    !stylize_post_active;

                if (gpu_already_posted) {
                    display_post_noop_copy = true;
                    copySurfacePixelsOrBlit(surface, original_surface);
                } else {
                    // Pass renderer to use float buffer if available (prevents quantization artifacts)
                    // Pass nullptr if using OptiX/Vulkan (GPU path already provides display-ready pixels)
                    applyToneMappingToSurfaceWithCamera(surface, original_surface, color_processor,
                        isActiveRenderBackendGpu() ? nullptr : &ray_renderer,
                        scene.camera.get());
                    stylize_applied_by_tonemap = stylize_post_active && !isActiveRenderBackendGpu();
                }
            }
            if (apply_tonemap) {
                apply_tonemap = false;
                //SCENE_LOG_INFO("Tonemap applied.");
            }
            post_processing_happened = true;
            surface_rebuilt = true;
        }
        else if (needs_redisplay && original_surface && surface) {
            // If CPU denoiser produced a float buffer, display it even when persistent tonemap is off.
            // Otherwise denoiser appears to do nothing because original_surface still contains raw pre-denoise pixels.
            if (!isActiveRenderBackendGpu() &&
                ray_renderer.hasCPUDenoisedBuffer()) {
                applyCPUDenoisedPreviewToSurface(surface, ray_renderer, scene.camera.get());
            } else {
                // If tonemapping is disabled, we must still copy the Raw Render (original_surface)
                // to the Display Surface (surface) so the user sees the output!
                copySurfacePixelsOrBlit(surface, original_surface);
            }
            surface_rebuilt = true;
        }

        display_post_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - display_post_start).count();
        // Ayni sayi rt.perf'te de dursun ki `loop.*` tablosu kendi icinde
        // toplansin; viewport.frame_telemetry'ye bakmak zorunda kalinmasin.
        ::rtperf::recordFast("loop.display_post", display_post_ms);

        if (surface_rebuilt &&
            stylize_post_active &&
            !stylize_applied_by_tonemap &&
            surface) {
            bool stylized_on_gpu = false;

            // GPU-direct path (OptiX): run the stylize on-device using the resident
            // AOV buffers (no readback) + the already-graded surface, exactly the
            // same StylizeCore math as the CPU path. Falls back to CPU on any
            // failure (size mismatch, missing AOVs, rebuild in progress, sample 0).
            if (isActiveRenderBackendGpu() && g_backend && scene.camera &&
                g_backend->getCurrentSampleCount() >= 1) {
                const Camera& cam = *scene.camera;
                const WorldData gw = ray_renderer.world.getGPUData();

                StylizeGPU::KernelParams kp;
                kp.frame_index = gw.frame_count;
                kp.cam_lower_left = float3{ cam.lower_left_corner.x, cam.lower_left_corner.y, cam.lower_left_corner.z };
                kp.cam_horizontal = float3{ cam.horizontal.x, cam.horizontal.y, cam.horizontal.z };
                kp.cam_vertical   = float3{ cam.vertical.x, cam.vertical.y, cam.vertical.z };
                kp.cam_origin     = float3{ cam.origin.x, cam.origin.y, cam.origin.z };
                kp.ray_origin     = float3{ cam.lookfrom.x, cam.lookfrom.y, cam.lookfrom.z };
                // Raw nishita values — the kernel applies the same clamps as makeStylizeAOV.
                kp.sun_direction  = float3{ gw.nishita.sun_direction.x, gw.nishita.sun_direction.y, gw.nishita.sun_direction.z };
                kp.sun_size       = gw.nishita.sun_size;
                kp.sun_elevation  = gw.nishita.sun_elevation;
                kp.clouds_enabled = gw.nishita.clouds_enabled != 0 ? 1 : 0;
                kp.cloud_coverage = gw.nishita.cloud_coverage;
                kp.cloud_density  = gw.nishita.cloud_density;
                kp.cloud_scale    = gw.nishita.cloud_scale;
                kp.cloud_offset_x = gw.nishita.cloud_offset_x;
                kp.cloud_offset_z = gw.nishita.cloud_offset_z;
                kp.cloud_seed     = gw.nishita.cloud_seed;

                const StylizeCore::StyleProfileCore profile =
                    Stylize::makeCoreProfile(ray_renderer.stylizeMode.profile);
                stylized_on_gpu = g_backend->applyStylizeGPU(surface, kp, profile);
            }

            if (!stylized_on_gpu) {
                // CPU fallback: the CPU AOV accumulation buffers are empty on the GPU
                // render path, so pull the primary-hit AOVs to the host first, then run
                // the full surface-locked stylize (CPU path already fills them).
                bool validAov = ray_renderer.cpu_accumulation_valid;
                if (isActiveRenderBackendGpu()) {
                    validAov = g_backend && scene.camera &&
                        ray_renderer.fillStylizeAOVFromBackend(g_backend.get(), *scene.camera);
                }
                applyStylizeToSurfaceWithCamera(surface, ray_renderer, validAov, scene.camera.get());
            }
            // Log only when the active stylize path changes, so it confirms which
            // backend ran without spamming every frame.
            static int s_lastStylizePath = -1;   // -1 unknown, 0 CPU, 1 GPU
            const int curStylizePath = stylized_on_gpu ? 1 : 0;
            if (curStylizePath != s_lastStylizePath) {
                s_lastStylizePath = curStylizePath;
                SCENE_LOG_INFO(std::string("Stylize path: ") +
                    (stylized_on_gpu ? "GPU (CUDA/OptiX)" : "CPU"));
            }
            post_processing_happened = true;
        }
        stylize_redisplay = false;   // one-shot redisplay request consumed

        // [DIAG] Log display pipeline state — separate counter for Rendered mode
        {
            static int s_diagDisplayFrame = 0;
            static int s_diagDisplayRendered = 0;
            ++s_diagDisplayFrame;
            const bool inRenderedMode = (ui.viewport_settings.shading_mode == 2);
            if (inRenderedMode) ++s_diagDisplayRendered;
            const bool shouldLog = (s_diagDisplayFrame <= 5) || 
                                   (inRenderedMode && s_diagDisplayRendered <= 15);
            if (shouldLog) {
                auto hexPixel = [](Uint32 v) {
                    char buf[16]; snprintf(buf, sizeof(buf), "%08X", v); return std::string(buf);
                };
                Uint32 origP0 = (original_surface && original_surface->pixels) 
                    ? static_cast<Uint32*>(original_surface->pixels)[0] : 0xDEADCAFE;
                Uint32 surfP0 = (surface && surface->pixels) 
                    ? static_cast<Uint32*>(surface->pixels)[0] : 0xDEADCAFE;
                
            }
        }

        // Image save
        if (ui_ctx.render_settings.save_image_requested && original_surface) {
            ui_ctx.render_settings.save_image_requested = false;

            std::string path = saveFileDialogW(L"PNG Files\0*.png\0All Files\0*.*\0");
            if (!path.empty()) {
                if (SaveSurface(surface, path.c_str(), ui_ctx.render_settings.transparent_background)) {
                    SCENE_LOG_INFO("Image saved to: " + path);
                }
                else {
                    SCENE_LOG_ERROR("Image save failed!");
                }
            }
        }
        
        // ---- Animation Playback Preview ----

        static int last_playback_frame = -1;

        // Check for frame changes (Scrubbing or Playback)
        int current_playback_frame = ui_ctx.render_settings.animation_playback_frame;
        if (current_playback_frame != last_playback_frame) {
            
            // Update 3D Scene State for Live Preview
            if (!rendering_in_progress && scene.initialized) {
                float fps = static_cast<float>(ui_ctx.render_settings.animation_fps);
                if (fps <= 0.0f) fps = 24.0f;
                
                int start_frame = ui_ctx.render_settings.animation_start_frame;
                float time = Game::studioPlayerAnimationTime(
                    (current_playback_frame - start_frame) / fps);
                
                // PERFORMANCE OPTIMIZATION: 
                // Check if ANY animation data exists (file-based OR manual keyframes)
                // If no animation at all, SKIP all expensive updates - nothing to animate!
                bool has_file_animations = RigAuthoring::needsFileAnimationEvaluation(scene);
                bool has_timeline_tracks = !scene.timeline.tracks.empty();
                
                // Count actual keyframes (not just tracks) - CACHE THIS to avoid repeated iteration
                static size_t cached_total_keyframes = 0;
                static bool keyframe_cache_valid = false;
                
                if (!keyframe_cache_valid || has_timeline_tracks) {
                    cached_total_keyframes = 0;
                    for (const auto& [name, track] : scene.timeline.tracks) {
                        cached_total_keyframes += track.keyframes.size();
                    }
                    keyframe_cache_valid = true;
                }
                bool has_manual_keyframes = cached_total_keyframes > 0;
                const bool has_active_render_gpu_backend = (g_backend != nullptr);
                
                // DEBUG: Uncomment to trace animation state
                // SCENE_LOG_INFO("[ANIM DEBUG] Frame " + std::to_string(current_playback_frame) + 
                //                " | FileAnims=" + std::to_string(has_file_animations) +
                //                " | Tracks=" + std::to_string(scene.timeline.tracks.size()) +
                //                " | Keyframes=" + std::to_string(cached_total_keyframes));
                
                // SKIP EVERYTHING if no animations exist at all
                if (!has_file_animations && !has_manual_keyframes) {
                    // No animation data: playhead can move without invalidating the scene.
                    last_playback_frame = current_playback_frame;
                    // FAST PATH: Skip all expensive work below
                    // ...except the sky: RT clouds are a function of the frame
                    // (cloud time + wind drift). setCloudState already reset the
                    // accumulation, but auto-progressive is off while playing, so
                    // without this a clouds-only scene never re-rendered in play.
                    auto* vkRender = dynamic_cast<Backend::VulkanBackendAdapter*>(g_backend.get());
                    if (vkRender && vkRender->cloudRtRendering()) start_render = true;
                }
                else {
                    // We have some animation data - process accordingly
                    auto* hairRtBackend=dynamic_cast<Backend::VulkanBackendAdapter*>(g_backend.get());
                    Hair::RasterPoseHandoff::Scope postHairRt(has_file_animations&&hairRtBackend&&ui.viewport_settings.shading_mode==2&&ui.timeline.isPlaying()&&!ui.isAnyViewportToolActive(),false,true);
                    if(hairRtBackend)postHairRt.frame.physicsDevice=hairRtBackend->getVulkanDevice();
                    
                    if (has_file_animations) {
                        // File-based animations present - need full update (Assimp skinning, node hierarchy)
                        RTPERF_FRAME_SCOPE("loop.timeline_post_update");
                        auto* vkAuthor=dynamic_cast<Backend::VulkanBackendAdapter*>(g_backend.get());
                        auto* vkDevice=vkAuthor?vkAuthor->getVulkanDevice():nullptr;
                        RigAuthoring::AuthoringGpuScope authorGpu(has_active_render_gpu_backend&&vkDevice&&vkDevice->isInitialized()&&vkDevice->hasSkinningPipeline()&&!ui.isAnyViewportToolActive());
                        bool geometry_modified = ray_renderer.updateAnimationState(scene, time, 
                           !has_active_render_gpu_backend);
                        
                        // CRITICAL: Update CPU BVH so viewport 'sees' the new pose (Fixes BBox/Selection)
                        if (geometry_modified && !has_active_render_gpu_backend) {
                            ray_renderer.updateBVH(scene, ui_ctx.render_settings.UI_use_embree);
                        }
                    }
                        // else: TimelineWidget::draw() handles manual keyframes with O(1) object lookup - FAST!
                    
                    if (has_file_animations || timeline_has_camera_keyframes) g_camera_dirty = true;
                    if (has_file_animations || timeline_has_light_keyframes) g_lights_dirty = true;
                    if (has_file_animations) markWorldDirty();
                    
                    // Update Backend if needed
                        if (has_active_render_gpu_backend) {
                        // PERFORMANCE: Only update geometry if file-based animations modified it
                        if (has_file_animations) {
                            if (g_backend) {
                                auto* vk=dynamic_cast<Backend::VulkanBackendAdapter*>(g_backend.get());
                                const bool topology=g_vulkan_rebuild_pending||g_scene_geometry_generation.load(std::memory_order_acquire)!=g_render_backend_synced_geometry_generation.load(std::memory_order_acquire);
                                // Keep the original edit/seek and non-hair scene path.
                                const bool rtPoseOnly=vk&&postHairRt.frame.deferring&&!topology&&ray_renderer.getHairSystem().getGroomCount()>0;
                                if(!rtPoseOnly)g_backend->updateGeometry(scene.world.objects);
                                if(rtPoseOnly||!ray_renderer.finalBoneMatrices.empty())g_backend->updateSceneGeometry(scene.world.objects,ray_renderer.finalBoneMatrices);
                            }
                        } else if (wind_active) {
                            if (g_backend) g_backend->updateInstanceTransforms(scene.world.objects);
                        } else if (has_manual_keyframes) {
                            // PERFORMANCE CRITICAL: 
                            // updateTLASMatricesOnly calls syncInstanceTransforms which iterates ALL 2M objects!
                            // This was causing 5 second delays per frame.
                            //
                            // TimelineWidget::draw() already updated the transforms via th->setBase().
                            // We DON'T need to sync transforms from CPU Triangle objects to GPU instances.
                            // Instead, we just need to trigger a TLAS rebuild with the EXISTING instance data.
                            //
                            // The GPU instances already have correct transforms from the last build.
                            // Manual keyframe transforms are applied to CPU Triangle->TransformHandle,
                            // which OptiX instances already reference.
                            //
                            // SKIP: optix_gpu.updateTLASMatricesOnly(scene.world.objects);
                            // SKIP: g_gpu_refit_pending = true; // This also calls updateTLASMatricesOnly!
                            // 
                            // TimelineWidget::draw() already updated instance transforms and called rebuildTLAS()
                            // We don't need to do anything here - just let the updated TLAS be used.
                            //
                            // REMOVED: optix_gpu.rebuildTLAS(); // Already done in TimelineWidget
                        }
                        
                        if(postHairRt.finish())ray_renderer.uploadHairToGPU();postHairRt.close();
                        // If !has_file_animations && !has_manual_keyframes, we don't reach here
                        
                        if ((has_file_animations || timeline_has_camera_keyframes) && scene.camera) {
                            ray_renderer.syncCameraToBackend(*scene.camera);
                        }

                        // Timeline material keys already use per-slot updates.
                        // Keep the expensive full material sync only for explicit
                        // dirty-state rebuilds that still need one catch-up upload.
                        if (g_materials_dirty || g_texture_pool_dirty) {
                            ray_renderer.updateBackendMaterials(scene);
                            syncMaterialBufferToViewportBackend(scene, ray_renderer);
                            g_materials_dirty = false;
                            g_texture_pool_dirty = false;
                        }

                        if (g_gas_volumes_dirty) {
                            ray_renderer.updateBackendGasVolumes(scene);
                            g_gas_volumes_dirty = false;
                        }

                        // Reset accumulation for new frame
                        g_backend->resetAccumulation();
                        
                        // Clear dirty flags since we just updated manually
                        g_camera_dirty = false;
                        g_lights_dirty = false;
                        g_world_dirty = false;
                    } else {
                        // Reset CPU accumulation for new frame
                        ray_renderer.resetCPUAccumulation();
                    }
                    
                    // Trigger preview render
                    start_render = true;
                }
            }
            
            last_playback_frame = current_playback_frame;
        }
        
        // ============ CYCLES-STYLE AUTO-PROGRESSIVE ACCUMULATION ============
        // When camera is stationary, keep accumulating samples until max is reached
        // SKIP during animation playback, when paused, or in Solid/Matcap mode
        // (raster viewport modes don't use sample accumulation)
        bool is_playing = ui_ctx.render_settings.animation_is_playing;
        bool is_paused = ui_ctx.render_settings.is_render_paused;
        const bool in_rendered_mode = (ui.viewport_settings.shading_mode == 2);

        if (scene.initialized &&
            !camera_moved_recently &&
            !start_render &&
            !is_playing &&
            !is_paused &&
            !skip_backend_for_anim) {  // Don't accumulate when animation render owns backend

            if (in_rendered_mode) {
                bool accumulation_complete = false;

                if (isActiveRenderBackendGpu()) {
                    accumulation_complete = g_backend ? g_backend->isAccumulationComplete() : false;
                } else {
                    accumulation_complete = ray_renderer.isCPUAccumulationComplete();
                }

                if (!accumulation_complete) {
                    // Automatically trigger next sample pass
                    start_render = true;
                }
            } else {
                Backend::IBackend* viewportBackend =
                    getActiveViewportBackendForShading(ui.viewport_settings.shading_mode);
                if (viewportBackend && viewportBackend->needsViewportRender()) {
                    // Interactive raster modes are event-driven rather than sample-driven.
                    // If the backend marked itself dirty (material edit, mesh paint,
                    // texture upload, project restore), wake the render loop even while
                    // the UI is otherwise idle.
                    start_render = true;
                }
            }
        }

        // ===========================================================================
        // TEXTURE UPDATE OPTIMIZATION
        // Only update texture when there's actual rendering happening
        // ===========================================================================
        bool accumulation_done_for_display = false;
        if (!in_rendered_mode) {
            // Solid/Matcap: raster viewport has no progressive accumulation.
            // A redraw is complete in the same frame. Keeping the persistent
            // flag true when did_render_this_frame is true creates a latch:
            // the frame keeps the loop awake, so another frame is drawn, so
            // the flag never reaches the old conditional clear.
            accumulation_done_for_display = !did_render_this_frame;
            render_settings.is_rendering_active = false;
        } else if (isActiveRenderBackendGpu()) {
            accumulation_done_for_display = skip_backend_for_anim ? true :
                (g_backend ? g_backend->isAccumulationComplete() : false);
            if (accumulation_done_for_display) {
                render_settings.is_rendering_active = false;
            }
        } else {
            accumulation_done_for_display = ray_renderer.isCPUAccumulationComplete();
            if (accumulation_done_for_display) {
                render_settings.is_rendering_active = false;
            }
        }

        // ── RTAPI VIEWPORT CAPTURE ──────────────────────────────────────────
        // Publish the SAME surface the viewport displays, so an automated probe
        // measures what the viewer sees rather than a separate re-render. The
        // call is a no-op unless rt.viewport.capture(True) was requested, and it
        // copies — no SDL_Surface pointer escapes into the API layer.
        if (surface && rtapi::viewportCaptureEnabled()) {
            SDL_Surface* probe_src = SDL_ConvertSurfaceFormat(surface, SDL_PIXELFORMAT_RGBA32, 0);
            if (probe_src) {
                if (SDL_LockSurface(probe_src) == 0) {
                    rtapi::publishViewportFrame(probe_src->pixels, probe_src->w,
                                                probe_src->h, probe_src->pitch);
                    SDL_UnlockSurface(probe_src);
                }
                SDL_FreeSurface(probe_src);
            }
        }

        // ── RTAPI TARGETED FINAL-RENDER OUTPUT ──────────────────────────────
        // Save only after the canonical display pipeline above has produced the
        // same denoised/tonemapped/stylized `surface` the Render Result shows.
        // This keeps Python and CLI automation bit-for-bit on the viewport path.
        if (rtapi::renderOutputPending()) {
            const rtapi::RenderJobInfo job = rtapi::renderStatus();
            const bool reached_target =
                job.target_samples > 0 && job.current_samples >= job.target_samples;
            if (in_rendered_mode && (accumulation_done_for_display || reached_target)) {
                const std::string output_path = rtapi::renderOutputPath();
                const bool saved = surface && SaveSurface(
                    surface, output_path.c_str(), ui_ctx.render_settings.transparent_background);
                if (saved) {
                    rtapi::completeRenderOutput(true);
                    SCENE_LOG_INFO("[RtApi Render] Complete: " + output_path);
                    if (!cli_render_mode) {
                        ui.addViewportMessage("Render saved: " + output_path, 5.0f,
                                              ImVec4(0.35f, 1.0f, 0.5f, 1.0f));
                    }
                } else {
                    const std::string error = surface
                        ? "failed to encode/write PNG"
                        : "render surface is unavailable";
                    rtapi::completeRenderOutput(false, error);
                    SCENE_LOG_ERROR("[RtApi Render] " + error + ": " + output_path);
                    app_exit_code = 3;
                }
                if (cli_render_mode) quit = true;
            } else {
                // Hidden CLI windows have no interaction to wake them; explicitly
                // keep the progressive main-loop render advancing to completion.
                start_render = true;
            }
        }

        // ── VIEWPORT-DRIVEN SEQUENCE SAVE STATE MACHINE ──────────────────────
        // Renders an animation to disk through the interactive viewport itself.
        // Each frame accumulates to the interactive quality (max_samples / adaptive
        // noise); when it converges we save EXACTLY what the viewport shows — the
        // display `surface` already carries the viewport's tonemap + stylize +
        // denoise (produced just above at the display/post block) — then advance the
        // timeline one frame and let the UI's normal per-frame sim/animation scrub +
        // render drive the next one. No separate render path, so the sequence output
        // is identical to (and as fast as) what the user sees while scrubbing.
        if (g_seq_save_active) {
            if (rendering_stopped_gpu.load() || rendering_stopped_cpu.load()) {
                g_seq_save_active = false;
                rendering_in_progress = false;
                ui_ctx.is_animation_mode = false;
                ui_ctx.render_settings.animation_render_locked = false;
                g_camera_dirty = g_lights_dirty = true;
                markWorldDirty();
                SCENE_LOG_INFO("[SeqSave] Cancelled at frame " + std::to_string(g_seq_save_frame));
                if (cli_seq_mode) {
                    // Cancelled by user / error in headless mode — exit cleanly.
                    quit = true;
                }
            } else if (in_rendered_mode && isActiveRenderBackendGpu() && g_backend) {
                if (accumulation_done_for_display) {
                    if (!g_seq_save_dir.empty() && surface) {
                        char fn[512];
                        std::snprintf(fn, sizeof(fn), "%s/frame_%04d.png",
                                      g_seq_save_dir.c_str(), g_seq_save_frame);
                        if (SaveSurface(surface, fn, ui_ctx.render_settings.transparent_background))
                            SCENE_LOG_INFO("[SeqSave] Saved " + std::string(fn));
                        else
                            SCENE_LOG_ERROR("[SeqSave] Failed to save " + std::string(fn));

                        // Mirror to the animation preview panel.
                        {
                            std::lock_guard<std::mutex> lock(ui_ctx.animation_preview_mutex);
                            const size_t pc = (size_t)surface->w * surface->h;
                            if (ui_ctx.animation_preview_buffer.size() != pc) {
                                ui_ctx.animation_preview_buffer.resize(pc);
                                ui_ctx.animation_preview_width = surface->w;
                                ui_ctx.animation_preview_height = surface->h;
                            }
                            std::memcpy(ui_ctx.animation_preview_buffer.data(),
                                        surface->pixels, pc * sizeof(uint32_t));
                            ui_ctx.animation_preview_ready = true;
                        }
                    }

                    if (g_seq_save_frame >= g_seq_save_end) {
                        g_seq_save_active = false;
                        rendering_in_progress = false;
                        ui_ctx.is_animation_mode = false;
                        ui_ctx.render_settings.animation_render_locked = false;
                        g_camera_dirty = g_lights_dirty = true;
                        markWorldDirty();
                        SCENE_LOG_INFO("[SeqSave] Sequence complete (last frame " +
                                       std::to_string(g_seq_save_frame) + ").");
                        if (cli_seq_mode) {
                            // All frames saved — exit with success code.
                            quit = true;
                        }
                    } else {
                        ++g_seq_save_frame;
                        ui.timeline.setCurrentFrame(g_seq_save_frame);
                        scene.timeline.current_frame = g_seq_save_frame;
                        render_settings.animation_current_frame = g_seq_save_frame;
                        ui_ctx.render_settings.animation_current_frame = g_seq_save_frame;
                        if (g_backend) g_backend->resetAccumulation();
                        start_render = true;   // render the next frame
                    }
                } else {
                    start_render = true;       // keep accumulating this frame
                }
            }
        }

        // Only update texture if rendering is active, if we just applied a tonemap, or if UI needs it
        static bool last_texture_updated = false;
        
        // Force update if accumulation count changed, if we are in final render, 
        // if explicitly requested, OR if post-processing just happened.
        bool needs_texture_update = !accumulation_done_for_display || !last_texture_updated ||
                                     did_render_this_frame || post_processing_happened;
        
        // ===========================================================================
        // IDLE TIER SYSTEM
        //
        // Tier 0 – ACTIVE     : Rendering / camera / painting / drag  → full speed
        // Tier 1 – INTERACT   : Brush hover, UI focus, mouse on vp    → ~60 FPS
        // Tier 2 – LIGHT      : Foreground but nothing happening      → ~20 FPS
        // Tier 3 – DORMANT    : Foreground, fully still               → event-wait
        // Tier 4 – BACKGROUND : Window not focused                    → event-wait (long)
        //
        // GPU cost: T0 > T1 > T2 > T3 ≈ 0 > T4 ≈ 0
        // ===========================================================================

        // --- Window state ---
        const Uint32 win_flags = SDL_GetWindowFlags(window);
        const bool window_focused  = (win_flags & SDL_WINDOW_INPUT_FOCUS) != 0;
        const bool window_visible  = (win_flags & SDL_WINDOW_MINIMIZED) == 0;

        // --- Input state snapshot ---
        const auto& io = ImGui::GetIO();
        const bool ui_interacting = io.WantCaptureMouse || io.WantCaptureKeyboard;
        const Uint32 mouse_buttons = SDL_GetMouseState(nullptr, nullptr);
        const bool left_mouse_down = (mouse_buttons & SDL_BUTTON(SDL_BUTTON_LEFT)) != 0;

        // --- Tool modes that need viewport alive ---
        // Single source of truth — add new tools in SceneUI::isAnyViewportToolActive()
        const bool any_brush_enabled = ui.isAnyViewportToolActive();

        const bool brush_painting = left_mouse_down && any_brush_enabled;

        // Mouse-over-viewport detection: mouse moved and NOT over ImGui panels
        static int prev_mouse_x = 0, prev_mouse_y = 0;
        int cur_mouse_x, cur_mouse_y;
        SDL_GetMouseState(&cur_mouse_x, &cur_mouse_y);
        const bool mouse_moved_on_viewport =
            window_focused && !io.WantCaptureMouse &&
            (cur_mouse_x != prev_mouse_x || cur_mouse_y != prev_mouse_y);
        prev_mouse_x = cur_mouse_x;
        prev_mouse_y = cur_mouse_y;

        // --- Classify tier ---
        // Mode-independent: direct frame signals only.
        const bool scene_load_active =
            ui.scene_loading.load() ||
            ui.scene_loading_done.load();
        // The OptiX / Vulkan-RT RENDER-backend rebuilds only affect Rendered-mode output and
        // are deliberately deferred while the interactive (Solid/Matcap) viewport is active —
        // they fire only on the switch back to Rendered (see the `!interactive_viewport_active`
        // gates below). But when OptiX / Vulkan RT is the active render backend, the inactive-
        // backend cleanup does NOT drop them, so in Solid mode they stay pending indefinitely
        // (e.g. set once by a subdivide / modifier resync) and used to keep pending_scene_refresh
        // — and thus rendering_active / tier0 — true every frame, pinning the CPU at full speed
        // until a Rendered round-trip consumed them. They cannot change the Solid raster image,
        // so don't let a deferred render-backend rebuild hold the interactive viewport awake.
        const bool pending_scene_refresh =
            scene_load_active ||
            g_viewport_raster_rebuild_pending ||
            (g_solid_viewport_active && g_viewport_raster_scatter_update_pending) ||
            (!g_solid_viewport_active && g_vulkan_scatter_refresh_pending) ||
            (!g_solid_viewport_active && g_vulkan_rebuild_pending) ||
            (!g_solid_viewport_active && g_vulkan_geometry_append_pending) ||
            (!g_solid_viewport_active && g_optix_rebuild_pending) ||
            (g_solid_viewport_active && Backend::MeshTopologyEdits::rasterChain.active) ||
            !LiveWorld::sceneSpawns().changes().empty() || LiveWorld::rayStructureStale() ||
            LiveWorld::plantsStale(g_solid_viewport_active ? LiveWorld::SceneCopy::Raster : LiveWorld::SceneCopy::RayTraced) ||
            g_bvh_rebuild_pending;
        // A live simulation or a Studio play test changes the frame on its own:
        // without this a still mouse made the loop "dormant" - nothing presented,
        // 200 ms waits, the game on screen at ~5 fps (2026-11-18).
        const auto& playtest = Game::playtest();
        const bool live_work = playtest.active
            ? (!playtest.paused || playtest.step_pending)
            : (!g_sim_timeline_mode &&
               (ui_ctx.scene.anySimulationRuntimeEnabled() || Mech::hasActiveVehicles(ui_ctx.scene)));
        const bool rendering_active = live_work || did_render_this_frame || start_render ||
                           autonomous_anim_graph_playing || pending_scene_refresh ||
                                       ui_ctx.render_settings.is_rendering_active;

        const bool tier0_active = window_focused &&
                                   (rendering_active || camera_moved ||
                                    brush_painting || dragging ||
                                    viewport_transform_dragging);

        const bool tier1_interact = !tier0_active && window_focused &&
                                     (any_brush_enabled || ui_interacting ||
                                      mouse_moved_on_viewport);

        const bool tier2_light = !tier0_active && !tier1_interact && window_focused;

        const bool tier3_dormant = tier2_light && !ui_interacting &&
                                    !mouse_moved_on_viewport && !any_brush_enabled;

        // Background: window lost focus (alt-tab, another app on top).
        // Final render keeps running but we skip ALL presentation.
        const bool tier4_background = !window_focused;

        // Track consecutive dormant/background frames
        static int idle_frame_count = 0;
        if (tier3_dormant || tier4_background) {
            idle_frame_count++;
        } else {
            idle_frame_count = 0;
        }
        const bool skip_present = tier4_background ||
                                   (!window_visible) ||
                       ((idle_frame_count > 3) && !autonomous_anim_graph_playing);

        // --- Present / skip ---
        double display_texture_upload_ms = 0.0;
        if (!skip_present) {
            if (needs_texture_update) {
                static std::vector<Uint32> transparency_preview;
                const void* display_pixels = transparencyPreviewPixels(
                    surface, ui_ctx.render_settings.transparent_background,
                    transparency_preview);
                const int display_pitch = ui_ctx.render_settings.transparent_background
                    ? surface->w * 4 : surface->pitch;
                const auto tex_upload_start = std::chrono::steady_clock::now();
                SDL_UpdateTexture(raytrace_texture, nullptr, display_pixels, display_pitch);
                display_texture_upload_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tex_upload_start).count();
                last_texture_updated = !accumulation_done_for_display;
            }

            {
                // Draw listelerinin uretilmesi (CPU tarafi).
                RTPERF_FRAME_SCOPE("loop.imgui_render");
                frame_cycle.endUiFrame();
            }
            {
                // ★ SDL_Renderer (Windows'ta D3D11) uzerinden sunum. vsync
                //   aciksa BEKLEME de burada gorunur; yani bu bolum buyukse
                //   once "is mi, bekleme mi" diye sorulmali.
                RTPERF_FRAME_SCOPE("loop.present");
                SDL_SetRenderDrawColor(renderer, 0, 0, 0, 255);
                SDL_RenderClear(renderer);
                SDL_RenderCopy(renderer, raytrace_texture, nullptr, nullptr);
                frame_cycle.drawUi();
                frame_cycle.present();
            }

            // ★★ YALNIZCA gercekten sunulan karelerde yayinla. Atlanan karede
            // (arka plan / gorunmez pencere / idle) yayinlamak, sifirlari
            // "ekran yolu bedava" diye okunacak bir ortalamaya karistirirdi.
            {
                rtapi::DisplayPathTiming dpt;
                dpt.post_ms = display_post_ms;
                dpt.texture_upload_ms = display_texture_upload_ms;
                dpt.post_was_noop_copy = display_post_noop_copy;
                dpt.loop_period_ms = Viewport::notePresentationStats(
                    render_settings, window, active_model_path,
                    viewportModeFromShadingMode(ui.viewport_settings.shading_mode),
                    isActiveRenderBackendVulkan() ? "Vulkan" :
                        (isActiveRenderBackendOptix() ? "OptiX" : "CPU"));
                rtapi::noteDisplayPathTiming(dpt);
            }
        } else {
            // Idle — consume ImGui draw data without GPU work.
            Viewport::resetPresentationStats();
            frame_cycle.endUiFrame();
            ImGui::GetDrawData();

            if (tier4_background || !window_visible) {
                // Background / minimized: long sleep, wake only on events.
                // GPU usage drops to ~0%. Final render thread (if any) keeps going.
                const bool keep_pumping_scene_load = scene_load_active ||
                    pending_scene_refresh || (start_render && in_rendered_mode);
                SDL_WaitEventTimeout(nullptr, Viewport::backgroundWaitMilliseconds(
                    ui.timeline.isPlaying() || autonomous_anim_graph_playing ||
                        g_seq_save_active,
                    keep_pumping_scene_load, live_work));
            } else {
                // Foreground dormant: moderate wait, responsive to mouse/keyboard.
                SDL_WaitEventTimeout(nullptr, 200);
            }
        }

        // --- Throttle based on tier ---
        if (!skip_present) {
            // ★★★ Bilerek AYRI olculur. Bu uyku `loop.frame`'in icinde
            //   erirse kare "17.8 ms" gorunur ve o sure IS sanilir; oysa
            //   16 ms'i uykudur. Bir kadranin degeri ile bir olcum ayni
            //   kutuya konamaz.
            // ★★ Ve script'ten surulen bir oturum tier0'a HIC giremez
            //   (camera_moved yalnizca fare/klavyeden set edilir), yani
            //   IPC uzerinden olculen her kare hizi bu uykuyu icerir.
            RTPERF_FRAME_SCOPE("loop.throttle_sleep");
            if (tier2_light) {
                // Foreground idle → ~20 FPS
                std::this_thread::sleep_for(std::chrono::milliseconds(48));
            } else if (tier1_interact) {
                // Brush hover / UI interaction → ~60 FPS
                std::this_thread::sleep_for(std::chrono::milliseconds(16));
            }
            // tier0: full speed, no sleep -- except a running Playtest, which is
            // paced like the Player's default (60 Hz). Unpaced, an empty scene
            // spun the game clock at ~1.8 kHz (0.5 ms frames, a core burned and
            // every frame-count dependent rule/trace behaving unlike the Player).
            static auto s_playtest_frame = std::chrono::steady_clock::now();
            const auto& pace_playtest = Game::playtest();
            if (!tier2_light && !tier1_interact && pace_playtest.active && !pace_playtest.paused) {
                const auto next = s_playtest_frame + std::chrono::microseconds(16667);
                if (std::chrono::steady_clock::now() < next) {
                    std::this_thread::sleep_until(next);
                }
            }
            s_playtest_frame = std::chrono::steady_clock::now();
        }
        
        // ===========================================================================
        // DEFERRED REBUILD PROCESSING - Batched at frame end for faster UI response
        // ===========================================================================
        // ★ Kare sonunda toplanan yeniden-kurulum isi ve iterasyonun geri
        //   kalani. 40 ms'i asan kareler cogunlukla BURADA yasar
        //   (geometri/BLAS/TLAS), cizimde degil -- `max_ms` onu ayirir.
        // ★★ Ad bilerek "deferred_rebuild" DEGIL: kapsam bu noktadan
        //   iterasyonun sonuna kadar surer, yani yalnizca yeniden kurulumu
        //   olcmez. Dar bir ad, sonradan bakan birine yanlis yer gosterirdi.
        RTPERF_FRAME_SCOPE("loop.frame_tail");
        auto* rasterViewportBackend = getRasterViewportBackend();
        const bool interactive_viewport_active =
            isVulkanInteractiveViewportActive(
                rasterViewportBackend != nullptr,
                ui.viewport_settings.shading_mode);
        const bool active_optix_backend =
            (dynamic_cast<Backend::OptixBackend*>(g_backend.get()) != nullptr);
        const bool active_vulkan_render_backend =
            (dynamic_cast<Backend::VulkanBackendAdapter*>(g_backend.get()) != nullptr);
        const bool active_vulkan_raster_backend =
            (rasterViewportBackend != nullptr);

        // An OptiX backend can stay resident and dormant while Solid owns the
        // viewport. Crossing back to Rendered is therefore not necessarily a
        // backend switch and used to miss native InstanceGroups restored or
        // edited during Solid. Pay only the TLAS-only scatter refresh here.
        static bool s_prev_interactive_viewport_active = interactive_viewport_active;
        if (s_prev_interactive_viewport_active && !interactive_viewport_active &&
            active_optix_backend) {
            g_optix_rebuild_pending = true;
        }
        s_prev_interactive_viewport_active = interactive_viewport_active;


        // Tell the physics write-back to use the cheap per-mesh refit path whenever
        // the ACTIVE path supports an in-place per-node refit: raster Solid/Matcap
        // (updateRasterMeshFromTriangles), OptiX or Vulkan RT rendered
        // (updateInteractiveMesh) — each paired with a CPU Embree refit. Only the
        // CPU reference render (no GPU/raster path live) keeps the full-rebuild path.
        // Backend/mode is stable across a play session, so the one-frame lag relative
        // to the sim step (which runs earlier, in the UI pass) is harmless.
        const bool deform_refit_path_live =
            !skip_backend_for_anim &&
            ((interactive_viewport_active && rasterViewportBackend != nullptr) ||
             (!interactive_viewport_active && active_optix_backend && g_backend) ||
             (!interactive_viewport_active && active_vulkan_render_backend && g_hasVulkan && g_backend));
        scene.setDeformRefitActive(deform_refit_path_live);

        // Play -> pause quality maintenance. OptiX retains its historical one-shot
        // rebuild. Vulkan only resets accumulation: a playback-state edge is not a
        // structural scene change and must not force a full BLAS/TLAS teardown.
        {
            const bool anim_active =
                ui.timeline.isPlaying() || ui_ctx.render_settings.animation_is_playing;
            const bool water_only_animation =
                timeline_drives_water && !timeline_drives_wind && scene.animationDataList.empty();
            static bool s_prev_anim_active = false;
            if (s_prev_anim_active && !anim_active && !interactive_viewport_active &&
                !water_only_animation) {
                if (active_optix_backend) {
                    g_optix_rebuild_pending = true;
                } else if (active_vulkan_render_backend && g_backend) {
                    // Do NOT promote a Vulkan playback-state edge to a full scene
                    // teardown. Particle+gas presets can carry hundreds of particle
                    // TLAS instances, several source BLASes and a large dense volume;
                    // rebuilding all of them in one pause frame can trip Windows TDR,
                    // commonly on the second pause/play cycle.
                    //
                    // The final playing frame already synchronized transforms. Real
                    // source/pool/topology changes independently set
                    // g_vulkan_rebuild_pending in their structural-change paths.
                    // If pause-time BVH optimization is needed later, it must be a
                    // bounded TLAS-only rebuild that preserves every BLAS/buffer.
                    g_backend->resetAccumulation();
                    start_render = true;
                }
            }
            s_prev_anim_active = anim_active;
        }

        // Drop stale pending flags that belong to an inactive backend to avoid
        // repeated heavy rebuild attempts after backend/mode transitions.
        if (!active_optix_backend && g_optix_rebuild_pending) {
            g_optix_rebuild_pending = false;
        }
        if (!active_vulkan_render_backend && g_vulkan_rebuild_pending) {
            g_vulkan_rebuild_pending = false;
        }
        // Keep the raster request across project-load/backend transition frames.
        // The viewport may become active a frame later; clearing it here made
        // Solid intermittently miss its initial native foliage upload.

        if (g_mesh_cache_dirty) {
            ui.rebuildMeshCache(scene.world.objects);
            g_mesh_cache_dirty = false;
        }
        
        // ===========================================================================
        // ASYNC BVH REBUILD (Non-Blocking)
        // ===========================================================================
        if (g_gpu_refit_pending && !skip_backend_for_anim) {
            if ((g_backend || rasterViewportBackend) &&
                (isActiveRenderBackendGpu() ||
                 interactive_viewport_active)) {
                if (interactive_viewport_active && !g_viewport_raster_rebuild_pending) {
                    // Solid mode: only sync raster instance transforms (no TLAS cost)
                    if (auto* vkBackend = rasterViewportBackend) {
                        vkBackend->syncRasterInstanceTransforms(scene.world.objects);
                        // Raster consumed the immediate request, but the inactive
                        // Vulkan/OptiX RT backend still owns stale TLAS matrices.
                        // Carry that obligation across the viewport-mode boundary.
                        g_render_backend_refit_pending = true;
                    }
                } else if (!interactive_viewport_active) {
                    // Rendered mode: full TLAS refit
                    g_backend->updateInstanceTransforms(scene.world.objects);
                    g_backend->setLights(scene.lights);
                    if (scene.camera) {
                        g_backend->syncCamera(*scene.camera);
                    }
                    g_backend->resetAccumulation();
                }
                start_render = true;
            }
            g_gpu_refit_pending = false;
        }

        // CPU BVH Fast Refit (Embree only). Now does a TRUE in-place refit
        // (RTC_BUILD_QUALITY_REFIT) instead of a full rebuild — cheap for the per-frame
        // topology-stable updates that drive it (sculpt dabs, rigid/soft/fluid sim body
        // motion, transform drags). refitBVH falls back to a full rebuild when there is
        // no Embree BVH, and the Embree refit self-raises g_bvh_rebuild_pending if the
        // triangle topology actually changed.
        if (g_cpu_bvh_refit_pending && !g_bvh_rebuild_pending) {
            bool use_embree = ui_ctx.render_settings.UI_use_embree;
            if (ray_renderer.refitBVH(scene, use_embree)) {
                ray_renderer.resetCPUAccumulation();
            } else {
                // ***** No in-place refit available (non-Embree BVH). Do NOT rebuild
                //   synchronously here: a sculpt stroke sets this flag on EVERY dab,
                //   and refitBVH used to answer it with a full CPU BVH rebuild --
                //   ~200 ms per dab on a 2M-triangle scene, which is the reported
                //   "dab cost rises after a CPU -> Solid round trip". Hand it to the
                //   deferred rebuild below, which is asynchronous and coalesces a
                //   stream of requests into one build. CPU rays are not being traced
                //   while a GPU viewport is drawing, so the lag is invisible.
                g_bvh_rebuild_pending = true;
            }
            g_cpu_bvh_refit_pending = false;
        }

        if (g_bvh_rebuild_deferred_frames > 0 &&
            !g_bvh_rebuild_pending &&
            !g_vulkan_rebuild_pending &&
            !g_optix_rebuild_pending &&
            !g_viewport_raster_rebuild_pending) {
            --g_bvh_rebuild_deferred_frames;
            if (g_bvh_rebuild_deferred_frames <= 0) {
                g_bvh_rebuild_pending = true;
            }
        }

        // Particle bridge changed its live instance set this frame. The actual
        // particle_bvh rebuild happens in the CPU render block immediately before the
        // pass (zero-lag, current-frame particles). Here we only KICK a render so that
        // block is entered — gated on CPU being the active backend so a moving sim
        // costs nothing during GPU/viewport sessions (GPU refits via g_gpu_refit_pending).
        // The flag is left set for the render block to consume + clear.
        if (g_particle_cpu_geometry_dirty && !use_optix && !render_settings.use_vulkan) {
            start_render = true;
        }

        static std::future<std::shared_ptr<Hittable>> g_bvh_future;

        // CPU rendering traces this structure, so it never waits.
        const bool bvhMayWait = interactive_viewport_active || active_vulkan_render_backend || active_optix_backend;
        // Objects may be born every frame. Their rebuild waits for the running one and for its
        // turn; asking at once would throw away each unfinished structure and never end with one.
        static std::chrono::steady_clock::time_point nextSpawnBvh{};
        if (LiveWorld::rayStructureStale() && !g_bvh_future.valid() &&
            (!bvhMayWait || std::chrono::steady_clock::now() >= nextSpawnBvh)) {
            LiveWorld::clearRayStructureStale();
            g_bvh_rebuild_pending = true;
            nextSpawnBvh = std::chrono::steady_clock::now() + std::chrono::seconds(1);
        }
        if (g_bvh_rebuild_pending &&
            !(bvhMayWait && std::chrono::steady_clock::now() < Backend::MeshTopologyEdits::bvhHold)) {
            ++g_cpu_bvh_requested_generation;

            // Always keep CPU BVH up to date (async) even while GPU backends are active.
            // Solid/Vulkan sessions otherwise leave CPU BVH stale and CPU render appears empty.
            if (!g_bvh_future.valid()) {
                // Determine if we actually need it (if using OptiX, maybe unnecessary?)
                // But picking (selection) uses CPU BVH. So we DO need it eventually.
                // Async allows it to happen without freezing.

                // Sync transform-handle based geometry to CPU-space before snapshot.
                // Runs on the main thread before the async BVH build is dispatched.
                ui.syncAllTransformedVertices(scene);
                // Vertices are now in world-space; mark UI flag so the first
                // mouse-click selection won't redundantly re-sync them.
                ui.picking_vertices_synced = true;
                
                // Copy list of objects for thread safety (prevents crashes if objects deleted from vector)
                std::vector<std::shared_ptr<Hittable>> objects_copy = scene.world.objects;
                bool use_embree = ui_ctx.render_settings.UI_use_embree;
                
                if (!interactive_viewport_active) {
                    ui.addViewportMessage("Rebuilding BVH...", 10.0f);
                }
                g_cpu_bvh_future_generation = g_cpu_bvh_requested_generation;
                
                // Capture by MOVE to avoid second copy (Save 1x copy of millions of shared_ptrs)
                g_bvh_future = std::async(std::launch::async, [objs = std::move(objects_copy), use_embree]() -> std::shared_ptr<Hittable> {
#ifndef RT_PLAYER
                     std::lock_guard topologyLock(Vegetation::topologyMutex());
#endif
                     // Empty scene guard - prevents freeze when last object is deleted
                     if (objs.empty()) {
                         return nullptr;
                     }
                     
                     if (use_embree) {
                         auto bvh = std::make_shared<EmbreeBVH>();
                         bvh->build(objs);
                         return std::dynamic_pointer_cast<Hittable>(bvh);
                     } else {
                         // Fallback to ParallelBVH (CPU)
                         // Note: 0.0, 1.0 are time parameters for motion blur (shutter open/close)
                         return std::make_shared<ParallelBVHNode>(objs, 0, objs.size(), 0.0f, 1.0f, 0);
                     } 
                });
            }
            g_bvh_rebuild_pending = false;
        }
        
        // Check Async Result
        if (g_bvh_future.valid()) {
            if (g_bvh_future.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready) {
                try {
                    const uint64_t completed_generation = g_cpu_bvh_future_generation;
                    auto new_bvh = g_bvh_future.get();
                    g_cpu_bvh_future_generation = 0;

                    if (completed_generation != g_cpu_bvh_requested_generation) {
                        // A newer topology request arrived while this async build was in flight.
                        // Discard the stale result and queue a fresh rebuild from current scene state.
                        g_bvh_rebuild_pending = true;
                    }
                    else {
                        // CRITICAL OPTIMIZATION: Destroy OLD BVH on a background thread!
                        // Replacing 'scene.bvh' triggers the destructor of the old BVH.
                        // For large scenes, recursively destroying millions of nodes on the Main Thread 
                        // causes a massive freeze (blocking GPU commands/UI).
                        auto old_bvh = scene.bvh;
                        scene.bvh = new_bvh;

                        // A full rebuild produces an up-to-date BVH, so it supersedes any
                        // deferred (lazy) sculpt refit — clear the debt to avoid a redundant
                        // whole-mesh refit on the next pick.
                        g_cpu_bvh_stale = false;

                        if (old_bvh) {
                            std::thread([old_bvh]() {
                                // old_bvh goes out of scope here and is destroyed in background
                            }).detach();
                        }
                        
                        ray_renderer.resetCPUAccumulation();
                        start_render = true;
                        render_settings.is_rendering_active = true;
                        if (!interactive_viewport_active) {
                            ui.clearViewportMessages();
                            if (new_bvh) {
                                ui.addViewportMessage("Async BVH Rebuild Complete", 2.0f);
                            } else {
                                ui.addViewportMessage("BVH cleared for empty scene", 2.0f);
                            }
                        }
                    }
                } catch (const std::exception& e) {
                   SCENE_LOG_WARN(std::string("BVH Rebuild Failed: ") + e.what());
                }
            }
        }
        
        // Scatter topology-only OptiX path: retain source BLAS/SBT/materials.
        if (g_optix_scatter_refresh_pending && active_optix_backend && g_hasOptix &&
            !interactive_viewport_active && !skip_backend_for_anim && !g_optix_rebuilding) {
            auto* optixBackend = dynamic_cast<Backend::OptixBackend*>(g_backend.get());
            const bool refreshed = optixBackend && optixBackend->refreshScatterInstances();
            g_optix_scatter_refresh_pending = false;
            if (refreshed) {
                g_geometry_dirty = false;
                start_render = true;
                g_camera_dirty = true;
            } else {
                g_optix_rebuild_pending = true;
            }
        }

        // -----------------------------------------------------------------
        // ASYNC OPTIX REBUILD (Non-blocking)
        // -----------------------------------------------------------------
        if (g_optix_rebuild_pending && active_optix_backend && g_hasOptix && !interactive_viewport_active && !skip_backend_for_anim) {
            // Only start if not already rebuilding
            if (!g_optix_rebuilding) {
                ui.addViewportMessage("Rebuilding OptiX Geometry...", 10.0f);
                
                // CRITICAL FIX: Ensure GPU is completely idle before freeing/modifying geometry
                if (g_hasCUDA) cudaDeviceSynchronize();

                auto& renderer_ref = ray_renderer;
                
                // CRITICAL FIX: Set global flag to pause rendering in OptixWrapper
                g_optix_rebuild_in_progress.store(true, std::memory_order_release);

                // CRITICAL FIX: COPY the objects list to avoid race condition with Main Thread modifications 
                // such as syncInstancesToScene or object deletion.
                std::vector<std::shared_ptr<Hittable>> objects_snapshot = collectVisibleSceneObjects(scene);

                g_optix_future = std::async(std::launch::async, [objects_snapshot, &renderer_ref]() {
                    // Use the snapshot instead of direct reference to scene.world.objects
                    renderer_ref.rebuildBackendGeometryWithList(objects_snapshot);
                });
                
                g_optix_rebuilding = true;
                g_optix_rebuild_pending = false; // Only clear when we actually start the rebuild
            }
            // Else: Keep g_optix_rebuild_pending = true so it triggers after current rebuild finishes
        }
        
        // Check if async OptiX rebuild is complete
        if (g_optix_rebuilding && g_optix_future.valid() && !skip_backend_for_anim) {
            if (g_optix_future.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready) {
                try {
                    g_optix_future.get();

                    applyPendingDeleteVisibilityToBackend(scene, g_backend.get());
                    if (g_backend) g_backend->resetAccumulation();
                    ui.clearViewportMessages();
                    ui.addViewportMessage("OptiX Rebuild Complete", 2.0f);
                    
                    // CRITICAL FIX: Mark all scene data dirty after rebuild to force re-sync
                    g_camera_dirty = true;
                    g_lights_dirty = true;
                    markWorldDirty();
                    g_needs_optix_sync.store(true, std::memory_order_release);
                    // The snapshot rebuild just consumed the topology dirty
                    // state. Leaving this set lets the central scene-sync path
                    // immediately launch a second full cleanup/rebuild.
                    g_geometry_dirty = false;
                    
                    start_render = true;
                } catch (const std::exception& e) {
                    SCENE_LOG_WARN(std::string("OptiX Rebuild Failed: ") + e.what());
                }
                g_optix_rebuilding = false;
                // CRITICAL FIX: Resume rendering
                g_optix_rebuild_in_progress.store(false, std::memory_order_release);
            }
        }
        
        
        // -----------------------------------------------------------------
        // VULKAN REBUILD (Synchronous for now)
        // -----------------------------------------------------------------
        if (g_optix_rebuild_pending && active_vulkan_render_backend && !skip_backend_for_anim) {
            g_vulkan_rebuild_pending = true;
            g_optix_rebuild_pending = false; // Redirected
        }

        // Plants the world's ledger hid or gave back: only their masks change. A copy that is not
        // on screen catches up when it is.
        if (interactive_viewport_active && active_vulkan_raster_backend && !skip_backend_for_anim &&
            LiveWorld::plantsStale(LiveWorld::SceneCopy::Raster)) {
            LiveWorld::clearPlantsStale(LiveWorld::SceneCopy::Raster);
            auto* vkBackend = dynamic_cast<Backend::VulkanBackendAdapter*>(rasterViewportBackend);
            if (vkBackend && !g_viewport_raster_rebuild_pending && !g_viewport_raster_scatter_update_pending) {
                g_viewport_raster_scatter_update_pending = !vkBackend->applyRasterScatterVisibility();
                vkBackend->resetAccumulation();
            }
            start_render = true;
            g_camera_dirty = true;
        }
        if (!interactive_viewport_active && !skip_backend_for_anim &&
            LiveWorld::plantsStale(LiveWorld::SceneCopy::RayTraced)) {
            LiveWorld::clearPlantsStale(LiveWorld::SceneCopy::RayTraced);
            if (!active_vulkan_render_backend) {
                // CPU and OptiX trace one scene object per plant.
                InstanceManager::getInstance().rebuildSceneObjects(scene);
                g_bvh_rebuild_pending = true;
                g_optix_rebuild_pending |= active_optix_backend;
            } else if (!g_vulkan_rebuild_pending && !g_vulkan_scatter_refresh_pending) {
                auto* vkBackend = dynamic_cast<Backend::VulkanBackendAdapter*>(g_backend.get());
                g_vulkan_scatter_refresh_pending = !vkBackend->applyRtScatterVisibility();
            }
            start_render = true;
            g_camera_dirty = true;
        }

        if (g_viewport_raster_scatter_update_pending && active_vulkan_raster_backend &&
            interactive_viewport_active && g_hasVulkan && !skip_backend_for_anim) {
            if (auto* vkBackend = dynamic_cast<Backend::VulkanBackendAdapter*>(rasterViewportBackend)) {
                const bool refreshed = vkBackend->refreshRasterScatterInstances();
                g_viewport_raster_scatter_update_pending = false;
                if (!refreshed) {
                    g_viewport_raster_rebuild_pending = true;
                } else {
                    vkBackend->resetAccumulation();
                    start_render = true;
                    g_camera_dirty = true;
                }
            }
        }

        // Objects born or removed while the world runs. A viewport that cannot take them now
        // builds the scene when it is shown again. The raster request waits here: raised at once
        // it would build the hidden viewport for every birth in the ray traced view.
        static bool raster_missed_spawns = false;
        if (raster_missed_spawns && interactive_viewport_active) {
            raster_missed_spawns = false;
            g_viewport_raster_rebuild_pending = true;
        }
        if (!LiveWorld::sceneSpawns().changes().empty() && !skip_backend_for_anim) {
            std::vector<std::string> gone;
            static size_t materials = 0;
            const bool traced = !interactive_viewport_active && active_vulkan_render_backend && g_hasVulkan;
            auto* vkBackend = traced ? dynamic_cast<Backend::VulkanBackendAdapter*>(g_backend.get())
                : active_vulkan_raster_backend && g_hasVulkan
                ? dynamic_cast<Backend::VulkanBackendAdapter*>(rasterViewportBackend) : nullptr;
            const bool applied = traced
                ? AppRuntime::applyRtSpawnChanges(g_vulkan_rebuild_pending || g_geometry_dirty ? nullptr : vkBackend,
                                                  scene, &g_render_backend_synced_geometry_generation, &gone)
                : AppRuntime::applySpawnChanges(vkBackend, &gone);
            if (applied) {
                syncNewMaterials(scene, ray_renderer, materials);
                vkBackend->resetAccumulation();
            }
            // The copy that did not take the change is built in full, now or when it is shown.
            raster_missed_spawns |= traced && applied;
            g_viewport_raster_rebuild_pending |= !applied;
            if (!traced || !applied) {
                g_geometry_dirty = true;
                g_vulkan_rebuild_pending = true;
            }
            // The panel compares object counts; one born and one gone keep the count.
            scene.requestUiMeshCacheRebuild();
            start_render = true;
            g_camera_dirty = true;
            // Never leave the gizmo on an object that is no longer there.
            const auto left = [&](const SelectableItem& item) {
                const std::string& node = item.mesh_object ? item.mesh_object->nodeName : item.name;
                return std::find(gone.begin(), gone.end(), node) != gone.end();
            };
            if (!gone.empty() && (left(ui_ctx.selection.selected) ||
                std::any_of(ui_ctx.selection.multi_selection.begin(), ui_ctx.selection.multi_selection.end(), left))) {
                ui_ctx.selection.clearSelection();
            }
        }

        // Meshes with new triangles (wear, boolean, model rebuild): only they are sent again.
        if (Backend::MeshTopologyEdits::rasterChain.active && !g_viewport_raster_rebuild_pending &&
            interactive_viewport_active && active_vulkan_raster_backend && g_hasVulkan && !skip_backend_for_anim) {
            auto* vkBackend = dynamic_cast<Backend::VulkanBackendAdapter*>(rasterViewportBackend);
            if (vkBackend && swapEditedRasterMeshes(*vkBackend, scene, ray_renderer)) {
                vkBackend->resetAccumulation();
                start_render = true;
                g_camera_dirty = true;
            } else {
                g_viewport_raster_rebuild_pending = true;
            }
        }
        if (!Backend::MeshTopologyEdits::rt.empty() && !g_vulkan_rebuild_pending &&
            active_vulkan_render_backend && g_hasVulkan && !interactive_viewport_active && !skip_backend_for_anim) {
            auto* vkBackend = dynamic_cast<Backend::VulkanBackendAdapter*>(g_backend.get());
            if (vkBackend && swapEditedRenderMeshes(*vkBackend, scene, ray_renderer)) {
                g_backend->resetAccumulation();
                start_render = true;
                g_camera_dirty = true;
            } else {
                g_vulkan_rebuild_pending = true;
            }
        }

        if (g_viewport_raster_rebuild_pending && active_vulkan_raster_backend && g_hasVulkan && !skip_backend_for_anim) {
            if (auto* vkBackend = dynamic_cast<Backend::VulkanBackendAdapter*>(rasterViewportBackend)) {
                ui.addViewportMessage("Updating Solid View...", 1.0f);
                if (g_viewport_raster_cache_invalid) {
                    vkBackend->invalidateRasterGeometryCache("raster_representation_change");
                    g_viewport_raster_cache_invalid = false;
                }
                AppRuntime::buildRasterScene(*vkBackend, scene, ray_renderer);
                applyPendingDeleteVisibilityToBackend(scene, vkBackend);
                syncMaterialBufferToViewportBackend(scene, ray_renderer);
                // Hair viewport lines must be refreshed here: Renderer::uploadHairToGPU
                // feeds the viewport backend's line buffer via uploadHairViewportLines,
                // and no other pending-block covers Solid/Matcap when the render backend
                // sync is deferred (Solid mode skips syncActiveRenderBackendScene).
                // Without this call, hair stays invisible in raster until the user
                // toggles to a different backend which re-triggers uploadHairToGPU.
                ray_renderer.uploadHairToGPU();
                g_viewport_raster_rebuild_pending = false;
                g_viewport_raster_scatter_update_pending = false;
                start_render = true;
                g_camera_dirty = true;
            }
        }

        // ── Incremental append fast path (scatter / instance-add) ───────────────────
        // Try the cheap path first: if the only change is appending new HittableInstances
        // (sharing already-uploaded source BLASes), refit the TLAS in-place. Falling back
        // to the full destroy+rebuild block below would re-upload every BLAS and texture
        // in the scene — pure waste when a single asset got scattered.
        if (g_vulkan_scatter_refresh_pending && active_vulkan_render_backend && g_hasVulkan &&
            !interactive_viewport_active && !skip_backend_for_anim) {
            auto* vkBackend = dynamic_cast<Backend::VulkanBackendAdapter*>(g_backend.get());
            const bool refreshed = vkBackend && vkBackend->refreshRtScatterInstances();
            g_vulkan_scatter_refresh_pending = false;
            if (refreshed) {
                g_vulkan_geometry_append_pending = false;
                g_geometry_dirty = false;
                start_render = true;
                g_camera_dirty = true;
            } else {
                g_vulkan_rebuild_pending = true;
            }
        }

        if (g_vulkan_geometry_append_pending && active_vulkan_render_backend && g_hasVulkan && !interactive_viewport_active && !skip_backend_for_anim) {
            if (g_backend) {
                auto* vkBackend = dynamic_cast<Backend::VulkanBackendAdapter*>(g_backend.get());
                bool applied = false;
                if (vkBackend) {
                    applied = vkBackend->tryAppendGeometryIncremental(scene.world.objects);
                }
                if (applied) {
                    ray_renderer.updateBackendMaterials(scene);
                    syncMaterialBufferToViewportBackend(scene, ray_renderer);
                    g_materials_dirty = false;
                    g_texture_pool_dirty = false;
                    g_geometry_dirty = false;
                    g_backend->resetAccumulation();
                    start_render = true;
                    g_camera_dirty = true;
                } else {
                    // Incremental path declined — promote to full rebuild.
                    g_vulkan_rebuild_pending = true;
                }
                g_vulkan_geometry_append_pending = false;
            }
        }

        // ── Deforming-body refit fast path (rigid / soft / cloth sim) ───────────────
        // A simulated body (rigid / soft / fracture shard) baked new verts into its
        // source mesh this frame. Refit ONLY the changed nodes in place on the active
        // path — raster Solid (updateRasterMeshFromTriangles), OptiX or Vulkan RT
        // (updateInteractiveMesh) — instead of the full-scene teardown below. The CPU
        // picking/render BVH is refit separately (g_cpu_bvh_refit_pending, set when the
        // node was marked dirty). Promote to a full rebuild only if a refit fails
        // (topology change) or one is already queued.
        if (g_geometry_deform_pending && !skip_backend_for_anim) {
            g_geometry_deform_pending = false;
            auto deform_nodes = scene.takePendingDeformNodes();
            bool refit_ok = true;
            if (interactive_viewport_active) {
                // Solid / Matcap: refit the raster viewport mesh(es) in place.
                // Shared with the Player loop (Core/VulkanSceneSync).
                refit_ok = rasterViewportBackend && !g_viewport_raster_rebuild_pending &&
                           AppRuntime::refitRasterDeformedNodes(*rasterViewportBackend, scene,
                                                                deform_nodes);
                if (!refit_ok) g_viewport_raster_rebuild_pending = true;  // full raster rebuild fallback
                else start_render = true;  // wake the Solid viewport this frame so the refit is presented
                                           // (a full rebuild used to keep it awake via pending_scene_refresh;
                                           //  the in-place refit doesn't, so playback left a stale image)
            } else if (active_optix_backend && g_backend) {
                refit_ok = !g_optix_rebuild_pending;
                for (const auto& node : deform_nodes) {
                    if (!refit_ok) break;
                    auto tris = scene.collectNodeTriangles(node);
                    if (tris.empty() || !g_backend->updateInteractiveMesh(node, tris)) refit_ok = false;
                }
                if (refit_ok) { g_backend->resetAccumulation(); start_render = true; g_camera_dirty = true; }
                else g_optix_rebuild_pending = true;  // full OptiX rebuild fallback
            } else if (active_vulkan_render_backend && g_hasVulkan && g_backend) {
                auto* vkBackend = dynamic_cast<Backend::VulkanBackendAdapter*>(g_backend.get());
                refit_ok = (vkBackend != nullptr) && !g_vulkan_rebuild_pending;
                for (const auto& node : deform_nodes) {
                    if (!refit_ok) break;
                    auto tris = scene.collectNodeTriangles(node);
                    if (tris.empty()) {
                        // Flat (direct SoA) mesh: no facades — refit its RT BLAS straight from the SoA
                        // by node name (rigid-on-flat) instead of falling through to a full rebuild.
                        if (!vkBackend->refitFlatMeshBLAS(node)) refit_ok = false;
                    } else if (!vkBackend->updateInteractiveMesh(node, tris)) {
                        refit_ok = false;
                    }
                }
                if (refit_ok) { g_backend->resetAccumulation(); start_render = true; g_camera_dirty = true; }
                else g_vulkan_rebuild_pending = true;  // full Vulkan rebuild fallback
            }
        }

        // Slice 4: device-resident CC position-only edit — try the cheap BLAS MODE_UPDATE
        // refit BEFORE the heavy full rebuild. Same triangle count -> repoint the BLAS at the
        // freshly-evaluated device buffer + refit TLAS; on any miss fall back to a full rebuild.
        if (g_vulkan_device_cc_refit_pending && active_vulkan_render_backend && g_hasVulkan &&
            !interactive_viewport_active && !skip_backend_for_anim) {
            g_vulkan_device_cc_refit_pending = false;
            if (auto* vkBackend = dynamic_cast<Backend::VulkanBackendAdapter*>(g_backend.get())) {
                if (!vkBackend->drainDeviceResidentCCRefits()) {
                    g_vulkan_rebuild_pending = true;  // a request couldn't refit -> full rebuild
                } else {
                    start_render = true;
                    g_camera_dirty = true;
                }
            }
        }

        if (g_vulkan_rebuild_pending && active_vulkan_render_backend && g_hasVulkan && !interactive_viewport_active && !skip_backend_for_anim) {
            if (g_backend) {
                ui.addViewportMessage("Rebuilding Vulkan Geometry...", 2.0f);
                // ★ CONSUME BEFORE SERVICING. updateGeometry / syncVDBVolumesToGPU
                // below raise this flag again when a volume was skipped because its
                // grid was still regenerating. Clearing at the END of the block (as
                // this did) eats that retry, which is why a fluid SurfaceSDF renders
                // on the rebuild frame and is removed on the next publish.
                g_vulkan_rebuild_pending = false;
                // Everything up to here is in the new build: later edits start from it.
                g_render_backend_synced_geometry_generation.store(
                    g_scene_geometry_generation.load(std::memory_order_acquire), std::memory_order_release);
                g_render_mesh_edit_ledger = InPlaceMeshEditLedger{};
                Backend::MeshTopologyEdits::rt.clear();

                // [VULKAN FIX] Clear mesh registry to ensure dynamic meshes (terrain) are re-uploaded
                rebuildAccelerationForGeometry(*g_backend, scene);

                g_backend->updateGeometry(scene.world.objects);
                if (!ray_renderer.finalBoneMatrices.empty())
                    g_backend->updateSceneGeometry(scene.world.objects, ray_renderer.finalBoneMatrices);
                // Re-sync VDB SSBO after TLAS rebuild so SSBO order matches TLAS customIndex.
                ui.syncVDBVolumesToGPU(ui_ctx);
                g_gas_volumes_dirty = false;
                // Re-upload hair after full BLAS rebuild
                ray_renderer.uploadHairToGPU();
                // Upload material SSBO after geometry rebuild
                ray_renderer.updateBackendMaterials(scene);
                syncMaterialBufferToViewportBackend(scene, ray_renderer);
                syncWorldDataToBackend(g_backend.get());
                applyPendingDeleteVisibilityToBackend(scene, g_backend.get());
                g_backend->resetAccumulation();
                start_render = true;

                g_camera_dirty = true;
                g_lights_dirty = true;
                g_world_dirty = false;
            }
        }

    }
    
    // IPC server must stop before Python/rtapi teardown — the worker thread
    // enqueues lambdas into rtapi::enqueue(), which references g_ctx.
    rtipc::stop();

    // Python holds callbacks into rtapi; finalize it before invalidating the
    // facade and before renderer/UI teardown starts.
    rtpython::shutdown();
    // Release the controller and both owners of the physics world before
    // static destruction can tear down its default material.
    Game::resetRuntime();
    scene.simulation_world.removeSystem(scene.rigid_body_system.get());
    scene.rigid_body_system.reset();
    rtapi::unbind();

    // Explicitly tear down both the active renderer and the suspended OptiX
    // core while CUDA/Vulkan runtime state is still alive.
    shutdownAndResetBackendSafe("app_shutdown");
    if (g_suspended_optix_backend) {
        try { g_suspended_optix_backend->shutdown(); } catch (...) {}
        g_suspended_optix_backend.reset();
    }
    if (g_viewport_backend) {
        try { g_viewport_backend->waitForCompletion(); } catch (...) {}
        try { g_viewport_backend->shutdown(); } catch (...) {}
        g_viewport_backend.reset();
    }
    // Studio editor textures live on the SDL renderer: release them before the
    // shared runtime tears the renderer down.
    ui.releaseTerrainNodePreviewTexture();
    AppRuntime::destroyMainWindowAndImGui();
    // Perform clean-shutdown cleanup: remove StartupCrash.log since shutdown is clean.
    removeStartupCrashLogIfExists();
    AppRuntime::shutdownPlatform();
    g_sceneLog.closeLogFile();
    return app_exit_code;
}

catch (const std::exception& e) {
    // Give the stack guard page back before doing anything that needs stack. Harmless
    // when the exception was an ordinary one; the difference between a written log and
    // an access violation in the logger when it was a stack overflow.
    _resetstkoflw();
    g_fatalExitLogged = true;
    emergencyStartupLog(std::string("[FATAL] Unhandled std::exception in main: ") + e.what());
    return 1;
}
catch (...) {
    _resetstkoflw();
    g_fatalExitLogged = true;
    emergencyStartupLog("[FATAL] Unhandled unknown exception in main. "
                        "If this followed work in the node editor, suspect a stack overflow "
                        "from a cyclic node graph (Graph::addLink now refuses to create one).");
    return 1;
}
