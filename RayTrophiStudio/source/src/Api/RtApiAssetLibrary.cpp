#ifndef RT_PLAYER
#include "Api/RtApiAssetLibrary.h"
#include "Api/RtApiMaterial.h"

#include "../AssetLibrary/AssetDownloads.h"
#include "../AssetLibrary/BridgeReceiver.h"
#include "../AssetLibrary/MegascansFolder.h"
#include "../AssetLibrary/SimReadyCatalog.h"
#include "Import/StudioUsd.h"
#include "MaterialManager.h"
#include "PrincipledBSDF.h"
#include "ProjectManager.h"
#include "TriangleMesh.h"
#include "Transform.h"
#include "scene_ui.h"
#include "scene_data.h"
#include "globals.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <winhttp.h>
#pragma comment(lib, "winhttp.lib")
#endif

namespace fs = std::filesystem;
using Json = nlohmann::json;
extern SceneUI ui;
extern bool g_geometry_dirty;
extern std::atomic<uint64_t> g_scene_geometry_generation;
extern bool g_bvh_rebuild_pending;
extern bool g_optix_rebuild_pending;
extern bool g_vulkan_rebuild_pending;
extern bool g_viewport_raster_rebuild_pending;

namespace rtapi {
namespace {

constexpr double kDefaultCacheLimitGb = 20.0;
constexpr double kMinCacheLimitGb = 1.0;
constexpr double kMaxCacheLimitGb = 500.0;
constexpr uint64_t kDefaultMaxTriangles = 2000000ull;

struct PendingPlacement {
    std::string source;
    std::string id;
    std::string title;
    std::string revision;
    std::string license;
    std::string attribution;
    std::string objectName;
    std::array<float, 3> position{0.f, 0.f, 0.f};
    uint64_t maxTriangles = kDefaultMaxTriangles;
    bool importStarted = false;
};

struct AssetCredit {
    std::string objectName;
    std::string source;
    std::string id;
    std::string title;
    std::string revision;
    std::string license;
    std::string attribution;
};

struct ThumbTask {
    std::string key;
    std::future<bool> job;
};

std::string defaultCacheRoot() {
#ifdef _WIN32
    if (const char* localAppData = std::getenv("LOCALAPPDATA")) {
        if (*localAppData) {
            return (fs::path(localAppData) / "RayTrophi" / "asset_library").string();
        }
    }
#endif
    std::error_code ec;
    return (fs::temp_directory_path(ec) / "RayTrophi" / "asset_library").string();
}

std::string findSimReadyCatalogPath() {
    const std::array<fs::path, 4> candidates = {
        fs::path("assets/asset_library/simready.json"),
        fs::path("RayTrophiStudio/assets/asset_library/simready.json"),
        fs::path("../assets/asset_library/simready.json"),
        fs::path("../../RayTrophiStudio/assets/asset_library/simready.json")
    };
    for (const auto& c : candidates) {
        std::error_code ec;
        if (fs::is_regular_file(c, ec)) {
            return c.string();
        }
    }
    return candidates[0].string();
}

bool validUtf8Id(const std::string& s) {
    if (s.empty() || s.size() > 256) {
        return false;
    }
    for (unsigned char ch : s) {
        if (ch < 0x20 || ch == '/' || ch == '\\' || ch == ':') {
            return false;
        }
    }
    return s.find("..") == std::string::npos;
}

std::string stateToString(AssetLibrary::Downloads::DownloadState s) {
    using S = AssetLibrary::Downloads::DownloadState;
    switch (s) {
    case S::Queued: return "queued";
    case S::Listing: return "listing";
    case S::Downloading: return "downloading";
    case S::Verifying: return "verifying";
    case S::Completed: return "completed";
    case S::Cancelled: return "cancelled";
    case S::Failed: return "failed";
    }
    return "unknown";
}

#ifdef _WIN32
bool wideToAscii(const std::wstring& wide, std::string& outAscii) {
    outAscii.clear();
    outAscii.reserve(wide.size());
    for (const wchar_t wc : wide) {
        if (wc == 0 || static_cast<unsigned int>(wc) > 0x7Fu) {
            outAscii.clear();
            return false;
        }
        outAscii.push_back(static_cast<char>(wc & 0x7Fu));
    }
    return true;
}

bool downloadBytesHttps(const std::wstring& host, const std::wstring& path,
                        std::vector<unsigned char>& outBytes) {
    std::string hostAscii;
    if (!wideToAscii(host, hostAscii) ||
        !AssetLibrary::Downloads::isAllowedSimReadyRedirectHost(hostAscii)) {
        return false;
    }
    HINTERNET hSession = WinHttpOpen(
        L"RayTrophiStudio/1.0", WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
        WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    if (!hSession) {
        return false;
    }
    std::wstring curHost = host;
    std::wstring curPath = path;
    bool ok = false;

    for (int hop = 0; hop < 6; ++hop) {
        HINTERNET hConn = WinHttpConnect(hSession, curHost.c_str(), INTERNET_DEFAULT_HTTPS_PORT, 0);
        if (!hConn) {
            break;
        }
        HINTERNET hReq = WinHttpOpenRequest(
            hConn, L"GET", curPath.c_str(), nullptr, WINHTTP_NO_REFERER,
            WINHTTP_DEFAULT_ACCEPT_TYPES, WINHTTP_FLAG_SECURE);
        if (!hReq) {
            WinHttpCloseHandle(hConn);
            break;
        }
        DWORD policy = WINHTTP_OPTION_REDIRECT_POLICY_NEVER;
        WinHttpSetOption(hReq, WINHTTP_OPTION_REDIRECT_POLICY, &policy, sizeof(policy));

        bool sent = WinHttpSendRequest(hReq, WINHTTP_NO_ADDITIONAL_HEADERS, 0,
                                       WINHTTP_NO_REQUEST_DATA, 0, 0, 0) &&
                    WinHttpReceiveResponse(hReq, nullptr);
        DWORD status = 0;
        DWORD statusSize = sizeof(status);
        if (sent) {
            WinHttpQueryHeaders(
                hReq, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                WINHTTP_HEADER_NAME_BY_INDEX, &status, &statusSize, WINHTTP_NO_HEADER_INDEX);
        }

        if (sent && (status == 301 || status == 302 || status == 303 || status == 307 || status == 308)) {
            DWORD locSize = 0;
            WinHttpQueryHeaders(hReq, WINHTTP_QUERY_LOCATION, WINHTTP_HEADER_NAME_BY_INDEX,
                                nullptr, &locSize, WINHTTP_NO_HEADER_INDEX);
            if (locSize > 0) {
                std::wstring loc(locSize / sizeof(wchar_t), L'\0');
                if (WinHttpQueryHeaders(hReq, WINHTTP_QUERY_LOCATION, WINHTTP_HEADER_NAME_BY_INDEX,
                                        loc.data(), &locSize, WINHTTP_NO_HEADER_INDEX)) {
                    while (!loc.empty() && loc.back() == L'\0') {
                        loc.pop_back();
                    }
                    URL_COMPONENTS uc{};
                    uc.dwStructSize = sizeof(uc);
                    uc.dwHostNameLength = DWORD(-1);
                    uc.dwUrlPathLength = DWORD(-1);
                    uc.dwExtraInfoLength = DWORD(-1);
                    if (WinHttpCrackUrl(loc.c_str(), DWORD(loc.size()), 0, &uc) &&
                        uc.nScheme == INTERNET_SCHEME_HTTPS && uc.dwHostNameLength > 0) {
                        std::wstring nextHost(uc.lpszHostName, uc.dwHostNameLength);
                        std::string nextHostAscii;
                        if (wideToAscii(nextHost, nextHostAscii) &&
                            AssetLibrary::Downloads::isAllowedSimReadyRedirectHost(nextHostAscii)) {
                            curHost = nextHost;
                            curPath.assign(uc.lpszUrlPath, uc.dwUrlPathLength);
                            if (uc.dwExtraInfoLength > 0) {
                                curPath.append(uc.lpszExtraInfo, uc.dwExtraInfoLength);
                            }
                            WinHttpCloseHandle(hReq);
                            WinHttpCloseHandle(hConn);
                            continue;
                        }
                    }
                }
            }
            WinHttpCloseHandle(hReq);
            WinHttpCloseHandle(hConn);
            break;
        }

        if (sent && status == 200) {
            outBytes.clear();
            constexpr DWORD kMaxThumbBytes = 8u * 1024u * 1024u;
            DWORD avail = 0;
            ok = true;
            while (WinHttpQueryDataAvailable(hReq, &avail) && avail > 0) {
                if (outBytes.size() + avail > kMaxThumbBytes) {
                    ok = false;
                    break;
                }
                const size_t pos = outBytes.size();
                outBytes.resize(pos + avail);
                DWORD read = 0;
                if (!WinHttpReadData(hReq, outBytes.data() + pos, avail, &read)) {
                    ok = false;
                    break;
                }
                outBytes.resize(pos + read);
            }
        }
        WinHttpCloseHandle(hReq);
        WinHttpCloseHandle(hConn);
        break;
    }
    WinHttpCloseHandle(hSession);
    return ok && !outBytes.empty();
}
#endif

bool iequalsAscii(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
            std::tolower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

uint64_t computeMegascansDirStamp(const std::string& rootDir) {
    if (rootDir.empty()) {
        return 0;
    }
    std::error_code ec;
    const fs::path root(
        reinterpret_cast<const char8_t*>(rootDir.data()),
        reinterpret_cast<const char8_t*>(rootDir.data() + rootDir.size()));
    if (!fs::is_directory(root, ec)) {
        return 0;
    }
    uint64_t hash = 1469598103934665603ull;
    auto mix = [&](uint64_t v) {
        hash ^= v;
        hash *= 1099511628211ull;
    };
    static constexpr const char* kCats[] = {"3d", "3dplant", "surface", "atlas"};
    for (const char* cat : kCats) {
        const fs::path dir = root / cat;
        if (!fs::is_directory(dir, ec)) {
            mix(0);
            continue;
        }
        uint64_t count = 0;
        const auto mtime = fs::last_write_time(dir, ec);
        if (!ec) {
            mix(static_cast<uint64_t>(mtime.time_since_epoch().count()));
        }
        for (const auto& entry : fs::directory_iterator(dir, ec)) {
            if (ec) {
                break;
            }
            if (entry.is_directory(ec)) {
                ++count;
            }
        }
        mix(count);
    }
    return hash;
}

Json textureMapLabels(const AssetLibrary::AssetTextures& tex) {
    Json arr = Json::array();
    if (!tex.albedo.empty()) arr.push_back("Albedo");
    if (!tex.normal.empty()) arr.push_back("Normal");
    if (!tex.roughness.empty()) arr.push_back("Roughness");
    if (!tex.ao.empty()) arr.push_back("AO");
    if (!tex.displacement.empty()) arr.push_back("Height");
    if (!tex.opacity.empty()) arr.push_back("Opacity");
    return arr;
}

bool createMegascansMaterial(const std::string& fallbackName,
                             const AssetLibrary::AssetTextures& textures,
                             const std::string& requestedName,
                             std::string& outMatName,
                             int& outBoundCount,
                             std::string& outError) {
    outMatName.clear();
    outBoundCount = 0;
    outError.clear();

    const std::string desiredName = !requestedName.empty() ? requestedName : fallbackName;
    const Result cr = rtapi::createMaterial("principled", desiredName, outMatName);
    if (!cr.ok) {
        outError = cr.error;
        return false;
    }

    const std::array<std::pair<const char*, const std::string*>, 5> slots = {{
        {"base_color", &textures.albedo},
        {"normal", &textures.normal},
        {"roughness", &textures.roughness},
        {"opacity", &textures.opacity},
        {"height", &textures.displacement}
    }};
    for (const auto& [slotName, texPath] : slots) {
        if (!texPath || texPath->empty()) {
            continue;
        }
        std::error_code ec;
        if (!fs::is_regular_file(*texPath, ec)) {
            continue;
        }
        const Result tr = rtapi::setMaterialTexture(outMatName, slotName, *texPath);
        if (tr.ok) {
            ++outBoundCount;
        }
    }
    return true;
}

std::string makeUniqueObjectName(const SceneData& scene,
                                 const std::string& desired,
                                 size_t ignoreFromIndex = SIZE_MAX) {
    if (desired.empty()) {
        return desired;
    }
    const size_t limit = std::min(ignoreFromIndex, scene.world.objects.size());
    std::set<std::string> existing;
    for (size_t i = 0; i < limit; ++i) {
        if (!scene.world.objects[i]) {
            continue;
        }
        if (const auto mesh = std::dynamic_pointer_cast<TriangleMesh>(scene.world.objects[i])) {
            if (!mesh->nodeName.empty()) {
                existing.insert(mesh->nodeName);
            }
        }
    }
    if (existing.find(desired) == existing.end()) {
        return desired;
    }
    for (size_t suffix = 2; suffix < 100000; ++suffix) {
        const std::string candidate = desired + "_" + std::to_string(suffix);
        if (existing.find(candidate) == existing.end()) {
            return candidate;
        }
    }
    return desired + "_" + std::to_string(limit + 1);
}

bool meshHasBaseColorTexture(const std::string& objectName) {
    const auto matNames = rtapi::objectMaterials(objectName);
    auto& mgr = MaterialManager::getInstance();
    for (const auto& mName : matNames) {
        const uint16_t mid = mgr.getMaterialID(mName);
        if (mid == MaterialManager::INVALID_MATERIAL_ID) {
            continue;
        }
        const auto* pbsdf = dynamic_cast<const PrincipledBSDF*>(mgr.getMaterial(mid));
        if (pbsdf && pbsdf->albedoProperty.texture != nullptr) {
            return true;
        }
    }
    return false;
}

bool importLocalModelWithMaterial(UIContext& ctx,
                                  const std::string& modelPath,
                                  const std::string& fallbackTitle,
                                  const std::string& objName,
                                  const std::array<float, 3>& pos,
                                  double lengthM,
                                  double widthM,
                                  double heightM,
                                  const AssetLibrary::AssetTextures& textures,
                                  std::vector<std::string>& outAddedNames,
                                  std::string& outAppliedMaterial,
                                  int& outBoundCount,
                                  std::string& outError,
                                  const std::string& reuseMaterialName = std::string()) {
    outAddedNames.clear();
    outAppliedMaterial.clear();
    outBoundCount = 0;
    outError.clear();

    std::error_code fileEc;
    if (modelPath.empty() || !fs::is_regular_file(modelPath, fileEc)) {
        outError = "Model file unavailable: " + modelPath;
        return false;
    }
    const size_t beforeCount = ctx.scene.world.objects.size();
    if (!ProjectManager::getInstance().importModel(
            modelPath, ctx.scene, ctx.renderer, ctx.backend_ptr, nullptr, true)) {
        outError = "Failed to import model: " + fallbackTitle;
        return false;
    }

    // Megascans/Bridge FBX assets are commonly authored in centimetres.
    const double metaMax = std::max({lengthM, widthM, heightM});
    bool hasVerts = false;
    Vec3 bMin(0.f, 0.f, 0.f);
    Vec3 bMax(0.f, 0.f, 0.f);
    for (size_t i = beforeCount; i < ctx.scene.world.objects.size(); ++i) {
        auto mesh = std::dynamic_pointer_cast<TriangleMesh>(ctx.scene.world.objects[i]);
        if (!mesh || !mesh->geometry) {
            continue;
        }
        const Vec3* verts = mesh->geometry->get_positions();
        const size_t vCount = mesh->geometry->get_vertex_count();
        if (!verts || vCount == 0) {
            continue;
        }
        for (size_t v = 0; v < vCount; ++v) {
            if (!hasVerts) {
                bMin = verts[v];
                bMax = verts[v];
                hasVerts = true;
            } else {
                bMin.x = std::min(bMin.x, verts[v].x);
                bMin.y = std::min(bMin.y, verts[v].y);
                bMin.z = std::min(bMin.z, verts[v].z);
                bMax.x = std::max(bMax.x, verts[v].x);
                bMax.y = std::max(bMax.y, verts[v].y);
                bMax.z = std::max(bMax.z, verts[v].z);
            }
        }
    }
    bool scaleCmToM = false;
    if (hasVerts) {
        const double maxExtent = std::max({
            static_cast<double>(bMax.x - bMin.x),
            static_cast<double>(bMax.y - bMin.y),
            static_cast<double>(bMax.z - bMin.z)
        });
        if (metaMax > 0.0) {
            const double ratio = maxExtent / metaMax;
            scaleCmToM = (ratio >= 50.0 && ratio <= 200.0);
        } else {
            const std::string ext = fs::path(modelPath).extension().string();
            if (iequalsAscii(ext, ".fbx") && maxExtent > 5.0) {
                scaleCmToM = true;
            }
        }
    }

    Matrix4x4 placement = Matrix4x4::translation(Vec3(pos[0], pos[1], pos[2]));
    if (scaleCmToM) {
        placement = placement * Matrix4x4::scaling(Vec3(0.01f, 0.01f, 0.01f));
    }

    const size_t addedCount = ctx.scene.world.objects.size() - beforeCount;
    for (size_t i = beforeCount; i < ctx.scene.world.objects.size(); ++i) {
        auto mesh = std::dynamic_pointer_cast<TriangleMesh>(ctx.scene.world.objects[i]);
        if (!mesh) {
            continue;
        }
        if (mesh->transform) {
            mesh->transform->setBase(placement);
        }
        if (addedCount == 1 && !objName.empty()) {
            mesh->nodeName = makeUniqueObjectName(ctx.scene, objName, beforeCount);
        } else if (!mesh->nodeName.empty()) {
            mesh->nodeName = makeUniqueObjectName(ctx.scene, mesh->nodeName, i);
        }
        outAddedNames.push_back(mesh->nodeName);
    }

    if (!textures.albedo.empty() && !outAddedNames.empty()) {
        bool anyMissingBaseColor = false;
        for (const auto& name : outAddedNames) {
            if (!meshHasBaseColorTexture(name)) {
                anyMissingBaseColor = true;
                break;
            }
        }
        if (anyMissingBaseColor) {
            std::string matName = reuseMaterialName;
            bool matReady = !matName.empty();
            if (!matReady) {
                std::string matErr;
                matReady = createMegascansMaterial(fallbackTitle, textures, fallbackTitle,
                                                   matName, outBoundCount, matErr);
            }
            if (matReady) {
                outAppliedMaterial = matName;
                for (const auto& name : outAddedNames) {
                    if (!meshHasBaseColorTexture(name)) {
                        rtapi::assignMaterial(name, matName);
                    }
                }
            }
        }
    }
    // Notify both RayFusion raster and RT/BVH backends so newly imported meshes appear immediately.
    g_geometry_dirty = true;
    g_scene_geometry_generation.fetch_add(1, std::memory_order_relaxed);
    g_bvh_rebuild_pending = true;
    g_optix_rebuild_pending = true;
    g_vulkan_rebuild_pending = true;
    g_viewport_raster_rebuild_pending = true;
    ctx.start_render = true;
    ui.mesh_cache_valid = false;
    ProjectManager::getInstance().markModified();
    return true;
}

struct AssetLibraryRuntime {
    std::mutex mutex;
    bool initialized = false;
    std::string cacheRoot;
    std::string packagesRoot;
    std::string thumbsRoot;
    std::string settingsPath;
    std::string megascansRoot;
    double cacheLimitGb = kDefaultCacheLimitGb;
    bool bridgeEnabled = false;
    uint16_t bridgePort = AssetLibrary::BridgeReceiver::kDefaultPort;
    std::string bridgeError;
    std::chrono::steady_clock::time_point lastMsWatchCheck;
    uint64_t lastMsDirStamp = 0;

    AssetLibrary::SimReadyCatalog simready;
    AssetLibrary::MegascansFolder megascans;
    AssetLibrary::Downloads::AssetDownloadManager downloads;
    AssetLibrary::BridgeReceiver bridge;

    ~AssetLibraryRuntime() {
        bridge.stop();
    }

    std::string simreadyError;
    std::string megascansError;

    std::unordered_map<std::string, PendingPlacement> pendingPlacements;
    std::string activeUsdJobId;
    std::string activeUsdObjectName;
    std::vector<AssetCredit> credits;
    uint64_t nextLocalJob = 1;

    std::map<std::string, std::string> thumbPaths;
    std::set<std::string> thumbFailed;
    std::optional<ThumbTask> activeThumb;
    std::vector<std::pair<std::string, std::string>> thumbQueue;

    void ensureInit() {
        if (initialized) {
            return;
        }
        initialized = true;
        cacheRoot = defaultCacheRoot();
        packagesRoot = (fs::path(cacheRoot) / "packages").string();
        thumbsRoot = (fs::path(cacheRoot) / "thumbs").string();
        settingsPath = (fs::path(cacheRoot) / "settings.json").string();

        std::error_code ec;
        fs::create_directories(packagesRoot, ec);
        fs::create_directories(thumbsRoot, ec);
        AssetLibrary::Downloads::cleanupStaleTempDirs(packagesRoot);

        loadSettings();
        const std::string catPath = findSimReadyCatalogPath();
        if (!simready.load(catPath, cacheRoot, simreadyError)) {
            simready.clear();
        }
        if (!megascansRoot.empty()) {
            if (!megascans.scan(megascansRoot, megascansError)) {
                megascans.clear();
            }
            lastMsDirStamp = computeMegascansDirStamp(megascansRoot);
            lastMsWatchCheck = std::chrono::steady_clock::now();
        }
        if (bridgeEnabled) {
            bridge.start(bridgePort, bridgeError);
        }
    }

    void loadSettings() {
        std::ifstream f(settingsPath);
        if (!f.is_open()) {
            return;
        }
        const Json j = Json::parse(f, nullptr, false);
        if (!j.is_object()) {
            return;
        }
        if (j.contains("megascans_root") && j["megascans_root"].is_string()) {
            megascansRoot = j["megascans_root"].get<std::string>();
        }
        if (j.contains("cache_limit_gb") && j["cache_limit_gb"].is_number()) {
            const double v = j["cache_limit_gb"].get<double>();
            if (std::isfinite(v)) {
                cacheLimitGb = std::clamp(v, kMinCacheLimitGb, kMaxCacheLimitGb);
            }
        }
        if (j.contains("bridge_enabled") && j["bridge_enabled"].is_boolean()) {
            bridgeEnabled = j["bridge_enabled"].get<bool>();
        }
        if (j.contains("bridge_port") && j["bridge_port"].is_number_integer()) {
            const int p = j["bridge_port"].get<int>();
            if (p >= 1024 && p <= 65535) {
                bridgePort = static_cast<uint16_t>(p);
            }
        }
    }

    bool saveSettings(std::string& error) const {
        std::error_code ec;
        fs::create_directories(fs::path(settingsPath).parent_path(), ec);
        Json j = {
            {"megascans_root", megascansRoot},
            {"cache_limit_gb", cacheLimitGb},
            {"bridge_enabled", bridgeEnabled},
            {"bridge_port", bridgePort}
        };
        std::ofstream f(settingsPath, std::ios::trunc);
        if (!f.is_open()) {
            error = "Failed to write asset library settings";
            return false;
        }
        f << j.dump(2);
        return true;
    }

    std::set<std::string> protectedIds() const {
        std::set<std::string> ids;
        for (const auto& c : credits) {
            if (c.source == "simready" && !c.id.empty()) {
                ids.insert(c.id);
            }
        }
        for (const auto& [_, p] : pendingPlacements) {
            if (p.source == "simready" && !p.id.empty()) {
                ids.insert(p.id);
            }
        }
        return ids;
    }

    Json serializeRecord(const AssetLibrary::AssetRecord& r) const {
        Json variants = Json::array();
        for (const auto& v : r.variants) {
            Json varLods = Json::array();
            for (const auto& l : v.lods) {
                varLods.push_back(l.id);
            }
            variants.push_back({
                {"id", v.id},
                {"has_preview", !v.previewPath.empty()},
                {"lods", std::move(varLods)}
            });
        }
        Json lods = Json::array();
        for (const auto& l : r.lods) {
            lods.push_back(l.id);
        }
        Json texRes = Json::array();
        for (const auto& t : r.textureTiers) {
            texRes.push_back(t.resolution);
        }
        return {
            {"source", r.source},
            {"id", r.id},
            {"title", r.title},
            {"category", r.category},
            {"tags", r.tags},
            {"categories", r.categories},
            {"license", r.license},
            {"attribution", r.attribution},
            {"bytes", r.bytes},
            {"local", r.local},
            {"material_only", r.materialOnly},
            {"has_preview", !r.previewPath.empty()},
            {"size_m", {r.lengthM, r.widthM, r.heightM}},
            {"lods", std::move(lods)},
            {"texture_resolutions", std::move(texRes)},
            {"texture_maps", textureMapLabels(r.textures)},
            {"variants", std::move(variants)}
        };
    }
};

AssetLibraryRuntime& runtime() {
    static AssetLibraryRuntime rt;
    return rt;
}

} // namespace

Result assetSources(Json& out) {
    auto& rt = runtime();
    std::lock_guard<std::mutex> lock(rt.mutex);
    rt.ensureInit();
    Json list = Json::array();
    list.push_back({
        {"id", "simready"},
        {"name", "NVIDIA SimReady"},
        {"online", true},
        {"ready", rt.simready.count() > 0},
        {"count", rt.simready.count()},
        {"revision", rt.simready.revision()},
        {"error", rt.simreadyError}
    });
    list.push_back({
        {"id", "megascans"},
        {"name", "Local Megascans"},
        {"online", false},
        {"ready", !rt.megascansRoot.empty() && rt.megascans.count() > 0},
        {"count", rt.megascans.count()},
        {"rejected", rt.megascans.rejected().size()},
        {"error", rt.megascansError}
    });
    out = {{"sources", std::move(list)}};
    return Result::success();
}

Result assetCategories(const std::string& source, Json& out) {
    auto& rt = runtime();
    std::lock_guard<std::mutex> lock(rt.mutex);
    rt.ensureInit();
    std::set<std::string> cats;
    AssetLibrary::AssetSearchQuery q;
    q.limit = 200;
    q.offset = 0;
    const AssetLibrary::AssetSource* src = nullptr;
    if (source == "simready") {
        src = &rt.simready;
    } else if (source == "megascans") {
        src = &rt.megascans;
    } else {
        return Result::fail("source: expected 'simready' or 'megascans'");
    }
    while (true) {
        auto res = src->search(q);
        for (const auto& r : res.items) {
            if (!r.category.empty()) {
                cats.insert(r.category);
            }
        }
        q.offset += static_cast<int>(res.items.size());
        if (res.items.empty() || static_cast<size_t>(q.offset) >= res.total) {
            break;
        }
    }
    Json arr = Json::array();
    for (const auto& c : cats) {
        arr.push_back(c);
    }
    out = {{"categories", std::move(arr)}};
    return Result::success();
}

Result assetSearch(const Json& request, Json& out) {
    if (!request.is_object()) {
        return Result::fail("params: expected object");
    }
    std::string source = "simready";
    if (request.contains("source")) {
        if (!request["source"].is_string()) {
            return Result::fail("source: expected string");
        }
        source = request["source"].get<std::string>();
    }
    AssetLibrary::AssetSearchQuery q;
    if (request.contains("text")) {
        if (!request["text"].is_string()) {
            return Result::fail("text: expected string");
        }
        q.text = request["text"].get<std::string>();
    }
    if (request.contains("category")) {
        if (!request["category"].is_string()) {
            return Result::fail("category: expected string");
        }
        q.category = request["category"].get<std::string>();
    }
    if (request.contains("offset")) {
        if (!request["offset"].is_number_integer()) {
            return Result::fail("offset: expected integer");
        }
        q.offset = (std::max)(0, request["offset"].get<int>());
    }
    if (request.contains("limit")) {
        if (!request["limit"].is_number_integer()) {
            return Result::fail("limit: expected integer");
        }
        q.limit = std::clamp(request["limit"].get<int>(), 1, 200);
    }

    auto& rt = runtime();
    std::lock_guard<std::mutex> lock(rt.mutex);
    rt.ensureInit();
    AssetLibrary::AssetSearchResult res;
    if (source == "simready") {
        res = rt.simready.search(q);
    } else if (source == "megascans") {
        res = rt.megascans.search(q);
    } else {
        return Result::fail("source: expected 'simready' or 'megascans'");
    }
    Json items = Json::array();
    for (const auto& rec : res.items) {
        items.push_back(rt.serializeRecord(rec));
    }
    out = {
        {"source", source},
        {"total", res.total},
        {"offset", q.offset},
        {"limit", q.limit},
        {"items", std::move(items)}
    };
    return Result::success();
}

Result assetInfo(const Json& request, Json& out) {
    if (!request.is_object() || !request.contains("source") || !request["source"].is_string() ||
        !request.contains("id") || !request["id"].is_string()) {
        return Result::fail("expected string fields: source, id");
    }
    const std::string source = request["source"].get<std::string>();
    const std::string id = request["id"].get<std::string>();
    if (!validUtf8Id(id)) {
        return Result::fail("id: invalid identifier");
    }
    auto& rt = runtime();
    std::lock_guard<std::mutex> lock(rt.mutex);
    rt.ensureInit();
    std::optional<AssetLibrary::AssetRecord> rec;
    if (source == "simready") {
        rec = rt.simready.info(id);
    } else if (source == "megascans") {
        rec = rt.megascans.info(id);
    } else {
        return Result::fail("source: expected 'simready' or 'megascans'");
    }
    if (!rec) {
        return Result::fail("asset not found: " + source + "/" + id);
    }
    out = rt.serializeRecord(*rec);
    return Result::success();
}

Result assetFetch(const Json& request, Json& out) {
    if (!request.is_object() || !request.contains("source") || !request["source"].is_string() ||
        !request.contains("id") || !request["id"].is_string()) {
        return Result::fail("expected string fields: source, id");
    }
    const std::string source = request["source"].get<std::string>();
    const std::string id = request["id"].get<std::string>();
    if (!validUtf8Id(id)) {
        return Result::fail("id: invalid identifier");
    }
    if (source != "simready") {
        return Result::fail("asset.fetch is only needed for remote source 'simready'");
    }
    auto& rt = runtime();
    std::lock_guard<std::mutex> lock(rt.mutex);
    rt.ensureInit();
    auto rec = rt.simready.info(id);
    if (!rec) {
        return Result::fail("asset not found: simready/" + id);
    }
    if (rec->local) {
        out = {{"job", ""}, {"state", "completed"}, {"local", true}, {"id", id}};
        return Result::success();
    }
    AssetLibrary::Downloads::DownloadRequest dl;
    dl.source = "simready";
    dl.assetId = rec->id;
    dl.repo = rt.simready.repo();
    dl.revision = rt.simready.revision();
    dl.rootRelativePath = rec->rootPath;
    dl.expectedBytes = rec->bytes;
    dl.targetPackageDir = rt.simready.packageDir(rec->id);
    const std::string jobId = rt.downloads.enqueue(dl);
    out = {{"job", jobId}, {"state", "queued"}, {"local", false}, {"id", id}};
    return Result::success();
}

Result assetJobs(Json& out) {
    auto& rt = runtime();
    std::lock_guard<std::mutex> lock(rt.mutex);
    rt.ensureInit();
    Json arr = Json::array();
    for (const auto& j : rt.downloads.jobs()) {
        arr.push_back({
            {"job", j.jobId},
            {"source", j.source},
            {"id", j.assetId},
            {"state", stateToString(j.state)},
            {"bytes_done", j.bytesDone},
            {"bytes_total", j.bytesTotal},
            {"files_done", j.filesDone},
            {"files_total", j.filesTotal},
            {"error", j.error},
            {"objects", j.addedObjects}
        });
    }
    out = {{"jobs", std::move(arr)}};
    return Result::success();
}

Result assetCancel(const Json& request, Json& out) {
    if (!request.is_object() || !request.contains("job") || !request["job"].is_string()) {
        return Result::fail("expected string field: job");
    }
    const std::string jobId = request["job"].get<std::string>();
    auto& rt = runtime();
    std::lock_guard<std::mutex> lock(rt.mutex);
    rt.ensureInit();
    rt.pendingPlacements.erase(jobId);
    const bool ok = rt.downloads.cancel(jobId);
    out = {{"job", jobId}, {"cancelled", ok}};
    return Result::success();
}

Result assetAdd(UIContext& ctx, const Json& request, Json& out) {
    if (!request.is_object() || !request.contains("source") || !request["source"].is_string() ||
        !request.contains("id") || !request["id"].is_string()) {
        return Result::fail("expected string fields: source, id");
    }
    const std::string source = request["source"].get<std::string>();
    const std::string id = request["id"].get<std::string>();
    if (!validUtf8Id(id)) {
        return Result::fail("id: invalid identifier");
    }
    std::array<float, 3> pos{0.f, 0.f, 0.f};
    if (request.contains("position")) {
        const auto& p = request["position"];
        if (!p.is_array() || p.size() != 3 ||
            !p[0].is_number() || !p[1].is_number() || !p[2].is_number()) {
            return Result::fail("position: expected array of 3 numbers");
        }
        pos = {p[0].get<float>(), p[1].get<float>(), p[2].get<float>()};
        if (!std::isfinite(pos[0]) || !std::isfinite(pos[1]) || !std::isfinite(pos[2])) {
            return Result::fail("position: values must be finite");
        }
    }
    std::string objName = id;
    if (request.contains("name")) {
        if (!request["name"].is_string() || request["name"].get_ref<const std::string&>().empty()) {
            return Result::fail("name: expected non-empty string");
        }
        objName = request["name"].get<std::string>();
    }
    std::string variantId;
    if (request.contains("variant")) {
        if (!request["variant"].is_string()) {
            return Result::fail("variant: expected string");
        }
        variantId = request["variant"].get<std::string>();
    }
    std::vector<std::string> requestedVariants;
    if (request.contains("variants")) {
        if (!request["variants"].is_array()) {
            return Result::fail("variants: expected array of strings");
        }
        for (const auto& v : request["variants"]) {
            if (!v.is_string() || v.get_ref<const std::string&>().empty()) {
                return Result::fail("variants: expected non-empty strings");
            }
            requestedVariants.push_back(v.get<std::string>());
        }
    }
    bool allVariants = false;
    if (request.contains("all_variants")) {
        if (!request["all_variants"].is_boolean()) {
            return Result::fail("all_variants: expected bool");
        }
        allVariants = request["all_variants"].get<bool>();
    }
    float requestedSpacing = 0.0f;
    if (request.contains("variant_spacing")) {
        if (!request["variant_spacing"].is_number()) {
            return Result::fail("variant_spacing: expected positive number");
        }
        requestedSpacing = request["variant_spacing"].get<float>();
        if (!std::isfinite(requestedSpacing) || requestedSpacing <= 0.0f) {
            return Result::fail("variant_spacing: expected positive finite number");
        }
    }
    uint64_t maxTriangles = kDefaultMaxTriangles;
    if (request.contains("max_triangles")) {
        if (!request["max_triangles"].is_number_unsigned() &&
            (!request["max_triangles"].is_number_integer() ||
             request["max_triangles"].get<int64_t>() <= 0)) {
            return Result::fail("max_triangles: expected positive integer");
        }
        maxTriangles = request["max_triangles"].get<uint64_t>();
    }

    std::string assignTo;
    if (request.contains("assign_to")) {
        if (!request["assign_to"].is_string()) {
            return Result::fail("assign_to: expected string");
        }
        assignTo = request["assign_to"].get<std::string>();
    }
    std::string requestedLod;
    if (request.contains("lod")) {
        if (!request["lod"].is_string()) {
            return Result::fail("lod: expected string");
        }
        requestedLod = request["lod"].get<std::string>();
    }
    std::string requestedRes;
    if (request.contains("texture_res")) {
        if (!request["texture_res"].is_string()) {
            return Result::fail("texture_res: expected string");
        }
        requestedRes = request["texture_res"].get<std::string>();
    }

    auto& rt = runtime();
    if (source == "megascans") {
        std::optional<AssetLibrary::AssetRecord> rec;
        {
            std::lock_guard<std::mutex> lock(rt.mutex);
            rt.ensureInit();
            rec = rt.megascans.info(id);
        }
        if (!rec) {
            return Result::fail("asset not found: megascans/" + id);
        }

        AssetLibrary::AssetTextures selectedTextures = rec->textures;
        if (!requestedRes.empty()) {
            bool foundTier = false;
            for (const auto& tier : rec->textureTiers) {
                if (iequalsAscii(tier.resolution, requestedRes)) {
                    selectedTextures = tier.textures;
                    foundTier = true;
                    break;
                }
            }
            if (!foundTier) {
                return Result::fail("texture_res not found: " + requestedRes);
            }
        }

        const std::string fallbackTitle = !rec->title.empty() ? rec->title : rec->id;
        if (rec->materialOnly) {
            std::string matName;
            int boundCount = 0;
            std::string matErr;
            const std::string reqMatName = request.contains("name") ? objName : fallbackTitle;
            if (!createMegascansMaterial(fallbackTitle, selectedTextures, reqMatName,
                                         matName, boundCount, matErr)) {
                return Result::fail("Failed to create Megascans material: " + matErr);
            }
            if (!assignTo.empty()) {
                const Result ar = rtapi::assignMaterial(assignTo, matName);
                if (!ar.ok) {
                    return ar;
                }
            }
            std::string jobId;
            {
                std::lock_guard<std::mutex> lock(rt.mutex);
                rt.credits.push_back({matName, "megascans", rec->id, rec->title, "",
                                      rec->license, rec->attribution});
                jobId = "local-" + std::to_string(rt.nextLocalJob++);
            }
            out = {
                {"job", jobId},
                {"state", "completed"},
                {"objects", Json::array()},
                {"material", matName},
                {"textures_bound", boundCount}
            };
            return Result::success();
        }

        std::vector<const AssetLibrary::AssetVariant*> chosenVariants;
        auto findVariant = [&](const std::string& vid) -> const AssetLibrary::AssetVariant* {
            for (const auto& v : rec->variants) {
                if (v.id == vid) {
                    return &v;
                }
            }
            return nullptr;
        };
        if (allVariants && !rec->variants.empty()) {
            for (const auto& v : rec->variants) {
                chosenVariants.push_back(&v);
            }
        } else if (!requestedVariants.empty()) {
            std::set<std::string> seenVars;
            for (const auto& vid : requestedVariants) {
                if (!seenVars.insert(vid).second) {
                    continue;
                }
                const AssetLibrary::AssetVariant* v = findVariant(vid);
                if (!v) {
                    return Result::fail("variant not found: " + vid);
                }
                chosenVariants.push_back(v);
            }
        } else if (!variantId.empty()) {
            const AssetLibrary::AssetVariant* v = findVariant(variantId);
            if (!v) {
                return Result::fail("variant not found: " + variantId);
            }
            chosenVariants.push_back(v);
        }

        if (chosenVariants.size() >= 2) {
            const float spacing = (requestedSpacing > 0.0f)
                ? requestedSpacing
                : static_cast<float>(std::max({rec->lengthM, rec->widthM, 0.8}));
            const std::string baseName = request.contains("name") ? objName : id;
            Json added = Json::array();
            std::string sharedMaterial;
            int totalBound = 0;
            for (size_t vIdx = 0; vIdx < chosenVariants.size(); ++vIdx) {
                const auto* v = chosenVariants[vIdx];
                std::string vModelPath = v->modelPath;
                if (!requestedLod.empty()) {
                    bool foundLod = false;
                    for (const auto& l : v->lods) {
                        if (iequalsAscii(l.id, requestedLod)) {
                            vModelPath = l.modelPath;
                            foundLod = true;
                            break;
                        }
                    }
                    if (!foundLod) {
                        return Result::fail("lod not found: " + requestedLod);
                    }
                }
                const std::array<float, 3> vPos = {
                    pos[0] + static_cast<float>(vIdx) * spacing,
                    pos[1],
                    pos[2]
                };
                const std::string vName = baseName + "_" + v->id;
                std::vector<std::string> addedNames;
                std::string appliedMaterial;
                int boundCount = 0;
                std::string impErr;
                if (!importLocalModelWithMaterial(
                        ctx, vModelPath, fallbackTitle, vName, vPos,
                        rec->lengthM, rec->widthM, rec->heightM, selectedTextures,
                        addedNames, appliedMaterial, boundCount, impErr, sharedMaterial)) {
                    return Result::fail(impErr);
                }
                if (sharedMaterial.empty() && !appliedMaterial.empty()) {
                    sharedMaterial = appliedMaterial;
                    totalBound = boundCount;
                }
                std::lock_guard<std::mutex> lock(rt.mutex);
                for (const auto& name : addedNames) {
                    added.push_back(name);
                    rt.credits.push_back({name, "megascans", rec->id, rec->title, "",
                                          rec->license, rec->attribution});
                }
            }
            std::string jobId;
            {
                std::lock_guard<std::mutex> lock(rt.mutex);
                jobId = "local-" + std::to_string(rt.nextLocalJob++);
            }
            out = {{"job", jobId}, {"state", "completed"}, {"objects", std::move(added)}};
            if (!sharedMaterial.empty()) {
                out["material"] = sharedMaterial;
                out["textures_bound"] = totalBound;
            }
            return Result::success();
        }

        std::string modelPath = rec->rootPath;
        std::string singleObjName = objName;
        const std::vector<AssetLibrary::AssetLod>* activeLods = &rec->lods;
        if (chosenVariants.size() == 1) {
            modelPath = chosenVariants[0]->modelPath;
            activeLods = &chosenVariants[0]->lods;
            if (!request.contains("name")) {
                singleObjName = id + "_" + chosenVariants[0]->id;
            }
        }
        if (!requestedLod.empty()) {
            bool foundLod = false;
            for (const auto& l : *activeLods) {
                if (iequalsAscii(l.id, requestedLod)) {
                    modelPath = l.modelPath;
                    foundLod = true;
                    break;
                }
            }
            if (!foundLod) {
                return Result::fail("lod not found: " + requestedLod);
            }
        }

        std::vector<std::string> addedNames;
        std::string appliedMaterial;
        int boundCount = 0;
        std::string impErr;
        if (!importLocalModelWithMaterial(
                ctx, modelPath, fallbackTitle, singleObjName, pos,
                rec->lengthM, rec->widthM, rec->heightM, selectedTextures,
                addedNames, appliedMaterial, boundCount, impErr)) {
            return Result::fail(impErr);
        }

        Json added = Json::array();
        std::string jobId;
        {
            std::lock_guard<std::mutex> lock(rt.mutex);
            for (const auto& name : addedNames) {
                added.push_back(name);
                rt.credits.push_back({name, "megascans", rec->id, rec->title, "",
                                      rec->license, rec->attribution});
            }
            jobId = "local-" + std::to_string(rt.nextLocalJob++);
        }
        out = {{"job", jobId}, {"state", "completed"}, {"objects", std::move(added)}};
        if (!appliedMaterial.empty()) {
            out["material"] = appliedMaterial;
            out["textures_bound"] = boundCount;
        }
        return Result::success();
    }

    std::lock_guard<std::mutex> lock(rt.mutex);
    rt.ensureInit();

    if (source == "simready") {
        auto rec = rt.simready.info(id);
        if (!rec) {
            return Result::fail("asset not found: simready/" + id);
        }
        if (rec->local) {
            const std::string localRoot =
                (fs::path(rt.simready.packageDir(rec->id)) / rec->rootPath).string();
            const std::string uniqueName = makeUniqueObjectName(ctx.scene, objName);
            StudioUsd::ImportOptions opts;
            opts.mode = StudioUsd::ImportMode::Object;
            opts.maxTriangles = maxTriangles;
            opts.objectName = uniqueName;
            opts.position = pos;
            std::string err;
            if (!StudioUsd::begin(ui, localRoot, opts, err)) {
                return Result::fail(err);
            }
            const std::string jobId = "usd-" + std::to_string(rt.nextLocalJob++);
            rt.activeUsdJobId = jobId;
            rt.activeUsdObjectName = uniqueName;
            rt.credits.push_back({uniqueName, "simready", rec->id, rec->title,
                                  rt.simready.revision(), rec->license, rec->attribution});
            out = {{"job", jobId}, {"state", "importing"}, {"objects", Json::array()}};
            return Result::success();
        }
        AssetLibrary::Downloads::DownloadRequest dl;
        dl.source = "simready";
        dl.assetId = rec->id;
        dl.repo = rt.simready.repo();
        dl.revision = rt.simready.revision();
        dl.rootRelativePath = rec->rootPath;
        dl.expectedBytes = rec->bytes;
        dl.targetPackageDir = rt.simready.packageDir(rec->id);
        const std::string jobId = rt.downloads.enqueue(dl);
        rt.pendingPlacements[jobId] = {
            "simready", rec->id, rec->title, rt.simready.revision(),
            rec->license, rec->attribution, objName, pos, maxTriangles, false
        };
        out = {{"job", jobId}, {"state", "queued"}, {"objects", Json::array()}};
        return Result::success();
    }

    return Result::fail("source: expected 'simready' or 'megascans'");
}

Result assetSettings(const Json& request, Json& out) {
    if (!request.is_object()) {
        return Result::fail("params: expected object");
    }
    auto& rt = runtime();
    std::lock_guard<std::mutex> lock(rt.mutex);
    rt.ensureInit();

    bool changed = false;
    bool bridgeChanged = false;
    if (request.contains("megascans_root")) {
        if (!request["megascans_root"].is_string()) {
            return Result::fail("megascans_root: expected string");
        }
        const std::string next = request["megascans_root"].get<std::string>();
        if (next != rt.megascansRoot) {
            rt.megascansRoot = next;
            rt.megascansError.clear();
            if (rt.megascansRoot.empty()) {
                rt.megascans.clear();
                rt.lastMsDirStamp = 0;
            } else if (!rt.megascans.scan(rt.megascansRoot, rt.megascansError)) {
                rt.megascans.clear();
                rt.lastMsDirStamp = 0;
            } else {
                rt.lastMsDirStamp = computeMegascansDirStamp(rt.megascansRoot);
                rt.lastMsWatchCheck = std::chrono::steady_clock::now();
            }
            changed = true;
        }
    }
    if (request.contains("cache_limit_gb")) {
        if (!request["cache_limit_gb"].is_number()) {
            return Result::fail("cache_limit_gb: expected number");
        }
        const double v = request["cache_limit_gb"].get<double>();
        if (!std::isfinite(v) || v < kMinCacheLimitGb || v > kMaxCacheLimitGb) {
            return Result::fail("cache_limit_gb: expected finite number in [1, 500]");
        }
        rt.cacheLimitGb = v;
        changed = true;
    }
    if (request.contains("bridge_port")) {
        if (!request["bridge_port"].is_number_integer()) {
            return Result::fail("bridge_port: expected integer in [1024, 65535]");
        }
        const int p = request["bridge_port"].get<int>();
        if (p < 1024 || p > 65535) {
            return Result::fail("bridge_port: expected integer in [1024, 65535]");
        }
        const uint16_t nextPort = static_cast<uint16_t>(p);
        if (nextPort != rt.bridgePort) {
            rt.bridgePort = nextPort;
            bridgeChanged = true;
            changed = true;
        }
    }
    if (request.contains("bridge_enabled")) {
        if (!request["bridge_enabled"].is_boolean()) {
            return Result::fail("bridge_enabled: expected bool");
        }
        const bool nextEnabled = request["bridge_enabled"].get<bool>();
        if (nextEnabled != rt.bridgeEnabled) {
            rt.bridgeEnabled = nextEnabled;
            bridgeChanged = true;
            changed = true;
        }
    }
    if (bridgeChanged) {
        rt.bridgeError.clear();
        if (rt.bridgeEnabled) {
            rt.bridge.start(rt.bridgePort, rt.bridgeError);
        } else {
            rt.bridge.stop();
        }
    }
    if (changed) {
        std::string err;
        if (!rt.saveSettings(err)) {
            return Result::fail(err);
        }
        const uint64_t limitBytes = static_cast<uint64_t>(rt.cacheLimitGb * 1024.0 * 1024.0 * 1024.0);
        AssetLibrary::Downloads::evictCacheLru(rt.packagesRoot, limitBytes, rt.protectedIds());
    }
    out = {
        {"megascans_root", rt.megascansRoot},
        {"cache_limit_gb", rt.cacheLimitGb},
        {"megascans_count", rt.megascans.count()},
        {"megascans_error", rt.megascansError},
        {"bridge_enabled", rt.bridgeEnabled},
        {"bridge_port", rt.bridgePort},
        {"bridge_running", rt.bridge.isRunning()},
        {"bridge_received", rt.bridge.receivedCount()},
        {"bridge_error", rt.bridgeError.empty() ? rt.bridge.lastError() : rt.bridgeError}
    };
    return Result::success();
}

Result assetCredits(Json& out) {
    auto& rt = runtime();
    std::lock_guard<std::mutex> lock(rt.mutex);
    rt.ensureInit();
    Json arr = Json::array();
    std::set<std::string> seen;
    for (const auto& c : rt.credits) {
        const std::string key = c.source + ":" + c.id;
        if (!seen.insert(key).second) {
            continue;
        }
        arr.push_back({
            {"source", c.source},
            {"id", c.id},
            {"title", c.title},
            {"revision", c.revision},
            {"license", c.license},
            {"attribution", c.attribution}
        });
    }
    out = {{"credits", std::move(arr)}};
    return Result::success();
}

void assetPoll(UIContext& ctx) {
    auto& rt = runtime();
    std::vector<AssetLibrary::BridgeImportEvent> bridgeEvents;
    std::string watchRoot;
    uint64_t prevStamp = 0;
    bool shouldWatch = false;
    {
        std::lock_guard<std::mutex> lock(rt.mutex);
        if (!rt.initialized) {
            return;
        }
        rt.bridge.poll(bridgeEvents);
        const auto now = std::chrono::steady_clock::now();
        if (!rt.megascansRoot.empty() &&
            now - rt.lastMsWatchCheck >= std::chrono::seconds(10)) {
            rt.lastMsWatchCheck = now;
            watchRoot = rt.megascansRoot;
            prevStamp = rt.lastMsDirStamp;
            shouldWatch = true;
        }
    }

    // Consume any live Quixel Bridge socket exports outside rt.mutex.
    for (const auto& ev : bridgeEvents) {
        const std::string title = !ev.title.empty() ? ev.title : ev.id;
        std::vector<std::string> paths = ev.meshPaths;
        if (paths.empty() && !ev.meshPath.empty()) {
            paths.push_back(ev.meshPath);
        }
        if (!paths.empty()) {
            const float spacing = static_cast<float>(std::max({ev.lengthM, ev.widthM, 0.8}));
            std::string sharedMat;
            for (size_t mIdx = 0; mIdx < paths.size(); ++mIdx) {
                const std::string& p = paths[mIdx];
                const std::array<float, 3> mPos = {
                    static_cast<float>(mIdx) * spacing, 0.f, 0.f
                };
                const std::string mName = (paths.size() == 1)
                    ? title
                    : (title + "_" + fs::path(p).stem().string());
                std::vector<std::string> addedNames;
                std::string appliedMat;
                int boundCount = 0;
                std::string err;
                if (importLocalModelWithMaterial(
                        ctx, p, title, mName, mPos,
                        ev.lengthM, ev.widthM, ev.heightM, ev.textures,
                        addedNames, appliedMat, boundCount, err, sharedMat)) {
                    if (sharedMat.empty() && !appliedMat.empty()) {
                        sharedMat = appliedMat;
                    }
                    std::lock_guard<std::mutex> lock(rt.mutex);
                    for (const auto& name : addedNames) {
                        rt.credits.push_back({name, "megascans", ev.id, title, "",
                                              "Quixel Megascans (Bridge)", "Quixel Bridge"});
                    }
                }
            }
        } else {
            std::string matName;
            int boundCount = 0;
            std::string err;
            if (createMegascansMaterial(title, ev.textures, title, matName, boundCount, err)) {
                std::lock_guard<std::mutex> lock(rt.mutex);
                rt.credits.push_back({matName, "megascans", ev.id, title, "",
                                      "Quixel Megascans (Bridge)", "Quixel Bridge"});
            }
        }
    }

    if (shouldWatch) {
        const uint64_t nextStamp = computeMegascansDirStamp(watchRoot);
        if (nextStamp != 0 && nextStamp != prevStamp) {
            std::lock_guard<std::mutex> lock(rt.mutex);
            if (rt.megascansRoot == watchRoot) {
                if (rt.megascans.scan(watchRoot, rt.megascansError)) {
                    rt.lastMsDirStamp = nextStamp;
                }
            }
        }
    }

    std::lock_guard<std::mutex> lock(rt.mutex);
    if (!rt.initialized) {
        return;
    }

    // 1. Poll active thumbnail download job.
    if (rt.activeThumb && rt.activeThumb->job.valid() &&
        rt.activeThumb->job.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
        const bool ok = rt.activeThumb->job.get();
        if (!ok) {
            rt.thumbFailed.insert(rt.activeThumb->key);
        }
        rt.activeThumb.reset();
    }
    if (!rt.activeThumb && !rt.thumbQueue.empty()) {
        auto [src, id] = rt.thumbQueue.front();
        rt.thumbQueue.erase(rt.thumbQueue.begin());
        const std::string key = src + ":" + id;
        if (src == "simready" && !rt.thumbFailed.count(key)) {
            auto rec = rt.simready.info(id);
            if (rec && !rec->previewPath.empty()) {
                const std::string outPath =
                    (fs::path(rt.thumbsRoot) / ("simready_" + id + ".png")).string();
                std::error_code ec;
                if (fs::is_regular_file(outPath, ec)) {
                    rt.thumbPaths[key] = outPath;
                } else {
#ifdef _WIN32
                    const std::string repo = rt.simready.repo();
                    const std::string rev = rt.simready.revision();
                    const std::string urlPath =
                        "/datasets/" + repo + "/resolve/" + rev + "/" + id + "/" + rec->previewPath;
                    std::wstring wPath(urlPath.begin(), urlPath.end());
                    rt.activeThumb = ThumbTask{
                        key,
                        std::async(std::launch::async, [wPath, outPath]() {
                            std::vector<unsigned char> bytes;
                            if (!downloadBytesHttps(L"huggingface.co", wPath, bytes)) {
                                return false;
                            }
                            std::error_code dec;
                            fs::create_directories(fs::path(outPath).parent_path(), dec);
                            std::ofstream f(outPath, std::ios::binary | std::ios::trunc);
                            if (!f.is_open()) {
                                return false;
                            }
                            f.write(reinterpret_cast<const char*>(bytes.data()),
                                    static_cast<std::streamsize>(bytes.size()));
                            return f.good();
                        })
                    };
#endif
                }
            }
        }
    }

    // 2. Advance completed downloads into pending StudioUsd object-mode imports.
    for (auto it = rt.pendingPlacements.begin(); it != rt.pendingPlacements.end(); ) {
        auto job = rt.downloads.getJob(it->first);
        if (!job) {
            it = rt.pendingPlacements.erase(it);
            continue;
        }
        using S = AssetLibrary::Downloads::DownloadState;
        if (job->state == S::Cancelled || job->state == S::Failed) {
            it = rt.pendingPlacements.erase(it);
            continue;
        }
        if (job->state == S::Completed && !it->second.importStarted) {
            const std::string uniqueName = makeUniqueObjectName(ctx.scene, it->second.objectName);
            StudioUsd::ImportOptions opts;
            opts.mode = StudioUsd::ImportMode::Object;
            opts.maxTriangles = it->second.maxTriangles;
            opts.objectName = uniqueName;
            opts.position = it->second.position;
            std::string err;
            if (StudioUsd::begin(ui, job->localRootPath, opts, err)) {
                it->second.importStarted = true;
                rt.activeUsdJobId = it->first;
                rt.activeUsdObjectName = uniqueName;
                rt.credits.push_back({uniqueName, it->second.source, it->second.id,
                                      it->second.title, it->second.revision, it->second.license,
                                      it->second.attribution});
                const uint64_t limitBytes =
                    static_cast<uint64_t>(rt.cacheLimitGb * 1024.0 * 1024.0 * 1024.0);
                AssetLibrary::Downloads::evictCacheLru(rt.packagesRoot, limitBytes, rt.protectedIds());
                it = rt.pendingPlacements.erase(it);
                continue;
            }
        }
        ++it;
    }

    // 3. Record added object name once StudioUsd finishes.
    if (!rt.activeUsdJobId.empty()) {
        const Json st = Json::parse(StudioUsd::status(), nullptr, false);
        if (st.is_object() && st.value("state", "") == "done") {
            std::vector<std::string> objs;
            if (st.contains("objects") && st["objects"].is_array()) {
                for (const auto& o : st["objects"]) {
                    if (o.is_string()) {
                        objs.push_back(o.get<std::string>());
                    }
                }
            }
            if (objs.empty() && !rt.activeUsdObjectName.empty()) {
                objs.push_back(rt.activeUsdObjectName);
            }
            rt.downloads.setJobAddedObjects(rt.activeUsdJobId, objs);
            rt.activeUsdJobId.clear();
            rt.activeUsdObjectName.clear();
        }
    }
}

std::string assetResolvePreviewFile(const std::string& source, const std::string& id) {
    auto& rt = runtime();
    std::lock_guard<std::mutex> lock(rt.mutex);
    rt.ensureInit();
    if (source == "megascans") {
        auto rec = rt.megascans.info(id);
        return rec ? rec->previewPath : std::string();
    }
    const std::string key = source + ":" + id;
    if (auto it = rt.thumbPaths.find(key); it != rt.thumbPaths.end()) {
        return it->second;
    }
    const std::string cached = (fs::path(rt.thumbsRoot) / ("simready_" + id + ".png")).string();
    std::error_code ec;
    if (fs::is_regular_file(cached, ec)) {
        rt.thumbPaths[key] = cached;
        return cached;
    }
    return {};
}

void assetRequestThumbnail(const std::string& source, const std::string& id) {
    if (source != "simready") {
        return;
    }
    auto& rt = runtime();
    std::lock_guard<std::mutex> lock(rt.mutex);
    rt.ensureInit();
    const std::string key = source + ":" + id;
    if (rt.thumbPaths.count(key) || rt.thumbFailed.count(key)) {
        return;
    }
    if (rt.activeThumb && rt.activeThumb->key == key) {
        return;
    }
    for (const auto& item : rt.thumbQueue) {
        if (item.first == source && item.second == id) {
            return;
        }
    }
    if (rt.thumbQueue.size() > 32) {
        rt.thumbQueue.erase(rt.thumbQueue.begin());
    }
    rt.thumbQueue.emplace_back(source, id);
}

} // namespace rtapi
#endif
