#include "UI/AssetLibraryUI.h"

#include "Api/RtApiAssetLibrary.h"
#include "TriangleMesh.h"
#include "imgui.h"
#include "imgui_internal.h"
#include "scene_ui.h"

#include <SDL.h>
#include <SDL_image.h>
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shobjidl.h>
#include <wrl/client.h>
#pragma comment(lib, "ole32.lib")
#endif

extern SDL_Renderer* renderer;

namespace AssetLibraryUI {
namespace {

using Json = nlohmann::json;
constexpr const char* kPayload = "RT_ONLINE_ASSET";
constexpr uint64_t kConfirmBytes = 500ull * 1024ull * 1024ull;

struct DragItem {
    char source[32]{};
    char id[192]{};
    char variant[64]{};
    char lod[16]{};
    char textureRes[16]{};
    uint64_t bytes = 0;
    bool local = false;
};

struct State {
    int sourceIdx = 0; // 0 = simready, 1 = megascans
    int megascansTypeFilter = 0; // 0 = All, 1 = 3D, 2 = Materials
    char search[160]{};
    int categoryIdx = 0;
    std::vector<std::string> categories{"All"};
    std::string loadedCatSource;

    std::string lastQueryKey;
    Json items = Json::array();
    size_t total = 0;
    bool dirty = true;

    std::string selectedSource;
    std::string selectedId;
    Json selectedInfo;
    std::string selectedInfoKey;
    int selectedVariantIdx = 0;
    int selectedLodIdx = 0;
    int selectedResIdx = 0;
    std::vector<bool> checkedVariants;
    float previewWidth = 280.0f;

    bool showSettings = false;
    bool settingsLoaded = false;
    char megascansRoot[512]{};
    float cacheLimitGb = 20.f;
    bool bridgeEnabled = false;
    bool bridgeRunning = false;
    int bridgePort = 24981;
    uint64_t bridgeReceived = 0;

    std::string notice;
    bool noticeError = false;

    bool confirmOpen = false;
    std::string confirmSource, confirmId, confirmTitle;
    uint64_t confirmBytes = 0;
    std::array<float, 3> confirmPos{0.f, 0.f, 0.f};

    SDL_Renderer* texOwner = nullptr;
    std::map<std::string, SDL_Texture*> textures;
    std::map<std::string, bool> failedTex;

    void clearTextures() {
        for (auto& [_, tex] : textures) {
            if (tex) {
                SDL_DestroyTexture(tex);
            }
        }
        textures.clear();
        failedTex.clear();
        texOwner = renderer;
    }

    const char* currentSource() const {
        return sourceIdx == 0 ? "simready" : "megascans";
    }
};

State& state() {
    static State s;
    return s;
}

std::string formatBytes(uint64_t bytes) {
    char buf[64];
    if (bytes >= 1024ull * 1024ull * 1024ull) {
        std::snprintf(buf, sizeof(buf), "%.2f GB", double(bytes) / (1024.0 * 1024.0 * 1024.0));
    } else if (bytes >= 1024ull * 1024ull) {
        std::snprintf(buf, sizeof(buf), "%.1f MB", double(bytes) / (1024.0 * 1024.0));
    } else if (bytes >= 1024ull) {
        std::snprintf(buf, sizeof(buf), "%.0f KB", double(bytes) / 1024.0);
    } else {
        std::snprintf(buf, sizeof(buf), "%llu B", static_cast<unsigned long long>(bytes));
    }
    return buf;
}

std::string pathToUtf8(const std::filesystem::path& path) {
    const std::u8string u8 = path.generic_u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

std::string browseFolderNative(const std::string& initialDir) {
#ifdef _WIN32
    using Microsoft::WRL::ComPtr;
    const HRESULT initHr = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    std::string result;
    ComPtr<IFileOpenDialog> dialog;
    if (SUCCEEDED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER,
                                   IID_PPV_ARGS(&dialog)))) {
        DWORD options = 0;
        dialog->GetOptions(&options);
        dialog->SetOptions(options | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM |
                           FOS_PATHMUSTEXIST | FOS_NOCHANGEDIR);
        dialog->SetTitle(L"Select Megascans Folder");

        if (!initialDir.empty()) {
            std::error_code ec;
            const std::filesystem::path initPath(
                reinterpret_cast<const char8_t*>(initialDir.data()),
                reinterpret_cast<const char8_t*>(initialDir.data() + initialDir.size()));
            if (std::filesystem::is_directory(initPath, ec)) {
                ComPtr<IShellItem> startItem;
                const std::wstring wideInit = initPath.wstring();
                if (SUCCEEDED(SHCreateItemFromParsingName(
                        wideInit.c_str(), nullptr, IID_PPV_ARGS(&startItem)))) {
                    dialog->SetFolder(startItem.Get());
                }
            }
        }

        if (SUCCEEDED(dialog->Show(nullptr))) {
            ComPtr<IShellItem> item;
            PWSTR selected = nullptr;
            if (SUCCEEDED(dialog->GetResult(&item)) &&
                SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &selected)) &&
                selected != nullptr) {
                result = pathToUtf8(std::filesystem::path(selected));
                CoTaskMemFree(selected);
            }
        }
    }
    dialog.Reset();
    if (SUCCEEDED(initHr)) {
        CoUninitialize();
    }
    return result;
#else
    (void)initialDir;
    return std::string();
#endif
}

void applyMegascansFolder(State& s, const std::string& folder) {
    if (folder.empty()) {
        return;
    }
    std::snprintf(s.megascansRoot, sizeof(s.megascansRoot), "%s", folder.c_str());
    Json out;
    const auto r = rtapi::assetSettings(
        {{"megascans_root", folder}, {"cache_limit_gb", double(s.cacheLimitGb)}}, out);
    s.noticeError = !r.ok;
    s.notice = r.ok ? ("Megascans folder set: " + folder) : r.error;
    s.loadedCatSource.clear();
    s.dirty = true;
}

SDL_Texture* loadThumb(State& s, const std::string& source, const std::string& id) {
    if (!renderer) {
        return nullptr;
    }
    if (s.texOwner != renderer) {
        s.clearTextures();
    }
    const std::string key = source + ":" + id;
    if (auto it = s.textures.find(key); it != s.textures.end()) {
        return it->second;
    }
    if (s.failedTex.count(key)) {
        return nullptr;
    }
    const std::string path = rtapi::assetResolvePreviewFile(source, id);
    if (path.empty()) {
        rtapi::assetRequestThumbnail(source, id);
        return nullptr;
    }
    SDL_Surface* surf = IMG_Load(path.c_str());
    if (!surf) {
        s.failedTex[key] = true;
        return nullptr;
    }
    SDL_Texture* tex = SDL_CreateTextureFromSurface(renderer, surf);
    SDL_FreeSurface(surf);
    if (!tex) {
        s.failedTex[key] = true;
        return nullptr;
    }
    s.textures[key] = tex;
    return tex;
}

void resolveActiveSelectionOptions(const State& s,
                                   std::string& outVar,
                                   std::string& outLod,
                                   std::string& outRes) {
    outVar.clear();
    outLod.clear();
    outRes.clear();
    const Json& info = s.selectedInfo;
    if (!info.is_object()) {
        return;
    }
    std::vector<std::string> activeLods;
    if (info.contains("variants") && info["variants"].is_array() && !info["variants"].empty()) {
        const auto& vars = info["variants"];
        const int idx = std::clamp(s.selectedVariantIdx, 0, static_cast<int>(vars.size()) - 1);
        const auto& v = vars[static_cast<size_t>(idx)];
        if (v.is_string()) {
            outVar = v.get<std::string>();
        } else if (v.is_object()) {
            outVar = v.value("id", std::string());
            if (v.contains("lods") && v["lods"].is_array()) {
                for (const auto& l : v["lods"]) {
                    if (l.is_string()) {
                        activeLods.push_back(l.get<std::string>());
                    }
                }
            }
        }
    }
    if (activeLods.empty() && info.contains("lods") && info["lods"].is_array()) {
        for (const auto& l : info["lods"]) {
            if (l.is_string()) {
                activeLods.push_back(l.get<std::string>());
            }
        }
    }
    if (activeLods.size() >= 2) {
        const int lIdx = std::clamp(s.selectedLodIdx, 0, static_cast<int>(activeLods.size()) - 1);
        outLod = activeLods[static_cast<size_t>(lIdx)];
    }
    if (info.contains("texture_resolutions") && info["texture_resolutions"].is_array()) {
        std::vector<std::string> resList;
        for (const auto& r : info["texture_resolutions"]) {
            if (r.is_string()) {
                resList.push_back(r.get<std::string>());
            }
        }
        if (resList.size() >= 2) {
            const int rIdx = std::clamp(s.selectedResIdx, 0, static_cast<int>(resList.size()) - 1);
            outRes = resList[static_cast<size_t>(rIdx)];
        }
    }
}

void triggerAddVariants(UIContext& ctx, State& s, const std::string& source, const std::string& id,
                        const std::string& title, const std::vector<std::string>& variants,
                        bool allVariants, const std::array<float, 3>& pos,
                        const std::string& lod, const std::string& textureRes) {
    Json req = {{"source", source}, {"id", id}, {"position", {pos[0], pos[1], pos[2]}}};
    if (allVariants) {
        req["all_variants"] = true;
    } else {
        Json arr = Json::array();
        for (const auto& v : variants) {
            arr.push_back(v);
        }
        req["variants"] = std::move(arr);
    }
    if (!lod.empty()) {
        req["lod"] = lod;
    }
    if (!textureRes.empty()) {
        req["texture_res"] = textureRes;
    }
    Json out;
    const auto r = rtapi::assetAdd(ctx, req, out);
    s.noticeError = !r.ok;
    if (!r.ok) {
        s.notice = r.error;
    } else {
        const size_t n = (out.contains("objects") && out["objects"].is_array())
            ? out["objects"].size()
            : variants.size();
        s.notice = "Added " + std::to_string(n) + " variant(s) of " + title;
    }
}

void triggerAdd(UIContext& ctx, State& s, const std::string& source, const std::string& id,
                const std::string& title, uint64_t bytes, bool local,
                const std::array<float, 3>& pos, const std::string& variant = std::string(),
                const std::string& assignTo = std::string(),
                const std::string& lod = std::string(),
                const std::string& textureRes = std::string()) {
    if (!local && bytes > kConfirmBytes) {
        s.confirmOpen = true;
        s.confirmSource = source;
        s.confirmId = id;
        s.confirmTitle = title;
        s.confirmBytes = bytes;
        s.confirmPos = pos;
        return;
    }
    Json req = {{"source", source}, {"id", id}, {"position", {pos[0], pos[1], pos[2]}}};
    if (!variant.empty()) {
        req["variant"] = variant;
    }
    if (!assignTo.empty()) {
        req["assign_to"] = assignTo;
    }
    if (!lod.empty()) {
        req["lod"] = lod;
    }
    if (!textureRes.empty()) {
        req["texture_res"] = textureRes;
    }
    Json out;
    const auto r = rtapi::assetAdd(ctx, req, out);
    s.noticeError = !r.ok;
    if (!r.ok) {
        s.notice = r.error;
    } else if (out.contains("material") && out["material"].is_string() &&
               (!out.contains("objects") || !out["objects"].is_array() || out["objects"].empty())) {
        const int bound = out.value("textures_bound", 0);
        s.notice = "Added material: " + out["material"].get<std::string>() +
                   " (" + std::to_string(bound) + " textures)";
    } else if (out.contains("objects") && out["objects"].is_array() && out["objects"].size() >= 2) {
        s.notice = "Added " + std::to_string(out["objects"].size()) + " variants of " + title;
    } else {
        s.notice = "Queued/added: " + title;
    }
}

void drawActiveDownloads(State& s) {
    Json jobsOut;
    if (!rtapi::assetJobs(jobsOut) || !jobsOut.contains("jobs")) {
        return;
    }
    for (const auto& j : jobsOut["jobs"]) {
        const std::string st = j.value("state", "");
        if (st != "queued" && st != "listing" && st != "downloading" && st != "verifying") {
            continue;
        }
        const std::string jid = j.value("job", "");
        const uint64_t done = j.value("bytes_done", uint64_t(0));
        const uint64_t total = j.value("bytes_total", uint64_t(0));
        const float frac = total > 0 ? static_cast<float>(static_cast<double>(done) /
                                                          static_cast<double>(total))
                                     : 0.0f;
        ImGui::PushID(jid.c_str());
        ImGui::ProgressBar(frac, ImVec2(-64.0f, 0.0f), j.value("id", "").c_str());
        ImGui::SameLine();
        if (ImGui::SmallButton("Cancel")) {
            Json cOut;
            rtapi::assetCancel({{"job", jid}}, cOut);
        }
        ImGui::PopID();
    }
    (void)s;
}

void drawConfirmModal(UIContext& ctx, State& s) {
    if (s.confirmOpen) {
        ImGui::OpenPopup("Confirm Large Download");
        s.confirmOpen = false;
    }
    if (ImGui::BeginPopupModal("Confirm Large Download", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::TextWrapped("%s is %s. Download now?",
                           s.confirmTitle.c_str(), formatBytes(s.confirmBytes).c_str());
        if (ImGui::Button("Download")) {
            Json out;
            const auto r = rtapi::assetAdd(
                ctx,
                {{"source", s.confirmSource},
                 {"id", s.confirmId},
                 {"position", {s.confirmPos[0], s.confirmPos[1], s.confirmPos[2]}}},
                out);
            s.noticeError = !r.ok;
            s.notice = r.ok ? ("Queued: " + s.confirmTitle) : r.error;
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (ImGui::Button("Cancel")) {
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }
}

void syncBridgeSettings(State& s, const Json& out) {
    s.bridgeEnabled = out.value("bridge_enabled", s.bridgeEnabled);
    s.bridgeRunning = out.value("bridge_running", false);
    s.bridgePort = out.value("bridge_port", s.bridgePort);
    s.bridgeReceived = out.value("bridge_received", uint64_t(0));
}

void ensureSettingsLoaded(State& s) {
    if (s.settingsLoaded) {
        return;
    }
    Json out;
    if (rtapi::assetSettings(Json::object(), out)) {
        std::snprintf(s.megascansRoot, sizeof(s.megascansRoot), "%s",
                      out.value("megascans_root", std::string()).c_str());
        s.cacheLimitGb = static_cast<float>(out.value("cache_limit_gb", 20.0));
        syncBridgeSettings(s, out);
    }
    s.settingsLoaded = true;
}

std::string selectedSceneMeshName(const UIContext& ctx) {
    if (ctx.selection.selected.type != SelectableType::Object || !ctx.selection.selected.object) {
        return std::string();
    }
    const auto mesh = std::dynamic_pointer_cast<TriangleMesh>(ctx.selection.selected.object);
    return (mesh && !mesh->nodeName.empty()) ? mesh->nodeName : std::string();
}

void refreshResults(State& s) {
    const std::string src = s.currentSource();
    if (s.loadedCatSource != src) {
        s.categories = {"All"};
        Json catOut;
        if (rtapi::assetCategories(src, catOut) && catOut.contains("categories")) {
            for (const auto& c : catOut["categories"]) {
                if (c.is_string()) {
                    s.categories.push_back(c.get<std::string>());
                }
            }
        }
        s.categoryIdx = 0;
        s.loadedCatSource = src;
    }
    const std::string cat =
        (s.categoryIdx > 0 && s.categoryIdx < int(s.categories.size()))
            ? s.categories[s.categoryIdx]
            : std::string();
    const std::string key = src + "|" + s.search + "|" + cat;
    if (!s.dirty && key == s.lastQueryKey) {
        return;
    }
    s.lastQueryKey = key;
    s.dirty = false;

    Json collected = Json::array();
    size_t offset = 0;
    size_t total = 0;
    constexpr size_t kMaxList = 4000;
    while (offset < kMaxList) {
        Json out;
        Json req = {{"source", src}, {"text", std::string(s.search)},
                    {"category", cat}, {"offset", int(offset)}, {"limit", 200}};
        if (!rtapi::assetSearch(req, out) || !out.contains("items")) {
            break;
        }
        total = out.value("total", size_t(0));
        const auto& page = out["items"];
        if (page.empty()) {
            break;
        }
        for (const auto& item : page) {
            collected.push_back(item);
        }
        offset += page.size();
        if (offset >= total) {
            break;
        }
    }
    s.items = std::move(collected);
    s.total = total;
}

} // namespace

void poll(UIContext& ctx) {
    rtapi::assetPoll(ctx);
}

void drawBrowser(UIContext& ctx, int sourceIdx) {
    State& s = state();
    ensureSettingsLoaded(s);
    const int normalizedSource = (sourceIdx == 1) ? 1 : 0;
    if (s.sourceIdx != normalizedSource) {
        s.sourceIdx = normalizedSource;
        s.dirty = true;
    }

    ImGui::PushID(normalizedSource == 0 ? "SimReadyBrowser" : "MegascansBrowser");

    // Compact top toolbar
    ImGui::SetNextItemWidth(220.0f);
    if (ImGui::InputTextWithHint("##AssetBrowserSearch", "Search assets...",
                                 s.search, sizeof(s.search))) {
        s.dirty = true;
    }
    if (normalizedSource == 1) {
        static constexpr const char* kTypeFilters[] = {"All", "3D", "Materials"};
        ImGui::SameLine();
        ImGui::SetNextItemWidth(100.0f);
        ImGui::Combo("##MsTypeFilter", &s.megascansTypeFilter, kTypeFilters, 3);
        ImGui::SameLine();
        if (ImGui::Button("Browse...")) {
            const std::string picked = browseFolderNative(std::string(s.megascansRoot));
            if (!picked.empty()) {
                applyMegascansFolder(s, picked);
            }
        }
        ImGui::SameLine();
        const std::string bridgeLabel = s.bridgeRunning
            ? ("Bridge: " + std::to_string(s.bridgePort))
            : "Bridge: Off";
        if (ImGui::Button(bridgeLabel.c_str())) {
            Json out;
            const auto r = rtapi::assetSettings({{"bridge_enabled", !s.bridgeEnabled}}, out);
            if (r.ok) {
                syncBridgeSettings(s, out);
                const std::string bErr = out.value("bridge_error", std::string());
                s.noticeError = !bErr.empty();
                s.notice = !bErr.empty()
                    ? bErr
                    : (s.bridgeRunning
                           ? ("Listening for Quixel Bridge on 127.0.0.1:" + std::to_string(s.bridgePort))
                           : "Quixel Bridge receiver stopped.");
            } else {
                s.noticeError = true;
                s.notice = r.error;
            }
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Listen on 127.0.0.1:%d for Quixel Bridge Custom Socket Export",
                              s.bridgePort);
        }
        ImGui::SameLine();
        if (s.megascansRoot[0] != '\0') {
            ImGui::TextDisabled("%s", s.megascansRoot);
        } else {
            if (ImGui::SmallButton("Select Megascans folder...")) {
                const std::string picked = browseFolderNative(std::string());
                if (!picked.empty()) {
                    applyMegascansFolder(s, picked);
                }
            }
        }
    } else {
        ImGui::SameLine();
        if (ImGui::Button(s.showSettings ? "Hide settings" : "Settings")) {
            s.showSettings = !s.showSettings;
        }
    }

    refreshResults(s);

    std::vector<int> filteredIndices;
    filteredIndices.reserve(s.items.size());
    for (int i = 0; i < static_cast<int>(s.items.size()); ++i) {
        const auto& item = s.items[static_cast<size_t>(i)];
        if (normalizedSource == 1 && s.megascansTypeFilter != 0) {
            const bool matOnly = item.value("material_only", false);
            if (s.megascansTypeFilter == 1 && matOnly) {
                continue;
            }
            if (s.megascansTypeFilter == 2 && !matOnly) {
                continue;
            }
        }
        filteredIndices.push_back(i);
    }

    ImGui::SameLine();
    ImGui::TextDisabled("%zu items", filteredIndices.size());

    if (normalizedSource == 0 && s.showSettings) {
        ImGui::SetNextItemWidth(220.0f);
        ImGui::SliderFloat("Cache limit (GB)", &s.cacheLimitGb, 1.0f, 500.0f, "%.0f GB");
        ImGui::SameLine();
        if (ImGui::Button("Apply")) {
            Json out;
            const auto r = rtapi::assetSettings(
                {{"megascans_root", std::string(s.megascansRoot)},
                 {"cache_limit_gb", static_cast<double>(s.cacheLimitGb)}},
                out);
            s.noticeError = !r.ok;
            s.notice = r.ok ? "Settings saved." : r.error;
        }
    }

    drawActiveDownloads(s);
    if (!s.notice.empty()) {
        if (s.noticeError) {
            ImGui::TextColored(ImVec4(1.0f, 0.6f, 0.6f, 1.0f), "%s", s.notice.c_str());
        } else {
            ImGui::TextDisabled("%s", s.notice.c_str());
        }
    }

    const ImVec2 avail = ImGui::GetContentRegionAvail();
    const bool showCats = avail.x >= 520.0f;
    const bool showPreview = avail.x >= 720.0f;
    const float catsW = showCats ? 170.0f : 0.0f;
    const float spacing = 8.0f;
    const float splitterW = 6.0f;
    const float splitterGap = 2.0f;
    const float maxPreviewW = std::max(220.0f, std::min(520.0f, avail.x - catsW - 180.0f));
    s.previewWidth = std::clamp(s.previewWidth, 220.0f, maxPreviewW);
    const float previewW = showPreview ? s.previewWidth : 0.0f;
    const float gridW = std::max(
        140.0f,
        avail.x - catsW - previewW - (showCats ? spacing : 0.0f) -
            (showPreview ? (splitterW + splitterGap * 2.0f) : 0.0f));
    const float paneH = std::max(120.0f, avail.y);

    // Left: Categories
    if (showCats) {
        if (ImGui::BeginChild("##AssetCats", ImVec2(catsW, paneH), true)) {
            for (int i = 0; i < static_cast<int>(s.categories.size()); ++i) {
                if (ImGui::Selectable(s.categories[static_cast<size_t>(i)].c_str(),
                                      i == s.categoryIdx)) {
                    s.categoryIdx = i;
                    s.dirty = true;
                }
            }
        }
        ImGui::EndChild();
        ImGui::SameLine();
    }

    // Center: Clipped multi-column thumbnail grid
    if (ImGui::BeginChild("##AssetGrid", ImVec2(gridW, paneH), true)) {
        const float innerW = ImGui::GetContentRegionAvail().x;
        const float tileW = 112.0f;
        const float tileH = 132.0f;
        const float tileGap = 8.0f;
        const int cols = std::max(1, static_cast<int>((innerW + tileGap) / (tileW + tileGap)));
        const int count = static_cast<int>(filteredIndices.size());
        const int rows = (count + cols - 1) / cols;

        if (count == 0) {
            if (normalizedSource == 1 && s.megascansRoot[0] == '\0') {
                ImGui::TextDisabled("Select a Megascans folder to browse local 3D assets and materials.");
            } else {
                ImGui::TextDisabled("No assets match the current filter.");
            }
        } else {
            ImGuiListClipper clipper;
            clipper.Begin(rows, tileH + tileGap);
            while (clipper.Step()) {
                for (int row = clipper.DisplayStart; row < clipper.DisplayEnd; ++row) {
                    for (int col = 0; col < cols; ++col) {
                        const int posIdx = row * cols + col;
                        if (posIdx >= count) {
                            break;
                        }
                        if (col > 0) {
                            ImGui::SameLine(0.0f, tileGap);
                        }
                        const int itemIdx = filteredIndices[static_cast<size_t>(posIdx)];
                        const auto& item = s.items[static_cast<size_t>(itemIdx)];
                        const std::string src = item.value("source", "");
                        const std::string id = item.value("id", "");
                        const std::string title = item.value("title", id);
                        const uint64_t bytes = item.value("bytes", uint64_t(0));
                        const bool local = item.value("local", false);
                        const bool matOnly = item.value("material_only", false);
                        const bool hasPreview = item.value("has_preview", false);
                        const bool selected = (s.selectedSource == src && s.selectedId == id);

                        ImGui::PushID(itemIdx);
                        const ImVec2 cardPos = ImGui::GetCursorScreenPos();
                        if (ImGui::Selectable("##tile", selected,
                                              ImGuiSelectableFlags_AllowDoubleClick,
                                              ImVec2(tileW, tileH))) {
                            if (s.selectedSource != src || s.selectedId != id) {
                                s.selectedSource = src;
                                s.selectedId = id;
                                s.selectedVariantIdx = 0;
                            }
                            if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                                std::string activeVar;
                                std::string activeLod;
                                std::string activeRes;
                                if (s.selectedInfoKey == (src + ":" + id)) {
                                    resolveActiveSelectionOptions(s, activeVar, activeLod, activeRes);
                                }
                                triggerAdd(ctx, s, src, id, title, bytes, local,
                                           {0.0f, 0.0f, 0.0f}, activeVar, std::string(),
                                           activeLod, activeRes);
                            }
                        }
                        if (!matOnly && ImGui::BeginDragDropSource(
                                ImGuiDragDropFlags_SourceAllowNullID)) {
                            DragItem payload{};
                            std::snprintf(payload.source, sizeof(payload.source), "%s", src.c_str());
                            std::snprintf(payload.id, sizeof(payload.id), "%s", id.c_str());
                            if (s.selectedInfoKey == (src + ":" + id)) {
                                std::string activeVar;
                                std::string activeLod;
                                std::string activeRes;
                                resolveActiveSelectionOptions(s, activeVar, activeLod, activeRes);
                                std::snprintf(payload.variant, sizeof(payload.variant), "%s",
                                              activeVar.c_str());
                                std::snprintf(payload.lod, sizeof(payload.lod), "%s",
                                              activeLod.c_str());
                                std::snprintf(payload.textureRes, sizeof(payload.textureRes), "%s",
                                              activeRes.c_str());
                            }
                            payload.bytes = bytes;
                            payload.local = local;
                            ImGui::SetDragDropPayload(kPayload, &payload, sizeof(payload));
                            ImGui::TextUnformatted(title.c_str());
                            ImGui::EndDragDropSource();
                        } else if (ImGui::IsItemHovered()) {
                            ImGui::SetTooltip("%s\n%s", title.c_str(),
                                              matOnly ? "Double-click to add material."
                                                      : "Double-click to add or drag into viewport.");
                        }

                        if (ImGui::IsItemVisible()) {
                            ImDrawList* draw = ImGui::GetWindowDrawList();
                            const ImVec2 cardEnd(cardPos.x + tileW, cardPos.y + tileH);
                            const float thumbSide = 88.0f;
                            const ImVec2 thumbMin(cardPos.x + (tileW - thumbSide) * 0.5f,
                                                  cardPos.y + 6.0f);
                            const ImVec2 thumbMax(thumbMin.x + thumbSide, thumbMin.y + thumbSide);
                            SDL_Texture* tex = hasPreview ? loadThumb(s, src, id) : nullptr;
                            if (tex) {
                                draw->AddImageRounded(reinterpret_cast<ImTextureID>(tex),
                                                      thumbMin, thumbMax,
                                                      ImVec2(0.0f, 0.0f), ImVec2(1.0f, 1.0f),
                                                      IM_COL32_WHITE, 4.0f);
                            } else {
                                draw->AddRectFilled(thumbMin, thumbMax,
                                                    ImGui::GetColorU32(ImGuiCol_FrameBg), 4.0f);
                            }
                            draw->AddRect(
                                cardPos, cardEnd,
                                ImGui::GetColorU32(selected ? ImGuiCol_CheckMark : ImGuiCol_Border),
                                4.0f, 0, selected ? 2.0f : 1.0f);

                            const ImVec2 titleMin(cardPos.x + 6.0f, thumbMax.y + 4.0f);
                            const ImVec2 titleMax(cardEnd.x - 6.0f, titleMin.y + ImGui::GetFontSize());
                            ImGui::RenderTextEllipsis(draw, titleMin, titleMax, titleMax.x,
                                                      title.c_str(), nullptr, nullptr);

                            const std::string sub = matOnly
                                ? ("Material | " + formatBytes(bytes))
                                : (std::string(local ? "Local | " : "Remote | ") + formatBytes(bytes));
                            const ImVec2 subMin(cardPos.x + 6.0f, titleMax.y + 1.0f);
                            const ImVec2 subMax(cardEnd.x - 6.0f, cardEnd.y - 4.0f);
                            ImGui::PushStyleColor(ImGuiCol_Text,
                                                  ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
                            ImGui::RenderTextEllipsis(draw, subMin, subMax, subMax.x,
                                                      sub.c_str(), nullptr, nullptr);
                            ImGui::PopStyleColor();
                        }
                        ImGui::PopID();
                    }
                }
            }
        }
    }
    ImGui::EndChild();

    // Right: Resizable splitter + selected asset preview & details
    if (showPreview) {
        ImGui::SameLine(0.0f, splitterGap);
        ImGui::InvisibleButton("##AssetPreviewSplitter", ImVec2(splitterW, paneH));
        const bool splitterHovered = ImGui::IsItemHovered();
        const bool splitterActive = ImGui::IsItemActive();
        if (splitterHovered || splitterActive) {
            ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
        }
        if (splitterActive) {
            s.previewWidth = std::clamp(
                s.previewWidth - ImGui::GetIO().MouseDelta.x, 220.0f, maxPreviewW);
        }
        {
            const ImVec2 sMin = ImGui::GetItemRectMin();
            const ImVec2 sMax = ImGui::GetItemRectMax();
            const float cx = (sMin.x + sMax.x) * 0.5f;
            const ImU32 lineCol = ImGui::GetColorU32(
                splitterActive ? ImGuiCol_SeparatorActive
                               : (splitterHovered ? ImGuiCol_SeparatorHovered
                                                  : ImGuiCol_Separator));
            ImGui::GetWindowDrawList()->AddRectFilled(
                ImVec2(cx - 1.0f, sMin.y + 4.0f), ImVec2(cx + 1.0f, sMax.y - 4.0f), lineCol, 1.0f);
        }
        ImGui::SameLine(0.0f, splitterGap);
        if (ImGui::BeginChild("##AssetPreview", ImVec2(previewW, paneH), true)) {
            if (s.selectedId.empty() || s.selectedSource != s.currentSource()) {
                ImGui::TextDisabled("Select an asset to inspect details, double-click or drag into viewport.");
            } else {
                const std::string infoKey = s.selectedSource + ":" + s.selectedId;
                if (s.selectedInfoKey != infoKey) {
                    s.selectedInfoKey = infoKey;
                    s.selectedInfo = Json::object();
                    rtapi::assetInfo({{"source", s.selectedSource}, {"id", s.selectedId}},
                                     s.selectedInfo);
                    s.selectedVariantIdx = 0;
                    s.selectedLodIdx = 0;
                    s.selectedResIdx = 0;
                    s.checkedVariants.clear();
                }
                const Json& info = s.selectedInfo;
                const std::string title = info.value("title", s.selectedId);
                const std::string category = info.value("category", "");
                const std::string license = info.value("license", "");
                const uint64_t bytes = info.value("bytes", uint64_t(0));
                const bool local = info.value("local", false);
                const bool matOnly = info.value("material_only", false);
                const bool hasPreview = info.value("has_preview", false);

                const float side = std::clamp(ImGui::GetContentRegionAvail().x - 24.0f, 120.0f, 220.0f);
                const float padX = std::max(0.0f, (ImGui::GetContentRegionAvail().x - side) * 0.5f);
                ImGui::SetCursorPosX(ImGui::GetCursorPosX() + padX);
                SDL_Texture* tex = hasPreview ? loadThumb(s, s.selectedSource, s.selectedId) : nullptr;
                if (tex) {
                    ImGui::Image(reinterpret_cast<ImTextureID>(tex), ImVec2(side, side));
                } else {
                    ImGui::Button("No Preview", ImVec2(side, side));
                }
                ImGui::Separator();
                ImGui::TextWrapped("%s", title.c_str());
                if (!category.empty()) {
                    ImGui::TextDisabled("Category: %s", category.c_str());
                }
                ImGui::TextDisabled("Size: %s (%s)", formatBytes(bytes).c_str(),
                                    matOnly ? "Material" : (local ? "Local" : "Remote"));
                if (!license.empty()) {
                    ImGui::TextDisabled("License: %s", license.c_str());
                }
                if (info.contains("size_m") && info["size_m"].is_array() && info["size_m"].size() == 3) {
                    const double sx = info["size_m"][0].get<double>();
                    const double sy = info["size_m"][1].get<double>();
                    const double sz = info["size_m"][2].get<double>();
                    if (sx > 0.0 || sy > 0.0 || sz > 0.0) {
                        ImGui::TextDisabled("Dimensions: %.2f x %.2f x %.2f m", sx, sy, sz);
                    }
                }

                // Megascans texture map badges (no raw filesystem paths)
                if (info.contains("texture_maps") && info["texture_maps"].is_array() &&
                    !info["texture_maps"].empty()) {
                    std::string maps;
                    for (const auto& m : info["texture_maps"]) {
                        if (!m.is_string()) {
                            continue;
                        }
                        if (!maps.empty()) {
                            maps += ", ";
                        }
                        maps += m.get<std::string>();
                    }
                    if (!maps.empty()) {
                        ImGui::TextWrapped("Maps: %s", maps.c_str());
                    }
                }

                std::string chosenVariant;
                std::vector<std::string> variantIds;
                std::vector<std::string> activeLods;
                if (info.contains("variants") && info["variants"].is_array() &&
                    !info["variants"].empty()) {
                    std::vector<std::vector<std::string>> variantLods;
                    for (const auto& v : info["variants"]) {
                        if (v.is_string()) {
                            variantIds.push_back(v.get<std::string>());
                            variantLods.emplace_back();
                        } else if (v.is_object() && v.contains("id") && v["id"].is_string()) {
                            variantIds.push_back(v["id"].get<std::string>());
                            std::vector<std::string> vl;
                            if (v.contains("lods") && v["lods"].is_array()) {
                                for (const auto& l : v["lods"]) {
                                    if (l.is_string()) {
                                        vl.push_back(l.get<std::string>());
                                    }
                                }
                            }
                            variantLods.push_back(std::move(vl));
                        }
                    }
                    if (!variantIds.empty()) {
                        s.selectedVariantIdx = std::clamp(
                            s.selectedVariantIdx, 0, static_cast<int>(variantIds.size()) - 1);
                        ImGui::SetNextItemWidth(-1.0f);
                        if (ImGui::BeginCombo("Variant",
                                              variantIds[static_cast<size_t>(s.selectedVariantIdx)].c_str())) {
                            for (int vIdx = 0; vIdx < static_cast<int>(variantIds.size()); ++vIdx) {
                                if (ImGui::Selectable(variantIds[static_cast<size_t>(vIdx)].c_str(),
                                                      vIdx == s.selectedVariantIdx)) {
                                    s.selectedVariantIdx = vIdx;
                                    s.selectedLodIdx = 0;
                                }
                            }
                            ImGui::EndCombo();
                        }
                        chosenVariant = variantIds[static_cast<size_t>(s.selectedVariantIdx)];
                        activeLods = variantLods[static_cast<size_t>(s.selectedVariantIdx)];
                    }
                }
                if (activeLods.empty() && info.contains("lods") && info["lods"].is_array()) {
                    for (const auto& l : info["lods"]) {
                        if (l.is_string()) {
                            activeLods.push_back(l.get<std::string>());
                        }
                    }
                }

                std::string chosenLod;
                if (activeLods.size() >= 2) {
                    s.selectedLodIdx = std::clamp(
                        s.selectedLodIdx, 0, static_cast<int>(activeLods.size()) - 1);
                    ImGui::SetNextItemWidth(-1.0f);
                    if (ImGui::BeginCombo("Model LOD",
                                          activeLods[static_cast<size_t>(s.selectedLodIdx)].c_str())) {
                        for (int lIdx = 0; lIdx < static_cast<int>(activeLods.size()); ++lIdx) {
                            if (ImGui::Selectable(activeLods[static_cast<size_t>(lIdx)].c_str(),
                                                  lIdx == s.selectedLodIdx)) {
                                s.selectedLodIdx = lIdx;
                            }
                        }
                        ImGui::EndCombo();
                    }
                    chosenLod = activeLods[static_cast<size_t>(s.selectedLodIdx)];
                }

                std::string chosenRes;
                if (info.contains("texture_resolutions") && info["texture_resolutions"].is_array()) {
                    std::vector<std::string> resList;
                    for (const auto& tr : info["texture_resolutions"]) {
                        if (tr.is_string()) {
                            resList.push_back(tr.get<std::string>());
                        }
                    }
                    if (resList.size() >= 2) {
                        s.selectedResIdx = std::clamp(
                            s.selectedResIdx, 0, static_cast<int>(resList.size()) - 1);
                        ImGui::SetNextItemWidth(-1.0f);
                        if (ImGui::BeginCombo("Texture Res",
                                              resList[static_cast<size_t>(s.selectedResIdx)].c_str())) {
                            for (int rIdx = 0; rIdx < static_cast<int>(resList.size()); ++rIdx) {
                                if (ImGui::Selectable(resList[static_cast<size_t>(rIdx)].c_str(),
                                                      rIdx == s.selectedResIdx)) {
                                    s.selectedResIdx = rIdx;
                                }
                            }
                            ImGui::EndCombo();
                        }
                        chosenRes = resList[static_cast<size_t>(s.selectedResIdx)];
                    }
                }

                ImGui::Spacing();
                if (ImGui::Button(matOnly ? "Add Material" : "Add to Scene", ImVec2(-1.0f, 0.0f))) {
                    triggerAdd(ctx, s, s.selectedSource, s.selectedId, title, bytes, local,
                               {0.0f, 0.0f, 0.0f}, chosenVariant, std::string(),
                               chosenLod, chosenRes);
                }
                if (!matOnly && variantIds.size() >= 2) {
                    if (s.checkedVariants.size() != variantIds.size()) {
                        s.checkedVariants.assign(variantIds.size(), false);
                    }
                    ImGui::Separator();
                    ImGui::TextDisabled("Multi-Variant");
                    ImGui::SameLine();
                    if (ImGui::SmallButton("All")) {
                        std::fill(s.checkedVariants.begin(), s.checkedVariants.end(), true);
                    }
                    ImGui::SameLine();
                    if (ImGui::SmallButton("None")) {
                        std::fill(s.checkedVariants.begin(), s.checkedVariants.end(), false);
                    }
                    const float availVarW = ImGui::GetContentRegionAvail().x;
                    const int varCols = std::max(2, static_cast<int>(availVarW / 92.0f));
                    const float varColW = availVarW / static_cast<float>(varCols);
                    int checkedCount = 0;
                    for (size_t vIdx = 0; vIdx < variantIds.size(); ++vIdx) {
                        const int col = static_cast<int>(vIdx % static_cast<size_t>(varCols));
                        if (col > 0) {
                            ImGui::SameLine(varColW * static_cast<float>(col));
                        }
                        bool chk = s.checkedVariants[vIdx];
                        if (ImGui::Checkbox(variantIds[vIdx].c_str(), &chk)) {
                            s.checkedVariants[vIdx] = chk;
                        }
                        if (s.checkedVariants[vIdx]) {
                            ++checkedCount;
                        }
                    }
                    if (checkedCount > 0) {
                        const std::string mvLabel =
                            "Add Selected Variants (" + std::to_string(checkedCount) + ")";
                        if (ImGui::Button(mvLabel.c_str(), ImVec2(-1.0f, 0.0f))) {
                            std::vector<std::string> pickedVars;
                            pickedVars.reserve(static_cast<size_t>(checkedCount));
                            for (size_t vIdx = 0; vIdx < variantIds.size(); ++vIdx) {
                                if (s.checkedVariants[vIdx]) {
                                    pickedVars.push_back(variantIds[vIdx]);
                                }
                            }
                            triggerAddVariants(ctx, s, s.selectedSource, s.selectedId, title,
                                               pickedVars, false, {0.0f, 0.0f, 0.0f},
                                               chosenLod, chosenRes);
                        }
                    } else if (ImGui::Button("Add All Variants", ImVec2(-1.0f, 0.0f))) {
                        triggerAddVariants(ctx, s, s.selectedSource, s.selectedId, title,
                                           variantIds, true, {0.0f, 0.0f, 0.0f},
                                           chosenLod, chosenRes);
                    }
                }
                if (matOnly) {
                    const std::string targetName = selectedSceneMeshName(ctx);
                    if (!targetName.empty()) {
                        const std::string btnLabel = "Add & Assign to " + targetName;
                        if (ImGui::Button(btnLabel.c_str(), ImVec2(-1.0f, 0.0f))) {
                            triggerAdd(ctx, s, s.selectedSource, s.selectedId, title, bytes, local,
                                       {0.0f, 0.0f, 0.0f}, chosenVariant, targetName,
                                       chosenLod, chosenRes);
                        }
                    }
                }
            }
        }
        ImGui::EndChild();
    }

    drawConfirmModal(ctx, s);
    ImGui::PopID();
}

void drawLibrary(UIContext& ctx) {
    if (!ImGui::CollapsingHeader("Asset Library")) {
        return;
    }
    State& s = state();
    if (!s.settingsLoaded) {
        Json out;
        if (rtapi::assetSettings(Json::object(), out)) {
            std::snprintf(s.megascansRoot, sizeof(s.megascansRoot), "%s",
                          out.value("megascans_root", std::string()).c_str());
            s.cacheLimitGb = float(out.value("cache_limit_gb", 20.0));
        }
        s.settingsLoaded = true;
    }

    static constexpr const char* kSources[] = {"SimReady", "Megascans"};
    ImGui::SetNextItemWidth(-1);
    if (ImGui::Combo("Source", &s.sourceIdx, kSources, 2)) {
        s.dirty = true;
    }
    ImGui::SetNextItemWidth(-1);
    if (ImGui::InputTextWithHint("##AssetSearch", "Search assets...", s.search, sizeof(s.search))) {
        s.dirty = true;
    }

    refreshResults(s);

    ImGui::SetNextItemWidth(-1);
    if (ImGui::BeginCombo("Category", s.categories[s.categoryIdx].c_str())) {
        for (int i = 0; i < int(s.categories.size()); ++i) {
            if (ImGui::Selectable(s.categories[i].c_str(), i == s.categoryIdx)) {
                s.categoryIdx = i;
                s.dirty = true;
            }
        }
        ImGui::EndCombo();
    }

    if (ImGui::SmallButton(s.showSettings ? "Hide settings" : "Settings")) {
        s.showSettings = !s.showSettings;
    }
    ImGui::SameLine();
    ImGui::TextDisabled("%zu items", s.total);

    if (s.showSettings) {
        ImGui::Separator();
        ImGui::TextUnformatted("Megascans folder");
        ImGui::SetNextItemWidth(-80.f);
        ImGui::InputText("##MsRoot", s.megascansRoot, sizeof(s.megascansRoot));
        ImGui::SameLine();
        if (ImGui::Button("Browse...", ImVec2(-1.f, 0.f))) {
            const std::string picked = browseFolderNative(std::string(s.megascansRoot));
            if (!picked.empty()) {
                applyMegascansFolder(s, picked);
            }
        }
        ImGui::SetNextItemWidth(-1);
        ImGui::SliderFloat("Cache limit (GB)", &s.cacheLimitGb, 1.f, 500.f, "%.0f GB");
        if (ImGui::Button("Apply settings", ImVec2(-1, 0))) {
            Json out;
            const auto r = rtapi::assetSettings(
                {{"megascans_root", std::string(s.megascansRoot)},
                 {"cache_limit_gb", double(s.cacheLimitGb)}},
                out);
            s.noticeError = !r.ok;
            s.notice = r.ok ? "Settings saved." : r.error;
            s.loadedCatSource.clear();
            s.dirty = true;
        }
        ImGui::Separator();
    }

    if (s.sourceIdx == 1 && s.megascansRoot[0] == '\0') {
        if (ImGui::Button("Select Megascans folder...", ImVec2(-1.f, 0.f))) {
            const std::string picked = browseFolderNative(std::string());
            if (!picked.empty()) {
                applyMegascansFolder(s, picked);
            }
        }
    }

    drawActiveDownloads(s);

    if (!s.notice.empty()) {
        if (s.noticeError) {
            ImGui::TextColored(ImVec4(1.f, 0.6f, 0.6f, 1.f), "%s", s.notice.c_str());
        } else {
            ImGui::TextWrapped("%s", s.notice.c_str());
        }
    }

    const float listH = ImGui::GetFontSize() * 18.f;
    if (ImGui::BeginChild("##AssetCards", ImVec2(0.f, listH), true)) {
        ImGuiListClipper clipper;
        clipper.Begin(int(s.items.size()));
        while (clipper.Step()) {
            for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i) {
                const auto& item = s.items[i];
                const std::string src = item.value("source", "");
                const std::string id = item.value("id", "");
                const std::string title = item.value("title", id);
                const uint64_t bytes = item.value("bytes", uint64_t(0));
                const bool local = item.value("local", false);
                const bool matOnly = item.value("material_only", false);
                const bool hasPreview = item.value("has_preview", false);

                ImGui::PushID(i);
                const float thumbSide = 40.f;
                SDL_Texture* tex = hasPreview ? loadThumb(s, src, id) : nullptr;
                if (tex) {
                    ImGui::Image(reinterpret_cast<ImTextureID>(tex), ImVec2(thumbSide, thumbSide));
                } else {
                    ImGui::Button("##NoThumb", ImVec2(thumbSide, thumbSide));
                }
                ImGui::SameLine();
                ImGui::BeginGroup();
                ImGui::TextUnformatted(title.c_str());
                if (matOnly) {
                    ImGui::TextDisabled("%s | Material", formatBytes(bytes).c_str());
                } else {
                    ImGui::TextDisabled("%s | %s", formatBytes(bytes).c_str(),
                                        local ? "Local" : "Remote");
                }
                ImGui::EndGroup();

                if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(0)) {
                    triggerAdd(ctx, s, src, id, title, bytes, local, {0.f, 0.f, 0.f});
                }
                if (!matOnly && ImGui::BeginDragDropSource(ImGuiDragDropFlags_SourceAllowNullID)) {
                    DragItem payload{};
                    std::snprintf(payload.source, sizeof(payload.source), "%s", src.c_str());
                    std::snprintf(payload.id, sizeof(payload.id), "%s", id.c_str());
                    payload.bytes = bytes;
                    payload.local = local;
                    ImGui::SetDragDropPayload(kPayload, &payload, sizeof(payload));
                    ImGui::TextUnformatted(title.c_str());
                    ImGui::EndDragDropSource();
                }
                ImGui::SameLine();
                const float addW = 48.f;
                const float rightEdge = ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x;
                if (rightEdge > ImGui::GetCursorPosX() + addW) {
                    ImGui::SetCursorPosX(rightEdge - addW);
                }
                if (ImGui::SmallButton("Add")) {
                    triggerAdd(ctx, s, src, id, title, bytes, local, {0.f, 0.f, 0.f});
                }
                ImGui::Separator();
                ImGui::PopID();
            }
        }
    }
    ImGui::EndChild();

    drawConfirmModal(ctx, s);
}

void drop(UIContext& ctx, unsigned dock, float left, float top, float right, float bottom,
          void* owner, Raycast cast, Outline /*outline*/) {
    if (!ImGui::IsDragDropActive()) {
        return;
    }
    const ImGuiPayload* active = ImGui::GetDragDropPayload();
    if (!active || !active->IsDataType(kPayload)) {
        return;
    }
    const ImVec2 mouse = ImGui::GetMousePos();
    const ImGuiIO& io = ImGui::GetIO();
    if (mouse.x < left || mouse.x > io.DisplaySize.x - right ||
        mouse.y < top || mouse.y > io.DisplaySize.y - bottom) {
        return;
    }
    (void)dock;
    if (!ImGui::IsMouseReleased(0) || active->DataSize != sizeof(DragItem)) {
        return;
    }
    const auto* item = static_cast<const DragItem*>(active->Data);
    Vec3 hit(0.f, 0.f, 0.f), normal(0.f, 1.f, 0.f);
    if (cast && owner) {
        cast(owner, ctx, mouse, hit, normal);
    }
    State& s = state();
    triggerAdd(ctx, s, item->source, item->id, item->id, item->bytes, item->local,
               {hit.x, hit.y, hit.z}, item->variant, std::string(), item->lod, item->textureRes);
}

} // namespace AssetLibraryUI
