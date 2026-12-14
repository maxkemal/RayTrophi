#include "UI/DynamicTextureUI.h"

#include "Api/RtApiGameDynamicTextures.h"
#include "Game/GameBlackboard.h"
#include "Game/GameRuntime.h"
#include "ProjectManager.h"
#include "UI/AuthoringKit.h"
#include "imgui.h"
#include "json.hpp"
#include "scene_ui.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace DynamicTextureUI {
namespace {

using json = nlohmann::json;
namespace Fields = UI::Authoring;
namespace fs = std::filesystem;

enum Source { Scope, Gif, Sheet, Sequence, Mp4, CameraFeed };
constexpr const char* types[] = {"oscilloscope", "gif", "sprite_sheet", "png_sequence",
                                 "mp4", "camera"};
constexpr const char* labels[] = {"Oscilloscope", "GIF", "Sprite sheet", "PNG sequence",
                                  "MP4 video", "Camera preview"};

int sourceOf(const json& item) {
    for (int i = 0; i < IM_ARRAYSIZE(types); ++i) {
        if (item.at("type") == types[i]) {
            return i;
        }
    }
    return Scope;
}

struct Draft {
    json original;
    std::string id;
    std::string input;
    int source = Scope;
    std::string gif;
    std::string video;
    std::string sheet;
    std::vector<std::string> paths;
    int selected = 0;
    int columns = 1;
    int rows = 1;
    bool loop = true;
    int width = 512;
    int height = 256;
    int fps = 30;
    float target = 4.0f;
    float range = 4.0f;
    float noise = 0.7f;
    float persistence = 0.82f;
    float intensity = 1.5f;
    bool scanlines = true;
    bool remove = false;
    std::string error;
};

void beginEdit(Draft& draft, const json& items, const json& item) {
    draft.original = item;
    if (item.is_null()) {
        int number = 1;
        do {
            draft.id = "screen_" + std::to_string(number++);
        } while (std::any_of(items.begin(), items.end(), [&](const json& other) {
            return other.at("id") == draft.id;
        }));
        return;
    }
    draft.id = item.at("id").get<std::string>();
    draft.source = sourceOf(item);
    draft.input = item.value("input", std::string());
    if (draft.source == Gif) {
        draft.gif = item.at("path").get<std::string>();
    } else if (draft.source == Mp4) {
        draft.video = item.at("path").get<std::string>();
    } else if (draft.source == Sheet) {
        draft.sheet = item.at("path").get<std::string>();
        draft.columns = item.at("columns").get<int>();
        draft.rows = item.at("rows").get<int>();
    } else if (draft.source == Sequence) {
        draft.paths = item.at("paths").get<std::vector<std::string>>();
    }
    draft.loop = item.value("loop", draft.loop);
    draft.width = item.value("width", draft.width);
    draft.height = item.value("height", draft.height);
    draft.fps = item.value("fps", draft.fps);
    draft.target = item.value("target", draft.target);
    draft.range = item.value("range", draft.range);
    draft.noise = item.value("noise", draft.noise);
    draft.persistence = item.value("persistence", draft.persistence);
    draft.intensity = item.value("intensity", draft.intensity);
    draft.scanlines = item.value("scanlines", draft.scanlines);
}

json screenSpec(const Draft& draft, const std::string& material) {
    json row = {{"type", types[draft.source]}, {"material", material},
                {"id", draft.id}, {"intensity", draft.intensity}};
    if (draft.source == Scope || draft.source == Sheet || draft.source == Sequence) {
        row["fps"] = draft.fps;
    }
    if (draft.source == Scope) {
        row["input"] = draft.input;
        row["target"] = draft.target;
        row["range"] = draft.range;
        row["noise"] = draft.noise;
        row["persistence"] = draft.persistence;
        row["scanlines"] = draft.scanlines;
        row["width"] = draft.width;
        row["height"] = draft.height;
    } else if (draft.source != CameraFeed) {
        row["loop"] = draft.loop;
        if (draft.source == Gif) {
            row["path"] = draft.gif;
        } else if (draft.source == Mp4) {
            row["path"] = draft.video;
        } else if (draft.source == Sheet) {
            row["path"] = draft.sheet;
            row["columns"] = draft.columns;
            row["rows"] = draft.rows;
        } else {
            row["paths"] = draft.paths;
        }
    }
    return row;
}

void drawScope(Draft& draft) {
    Fields::textRow("input", "Scene variable", draft.input, "Variable name");
    ImGui::SetNextItemWidth(-1.0f);
    if (ImGui::BeginCombo("##pick_input", "Choose scene variable")) {
        const auto snapshot = Game::blackboard().snapshot("scene");
        const auto& scopes = snapshot.at("scopes");
        bool found = false;
        if (const auto scene = scopes.find("scene"); scene != scopes.end()) {
            for (auto it = scene->begin(); it != scene->end(); ++it) {
                if (!it->is_number() && !it->is_boolean()) {
                    continue;
                }
                found = true;
                if (ImGui::Selectable(it.key().c_str(), draft.input == it.key())) {
                    draft.input = it.key();
                }
            }
        }
        if (!found) {
            ImGui::TextDisabled("No numeric scene variables");
        }
        ImGui::EndCombo();
    }
    if (!draft.input.empty()) {
        const auto value = Game::blackboard().get("scene", draft.input);
        double number = 0.0;
        if (value && Game::Blackboard::asDouble(*value, number)) {
            ImGui::TextDisabled("Current value   %.6g", number);
        } else {
            ImGui::TextWrapped("Choose a numeric variable or set it in Playtest.");
        }
    }
    Fields::floatRow("target", "Target", &draft.target, 0.05f, -1e6f, 1e6f, "%.6g",
                     {"The input value that gives the clearest signal."});
    Fields::floatRow("range", "Range", &draft.range, 0.05f, 0.000001f, 1e6f, "%.6g",
                     {"Distance from the target at which the signal is weakest."});
    Fields::sliderFloatRow("noise", "Noise", &draft.noise, 0.0f, 1.0f);
    Fields::sliderFloatRow("persistence", "Persistence", &draft.persistence, 0.0f, 1.0f);
    Fields::checkboxRow("scanlines", "Scanlines", &draft.scanlines);
    Fields::intRow("width", "Width (px)", &draft.width, 64, 1024);
    Fields::intRow("height", "Height (px)", &draft.height, 32, 512);
}

std::string utf8(const fs::path& path) {
    const auto text = path.generic_u8string();
    return std::string(text.begin(), text.end());
}

std::string pickPath(Draft& draft, bool folder = false) {
    draft.error.clear();
    const auto project = ProjectManager::getInstance().getCurrentFilePath();
    if (project.empty()) {
        draft.error = "Save the project first so the image path can be stored relative to it.";
        return {};
    }
    const auto root = fs::path(std::u8string(project.begin(), project.end())).parent_path();
    const auto filter = draft.source == Mp4 ? L"MP4 video\0*.mp4\0" :
                        draft.source == Gif ? L"Animated GIF\0*.gif\0" : L"PNG images\0*.png\0";
    const auto chosen = folder ? SceneUI::selectFolderDialogW(L"Add PNG frames in filename order")
                               : SceneUI::openFileDialogW(filter, utf8(root));
    if (chosen.empty()) {
        return {};
    }
    std::error_code ec;
    const fs::path path(std::u8string(chosen.begin(), chosen.end()));
    const auto relative = fs::relative(path, root, ec);
    if (ec || relative.empty() || relative.is_absolute() || *relative.begin() == "..") {
        draft.error = "Choose a file or folder inside the current project folder.";
        return {};
    }
    if (!folder) {
        return utf8(relative);
    }

    std::vector<std::string> added;
    for (fs::directory_iterator it(path, ec), end; !ec && it != end; it.increment(ec)) {
        const auto& file = it->path();
        auto ext = utf8(file.extension());
        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        if (ext == ".png" && it->is_regular_file(ec)) {
            if (draft.paths.size() + added.size() == 128) {
                draft.error = "The selected folder would exceed the 128-frame limit.";
                return {};
            }
            added.push_back(utf8((relative / file.filename()).lexically_normal()));
        }
    }
    if (ec || added.empty()) {
        draft.error = ec ? "Cannot read the selected folder." : "No PNG files in this folder.";
        return {};
    }
    std::sort(added.begin(), added.end());
    draft.selected = static_cast<int>(draft.paths.size());
    draft.paths.insert(draft.paths.end(), added.begin(), added.end());
    return {};
}

void drawSequence(Draft& draft) {
    ImGui::TextWrapped("%zu / 128 frames in playback order", draft.paths.size());
    ImGui::BeginDisabled(draft.paths.size() >= 128);
    if (ImGui::Button("Add PNG...", ImVec2(-1, 0))) {
        const auto path = pickPath(draft);
        if (!path.empty()) {
            draft.selected = static_cast<int>(draft.paths.size());
            draft.paths.push_back(path);
        }
    }
    if (ImGui::Button("Add PNG folder...", ImVec2(-1, 0))) {
        pickPath(draft, true);
    }
    ImGui::EndDisabled();
    if (draft.paths.empty()) {
        return;
    }
    const int count = static_cast<int>(draft.paths.size());
    const float listHeight = ImGui::GetTextLineHeightWithSpacing() * (std::min)(count + 1, 6);
    if (ImGui::BeginListBox("##frames", ImVec2(-1, listHeight))) {
        for (int i = 0; i < count; ++i) {
            ImGui::PushID(i);
            const auto label = std::to_string(i + 1) + "   " + draft.paths[i];
            if (ImGui::Selectable(label.c_str(), i == draft.selected)) {
                draft.selected = i;
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("%s", draft.paths[i].c_str());
            }
            ImGui::PopID();
        }
        ImGui::EndListBox();
    }
    auto& selected = draft.selected;
    ImGui::PushID(selected);
    Fields::textRow("frame", "Frame path", draft.paths[selected], "assets/001.png");
    ImGui::PopID();
    ImGui::BeginDisabled(selected == 0);
    if (ImGui::Button("Move up", ImVec2(-1, 0))) {
        std::swap(draft.paths[selected], draft.paths[selected - 1]);
        --selected;
    }
    ImGui::EndDisabled();
    ImGui::BeginDisabled(selected + 1 == count);
    if (ImGui::Button("Move down", ImVec2(-1, 0))) {
        std::swap(draft.paths[selected], draft.paths[selected + 1]);
        ++selected;
    }
    ImGui::EndDisabled();
    if (ImGui::Button("Remove frame", ImVec2(-1, 0))) {
        draft.paths.erase(draft.paths.begin() + selected);
        selected = (std::max)(0, (std::min)(selected, count - 2));
        draft.error.clear();
    }
}

void drawControls(Draft& draft) {
    Fields::textRow("id", "Screen ID", draft.id, "screen_1");
    if (Fields::comboRow("type", "Source", &draft.source, labels, IM_ARRAYSIZE(labels))) {
        draft.error.clear();
    }
    if (draft.source == Scope) {
        drawScope(draft);
    } else if (draft.source == CameraFeed) {
        ImGui::TextWrapped("Shows the Windows Player camera preview on this material. "
                           "Start preview or tracking in Camera & room. "
                           "The screen does not activate the device.");
    } else {
        if (draft.source == Sequence) {
            drawSequence(draft);
        } else {
            auto& path = draft.source == Mp4 ? draft.video :
                         draft.source == Gif ? draft.gif : draft.sheet;
            Fields::textRow("path", "Project path", path,
                            draft.source == Mp4 ? "assets/clip.mp4" :
                            draft.source == Gif ? "assets/screen.gif" : "assets/sheet.png");
            if (ImGui::Button("Browse...", ImVec2(-1, 0))) {
                const auto file = pickPath(draft);
                if (!file.empty()) {
                    path = file;
                }
            }
            if (draft.source == Sheet) {
                Fields::intRow("columns", "Columns", &draft.columns, 1, 64);
                Fields::intRow("rows", "Rows", &draft.rows, 1, 64);
                ImGui::TextDisabled("%lld frames", 1LL * draft.columns * draft.rows);
            } else if (draft.source == Mp4) {
                ImGui::TextWrapped("Windows only. Uses video timestamps without audio. "
                                   "Try 320 x 180, 24 fps, up to 5 seconds.");
            } else {
                ImGui::TextWrapped("Playback uses the GIF frame delays.");
            }
        }
        Fields::checkboxRow("loop", "Loop", &draft.loop);
    }
    if (draft.source == Scope || draft.source == Sheet || draft.source == Sequence) {
        Fields::intRow("fps", "Refresh (FPS)", &draft.fps, 1, 60);
    }
    Fields::floatRow("intensity", "Intensity", &draft.intensity, 0.05f, 0.0f, 16.0f);
}

const char* describeError(const std::string& error) {
    if (error == "dynamic_texture_invalid_path" || error == "dynamic_texture_media_missing") {
        return "Choose a matching MP4, GIF or PNG file inside the saved project folder.";
    }
    if (error == "dynamic_texture_camera_unavailable") {
        return "Start preview or tracking in Windows Player > Camera & room.";
    }
    if (error == "dynamic_texture_media_unsupported") {
        return "Use Windows for MP4 playback or choose a PNG sequence.";
    }
    if (error == "dynamic_texture_invalid_paths") {
        return "Choose between 1 and 128 PNG frames.";
    }
    if (error == "dynamic_texture_invalid_frames") {
        return "Use up to 128 equal frames, each at most 1024 x 1024. Check the sprite grid.";
    }
    if (error == "dynamic_texture_media_decode") {
        return "Check the source file format and export the animation again.";
    }
    if (error == "dynamic_texture_media_budget") {
        return "Reduce frame size or count. Limits are 16 MiB per file, 64 MiB decoded per "
               "source and 128 MiB per scene.";
    }
    if (error == "dynamic_texture_duplicate_id") {
        return "Choose a unique screen ID. Another material uses this ID.";
    }
    if (error == "dynamic_texture_invalid_id" || error == "dynamic_texture_invalid_input") {
        return "Use 1-64 letters, digits, dots, hyphens or underscores in IDs and input names.";
    }
    if (error == "dynamic_texture_input_unavailable") {
        return "Set the selected scene variable to a number or choose a different input.";
    }
    if (error == "dynamic_texture_invalid_material") {
        return "Check that every screen targets an existing Principled BSDF material.";
    }
    if (error == "dynamic_texture_invalid_items") {
        return "Remove a screen before adding another. A scene supports up to 16 screens.";
    }
    return error.c_str();
}

void drawRuntime(const json& item) {
    json status;
    const auto result = rtapi::gameDynamicTexturesCommand("status", json::object(), status);
    if (!result.ok) {
        Fields::validationBanner(Fields::Severity::Error, result.error.c_str());
        return;
    }
    for (const auto& state : status.at("runtime")) {
        if (state.at("id") != item.at("id")) {
            continue;
        }
        const auto error = state.value("error", std::string());
        if (!error.empty()) {
            Fields::validationBanner(Fields::Severity::Warning, describeError(error));
        }
        if (sourceOf(item) == Scope) {
            ImGui::TextWrapped("Input %.6g   Frames %llu", state.value("input_value", 0.0),
                               state.value("frames", 0ull));
            ImGui::TextDisabled("Signal quality");
            ImGui::ProgressBar(state.value("quality", 0.0f), ImVec2(-1, 0));
        } else if (sourceOf(item) == CameraFeed) {
            ImGui::TextWrapped("640 x 360 px   Frames %llu", state.value("frames", 0ull));
        } else if (const int count = state.value("frame_count", 0); count > 0) {
            const int frame = state.value("frame_index", 0) + 1;
            ImGui::TextWrapped("%d x %d px   Frame %d / %d", state.value("width", 0),
                               state.value("height", 0), frame, count);
            ImGui::ProgressBar(static_cast<float>(frame) / count, ImVec2(-1, 0));
        }
        return;
    }
    ImGui::TextDisabled("Waiting for first update");
}

void drawContents(const std::string& material) {
    json authored;
    const auto result = rtapi::gameDynamicTexturesCommand("get_authored", json::object(), authored);
    if (!result.ok) {
        Fields::validationBanner(Fields::Severity::Error, result.error.c_str());
        return;
    }
    auto& items = authored.at("items");
    const auto selected = std::find_if(items.begin(), items.end(), [&](const json& row) {
        return row.at("material") == material;
    });
    const json current = selected != items.end() ? *selected : json(nullptr);
    static std::map<std::string, Draft> drafts;
    static std::string lastProject;
    const auto project = ProjectManager::getInstance().getCurrentFilePath();
    if (project != lastProject) {
        drafts.clear();
        lastProject = project;
    }
    if (!current.is_null()) {
        const int source = sourceOf(current);
        ImGui::TextWrapped("%s   %s", labels[source], current.at("id").get<std::string>().c_str());
        if (source == Scope) {
            ImGui::TextWrapped("Scene input   %s", current.at("input").get<std::string>().c_str());
        } else if (source == CameraFeed) {
            ImGui::TextWrapped("Windows Player preview (640 x 360)");
        } else if (source == Sequence) {
            ImGui::TextDisabled("%zu PNG frames", current.at("paths").size());
        } else {
            ImGui::TextWrapped("%s", current.at("path").get<std::string>().c_str());
        }
    }
    if (Game::playtestActive()) {
        if (!current.is_null()) {
            drawRuntime(current);
        }
        ImGui::TextWrapped("Stop Playtest to edit this screen.");
        return;
    }
    if (drafts.find(material) == drafts.end()) {
        const char* label = current.is_null() ? "Add screen" : "Edit screen";
        if (!ImGui::Button(label, ImVec2(-1, 0))) {
            return;
        }
        beginEdit(drafts[material], items, current);
    }
    Draft& draft = drafts.at(material);
    const bool stale = draft.original != current;
    if (stale) {
        ImGui::TextWrapped("This screen changed elsewhere. Cancel and reopen to edit it.");
    } else if (draft.remove) {
        ImGui::TextWrapped("Apply to remove the screen from this material.");
    } else {
        drawControls(draft);
        if (!current.is_null() && ImGui::Button("Remove screen", ImVec2(-1, 0))) {
            draft.remove = true;
            draft.error.clear();
        }
    }
    if (!draft.error.empty()) {
        Fields::validationBanner(Fields::Severity::Error, describeError(draft.error));
    }
    const bool incomplete = !draft.remove && (draft.id.empty() ||
        (draft.source == Scope && draft.input.empty()) ||
        (draft.source == Gif && draft.gif.empty()) ||
        (draft.source == Mp4 && draft.video.empty()) ||
        (draft.source == Sheet && draft.sheet.empty()) ||
        (draft.source == Sequence && draft.paths.empty()));
    if (incomplete && !stale) {
        ImGui::TextWrapped("Choose a source and fill in the screen ID and input to apply.");
    }
    ImGui::BeginDisabled(stale || incomplete);
    const bool apply = ImGui::Button("Apply");
    ImGui::EndDisabled();
    if (!Fields::isStackedLayout(ImGui::GetContentRegionAvail().x)) {
        ImGui::SameLine();
    }
    if (ImGui::Button("Cancel")) {
        drafts.erase(material);
        return;
    }
    if (!apply) {
        return;
    }

    // Reuse the latest document so edits on unrelated materials survive this apply.
    if (draft.remove) {
        items.erase(selected);
    } else {
        const auto row = screenSpec(draft, material);
        if (selected == items.end()) {
            items.push_back(row);
        } else {
            *selected = row;
        }
    }
    json output;
    const auto saved = rtapi::gameDynamicTexturesCommand("configure", {{"items", items}}, output);
    if (saved.ok) {
        drafts.erase(material);
    } else {
        draft.error = saved.error;
    }
}

} // namespace

void draw(const std::string& material) {
    if (!UIWidgets::BeginSection("Dynamic Texture (Emission)", Fields::tokens().accent, false)) {
        return;
    }
    ImGui::PushID("dynamic_texture");
    ImGui::PushID(material.c_str());
    drawContents(material);
    ImGui::PopID();
    ImGui::PopID();
    UIWidgets::EndSection();
}

} // namespace DynamicTextureUI
