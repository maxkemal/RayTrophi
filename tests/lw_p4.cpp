#include "Api/RtApiFauna.h"
#include "imgui.h"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstdarg>
using Json = nlohmann::json;
namespace AppRuntime {
void drawFaunaUI(int, double, const std::array<float, 3>&, Json&);
void drawFaunaUI(bool, double, const std::array<float, 3>&, Json&);
}
static int reads, writes;
static std::string text;
static bool edit, reject;
static Json settings = {{"enabled", true}, {"density", 1.0}, {"ring_m", 12.0},
                        {"max_individuals", 200}, {"seed", 12}, {"species", {{"bee", true}}}};
namespace rtapi {
Result faunaGet(Json& out) { ++reads; out = settings; return Result::success(); }
Result faunaSpecies(Json& out) {
    ++reads;
    out["species"].push_back({{"id","bee"}, {"name","Bee"}, {"enabled",true}});
    return Result::success();
}
Result faunaStatus(Json& out) { ++reads; out["individuals"] = 0; return Result::success(); }
Result faunaSample(const Json& request, Json& out) {
    ++reads;
    if (request.at("at")[1] != 4) return Result::fail("at");
    out["species"].push_back({{"id","bee"}, {"reason","wind"}, {"total",0.25},
        {"unknown_channels", {"temperature"}}, {"unknown_attractors", {"shore"}}});
    return Result::success();
}
Result faunaSet(const Json& patch, Json& out) {
    ++writes;
    if (reject) return Result::fail("density invalid");
    settings.update(patch);
    out = settings;
    return Result::success();
}
}
namespace Fauna {
static Json school = {{"enabled", false}, {"max_fish", 80}};
rtapi::Result fishGet(Json& out) {
    out = school;
    return rtapi::Result::success();
}
rtapi::Result fishSet(const Json& patch, Json& out) {
    school.update(patch);
    return fishGet(out);
}
rtapi::Result fishStatus(Json& out) {
    out = {{"total", 0}};
    return rtapi::Result::success();
}
static Json flock = {{"enabled", false}, {"max_birds", 120}};
rtapi::Result birdGet(Json& out) {
    out = flock;
    return rtapi::Result::success();
}
rtapi::Result birdSet(const Json& patch, Json& out) {
    flock.update(patch);
    return birdGet(out);
}
rtapi::Result birdStatus(Json& out) {
    out = {{"flying", 5}, {"perched", 2}};
    return rtapi::Result::success();
}
}
#ifndef LW_REAL_UI
namespace ImGui {
void Text(const char*, ...) {}
bool InputInt(const char*, int* value, int, int, ImGuiInputTextFlags) {
    if (edit) ++*value;
    return edit;
}
void SetNextItemWidth(float) {}
void TextUnformatted(const char*, const char*) {}
bool Checkbox(const char*, bool* v) { if (edit) *v = !*v; return edit; }
bool SliderFloat(const char*, float* f, float, float, const char*, ImGuiSliderFlags) {
    if (edit) ++*f;
    return edit;
}
bool SliderInt(const char*, int* i, int, int, const char*, ImGuiSliderFlags) {
    if (edit) ++*i;
    return edit;
}
bool InputScalar(const char*, ImGuiDataType, void* p, const void*, const void*, const char*,
                 ImGuiInputTextFlags) {
    if (edit) ++*static_cast<uint64_t*>(p);
    return edit;
}
bool Button(const char*, const ImVec2&) {
    return false;
}
void PushID(const char*) {}
void PopID() {}
bool InputTextWithHint(const char*, const char*, char*, size_t, ImGuiInputTextFlags,
                       ImGuiInputTextCallback, void*) {
    return false;
}
bool CollapsingHeader(const char*, ImGuiTreeNodeFlags) {
    return true;
}
void SeparatorText(const char* label) { text += label; }
void TextWrapped(const char* fmt, ...) {
    char line[256];
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(line, sizeof(line), fmt, args);
    va_end(args);
    text += line;
}
}
#endif
void check(bool ok, const char* label) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", label);
    if (!ok) std::exit(1);
}
#ifndef LW_REAL_UI
int main() {
    Json replies;
    auto draw = [&](bool open, double t) { AppRuntime::drawFaunaUI(open, t, {3,4,5}, replies); };
    draw(false, 0);
    check(reads == 0 && writes == 0 && replies.is_null(), "P4.2 closed");
    for (int i = 0; i < 120; ++i) draw(true, i / 120.);
    check(reads == 4 && !writes, "P4.2 four reads total");
    check(text.find("Why is a species absent?") != text.npos && text.find("wind") != text.npos &&
          text.find("Unknown channel: temperature") != text.npos &&
          text.find("Unknown attractor: shore") != text.npos, "P4.1 sample unknown");
    edit = true;
    draw(true, .999);
    check(!Fauna::school["enabled"].get<bool>() && !Fauna::flock["enabled"].get<bool>(),
          "P4 hidden pages do not write");
    AppRuntime::drawFaunaUI(4, .999, {3, 4, 5}, replies);
    AppRuntime::drawFaunaUI(3, .999, {3, 4, 5}, replies);
    check(Fauna::school["enabled"] == true && Fauna::school["max_fish"] == 81, "P4 fish");
    check(Fauna::flock["enabled"] == true && Fauna::flock["max_birds"] == 121, "P4 birds");
    check(writes == 1 && settings["density"] == 2 && settings["ring_m"] == 13 &&
          settings["max_individuals"] == 201 && settings["enabled"] == false &&
          settings["seed"] == 13 && settings["species"]["bee"] == false, "P4.1 service edits");
    reject = true;
    draw(true, 1);
    check(text.find("density invalid") != text.npos && replies["settings"] == settings,
          "P4.1 rejected edit");
    edit = false;
    settings["density"] = "bad";
    draw(true, 1.25);
    draw(true, 1.5);
    draw(true, 1.75);
    draw(true, 2);
    check(text.find("density is unavailable") != text.npos, "P4.1 malformed response");
}

#else
int main() {
    for (float scale : {1.f, 1.5f}) {
        for (float width : {240.f, 640.f}) {
            ImGui::CreateContext();
            auto& io = ImGui::GetIO();
            io.IniFilename = nullptr;
            io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
            io.DisplaySize = ImVec2(800, 1000);
            io.DeltaTime = 1.f / 60;
            ImGui::GetStyle().FontScaleMain = scale;
            unsigned char* pixels;
            int w, h;
            io.Fonts->GetTexDataAsRGBA32(&pixels, &w, &h);
            Json replies;
            auto frame = [&](int n) {
                ImGui::NewFrame();
                ImGui::SetNextWindowPos({0,0});
                ImGui::SetNextWindowSize({width, 900});
                ImGui::Begin("Test", nullptr, ImGuiWindowFlags_NoTitleBar);
                AppRuntime::drawFaunaUI(true, n / 60., {3,4,5}, replies);
                const bool fits = ImGui::GetScrollMaxX() == 0;
                ImGui::End();
                ImGui::Render();
                if (!fits || ImGui::GetDrawData()->TotalVtxCount == 0) std::exit(2);
            };
            for (int n = 0; n < 60; ++n) frame(n);
            const int before = writes;
            io.AddMousePosEvent(15, 15);
            io.AddMouseButtonEvent(0, true);
            frame(60);
            io.AddMouseButtonEvent(0, false);
            frame(61);
            check(writes == before + 1, "P4 pointer");
            io.AddKeyEvent(ImGuiKey_DownArrow, true);
            frame(62);
            io.AddKeyEvent(ImGuiKey_DownArrow, false);
            frame(63);
            io.AddKeyEvent(ImGuiKey_Space, true);
            frame(64);
            io.AddKeyEvent(ImGuiKey_Space, false);
            frame(65);
            const float prior = settings["density"].get<float>();
            io.AddKeyEvent(ImGuiKey_RightArrow, true);
            frame(66);
            io.AddKeyEvent(ImGuiKey_RightArrow, false);
            frame(67);
            check(writes > before + 1 && settings["density"] > prior, "P4 keyboard");
            std::printf("PASS P4 width %.0f scale %.1f\n", width, scale);
            ImGui::DestroyContext();
        }
    }
}
#endif
