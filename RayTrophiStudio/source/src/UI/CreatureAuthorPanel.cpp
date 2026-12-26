#include "CreatureAuthorPanel.h"
#include "Api/RtApiFauna.h"
#include "Api/RtApiFaunaAuthor.h"
#include "../Fauna/Authoring/AuthorPreview.h"
#include "../Fauna/Authoring/RecipeBake.h"
#include "imgui.h"
#include <chrono>
#include <cstdio>
#include <future>

namespace LivingWorldUI {
namespace {
using namespace Fauna::Authoring;
using Json = nlohmann::json;

struct Built {
    std::shared_ptr<const Draft> draft;
    std::string error;
};

struct Editor {
    unsigned generation = 0;
    int family = 0, preset = 0, mix = 0, clip = 0, frame = 0, level = 1;
    float amount = 0, yaw = 1.1f;
    uint64_t seed = 1;
    char id[96]{}, path[512]{};
    Json changes = Json::object();
    std::vector<std::string> locked;
    Json species;
    std::string base, notice, undoId, undoGroup;
    std::shared_ptr<const Draft> draft;
    std::future<Built> pending;
    Json submitted, desired, settled;
    bool submittedQuick = false;
    std::vector<Json> undo, redo;
    std::string region;
    int variant = -1;
    std::array<std::vector<PreviewFace>, 6> thumbnails;
    Json variantRecipe;
    std::future<Built> variantJob;
    uint64_t variantSeed = 0;
    bool showVariants = false;
    std::vector<PreviewFace> faces;
    int shownClip = -1, shownFrame = -1, shownLevel = -1;
    float shownYaw = 0;
    bool playing = false;
    // F4 4-stage workspace state (Shape / Surface / Motion / Behavior).
    int stage = 0;
    float playSpeed = 1.f;
    float slopeDeg = 0.f;
    bool showSkeleton = false;
    bool showMeasurements = false;
    std::vector<PreviewBone> bones;
    PreviewMetrics metrics;
    // F4 S1/S2 editable sculpt & paint bridge state (calls rtapi::faunaAuthor* directly).
    std::string editableObject;
    Json capturedEdits;
    float capturedErrorMm = -1.f;
    std::string editNotice;
    // F6 Behavior Lab state (calls rtapi::faunaBehaviorProbe directly).
    int probeSpecies = 0;
    int probeSteps = 30;
    uint64_t probeSeed = 17;
    int probeStimKind = 0; // 0=threat, 1=sound, 2=food
    float probeStimPos[3]{6.f, 0.f, 0.f};
    float probeStimIntensity = 1.f;
    float probeStimStart = 0.f;
    float probeStimDuration = 0.5f;
    bool probeUseWall = false;
    float probeWallLo[3]{2.f, -1.f, -3.f};
    float probeWallHi[3]{3.f, 2.f, 3.f};
    Json probeResult;
    std::string probeError;

    void reset() {
        preset = mix = 0;
        changes = Json::object();
        locked.clear();
        amount = 0;
        seed = 1;
        draft.reset();
        desired = nullptr;
        submitted = nullptr;
        settled = nullptr;
        region.clear();
        undo.clear();
        redo.clear();
        showVariants = false;
        base.clear();
        notice.clear();
        editableObject.clear();
        capturedEdits = nullptr;
        capturedErrorMm = -1.f;
        editNotice.clear();
        const auto plan = families()[family]->plan();
        const char *prefix = plan == BodyPlan::Arthropod ? "insect"
                             : plan == BodyPlan::Bird    ? "bird"
                             : plan == BodyPlan::Fish    ? "fish"
                                                         : "animal";
        std::snprintf(id, sizeof(id), "%s.custom", prefix);
    }
};

bool select(const char *label, const std::vector<std::string> &names, int &index) {
    if (names.empty()) {
        return false;
    }
    bool changed = false;
    ImGui::TextUnformatted(label);
    ImGui::SetNextItemWidth(-1);
    ImGui::PushID(label);
    if (ImGui::BeginCombo("##value", names[index].c_str())) {
        for (int i = 0; i < int(names.size()); ++i) {
            if (ImGui::Selectable(names[i].c_str(), i == index)) {
                index = i;
                changed = true;
            }
        }
        ImGui::EndCombo();
    }
    ImGui::PopID();
    return changed;
}

bool field(const Parameter &p, Json &value) {
    using Type = Parameter::Type;
    ImGui::TextWrapped("%s %s", p.label.c_str(), p.unit.c_str());
    ImGui::SetNextItemWidth(-1);
    if (p.type == Type::Number) {
        double v = value.get<double>();
        if (ImGui::SliderScalar("##value", ImGuiDataType_Double, &v, &p.low, &p.high, "%.5f")) {
            value = v;
            return true;
        }
    } else if (p.type == Type::Integer) {
        int v = value.get<int>();
        if (ImGui::SliderInt("##value", &v, int(p.low), int(p.high))) {
            value = v;
            return true;
        }
    } else if (p.type == Type::Colour) {
        auto v = value.get<std::array<float, 3>>();
        if (ImGui::ColorEdit3("##value", v.data(), ImGuiColorEditFlags_NoInputs)) {
            value = v;
            return true;
        }
    } else if (p.type == Type::Toggle) {
        bool v = value.get<bool>();
        if (ImGui::Checkbox("##value", &v)) {
            value = v;
            return true;
        }
    } else if (ImGui::BeginCombo("##value", value.get_ref<const std::string &>().c_str())) {
        bool changed = false;
        for (const auto &name : p.choices) {
            if (ImGui::Selectable(name.c_str(), value == name)) {
                value = name;
                changed = true;
            }
        }
        ImGui::EndCombo();
        return changed;
    }
    return false;
}

void drawFaces(const std::vector<PreviewFace> &faces, ImVec2 origin, float w, float h,
               Editor *editor) {
    auto low = faces[0].a, high = low;
    for (const auto &f : faces) {
        for (auto v : {f.a, f.b, f.c}) {
            low.x = (std::min)(low.x, v.x);
            low.y = (std::min)(low.y, v.y);
            high.x = (std::max)(high.x, v.x);
            high.y = (std::max)(high.y, v.y);
        }
    }
    const float zoom = .9f * (std::min)(w / (std::max)(.00001f, high.x - low.x),
                                        h / (std::max)(.00001f, high.y - low.y));
    auto project = [&](Kit::Point p) {
        return ImVec2(origin.x + w * .5f + (p.x - (low.x + high.x) * .5f) * zoom,
                      origin.y + h * .5f - (p.y - (low.y + high.y) * .5f) * zoom);
    };
    auto *dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(origin, {origin.x + w, origin.y + h}, IM_COL32(29, 37, 45, 255), 5);
    const auto flags = dl->Flags;
    dl->Flags &= ~ImDrawListFlags_AntiAliasedFill;
    const bool picking = editor && ImGui::IsItemHovered() && ImGui::IsMouseReleased(0) &&
                         ImGui::GetIO().MouseDragMaxDistanceSqr[0] < 16.f;
    for (const auto &f : faces) {
        const auto &c = f.colour;
        if (picking) {
            const auto cursor = ImGui::GetMousePos();
            auto side = [&](ImVec2 a, ImVec2 b) {
                return (b.x - a.x) * (cursor.y - a.y) - (b.y - a.y) * (cursor.x - a.x);
            };
            const auto a = project(f.a), b = project(f.b), c2 = project(f.c);
            const float ab = side(a, b), bc = side(b, c2), ca = side(c2, a);
            if ((ab > 0 && bc > 0 && ca > 0) || (ab < 0 && bc < 0 && ca < 0)) {
                const auto &role = editor->draft->source.joints[f.joint].role;
                editor->region = role.find("leg") != std::string::npos    ? "Legs"
                                 : role.find("wing") != std::string::npos ? "Wings"
                                 : role.find("head") != std::string::npos ||
                                         role.find("ear") != std::string::npos || role == "neck"
                                     ? "Head"
                                 : role.starts_with("tail") ? "Coat"
                                                            : "Body";
                const auto list = families()[editor->family]->parameters();
                if (std::none_of(list.begin(), list.end(),
                                 [&](const auto &p) { return p.group == editor->region; })) {
                    editor->region = "Body";
                }
            }
        }
        dl->AddTriangleFilled(project(f.a), project(f.b), project(f.c),
                              ImGui::ColorConvertFloat4ToU32({c[0], c[1], c[2], 1.f}));
    }
    dl->Flags = flags;
    if (editor) {
        // Ground / slope reference line under the creature's feet.
        const float slopeRad = editor->slopeDeg * 3.14159265f / 180.f;
        const float footY = project({(low.x + high.x) * .5f, low.y, 0.f}).y;
        const float halfW = w * .44f;
        const float dy = std::tan(slopeRad) * halfW;
        const float cx = origin.x + w * .5f;
        dl->AddLine(ImVec2(cx - halfW, footY + dy), ImVec2(cx + halfW, footY - dy),
                    IM_COL32(130, 175, 140, 180), 1.5f);
        if (editor->showSkeleton && !editor->bones.empty()) {
            for (const auto &b : editor->bones) {
                const ImVec2 p0 = project(b.parent);
                const ImVec2 p1 = project(b.child);
                dl->AddLine(p0, p1, IM_COL32(255, 214, 102, 230), 2.f);
                dl->AddCircleFilled(p1, 2.8f, IM_COL32(255, 128, 72, 245));
            }
        }
        if (editor->showMeasurements && editor->metrics.heightM > 0.f) {
            const float xBar = origin.x + 12.f;
            const float yTop = project({0.f, high.y, 0.f}).y;
            const float yBot = project({0.f, low.y, 0.f}).y;
            dl->AddLine(ImVec2(xBar, yTop), ImVec2(xBar, yBot), IM_COL32(120, 215, 255, 220), 1.5f);
            dl->AddLine(ImVec2(xBar - 4.f, yTop), ImVec2(xBar + 4.f, yTop),
                        IM_COL32(120, 215, 255, 220), 1.5f);
            dl->AddLine(ImVec2(xBar - 4.f, yBot), ImVec2(xBar + 4.f, yBot),
                        IM_COL32(120, 215, 255, 220), 1.5f);
            char buf[96];
            std::snprintf(buf, sizeof(buf), "H %.2f m  L %.2f m  W %.2f m",
                          editor->metrics.heightM, editor->metrics.lengthM,
                          editor->metrics.widthM);
            dl->AddText(ImVec2(origin.x + 10.f, origin.y + 8.f),
                        IM_COL32(215, 240, 255, 245), buf);
        }
    }
}

std::future<Built> generate(Json recipe, bool quick) {
    return std::async(std::launch::async, [recipe = std::move(recipe), quick] {
        Built b;
        auto result = buildDraft(recipe, b.draft, quick);
        b.error = result.error;
        return b;
    });
}

bool ready(std::future<Built> &job) {
    return job.valid() && job.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
}

void variants(Editor &e, const Json &json) {
    ImGui::Checkbox("Six seed variations", &e.showVariants);
    if (!e.showVariants) {
        return;
    }
    if (e.variantRecipe != json && !e.variantJob.valid()) {
        e.variantRecipe = json;
        e.variantSeed = e.seed;
        e.variant = 0;
        for (auto &thumb : e.thumbnails) {
            thumb.clear();
        }
    }
    if (ready(e.variantJob)) {
        auto result = e.variantJob.get();
        if (result.draft && e.variant >= 0 && e.variant < 6) {
            previewFrame(*result.draft, 2, "idle", 0, 1.15f, e.thumbnails[e.variant]);
        } else if (!result.error.empty()) {
            e.notice = result.error;
        }
        ++e.variant;
    }
    if (!e.variantJob.valid() && e.variant >= 0 && e.variant < 6 && e.variantRecipe == json &&
        !e.pending.valid()) {
        auto recipe = json;
        recipe["seed"] = e.variantSeed + e.variant;
        e.variantJob = generate(recipe, true);
    }
    if (ImGui::BeginTable("variations", 3)) {
        for (int i = 0; i < 6; ++i) {
            ImGui::TableNextColumn();
            ImGui::PushID(i);
            const auto origin = ImGui::GetCursorScreenPos();
            const float w = (std::max)(1.f, ImGui::GetContentRegionAvail().x);
            if (ImGui::Button("##seed", {w, w * .8f}) && !e.thumbnails[i].empty()) {
                e.seed = e.variantSeed + i;
                e.showVariants = false;
            }
            if (!e.thumbnails[i].empty()) {
                drawFaces(e.thumbnails[i], origin, w, w * .8f, nullptr);
            }
            ImGui::Text("%llu", static_cast<unsigned long long>(e.variantSeed + i));
            ImGui::PopID();
        }
        ImGui::EndTable();
    }
}

void restoreRecipe(Editor &e, const Json &json, const std::vector<std::string> &presets) {
    std::snprintf(e.id, sizeof(e.id), "%s", json.at("id").get_ref<const std::string &>().c_str());
    e.seed = json.at("seed").get<uint64_t>();
    e.changes = json.at("params");
    e.locked.clear();
    if (json.contains("locked") && json.at("locked").is_array()) {
        for (const auto &entry : json.at("locked")) {
            if (entry.is_string()) {
                e.locked.push_back(entry.get<std::string>());
            }
        }
    }
    e.amount = 0;
    for (int i = 0; i < int(presets.size()); ++i) {
        if (json.at("preset") == presets[i]) {
            e.preset = i;
        }
        if (json.at("mix").contains(presets[i])) {
            e.mix = i;
            e.amount = json.at("mix").at(presets[i]).get<float>();
        }
    }
    e.settled = json;
}

void preview(Editor &e) {
    const auto &s = e.draft->source;
    std::vector<std::string> clips;
    for (const auto &c : s.clips) {
        clips.emplace_back(Fauna::clipNames[size_t(c.clip)]);
    }
    if (e.clip < 0 || e.clip >= int(s.clips.size())) {
        e.clip = 0;
    }
    const auto &track = s.clips[e.clip];
    if (e.playing && track.seconds > 0.f && track.frames > 0) {
        const double scaled = ImGui::GetTime() * double(e.playSpeed);
        e.frame = int(std::fmod(scaled, track.seconds) * track.frames / track.seconds);
    }
    ImGui::Checkbox("Skeleton", &e.showSkeleton);
    ImGui::SameLine();
    ImGui::Checkbox("Measures", &e.showMeasurements);
    ImGui::SetNextItemWidth(-1);
    ImGui::SliderAngle("##yaw", &e.yaw, -180, 180, "View %.0f deg");
    const auto origin = ImGui::GetCursorScreenPos();
    const float w = (std::max)(1.f, ImGui::GetContentRegionAvail().x);
    const float h = (std::min)(w * .8f, ImGui::GetFontSize() * 19);
    ImGui::InvisibleButton("Drag to orbit", {w, h});
    if (ImGui::IsItemActive()) {
        e.yaw = std::remainder(e.yaw + ImGui::GetIO().MouseDelta.x * .012f, 6.2831853f);
    }
    if (e.clip != e.shownClip || e.frame != e.shownFrame || e.level != e.shownLevel ||
        e.yaw != e.shownYaw) {
        const auto result = previewFrame(*e.draft, e.level, clips[e.clip], e.frame, e.yaw, e.faces);
        if (!result) {
            e.notice = result.error;
            return;
        }
        previewOverlay(*e.draft, clips[e.clip], e.frame, e.yaw, e.bones, e.metrics);
        e.shownClip = e.clip;
        e.shownFrame = e.frame;
        e.shownLevel = e.level;
        e.shownYaw = e.yaw;
    }
    if (e.faces.empty()) {
        return;
    }
    drawFaces(e.faces, origin, w, h, &e);
    ImGui::TextWrapped("%u triangles / %u joints", unsigned(s.levels[e.level].indices.size() / 3),
                       unsigned(s.joints.size()));
    if (e.metrics.footSlipMm >= 0.f) {
        const ImVec4 col = e.metrics.footSlipMm <= 5.f ? ImVec4(.45f, .9f, .55f, 1.f)
                                                       : ImVec4(.95f, .45f, .35f, 1.f);
        ImGui::TextColored(col, "Foot slip: %.2f mm %s", e.metrics.footSlipMm,
                           e.metrics.footSlipMm <= 5.f ? "(<= 5 mm OK)" : "(> 5 mm)");
    }
}

void drawMotionStage(Editor &e) {
    if (!e.draft) {
        ImGui::TextDisabled("Building preview...");
        return;
    }
    const auto &s = e.draft->source;
    std::vector<std::string> clips;
    for (const auto &c : s.clips) {
        clips.emplace_back(Fauna::clipNames[size_t(c.clip)]);
    }
    if (select("Clip", clips, e.clip)) {
        e.frame = 0;
    }
    const auto &track = s.clips[e.clip];
    select("Detail", {"Near", "Medium", "Far"}, e.level);
    ImGui::Checkbox("Play", &e.playing);
    ImGui::SetNextItemWidth(-1);
    ImGui::SliderFloat("Speed", &e.playSpeed, .25f, 2.f, "%.2fx");
    ImGui::SetNextItemWidth(-1);
    if (ImGui::SliderInt("##frame", &e.frame, 0, int(track.frames) - 1, "Frame %d")) {
        e.playing = false;
    }
    ImGui::SetNextItemWidth(-1);
    ImGui::SliderFloat("Ground slope", &e.slopeDeg, 0.f, 15.f, "%.0f deg");
    ImGui::SeparatorText("Gait & metrics");
    ImGui::TextWrapped("Duration: %.2f s   Stride: %.2f m", track.seconds, track.strideM);
    if (e.metrics.footSlipMm >= 0.f) {
        const ImVec4 col = e.metrics.footSlipMm <= 5.f ? ImVec4(.45f, .9f, .55f, 1.f)
                                                       : ImVec4(.95f, .45f, .35f, 1.f);
        ImGui::TextColored(col, "Foot slip: %.2f mm", e.metrics.footSlipMm);
    } else {
        ImGui::TextDisabled("Foot slip: n/a for this plan");
    }
}

void drawBehaviorProbe(Editor &e, bool standalone) {
    if (!standalone && !ImGui::CollapsingHeader("Behavior probe (F6)")) {
        return;
    }
    std::vector<std::string> animals;
    if (e.species.contains("groups") && e.species["groups"].contains("animals")) {
        for (const auto &row : e.species["groups"]["animals"]) {
            if (row.contains("id") && row["id"].is_string()) {
                animals.push_back(row["id"].get<std::string>());
            }
        }
    }
    if (animals.empty()) {
        ImGui::TextDisabled("No animal species loaded.");
        return;
    }
    if (e.probeSpecies < 0 || e.probeSpecies >= int(animals.size())) {
        e.probeSpecies = 0;
    }
    select("Species", animals, e.probeSpecies);
    ImGui::SetNextItemWidth(-1);
    ImGui::InputScalar("Probe seed", ImGuiDataType_U64, &e.probeSeed);
    ImGui::SetNextItemWidth(-1);
    ImGui::SliderInt("Steps (0.1 s)", &e.probeSteps, 1, 120);

    static constexpr const char *stimKinds[] = {"threat", "sound", "food"};
    ImGui::SetNextItemWidth(-1);
    ImGui::Combo("Stimulus", &e.probeStimKind, stimKinds, int(std::size(stimKinds)));
    ImGui::SetNextItemWidth(-1);
    ImGui::InputFloat3("At (m)", e.probeStimPos, "%.1f");
    ImGui::SetNextItemWidth(-1);
    ImGui::SliderFloat("Intensity", &e.probeStimIntensity, 0.f, 1.f, "%.2f");
    ImGui::SetNextItemWidth(-1);
    ImGui::SliderFloat("Start (s)", &e.probeStimStart, 0.f, 10.f, "%.1f");
    ImGui::SetNextItemWidth(-1);
    ImGui::SliderFloat("Duration (s)", &e.probeStimDuration, 0.1f, 10.f, "%.1f");

    ImGui::Checkbox("Line-of-sight wall obstacle", &e.probeUseWall);
    if (e.probeUseWall) {
        ImGui::SetNextItemWidth(-1);
        ImGui::InputFloat3("Wall min", e.probeWallLo, "%.1f");
        ImGui::SetNextItemWidth(-1);
        ImGui::InputFloat3("Wall max", e.probeWallHi, "%.1f");
    }

    if (ImGui::Button("Run behavior probe", {-1, 0})) {
        Json req = {
            {"species", animals[e.probeSpecies]},
            {"seed", e.probeSeed},
            {"steps", e.probeSteps},
            {"stimuli",
             Json::array({{{"kind", stimKinds[e.probeStimKind]},
                           {"at", {e.probeStimPos[0], e.probeStimPos[1], e.probeStimPos[2]}},
                           {"intensity", e.probeStimIntensity},
                           {"start_s", e.probeStimStart},
                           {"duration_s", e.probeStimDuration}}})},
            {"obstacles", Json::array()}};
        if (e.probeUseWall) {
            req["obstacles"].push_back(
                {{e.probeWallLo[0], e.probeWallLo[1], e.probeWallLo[2]},
                 {e.probeWallHi[0], e.probeWallHi[1], e.probeWallHi[2]}});
        }
        Json out;
        if (auto r = rtapi::faunaBehaviorProbe(req, out); r) {
            e.probeResult = std::move(out);
            e.probeError.clear();
        } else {
            e.probeError = r.error;
        }
    }
    if (!e.probeError.empty()) {
        ImGui::TextWrapped("%s", e.probeError.c_str());
    }
    if (e.probeResult.is_object() && e.probeResult.contains("action")) {
        ImGui::TextWrapped("Action: %s   Reason: %s",
                           e.probeResult.value("action", "").c_str(),
                           e.probeResult.value("reason", "").c_str());
        ImGui::TextWrapped("Stimulus: %s   Blocked LOS: %s   Memory: %.2f s",
                           e.probeResult.value("stimulus", "none").c_str(),
                           e.probeResult.value("blocked_by_los", false) ? "Yes" : "No",
                           e.probeResult.value("memory_age_s", -1.0));
        if (e.probeResult.contains("trace") && e.probeResult["trace"].is_array() &&
            !e.probeResult["trace"].empty()) {
            const auto &first = e.probeResult["trace"].front();
            ImGui::TextWrapped("Step 0: %s (%s, LOS blocked=%s)",
                               first.value("action", "").c_str(),
                               first.value("reason", "").c_str(),
                               first.value("blocked_by_los", false) ? "Yes" : "No");
        }
    }
}
} // namespace

void drawCreatureAuthor(unsigned generation) {
    static Editor e;
    if (families().empty()) {
        ImGui::TextWrapped("No creature family linked.");
        return;
    }
    if (ready(e.pending)) {
        auto built = e.pending.get();
        if (e.submitted == e.desired && e.submitted.is_object()) {
            e.draft = std::move(built.draft);
            e.notice = built.error;
            e.clip = e.frame = 0;
            e.shownClip = -1;
        }
    }
    if (e.generation != generation && (e.pending.valid() || e.variantJob.valid())) {
        if (ready(e.variantJob)) {
            e.variantJob.get();
        }
        return;
    }
    if (e.generation != generation || !e.id[0] && !e.species.is_object()) {
        e = Editor{};
        e.generation = generation;
        e.reset();
        auto result = rtapi::faunaSpecies(e.species);
        if (!result) {
            e.notice = result.error;
        }
    }
    std::vector<std::string> plans;
    for (const auto *f : families()) {
        plans.emplace_back(planNames[size_t(f->plan())]);
    }
    if (select("Family", plans, e.family)) {
        e.reset();
    }
    const auto &family = *families()[e.family];
    const auto presets = family.presets();
    if (presets.empty()) {
        ImGui::TextWrapped("This family has no presets.");
        return;
    }
    static constexpr const char *stageNames[] = {"Shape", "Surface", "Motion", "Behavior"};
    const float availW = ImGui::GetContentRegionAvail().x;
    const float em = ImGui::GetFontSize();
    const bool threeCol = availW > 46 * em;
    const bool split = !threeCol && availW > 30 * em;
    if (!threeCol) {
        ImGui::SetNextItemWidth(-1);
        ImGui::Combo("Stage", &e.stage, stageNames, int(std::size(stageNames)));
    }
    bool inTable = false;
    if (threeCol && ImGui::BeginTable("AuthorWorkspace3", 3, ImGuiTableFlags_SizingStretchProp)) {
        inTable = true;
        ImGui::TableSetupColumn("Stages", ImGuiTableColumnFlags_WidthFixed, 9.5f * em);
        ImGui::TableSetupColumn("Preview", ImGuiTableColumnFlags_WidthStretch, 1.35f);
        ImGui::TableSetupColumn("Inspector", ImGuiTableColumnFlags_WidthStretch, 1.f);
        ImGui::TableNextColumn();
        for (int sIdx = 0; sIdx < int(std::size(stageNames)); ++sIdx) {
            if (ImGui::Selectable(stageNames[sIdx], e.stage == sIdx)) {
                e.stage = sIdx;
            }
        }
        ImGui::TableNextColumn();
    } else if (split && ImGui::BeginTable("AuthorColumns", 2, ImGuiTableFlags_SizingStretchProp)) {
        inTable = true;
        ImGui::TableSetupColumn("Preview", ImGuiTableColumnFlags_WidthStretch, 1.25f);
        ImGui::TableSetupColumn("Inspector", ImGuiTableColumnFlags_WidthStretch, 1.f);
        ImGui::TableNextColumn();
    }
    if (e.draft) {
        preview(e);
    }
    if (inTable) {
        ImGui::TableNextColumn();
    }
    if (ImGui::Button("Undo") && !e.undo.empty()) {
        e.redo.push_back(e.settled);
        restoreRecipe(e, e.undo.back(), presets);
        e.undo.pop_back();
    }
    ImGui::SameLine();
    if (ImGui::Button("Redo") && !e.redo.empty()) {
        e.undo.push_back(e.settled);
        restoreRecipe(e, e.redo.back(), presets);
        e.redo.pop_back();
    }
    Recipe recipe;
    recipe.id = e.id;
    recipe.plan = family.plan();
    recipe.seed = e.seed;
    recipe.preset = presets[e.preset];
    if (e.amount > 0) {
        recipe.mix[presets[e.mix]] = e.amount;
    }
    if (e.stage == 0) {
        const int previousPreset = e.preset;
        if (select("Preset", presets, e.preset)) {
            Recipe current = recipe;
            current.preset = presets[previousPreset];
            current.params = e.changes;
            current.locked = e.locked;
            std::string reason;
            if (switchRecipePreset(family, current, presets[e.preset], reason)) {
                e.changes = std::move(current.params);
                e.amount = 0;
                recipe.preset = presets[e.preset];
                recipe.mix = Json::object();
            } else {
                e.notice = reason;
                e.preset = previousPreset;
            }
        }
        ImGui::TextUnformatted("New species ID");
        ImGui::SetNextItemWidth(-1);
        ImGui::InputText("##id", e.id, sizeof(e.id));
        recipe.id = e.id;
        ImGui::TextUnformatted("Seed");
        ImGui::SetNextItemWidth(-1);
        ImGui::InputScalar("##seed", ImGuiDataType_U64, &e.seed);
        recipe.seed = e.seed;
        if (ImGui::CollapsingHeader("Mix presets")) {
            select("Blend with", presets, e.mix);
            ImGui::SetNextItemWidth(-1);
            ImGui::SliderFloat("##amount", &e.amount, 0, 1, "Weight %.2f");
            recipe.mix = Json::object();
            if (e.amount > 0) {
                recipe.mix[presets[e.mix]] = e.amount;
            }
        }
        if (!e.region.empty()) {
            ImGui::TextWrapped("Region: %s", e.region.c_str());
            if (ImGui::SmallButton("All parameters")) {
                e.region.clear();
            }
            ImGui::SetNextItemOpen(true);
        }
    }
    if (e.stage == 0 || e.stage == 1) {
        const bool surfaceOnly = (e.stage == 1);
        const bool openParams = surfaceOnly || ImGui::CollapsingHeader("Parameters", ImGuiTreeNodeFlags_DefaultOpen);
        if (openParams) {
            ImGui::TextWrapped("Ctrl-click a slider to type a precise value.");
            auto values = family.presetParams(recipe.preset);
            Recipe mixed = recipe;
            std::string reason;
            if (resolveMix(family, mixed, reason)) {
                values.update(mixed.params);
            }
            std::vector<std::string> groups;
            const auto fields = family.parameters();
            for (const auto &p : fields) {
                if (surfaceOnly && p.group != "Coat") {
                    continue;
                }
                if (!surfaceOnly && p.group == "Coat" && e.region.empty()) {
                    continue;
                }
                if (std::find(groups.begin(), groups.end(), p.group) == groups.end()) {
                    groups.push_back(p.group);
                }
            }
            if (groups.empty() && surfaceOnly) {
                ImGui::TextDisabled("This family has no Coat parameters.");
            }
            for (const auto &group : groups) {
                if (!surfaceOnly && !e.region.empty() && e.region != group) {
                    continue;
                }
                if (surfaceOnly || !e.region.empty()) {
                    ImGui::SetNextItemOpen(true);
                }
                if (!ImGui::TreeNode(group.c_str())) {
                    continue;
                }
                for (const auto &p : fields) {
                    if (p.group != group) {
                        continue;
                    }
                    ImGui::PushID(p.id.c_str());
                    Json value = e.changes.value(p.id, values.value(p.id, p.fallback));
                    if (field(p, value)) {
                        e.changes[p.id] = value;
                    }
                    auto lockIt = std::find(e.locked.begin(), e.locked.end(), p.id);
                    const bool isLocked = lockIt != e.locked.end();
                    if (ImGui::SmallButton(isLocked ? "Unlock" : "Lock")) {
                        if (isLocked) {
                            e.locked.erase(lockIt);
                        } else {
                            e.locked.push_back(p.id);
                            std::sort(e.locked.begin(), e.locked.end());
                            e.changes[p.id] = value;
                        }
                    }
                    if (e.changes.contains(p.id)) {
                        ImGui::SameLine();
                        if (ImGui::SmallButton("Reset field")) {
                            e.changes.erase(p.id);
                        }
                    }
                    ImGui::PopID();
                }
                ImGui::TreePop();
            }
        }
    } else if (e.stage == 2) {
        drawMotionStage(e);
    } else if (e.stage == 3) {
        drawBehaviorProbe(e, true);
    }
    recipe.params = e.changes;
    recipe.locked = e.locked;
    auto json = recipeJson(recipe);
    if (e.stage == 1 && e.draft && !e.draft->quick && recipeJson(e.draft->recipe) == json) {
        ImGui::SeparatorText("Sculpt & paint bridge (S1/S2)");
        Json out;
        if (ImGui::Button("Add editable mesh", {-1, 0})) {
            const auto r = rtapi::faunaAuthorAddEditable({{"recipe", json}}, out);
            if (r) {
                e.editableObject = out.value("object", std::string());
                e.editNotice = "Editable mesh: " + e.editableObject;
            } else {
                e.editNotice = r.error;
            }
        }
        if (!e.editableObject.empty()) {
            ImGui::TextWrapped("Linked mesh: %s", e.editableObject.c_str());
            if (ImGui::Button("Capture sculpt & paint edits", {-1, 0})) {
                const auto r = rtapi::faunaAuthorCaptureEdits({{"object", e.editableObject}}, out);
                if (r) {
                    e.capturedEdits = out.value("edits", Json(nullptr));
                    e.capturedErrorMm = out.value("max_error_mm", -1.f);
                    const size_t warns = out.contains("warnings") && out["warnings"].is_array()
                                             ? out["warnings"].size()
                                             : 0;
                    e.editNotice = "Captured edits (max error " +
                                   std::to_string(e.capturedErrorMm) + " mm, " +
                                   std::to_string(warns) + " warnings).";
                } else {
                    e.editNotice = r.error;
                }
            }
        }
        if (e.capturedEdits.is_object()) {
            if (ImGui::Button("Apply edits to new mesh", {-1, 0})) {
                const auto r = rtapi::faunaAuthorApplyEdits(
                    {{"recipe", json}, {"edits", e.capturedEdits}}, out);
                if (r) {
                    e.editableObject = out.value("object", e.editableObject);
                    const size_t warns = out.contains("warnings") && out["warnings"].is_array()
                                             ? out["warnings"].size()
                                             : 0;
                    e.editNotice = "Applied to " + e.editableObject + " (" +
                                   std::to_string(warns) + " warnings).";
                } else {
                    e.editNotice = r.error;
                }
            }
        }
        if (!e.editNotice.empty()) {
            ImGui::TextWrapped("%s", e.editNotice.c_str());
        }
    }
    if (inTable) {
        ImGui::EndTable();
    }
    const bool changed = json != e.desired;
    const bool editing = ImGui::IsAnyItemActive() && (changed || e.submittedQuick);
    e.desired = json;
    if (!editing && e.settled != json) {
        if (e.settled.is_object()) {
            if (e.undo.size() >= 48) {
                e.undo.erase(e.undo.begin());
            }
            e.undo.push_back(e.settled);
            e.redo.clear();
        }
        e.settled = json;
    }
    if (!e.pending.valid() && (e.submitted != json || (!editing && e.submittedQuick))) {
        e.notice.clear();
        e.submitted = json;
        e.submittedQuick = editing;
        e.pending = generate(json, editing);
    }
    if (e.pending.valid()) {
        ImGui::TextWrapped("Updating preview...");
    }
    if (e.stage == 0) {
        variants(e, json);
    }
    if (ImGui::Button("Reset draft")) {
        e.reset();
        return;
    }
    if (!e.notice.empty()) {
        ImGui::TextWrapped("%s", e.notice.c_str());
    }
    Json out;
    if (!e.undoId.empty() && ImGui::Button("Undo add to project")) {
        const auto r = rtapi::faunaSpeciesRemove({{"group", e.undoGroup}, {"id", e.undoId}}, out);
        if (r) {
            e.undoId.clear();
            e.notice = "Project species removed.";
        } else {
            e.notice = r.error;
        }
    }
    if (!e.draft) {
        return;
    }
    if (e.draft->quick || recipeJson(e.draft->recipe) != json) {
        return;
    }
    const std::string group = recipe.plan == BodyPlan::Arthropod ? "insects"
                              : recipe.plan == BodyPlan::Bird    ? "birds"
                              : recipe.plan == BodyPlan::Fish    ? "fish"
                                                                 : "animals";
    if (e.species.contains("groups")) {
        std::vector<std::string> options;
        int current = 0;
        for (const auto &row : e.species["groups"][group]) {
            if (row.at("id") == e.base) {
                current = int(options.size());
            }
            options.push_back(row.at("id").get<std::string>());
        }
        if (!options.empty()) {
            select("Copy behaviour from", options, current);
            e.base = options[current];
            if (ImGui::Button("Add to project", {-1, 0})) {
                Json saveReq = {{"recipe", json}, {"base", e.base}};
                if (e.capturedEdits.is_object()) {
                    saveReq["edits"] = e.capturedEdits;
                }
                const auto r = rtapi::faunaAuthorSave(saveReq, out);
                if (r) {
                    e.undoId = recipe.id;
                    e.undoGroup = group;
                    e.notice = "Added. Save the project to keep this species.";
                } else {
                    e.notice = r.error;
                }
            }
        }
    }
    if (recipe.plan == BodyPlan::Quadruped || recipe.plan == BodyPlan::Arthropod) {
        if (ImGui::Button("Add scene character", {-1, 0})) {
            auto result = rtapi::faunaAuthorAddCharacter({{"recipe", json}}, out);
            e.notice =
                result ? "Character: " + out.at("character").get<std::string>() : result.error;
        }
    }
    ImGui::TextUnformatted("New GLB path");
    ImGui::SetNextItemWidth(-1);
    ImGui::InputText("##glb", e.path, sizeof(e.path));
    if (ImGui::Button("Export selected detail", {-1, 0})) {
        Json exportReq = {{"recipe", json}, {"level", e.level}, {"path", e.path}};
        if (e.capturedEdits.is_object()) {
            exportReq["edits"] = e.capturedEdits;
        }
        auto r = rtapi::faunaAuthorExport(exportReq, out);
        e.notice = r ? out.at("path").get<std::string>() : r.error;
    }
}

namespace {
bool g_creatureStudioWindowOpen = false;
}

void openCreatureStudioWindow() {
    g_creatureStudioWindowOpen = true;
}

void drawCreatureStudioWindow(unsigned generation) {
    if (!g_creatureStudioWindowOpen) {
        return;
    }
    ImGui::SetNextWindowSize(ImVec2(980.f, 660.f), ImGuiCond_FirstUseEver);
    if (ImGui::Begin("Creature Creator Studio", &g_creatureStudioWindowOpen)) {
        drawCreatureAuthor(generation);
    }
    ImGui::End();
}
} // namespace LivingWorldUI
