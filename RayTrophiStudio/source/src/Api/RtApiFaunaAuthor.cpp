#include "Api/RtApiFaunaAuthor.h"
#include "Api/RtApiFauna.h"
#include "../Fauna/Authoring/AuthorPreview.h"
#include "../Fauna/SpeciesFiles.h"
#include "../Fauna/SpeciesCatalog.h"
#include <filesystem>
#include <limits>
#include "../Fauna/Authoring/PreviewSheet.h"
#include "../Fauna/Authoring/SourceChecks.h"
#include <map>

namespace rtapi {
namespace {
using namespace Fauna::Authoring;
using Json = nlohmann::json;

// Main-thread shortcut for successive IPC edits. Keep only small recipes, never meshes.
std::map<std::string, Json> drafts;
uint64_t nextDraft = 0;

// Conservative proxy for limb thickness from the dominant bone's near-mesh bounds.
Json limbWidth(const CreatureSource &source) {
    float width = (std::numeric_limits<float>::max)();
    bool found = false;
    for (size_t i = 0; i < source.joints.size(); ++i) {
        const auto &role = source.joints[i].role;
        if (!role.ends_with(".lower") && !role.ends_with(".tibia")) {
            continue;
        }
        std::array<float, 3> lo{}, hi{};
        unsigned count = 0;
        for (const auto &v : source.levels[0].vertices) {
            if (v.joint[std::max_element(v.weight, v.weight + 4) - v.weight] != i) {
                continue;
            }
            for (unsigned k = 0; k < 3; ++k) {
                lo[k] = count ? (std::min)(lo[k], v.position[k]) : v.position[k];
                hi[k] = count ? (std::max)(hi[k], v.position[k]) : v.position[k];
            }
            ++count;
        }
        if (count >= 3) {
            for (unsigned k = 0; k < 3; ++k) {
                width = (std::min)(width, hi[k] - lo[k]);
            }
            found = true;
        }
    }
    return found ? Json(width * 1000) : Json(nullptr);
}

Result requestDraft(const Json &request, std::shared_ptr<const Draft> &draft,
                    std::initializer_list<std::string_view> allowed) {
    if (!request.is_object() || request.contains("recipe") == request.contains("draft")) {
        return Result::fail("expected either recipe or draft");
    }
    Json recipe;
    if (request.contains("draft")) {
        if (!request.at("draft").is_string()) {
            return Result::fail("draft: expected id");
        }
        auto it = drafts.find(request.at("draft").get<std::string>());
        if (it == drafts.end()) {
            return Result::fail("draft: unknown or expired");
        }
        recipe = it->second;
    } else {
        recipe = request.at("recipe");
    }
    if (!recipe.is_object()) {
        return Result::fail("recipe: expected object");
    }
    for (const auto &[key, value] : request.items()) {
        if (key != "recipe" && key != "draft" &&
            std::find(allowed.begin(), allowed.end(), key) == allowed.end()) {
            return Result::fail(key + ": unknown field");
        }
        if ((key == "level" || key == "frame") &&
            (!value.is_number_integer() || value < 0 || value > (key == "level" ? 2 : 65535))) {
            return Result::fail(key + ": invalid index");
        }
        if (key == "yaw" && !value.is_number()) {
            return Result::fail("yaw: expected radians");
        }
        if ((key == "clip" || key == "path" || key == "base" || key == "name") &&
            (!value.is_string() || value.get_ref<const std::string &>().empty())) {
            return Result::fail(key + ": expected non-empty string");
        }
    }
    if (request.contains("set")) {
        Recipe parsed;
        std::string err;
        if (!parseRecipe(recipe, parsed, err)) {
            return Result::fail(err);
        }
        const Family *family = nullptr;
        for (const auto *f : families()) {
            if (f->plan() == parsed.plan) {
                family = f;
                break;
            }
        }
        if (!family) {
            return Result::fail("recipe.plan: unavailable");
        }
        if (!applyRecipeSet(*family, parsed, request.at("set"), err)) {
            return Result::fail(err);
        }
        recipe = recipeJson(parsed);
    }
    return buildDraft(recipe, draft);
}
} // namespace

Result faunaAuthorFamilies(const Json &request, Json &out) {
    if (!request.is_object() ||
        (!request.empty() && (request.size() != 1 || !request.contains("family") ||
                              !request.at("family").is_string()))) {
        return Result::fail("families: expected optional family");
    }
    Json rows = Json::array();
    constexpr const char *types[]{"number", "integer", "toggle", "colour", "choice"};
    for (const auto *f : families()) {
        const std::string name = planNames[size_t(f->plan())];
        if (request.empty()) {
            rows.push_back(
                {{"family", name},
                 {"summary", std::to_string(f->presets().size()) + " presets, " +
                                 std::to_string(f->parameters().size()) + " parameters"}});
            continue;
        }
        if (request.at("family") != name) {
            continue;
        }
        Json fields = Json::array(), values = Json::object();
        for (const auto &p : f->parameters()) {
            fields.push_back({{"id", p.id},
                              {"label", p.label},
                              {"group", p.group},
                              {"unit", p.unit},
                              {"type", types[size_t(p.type)]},
                              {"fallback", p.fallback},
                              {"low", p.low},
                              {"high", p.high},
                              {"choices", p.choices}});
        }
        for (const auto &preset : f->presets()) {
            values[preset] = f->presetParams(preset);
        }
        rows.push_back({{"plan", planNames[size_t(f->plan())]},
                        {"version", f->version()},
                        {"presets", f->presets()},
                        {"preset_params", values},
                        {"parameters", fields}});
    }
    if (!request.empty() && rows.empty()) {
        return Result::fail("family: unavailable");
    }
    out = {{"families", std::move(rows)}};
    return Result::success();
}

Result faunaAuthorBuild(const Json &request, Json &out) {
    std::shared_ptr<const Draft> draft;
    if (auto r = requestDraft(request, draft, {"set"}); !r) {
        return r;
    }
    const auto &source = draft->source;
    const auto &vertices = source.levels[0].vertices;
    std::array<float, 3> span{};
    for (unsigned k = 0; k < 3; ++k) {
        float lo = vertices.front().position[k], hi = lo;
        for (const auto &v : vertices) {
            lo = (std::min)(lo, v.position[k]);
            hi = (std::max)(hi, v.position[k]);
        }
        span[k] = hi - lo;
    }
    float slip = 0;
    std::string error;
    if (!measureSlip(source, slip, error)) {
        return Result::fail(error);
    }
    Json triangles = Json::array();
    for (const auto &level : source.levels) {
        triangles.push_back(level.indices.size() / 3);
    }
    const auto id = request.contains("draft") ? request.at("draft").get<std::string>()
                                              : "draft-" + std::to_string(++nextDraft);
    if (!drafts.contains(id) && drafts.size() >= 32) {
        drafts.erase(drafts.begin());
    }
    drafts[id] = recipeJson(draft->recipe);
    out = {{"draft", id},
           {"size_m", span},
           {"triangles", triangles},
           {"foot_slip_mm", slip * 1000},
           {"min_limb_estimate_mm", limbWidth(source)},
           {"warnings", Json::array()}};
    return Result::success();
}

Result faunaAuthorPreview(const Json &request, Json &out) {
    std::shared_ptr<const Draft> draft;
    if (auto r = requestDraft(request, draft, {"level", "clip", "frame"}); !r) {
        return r;
    }
    std::string image, error;
    if (!previewSheet(*draft, request.value("level", 1u), request.value("clip", "idle"),
                      request.value("frame", 0u), image, error)) {
        return Result::fail(error);
    }
    out = {{"mime", "image/png"}, {"png_base64", std::move(image)}};
    return Result::success();
}

Result editedExportSource(const Draft&, const Json&, CreatureSource&,
                          std::vector<std::string>&, Json* saved = nullptr);

Result faunaAuthorSave(const Json &request, Json &out) {
    std::shared_ptr<const Draft> draft;
    if (auto r = requestDraft(request, draft, {"base", "name", "edits"}); !r) {
        return r;
    }
    if (auto r = Fauna::readMissingCatalogs(); !r) {
        return r;
    }
    const auto &recipe = draft->recipe;
    const std::string group = recipe.plan == BodyPlan::Arthropod ? "insects"
                              : recipe.plan == BodyPlan::Fish    ? "fish"
                              : recipe.plan == BodyPlan::Bird    ? "birds"
                                                                 : "animals";
    const auto &defs = Fauna::catalogDefinitions.at(group);
    const auto base = request.value("base", "");
    if (!defs.contains(base) || defs.contains(recipe.id)) {
        return Result::fail("base/id: select a behaviour source and a new species id");
    }
    auto definition = defs.at(base);
    definition["id"] = recipe.id;
    definition["name"] = request.value("name", recipe.id);
    definition["model"] = {{"recipe", recipeJson(recipe)}};
    std::vector<std::string> warnings;
    if (request.contains("edits")) {
        try {
            CreatureSource checked;
            auto& saved = definition["model"]["edits"];
            if (auto r = editedExportSource(*draft, request.at("edits"), checked, warnings,
                                            &saved); !r) {
                return r;
            }
        } catch (const std::exception& ex) {
            return Result::fail(ex.what());
        }
    }
    definition.erase("variation");
    auto result = faunaSpeciesSet({{"group", group}, {"id", recipe.id},
                                   {"definition", std::move(definition)}}, out);
    if (result && request.contains("edits")) {
        out["warnings"] = warnings;
    }
    return result;
}

Result faunaAuthorExport(const Json &request, Json &out) {
    std::shared_ptr<const Draft> draft;
    if (auto r = requestDraft(request, draft, {"level", "path", "edits"}); !r) {
        return r;
    }
    namespace fs = std::filesystem;
    try {
        const fs::path path(request.value("path", ""));
        if (path.extension() != ".glb" || fs::exists(fs::symlink_status(path))) {
            return Result::fail("path: choose a new .glb file");
        }
        std::string error;
        CreatureSource edited;
        std::vector<std::string> warnings;
        if (request.contains("edits")) {
            if (auto r = editedExportSource(*draft, request.at("edits"), edited, warnings); !r) {
                return r;
            }
        }
        const auto& source = request.contains("edits") ? edited : draft->source;
        if (!writeCreatureGlb(source, request.value("level", 0u), path.string(), error)) {
            return Result::fail(error);
        }
        out = {{"path", fs::absolute(path).string()}, {"warnings", warnings}};
        return Result::success();
    } catch (const std::exception &ex) {
        return Result::fail(ex.what());
    }
}
} // namespace rtapi
