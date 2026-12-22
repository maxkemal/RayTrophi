#include "Api/RtApiVegetation.h"
#include "../Vegetation/TreeProfiles.h"
#include "../Vegetation/PlantCatalog.h"
#include "../Vegetation/PlantTexturePaint.h"
#include "../Vegetation/PlantGrowthVolume.h"
#include "../Vegetation/BranchGuide.h"
#include "PlantDrawAxes.h"
#include "UI/VegetationUI.h"

#include "Api/RtApiScene.h"
#include "AssetRegistry.h"
#include "FoliageAssetLibrary.h"
#include "Matrix4x4.h"
#include "RtApiInternal.h"
#include "Vegetation/VegetationAsset.h"
#include "Vegetation/VegetationDraft.h"
#include "Vegetation/PlantSeason.h"
#include "scene_ui.h"
#include <SDL.h>
#include <mutex>
#include <stdexcept>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <sstream>
#include <map>
#include <system_error>

Vegetation::Draft& Vegetation::editorDraft() {
    static Draft draft;
    return draft;
}

namespace rtapi {
namespace {

using json = nlohmann::json;
namespace fs = std::filesystem;

// Under trees/, which the repository ignores: generated plants stay on this machine.
constexpr const char* kFolder = "vegetation/trees/Generated";

json toJson(const Vegetation::RecipeValue& value) {
    if (const double* number = std::get_if<double>(&value)) {
        if (*number == std::floor(*number) && std::abs(*number) < 1e9) return static_cast<int64_t>(*number);
        return *number;
    }
    if (const std::string* text = std::get_if<std::string>(&value)) return *text;
    if (const bool* flag = std::get_if<bool>(&value)) return *flag;
    return nullptr;
}

std::string dump(const json& value) { return value.dump(-1, ' ', false, json::error_handler_t::replace); }

const std::vector<std::string>& parameterGroups() {
    static const std::vector<std::string> groups = {
        "Quick edit", "Growth", "Season", "Volume pruning", "Trunk and branches", "Leaves",
        "Bark", "Flowers and fruit"
    };
    return groups;
}

const char* parameterGroup(const std::string& name) {
#define PLANT_NUMBER(key, lo, hi, integer, initial, section) if (name == #key) return section;
#define PLANT_CHOICE(key, ...) if (name == #key) return "Growth";
#include "Vegetation/PlantGrowthFields.inl"
    if (name == "meshQuality" || name == "seed" || name == "height" ||
        name == "spread" || name == "density") {
        return "Quick edit";
    }
    static const std::set<std::string> leaves = {
        "leafSize", "droop", "shape", "leaf", "tips", "veins", "underside", "undersideMix", "transmission",
        "margin", "toothDepth", "asymmetry", "apex", "basalNotch", "splitTip", "taper", "venation", "veinWidth",
        "arrangement", "whorlSize", "terminalLeaf", "lobeDepth", "pinnae", "needleBundle", "needleRise", "scaleRows",
        "autumn", "autumnColour", "variation", "resolution", "cardLeaves", "branchCards"};
    static const std::set<std::string> bark = {
        "barkType", "weathering", "spots", "bark", "ridges", "scars", "lichen", "roughness", "grooveScale",
        "grooveDepth", "grainLean", "peelLift", "peelAmount", "youngBark", "twigSmooth"};
    if (name.rfind("organ", 0) == 0) {
        return "Flowers and fruit";
    }
    if (leaves.count(name) || name.rfind("leaf", 0) == 0) {
        return "Leaves";
    }
    if (bark.count(name) || name.rfind("bark", 0) == 0) {
        return "Bark";
    }
    return "Trunk and branches";
}

const Vegetation::RecipeField* findField(const std::string& name) {
    for (const auto& field : Vegetation::recipeFields())
        if (field.name == name) return &field;
    return nullptr;
}

std::string expected(const Vegetation::RecipeField& field) {
    using Kind = Vegetation::RecipeField::Kind;
    switch (field.kind) {
    case Kind::Number: return "a number from " + dump(field.lo) + " to " + dump(field.hi);
    case Kind::OptionalNumber: return "null or a number from " + dump(field.lo) + " to " + dump(field.hi);
    case Kind::Colour: return "a colour like #4e752d";
    case Kind::Species: return "a species from vegetation.species";
    default: {
        std::string text = "one of";
        for (const auto& choice : field.choices) text += " " + dump(toJson(choice));
        return text;
    }
    }
}

// Names the parameter at fault, so a caller can correct it without parsing the sentence.
Result refuse(const std::string& field, const std::string& reason, json& out) {
    out = json::object();
    if (!field.empty()) out["field"] = field;
    return Result::fail(field.empty() ? reason : field + ": " + reason);
}

Result resolve(const std::string& species, const json& parameters, Vegetation::Recipe& recipe, json& out) {
    if (Vegetation::nativeForm(species)) {
        std::string field;
        const auto error = Vegetation::resolveNative(species, parameters, recipe, field);
        return error.empty() ? Result::success() : refuse(field, error, out);
    }
    const auto& known = Vegetation::speciesNames();
    if (std::find(known.begin(), known.end(), species) == known.end())
        return refuse("species", "not available: \"" + species + "\"; see vegetation.species", out);
    Vegetation::RecipeInput input;
    for (auto it = parameters.begin(); it != parameters.end(); ++it) {
        const std::string& key = it.key();
        const json& value = it.value();
        if (key == "branchSplines" || key == "branchEdits" || key == "texturePaint") {
            continue;
        }
        const auto* field = findField(key);
        if (key == "species") {
            if (!value.is_string() || value.get_ref<const std::string&>() != species)
                return refuse("species", "parameters name another species", out);
            continue;
        }
        if (value.is_null()) input.emplace_back(key, nullptr);
        else if (value.is_boolean()) input.emplace_back(key, value.get<bool>());
        else if (value.is_number()) input.emplace_back(key, value.get<double>());
        else if (value.is_string()) input.emplace_back(key, value.get<std::string>());
        else if (field) return refuse(key, "expected " + expected(*field), out);
        else return refuse(key, "unknown, or a feature that is not available yet", out);
        // Checked one at a time, so the message of a failure belongs to this parameter.
        Vegetation::Recipe trial;
        std::string error;
        if (!Vegetation::makeRecipe({{"species", species}, input.back()}, trial, error))
            return refuse(key, field ? "expected " + expected(*field) : error, out);
    }
    input.emplace_back("species", species);
    std::string error;
    if (!Vegetation::makeRecipe(input, recipe, error)) return refuse({}, error, out);
    if (parameters.contains("texturePaint")) {
        const auto why = Vegetation::TexturePaint::decode(parameters.at("texturePaint"), recipe);
        if (!why.empty()) {
            return refuse("texturePaint", why, out);
        }
    }
    if (parameters.contains("branchEdits")) {
        const auto why = Vegetation::Guides::decodeEdits(parameters["branchEdits"], recipe.branchEdits);
        if (!why.empty()) {
            return refuse("branchEdits", why, out);
        }
    }
    if (parameters.contains("branchSplines")) {
        const auto why = Vegetation::Guides::decode(parameters["branchSplines"], recipe.branchSplines);
        if (!why.empty()) {
            return refuse("branchSplines", why, out);
        }
    }
    const std::string unported = Vegetation::unportedFeature(recipe);
    if (unported.empty()) {
        if (!recipe.branchSplines.empty() || !recipe.branchEdits.empty()) {
            Vegetation::Ptt::GrowthTopology tree;
            if (!Vegetation::Ptt::growTree(Vegetation::meshRecipe(recipe), tree)) {
                if (!recipe.branchEdits.empty()) {
                    return refuse("branchEdits",
                        "Missing or invalid branch. Undo the change or reset branch edits.", out);
                }
                return refuse("branchSplines",
                    "Parent missing. Keep the parent or remove child branches first.", out);
            }
        }
        return Result::success();
    }
    const size_t colon = unported.find(": ");
    if (colon == std::string::npos) return refuse({}, unported, out);
    return refuse(unported.substr(0, colon), unported.substr(colon + 2), out);
}

json recipeJson(const Vegetation::Recipe& recipe) { return json::parse(Vegetation::toJson(recipe), nullptr, false); }

fs::path folder() {
    const fs::path root = AssetRegistry::resolveDefaultRoot();
    return root.empty() ? fs::path() : root / kFolder;
}

// "asset" is the file stem or the library path returned by vegetation.build; only the generated
// folder is ever opened.
Result locate(const std::string& asset, fs::path& glb) {
    const size_t slash = asset.find_last_of("/\\");
    std::string stem = slash == std::string::npos ? asset : asset.substr(slash + 1);
    if (stem.size() > 4 && stem.compare(stem.size() - 4, 4, ".glb") == 0) stem.resize(stem.size() - 4);
    const fs::path directory = folder();
    if (stem.empty() || stem != Vegetation::assetStem(stem) || directory.empty())
        return Result::fail("asset: not a generated plant: " + asset);
    glb = directory / (stem + ".glb");
    std::error_code ec;
    if (!fs::is_regular_file(glb, ec) || !fs::is_regular_file(directory / (stem + ".recipe.json"), ec))
        return Result::fail("asset: not a generated plant: " + asset);
    return Result::success();
}

json readJson(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    return file ? json::parse(file, nullptr, false) : json();
}

std::string text(const json& object, const char* key) {
    return object.is_object() && object.contains(key) && object[key].is_string() ? object[key].get<std::string>()
                                                                                 : std::string();
}

std::string relativePath(const fs::path& glb) { return std::string(kFolder) + "/" + glb.filename().string(); }

} // namespace

static Result shuffleDraftSeed(Vegetation::Draft& draft, json& out) {
    Vegetation::Recipe defaults;
    const auto result = resolve(draft.species, json::object(), defaults, out);
    if (!result.ok) {
        return result;
    }
    const auto* seed = findField("seed");
    if (!seed || seed->hi <= seed->lo) {
        return refuse("seed", "No alternative seeds available", out);
    }
    // Independent of the generator's deterministic per-recipe random stream.
    static std::mt19937 engine(static_cast<unsigned>(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    const int fallback = static_cast<int>(defaults.seed);
    json next = draft.parameters();
    const int current = next.value("seed", fallback);
    std::uniform_int_distribution<int> pick(static_cast<int>(seed->lo),
                                            static_cast<int>(seed->hi) - 1);
    const int candidate = pick(engine);
    const int selected = candidate >= current ? candidate + 1 : candidate;
    if (selected == fallback) {
        next.erase("seed");
    } else {
        next["seed"] = selected;
    }
    draft.replace(std::move(next));
    return Result::success();
}

Result vegetationDraft(const json& request, json& out) {
    return vegetationDraftWithSurface(request, out, nullptr);
}

Result vegetationDraftWithSurface(const json& request, json& out,
                                  Vegetation::PlantDrawSurface* surface) {
    out = json::object();
    constexpr auto actions = "expected open, get, mesh_brush, set, reset, undo, redo, shuffle, "
                             "mesh, scene, axes, branch, fan_out, focus or restore";
    if (!request.is_object() || (request.contains("action") && !request["action"].is_string())) {
        return refuse("action", actions, out);
    }
    const auto action = request.value("action", "get");
    if (action == "mesh_brush") {
        const auto& brush = ui.paint_mode_state.brush;
        const auto unit = [](float v) { return std::clamp(v, 0.f, 1.f); };
        out = {{"rgb", {unit(brush.color.x), unit(brush.color.y), unit(brush.color.z)}},
               {"radius", std::clamp(double(brush.radius) / 1024.0, 0.002, 0.125)},
               {"opacity", unit(brush.strength * brush.flow)}, {"falloff", unit(brush.falloff)},
               {"spacing", std::clamp(brush.spacing, 0.05f, 1.f)}};
        return Result::success();
    }
    if (action != "open" && action != "get" && action != "set" && action != "reset" &&
        action != "undo" && action != "redo" && action != "shuffle" &&
        action != "axes" && action != "branch" && action != "fan_out" &&
        action != "mesh" && action != "scene" &&
        action != "focus" && action != "restore") {
        return refuse("action", actions, out);
    }
    if (request.contains("gesture") && (action != "set" || !request["gesture"].is_string() ||
        request["gesture"].get_ref<const std::string&>().size() > 80)) {
        return refuse("gesture", "expected a short undo group name with set", out);
    }
    if (action == "set" && (!request.contains("parameters") || !request["parameters"].is_object())) {
        return refuse("parameters", "expected all draft overrides as an object", out);
    }
    if (action != "set" && request.contains("parameters")) {
        return refuse("parameters", "only valid with set", out);
    }
    if (request.contains("species") && (action != "set" || !request["species"].is_string())) {
        return refuse("species", "expected a catalog name with set", out);
    }
    if (request.contains("group")) {
        const auto group = text(request, "group");
        const auto& groups = parameterGroups();
        if (action != "reset" || std::find(groups.begin(), groups.end(), group) == groups.end()) {
            return refuse("group", "use reset with a group from vegetation.parameters", out);
        }
    }
    auto& draft = Vegetation::editorDraft();
    if (action == "open") {
        const auto& catalog = Vegetation::catalogNames();
        if (catalog.empty()) {
            return refuse({}, "No plant profiles installed.", out);
        }
        if (draft.species.empty()) {
            draft.begin(catalog.front(), json::object());
        }
        // Scripted draft activation has no file-write permission. Explicit
        // vegetation.repair uses the library capability instead.
        VegetationUI::open(false);
    }
    if (draft.species.empty()) {
        return refuse({}, "Use action=open to start Vegetation Studio.", out);
    }
    if (action != "get" && action != "open") {
        if (!request.contains("revision") || !request["revision"].is_number_integer()) {
            return refuse("revision", "read the current draft revision first", out);
        }
        if (request["revision"] != draft.revision || draft.busy) {
            return refuse({}, "Draft changed or busy. Read the draft again.", out);
        }
        if ((action == "axes" || action == "branch" || action == "fan_out") &&
            Vegetation::nativeForm(draft.species)) {
            return refuse("action", "Branch tools require a tree recipe.", out);
        }
        Matrix4x4 treeWorld = Matrix4x4::identity();
        if (action == "branch" && request.contains("object")) {
            const auto object = text(request, "object");
            if (object.empty() || object.rfind("plant:", 0) == 0) {
                return refuse("object", "select a scene tree first", out);
            }
            json current;
            const auto found = vegetationSceneGet(object, current);
            if (!found.ok) {
                return found;
            }
            if (text(request, "source_id") != text(current, "source_id") ||
                !request.contains("scene_revision") ||
                request["scene_revision"] != current.at("revision")) {
                return refuse("scene_revision", "tree changed, use Edit selected again", out);
            }
            const auto pose = getObjectWorldTransform(object, treeWorld);
            if (!pose.ok) {
                return pose;
            }
        }
        if (action == "axes") {
            Vegetation::Recipe recipe;
            const auto checked = resolve(draft.species, draft.parameters(), recipe, out);
            if (!checked.ok) {
                return checked;
            }
            using namespace Vegetation::Ptt;
            GrowthTopology tree;
            const auto mesh = Vegetation::meshRecipe(recipe);
            if (!growTree(mesh, tree)) {
                return refuse("branchSplines", "Cannot evaluate parent axes.", out);
            }
            WoodMesh wood;
            if (surface) {
                *surface = {};
                if (!meshWood(mesh, tree, wood)) {
                    return refuse("branchSplines", "Cannot build the drawing surface.", out);
                }
                surface->positions = std::move(wood.position);
                Vegetation::Volume::apply(mesh, surface->positions);
            }
            json axes = json::array();
            for (const auto& limb : tree.limbs) {
                if (limb.kind == LimbKind::Root || limb.kind == LimbKind::Shoot) {
                    continue;
                }
                json points = json::array();
                const auto path = woodAxis(mesh, tree, limb);
                for (const auto& p : path) {
                    const auto shown = Vegetation::Volume::point(mesh, p);
                    points.push_back({shown.x, shown.y, shown.z});
                }
                if (surface) {
                    const auto index = size_t(&limb - tree.limbs.data());
                    const size_t stride = size_t(limb.sides) + 1;
                    const size_t count = stride * points.size();
                    const size_t end = size_t(wood.limbFirstVertex[index]) + wood.limbVertices[index];
                    if (count > wood.limbVertices[index] || end > surface->positions.size() / 3) {
                        return refuse("branchSplines", "Invalid drawing surface grid.", out);
                    }
                    surface->add(end - count, stride, points.size());
                }
                const auto parent = limb.parent < 0 ? std::string{} : tree.limbs[limb.parent].id;
                axes.push_back({{"id", limb.id}, {"radius", limb.radius},
                                {"parent", parent}, {"attach", limb.attach},
                                {"end", limb.end}, {"segments", woodSegments(mesh, limb)},
                                {"points", std::move(points)}});
                // Saved offsets live in uncompressed tree space. A projected
                // socket plus an offset is not the projection of their sum.
                if (Vegetation::Volume::active(mesh) && !path.empty() &&
                    limb.id.starts_with("t/manual")) {
                    for (const auto& stroke : mesh.branchSplines) {
                        if (limb.id != "t/manual" + std::to_string(stroke.id)) {
                            continue;
                        }
                        const auto& base = path.front();
                        auto& axis = axes.back();
                        axis["control_origin"] = {base.x, base.y, base.z};
                        auto& controls = axis["controls"] = json::array();
                        for (const auto& offset : stroke.points) {
                            const auto shown = Vegetation::Volume::point(mesh, {
                                base.x + offset[0], base.y + offset[1], base.z + offset[2]});
                            controls.push_back({shown.x, shown.y, shown.z});
                        }
                        break;
                    }
                }
            }
            out = {{"revision", draft.revision}, {"axes", std::move(axes)},
                   {"inactive_edits", tree.inactiveEdits},
                   {"reattached_strokes", tree.reattachedStrokes}};
            return Result::success();
        }
        if (action == "fan_out") {
            if (!request.contains("id") || !request["id"].is_number_integer() ||
                !Vegetation::Guides::bounded(request["id"], 1, 1000000)) {
                return refuse("id", "select a drawn branch", out);
            }
            auto next = draft.parameters();
            Vegetation::Recipe recipe;
            auto status = resolve(draft.species, next, recipe, out);
            if (!status.ok) {
                return status;
            }
            const auto why = Vegetation::Guides::fanOut(next, request.at("id").get<int>(), recipe);
            if (!why.empty()) {
                return refuse("branchSplines", why, out);
            }
            Vegetation::Recipe checked;
            status = resolve(draft.species, next, checked, out);
            if (!status.ok) {
                return status;
            }
            draft.replace(std::move(next));
        } else if (action == "branch") {
            if (!g_ctx) {
                return notBound();
            }
            const auto name = text(request, "spline");
            if (name.empty() || !request.contains("attach") || !request.contains("radius")) {
                return refuse("spline", "provide spline, attach and radius", out);
            }
            json points;
            for (const auto& object : g_ctx->scene.world.objects) {
                const auto guide = std::dynamic_pointer_cast<MeshEdit::SplineObject>(object);
                if (guide && guide->nodeName == name) {
                    const auto error = Vegetation::Guides::sample(*guide, points, treeWorld.inverse());
                    if (!error.empty()) {
                        return refuse("spline", error, out);
                    }
                    break;
                }
            }
            if (points.is_null()) {
                return refuse("spline", "open spline not found", out);
            }
            json next = draft.parameters();
            auto& branches = next["branchSplines"];
            if (branches.is_null()) {
                branches = json::array();
            }
            int id = 1;
            json* slot = nullptr;
            for (auto& branch : branches) {
                id = std::max(id, branch.at("id").get<int>() + 1);
                if (request.contains("id") && request["id"] == branch.at("id")) {
                    slot = &branch;
                }
            }
            if (request.contains("id") && (!request["id"].is_number_integer() || !slot)) {
                return refuse("id", "select an existing branch to replace", out);
            }
            if (!slot) {
                branches.push_back({{"id", id}});
                slot = &branches.back();
            }
            (*slot)["points"] = std::move(points);
            if (!request["attach"].is_number() || !request["radius"].is_number()) {
                return refuse("branchSplines", "expected numeric attach and radius", out);
            }
            (*slot)["attach"] = request["attach"];
            (*slot)["radius"] = request["radius"];
            Vegetation::Recipe recipe;
            const auto result = resolve(draft.species, next, recipe, out);
            if (!result.ok) {
                return result;
            }
            draft.replace(std::move(next));
        } else if (action == "set") {
            Vegetation::Recipe recipe;
            const auto species = request.value("species", draft.species);
            const auto result = resolve(species, request["parameters"], recipe, out);
            if (!result.ok) {
                return result;
            }
            json schema;
            const auto fields = vegetationParameters(species, schema);
            if (!fields.ok) {
                return fields;
            }
            const auto used = recipeJson(recipe);
            json overrides = json::object();
            for (const auto& field : schema["parameters"]) {
                const auto& key = field["name"].get_ref<const std::string&>();
                if (used.contains(key) && used[key] != field["default"]) {
                    overrides[key] = used[key];
                }
            }
            if (used.contains("texturePaint")) {
                overrides["texturePaint"] = used["texturePaint"];
            }
            if (used.contains("branchEdits")) {
                overrides["branchEdits"] = used["branchEdits"];
            }
            if (used.contains("branchSplines")) {
                overrides["branchSplines"] = used["branchSplines"];
            }
            draft.replaceRecipe(species, std::move(overrides), request.value("gesture", ""));
        } else if (action == "mesh" || action == "scene") {
            draft.setMeshView(action == "mesh");
        } else if (action == "focus" || action == "restore") {
            draft.setFocused(action == "focus");
        } else if (action == "shuffle") {
            const auto result = shuffleDraftSeed(draft, out);
            if (!result.ok) {
                return result;
            }
        } else if (action == "reset") {
            json next = json::object();
            if (request.contains("group")) {
                const auto group = text(request, "group");
                for (const auto& item : draft.parameters().items()) {
                    if (group != parameterGroup(item.key())) {
                        next[item.key()] = item.value();
                    }
                }
            }
            draft.replace(std::move(next));
        } else if (!draft.step(action == "redo")) {
            return refuse({}, "No draft step available for " + action, out);
        }
    }
    out = {{"species", draft.species}, {"parameters", draft.parameters()},
           {"revision", draft.revision}, {"busy", draft.busy}, {"focused", draft.focused},
           {"workspace", draft.meshView ? "mesh" : "scene"},
           {"undo_count", draft.undoCount()}, {"redo_count", draft.redoCount()}};
    return Result::success();
}

namespace {

fs::path presetFolder() {
    const auto root = AssetRegistry::resolveDefaultRoot();
    return root.empty() ? fs::path() : fs::path(root) / "vegetation" / "presets";
}

bool validPresetName(const std::string& name) {
    return !name.empty() && name.size() <= 64 &&
           name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
                                  "0123456789_-") == std::string::npos;
}

constexpr auto presetPrefix = "plant-";

Result readPreset(const fs::path& path, json& doc, json& out) {
    std::error_code ec;
    if (!fs::is_regular_file(fs::symlink_status(path, ec)) ||
        fs::file_size(path, ec) > 65536 || ec) {
        return refuse("preset", "expected an existing file up to 64 KiB", out);
    }
    doc = readJson(path);
    if (!doc.is_object() || !doc.contains("version") || doc["version"] != 1 ||
        !Vegetation::compatiblePreset(text(doc, "species"), text(doc, "generator")) ||
        text(doc, "species").empty() || !doc.contains("parameters") ||
        !doc["parameters"].is_object()) {
        return refuse("preset", "invalid recipe or incompatible generator/version", out);
    }
    Vegetation::Recipe recipe;
    return resolve(text(doc, "species"), doc.at("parameters"), recipe, out);
}

Result presetPath(const json& request, fs::path& path, json& out) {
    const auto name = text(request, "preset");
    if (!validPresetName(name)) {
        return refuse("preset", "use 1-64 letters (A-Z, a-z), digits, _ or -", out);
    }
    const auto& draft = Vegetation::editorDraft();
    if (!request.contains("revision") || !request["revision"].is_number_integer()) {
        return refuse("revision", "read the current draft revision first", out);
    }
    if (draft.species.empty() || draft.busy || request["revision"] != draft.revision) {
        return refuse({}, "Open Vegetation Studio and read the idle draft again.", out);
    }
    const auto dir = presetFolder();
    if (dir.empty()) {
        return refuse({}, "No asset directory available.", out);
    }
    path = dir / (presetPrefix + name + ".json");
    return Result::success();
}

} // namespace

#include "PlantRecovery.h"

Result vegetationPresets(json& out) {
    const auto dir = presetFolder();
    std::error_code ec;
    if (dir.empty()) {
        return refuse({}, "No asset directory available.", out);
    }
    std::vector<std::string> names;
    json rejected = json::object();
    if (fs::exists(dir, ec)) {
        fs::directory_iterator it(dir, ec), end;
        for (; !ec && it != end; it.increment(ec)) {
            const auto& path = it->path();
            if (path.extension() != ".json" || !fs::is_regular_file(it->symlink_status(ec))) {
                continue;
            }
            const auto stem = path.stem().generic_u8string();
            const std::string file(stem.begin(), stem.end());
            if (file.rfind(presetPrefix, 0) == 0) {
                const auto name = file.substr(std::char_traits<char>::length(presetPrefix));
                if (validPresetName(name)) {
                    json doc, details;
                    const auto checked = readPreset(path, doc, details);
                    if (checked.ok) {
                        names.push_back(name);
                    } else {
                        rejected[name] = checked.error;
                    }
                }
            }
        }
    }
    if (ec) {
        return refuse({}, "Cannot read vegetation/presets.", out);
    }
    std::sort(names.begin(), names.end());
    out = {{"presets", names}, {"rejected", std::move(rejected)},
           {"version", 1}, {"generator", Vegetation::kUpstreamRevision}};
    return Result::success();
}

Result vegetationSavePreset(const json& request, json& out) {
    fs::path path;
    const auto status = presetPath(request, path, out);
    if (!status.ok) {
        return status;
    }
    const auto& draft = Vegetation::editorDraft();
    Vegetation::Recipe recipe;
    const auto checked = resolve(draft.species, draft.parameters(), recipe, out);
    if (!checked.ok) {
        return checked;
    }
    const json document = {{"version", 1}, {"generator", Vegetation::generatorFor(draft.species)},
                           {"species", draft.species}, {"parameters", draft.parameters()}};
    const auto bytes = document.dump() + "\n";
    if (bytes.size() > 65536) {
        return refuse("preset", "Recipe exceeds 64 KiB. Reduce branch samples.", out);
    }
    std::error_code ec;
    fs::create_directories(path.parent_path(), ec);
    if (ec) {
        return refuse({}, "Cannot create vegetation/presets.", out);
    }
    std::unique_lock guard(recovery::library, std::try_to_lock);
    if (!guard) {
        return refuse("preset", "Library busy. Retry when the scan finishes.", out);
    }
    // Exclusive creation also protects existing presets from concurrent writers.
#ifdef _WIN32
    auto* file = _wfopen(path.c_str(), L"wbx");
#else
    auto* file = std::fopen(path.c_str(), "wbx");
#endif
    if (!file) {
        return refuse("preset", "choose a new name or check directory permissions", out);
    }
    const auto written = std::fwrite(bytes.data(), 1, bytes.size(), file);
    if (std::fclose(file) != 0 || written != bytes.size()) {
        fs::remove(path, ec);
        return refuse({}, "Could not finish writing preset. Check disk space.", out);
    }
    try {
        const auto copy = recovery::vault(folder()) / "presets" / path.filename();
        recovery::archive(copy, document);
    } catch (const std::exception& error) {
        return refuse("preset", std::string("Preset saved but backup failed. ") + error.what(), out);
    }
    return vegetationDraft(json::object(), out);
}

Result vegetationLoadPreset(const json& request, json& out) {
    fs::path path;
    const auto status = presetPath(request, path, out);
    if (!status.ok) {
        return status;
    }
    json doc;
    const auto checked = readPreset(path, doc, out);
    if (!checked.ok) {
        return checked;
    }
    return vegetationDraft({{"action", "set"}, {"revision", request["revision"]},
                            {"species", doc["species"]}, {"parameters", doc["parameters"]}}, out);
}

#include "../Vegetation/PlantPreferences.inl"

namespace {
struct TreeDetails {
    const char* name;
    const char* botanical;
    double height;
    std::vector<std::string> tags;
};

std::string catalogKey(std::string text) {
    for (auto& c : text) {
        if (c >= 'A' && c <= 'Z') {
            c += 'a' - 'A';
        } else if (c == '-' || c == '_') {
            c = ' ';
        }
    }
    return text;
}
} // namespace

Result vegetationSpecies(json& out, const std::string& search, const std::string& category,
                         const std::string& sort) {
    if (category != "all" && category != "tree" && category != "shrub" &&
        category != "grass" && category != "flower" && category != "fern" &&
        category != "landscape") {
        return refuse("category", "choose all, tree, shrub, grass, flower, fern or landscape", out);
    }
    if (sort != "catalog" && sort != "name" && sort != "height_asc" && sort != "height_desc") {
        return refuse("sort", "choose catalog, name, height_asc or height_desc", out);
    }
    static const TreeDetails trees[] = {
#include "../Vegetation/PlantCatalogData.inl"
    };
    static const auto index = [] {
        std::map<std::string, const TreeDetails*> result;
        for (const auto& tree : trees) {
            result.emplace(tree.name, &tree);
        }
        return result;
    }();
    std::istringstream stream(catalogKey(search));
    std::vector<std::string> words;
    for (std::string word; stream >> word;) {
        words.push_back(word);
    }
    std::vector<std::string> species;
    json details = json::object();
    json forms = json::object();
    json generators = json::object();
    for (const auto& name : Vegetation::catalogNames()) {
        const auto* form = Vegetation::nativeForm(name);
        const std::string kind = form ? form : "tree";
        if (category != "all" && category != kind) {
            continue;
        }
        const std::string growth = form ? form :
            Vegetation::growthFormName(Vegetation::treeProfile(name).form);
        const auto it = index.find(name);
        const auto* tree = it == index.end() ? nullptr : it->second;
        std::string key = name + " " + kind + " " + growth;
        const auto* mapped = form ? Vegetation::nativeMetadata(name) : nullptr;
        if (mapped) {
            key += " " + mapped->at("botanical_name").get<std::string>();
            key += " " + mapped->at("base_species").get<std::string>();
            for (const auto& tag : mapped->at("tags")) {
                key += " " + tag.get<std::string>();
            }
        }
        if (tree) {
            key += std::string(" ") + tree->botanical;
            for (const auto& tag : tree->tags) {
                key += " " + tag;
            }
        }
        key = catalogKey(std::move(key));
        if (!std::all_of(words.begin(), words.end(), [&](const auto& word) {
                return key.find(word) != std::string::npos;
            })) {
            continue;
        }
        species.push_back(name);
        details[name] = {{"category", kind}, {"botanical_name", tree ? tree->botanical : ""},
                         {"height_m", tree ? json(tree->height) : json(nullptr)},
                         {"tags", tree ? json(tree->tags) : json::array({kind})}};
        if (mapped) {
            details[name].update(*mapped);
        }
        forms[name] = growth;
        generators[name] = Vegetation::generatorFor(name);
    }
    if (sort != "catalog") {
        std::sort(species.begin(), species.end(), [&](const auto& a, const auto& b) {
            if (sort != "name") {
                const auto lhs = index.find(a);
                const auto rhs = index.find(b);
                if ((lhs == index.end()) != (rhs == index.end())) {
                    return lhs != index.end();
                }
                if (lhs != index.end() && lhs->second->height != rhs->second->height) {
                    return sort == "height_asc" ? lhs->second->height < rhs->second->height
                                                : lhs->second->height > rhs->second->height;
                }
            }
            return a < b;
        });
    }
    out = {{"species", species}, {"generator", Vegetation::kUpstreamRevision},
           {"details", std::move(details)},
           {"generators", std::move(generators)},
           {"growth_forms", std::move(forms)}};
    return Result::success();
}

Result vegetationParameters(const std::string& species, json& out) {
    using Kind = Vegetation::RecipeField::Kind;
    Vegetation::Recipe recipe;
    if (Vegetation::nativeForm(species)) {
        std::string field;
        const auto error = Vegetation::resolveNative(species, json::object(), recipe, field, &out);
        return error.empty() ? Result::success() : refuse(field, error, out);
    }
    if (const Result r = resolve(species, json::object(), recipe, out); !r.ok) return r;
    json defaults = recipeJson(recipe);
    defaults["meshQuality"] = recipe.meshQuality;
#define PLANT_NUMBER(key, lo, hi, integer, initial, section) defaults[#key] = initial;
#define PLANT_CHOICE(key, initial, ...) defaults[#key] = initial;
#include "Vegetation/PlantGrowthFields.inl"
    const auto generated = [&species](const std::string& name, const Vegetation::RecipeValue& value) {
        Vegetation::Recipe trial;
        std::string error;
        return Vegetation::makeRecipe({{"species", species}, {name, value}}, trial, error) &&
               Vegetation::unportedFeature(trial).empty();
    };
    json list = json::array();
    for (const auto& field : Vegetation::recipeFields()) {
        if (field.kind == Kind::Species) continue;
        static constexpr const char* kTypes[] = {"number", "optional_number", "choice", "choice", "colour", "choice"};
        json entry = {{"name", field.name}, {"type", kTypes[static_cast<size_t>(field.kind)]}};
        entry["group"] = parameterGroup(field.name);
        static const std::set<std::string> surfaceFields = {
            "roughness", "resolution", "leafRoughness", "leafOpacity", "transmission",
            "undersideMix", "variation", "veins", "veinWidth", "autumn"
        };
        const bool surface = field.kind == Kind::Colour || entry["group"] == "Bark" ||
                             surfaceFields.count(field.name) != 0;
        entry["inspector"] = surface ? "material" : "shape";
        entry["default"] = defaults.contains(field.name) ? defaults[field.name] : json();
        if (field.kind == Kind::Number || field.kind == Kind::OptionalNumber) {
            entry["min"] = field.lo;
            entry["max"] = field.hi;
            entry["integer"] = field.integer;
            // Only expose numeric controls supported by the selected species.
            if (field.name == "cardLeaves" || !generated(field.name, field.hi)) {
                entry["available"] = json::array({entry["default"]});
            }
        }
        if (!field.choices.empty()) {
            json choices = json::array(), available = json::array();
            for (const auto& choice : field.choices) {
                choices.push_back(toJson(choice));
                if (generated(field.name, choice)) available.push_back(choices.back());
            }
            if (available.size() != choices.size()) entry["available"] = available;
            entry["choices"] = std::move(choices);
        }
        const auto& tree = Vegetation::treeProfile(species);
        const bool pine = tree.form == Vegetation::GrowthForm::Conifer;
        const auto* compound = tree.blade ? tree.blade->compound : nullptr;
        const auto& key = field.name;
        const bool unavailableShoot = (key == "needleBundle" && !pine) ||
            (key == "needleRise" && !pine && !(compound && compound->spray)) ||
            (key == "leafPairs" && !pine && !compound) ||
            ((key == "terminalLeaf" || key == "pinnae") && !compound);
        const bool broad = key == "leafRibs" || key == "leafTeeth" || key == "leafLobes" ||
                           key == "lobeDepth" || key == "margin" || key == "toothDepth";
        if ((pine && broad) || unavailableShoot || key == "leafFingers" || key == "scaleRows") {
            entry["available"] = json::array({entry["default"]});
        }
        list.push_back(std::move(entry));
    }
    const auto& profile = Vegetation::treeProfile(species);
    out = {{"species", species}, {"growth_form", Vegetation::growthFormName(profile.form)},
           {"texture_paint", {{"parameter", "texturePaint"}, {"max_dabs", 512},
                              {"max_layers", 8}, {"surface", "preview.surface"},
                              {"blend", Vegetation::TexturePaint::modes},
                              {"slots", {"bark", "leaf"}}, {"radius", {0.002, 0.125}}}},
           {"branch_edits", {{"parameter", "branchEdits"}, {"max_edits", 256},
                             {"at", {0.05, 1}}, {"delta_m", {-100, 100}}, {"prune", true},
                             {"prune_at", {0.02, 0.999}}}},
           {"branch_splines", {{"parameter", "branchSplines"}, {"parent", "t"},
                               {"parent_lookup", "axes"}, {"smooth", false},
                               {"brush", {{"width", {0.2, 3}}, {"taper", {0.01, 0.8}},
                                          {"shoots", {0, 16}}, {"reach", {0.2, 2}},
                                          {"foliage", {0, 2}}, {"variation", {0, 1000000}}}},
                               {"max_branches", 24}, {"points", {2, 32}},
                               {"attach", {0.02, 0.98}}, {"radius_m", {0.002, 1.0}}}},
           {"groups", parameterGroups()}, {"parameters", std::move(list)}};
    return Result::success();
}

Result vegetationList(json& out) {
    std::vector<std::pair<fs::file_time_type, json>> found;
    const fs::path directory = folder();
    std::error_code ec;
    if (!directory.empty() && fs::is_directory(directory, ec)) {
        for (fs::directory_iterator it(directory, ec), end; !ec && it != end; it.increment(ec)) {
            if (it->path().extension() != ".glb") continue;
            fs::path recipePath = it->path(), sidecar = it->path();
            recipePath.replace_extension(".recipe.json");
            sidecar.replace_extension(".asset.json");
            const json source = readJson(recipePath), meta = readJson(sidecar);
            if (!source.is_object() || !source.contains("recipe")) continue;
            json entry = {{"asset", relativePath(it->path())},
                          {"name", text(source, "name")},
                          {"species", text(source["recipe"], "species")}};
            for (const char* key : {"dimensions", "metrics"})
                if (meta.is_object() && meta.contains(key)) entry[key] = meta[key];
            std::error_code ignored;
            found.emplace_back(fs::last_write_time(it->path(), ignored), std::move(entry));
        }
    }
    std::stable_sort(found.begin(), found.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    out = {{"assets", json::array()}};
    for (auto& entry : found) out["assets"].push_back(std::move(entry.second));
    return Result::success();
}

Result vegetationRecipe(const std::string& asset, json& out) {
    fs::path path;
    if (const Result r = locate(asset, path); !r.ok) return refuse("asset", r.error.substr(7), out);
    const std::string relative = relativePath(path);
    path.replace_extension(".recipe.json");
    const json source = readJson(path);
    if (!source.is_object() || !source.contains("recipe") || !source["recipe"].is_object())
        return refuse("asset", "the recipe file is damaged: " + asset, out);
    json parameters = source["recipe"];
    const std::string species = text(parameters, "species");
    parameters.erase("species");
    if (Vegetation::nativeForm(species)) {
        if (!Vegetation::compatiblePreset(species, text(source, "generator"))) {
            return refuse("asset", "Incompatible plant generator version.", out);
        }
        Vegetation::Recipe checked;
        const auto status = resolve(species, parameters, checked, out);
        if (!status.ok) {
            return status;
        }
    }
    out = {{"asset", relative}, {"name", text(source, "name")}, {"species", species}, {"parameters", parameters}};
    return Result::success();
}

// Four reference texels per material channel, without exporting assets or scanning a map.
static json barkSamples(const Vegetation::Image& image) {
    const size_t n = image.size;
    if (!n || image.rgba.size() != n * n * 4) {
        return nullptr;
    }
    const auto pixel = [&](size_t x, size_t y) {
        const auto* c = image.rgba.data() + 4 * (y * n + x);
        return json::array({c[0], c[1], c[2], c[3]});
    };
    return {{"topLeft", pixel(0, 0)}, {"center", pixel(n / 2, n / 2)},
            {"midRight", pixel(3 * n / 4, n / 2)}, {"bottomMid", pixel(n / 2, n - 1)}};
}

Result vegetationBuild(const json& request, json& out, const std::atomic<bool>* cancel,
                       Vegetation::PreviewCache* cache, Vegetation::PreviewCache* referenceCache) {
    out = json::object();
    if (!request.is_object() || !request.contains("species") || !request["species"].is_string())
        return refuse("species", "required text", out);
    for (const char* key : {"save", "overwrite"})
        if (request.contains(key) && !request[key].is_boolean()) return refuse(key, "expected true or false", out);
    if (request.contains("name") && !request["name"].is_string()) return refuse("name", "expected text", out);
    if (request.contains("parameters") && !request["parameters"].is_object())
        return refuse("parameters", "expected an object", out);
    const std::string species = request["species"].get<std::string>();
    const json parameters = request.contains("parameters") ? request["parameters"] : json::object();
    const bool save = !request.contains("save") || request["save"].get<bool>();
    const bool preview = request.contains("preview");
    float yaw = 32.0f;
    float pitch = 0.0f;
    bool perspective = false;
    bool impostor = false;
    bool atlas = false;
    int mip = 0;
    float zoom = 1.0f;
    bool trueScale = false;
    json reference;
    if (preview) {
        const auto& view = request["preview"];
        if (!view.is_object()) {
            return refuse("preview", "expected a preview settings object", out);
        }
        if (save) {
            return refuse("save", "set save=false for a preview", out);
        }
        for (auto it = view.begin(); it != view.end(); ++it) {
            const std::string field = "preview." + it.key();
            if (it.key() == "surface") {
                const auto& points = it.value();
                if (!points.is_array() || points.size() > 512) {
                    return refuse(field, "expected up to 512 normalized screen points", out);
                }
                for (const auto& point : points) {
                    if (!point.is_array() || point.size() != 2 ||
                        !std::all_of(point.begin(), point.end(), [](const json& n) {
                            return n.is_number() && n >= 0 && n <= 1;
                        })) {
                        return refuse(field, "expected [x,y] in [0,1] from top left", out);
                    }
                }
                continue;
            }
            if (it.key() == "reference") {
                const auto& ref = it.value();
                if (!ref.is_object()) {
                    return refuse(field, "expected a recipe object", out);
                }
                for (auto key = ref.begin(); key != ref.end(); ++key) {
                    if (key.key() != "species" && key.key() != "parameters") {
                        return refuse(field + "." + key.key(), "unknown reference setting", out);
                    }
                }
                if (cache && (!referenceCache || cache == referenceCache)) {
                    return refuse(field, "two distinct preview caches required", out);
                }
                reference = ref;
                reference["save"] = false;
                continue;
            }
            if (it.key() == "true_scale") {
                if (!view.contains("reference") || !it.value().is_boolean()) {
                    return refuse(field, "expected a boolean and preview.reference", out);
                }
                trueScale = it.value().get<bool>();
                continue;
            }
            if (it.key() == "mip") {
                if (!it.value().is_number_integer() || it.value().get<double>() < 0 ||
                    it.value().get<double>() > Vegetation::PreviewCache::maxMip) {
                    return refuse(field, "expected an integer from 0 to 5", out);
                }
                mip = it.value().get<int>();
                continue;
            }
            if (it.key() == "atlas") {
                if (!it.value().is_boolean()) {
                    return refuse(field, "expected a boolean", out);
                }
                atlas = it.value().get<bool>();
                continue;
            }
            if (it.key() == "perspective" || it.key() == "impostor") {
                if (!it.value().is_boolean()) {
                    return refuse(field, "expected a boolean", out);
                }
                (it.key() == "perspective" ? perspective : impostor) = it.value().get<bool>();
                continue;
            }
            if (it.key() != "yaw" && it.key() != "zoom" && it.key() != "pitch") {
                return refuse(field, "unknown camera setting", out);
            }
            if (!it.value().is_number()) {
                return refuse(field, "expected a number", out);
            }
            const float value = it.value().get<float>();
            if (it.key() == "yaw") {
                if (!std::isfinite(value) || std::abs(value) > 360.0f) {
                    return refuse(field, "expected -360 to 360 degrees", out);
                }
                yaw = value;
            } else if (it.key() == "pitch") {
                if (!std::isfinite(value) || std::abs(value) > 90.0f) {
                    return refuse(field, "expected -90 to 90 degrees", out);
                }
                pitch = value;
            } else {
                if (!std::isfinite(value) || value < 0.5f || value > 3.0f) {
                    return refuse(field, "expected 0.5 to 3", out);
                }
                zoom = value;
            }
        }
        if (view.contains("surface") && impostor) {
            return refuse("preview.surface", "use a mesh view for painting", out);
        }
        if (view.contains("mip") && !impostor) {
            return refuse("preview.mip", "enable preview.impostor to select a mip", out);
        }
        if (atlas && !impostor) {
            return refuse("preview.atlas", "enable preview.impostor for all eight views", out);
        }
        if (impostor && (perspective || pitch != 0.0f || zoom != 1.0f || !reference.is_null())) {
            return refuse("preview.impostor", "use yaw only, without a reference", out);
        }
    }

    Vegetation::Recipe recipe;
    if (const Result r = resolve(species, parameters, recipe, out); !r.ok) return r;

    const auto milliseconds = [](auto from, auto to) {
        return std::chrono::duration<double, std::milli>(to - from).count();
    };
    const auto begin = std::chrono::steady_clock::now();
    Vegetation::PreviewCache local;
    auto& prepared = !save && cache ? *cache : local;
    const auto error = prepared.prepare(recipe, cancel);
    if (!error.empty()) {
        return refuse({}, error, out);
    }
    const auto& plant = prepared.plant;
    const auto built = std::chrono::steady_clock::now();

    // Out-of-range numbers are clamped, as upstream does; the caller is told which ones.
    const json used = recipeJson(recipe);
    json adjusted = json::array();
    for (auto it = parameters.begin(); it != parameters.end(); ++it)
        if (it.value().is_number() && used.contains(it.key()) && used[it.key()].is_number() &&
            used[it.key()].get<double>() != it.value().get<double>())
            adjusted.push_back({{"field", it.key()}, {"requested", it.value()}, {"used", used[it.key()]}});

    json stats = {{"triangles", prepared.triangles}, {"vertices", prepared.vertices},
                  {"leaves", plant.leaves}, {"limbs", plant.limbs.size()},
                  {"bounds_min", prepared.boundsMin}, {"bounds_max", prepared.boundsMax},
                  {"build_ms", milliseconds(begin, built)}};
    stats["cache_hit"] = prepared.reused;
    stats["mesh_quality"] = recipe.meshQuality;
    if (!plant.growth.stage.empty()) {
        const auto& g = plant.growth;
        stats["growth"] = {{"age", recipe.growthAge}, {"stage", g.stage},
                           {"height", g.height}, {"radius", g.radius}, {"vigour", g.vigour},
                           {"increment", g.increment}, {"stress", g.stress},
                           {"annual_height", g.annualHeight}};
    }
    const auto season = Vegetation::Season::evaluate(recipe.species, recipe.seasonDay);
    if (season.active) {
        stats["season"] = {{"day", season.day}, {"stage", season.stage},
                            {"height_fraction", season.heightFrac},
                            {"leaf_fraction", season.leafFrac}, {"fall", season.fall},
                            {"flush", season.flush}, {"resting", season.resting},
                            {"evergreen", season.evergreen},
                            {"fall_colour", season.fallColour}};
    }
    const auto paint = used.value("texturePaint", json::array());
    stats["paint_dabs"] = Vegetation::TexturePaint::count(paint);
    stats["paint_layers"] = paint.is_object() ? paint.at("layers").size()
                                              : (paint.empty() ? 0 : 1);
    stats["spline_branches"] = recipe.branchSplines.size();
    stats["branch_edits"] = recipe.branchEdits.size();
    stats["wood_triangles"] = 0;
    stats["leaf_triangles"] = 0;
    size_t meshBytes = 0;
    for (const auto& part : plant.parts) {
        const auto floats = part.position.size() + part.normal.size() + part.color.size() +
                            part.uv.size() + part.joint.size() + part.youngSkin.size();
        meshBytes += floats * sizeof(float) + part.indices.size() * sizeof(uint32_t);
        const auto key = part.slot == Vegetation::Slot::Bark ? "wood_triangles" : "leaf_triangles";
        stats[key] = stats.at(key).get<size_t>() + part.indices.size() / 3u;
    }
    stats["mesh_bytes"] = meshBytes;
    if (!save && !preview && !cache && !recipe.native) {
        for (const auto& mat : plant.materials) {
            if (mat.slot == Vegetation::Slot::Bark) {
                stats["bark_samples"] = {{"size", mat.albedo.size},
                                         {"albedo", barkSamples(mat.albedo)},
                                         {"normal", barkSamples(mat.normal)},
                                         {"orm", barkSamples(mat.orm)}};
                break;
            }
        }
    }
    json done = {{"species", species}, {"recipe", used}, {"adjusted", adjusted},
                 {"stats", std::move(stats)}};
    if (!save) {
        if (preview) {
            Vegetation::PreviewCache localA;
            auto& pinned = referenceCache ? *referenceCache : localA;
            float sharedSpan = 0.0f;
            if (!reference.is_null()) {
                // Only species and parameters are accepted above. This call cannot save or nest.
                json a;
                const auto result = vegetationBuild(reference, a, cancel, &pinned);
                if (!result.ok) {
                    const auto field = a.value("field", "");
                    return refuse(field.empty() ? "preview.reference" : "preview.reference." + field,
                                  result.error, out);
                }
                done["reference"] = std::move(a);
                if (trueScale) {
                    sharedSpan = std::max(prepared.cameraSpan(pitch, perspective),
                                          pinned.cameraSpan(pitch, perspective));
                }
            }
            const auto render = [&](Vegetation::PreviewCache& model, json& target) {
                const auto start = std::chrono::steady_clock::now();
                const float scale = trueScale
                    ? zoom * model.cameraSpan(pitch, perspective) / sharedSpan : zoom;
                const bool capture = &model == &prepared && request["preview"].contains("surface");
                auto pixels = model.render(yaw, scale, !cache, cancel, pitch, perspective,
                                           impostor, atlas, mip, capture);
                if (pixels.empty()) {
                    return false;
                }
                target["preview_ms"] = milliseconds(start, std::chrono::steady_clock::now());
                if (capture) {
                    auto& hits = target["surface_hits"] = json::array();
                    for (const auto& p : request["preview"]["surface"]) {
                        const auto* hit = model.hit(p[0].get<float>(), p[1].get<float>());
                        if (!hit) {
                            hits.push_back(nullptr);
                        } else {
                            const bool bark = hit->slot == Vegetation::Slot::Bark;
                            hits.push_back({{"slot", bark ? "bark" : "leaf"},
                                            {"u", hit->u}, {"v", hit->v}});
                        }
                    }
                }
                target["preview_bytes"] = pixels.size();
                target["preview_format"] = cache ? "rgb24" : "jpeg";
                if (cache) {
                    model.rgb = std::move(pixels);
                    return true;
                }
                const auto encode = [](const std::vector<uint8_t>& bytes) {
                    constexpr char hex[] = "0123456789abcdef";
                    std::string encoded;
                    encoded.reserve(2 * bytes.size());
                    for (uint8_t byte : bytes) {
                        encoded.push_back(hex[byte >> 4]);
                        encoded.push_back(hex[byte & 15]);
                    }
                    return encoded;
                };
                const auto hexStart = std::chrono::steady_clock::now();
                target["jpeg_hex"] = encode(pixels);
                target["hex_ms"] = milliseconds(hexStart, std::chrono::steady_clock::now());
                if (impostor) {
                    const auto tile = model.viewPng();
                    if (tile.empty()) {
                        return false;
                    }
                    target["impostor"] = {{"index", model.viewIndex},
                                          {"mip", mip}, {"tile_px", model.card(model.viewIndex).size},
                                          {"views", Vegetation::PreviewCache::directions},
                                          {"span_m", model.cardSpan / 0.92f},
                                          {"png_hex", encode(tile)}};
                    if (atlas) {
                        const auto sheet = model.atlasPng();
                        if (sheet.empty()) {
                            return false;
                        }
                        using Cache = Vegetation::PreviewCache;
                        std::array<float, 3> centre{};
                        for (size_t k = 0; k < centre.size(); ++k) {
                            centre[k] = (model.boundsMin[k] + model.boundsMax[k]) * 0.5f;
                        }
                        target["impostor"]["atlas"] = {
                            {"columns", Cache::atlasColumns}, {"rows", Cache::atlasRows},
                            {"tile_px", Cache::tileSize >> mip}, {"yaw_step", Cache::directionStep},
                            {"center_m", centre}, {"png_hex", encode(sheet)}};
                    }
                }
                return true;
            };
            if (!render(prepared, done) ||
                (!reference.is_null() && !render(pinned, done["reference"]))) {
                return refuse("preview", "Preview cancelled or image encoding failed", out);
            }
            if (!reference.is_null()) {
                done["pair_ms"] = milliseconds(begin, std::chrono::steady_clock::now());
            }
        }
        out = std::move(done);
        return Result::success();
    }

    Vegetation::AssetRequest target;
    target.directory = folder();
    if (target.directory.empty()) return refuse({}, "The asset library folder was not found", out);
    target.name = request.contains("name") ? request["name"].get<std::string>() : std::string();
    if (target.name.empty()) target.name = species + " " + std::to_string(static_cast<int64_t>(recipe.seed));
    target.stem = Vegetation::assetStem(target.name);
    target.overwrite = request.contains("overwrite") && request["overwrite"].get<bool>();
    if (cancel && cancel->load()) {
        return refuse({}, "Cancelled", out);
    }
    std::lock_guard guard(recovery::library);
    fs::path backup;
    const auto sidecar = target.directory / (target.stem + ".recipe.json");
    try {
        backup = recovery::vault(target.directory) / sidecar.filename();
        if (!target.overwrite && (recovery::present(backup) || recovery::present(sidecar))) {
            return refuse("name", "Recipe already exists. Repair it or choose another name.", out);
        }
        if (target.overwrite && recovery::present(sidecar)) {
            recovery::archive(backup, recovery::document(sidecar));
        }
    } catch (const std::exception& error) {
        return refuse("backup", error.what(), out);
    }
    const Vegetation::AssetInfo info = Vegetation::writeAsset(plant, target);
    if (!info.ok()) {
        const bool nameFault = info.error.rfind("name: ", 0) == 0;
        return refuse(nameFault ? "name" : "", nameFault ? info.error.substr(6) : info.error, out);
    }
    done["asset"] = relativePath(info.path);
    try {
        recovery::archive(backup, recovery::document(sidecar), target.overwrite);
        done["backup_path"] = recovery::utf8(backup);
        done["asset_path"] = recovery::utf8(info.path);
    } catch (const std::exception& error) {
        return refuse("backup", std::string("Asset saved but backup failed. ") + error.what(), out);
    }
    done["name"] = target.name;
    done["stats"]["file_bytes"] = info.bytes;
    done["stats"]["write_ms"] = milliseconds(built, std::chrono::steady_clock::now());
    out = std::move(done);
    return Result::success();
}

Result vegetationPublish() {
    FoliageAssets::catalog(true);
    ui.rescanAssetLibrary();
    return Result::success();
}

Result vegetationAddToScene(const std::string& asset, const Vec3& position, json& out) {
    if (!g_ctx) return notBound();
    fs::path path;
    if (const Result r = locate(asset, path); !r.ok) return refuse("asset", r.error.substr(7), out);
    const std::vector<std::string> listed = listObjects();
    const std::set<std::string> before(listed.begin(), listed.end());
    if (const Result r = importModel(path.string()); !r.ok) return r;
    json names = json::array();
    for (const std::string& name : listObjects()) {
        if (before.count(name)) continue;
        names.push_back(name);
        Matrix4x4 transform = Matrix4x4::identity();
        if (const Result r = getObjectTransform(name, transform); !r.ok) return r;
        transform.m[0][3] += position.x;
        transform.m[1][3] += position.y;
        transform.m[2][3] += position.z;
        if (const Result r = setObjectTransform(name, transform); !r.ok) return r;
    }
    if (names.empty()) return Result::fail("The plant was imported but no new object appeared: " + asset);
    out = {{"objects", std::move(names)}};
    return Result::success();
}

} // namespace rtapi
