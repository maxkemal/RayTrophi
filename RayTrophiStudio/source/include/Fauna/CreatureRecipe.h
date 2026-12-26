#pragma once

#include "Fauna/CreatureModel.h"
#include "json.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

// Creature Studio contract (docs/dev/CREATURE_STUDIO_PLAN.md); owner: Claude.
// A recipe is a short text: body plan + seed + the parameters that differ from the defaults.
// A family turns it into a skinned source with three details and named clips. That source enters
// the same bake as a GLB, so raster, shadow, RT, the disk cache and pose selection stay as they are.
//
// Rules every family keeps:
//  - Metres, +Y up, +Z forward, +X the animal's left. Feet of the rest pose touch y = 0; a fish
//    or a flying-only body is centred on the origin.
//  - Same recipe, generator version and build: same bytes. Random numbers from LiveWorld::random01
//    only. Another compiler may differ in the last float digits, never in shape or clip timing.
//  - No scene, no renderer, no global state. Runs on a worker thread, never throws.
//  - Unknown or out of range parameters are errors that name the field, never silently clamped.
//  - Torso, neck, head and limb roots are one closed skin (AuthoringKit body surface), not parts
//    pushed into each other. Shells, horns, claws, eyes, feathers and fins may be separate.
//  - The skeleton is built from the parameters, but its roles are the rig system's words
//    (RigAuthoring::RigTemplates.cpp), so the creature can become an editable scene character.
//  - The three details share one skeleton and one set of clips.
//  - At most 4 weights per vertex, sum 1. Clips loop: the last pose is not a copy of the first.
//  - Walk and Run state strideM; a planted foot moves back exactly with the ground.
namespace Fauna::Authoring {

enum class BodyPlan : uint8_t { Arthropod, Fish, Quadruped, Bird, Amphibian, Reptile, Human, Count };
inline constexpr std::array<const char*, static_cast<size_t>(BodyPlan::Count)> planNames{
    "arthropod", "fish", "quadruped", "bird", "amphibian", "reptile", "human"
};

struct Recipe {
    std::string id;       // "animal.hare"; the species id it draws
    BodyPlan plan = BodyPlan::Quadruped;
    std::string preset;   // named start of the family, "" = the family default
    // Other presets of the family with weights: {"cat": 0.3} on preset "wolf" is 0.7 wolf + 0.3 cat.
    // The core blends numbers and colours and passes plain params on; choices come from `preset`.
    nlohmann::json mix = nlohmann::json::object();
    uint64_t seed = 1;    // individual shape inside the species; 1 for the shared model
    nlohmann::json params = nlohmann::json::object(); // only what differs from the preset
    // Parameter IDs locked by the user: preset switches and seed changes preserve them.
    std::vector<std::string> locked;
};

// One row serves the panel, IPC help and validation. The UI invents no ranges of its own.
struct Parameter {
    std::string id, label, group; // group: "Body", "Head", "Legs", "Wings", "Coat", "Motion"
    std::string unit;             // "m", "deg", "" ...
    enum class Type : uint8_t { Number, Integer, Toggle, Colour, Choice } type = Type::Number;
    nlohmann::json fallback;
    double low = 0, high = 1;
    std::vector<std::string> choices;
};

struct SkinVertex {
    float position[3]{}, normal[3]{}, uv[2]{};
    float furMetres = 0;   // GLB TEXCOORD_1.x
    float lightThrough = 0; // GLB TEXCOORD_1.y, thin wing or fin
    uint16_t joint[4]{};
    float weight[4]{};
};

struct Joint {
    std::string name;
    int32_t parent = -1;      // parents come before children
    float position[3]{};      // rest, relative to the parent
    float rotation[4]{0, 0, 0, 1};
    std::string role;         // "pelvis", "left_front_leg.upper"...; "" = helper joint
};

struct JointPose { // relative to the parent, replaces the rest transform
    float position[3]{};
    float rotation[4]{0, 0, 0, 1};
    float scale[3]{1, 1, 1};
};

struct ClipTrack {
    Clip clip = Clip::Idle;
    float seconds = 1;
    float strideM = 0;
    uint32_t frames = 0;
    std::vector<JointPose> poses; // [frame * joints + joint]
};

struct Image {
    uint32_t width = 0, height = 0;
    std::vector<uint8_t> rgba; // sRGB colour, linear alpha
};

struct SkinMaterial {
    std::string name; // "eye" and "horn" never grow fur
    int32_t image = -1;
    float colour[4]{1, 1, 1, 1};
    float roughness = 0.6f;
    bool clear = false; // see-through wing membrane, alpha is coverage
};

struct Level {
    std::vector<SkinVertex> vertices;
    std::vector<uint32_t> indices;
    std::vector<Slice> slices; // one per material used
};

struct CreatureSource {
    std::vector<Joint> joints;
    std::array<Level, 3> levels;
    std::vector<ClipTrack> clips; // Idle is required, Fly for a flying plan, Swim for a fish
    std::vector<SkinMaterial> materials;
    std::vector<Image> images;
};

class Family {
  public:
    virtual ~Family() = default;
    virtual BodyPlan plan() const = 0;
    // Raise when the same recipe gives another creature. Part of the disk cache key.
    virtual uint32_t version() const = 0;
    virtual std::vector<std::string> presets() const = 0;
    virtual std::vector<Parameter> parameters() const = 0;
    // What the preset changes against Parameter::fallback. Data, so presets can be mixed.
    virtual nlohmann::json presetParams(const std::string& /*preset*/) const {
        return nlohmann::json::object();
    }
    // On false `out` is untouched and `error` names the field.
    virtual bool build(const Recipe& recipe, CreatureSource& out, std::string& error) const = 0;
    // Reuse an unchanged skeleton, mesh and animation set on a paint-only change.
    virtual bool repaint(const Recipe& recipe, CreatureSource& out, std::string& error) const {
        return build(recipe, out, error);
    }
};

// Each family defines its own function in src/Fauna/Authoring/<Name>Family.cpp. Codex lists them
// in families() (src/Fauna/Authoring/CreatureRecipe.cpp); a missing one is simply not listed.
const Family& arthropodFamily();
const Family& fishFamily();
const Family& quadrupedFamily();
const Family& birdFamily();
const Family& amphibianFamily();
const Family& reptileFamily();
const Family& humanFamily(); // gate 4
std::span<const Family* const> families();

bool parseRecipe(const nlohmann::json& json, Recipe& out, std::string& error);
nlohmann::json recipeJson(const Recipe& recipe);

// Switch preset while preserving every parameter listed in recipe.locked.
bool switchRecipePreset(const Family& family, Recipe& recipe, const std::string& nextPreset,
                        std::string& error);
// Apply a partial edit patch (id, preset, mix, seed, locked, or individual params)
// while preserving locked parameters on preset switches.
bool applyRecipeSet(const Family& family, Recipe& recipe, const nlohmann::json& set,
                    std::string& error);

// Weights, indices, loops, foot slip and height against the rules above.
bool checkSource(const CreatureSource& source, BodyPlan plan, std::string& error);

// Same result type as bakeCreature(path): the renderer cannot tell a recipe from a file.
bool bakeCreature(const CreatureSource& source, unsigned level, const BakeSettings& settings,
                  CreatureModel& out, std::string& error);
bool writeCreatureGlb(const CreatureSource& source, unsigned level, const std::string& path,
                      std::string& error);

} // namespace Fauna::Authoring
