#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace Fauna {

enum class Clip : uint8_t { Idle, Walk, Run, Graze, Rest, Alert, Fly, Glide, Swim, Count };
inline constexpr size_t clipCount = static_cast<size_t>(Clip::Count);
inline constexpr std::array<const char*, clipCount> clipNames{
    "idle", "walk", "run", "graze", "rest", "alert", "fly", "glide", "swim"
};

struct BakeSettings {
    // Optional render bake output. Standalone importers still receive the full reference poses.
    std::vector<uint32_t>* skinWords = nullptr;
    unsigned fps = 30;
    bool authoredLod = false;
    bool preferCompactSkin = false;
    bool insect = false;
    float scale = 1.f; // source units to metres
    std::array<std::string, clipCount> source{}; // empty = canonical name
    // Set to a canonical name only when the requested clip may be absent.
    std::array<std::string, clipCount> fallback{};
    std::array<float, clipCount> strideM{}; // required for authored walk/run
};

struct PoseVertex {
    float position[3], normal[3];
};
struct SurfaceVertex {
    float color[4], uv[2];
};
static_assert(sizeof(PoseVertex) == 24 && sizeof(SurfaceVertex) == 24);

struct Slice {
    uint32_t first, count, material;
};
struct Detail {
    std::vector<uint32_t> indices;
    std::vector<Slice> slices;
};
struct ClipRange {
    uint32_t firstFrame = 0, frames = 0;
    float seconds = 0, strideM = 0;
    Clip resolved = Clip::Count;
};
struct CreatureModel {
    std::vector<SurfaceVertex> surface;
    std::vector<float> roughness;
    std::vector<float> furMetres;
    std::vector<uint32_t> materialOffsets;
    std::vector<uint32_t> textureWords; // shared material headers and RGBA8 mip chains
    std::vector<PoseVertex> poses; // [absolute frame][surface vertex], no duplicate loop end
    std::array<Detail, 3> detail;
    std::array<ClipRange, clipCount> clips{};
    float low[3]{}, high[3]{}; // union over all sampled poses in metres

    uint64_t payloadBytes() const;
};

// On failure, error names the offending field and the previous model stays valid.
bool bakeCreature(const std::string& path, const BakeSettings& settings,
                  CreatureModel& out, std::string& error);

namespace Render {
enum class CreatureKind : uint8_t;
}
enum class AnimalAct : uint8_t;
enum class BirdState : uint8_t;
enum class BirdAction : uint8_t;
enum class FishState : uint8_t;

struct CreatureMotion {
    Render::CreatureKind kind{};
    AnimalAct animal{};
    BirdState bird{};
    BirdAction birdAction{};
    FishState fish{};
    Clip insect = Clip::Fly;
    float wingCycles = 0;
    float speedMps = 0;
    float travelledM = 0; // actual path length since previous update, not speed * dt
    float dt = 0;
    float initialPhase = 0; // normalized cycles, only read on first update
    float strideM = 0; // optional simulation distance per gait cycle in model space
    bool birdPoseDriven = false;
    float flapPower = 0;
    float wingFold = 0;
    float tailFan = 0;
    float legsDown = 0;
    float headYaw = 0;
    float headPitch = 0;
};

struct FramePair {
    uint32_t first = 0, second = 0;
    float mix = 0;
};
struct PoseSelection {
    FramePair from, to;
    float blend = 1;
};

// One per stable entity, reset on model replacement. No allocations or mesh reads.
struct PoseCursor {
    Clip from = Clip::Count, to = Clip::Count;
    float fromPhase = 0, phase = 0, elapsed = 0;
};

bool selectPose(const CreatureModel& model, const CreatureMotion& motion,
                PoseCursor& cursor, PoseSelection& pose) noexcept;

} // namespace Fauna
