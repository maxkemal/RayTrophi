#pragma once

#include "AuthoringKit.h"

#include <functional>

// One closed skin from bone volumes, for bodies with thin limbs. Owner: Claude.
//
// The surface is first extracted on a grid fine enough for the thinnest part, then reduced by
// edge collapse to each level's triangle count. Triangles therefore go where the shape needs
// them: a deer keeps its hooves in all three levels.
//
// Use: list the regions (0 = trunk: pelvis, spine, neck, head in chain order; then one per limb,
// tail or ear), list the parts of each region from root to tip, call creatureSkin, then paintSkin.
namespace Fauna::Authoring::Kit {

struct SkinPart {
    Point a, b;            // rest pose, model space; a == b is a ball
    float radiusA = 0.1f;
    float radiusB = 0.1f;
    uint16_t joint = 0;
    uint16_t region = 0;
    Point flat{0, 1, 0};   // the part is `flatten` times as thick along this direction
    float flatten = 1;     // 0.1..1; ears, paws, a deep but narrow chest
    float fur = 0;         // metres
    float detail = 1;      // >1 keeps more triangles here (face), 0.25..8
    bool muscle = false;   // shapes the body only: not a link of the region's root to tip chain
};

struct SkinRegion {
    std::string name;      // names the part of the body in errors
    float blend = 0.03f;   // metres; how softly its parts and its root join
    Point front{0, 0, 1};  // the texture seam lies on the opposite side; not along the limb
};

struct SkinSettings {
    std::vector<SkinRegion> regions;
    uint32_t material = 0;
    std::array<unsigned, 3> triangles{12000, 3500, 900}; // upper limits, reached within 2%
    bool draft = false; // coarser grid for sliders being dragged, about three times faster
};

struct SkinReport {
    float cell = 0;          // metres, extraction grid
    float uvMetres = 0;      // edge of the square texture in metres of skin
    unsigned fineTriangles = 0;
    int handles = 0;         // 0 for a sound body; >0 means parts touch that should not (thighs)
};

// Appends one closed, weighted surface with a shared texture layout to every level.
// On false `dst` is untouched and `error` names the region or setting.
bool creatureSkin(CreatureSource& dst, std::span<const SkinPart> parts,
                  const SkinSettings& settings, std::string& error,
                  SkinReport* report = nullptr);

struct SkinSample {
    Point position, normal; // rest pose, so left and right match and stripes cross the seam
    uint16_t joint;         // strongest joint
    float fur;
};
struct Paint {
    float r = 1, g = 1, b = 1, a = 1; // sRGB, 0..1
};

// Paints a square image for `material` from its triangles in level 0 and assigns it.
bool paintSkin(CreatureSource& dst, uint32_t material, unsigned size,
               const std::function<Paint(const SkinSample&)>& colour, std::string& error);

} // namespace Fauna::Authoring::Kit
