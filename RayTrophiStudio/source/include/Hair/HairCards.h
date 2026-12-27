#pragma once

#include "Vec2.h"
#include "Vec3.h"

#include <cstdint>
#include <string>
#include <vector>

// Turns a groom into textured ribbons for games: thousands of strands become a few hundred
// alpha-tested cards that draw, cast shadows and ray trace like any other mesh.
// Pure geometry: no scene, no renderer. The scene side is rtapi::bakeHairCards.
namespace Hair {

struct CardStrand {
    std::vector<Vec3> points; // root to tip, at least 2
    Vec3 normal;              // surface normal at the root
    float rootRadius = 0.0005f;
    float tipRadius = 0.0001f;
    uint32_t owner = 0;       // caller's id, e.g. the guide that carries the skin weights
    Vec3 coatColour = Vec3(0.4f, 0.25f, 0.15f); // linear coat_color from fur map
    bool hasCoatColour = false;
};

struct CardSettings {
    uint32_t cards = 600;     // 1..20000
    uint32_t segments = 6;    // 1..32 along each card; a card has 2 * segments triangles
    uint32_t tiles = 8;       // 1..16 different strand pictures side by side in the texture
    uint32_t tileWidth = 64;  // pixels; the image is tiles * tileWidth wide and 4 tiles tall
    float widthScale = 1.15f; // overlap between neighbouring cards, 0.25..4
    Vec3 rootColour = Vec3(0.16f, 0.10f, 0.06f); // sRGB
    Vec3 tipColour = Vec3(0.40f, 0.25f, 0.15f);
    float variation = 0.2f;   // brightness difference between strands, 0..1
    bool undercoatLayer = false; // add wider low-lying base cards to prevent bare skin gaps
    std::vector<Vec3> palette;   // optional fixed linear palette (shared across LODs)
    std::string stripSheetPath;  // optional 4-column grayscale strip sheet (e.g. strip_long.png)
};

struct CardMesh {
    std::vector<Vec3> positions, normals;
    std::vector<Vec2> uvs;       // v = 0 at the root, image row 0
    std::vector<uint32_t> owners; // per vertex, CardStrand::owner of the middle strand
    std::vector<uint32_t> indices; // one-sided winding; the material must be two-sided
    uint32_t imageWidth = 0, imageHeight = 0;
    std::vector<uint8_t> rgba;   // sRGB colour, linear alpha
    std::vector<Vec3> palette;   // linear RGB palette rows stacked vertically in rgba
    uint32_t cards = 0;          // may be below the request: never more cards than strands
    float coverage = 0;          // share of opaque texels at alpha 0.5
};

// On false `out` is untouched and `error` names the field.
bool buildHairCards(const std::vector<CardStrand>& strands, const CardSettings& settings,
                    CardMesh& out, std::string& error);

} // namespace Hair
