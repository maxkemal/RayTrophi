#pragma once

#include "MeshEdit/MeshBoolean.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// Ages a mesh from its shape: chipped edges and dents in the geometry, and paint layers that know
// where the edges, corners, tops and bottoms are. Plain arrays only: no scene, no textures, any
// thread. Positions are in metres with +y up. The same input and seed always give the same result.
namespace Wear {

using Mesh = MeshEdit::BooleanMesh;

struct Settings {
    std::string preset = "auto";
    float amount = 0.5f;  // 0 new, 1 very old; scales everything below
    float edges = 1, scratches = 1, rust = 1, dirt = 1, dust = 1, stains = 1; // 0..2
    float chips = 1, dents = 1; // geometry, 0..2
    float relief = 1;     // depth of the painted detail in the normal map, 0..2
    float size = 1;       // of chips, worn borders and scratches, 0.2..5
    uint32_t seed = 1;
    bool separate = false; // one paint layer per effect instead of "Wear" and "Dirt"
};

struct Look { // of one material, linear colour
    std::array<float, 3> color{0.8f, 0.8f, 0.8f};
    float roughness = 0.5f, metallic = 0, transmission = 0;
    std::string name;
    bool textured = false; // the values above are averages of its textures
};

const std::vector<std::string>& presets(); // without "auto"
bool knownPreset(const std::string& name);
// What "auto" means for a material, from its name, colour, metallic and roughness.
std::string presetFor(const Look& look);

struct DamageReport {
    int chips = 0, dents = 0;
    std::vector<std::string> warnings;
};
// `presetOf(material)` decides how much of the damage is chips and how much dents. `fresh` marks the
// vertices of newly broken surfaces. With `keepUvs` only dents are made, because new surfaces have
// no place in an existing texture. Leaves the mesh as it is when nothing can be damaged.
void damage(Mesh& mesh, std::vector<uint8_t>& fresh, const Settings& settings, bool keepUvs,
            const std::vector<std::pair<uint16_t, std::string>>& presetOf, DamageReport& report);

// Whether every triangle of the material has its own place inside 0..1.
bool uvsUsable(const Mesh& mesh, uint16_t material);
// Gives every material its own full 0..1 texture space. `fresh` follows the new vertices.
bool unwrap(Mesh& mesh, std::vector<uint8_t>& fresh, std::string& error);
double materialArea(const Mesh& mesh, uint16_t material);

enum Channel { BaseColor, Normal, Roughness, Metallic, ChannelCount };
using Pixels = std::vector<std::array<uint8_t, 4>>; // row 0 is v = 1; empty when unused
struct Layer {
    std::string name; // starts with kLayerPrefix
    std::array<Pixels, ChannelCount> pixels;
};
inline constexpr const char* kLayerPrefix = "Wear: ";

// Sixteen rays from every point: how much sky is free around it. This is most of the work of painting,
// and the only part that is worth a graphics card.
struct Rays {
    std::vector<float> nodes;     // lo xyz, first (bits), hi xyz, count (bits); count 0: children are first and first + 1
    std::vector<float> triangles; // corner, edge, edge; four floats each
    std::vector<float> points;    // position, turn, normal, 0
    float lift = 0, limit = 0;    // start above the surface; length of a ray
    std::vector<float> open;      // the answer, one per point
    size_t count() const { return points.size() / 8; }
};

// Finds edges and builds the ray tree once, then paints one material at a time.
class Painter {
public:
    Painter(const Mesh& mesh, const std::vector<uint8_t>& fresh, const Settings& settings);
    ~Painter();
    // In three steps, so that the rays can be cast somewhere else: begin, fill rays().open (or call
    // trace), finish.
    struct Canvas;
    std::shared_ptr<Canvas> begin(uint16_t material, const Look& look, int resolution) const;
    Rays& rays(Canvas& canvas) const; // no points when nothing asks for them
    void trace(Canvas& canvas) const; // on the processor
    std::vector<Layer> finish(Canvas& canvas) const;
    std::vector<Layer> paint(uint16_t material, const Look& look, int resolution) const; // all of it

    float detail() const; // width of the worn borders in metres

    struct Probe { float edge, crevice, open; }; // for tests
    Probe probe(const std::array<float, 3>& point, const std::array<float, 3>& normal) const;

private:
    struct Data;
    std::unique_ptr<Data> d;
};

} // namespace Wear
