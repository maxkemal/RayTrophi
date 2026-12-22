#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

// Compiles a short text description into one closed triangle mesh.
//
// This layer knows nothing about the scene, the UI or the GPU: text in, plain arrays and a report
// out. The text is the model. There is no other stored representation, so changing a model means
// changing lines and building again. Nothing here throws; every failure is an Error with a line.
// Plan and rules: docs/dev/SEMANTIC_GEOMETRY_COMPILER.md
namespace ModelGen {

struct Error {
    int line = 0; // 1-based; 0 when the problem is not tied to a line
    std::string message;
    std::string hint; // a valid value or the accepted choices, when known
};

enum class Quality { Mobile, Game, Cinematic };
bool parseQuality(const std::string& text, Quality& out);
const char* qualityName(Quality quality);

struct Mesh {
    std::vector<float> positions; // metres, xyz
    std::vector<float> normals;   // xyz
    std::vector<float> uvs;       // box projection, one unit per metre
    std::vector<uint16_t> parts;  // per vertex index into Output::parts
    std::vector<uint32_t> indices;
};

struct Material {
    std::string existing; // name of a scene material; empty when defined inline
    std::array<float, 3> color{0.6f, 0.6f, 0.6f};
    float roughness = 0.5f;
    float metallic = 0.0f;
    float glass = 0.0f; // 1 lets light through
};

struct Part {
    std::string name;
    std::string op;
    int line = 0;
    bool cut = false; // a "cut" line: owns the surfaces it left behind, adds no material
    std::array<double, 3> min{}, max{}; // model units, before cuts by other parts
    size_t triangles = 0;               // triangles that survive in the final mesh
    int material = 0;                   // index into Output::materials
    std::vector<std::string> anchors;
};

struct Output {
    std::string name;
    std::string unit;
    double metresPerUnit = 1.0;
    double tolerance = 0.0; // model units
    Quality quality = Quality::Game;
    std::array<double, 3> min{}, max{}; // model units
    double volume = 0.0;                // cubic model units
    int throughHoles = 0;               // genus of the surface
    std::vector<Part> parts;
    std::vector<Material> materials; // [0] is the default
    std::vector<std::string> warnings;
    Mesh mesh;
};

bool build(const std::string& source, Quality quality, Output& out, Error& error);

// Replaces statements by name ("fins = ..." replaces "fins", its "-" lines included unless the
// patch leaves them out on purpose), adds new ones, and removes "del name".
bool patch(const std::string& source, const std::string& lines, std::string& out, Error& error);

// A variable the text offers for adjustment:  let d=80  #: Outer diameter | 20..500 [int]
// Its range is checked by every build, and may use variables defined above it.
struct Parameter {
    std::string name;
    std::string label;
    double value = 0;
    double min = 0, max = 0;
    bool whole = false;
};

// What a text says about itself, read without building it. "# title:", "# about:" and "# tags:"
// comment lines are optional.
struct Header {
    std::string name, unit;
    std::string title, about, tags;
    std::vector<Parameter> parameters;
};
bool readHeader(const std::string& source, Header& out, Error& error);

// Writes new parameter values into the text. A value outside its range is an error; with `clamp`
// it is moved into range. Parameters that are not named keep their value but follow a range that
// moved, and are then listed in `adjusted`.
bool setParameters(const std::string& source, const std::map<std::string, double>& values, bool clamp, std::string& out,
                   std::vector<std::string>& adjusted, Error& error);
// The same text under another model name.
bool renameModel(const std::string& source, const std::string& name, std::string& out, Error& error);

// Empty topic: the whole language on one page. Otherwise one operator.
bool help(const std::string& topic, std::string& out);

// Contact sheet of flat-coloured parts, drawn on the CPU. Independent of the viewport on purpose:
// it needs no camera, no accumulation and no scene, so it cannot disturb what the user looks at.
bool renderSheet(const Output& model, const std::vector<std::string>& views, int cell,
                 std::vector<uint8_t>& rgb, int& width, int& height, std::string& error);
const char* partColorName(size_t part);

} // namespace ModelGen
