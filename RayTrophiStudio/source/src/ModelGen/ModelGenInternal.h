#pragma once

#include "ModelGen/ModelGen.h"
#include "manifold/manifold.h"

#include <functional>
#include <map>
#include <string>
#include <vector>

namespace ModelGen {

namespace la = linalg;
using manifold::Manifold;
using manifold::mat3x4;
using manifold::vec2;
using manifold::vec3;
using vec4 = manifold::vec4;

constexpr double kPi = 3.14159265358979323846;

struct Statement {
    int line = 0;
    std::string name;
    std::string op;
    std::vector<std::string> args;           // positional
    std::map<std::string, std::string> keys; // key=value
    bool keep = false;                       // "& op ..." line: only the overlap with this stays
    bool cut = false;                        // "cut name = ...": removed from earlier parts
    std::vector<Statement> cuts;             // "- op ..." and "& op ..." lines, for this part only
};

struct MaterialLine {
    int line = 0;
    std::vector<std::string> parts;
    Material material;
};

struct Program {
    std::string name;
    std::string unit = "m";
    double metresPerUnit = 1.0;
    std::map<std::string, double> variables;
    std::vector<Parameter> parameters;
    std::vector<Statement> parts;
    std::vector<MaterialLine> materials;
};

bool parse(const std::string& source, Program& out, Error& error);
bool evaluate(const std::string& expression, const std::map<std::string, double>& variables, double& out,
              std::string& why);
// Splits at commas that are not inside parentheses.
std::vector<std::string> splitTop(const std::string& text);
// Short decimal text with a point in every locale.
std::string format(double value);

// Right-handed frame: y points out of the surface, on vertical faces z points up the part.
struct Frame {
    vec3 x{1, 0, 0}, y{0, 1, 0}, z{0, 0, 1}, origin{0, 0, 0};
    mat3x4 matrix() const { return mat3x4(x, y, z, origin); }
};
Frame operator*(const mat3x4& m, const Frame& f);

struct Tessellation {
    double tolerance = 0.0; // 0: coarse pass that only measures the model
    int minCircle = 8;
    int minCorner = 1; // segments of a 90 degree rounded corner
    int circle(double radius) const;
    int corner(double radius, double angle) const;
};

struct Shape {
    Manifold solid;
    std::map<std::string, Frame> anchors;
    // Round parts: "side(angle, height)" on a cone frustum around local y.
    bool round = false;
    double radiusLow = 0, radiusHigh = 0, yLow = 0, yHigh = 0;
    Frame axis; // carries the frustum frame through placement
};

struct OpInfo {
    const char* name;
    const char* usage;
    const char* summary;
    const char* keys; // comma separated operator keys, without the placement keys
    const char* anchors;
};
const std::vector<OpInfo>& operators();
extern const char* const kPlacementKeys;

struct Context {
    const Program& program;
    Tessellation tess;
    Error& error;
    std::map<std::string, Shape> placed;

    bool fail(const Statement& s, const std::string& message, const std::string& hint = {}) const;
    bool number(const Statement& s, const std::string& text, const char* what, double& out) const;
    bool key(const Statement& s, const char* name, double& out, bool& present) const;
    bool vector(const Statement& s, const std::string& text, const char* what, vec3& out) const;
};

// Builds the operator's solid in its own frame.
bool makeShape(Context& ctx, const Statement& s, Shape& out);
// Drill body for "hole": surface at y = 0, material below.
bool makeHole(Context& ctx, const Statement& s, double through, Shape& out);

} // namespace ModelGen
