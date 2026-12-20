// Compares the C++ vegetation primitives and recipe with upstream reference values.
// Built and run by scripts/vegetation/run_primitives_test.ps1.
#include "Vegetation/PttColor.h"
#include "Vegetation/PttCurve.h"
#include "Vegetation/PttNoise.h"
#include "Vegetation/PttRandom.h"
#include "Vegetation/VegetationBuild.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <sstream>

using namespace Vegetation;
using namespace Vegetation::Ptt;

namespace {

int failures = 0;

void fail(const std::string& what) {
    if (++failures <= 20) std::printf("FAIL %s\n", what.c_str());
}

uint64_t ulps(double a, double b) {
    if (a == b || (std::isnan(a) && std::isnan(b))) return 0;
    if (!std::isfinite(a) || !std::isfinite(b)) return (std::numeric_limits<uint64_t>::max)();
    const auto ordered = [](double v) {
        int64_t i = 0;
        std::memcpy(&i, &v, sizeof(i));
        return i < 0 ? (std::numeric_limits<int64_t>::min)() - i : i;
    };
    const int64_t x = ordered(a), y = ordered(b);
    return x > y ? static_cast<uint64_t>(x) - static_cast<uint64_t>(y)
                 : static_cast<uint64_t>(y) - static_cast<uint64_t>(x);
}

struct Stat {
    size_t values = 0, different = 0;
    uint64_t maxUlps = 0;
    double maxAbs = 0.0;
};
std::map<std::string, Stat> stats;

// tolerance 0 demands identical values.
void compare(const std::string& kind, const std::string& line, const std::vector<double>& actual,
             const std::vector<double>& expected, double tolerance) {
    if (actual.size() != expected.size()) return fail(kind + " count: " + line.substr(0, 160));
    Stat& stat = stats[kind];
    for (size_t i = 0; i < actual.size(); ++i) {
        ++stat.values;
        const uint64_t u = ulps(actual[i], expected[i]);
        if (!u) continue;
        const double d = std::fabs(actual[i] - expected[i]);
        ++stat.different;
        stat.maxUlps = (std::max)(stat.maxUlps, u);
        stat.maxAbs = (std::max)(stat.maxAbs, d);
        if (!(d <= tolerance)) {
            char text[160];
            std::snprintf(text, sizeof(text), " [%zu] got %.17g want %.17g: ", i, actual[i], expected[i]);
            fail(kind + text + line.substr(0, 120));
        }
    }
}

double parse(const std::string& token) { return std::strtod(token.c_str(), nullptr); }

double mathCall(const std::string& name, const std::vector<double>& a) {
    if (name == "sin") return std::sin(a[0]);
    if (name == "cos") return std::cos(a[0]);
    if (name == "exp") return std::exp(a[0]);
    if (name == "asin") return std::asin(a[0]);
    if (name == "acos") return std::acos(a[0]);
    if (name == "atan2") return std::atan2(a[0], a[1]);
    if (name == "pow") return std::pow(a[0], a[1]);
    if (name == "hypot") return a.size() == 2 ? jsHypot(a[0], a[1]) : jsHypot(a[0], a[1], a[2]);
    return std::numeric_limits<double>::quiet_NaN();
}

bool primitive(const std::string& line) {
    std::istringstream stream(line);
    std::string kind, token, text;
    stream >> kind;
    std::vector<double> in, want, got;
    while (stream >> token && token != "=") {
        if ((kind == "math" || kind == "colour") && text.empty()) text = token;
        else in.push_back(parse(token));
    }
    while (stream >> token) want.push_back(parse(token));

    double tolerance = 0.0;
    std::string label = kind;
    if (kind == "rng") {
        Random rng(in[0]);
        for (size_t i = 0; i < want.size(); ++i) got.push_back(rng());
        if (rng.draws() != want.size()) fail("rng draw count");
    } else if (kind == "rngskip") {
        Random rng(in[0]);
        for (int i = 0; i < static_cast<int>(in[1]); ++i) rng();
        got.push_back(rng());
    } else if (kind == "noise" || kind == "cells") {
        static std::map<double, std::unique_ptr<NoiseSource>> sources;
        auto& source = sources[in[0]];
        if (!source) source = std::make_unique<NoiseSource>(in[0]);
        const int w = static_cast<int>(in[3]), h = static_cast<int>(in[4]);
        got.push_back(kind == "noise" ? source->noise(in[1], in[2], w, h) : source->cells(in[1], in[2], w, h));
    } else if (kind == "curve") {
        std::vector<Vec3> points;
        for (size_t i = 2; i + 2 < in.size(); i += 3) points.push_back({in[i], in[i + 1], in[i + 2]});
        for (const Vec3& p : catmullRomPoints(points, static_cast<int>(in[1]))) got.insert(got.end(), {p.x, p.y, p.z});
        tolerance = 1e-12;
    } else if (kind == "colour") {
        Color c = colorFromHex(text);
        got = {c.r, c.g, c.b};
        c.convertLinearToSRGB();
        got.insert(got.end(), {c.r, c.g, c.b});
        tolerance = 1e-14;
    } else if (kind == "rotate") {
        Vec3 v{in[0], in[1], in[2]};
        v.applyAxisAngle({in[3], in[4], in[5]}, in[6]);
        got = {v.x, v.y, v.z};
        tolerance = 1e-14;
    } else if (kind == "normalize") {
        Vec3 v{in[0], in[1], in[2]};
        v.normalize();
        got = {v.x, v.y, v.z};
    } else if (kind == "round") {
        got.push_back(jsRound(in[0]));
    } else if (kind == "u8clamp") {
        got.push_back(toUint8Clamped(in[0]));
    } else if (kind == "u8") {
        got.push_back(toUint8(in[0]));
    } else if (kind == "math") {
        got.push_back(mathCall(text, in));
        label += " " + text;
        // hypot is ported code and must match; the rest measures the C runtime.
        if (text != "hypot") tolerance = 4.0 * std::numeric_limits<double>::epsilon() * (std::max)(std::fabs(want[0]), 1e-300);
    } else {
        fail("unknown record: " + line.substr(0, 80));
        return false;
    }
    compare(label, line, got, want, tolerance);
    return true;
}

RecipeValue value(const std::string& type, const std::string& text) {
    if (type == "null") return nullptr;
    if (type == "boolean") return text == "true";
    if (type == "number") return parse(text);
    return text;
}

void recipeCase(const RecipeInput& input, const std::string& expected, int indent, const std::string& name) {
    Recipe recipe;
    std::string error;
    const bool ok = makeRecipe(input, recipe, error);
    ++stats["recipe"].values;
    if (expected.empty() ? ok : !ok) {
        fail(name + (ok ? ": accepted, upstream rejects it" : ": rejected: " + error));
    } else if (!ok) {
        if (error.empty()) fail(name + ": no error text");
    } else if (toJson(recipe, indent) != expected) {
        const std::string actual = toJson(recipe, indent);
        size_t i = 0;
        while (i < actual.size() && i < expected.size() && actual[i] == expected[i]) ++i;
        const size_t from = i > 30 ? i - 30 : 0;
        fail(name + ": got ..." + actual.substr(from, 80) + " want ..." + expected.substr(from, 80));
    }
}

// Inputs upstream accepts or ignores and this port refuses on purpose.
void deviations() {
    const std::pair<const char*, RecipeInput> cases[] = {
        {"no species", {{"seed", 1.0}}},
        {"unported species", {{"species", std::string("Silver Birch")}}},
        {"unknown field", {{"species", std::string("English Oak")}, {"heigth", 12.0}}},
        {"foreign leaves", {{"species", std::string("English Oak")}, {"leafSource", std::string("Red Maple")}}},
        {"growth", {{"species", std::string("English Oak")}, {"growth", true}}},
    };
    for (const auto& [name, input] : cases) {
        Recipe recipe;
        recipe.species = "untouched";
        std::string error;
        ++stats["deviation"].values;
        if (makeRecipe(input, recipe, error) || error.empty() || recipe.species != "untouched")
            fail(std::string("deviation not refused: ") + name);
    }
}

void dropCarriageReturn(std::string& text) {
    text.erase(std::remove(text.begin(), text.end(), '\r'), text.end());
}

} // namespace

int main(int argc, char** argv) {
    const std::string folder = argc > 1 ? argv[1] : "tests/vegetation_fixtures";

    std::ifstream file(folder + "/primitives.txt");
    if (!file) {
        std::printf("FAIL cannot open %s/primitives.txt\n", folder.c_str());
        return 1;
    }
    std::string line;
    RecipeInput input;
    size_t recipes = 0;
    while (std::getline(file, line)) {
        dropCarriageReturn(line);
        if (line.empty() || line[0] == '#') continue;
        if (line == "recipe") {
            input.clear();
            input.emplace_back("species", std::string("English Oak"));
        } else if (line.rfind("in ", 0) == 0) {
            const size_t a = line.find(' ', 3), b = line.find(' ', a + 1);
            input.emplace_back(line.substr(a + 1, b - a - 1), value(line.substr(3, a - 3), line.substr(b + 1)));
        } else if (line == "error" || line.rfind("out ", 0) == 0) {
            recipeCase(input, line == "error" ? std::string() : line.substr(4), 0, "recipe " + std::to_string(++recipes));
        } else {
            primitive(line);
        }
    }

    std::ifstream oak(folder + "/oak_seed1.recipe.json", std::ios::binary);
    std::string expected((std::istreambuf_iterator<char>(oak)), std::istreambuf_iterator<char>());
    dropCarriageReturn(expected);
    if (expected.empty()) fail("cannot read oak_seed1.recipe.json");
    else recipeCase({{"species", std::string("English Oak")}, {"seed", 1.0}}, expected, 2, "oak_seed1.recipe.json");
    deviations();

    // A truncated reference file must not pass.
    for (const char* kind : {"rng", "rngskip", "noise", "cells", "curve", "colour", "rotate", "normalize", "round",
                             "u8clamp", "u8", "math sin", "math cos", "math exp", "math atan2", "math asin",
                             "math acos", "math pow", "math hypot", "recipe", "deviation"})
        if (!stats.count(kind) || !stats[kind].values) fail(std::string("no reference values for ") + kind);

    std::printf("%-12s %8s %10s %9s %12s\n", "kind", "values", "different", "max ulps", "max abs");
    for (const auto& [kind, s] : stats)
        std::printf("%-12s %8zu %10zu %9llu %12.3g\n", kind.c_str(), s.values, s.different,
                    static_cast<unsigned long long>(s.maxUlps), s.maxAbs);
    std::printf(failures ? "FAILED: %d\n" : "ALL PASSED\n", failures);
    return failures ? 1 : 0;
}
