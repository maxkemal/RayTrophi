#include "InsectSpecies.h"
#include "../ModelSpec.h"

#include "LiveWorld/EntityKey.h"
#include "json.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string_view>

namespace Fauna::Insects {
namespace {

using Json = nlohmann::json;

constexpr float kTwoPi = 6.28318530717958647692f;

bool fail(std::string& error, std::string_view field, std::string_view reason) {
    error.assign(field);
    error.append(": ");
    error.append(reason);
    return false;
}

const Json* requireField(const Json& obj, const char* key, std::string_view prefix,
                         std::string& error) {
    const auto it = obj.find(key);
    if (it == obj.end()) {
        std::string full(prefix);
        if (!full.empty()) {
            full.push_back('.');
        }
        full.append(key);
        fail(error, full, "missing required field");
        return nullptr;
    }
    return &(*it);
}

std::string joinField(std::string_view prefix, std::string_view key) {
    if (prefix.empty()) {
        return std::string(key);
    }
    std::string out(prefix);
    out.push_back('.');
    out.append(key);
    return out;
}

const Json* requireObject(const Json& parent, const char* key, std::string_view prefix,
                          std::string& error) {
    const Json* v = requireField(parent, key, prefix, error);
    if (!v) {
        return nullptr;
    }
    if (!v->is_object()) {
        fail(error, joinField(prefix, key), "expected an object");
        return nullptr;
    }
    return v;
}

bool readBool(const Json& parent, const char* key, std::string_view prefix, bool& out,
              std::string& error) {
    const Json* v = requireField(parent, key, prefix, error);
    if (!v) {
        return false;
    }
    if (!v->is_boolean()) {
        return fail(error, joinField(prefix, key), "expected a boolean");
    }
    out = v->get<bool>();
    return true;
}

bool readString(const Json& parent, const char* key, std::string_view prefix, std::string& out,
                bool allow_empty, std::string& error) {
    const Json* v = requireField(parent, key, prefix, error);
    if (!v) {
        return false;
    }
    if (!v->is_string()) {
        return fail(error, joinField(prefix, key), "expected a string");
    }
    const std::string s = v->get<std::string>();
    if (!allow_empty && s.empty()) {
        return fail(error, joinField(prefix, key), "must not be empty");
    }
    out = s;
    return true;
}

bool readFiniteFloat(const Json& v, std::string_view field, float& out, std::string& error) {
    if (!v.is_number()) {
        return fail(error, field, "expected a number");
    }
    const double d = v.get<double>();
    if (!std::isfinite(d)) {
        return fail(error, field, "must be finite");
    }
    const float f = static_cast<float>(d);
    if (!std::isfinite(f)) {
        return fail(error, field, "overflows float");
    }
    out = f;
    return true;
}

bool readFloat(const Json& parent, const char* key, std::string_view prefix, float& out,
               float min_v, float max_v, std::string& error) {
    const Json* v = requireField(parent, key, prefix, error);
    if (!v) {
        return false;
    }
    const std::string field = joinField(prefix, key);
    float f = 0.0f;
    if (!readFiniteFloat(*v, field, f, error)) {
        return false;
    }
    if (f < min_v || f > max_v) {
        return fail(error, field, "value out of range");
    }
    out = f;
    return true;
}

bool readInt(const Json& parent, const char* key, std::string_view prefix, int64_t& out,
             int64_t min_v, int64_t max_v, std::string& error) {
    const Json* v = requireField(parent, key, prefix, error);
    if (!v) {
        return false;
    }
    const std::string field = joinField(prefix, key);
    if (!v->is_number_integer()) {
        return fail(error, field, "expected an integer");
    }
    const int64_t n = v->get<int64_t>();
    if (n < min_v || n > max_v) {
        return fail(error, field, "integer out of range");
    }
    out = n;
    return true;
}

bool readRangeF(const Json& parent, const char* key, std::string_view prefix, RangeF& out,
                float min_v, float max_v, std::string& error) {
    const Json* v = requireField(parent, key, prefix, error);
    if (!v) {
        return false;
    }
    const std::string field = joinField(prefix, key);
    if (!v->is_array() || v->size() != 2) {
        return fail(error, field, "expected a 2-number array");
    }
    float lo = 0.0f;
    float hi = 0.0f;
    if (!readFiniteFloat((*v)[0], field, lo, error) ||
        !readFiniteFloat((*v)[1], field, hi, error)) {
        return false;
    }
    if (lo < min_v || hi > max_v) {
        return fail(error, field, "value out of range");
    }
    if (lo > hi) {
        return fail(error, field, "min must not exceed max");
    }
    out = {lo, hi};
    return true;
}

bool readRangeI(const Json& parent, const char* key, std::string_view prefix, RangeI& out,
                int32_t min_v, int32_t max_v, std::string& error) {
    const Json* v = requireField(parent, key, prefix, error);
    if (!v) {
        return false;
    }
    const std::string field = joinField(prefix, key);
    if (!v->is_array() || v->size() != 2) {
        return fail(error, field, "expected a 2-integer array");
    }
    if (!(*v)[0].is_number_integer() || !(*v)[1].is_number_integer()) {
        return fail(error, field, "expected integers");
    }
    const int64_t lo = (*v)[0].get<int64_t>();
    const int64_t hi = (*v)[1].get<int64_t>();
    if (lo < min_v || hi > max_v) {
        return fail(error, field, "integer out of range");
    }
    if (lo > hi) {
        return fail(error, field, "min must not exceed max");
    }
    out = {static_cast<int32_t>(lo), static_cast<int32_t>(hi)};
    return true;
}

bool readTrapezoidValue(const Json& v, std::string_view field, Trapezoid& out,
                        bool unit_interval, std::string& error) {
    if (!v.is_array() || v.size() != 4) {
        return fail(error, field, "expected a 4-number array");
    }
    float vals[4] = {};
    for (size_t i = 0; i < 4; ++i) {
        if (!readFiniteFloat(v[i], field, vals[i], error)) {
            return false;
        }
        if (unit_interval && (vals[i] < 0.0f || vals[i] > 1.0f)) {
            return fail(error, field, "values must be in [0, 1]");
        }
    }
    if (!(vals[0] <= vals[1] && vals[1] <= vals[2] && vals[2] <= vals[3])) {
        return fail(error, field, "curve points must be non-decreasing");
    }
    out = {vals[0], vals[1], vals[2], vals[3]};
    return true;
}

bool readTrapezoidList(const Json& parent, const char* key, std::string_view prefix,
                       std::vector<Trapezoid>& out, std::string& error) {
    const Json* v = requireField(parent, key, prefix, error);
    if (!v) {
        return false;
    }
    const std::string field = joinField(prefix, key);
    if (!v->is_array()) {
        return fail(error, field, "expected an array");
    }
    if (v->empty()) {
        return fail(error, field, "must contain at least one window");
    }
    std::vector<Trapezoid> parsed;
    parsed.reserve(v->size());
    for (size_t i = 0; i < v->size(); ++i) {
        Trapezoid t;
        if (!readTrapezoidValue((*v)[i], field, t, true, error)) {
            return false;
        }
        parsed.push_back(t);
    }
    out = std::move(parsed);
    return true;
}

bool readRgb(const Json& parent, const char* key, std::string_view prefix, Vec3& out,
             std::string& error) {
    const Json* v = requireField(parent, key, prefix, error);
    if (!v) {
        return false;
    }
    const std::string field = joinField(prefix, key);
    if (!v->is_array() || v->size() != 3) {
        return fail(error, field, "expected a 3-number RGB array");
    }
    float rgb[3] = {};
    for (size_t i = 0; i < 3; ++i) {
        if (!readFiniteFloat((*v)[i], field, rgb[i], error)) {
            return false;
        }
        if (rgb[i] < 0.0f || rgb[i] > 10.0f) {
            return fail(error, field, "color component out of range");
        }
    }
    out = Vec3(rgb[0], rgb[1], rgb[2]);
    return true;
}

bool parseAttractorKind(std::string_view name, AttractorKind& out) {
    if (name == "flower") {
        out = AttractorKind::Flower;
        return true;
    }
    if (name == "light") {
        out = AttractorKind::Light;
        return true;
    }
    if (name == "shore") {
        out = AttractorKind::Shore;
        return true;
    }
    if (name == "shrub") {
        out = AttractorKind::Shrub;
        return true;
    }
    if (name == "canopy") {
        out = AttractorKind::Canopy;
        return true;
    }
    if (name == "carrion") {
        out = AttractorKind::Carrion;
        return true;
    }
    return false;
}

bool parseFlight(const Json& root, FlightParams& out, std::string& error) {
    const Json* obj = requireObject(root, "flight", "", error);
    if (!obj) {
        return false;
    }
    FlightParams f;
    if (!readRangeF(*obj, "speed_mps", "flight", f.speed_mps, 0.0f, 50.0f, error) ||
        !readRangeF(*obj, "height_m", "flight", f.height_m, 0.0f, 100.0f, error) ||
        !readRangeF(*obj, "wing_hz", "flight", f.wing_hz, 0.0f, 500.0f, error) ||
        !readFloat(*obj, "wing_stroke_rad", "flight", f.wing_stroke_rad, 0.0f, kTwoPi, error) ||
        !readFloat(*obj, "wing_rest_rad", "flight", f.wing_rest_rad, -kTwoPi, kTwoPi, error) ||
        !readRangeF(*obj, "perch_wing_hz", "flight", f.perch_wing_hz, 0.0f, 100.0f, error) ||
        !readFloat(*obj, "perch_wing_stroke_rad", "flight", f.perch_wing_stroke_rad, 0.0f, kTwoPi,
                   error) ||
        !readFloat(*obj, "perch_wing_rest_rad", "flight", f.perch_wing_rest_rad, -kTwoPi, kTwoPi,
                   error) ||
        !readFloat(*obj, "jitter_amp_m", "flight", f.jitter_amp_m, 0.0f, 10.0f, error) ||
        !readFloat(*obj, "jitter_hz", "flight", f.jitter_hz, 0.0f, 50.0f, error) ||
        !readFloat(*obj, "hover_probability", "flight", f.hover_probability, 0.0f, 1.0f, error) ||
        !readRangeF(*obj, "perch_seconds", "flight", f.perch_seconds, 0.0f, 3600.0f, error)) {
        return false;
    }
    out = f;
    return true;
}

bool parseActivity(const Json& root, ActivityParams& out, std::string& error) {
    const Json* obj = requireObject(root, "activity", "", error);
    if (!obj) {
        return false;
    }
    ActivityParams a;
    if (!readTrapezoidList(*obj, "hour", "activity", a.hour, error) ||
        !readTrapezoidList(*obj, "season", "activity", a.season, error)) {
        return false;
    }
    const Json* temp = requireField(*obj, "temperature_k", "activity", error);
    if (!temp || !readTrapezoidValue(*temp, "activity.temperature_k", a.temperature_k, false,
                                     error)) {
        return false;
    }
    if (a.temperature_k.a < 0.0f || a.temperature_k.d > 400.0f) {
        return fail(error, "activity.temperature_k", "kelvin values out of range");
    }
    if (!readFloat(*obj, "rain_max_mm_per_h", "activity", a.rain_max_mm_per_h, 0.0f, 500.0f,
                   error) ||
        !readFloat(*obj, "wind_max_mps", "activity", a.wind_max_mps, 0.0f, 100.0f, error)) {
        return false;
    }
    out = std::move(a);
    return true;
}

bool parseAttraction(const Json& root, AttractionParams& out, std::string& error) {
    const Json* obj = requireObject(root, "attraction", "", error);
    if (!obj) {
        return false;
    }
    const Json* kinds = requireField(*obj, "kinds", "attraction", error);
    if (!kinds) {
        return false;
    }
    if (!kinds->is_array()) {
        return fail(error, "attraction.kinds", "expected an array");
    }
    const Json* weights = requireField(*obj, "weights", "attraction", error);
    if (!weights) {
        return false;
    }
    if (!weights->is_array()) {
        return fail(error, "attraction.weights", "expected an array");
    }
    if (kinds->size() != weights->size()) {
        return fail(error, "attraction.weights", "must match attraction.kinds length");
    }

    AttractionParams a;
    for (size_t i = 0; i < kinds->size(); ++i) {
        if (!(*kinds)[i].is_string()) {
            return fail(error, "attraction.kinds", "expected string entries");
        }
        AttractorKind kind = AttractorKind::Flower;
        const std::string kind_name = (*kinds)[i].get<std::string>();
        if (!parseAttractorKind(kind_name, kind)) {
            return fail(error, "attraction.kinds", "unknown attractor kind");
        }
        float w = 0.0f;
        if (!readFiniteFloat((*weights)[i], "attraction.weights", w, error)) {
            return false;
        }
        if (w < 0.0f || w > 10.0f) {
            return fail(error, "attraction.weights", "value out of range");
        }
        const uint32_t bit = kindBit(kind);
        if ((a.kind_mask & bit) != 0) {
            return fail(error, "attraction.kinds", "duplicate attractor kind");
        }
        a.kind_mask |= bit;
        a.weights[static_cast<size_t>(kind)] = w;
    }

    if (!readFloat(*obj, "absent_factor", "attraction", a.absent_factor, 0.0f, 1.0f, error) ||
        !readFloat(*obj, "max_distance_m", "attraction", a.max_distance_m, 0.0f, 200.0f, error) ||
        !readFloat(*obj, "revisit_penalty", "attraction", a.revisit_penalty, 0.0f, 1.0f, error)) {
        return false;
    }
    out = a;
    return true;
}

bool parseWater(const Json& root, WaterParams& out, std::string& error) {
    const Json* obj = requireObject(root, "water", "", error);
    if (!obj) {
        return false;
    }
    WaterParams w;
    if (!readBool(*obj, "required", "water", w.required, error) ||
        !readFloat(*obj, "max_distance_m", "water", w.max_distance_m, 0.0f, 500.0f, error)) {
        return false;
    }
    if (w.required && w.max_distance_m <= 0.0f) {
        return fail(error, "water.max_distance_m", "must be positive when water.required is true");
    }
    out = w;
    return true;
}

bool parseEscape(const Json& root, EscapeParams& out, std::string& error) {
    const Json* obj = requireObject(root, "escape", "", error);
    if (!obj) {
        return false;
    }
    EscapeParams e;
    if (!readFloat(*obj, "distance_m", "escape", e.distance_m, 0.0f, 50.0f, error) ||
        !readFloat(*obj, "speed_multiplier", "escape", e.speed_multiplier, 1.0f, 10.0f, error) ||
        !readRangeF(*obj, "cooldown_seconds", "escape", e.cooldown_seconds, 0.0f, 120.0f, error) ||
        !readRangeF(*obj, "hide_recovery_seconds", "escape", e.hide_recovery_seconds, 0.0f, 600.0f,
                    error)) {
        return false;
    }
    out = e;
    return true;
}

bool parseBehaviors(const Json& root, BehaviorFlags& out, std::string& error) {
    const Json* obj = requireObject(root, "behaviors", "", error);
    if (!obj) {
        return false;
    }
    BehaviorFlags b;
    if (!readBool(*obj, "wander", "behaviors", b.wander, error) ||
        !readBool(*obj, "perch", "behaviors", b.perch, error) ||
        !readBool(*obj, "swarm", "behaviors", b.swarm, error) ||
        !readBool(*obj, "seek_light", "behaviors", b.seek_light, error) ||
        !readBool(*obj, "flee", "behaviors", b.flee, error) ||
        !readBool(*obj, "hide", "behaviors", b.hide, error)) {
        return false;
    }
    out = b;
    return true;
}

bool parseLook(const Json& root, Look& out, float& glow_pulse_hz, RangeF& scale_range,
               std::string& error) {
    const Json* obj = requireObject(root, "look", "", error);
    if (!obj) {
        return false;
    }
    Look l;
    int64_t pairs = 1;
    float pulse = 0.0f;
    RangeF scale{1.0f, 1.0f};
    if (!readInt(*obj, "wing_pairs", "look", pairs, 0, 2, error)) {
        return false;
    }
    const float minWingLen = (pairs == 0) ? 0.0f : 0.001f;
    const float minWingWid = (pairs == 0) ? 0.0f : 0.0005f;
    if (!readRgb(*obj, "body_color", "look", l.body_color, error) ||
        !readRgb(*obj, "wing_color", "look", l.wing_color, error) ||
        !readRgb(*obj, "wing_edge_color", "look", l.wing_edge_color, error) ||
        !readRgb(*obj, "glow_color", "look", l.glow_color, error) ||
        !readFloat(*obj, "glow_pulse_hz", "look", pulse, 0.0f, 20.0f, error) ||
        !readFloat(*obj, "body_length_m", "look", l.body_length_m, 0.001f, 2.0f, error) ||
        !readFloat(*obj, "body_width_m", "look", l.body_width_m, 0.0005f, 1.0f, error) ||
        !readFloat(*obj, "wing_length_m", "look", l.wing_length_m, minWingLen, 2.0f, error) ||
        !readFloat(*obj, "wing_width_m", "look", l.wing_width_m, minWingWid, 2.0f, error) ||
        !readRangeF(*obj, "scale_range", "look", scale, 0.1f, 5.0f, error)) {
        return false;
    }
    l.wing_pairs = static_cast<uint8_t>(pairs);
    out = l;
    glow_pulse_hz = pulse;
    scale_range = scale;
    return true;
}

} // namespace

float Trapezoid::evaluate(float x) const {
    if (!std::isfinite(x)) {
        return 0.0f;
    }
    if (x < a || x > d) {
        return 0.0f;
    }
    if (x >= b && x <= c) {
        return 1.0f;
    }
    if (x < b) {
        const float span = b - a;
        return span > 0.0f ? std::clamp((x - a) / span, 0.0f, 1.0f) : 1.0f;
    }
    const float span = d - c;
    return span > 0.0f ? std::clamp((d - x) / span, 0.0f, 1.0f) : 1.0f;
}

float evaluateWindows(const std::vector<Trapezoid>& windows, float x) {
    float best = 0.0f;
    for (const Trapezoid& w : windows) {
        best = std::max(best, w.evaluate(x));
    }
    return best;
}

SpeciesInfo InsectSpecies::toInfo() const {
    SpeciesInfo info;
    info.id = id;
    info.name = name;
    info.enabled = enabled;
    info.look = look;
    info.modelSpec = modelSpec;
    return info;
}

bool parseInsectSpecies(const std::string& json_text, InsectSpecies& out, std::string& error) {
    const Json root = Json::parse(json_text, nullptr, false);
    if (root.is_discarded()) {
        return fail(error, "json", "syntax error");
    }
    if (!root.is_object()) {
        return fail(error, "root", "expected a JSON object");
    }

    InsectSpecies parsed;
    int64_t version = 0;
    if (!readInt(root, "schema_version", "", version, 1, 1000, error)) {
        return false;
    }
    if (static_cast<uint32_t>(version) != kSpeciesSchemaVersion) {
        return fail(error, "schema_version", "unsupported version");
    }
    parsed.schema_version = static_cast<uint32_t>(version);

    if (!readString(root, "id", "", parsed.id, false, error) ||
        !readString(root, "name", "", parsed.name, false, error) ||
        !readBool(root, "enabled", "", parsed.enabled, error) ||
        !readFloat(root, "density", "", parsed.density, 0.0f, 100.0f, error) ||
        !readRangeI(root, "group_size", "", parsed.group_size, 1, 64, error)) {
        return false;
    }

    if (!parseFlight(root, parsed.flight, error) ||
        !parseActivity(root, parsed.activity, error) ||
        !parseAttraction(root, parsed.attraction, error) ||
        !parseWater(root, parsed.water, error) ||
        !parseEscape(root, parsed.escape, error) ||
        !parseBehaviors(root, parsed.behaviors, error) ||
        !parseLook(root, parsed.look, parsed.glow_pulse_hz, parsed.scale_range, error)) {
        return false;
    }

    parsed.source_id = LiveWorld::sourceId(parsed.id);
    if (parsed.look.wing_pairs > 0 && parsed.flight.height_m.min < 0.05f) {
        return fail(error, "flight.height_m", "flying species require min >= 0.05");
    }
    ModelSpec spec;
    if (!parseOptionalModelSpec(root, spec, error)) return false;
    if (spec.present) parsed.modelSpec = std::make_shared<ModelSpec>(std::move(spec));
    out = std::move(parsed);
    error.clear();
    return true;
}

bool loadInsectSpeciesFile(const std::string& path, InsectSpecies& out, std::string& error) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        return fail(error, "file", "could not open species file");
    }
    std::ostringstream ss;
    ss << file.rdbuf();
    if (file.fail() && !file.eof()) {
        return fail(error, "file", "could not read species file");
    }
    return parseInsectSpecies(ss.str(), out, error);
}

} // namespace Fauna::Insects
