#include "LedgerIO.h"
#include "LiveWorld/WorldState.h"

#include <charconv>
#include <cmath>
#include <set>
#include <tuple>

namespace LiveWorld {
namespace {
using Json = nlohmann::json;
std::string hexId(uint64_t id) {
    std::string result(16, '0');
    for (int i = 15; i >= 0; --i, id >>= 4) result[i] = "0123456789abcdef"[id & 15];
    return result;
}

bool fields(const Json& row, const std::string& path,
            std::initializer_list<const char*> names, std::string& error) {
    if (!row.is_object()) {
        error = path + ": expected object";
        return false;
    }
    for (auto name : names) {
        if (!row.contains(name)) {
            error = path + "." + name + ": missing";
            return false;
        }
    }
    for (auto it = row.begin(); it != row.end(); ++it) {
        if (std::find(names.begin(), names.end(), it.key()) == names.end()) {
            error = path + "." + it.key() + ": unknown field";
            return false;
        }
    }
    return true;
}

bool real(const Json& value, double& out) {
    if (!value.is_number()) return false;
    out = value.get<double>();
    return std::isfinite(out);
}

bool integer(const Json& v, int64_t low, int64_t high) {
    if (v.is_number_unsigned()) return v.get<uint64_t>() <= static_cast<uint64_t>(high);
    return v.is_number_integer() && v.get<int64_t>() >= low && v.get<int64_t>() <= high;
}

bool parse(const Json& section, WorldState& state, std::string& error) {
    const std::string root = "living_world";
    if (!fields(section, root, {"version", "clock", "items"}, error)) return false;
    auto bad = [&](const std::string& path) {
        error = root + "." + path + ": invalid value";
        return false;
    };
    if (!section["version"].is_number_integer() || section["version"] != 1) return bad("version");
    const auto& c = section["clock"];
    if (!fields(c, root + ".clock", {"seconds","rate","day_fraction","year_fraction"}, error)) {
        return false;
    }
    auto& clock = state.clock;
    if (!real(c["seconds"], clock.seconds) || clock.seconds < 0) return bad("clock.seconds");
    double value;
    if (!real(c["rate"], value) || value < 0 || value > (std::numeric_limits<float>::max)()) {
        return bad("clock.rate");
    }
    clock.rate = static_cast<float>(value);
    for (const auto name : {"day_fraction", "year_fraction"}) {
        if (!real(c[name], value) || value < 0 || static_cast<float>(value) >= 1) {
            return bad(std::string("clock.") + name);
        }
        if (std::string_view(name) == "day_fraction") clock.day_fraction = static_cast<float>(value);
        else clock.year_fraction = static_cast<float>(value);
    }
    if (!section["items"].is_array()) return bad("items");
    std::set<std::tuple<uint64_t, int32_t, int32_t, uint32_t, ChangeKind>> seen;
    size_t index = 0;
    for (const auto& row : section["items"]) {
        const auto path = "items[" + std::to_string(index++) + "]";
        if (!fields(row, root + "." + path, {"key","kind","at_seconds","restore_seconds"}, error)) {
            return false;
        }
        const auto& key = row["key"];
        if (!fields(key, root + "." + path + ".key", {"source","cell","candidate"}, error)) {
            return false;
        }
        Change change;
        auto& k = change.key;
        if (!key["source"].is_string()) return bad(path + ".key.source");
        const auto& text = key["source"].get_ref<const std::string&>();
        const auto end = text.data() + text.size();
        const auto parsed = std::from_chars(text.data(), end, k.source, 16);
        if (text.size() != 16 || parsed.ec != std::errc{} || parsed.ptr != end || !k.valid()) {
            return bad(path + ".key.source");
        }
        const auto& cell = key["cell"];
        if (!cell.is_array() || cell.size() != 2) return bad(path + ".key.cell");
        for (int i = 0; i < 2; ++i) {
            if (!integer(cell[i], INT32_MIN, INT32_MAX)) {
                return bad(path + ".key.cell[" + std::to_string(i) + "]");
            }
        }
        k.cell = {cell[0].get<int32_t>(), cell[1].get<int32_t>()};
        if (!integer(key["candidate"], 0, UINT32_MAX)) return bad(path + ".key.candidate");
        k.candidate = key["candidate"].get<uint32_t>();
        if (!row["kind"].is_string()) return bad(path + ".kind");
        if (row["kind"] == "depleted") change.kind = ChangeKind::Depleted;
        else if (row["kind"] != "removed") return bad(path + ".kind");
        if (!real(row["at_seconds"], change.at_seconds)) return bad(path + ".at_seconds");
        if (!real(row["restore_seconds"], change.restore_seconds)) return bad(path + ".restore_seconds");
        if (!seen.emplace(k.source, k.cell.x, k.cell.z, k.candidate, change.kind).second) {
            return bad(path + ".key");
        }
        state.ledger.record(change);
    }
    return true;
}
} // namespace

void encodeLedger(nlohmann::json& document) {
    const auto& state = worldState();
    const auto& c = state.clock;
    Json items = Json::array();
    for (const auto& change : state.ledger.list()) {
        const auto& k = change.key;
        items.push_back({{"key", {{"source", hexId(k.source)}, {"cell", {k.cell.x, k.cell.z}},
                                  {"candidate", k.candidate}}},
                         {"kind", change.kind == ChangeKind::Removed ? "removed" : "depleted"},
                         {"at_seconds", change.at_seconds}, {"restore_seconds", change.restore_seconds}});
    }
    document["living_world"] = {{"version", 1}, {"items", std::move(items)},
        {"clock", {{"seconds", c.seconds}, {"day_fraction", c.day_fraction},
                   {"year_fraction", c.year_fraction}, {"rate", c.rate}}}};
}

bool decodeLedger(const nlohmann::json& document, std::string& error) {
    error.clear();
    if (!document.is_object()) {
        error = "living_world: expected parent object";
        return false;
    }
    WorldState staged;
    if (document.contains("living_world") && !parse(document["living_world"], staged, error)) {
        return false;
    }
    worldState() = std::move(staged);
    jumpWorldTo(worldState().clock.seconds);
    return true;
}
} // namespace LiveWorld
