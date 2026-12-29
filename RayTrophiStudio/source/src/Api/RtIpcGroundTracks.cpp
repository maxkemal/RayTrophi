#include "Api/RtApiTerrain.h"
#include "json.hpp"
#include <functional>
#include <string>

struct UIContext;
using RtIpcGroundTracksEnqueue =
    std::function<nlohmann::json(std::function<nlohmann::json(UIContext&)>)>;

bool dispatchGroundTracksIpc(const std::string& method,
                             const nlohmann::json& params,
                             const RtIpcGroundTracksEnqueue& enqueue,
                             nlohmann::json& out) {
    using json = nlohmann::json;
    if (method == "terrain.tracks.get") {
        out = enqueue([](UIContext&) {
            std::string body;
            const auto r = rtapi::getTerrainTracks(body);
            return r.ok ? json::parse(body) : json{{"__error", r.error}, {"code", r.error}};
        });
        return true;
    }
    if (method == "terrain.tracks.set") {
        const std::string raw = params.is_object() ? params.dump() : std::string("{}");
        out = enqueue([raw](UIContext&) {
            std::string body;
            const auto r = rtapi::setTerrainTracks(raw, body);
            return r.ok ? json::parse(body) : json{{"__error", r.error}, {"code", r.error}};
        });
        return true;
    }
    if (method == "terrain.tracks.clear") {
        out = enqueue([](UIContext&) {
            std::string body;
            const auto r = rtapi::clearTerrainTracks(body);
            return r.ok ? json::parse(body) : json{{"__error", r.error}, {"code", r.error}};
        });
        return true;
    }
    if (method == "terrain.tracks.stats") {
        out = enqueue([](UIContext&) {
            std::string body;
            const auto r = rtapi::statsTerrainTracks(body);
            return r.ok ? json::parse(body) : json{{"__error", r.error}, {"code", r.error}};
        });
        return true;
    }
    return false;
}
