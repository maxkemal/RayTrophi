#include "Input/PerceptionState.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <limits>
#include <set>
#include <utility>

#if defined(RT_PLAYER) && defined(_WIN32)
#include "Core/PlayerCardMailbox.h"
#endif

namespace Input {
namespace {

bool isAllowedValue(const std::string &value, const char *const *allowed, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
        if (value == allowed[i]) {
            return true;
        }
    }
    return false;
}

bool readBoolField(const nlohmann::json &input, const char *key, bool &out, std::string &error) {
    if (!input.contains(key)) {
        return true;
    }
    const auto &value = input.at(key);
    if (!value.is_boolean()) {
        error = std::string(key) + " must be a boolean";
        return false;
    }
    out = value.get<bool>();
    return true;
}

bool readIntField(const nlohmann::json &input, const char *key, int lo, int hi, int &out,
                  std::string &error) {
    if (!input.contains(key)) {
        return true;
    }
    const auto &value = input.at(key);
    if (!value.is_number_integer()) {
        error = std::string(key) + " must be an integer in " + std::to_string(lo) + ".." +
                std::to_string(hi);
        return false;
    }
    if (value.is_number_unsigned()) {
        const std::uint64_t raw = value.get<std::uint64_t>();
        if (raw < static_cast<std::uint64_t>(lo) || raw > static_cast<std::uint64_t>(hi)) {
            error = std::string(key) + " must be an integer in " + std::to_string(lo) + ".." +
                    std::to_string(hi);
            return false;
        }
        out = static_cast<int>(raw);
        return true;
    }
    const std::int64_t raw = value.get<std::int64_t>();
    if (raw < static_cast<std::int64_t>(lo) || raw > static_cast<std::int64_t>(hi)) {
        error = std::string(key) + " must be an integer in " + std::to_string(lo) + ".." +
                std::to_string(hi);
        return false;
    }
    out = static_cast<int>(raw);
    return true;
}

bool readNonNegativeDoubleField(const nlohmann::json &input, const char *key, double &out,
                                std::string &error) {
    if (!input.contains(key)) {
        return true;
    }
    const auto &value = input.at(key);
    if (!value.is_number()) {
        error = std::string(key) + " must be a finite number >= 0";
        return false;
    }
    const double parsed = value.get<double>();
    if (!std::isfinite(parsed) || parsed < 0.0) {
        error = std::string(key) + " must be a finite number >= 0";
        return false;
    }
    out = parsed;
    return true;
}

bool readStringField(const nlohmann::json &input, const char *key, std::string &out,
                     std::string &error) {
    if (!input.contains(key)) {
        return true;
    }
    const auto &value = input.at(key);
    if (!value.is_string()) {
        error = std::string(key) + " must be a string";
        return false;
    }
    out = value.get<std::string>();
    return true;
}

bool readEnumField(const nlohmann::json &input, const char *key, const char *const *allowed,
                   std::size_t count, const char *allowed_label, std::string &out,
                   std::string &error) {
    if (!input.contains(key)) {
        return true;
    }
    const auto &value = input.at(key);
    if (!value.is_string()) {
        error = std::string(key) + " must be one of " + allowed_label;
        return false;
    }
    const std::string text = value.get<std::string>();
    if (!isAllowedValue(text, allowed, count)) {
        error = std::string(key) + " must be one of " + allowed_label;
        return false;
    }
    out = text;
    return true;
}

bool readKindsField(const nlohmann::json &input, std::vector<std::string> &out,
                    std::string &error) {
    if (!input.contains("kinds")) {
        return true;
    }
    const auto &value = input.at("kinds");
    if (!value.is_array() || value.size() > 4) {
        error = "kinds must be an array of at most 4 items ('rgb' or 'rgbd')";
        return false;
    }
    std::vector<std::string> parsed;
    parsed.reserve(value.size());
    for (const auto &entry : value) {
        if (!entry.is_string()) {
            error = "kinds entries must be 'rgb' or 'rgbd'";
            return false;
        }
        const std::string kind = entry.get<std::string>();
        if (kind != "rgb" && kind != "rgbd") {
            error = "kinds entries must be 'rgb' or 'rgbd'";
            return false;
        }
        parsed.push_back(kind);
    }
    out = std::move(parsed);
    return true;
}

std::string toLowerAscii(const std::string &text) {
    std::string out;
    out.reserve(text.size());
    for (unsigned char ch : text) {
        out.push_back(static_cast<char>(std::tolower(ch)));
    }
    return out;
}

bool parseStrictIpv4(const std::string &host, std::array<int, 4> &octets) {
    std::size_t start = 0;
    for (int part = 0; part < 4; ++part) {
        const std::size_t dot = host.find('.', start);
        if (part < 3 && dot == std::string::npos) {
            return false;
        }
        if (part == 3 && dot != std::string::npos) {
            return false;
        }
        const std::size_t end = (part < 3) ? dot : host.size();
        const std::size_t len = end - start;
        if (len == 0 || len > 3) {
            return false;
        }
        if (len > 1 && host[start] == '0') {
            return false;
        }
        int value = 0;
        for (std::size_t i = start; i < end; ++i) {
            const char ch = host[i];
            if (ch < '0' || ch > '9') {
                return false;
            }
            value = value * 10 + (ch - '0');
        }
        if (value < 0 || value > 255) {
            return false;
        }
        octets[part] = value;
        start = dot + 1;
    }
    return true;
}

bool isValidIpv6Chars(const std::string &addr) {
    if (addr.empty() || addr.find(':') == std::string::npos) {
        return false;
    }
    if (addr.find(":::") != std::string::npos) {
        return false;
    }
    int double_colons = 0;
    for (std::size_t i = 0; i < addr.size(); ++i) {
        const char ch = addr[i];
        const bool is_hex = (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f');
        if (!is_hex && ch != ':') {
            return false;
        }
        if (ch == ':' && i + 1 < addr.size() && addr[i + 1] == ':') {
            ++double_colons;
            if (double_colons > 1) {
                return false;
            }
        }
    }
    return true;
}

bool isPrivateOrLoopbackHost(const std::string &host) {
    if (host.empty()) {
        return true;
    }
    std::string lower = toLowerAscii(host);
    if (lower == "localhost" || lower == "::1" || lower == "[::1]") {
        return true;
    }

    std::array<int, 4> ip{};
    if (parseStrictIpv4(lower, ip)) {
        if (ip[0] == 127 || ip[0] == 10) {
            return true;
        }
        if (ip[0] == 172 && ip[1] >= 16 && ip[1] <= 31) {
            return true;
        }
        if (ip[0] == 192 && ip[1] == 168) {
            return true;
        }
        if (ip[0] == 169 && ip[1] == 254) {
            return true;
        }
        return false;
    }

    if (lower.size() >= 3 && lower.front() == '[' && lower.back() == ']') {
        lower = lower.substr(1, lower.size() - 2);
    }
    const std::size_t zone_pos = lower.find('%');
    const std::string addr = (zone_pos == std::string::npos) ? lower : lower.substr(0, zone_pos);
    if (zone_pos != std::string::npos) {
        if (zone_pos + 1 >= lower.size()) {
            return false;
        }
        for (std::size_t i = zone_pos + 1; i < lower.size(); ++i) {
            const char ch = lower[i];
            const bool valid_zone = (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') ||
                                    ch == '_' || ch == '-' || ch == '.';
            if (!valid_zone) {
                return false;
            }
        }
    }
    if (addr == "::1") {
        return true;
    }
    if (!isValidIpv6Chars(addr)) {
        return false;
    }
    const std::size_t first_colon = addr.find(':');
    if (first_colon != 4) {
        return false;
    }
    // RFC 4193 ULA (fc00::/7) and RFC 4291 link-local (fe80::/10)
    if (addr[0] == 'f' && (addr[1] == 'c' || addr[1] == 'd')) {
        return true;
    }
    if (addr[0] == 'f' && addr[1] == 'e' &&
        (addr[2] == '8' || addr[2] == '9' || addr[2] == 'a' || addr[2] == 'b')) {
        return true;
    }
    return false;
}

} // namespace

const char *PerceptionState::streamModeName(bool want_skeleton, bool want_card) {
    if (want_skeleton && want_card) {
        return "skeleton_and_card";
    }
    if (want_skeleton) {
        return "skeleton_only";
    }
    if (want_card) {
        return "card_only";
    }
    return "disabled";
}

nlohmann::json PerceptionState::statusJson() const {
    std::lock_guard<std::mutex> lock(mutex_);
#if defined(RT_PLAYER) && defined(_WIN32)
    constexpr int max_cards = AppRuntime::PlayerCardMailbox::kMaxCards;
#else
    constexpr int max_cards = 0;
#endif
    return nlohmann::json{
        {"want_skeleton", state_.want_skeleton},
        {"want_card", state_.want_card},
        {"stream_mode", streamModeName(state_.want_skeleton, state_.want_card)},
        {"card_max_side", state_.card_max_side},
        {"card_fps", state_.card_fps},
        {"representation", state_.representation},
        {"topology", state_.topology},
        {"connected", state_.connected},
        {"camera_count", state_.camera_count},
        {"kinds", state_.kinds},
        {"has_depth", state_.has_depth},
        {"supports_card", state_.supports_card},
        {"hero_camera_id", state_.hero_camera_id},
        {"remote_host", state_.remote_host},
        {"skeleton_fps", state_.skeleton_fps},
        {"card_fps_actual", state_.card_fps_actual},
        {"cards", {{"max_cards", max_cards},
                   {"active_track_ids", active_card_tracks_},
                   {"drawn_track_ids", drawn_card_tracks_}}},
        {"privacy", {{"local_lan_only", true}, {"recording_disabled", true}}},
    };
}

void PerceptionState::setActiveCardTracks(std::vector<int> ids) {
    std::lock_guard<std::mutex> lock(mutex_);
    active_card_tracks_ = std::move(ids);
    drawn_card_tracks_.erase(
        std::remove_if(drawn_card_tracks_.begin(), drawn_card_tracks_.end(), [this](int id) {
            return std::find(active_card_tracks_.begin(), active_card_tracks_.end(), id) ==
                   active_card_tracks_.end();
        }),
        drawn_card_tracks_.end());
}

void PerceptionState::setDrawnCardTracks(std::vector<int> ids) {
    std::lock_guard<std::mutex> lock(mutex_);
    drawn_card_tracks_ = std::move(ids);
}

bool PerceptionState::applyStreams(const nlohmann::json &config, std::string &error) {
    if (!config.is_object()) {
        error = "perception streams config must be an object";
        return false;
    }
    static const std::set<std::string> known_keys = {
        "want_skeleton",  "want_card",      "card_max_side",   "card_fps",
        "representation", "topology",       "connected",       "camera_count",
        "kinds",          "has_depth",      "supports_card",   "hero_camera_id",
        "remote_host",    "skeleton_fps",   "card_fps_actual",
    };
    for (auto it = config.begin(); it != config.end(); ++it) {
        if (!known_keys.count(it.key())) {
            error = "unknown perception field: " + it.key();
            return false;
        }
    }

    static constexpr const char *kRepresentations[] = {"card", "avatar", "proxy_only", "hybrid"};
    static constexpr const char *kTopologies[] = {"offline", "local", "remote"};

    std::lock_guard<std::mutex> lock(mutex_);
    State next = state_;
    if (!readBoolField(config, "want_skeleton", next.want_skeleton, error) ||
        !readBoolField(config, "want_card", next.want_card, error) ||
        !readIntField(config, "card_max_side", 64, 1024, next.card_max_side, error) ||
        !readIntField(config, "card_fps", 1, 60, next.card_fps, error) ||
        !readEnumField(config, "representation", kRepresentations, 4,
                       "card, avatar, proxy_only, hybrid", next.representation, error) ||
        !readEnumField(config, "topology", kTopologies, 3, "offline, local, remote",
                       next.topology, error) ||
        !readBoolField(config, "connected", next.connected, error) ||
        !readIntField(config, "camera_count", 0, 4, next.camera_count, error) ||
        !readKindsField(config, next.kinds, error) ||
        !readBoolField(config, "has_depth", next.has_depth, error) ||
        !readBoolField(config, "supports_card", next.supports_card, error) ||
        !readStringField(config, "hero_camera_id", next.hero_camera_id, error) ||
        !readStringField(config, "remote_host", next.remote_host, error) ||
        !readNonNegativeDoubleField(config, "skeleton_fps", next.skeleton_fps, error) ||
        !readNonNegativeDoubleField(config, "card_fps_actual", next.card_fps_actual, error)) {
        return false;
    }
    if (!isPrivateOrLoopbackHost(next.remote_host)) {
        error = "remote_host must be empty, localhost, or a private LAN IP "
                "(internet hosts are blocked)";
        return false;
    }

    state_ = std::move(next);
    return true;
}

void PerceptionState::reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    state_ = State{};
    active_card_tracks_.clear();
    drawn_card_tracks_.clear();
}

PerceptionState &perceptionState() {
    static PerceptionState instance;
    return instance;
}

} // namespace Input
