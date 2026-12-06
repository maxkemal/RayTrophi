#pragma once

#include "json.hpp"

#include <mutex>
#include <string>
#include <vector>

namespace Input {

// Game-agnostic runtime perception stream and topology state shared between
// camera/tracking producers, Studio/Player operators, and scripting/IPC callers.
class PerceptionState {
  public:
    nlohmann::json statusJson() const;

    // Atomically validates and applies a partial update to stream/status fields.
    // An empty object succeeds as a no-op; on error nothing is modified.
    bool applyStreams(const nlohmann::json &config, std::string &error);

    void setActiveCardTracks(std::vector<int> ids);
    void setDrawnCardTracks(std::vector<int> ids);
    void reset();

  private:
    struct State {
        bool want_skeleton = true;
        bool want_card = false;
        int card_max_side = 640;
        int card_fps = 30;
        std::string representation = "proxy_only";

        std::string topology = "offline";
        bool connected = false;
        int camera_count = 0;
        std::vector<std::string> kinds;
        bool has_depth = false;
        bool supports_card = false;
        std::string hero_camera_id;
        std::string remote_host;
        double skeleton_fps = 0.0;
        double card_fps_actual = 0.0;
    };

    static const char *streamModeName(bool want_skeleton, bool want_card);

    mutable std::mutex mutex_;
    State state_;
    std::vector<int> active_card_tracks_;
    std::vector<int> drawn_card_tracks_;
};

PerceptionState &perceptionState();

} // namespace Input
