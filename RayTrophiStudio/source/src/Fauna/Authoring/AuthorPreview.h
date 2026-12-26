#pragma once

#include "AuthoringKit.h"
#include "Api/RtApiResult.h"
#include <memory>

namespace Fauna::Authoring {
bool draftQuadruped(const Recipe& recipe, CreatureSource& out, std::string& error);
struct Draft {
    Recipe recipe;
    CreatureSource source;
    bool quick = false;
};

struct PreviewFace {
    Kit::Point a, b, c;
    std::array<float,3> colour;
    uint16_t joint = 0;
};

struct PreviewBone {
    Kit::Point parent, child;
    std::string role;
};

struct PreviewMetrics {
    float widthM = 0.f;
    float heightM = 0.f;
    float lengthM = 0.f;
    float footSlipMm = -1.f;
};

rtapi::Result buildDraft(const nlohmann::json& recipe, std::shared_ptr<const Draft>& out, bool quick = false);
rtapi::Result previewFrame(const Draft& draft, unsigned level, const std::string& clip,
                           unsigned frame, float yaw, std::vector<PreviewFace>& faces,
                           float elevation = .2f);
rtapi::Result previewOverlay(const Draft& draft, const std::string& clip, unsigned frame,
                             float yaw, std::vector<PreviewBone>& bones,
                             PreviewMetrics& metrics, float elevation = .2f);
}
