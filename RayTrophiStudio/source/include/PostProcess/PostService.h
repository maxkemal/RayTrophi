#pragma once
#include "json.hpp"
#include "ColorProcessingParams.h"
#include <optional>
class Camera;
struct UIContext;
namespace rtpost {
struct PlayerDisplayColor {
    float ev_compensation = 0.0f;
    std::optional<float> saturation;
    std::optional<float> gamma;
};

void setPlayerDisplayColor(const PlayerDisplayColor& color);
float compensatedGain(float scene_gain, float ev_compensation);

nlohmann::json inspect(UIContext&);
nlohmann::json configure(UIContext&, const nlohmann::json&);
nlohmann::json reset(UIContext&);
nlohmann::json saveExposure(const ExposureSettings&);
void loadExposure(const nlohmann::json&, ColorProcessor&);
void syncDisplay(ColorProcessor&, const Camera*, bool freeze);
void tick(UIContext&);
void drawPanel(UIContext&);
bool parseModernTone(const std::string&, ToneMappingType&);
const char* modernToneName(ToneMappingType);
}
