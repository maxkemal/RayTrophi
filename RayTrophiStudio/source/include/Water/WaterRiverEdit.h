#pragma once

// W6d: editing a river point by point. The water panel, the viewport handles
// and water.river_edit all work on this one selection and these functions, so
// what a script tests is what a click does. Scene-free, main thread only.

#include "Water/WaterTypes.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace Water {

// Which body and point the editor works on, and how the viewport shows rivers.
// Not saved with the project.
struct WaterEditState {
    uint64_t bodyId = 0;
    int32_t point = -1;        // index into riverPoints, -1 = none
    bool showRivers = true;    // draw the river lines in the viewport
    bool drawPoints = false;   // a click on the ground adds a point at the mouth
    bool followGround = false; // a dragged point keeps its height above the ground
};
WaterEditState& waterEditState();
// Drops what no longer exists (removed body, undone point).
void refreshWaterEditState();

// Point on the river's curve `alongMeters` from the source, halfway between its
// neighbours in everything else, and the index it has to be inserted at.
// False when the body has no curve.
bool riverPointOnCurve(const WaterBody& river, float alongMeters, WaterRiverPoint& out, size_t& index);

// Metres from the source to each control point (empty: no curve).
std::vector<float> riverPointAlong(const WaterBody& river);

} // namespace Water
