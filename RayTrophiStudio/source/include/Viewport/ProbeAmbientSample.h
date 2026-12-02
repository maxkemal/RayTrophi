#pragma once

namespace RayFusion {

// CPU read of the RayFusion probe field: the mean incoming diffuse radiance (scene
// linear, all directions) of the probe cell holding the world point. False when the
// probe field is off, not ready, or has no measurement for that cell. Reads the field of
// the viewport that serviced it last (the Player has exactly one).
// mean_luminance (optional): the mean over every measured cell, for exposure-relative
// brightness (a card in a dark corner should read darker than one in the lit middle).
bool sampleProbeAmbient(float x, float y, float z, float rgb[3], float *mean_luminance = nullptr);

} // namespace RayFusion
