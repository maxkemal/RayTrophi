#pragma once
// Ported from three.js 0.187.0 src/extras/curves/CatmullRomCurve3.js and src/extras/core/Curve.js
// (MIT, Copyright (c) 2010-2026 three.js authors). Texts: assets/licenses/threejs.

#include "Vegetation/PttMath.h"

#include <vector>

namespace Vegetation::Ptt {

// Evaluate the original curve after mapping a distance to a curve parameter.
Vec3 catmullRomAt(const std::vector<Vec3>& points, double t);

// new CatmullRomCurve3(points).getPoints(divisions): open, centripetal, divisions + 1 samples.
// Samples are uniform in the curve parameter, not in arc length.
// Returns nothing for fewer than two points or no divisions.
std::vector<Vec3> catmullRomPoints(const std::vector<Vec3>& points, int divisions);

} // namespace Vegetation::Ptt
