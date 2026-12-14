#pragma once

namespace atmosphere {
// Normalized outdoor light estimate from the last published weather snapshot.
// Does not include flashes, exposure, artificial lights or camera occlusion.
float outdoorDaylight(float x, float z);
}
