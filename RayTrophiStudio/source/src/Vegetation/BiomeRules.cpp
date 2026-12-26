#include "BiomeRules.h"
#include <algorithm>
#include <cmath>

namespace Vegetation::Biome {
Proposal evaluate(const Profile& p,const LiveWorld::EnvironmentSample& s,int target) {
    Proposal out;
    const LiveWorld::Reading input[]={s.temperature_k,s.soil_moisture,s.slope_deg,s.ground_y};
    const float optimum[]={p.celsius+273.15f,p.moisture,0,0};
    const float range[]={p.temperatureRange,p.moistureRange,p.slopeLimit,p.elevationLimit};
    for (unsigned i=0;i<4;++i) {
        if (!input[i].known || !std::isfinite(input[i].value)) {
            out.missing |= 1u<<i;
            continue;
        }
        float distance=std::abs(input[i].value-optimum[i]);
        float factor=std::clamp(1.f-distance/range[i],0.f,1.f);
        out.factors[i]=factor;
        if (factor<out.multiplier) {
            out.multiplier=factor;
            out.reason=channels[i];
        }
    }
    if (out.missing==15) out.reason="unknown";
    out.count=static_cast<int>(std::lround(double(target)*out.multiplier));
    return out;
}
} // namespace Vegetation::Biome
