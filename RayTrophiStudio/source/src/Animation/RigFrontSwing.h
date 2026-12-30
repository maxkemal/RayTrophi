#pragma once
// H-5: private, data-driven forepaw swing profile for the motion solver.
#include "json.hpp"
#include <algorithm>
#include <cmath>

namespace RigFrontSwing {
struct Profile {
    bool enabled = false;
    double leanPeak = 0, digitCurl = 0, digitRelease = .08;
};

inline bool read(const nlohmann::json& gait, Profile& output) {
    output = {};
    if (!gait.contains("front_swing"))
        return true;
    const auto& obj = gait["front_swing"];
    if (!obj.is_object())
        return false;
    const char* keys[] = {"lean_peak_deg", "digit_curl_deg", "digit_release_fraction"};
    for (const auto* key : keys)
        if (!obj.contains(key) || !obj[key].is_number() || !std::isfinite(obj[key].get<double>()))
            return false;
    output.leanPeak = obj[keys[0]].get<double>();
    output.digitCurl = obj[keys[1]].get<double>();
    output.digitRelease = obj[keys[2]].get<double>();
    if (output.leanPeak < -45 || output.leanPeak > 60 ||
        output.digitCurl < 0 || output.digitCurl > 60 ||
        output.digitRelease <= 0 || output.digitRelease > .5)
        return false;
    output.enabled = true;
    return true;
}

inline double smooth(double x) {
    const double u = (std::max)(0.0, (std::min)(1.0, x));
    return u*u*u*(10.0 - 15.0*u + 6.0*u*u);
}

// Input phase is normalized *swing*, never a planted frame. The two
// C2 envelopes retain the old boundary values and all tip targets.
inline void apply(const Profile& p, double f, double restLean,
                  double& lean, double& heel) {
    if (!p.enabled || f <= 0 || f >= 1)
        return;
    const double blend = smooth(f/.12) * smooth((1-f)/.12);
    const double toeBlend = smooth(f/p.digitRelease) * smooth((1-f)/p.digitRelease);
    const double authored = f < .38 ? 30 + (p.leanPeak-30)*smooth(f/.38)
                                   : p.leanPeak + (-20-p.leanPeak)*smooth((f-.38)/.62);
    const double oldCurl = heel-(lean-restLean);
    const double h = std::sin(3.14159265358979323846*f);
    const double target = p.digitCurl*h*h;
    lean += (authored-lean)*blend;
    const double curl = oldCurl+(target-oldCurl)*toeBlend;
    heel = lean-restLean+curl;
}
} // namespace RigFrontSwing
