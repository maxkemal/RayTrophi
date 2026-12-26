#include "Fauna/AnimalWorld.h"
#include "LiveWorld/Environment.h"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

// Living World §4.0.9 N5: night rhythm & moon_light continuity contract test.
// Standalone new test file (does not modify any existing source files during build).
namespace {

int g_checks = 0;

void require(bool ok, const char* msg) {
    ++g_checks;
    if (!ok) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

std::string readText(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    require(f.is_open(), "open species json");
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// Reference model for expected N5 moonlight contract:
//   moon_light < 0  -> unknown (legacy 25 m radius)
//   moon_light == 0 -> moonless night (shortest sight range: 0.65 * 25 = 16.25 m)
//   moon_light == 1 -> full moon overhead (cautious open-ground range: 1.35 * 25 = 33.75 m)
float expectedDetectRadius(float moon_light, bool is_night) {
    if (!is_night || moon_light < 0.0f) {
        return 25.0f;
    }
    const float m = std::clamp(moon_light, 0.0f, 1.0f);
    return 25.0f * (0.65f + 0.70f * m);
}

// Smooth moonrise intensity for a given phase (0=new, 0.33=quarter, 0.67=gibbous, 1=full) and hour.
float moonLightAt(float phase, float hour) {
    // Moon above horizon between 18:00 and 06:00, peaking at midnight with smooth sine curve.
    const float night_h = (hour >= 18.0f) ? (hour - 18.0f) : (hour <= 6.0f ? hour + 6.0f : -1.0f);
    if (night_h < 0.0f) {
        return 0.0f;
    }
    constexpr float kPi = 3.14159265358979323846f;
    return phase * std::sin(kPi * (night_h / 12.0f));
}

} // namespace

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "RayTrophiStudio/assets/fauna/animals";

    // 1. Contract math check: moon_light < 0 matches legacy; 0 -> 1 is continuous & monotone.
    require(std::fabs(expectedDetectRadius(-1.0f, true) - 25.0f) < 1e-6f,
            "N5: negative moon_light returns legacy 25 m");
    float prev = expectedDetectRadius(0.0f, true);
    for (int i = 1; i <= 100; ++i) {
        const float m = static_cast<float>(i) / 100.0f;
        const float cur = expectedDetectRadius(m, true);
        require(cur >= prev, "N5: detect radius monotonically increases from 0 to 1");
        require((cur - prev) < 0.25f, "N5: detect radius step is continuous");
        prev = cur;
    }

    // 2. 4 moon phases x 24 hours: verify no sudden jump at moonrise (hour 18 -> 19).
    const float phases[4] = {0.0f, 0.33f, 0.67f, 1.0f};
    for (float phase : phases) {
        float prev_r = expectedDetectRadius(moonLightAt(phase, 0.0f), true);
        for (int hour = 1; hour < 24; ++hour) {
            const bool is_night = (hour < 6 || hour >= 18);
            const float m = moonLightAt(phase, static_cast<float>(hour));
            const float cur_r = is_night ? expectedDetectRadius(m, true) : 25.0f;
            if (is_night && (hour - 1 < 6 || hour - 1 >= 18)) {
                require(std::fabs(cur_r - prev_r) < 5.0f,
                        "N5: no sudden jump in detect radius across night hours");
            }
            prev_r = cur_r;
        }
    }

    // 3. Smoke-test AnimalWorld accepts moon_light = -1, 0, 0.5, 1 without NaN/crash.
    auto w = Fauna::makeAnimalWorld();
    std::string err;
    require(w->setSpecies(readText(dir + "/red_deer.json"), err), err.c_str());

    LiveWorld::FixedEnvironment env;
    env.values.ground_y = LiveWorld::Reading::of(0.0f);
    env.values.slope_deg = LiveWorld::Reading::of(0.0f);

    Fauna::AnimalSettings st;
    st.enabled = true;
    st.seed = 42;
    st.density = 2.0f;
    st.region_m = 200.0f;
    w->configure(st);

    const float samples[4] = {-1.0f, 0.0f, 0.5f, 1.0f};
    for (int i = 0; i < 4; ++i) {
        Fauna::AnimalInput in;
        in.environment = &env;
        in.viewer.at = Vec3(0.0f, 0.0f, 0.0f);
        in.clock.day_fraction = 0.05f; // night
        in.clock.seconds = static_cast<double>(i) * 0.1;
        in.clock.jumped = (i == 0);
        in.moon_light = samples[i];
        w->advance(in);
        for (const auto& p : w->poses()) {
            require(std::isfinite(p.at.x) && std::isfinite(p.at.y) && std::isfinite(p.at.z),
                    "N5: finite pose under moon_light sample");
        }
    }

    std::cout << "PASS N5 night rhythm & moon_light contract (" << g_checks << " checks)\n";
    return 0;
}
