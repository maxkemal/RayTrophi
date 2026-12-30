// Offline: link PostService.cpp, Exposure.cpp and Camera.cpp from production.
// No GPU, project switch or engine startup. Only the render-job lock is stubbed.
#include "PostProcess/PostService.h"
#include "Camera.h"
#include "ProjectData.h"
#include <algorithm>
#include <cmath>
#include <cstdio>

DisplayPostParams g_display_post;
ProjectData g_project; // storage required by the post service; not mutated in this test
namespace rtapi { bool renderJobActive() { return false; } }

int main() {
    ColorProcessor p;
    Camera c;
    // Deliberately keep the legacy flags in the opposite state from Physical.
    c.auto_exposure = true;
    c.use_physical_exposure = false;
    c.ev_compensation = 0.0f;
    const float base = c.physicalExposureFactor();
    if (!(base > 0.0f && std::isfinite(base))) return 1;
    auto near = [](float a, float b) {
        return std::abs(a - b) <= 2e-6f * std::max(1.0f, std::abs(b));
    };
    unsigned checks = 0;
    for (const bool frozen : {false, true}) {
        for (const int mode : {0, 1, 2}) {
            auto& s = p.params.exposure_settings;
            s.mode = mode;
            s.ev = -1.0f;                 // global post trim
            s.locked = true;
            s.locked_ev = 1.5f;           // deterministic histogram meter only
            for (const float ev : {-1.0f, 0.0f, 1.0f}) {
                c.ev_compensation = ev;
                for (const float gain : {1.0f, 2.0f}) {
                    p.params.global_exposure = gain;
                    rtpost::syncDisplay(p, &c, frozen);
                    const float camera = mode == 1 ? base * std::exp2(ev) : 1.0f;
                    const float post = gain * std::exp2(s.ev + (mode == 2 ? s.locked_ev : 0.0f));
                    if (!near(g_display_post.camera_exposure, camera) ||
                        !near(g_display_post.exposure, post) || !near(p.resolved_exposure, post * camera)) {
                        std::fprintf(stderr, "FAIL mode=%d freeze=%d camEV=%g gain=%g: camera=%g post=%g resolved=%g\n",
                            mode, int(frozen), ev, gain, g_display_post.camera_exposure,
                            g_display_post.exposure, p.resolved_exposure);
                        return 1;
                    }
                    ++checks;
                }
            }
        }
    }
    std::printf("PASS %u/36 exposure combinations (production syncDisplay; camera, post, resolved)\n", checks);
    return checks == 36 ? 0 : 1;
}
