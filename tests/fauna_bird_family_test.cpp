#include "Fauna/CreatureRecipe.h"
#include "../RayTrophiStudio/source/src/Fauna/Authoring/AuthoringKit.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <set>
#include <string>
#include <vector>

namespace {

int g_checks = 0;

void require(bool ok, const std::string& message) {
    ++g_checks;
    if (!ok) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

using Json = nlohmann::json;
using namespace Fauna::Authoring;
using Kit::Point;

Point rotQuat(const float q[4], Point v) {
    const Point u{q[0], q[1], q[2]};
    const Point t = Kit::cross(u, v) * 2.0f;
    return v + t * q[3] + Kit::cross(u, t);
}

// Measures widest X-span of skinned LOD0 vertices across all frames of `targetClip`.
float measureMaxSpan(const CreatureSource& src, Fauna::Clip targetClip) {
    const ClipTrack* track = nullptr;
    for (const auto& c : src.clips) {
        if (c.clip == targetClip) {
            track = &c;
            break;
        }
    }
    if (!track) return 0.0f;
    const size_t jc = src.joints.size();
    std::vector<Point> restWorld(jc);
    for (size_t j = 0; j < jc; ++j) {
        const Point p{src.joints[j].position[0], src.joints[j].position[1], src.joints[j].position[2]};
        restWorld[j] = (src.joints[j].parent < 0) ? p : (restWorld[src.joints[j].parent] + p);
    }

    float bestSpan = 0.0f;
    for (uint32_t f = 0; f < track->frames; ++f) {
        // Compute world transform per joint for frame f (position + rotation + scale).
        std::vector<Point> wPos(jc);
        std::vector<std::array<float, 4>> wRot(jc);
        std::vector<Point> wScale(jc);
        for (size_t j = 0; j < jc; ++j) {
            const auto& pose = track->poses[size_t(f) * jc + j];
            const Point lp{pose.position[0], pose.position[1], pose.position[2]};
            const Point ls{pose.scale[0], pose.scale[1], pose.scale[2]};
            const std::array<float, 4> lr{pose.rotation[0], pose.rotation[1], pose.rotation[2], pose.rotation[3]};
            if (src.joints[j].parent < 0) {
                wPos[j] = lp;
                wRot[j] = lr;
                wScale[j] = ls;
            } else {
                const int par = src.joints[j].parent;
                const Point scaled{lp.x * wScale[par].x, lp.y * wScale[par].y, lp.z * wScale[par].z};
                wPos[j] = wPos[par] + rotQuat(wRot[par].data(), scaled);
                const auto& a = wRot[par];
                const auto& b = lr;
                wRot[j] = {
                    a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
                    a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
                    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
                    a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]
                };
                wScale[j] = {wScale[par].x * ls.x, wScale[par].y * ls.y, wScale[par].z * ls.z};
            }
        }
        float minX = 1e9f, maxX = -1e9f;
        for (const auto& v : src.levels[0].vertices) {
            const Point vp{v.position[0], v.position[1], v.position[2]};
            Point out{0, 0, 0};
            for (int k = 0; k < 4; ++k) {
                if (v.weight[k] <= 0.0f) continue;
                const uint16_t j = v.joint[k];
                const Point rel = vp - restWorld[j];
                const Point sr{rel.x * wScale[j].x, rel.y * wScale[j].y, rel.z * wScale[j].z};
                const Point tp = wPos[j] + rotQuat(wRot[j].data(), sr);
                out = out + tp * v.weight[k];
            }
            minX = (std::min)(minX, out.x);
            maxX = (std::max)(maxX, out.x);
        }
        bestSpan = (std::max)(bestSpan, maxX - minX);
    }
    return bestSpan;
}

} // namespace

int main() try {
    const Family& fam = birdFamily();
    require(fam.plan() == BodyPlan::Bird, "plan is Bird");
    require(fam.version() >= 2, "version bumped for wingspan & silhouettes");

    const auto presets = fam.presets();
    require(presets.size() == 6, "expected 6 bird presets");

    constexpr size_t kBudgets[3] = {15000, 1100, 60};
    for (const auto& preset : presets) {
        const float expectedSpan = fam.presetParams(preset).at("wingspan").get<float>();
        for (uint64_t seed = 1; seed <= 2; ++seed) {
            Recipe r;
            r.id = "bird." + preset;
            r.plan = BodyPlan::Bird;
            r.preset = preset;
            r.seed = seed;

            CreatureSource src;
            std::string err;
            require(fam.build(r, src, err),
                    "build failed for " + preset + " seed " + std::to_string(seed) + ": " + err);
            require(checkSource(src, BodyPlan::Bird, err),
                    "checkSource failed for " + preset + ": " + err);

            for (size_t l = 0; l < 3; ++l) {
                const size_t tris = src.levels[l].indices.size() / 3;
                require(tris > 0 && tris <= kBudgets[l],
                        preset + " LOD" + std::to_string(l) + " tris=" + std::to_string(tris));
            }
            if (seed == 1) {
                // Kalan 1: Fly and Glide widest frame within +-5% of requested wingspan.
                const float flySpan = measureMaxSpan(src, Fauna::Clip::Fly);
                const float glideSpan = measureMaxSpan(src, Fauna::Clip::Glide);
                const float flyErr = std::abs(flySpan - expectedSpan) / expectedSpan;
                const float glideErr = std::abs(glideSpan - expectedSpan) / expectedSpan;
                std::cout << "  " << preset << ": fly=" << flySpan << "m glide=" << glideSpan
                          << "m target=" << expectedSpan << "m\n";
                require(flyErr <= 0.05f, preset + " Fly span err=" + std::to_string(flyErr));
                require(glideErr <= 0.05f, preset + " Glide span err=" + std::to_string(glideErr));
            }
        }
    }

    // Sabotage 1 & 2: unknown param & out-of-range wingspan.
    {
        Recipe r{"bird.crow", BodyPlan::Bird, "crow", Json::object(), 1, {{"bad_knob", 1.0}}};
        CreatureSource out;
        std::string err;
        require(!fam.build(r, out, err) && err.find("bad_knob") != std::string::npos && out.joints.empty(),
                "unknown param rejected");
    }
    {
        Recipe r{"bird.gull", BodyPlan::Bird, "gull", Json::object(), 1, {{"wingspan", 9.0}}};
        CreatureSource out;
        std::string err;
        require(!fam.build(r, out, err) && err.find("wingspan") != std::string::npos && out.joints.empty(),
                "out-of-range wingspan rejected");
    }

    std::cout << "PASS fauna_bird_family_test (" << g_checks << " checks, 6 birds +-5% span)\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "UNCAUGHT EXCEPTION: " << e.what() << "\n";
    return 2;
}
