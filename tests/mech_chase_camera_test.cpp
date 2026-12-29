#include "Mech/MechChaseCamera.h"

#include <cassert>
#include <cmath>
#include <iostream>
#include <random>

int main() {
    // 1. Driving forward for 60s at 15 m/s: zero backward steps along vehicle axis.
    Mech::MechChaseCamera cam;
    float lastCamZ = -1e9f;
    for (int i = 0; i < 60 * 60; ++i) {
        const float t = static_cast<float>(i) / 60.0f;
        const Matrix4x4 world = Matrix4x4::translation(Vec3(0.0f, 0.0f, t * 15.0f));
        const auto out = cam.update(world, Vec3(0.0f, 0.0f, 15.0f), 0.0f, 1.0f / 60.0f);
        assert(out.active);
        if (i > 0) {
            assert(out.position.z >= lastCamZ - 1e-4f);
        }
        lastCamZ = out.position.z;
    }

    // 2. 30 / 60 / 120 Hz follow distance consistency (< 5%).
    auto runAtHz = [](int hz) {
        Mech::MechChaseCamera c;
        const float dt = 1.0f / static_cast<float>(hz);
        float dist = 0.0f;
        for (int i = 0; i < hz * 5; ++i) {
            const float z = static_cast<float>(i) * dt * 12.0f;
            const auto out = c.update(Matrix4x4::translation(Vec3(0.0f, 0.0f, z)),
                                      Vec3(0.0f, 0.0f, 12.0f), 0.0f, dt);
            dist = z - out.position.z;
        }
        return dist;
    };
    const float d30 = runAtHz(30);
    const float d60 = runAtHz(60);
    const float d120 = runAtHz(120);
    assert(std::fabs(d30 - d60) / d60 < 0.05f);
    assert(std::fabs(d120 - d60) / d60 < 0.05f);

    // 3. Realistic timing test: 60 Hz fixed physics, random 14-24 ms frames (0/1/2 steps), 12 m/s.
    {
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> frameDist(0.014f, 0.024f);
        const float stepDt = 1.0f / 60.0f;
        const float speed = 12.0f;
        float accum = 0.0f;
        float physZ = 0.0f;
        Matrix4x4 prevBody = Matrix4x4::translation(Vec3(0.0f, 0.0f, 0.0f));
        Matrix4x4 currBody = prevBody;

        Mech::MechChaseCamera rc;
        float prevVisZ = 0.0f;
        float prevRCamZ = 0.0f;
        float prevSep = 0.0f;
        int totalFrames = 0;
        int ratioOkFrames = 0;
        int saw0 = 0, saw1 = 0, saw2 = 0;
        float maxSepJitter = 0.0f;

        for (int f = 0; f < 600; ++f) {
            const float realDt = frameDist(rng);
            accum += realDt;
            int steps = 0;
            while (accum >= stepDt) {
                accum -= stepDt;
                prevBody = currBody;
                physZ += speed * stepDt;
                currBody = Matrix4x4::translation(Vec3(0.0f, 0.0f, physZ));
                ++steps;
            }
            if (steps == 0) ++saw0;
            else if (steps == 1) ++saw1;
            else ++saw2;

            const float alpha = accum / stepDt;
            const Matrix4x4 visBody = Mech::interpolateTransform(prevBody, currBody, alpha);
            const auto out = rc.update(visBody, Vec3(0.0f, 0.0f, speed), 0.0f, realDt);
            const float visZ = visBody.m[2][3];
            const float sep = visZ - out.position.z;

            // Skip warm-up frames so spring reaches steady state.
            if (f >= 120) {
                assert(visZ >= prevVisZ - 1e-5f);          // drawn body never moves backward
                assert(out.position.z >= prevRCamZ - 1e-5f); // camera never moves backward
                const float ratio = (visZ - prevVisZ) / (speed * realDt);
                if (ratio >= 0.9f && ratio <= 1.1f) {
                    ++ratioOkFrames;
                }
                const float sepJitter = std::fabs(sep - prevSep);
                if (sepJitter > maxSepJitter) {
                    maxSepJitter = sepJitter;
                }
                assert(sepJitter < 0.01f); // < 1 cm frame-to-frame camera-vehicle distance jitter
                ++totalFrames;
            }
            prevVisZ = visZ;
            prevRCamZ = out.position.z;
            prevSep = sep;
        }
        assert(saw0 > 0 && saw1 > 0 && saw2 > 0);
        const float ratioPct = 100.0f * static_cast<float>(ratioOkFrames) / static_cast<float>(totalFrames);
        assert(ratioPct >= 95.0f);
        std::cout << "  realistic timing OK (steps 0/1/2=" << saw0 << "/" << saw1 << "/" << saw2
                  << " ratioIn[0.9,1.1]=" << ratioPct << "% maxSepJitter=" << maxSepJitter * 100.0f << "cm)\n";
    }

    // 4. Ground clearance clamp.
    Mech::MechChaseCamera lowCam;
    const auto clamped = lowCam.update(Matrix4x4::translation(Vec3(0.0f, -2.0f, 0.0f)),
                                       Vec3(0.0f, 0.0f, 0.0f), 1.0f, 1.0f / 60.0f);
    assert(clamped.position.y >= 1.45f - 1e-3f);

    // 5. Mode cycling.
    lowCam.cycleMode();
    assert(lowCam.config().mode == Mech::ChaseCameraMode::Hood);
    lowCam.cycleMode();
    assert(lowCam.config().mode == Mech::ChaseCameraMode::Free);
    lowCam.cycleMode();
    assert(lowCam.config().mode == Mech::ChaseCameraMode::Chase);

    std::cout << "mech_chase_camera_test PASS (d30=" << d30 << "m d60=" << d60
              << "m d120=" << d120 << "m)\n";
    return 0;
}
