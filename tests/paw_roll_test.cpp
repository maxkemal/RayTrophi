#include "Animation/PawRoll.h"
#include <cassert>
#include <limits>

int main() {
    using namespace PawRoll;
    const auto base = Matrix4x4::translation(2, 1, 3) * Matrix4x4::rotationY(0.7f);
    for (unsigned digits : {1u, 4u, 5u}) {
        Foot f;
        f.digits = digits;
        f.breakDegrees = digits == 1 ? 0.0f : 35.0f;
        f.heel = Vec3(0, 0, -0.1f);
        f.ball = Vec3(0, 0, 0.05f);
        f.tip = Vec3(0, 0, 0.12f);
        f.inside = Vec3(-0.05f, 0, 0);
        f.outside = -f.inside;
        f.ankleRest = Matrix4x4::translation(0, 0.1f, -0.05f);
        Result r;
        for (int step = -300; step <= 650; ++step) {
            float angle = static_cast<float>(step) / 10;
            assert(solve(base, f, {angle}, r));
            assert(r.toes.size() == digits);
            const Vec3 contact = angle < 0 ? f.heel : f.ball;
            if (angle <= f.breakDegrees) {
                assert((r.soleWorld.transform_point(contact) -
                    base.transform_point(contact)).length() < 0.0001f);
            }
            if (angle >= 0) {
                Vec3 tip = f.ball + r.toes[0].transform_vector(f.tip - f.ball);
                assert((r.soleWorld.transform_point(tip) -
                    base.transform_point(f.tip)).length() < 0.0001f);
            }
        }
        for (float bank : {-15.0f, 15.0f}) {
            assert(solve(base, f, {0, bank, 10, 20}, r));
            Vec3 edge = bank > 0 ? f.outside : f.inside;
            assert((r.soleWorld.transform_point(edge) - base.transform_point(edge)).length()
                < 0.0001f);
            assert(r.toes.front().m[1][2] < 0);
            if (digits > 1) {
                assert(r.toes.front().m[0][2] * r.toes.back().m[0][2] < 0);
            }
        }
        assert(solve(base, f, {12, 15, 10, 20}, r));
        const Vec3 combined = (base.inverse() * r.soleWorld).transform_point(f.heel);
        Foot mirrored = f;
        mirrored.heel.x = -mirrored.heel.x;
        mirrored.ball.x = -mirrored.ball.x;
        mirrored.tip.x = -mirrored.tip.x;
        mirrored.inside.x = -f.inside.x;
        mirrored.outside.x = -f.outside.x;
        assert(solve(base, mirrored, {12, 15, 10, 20}, r));
        Vec3 reflected = (base.inverse() * r.soleWorld).transform_point(mirrored.heel);
        reflected.x = -reflected.x;
        assert((combined - reflected).length() < 0.0001f);
        assert(!solve(base, f, {std::numeric_limits<float>::infinity()}, r));
        assert(!solve(base, f,
                      {std::numeric_limits<float>::quiet_NaN(), 0, 0, 0}, r));
        Foot invalid = f;
        invalid.tip.x = std::numeric_limits<float>::quiet_NaN();
        assert(!solve(base, invalid, {}, r));
    }
}
