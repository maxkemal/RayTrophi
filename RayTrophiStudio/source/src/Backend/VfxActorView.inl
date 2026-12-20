// Rotate the reconstructed camera rays into the volume's local frame about its
// center. Orthogonal transforms preserve ray distance and the sampled scene depth.
bool rotatedActor(const DrawInstance& i) {
    const auto& r = i.actorRotation;
    return r[0] != 0.f || r[1] != 0.f || r[2] != 0.f;
}

void expandActorBounds(DrawInstance& i) {
    if (rotatedActor(i)) {
        i.radius *= 1.732051f;
    }
}

void actorView(Push& push, const DrawInstance& i, const Matrix4x4& inverse, const Vec3& eye) {
    const auto set = [&](const Matrix4x4& view, const Vec3& origin) {
        for (int k = 0; k < 16; ++k) {
            push.inv[k] = view.m[k % 4][k / 4];
        }
        push.eyeAge[0] = origin.x;
        push.eyeAge[1] = origin.y;
        push.eyeAge[2] = origin.z;
    };
    if (!rotatedActor(i)) {
        set(inverse, eye);
        return;
    }
    const auto& r = i.actorRotation;
    const Vec3 center(i.center[0], i.center[1], i.center[2]);
    const auto local = Matrix4x4::composeTRS(center, Vec3(r[0], r[1], r[2]), Vec3(1, 1, 1));
    const auto transform = Matrix4x4::translation(center) * local.inverse();
    set(transform * inverse, transform.transform_point(eye));
}

// Point sprites use the forward projection. Rotate positions around the same
// center as the inverse-ray volume path and keep the lamps in that local space.
Matrix4x4 actorPointView(const DrawInstance& i, const Matrix4x4& vp) {
    if (!rotatedActor(i)) {
        return vp;
    }
    const auto& r = i.actorRotation;
    const Vec3 center(i.center[0], i.center[1], i.center[2]);
    return vp * Matrix4x4::composeTRS(center, Vec3(r[0], r[1], r[2]), Vec3(1.f)) *
           Matrix4x4::translation(-center);
}

void localizeActorLights(const DrawInstance& i, GrainLights& lamps) {
    if (!rotatedActor(i)) {
        return;
    }
    const auto& r = i.actorRotation;
    const auto local = Matrix4x4::composeTRS(Vec3(0.f), Vec3(r[0], r[1], r[2]),
                                              Vec3(1.f)).inverse();
    for (auto& lamp : lamps) {
        if (!lamp.direction) {
            continue;
        }
        Vec3 direction, cone;
        for (int k = 0; k < 3; ++k) {
            direction[k] = float((lamp.direction >> (10 * k)) & 1023u) / 511.f - 1.f;
            cone[k] = float((lamp.cone >> (8 * k)) & 255u) / 127.5f - 1.f;
        }
        lamp.direction = grainLamp(local.transform_vector(direction), Vec3(0.f),
                                   0.f, 0.f, false).direction;
        if (lamp.cone) {
            cone = local.transform_vector(cone);
            lamp.cone &= 0xff000000u;
            for (int k = 0; k < 3; ++k) {
                lamp.cone |= grainByte(.5f + .5f * cone[k]) << (8 * k);
            }
        }
    }
}
