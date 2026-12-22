// Included inside each native generator's private vector math namespace.
// Keep the leaf and floret geometry in the same flat Part as the original foliage.
uint32_t bloomVertex(Part& part, Vec3f position, Vec3f normal,
                     const std::array<float, 3>& tint, float shade, float u, float v) {
    const auto index = static_cast<uint32_t>(part.position.size() / 3);
    pushVec3(part.position, position);
    pushVec3(part.normal, normal);
    pushVec3(part.color, {tint[0] * shade, tint[1] * shade, tint[2] * shade});
    part.uv.push_back(u);
    part.uv.push_back(v);
    return index;
}

// Taper a short tube into the attachment point. The scalloped lip and recessed
// throat remain visible from above, with a simpler solid bud at scatter detail.
void floret(Part& part, Vec3f base, Vec3f axis, float length, float width,
            const std::array<float, 3>& tint, float shade, bool low) {
    Vec3f side{}, up{};
    makeBasis(axis, side, up);
    const Vec3f tip = add(base, mul(axis, length));
    const auto start = bloomVertex(part, base, mul(axis, -1), tint, shade * 0.55f, 0.5f, 1);
    const auto center = bloomVertex(part, add(tip, mul(axis, width * (low ? 0.4f : -0.25f))),
                                    axis, tint, shade * 0.76f, 0.5f, 0.5f);
    const uint32_t sides = low ? 4u : 8u;
    for (uint32_t i = 0; i < sides; ++i) {
        const float angle = kTwoPi * float(i) / float(sides);
        const Vec3f radial = sub(mul(side, std::cos(angle)), mul(up, std::sin(angle)));
        const float scallop = !low && (i % 2) ? 0.66f : 1.0f;
        const auto rim = add(tip, mul(radial, width * scallop));
        const auto normal = normalizeOr(add(radial, mul(axis, 0.36f)), axis);
        const auto a = bloomVertex(part, rim, normal, tint, shade, float(i) / sides, 0);
        const auto b = start + 2 + (i + 1) % sides;
        part.indices.insert(part.indices.end(), {start, b, a, center, a, b});
    }
}

// A broad, notched base for lilac, or a narrow lance for lavender.
void bloomLeaf(Part& part, Vec3f base, Vec3f direction, float length, float width,
               const std::array<float, 3>& tint, float shade, bool heart, bool low) {
    const auto side = normalizeOr(cross(direction, {0, 1, 0}), {1, 0, 0});
    const auto normal = normalizeOr(cross(side, direction), {0, 1, 0});
    const auto root = bloomVertex(part, base, normal, tint, shade * 0.72f, 0.5f, 1);
    const auto tip = bloomVertex(part, add(base, mul(direction, length)), normal,
                                 tint, shade * 1.08f, 0.5f, 0);
    const auto shoulder = add(base, mul(direction, length * (heart ? 0.36f : 0.49f)));
    const auto ridge = low ? root : bloomVertex(part, add(shoulder, mul(normal, width * 0.16f)),
                                                normal, tint, shade, 0.5f, 0.55f);
    for (int sign : {-1, 1}) {
        const auto offset = mul(side, sign * width * 0.5f);
        const auto edge = bloomVertex(part, add(shoulder, offset), normal, tint, shade,
                                      sign > 0 ? 1.f : 0.f, 0.55f);
        const auto triangle = [&](uint32_t a, uint32_t b, uint32_t c) {
            if (sign < 0) {
                std::swap(b, c);
            }
            part.indices.insert(part.indices.end(), {a, b, c});
        };
        triangle(ridge, edge, tip);
        if (!low && heart) {
            const auto lobe = bloomVertex(part, add(base, mul(offset, 0.62f)), normal,
                                          tint, shade * 0.87f, sign > 0 ? 0.8f : 0.2f, 1);
            triangle(root, lobe, ridge);
            triangle(lobe, edge, ridge);
        } else if (!low) {
            triangle(root, edge, ridge);
        }
    }
}
