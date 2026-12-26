#ifndef RT_PLANT_CARD_LIGHTING
#define RT_PLANT_CARD_LIGHTING

// Reconstruct the camera quad in world units before the atlas mip clamp.
// The capture is unlit. A camera-facing plane normal alone would turn all
// leaves away from the sun at once during an orbit.
struct CardLighting {
    vec3 fromCenter;
    vec3 right;
};

CardLighting plantCardLighting(uint id, vec2 uv, vec2 dx, vec2 dy, vec3 px, vec3 py) {
    CardLighting card = CardLighting(vec3(0.0), vec3(1.0, 0.0, 0.0));
    if (!isPlantCard(id)) return card;
    float det = dx.x * dy.y - dx.y * dy.x;
    if (abs(det) < 1e-16) return card;
    vec3 right = (px * dy.y - py * dx.y) / det;
    vec3 down = (py * dx.x - px * dy.x) / det;
    vec2 atlas = vec2(384.0, 192.0);
    vec2 local = (fract(uv * vec2(4.0, 2.0)) - 0.5) * 96.0;
    card.fromCenter = right * (local.x / atlas.x) + down * (local.y / atlas.y);
    // The capture is horizontal even when the display plane pitches toward the eye.
    right.y = 0.0;
    if (dot(right, right) > 1e-10) card.right = normalize(right);
    return card;
}

vec3 plantCaptureNormal(CardLighting card, vec3 n) {
    // projectPoint stores (right, DOWN, horizontal forward), not tangent-space +Y.
    vec3 up = vec3(0.0, 1.0, 0.0);
    vec3 forward = cross(card.right, up);
    vec3 world = n.x * card.right - n.y * up + n.z * forward;
    return dot(world, world) > 1e-4 ? normalize(world) : forward;
}

// The light and camera see different quads through the same pivot. Sample
// from the light-facing plane when the receiver is behind it. This avoids
// a diagonal self-shadow while retaining shadows from other objects.
vec3 plantShadowPoint(CardLighting card, vec3 p, vec3 light) {
    return p + light * max(0.0, -dot(card.fromCenter, light));
}

float plantDiffuse(float cosine) {
    // One atlas combines bark and two-sided leaves. Share the incident
    // energy between front and back as in the thin-leaf diffuse path.
    const float back = 0.25;
    return max(cosine, 0.0) - back * cosine;
}
#endif
