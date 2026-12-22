#ifndef RT_PLANT_CARD_LIGHTING
#define RT_PLANT_CARD_LIGHTING

// Reconstruct the camera quad in world units before the atlas mip clamp.
// The capture is unlit. A camera-facing plane normal alone would turn all
// leaves away from the sun at once during an orbit.
struct CardLighting {
    vec3 fromCenter;
    vec3 up;
    float crown;
};

CardLighting plantCardLighting(uint id, vec2 uv, vec2 dx, vec2 dy, vec3 px, vec3 py) {
    CardLighting card = CardLighting(vec3(0.0), vec3(0.0, 1.0, 0.0), 0.0);
    if (!isPlantCard(id)) return card;
    float det = dx.x * dy.y - dx.y * dy.x;
    if (abs(det) < 1e-16) return card;
    vec3 right = (px * dy.y - py * dx.y) / det;
    vec3 down = (py * dx.x - px * dy.x) / det;
    vec2 atlas = vec2(384.0, 192.0);
    vec2 local = (fract(uv * vec2(4.0, 2.0)) - 0.5) * 96.0;
    card.fromCenter = right * (local.x / atlas.x) + down * (local.y / atlas.y);
    if (dot(down, down) > 1e-10) card.up = -normalize(down);
    // Use the same height envelope on adjacent views. The unlit atlas
    // has no canopy occlusion or baked sunlight to separate its layers.
    card.crown = 1.0 - smoothstep(-28.0, 22.0, local.y);
    return card;
}

// The light and camera see different quads through the same pivot. Sample
// from the light-facing plane when the receiver is behind it. This avoids
// a diagonal self-shadow while retaining shadows from other objects.
vec3 plantShadowPoint(CardLighting card, vec3 p, vec3 light) {
    return p + light * max(0.0, -dot(card.fromCenter, light));
}

float plantDiffuse(CardLighting card, vec3 light, float cosine) {
    // Average over differently oriented leaves, with more sky exposure at
    // the crown. Keep some azimuthal contrast on the wood.
    float sky = max(dot(card.up, light), 0.0);
    // Isotropic foliage averages max(N.L, 0) to 1/4. A weak signed
    // term models the illuminated side without a kink at grazing angles.
    float wrap = 0.25 + 0.16 * sky + 0.035 * clamp(cosine, -1.0, 1.0);
    return wrap * mix(0.68, 1.12, card.crown);
}
#endif
