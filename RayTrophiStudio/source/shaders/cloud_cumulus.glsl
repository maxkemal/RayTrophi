// A single trilinear sample supplies shallow, medium and tall cumulus.
// The distance is normalized and warped. It must never drive sphere tracing
// or overwrite the storm marcher's metre-valued cloudVolumeLastSdf.
float cumulusShape(float original, vec2 position, float h, float development,
                   float cover, vec3 formation, vec3 billow, float weight) {
    if (weight <= 0.0 || cloudParams.volume.x < 1.5) return original;
    int index = int(cloudParams.volume.x) - 2;
    if (index < 0 || index >= 16) return original;
    CloudVolumeSlotG entry = cloudParams.volumeSlots[index];
    ivec3 size = textureSize(cloudVolumeAtlas, 0);
    int slots = size.z / max(size.x, 1);
    if (entry.a.w < 1.5 || entry.b.w + 0.5 > float(slots)) return original;

    // Warp before choosing the cell. Weather, wind, authored yaw and layer
    // phase are already in the coordinates. A hashed reflection breaks rows.
    vec2 field = position + (formation.xz - 0.5) * (0.43 + 0.16 * h) +
                 (billow.xy - 0.5) * 0.075;
    // Stagger rows only across the empty z faces of the templates.
    field.x += fract(floor(field.y) * 0.61803399);
    vec2 cell = floor(field);
    vec2 xz = fract(field) - 0.5;
    uvec2 key = uvec2(ivec2(cell));
    uint bits = key.x * 0x9e3779b9u + key.y * 0x85ebca6bu;
    bits = (bits ^ (bits >> 16u)) * 0x7feb352du;
    if ((bits & 1u) != 0u) xz = xz.yx;
    if ((bits & 2u) != 0u) xz.x = -xz.x;
    if ((bits & 4u) != 0u) xz.y = -xz.y;
    vec3 uvw = vec3(xz.x + 0.5, h, xz.y + 0.5);
    float margin = 0.5 / float(size.x);
    uvw = clamp(uvw, vec3(margin), vec3(1.0 - margin));
    uvw.z = (entry.b.w + uvw.z) / float(slots);
    vec4 sdf = textureLod(cloudVolumeAtlas, uvw, 0.0);
    // Cleared or storm-owned slot during an atlas transition.
    if (sdf.a > -0.5) return original;

    float variation = float((bits >> 8u) & 255u) / 255.0;
    float growth = clamp(0.70 * development + 0.30 * variation, 0.0, 1.0);
    float distance = mix(sdf.r, sdf.g, smoothstep(0.0, 0.52, growth));
    distance = mix(distance, sdf.b, smoothstep(0.52, 0.94, growth));
    // Break up the envelope without adding density beyond its surface.
    float retreat = 0.085 * (1.0 - cover) + 0.045 * (1.0 - billow.z);
    float shape = smoothstep(0.0, 0.065, -distance - retreat * smoothstep(0.0, 0.16, h));
    shape *= smoothstep(0.0, 0.035, h);
    return mix(original, shape, weight);
}
