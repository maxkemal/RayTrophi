// Impact profiles occupy flag bits 8–10 on private impact pages.
uint impactProfile(Surface surface) {
    if ((surface.flags & (SURFACE_IMPACT | SURFACE_PICTURE)) != SURFACE_IMPACT) {
        return 0u;
    }
    return (surface.flags >> 8u) & 7u;
}

uint impactHash(uvec3 value) {
    uint h = value.x * 0x9e3779b9u ^ value.y * 0x85ebca6bu ^ value.z * 0xc2b2ae35u;
    h = (h ^ (h >> 16u)) * 0x7feb352du;
    h = (h ^ (h >> 15u)) * 0x846ca68bu;
    return h ^ (h >> 16u);
}

float impactNoise(uvec3 p) {
    return float(impactHash(p) & 65535u) / 65535.0;
}

struct ImpactStamp {
    float coverage;
    float relief;
    vec3 pigment;
};

ImpactStamp profileStamp(uint profile, vec3 delta, vec3 center, vec3 normal,
                         float radius, vec3 soot, vec3 material) {
    const vec3 up = vec3(0.0, 1.0, 0.0);
    vec3 tangent = normalize(cross(abs(normal.y) > 0.95 ? vec3(1.0, 0.0, 0.0) : up,
                                  normal));
    vec3 bitangent = cross(normal, tangent);
    vec2 p = vec2(dot(delta, tangent), dot(delta, bitangent)) / radius;
    uvec3 seed = floatBitsToUint(center);
    float angle = atan(p.y + 1e-6, p.x) + impactNoise(seed) * 6.2831853;
    float grain = impactNoise(uvec3(ivec3(floor((delta / radius + 1.0) * 20.0))) ^ seed);
    float lobes = sin(angle * 5.0) * 0.57 + sin(angle * 9.0 + 1.4) * 0.43;
    float r = length(p);
    float edge = 0.79 + 0.11 * lobes + 0.06 * (grain - 0.5);
    float depth = 0.21;
    float lip = 0.078;
    vec3 exposed = mix(material, vec3(170.0, 163.0, 149.0), 0.56);

    if (profile == 2u) { // Rubber: a short ragged tear and a soft low rim.
        r = length(vec2(p.x * 0.94, p.y * 1.26));
        edge = 0.72 + 0.14 * lobes + 0.08 * (grain - 0.5);
        depth = 0.118;
        lip = 0.030;
        exposed = material * (0.86 + 0.24 * grain);
    } else if (profile == 3u) { // Concrete: angular crumbling with a pale edge.
        r = 0.72 * max(abs(p.x), abs(p.y)) + 0.28 * (abs(p.x) + abs(p.y));
        edge = 0.81 + 0.18 * lobes + 0.13 * (grain - 0.5);
        depth = 0.255;
        lip = 0.046;
        exposed = mix(material, vec3(173.0, 162.0, 146.0), 0.48 + grain * 0.27);
    } else if (profile == 4u) { // Wood: a narrow split along the local tangent.
        r = length(vec2(p.x * 0.86, p.y * 2.0));
        edge = 0.75 + 0.135 * lobes + 0.08 * (grain - 0.5);
        depth = 0.174;
        lip = 0.083;
        exposed = mix(material, vec3(188.0, 145.0, 99.0), 0.55);
    }

    float distance = r / edge;
    float mask = (1.0 - smoothstep(0.81, 1.0, distance)) *
                 (1.0 - smoothstep(0.88, 1.0, length(delta) / radius));
    float bowl = 1.0 - smoothstep(0.09, 0.79, distance);
    float rim = smoothstep(0.44, 0.69, distance) *
                (1.0 - smoothstep(0.79, 0.98, distance));

    ImpactStamp stamp;
    stamp.coverage = mask * (0.66 + 0.31 * grain);
    stamp.relief = mask * (-depth * bowl + lip * rim * (0.50 + grain * 0.50));
    vec3 center_color = mix(material * 0.76, soot, 0.52);
    float exposure = clamp(rim * (0.67 + 0.37 * grain), 0.0, 1.0);
    stamp.pigment = mix(center_color, exposed, exposure);
    if (profile == 5u) {
        // A carbon halo surrounds the much smaller exposed steel crater.
        float charred = 1.0 - smoothstep(.46, 1.0, distance + .09 * (grain - .5));
        float chip = smoothstep(.22, .30, distance) * (1.0 - smoothstep(.30, .38, distance));
        stamp.coverage = mask * (.52 + .46 * charred);
        stamp.pigment = mix(mix(material * .32, soot, .65 + .30 * charred),
                            exposed, chip * (.28 + .38 * grain));
        stamp.relief = mask * (-.22 * (1.0 - smoothstep(.04, .28, distance)) + .05 * chip);
    }
    return stamp;
}
