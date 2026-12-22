#version 450
#extension GL_GOOGLE_include_directive : require
#include "atmosphere_temperature.glsl"

// Each instance emits one 5 cm quad as a triangle strip. The same vertex
// program is used for depth and HDR. No per-frame vertex or index upload.
invariant gl_Position;
layout(location = 0) out vec3 vWorldNormal;
layout(location = 1) flat out uint vMaterialID;
layout(location = 2) out vec2 vTexCoord;
layout(location = 3) out vec3 vWorldPos;
layout(location = 4) out vec3 vObjectPos;
layout(location = 5) flat out vec3 vObjectOrigin;
layout(location = 6) flat out vec3 vWorldToObject0;
layout(location = 7) flat out vec3 vWorldToObject1;
layout(location = 8) flat out vec3 vWorldToObject2;
layout(location = 9) flat out float vObjectRandom;
layout(location = 10) out vec4 vPreviousClip;
layout(location = 11) out vec4 vCurrentClip;
layout(location = 12) out vec3 vPlantTint;

layout(std430, set = 0, binding = 27) readonly buffer SnowField {
    vec4 frame[24];
    uint data[];
} field;
layout(std140, set = 0, binding = 28) uniform Frame {
    mat4 view;
    vec4 lightDir2;
    mat4 curViewProj;
    mat4 prevViewProj;
    vec4 motionMeta;
} motion;
layout(push_constant) uniform Draw {
    mat4 viewProj;
    vec4 cameraPos;
    vec4 lightDir0;
    vec4 lightDir1;
    uvec4 materialMeta;
} pc;

const int meta = 13444;
const int tracks = meta + 12;

vec2 pairAt(int word) {
    return uintBitsToFloat(uvec2(field.data[word], field.data[word + 1]));
}

float sole(ivec2 p) {
    int id = (p.y >> 1) * 64 + (p.x >> 1);
    int shift = (id & 1) * 16 + (p.y & 1) * 8 + (p.x & 1) * 4;
    return (float((field.data[tracks + id / 2] >> shift) & 15u) - 12.0) / 15.0;
}

vec2 sampleGround(int id) {
    return vec2(uintBitsToFloat(field.data[5 + 2 * id]),
                float((field.data[4 + 2 * id] >> 16) & 255u) / 255.0);
}

// Sparse tiles cover only the highest exposed rigid surface in each column.
// Adjacent tiles derive lift from the same world point, including wind drift.
int contactMask(int code) {
    return code >= 226 && code < 242 ? code - 226 : 15;
}

vec2 rimDirection(int mask) {
    vec2 occupied = vec2(float((mask & 1) != 0) - float((mask & 8) != 0),
                         float((mask & 2) != 0) - float((mask & 4) != 0));
    vec2 outward = -vec2(occupied.x + occupied.y, occupied.x - occupied.y);
    return outward / max(1.0, length(outward));
}

// Fixed world frequencies avoid rotating an entire drift around the origin
// when the wind changes. Return depth ratio and its horizontal derivatives.
vec3 snowDrift(vec2 p, vec4 wind, vec2 gradient, float frozen) {
    vec2 flow = wind.xz / max(length(wind.xz), 0.0001);
    float strength = smoothstep(0.0, 28.0, wind.w);
    vec2 a = vec2(2.6, 1.9);
    vec2 b = vec2(-1.3, 3.7);
    vec2 phase = vec2(dot(p, a), dot(p, b));
    vec2 projection = vec2(dot(flow, normalize(a)), dot(flow, normalize(b)));
    // The signed phase makes a wind reversal visible even on flat terrain.
    phase += 1.35 * strength * projection;
    vec2 weights = 0.035 + strength * 0.16 * abs(projection);
    vec2 wave = weights * sin(phase);
    vec2 deriv = weights * cos(phase);
    float lee = clamp(-dot(gradient, flow), -0.7, 0.7);
    float relief = wave.x + wave.y + 0.34 * strength * lee;
    float scale = mix(1.35, 1.0, frozen);
    return vec3(1.0 + scale * relief, scale * (a * deriv.x + b * deriv.y));
}

void objectCap(int instance) {
    int block = tracks + 2048;
    if (field.data[meta + 10] == 16304u) block = 16304;
    int edge = instance >= 4095 ? (instance - 4095) % 4 : -1;
    int tile = edge >= 0 ? (instance - 4095) / 4 : instance;
    if (field.data.length() < block + 32768 || tile >= 4095 ||
        uint(tile) >= field.data[block]) return;
    int index = block + 4 + tile * 8;
    uint key = field.data[index];
    uint material = key >> 16;
    bool projected = material == 65535u;
    if (projected) material = 0u;
    if (material >= pc.materialMeta.x) return;
    vec2 anchor = pairAt(block + 1);
    vec2 corner = anchor + vec2(key & 255u, (key >> 8) & 255u) * 0.10;
    vec4 h = vec4(uvec4(field.data[index+1] & 65535u, field.data[index+1] >> 16,
                        field.data[index+2] & 65535u, field.data[index+2] >> 16));
    h = (h - 32768.0) / 2048.0 + uintBitsToFloat(field.data[block+3]);
    ivec4 code = ivec4(round(unpackUnorm4x8(field.data[index+3]) * 255.0));
    bool legacy = code.x == 0 || code.x == 255;
    int k = gl_VertexIndex;
    int section = 0;
    if (edge >= 0) {
        // -X, +X, -Z, +Z. Reject every side shared with a rendered neighbour.
        int first = ivec4(0, 2, 0, 1)[edge];
        int neighbour = ivec4(4, 1, 2, 1)[edge];
        if (legacy || (contactMask(code[first]) & neighbour) != 0) return;
        int end = (gl_VertexIndex & 1) ^ int(edge == 1 || edge == 2);
        k = first + end * (edge < 2 ? 1 : 2);
        section = gl_VertexIndex >> 1;
    }
    vec4 wind = field.frame[12];
    vec4 climate = field.frame[13];
    vec2 center = pairAt(0);
    vec4 height = h;
    vec2 xz = corner + vec2(k >> 1, k & 1) * 0.10;
    vec2 slope;
    if (legacy) {
      for (int i = 0; i < 4; ++i) {
        vec2 point = corner + vec2(i >> 1, i & 1) * 0.10;
        float dist = length(point - center);
        float fade = 1.0 - smoothstep(5.2, 7.0, dist);
        float frozen = atmosphereFrozenSurfaceShare(atmosphereAirTemperatureC(
            climate.y, climate.z, h[i] + climate.w));
        float drift = sin(dot(point, vec2(2.6, 1.9) + wind.xz * 1.8) + 1.4 * h[i]);
        float depth = field.frame[14].y * frozen * (0.055 +
                      drift * mix(0.005, 0.014, clamp(wind.w / 18.0, 0.0, 1.0)));
        height[i] = h[i] + mix(-0.003, depth, fade * float(code[i] == 255));
      }
      if (all(lessThanEqual(height, h))) return;
      slope = vec2(height[(k & 1) + 2] - height[k & 1],
                   height[(k & 2) + 1] - height[k & 2]) * 10.0;
    } else {
        // Shared world-space vertex and profile on both sides of each seam.
        xz = anchor + (vec2(key & 255u, (key >> 8) & 255u) +
                       vec2(k >> 1, k & 1)) * 0.10;
        vec4 fit = round(unpackUnorm4x8(field.data[index + 4 + k]) * 255.0) - 128.0;
        if (projected) xz += fit.xy * 0.001;
        float fade = 1.0 - smoothstep(5.2, 7.0, length(xz - center));
        float frozen = atmosphereFrozenSurfaceShare(atmosphereAirTemperatureC(
            climate.y, climate.z, h[k] + climate.w));
        float amount = field.frame[14].y * frozen * fade;
        int mask = contactMask(code[k]);
        int packedSlope = code[k] - 1;
        vec2 outward = projected ? fit.zw / 127.0 : rimDirection(mask);
        slope = mask == 15 ? (vec2(packedSlope % 15, packedSlope / 15) - 7.0) / 7.0
                           : -outward * 0.65;
        vec3 drift = snowDrift(xz, wind, slope, frozen);
        float depth = 0.055 * amount * drift.x;
        // Project only the exposed thickness along the falling snow path.
        // The underside stays anchored, even on a narrow strip in high wind.
        float shear = smoothstep(0.0, 18.0, wind.w) * 0.22;
        xz += wind.xz * (shear * depth * vec4(1.0, 0.65, 0.0, 0.0)[section]);
        if (mask == 15) {
            slope += drift.yz * (0.055 * amount);
            height[k] += depth - 0.003 * (1.0 - amount);
        } else {
            // Shoulder, round nose, droop, then return beneath the support.
            float reach = vec4(0.0, 0.42, 0.48, -0.12)[section];
            float lift = vec4(0.78, 0.54, -0.06, -0.23)[section];
            xz += outward * (depth * reach);
            height[k] += depth * lift - 0.003 * (1.0 - amount);
            slope = -outward * vec4(0.24, 0.66, 0.94, 0.70)[section];
        }
    }
    vWorldNormal = normalize(vec3(-slope.x, 1.0, -slope.y));
    vWorldPos = vec3(xz.x, height[k], xz.y);
    vMaterialID = material;
    uint uv = field.data[index + 4 + k];
    vec2 sourceUV = (vec2(uv & 65535u, uv >> 16) - 32768.0) / 1024.0;
    vTexCoord = projected ? xz : vec2(sourceUV.x, 1.0 - sourceUV.y);
    vObjectPos = vWorldPos;
    vObjectOrigin = vec3(0.0);
    vWorldToObject0 = vec3(1, 0, 0);
    vWorldToObject1 = vec3(0, 1, 0);
    vWorldToObject2 = vec3(0, 0, 1);
    vObjectRandom = -8192.0;
    vec4 world = vec4(vWorldPos, 1.0);
    gl_Position = pc.viewProj * world;
    vCurrentClip = motion.curViewProj * world;
    vPreviousClip = motion.motionMeta.x > 0.5 ? motion.prevViewProj * world : vec4(0.0);
}

void main() {
    // Both object caps and terrain share the material fragment stage with foliage.
    vPlantTint = vec3(1.0);
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    if (field.frame[11].x < 0.5 || field.frame[11].y != 2.0 ||
        field.frame[15].x < 0.5 || field.frame[15].w < 0.5 ||
        field.data.length() < tracks + 2048) return;
    if (gl_InstanceIndex >= 112 * 112) {
        objectCap(gl_InstanceIndex - 112 * 112);
        return;
    }
    if (field.data[meta] == 0u || field.data[meta] > pc.materialMeta.x) return;

    // Reject the whole quad before interpolating roof sentinel heights.
    ivec2 q = ivec2(gl_InstanceIndex % 112, gl_InstanceIndex / 112) + 8;
    ivec2 p = q + ivec2(gl_VertexIndex >> 1, gl_VertexIndex & 1);
    vec2 center = pairAt(0);
    vec2 origin = pairAt(meta + 1);
    vec2 delta = origin + (vec2(q) + 1.0) * 0.05 - center;
    if (dot(delta, delta) > 2.70 * 2.70) return;
    vec2 du = pairAt(meta + 6);
    vec2 dv = pairAt(meta + 8);
    vec2 uvCenter = pairAt(meta + 4) + du * delta.x + dv * delta.y;
    vec2 inset = (abs(du) + abs(dv)) * 0.10;
    if (any(lessThan(uvCenter, inset)) || any(greaterThan(uvCenter, 1.0 - inset))) return;

    ivec2 base = (q - 1) >> 1;
    int first = base.y * 64 + base.x;
    for (int y = 0; y < 3; ++y) {
        for (int x = 0; x < 3; ++x) {
            if (uintBitsToFloat(field.data[5 + 2 * (first + y * 64 + x)]) > 1e10) return;
        }
    }
    ivec2 cell = (p - 1) >> 1;
    int i = cell.y * 64 + cell.x;
    vec2 a = sampleGround(i);
    vec2 b = sampleGround(i + 1);
    vec2 c = sampleGround(i + 64);
    vec2 d = sampleGround(i + 65);
    vec2 f = vec2(p) * 0.5 - 0.25 - vec2(cell);
    vec2 nearRow = mix(a, b, f.x);
    vec2 farRow = mix(c, d, f.x);
    vec2 surface = mix(nearRow, farRow, f.y);
    vec4 climate = field.frame[13];
    float frozen = atmosphereFrozenSurfaceShare(atmosphereAirTemperatureC(
        climate.y, climate.z, surface.x + climate.w));
    surface.y = min(surface.y, field.frame[14].y) * frozen;
    vec2 slope = vec2(mix(b.x - a.x, d.x - c.x, f.y), farRow.x - nearRow.x) * 10.0;
    vec2 xz = origin + (vec2(p) + 0.5) * 0.05;
    vec2 offset = xz - center;
    float fade = (1.0 - smoothstep(2.10, 2.60, length(offset))) *
                 (1.0 - smoothstep(0.30, 0.95, dot(slope, slope))) *
                 smoothstep(0.01, 0.08, surface.y);
    float depth = uintBitsToFloat(field.data[meta + 3]) * surface.y;
    vec3 drift = snowDrift(xz, field.frame[12], slope, frozen);
    slope += drift.yz * (depth * fade * (1.0 + sole(p)));
    depth *= drift.x;
    float lift = mix(-0.012, depth * (1.0 + sole(p)), fade);
    vec2 gradient = vec2(sole(p + ivec2(1, 0)) - sole(p - ivec2(1, 0)),
                         sole(p + ivec2(0, 1)) - sole(p - ivec2(0, 1)));
    slope += gradient * (10.0 * depth * fade);

    vWorldPos = vec3(xz.x, surface.x + lift, xz.y);
    vWorldNormal = normalize(vec3(-slope.x, 1.0, -slope.y));
    vMaterialID = field.data[meta] - 1u;
    vec2 uv = pairAt(meta + 4) + du * offset.x + dv * offset.y;
    vTexCoord = vec2(uv.x, 1.0 - uv.y);
    vObjectPos = vWorldPos;
    vObjectOrigin = vec3(0.0);
    vWorldToObject0 = vec3(1, 0, 0);
    vWorldToObject1 = vec3(0, 1, 0);
    vWorldToObject2 = vec3(0, 0, 1);
    vObjectRandom = 0.0;
    vec4 world = vec4(vWorldPos, 1.0);
    gl_Position = pc.viewProj * world;
    vCurrentClip = motion.curViewProj * world;
    vPreviousClip = motion.motionMeta.x > 0.5 ? motion.prevViewProj * world : vec4(0.0);
}
