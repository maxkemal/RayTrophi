#ifndef FAUNA_MODEL_GLSL
#define FAUNA_MODEL_GLSL
// Immutable table shared by raster, shadow atlas and RT. All offsets are in
// 32-bit words. No scalar-layout or shaderInt64 feature required.
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer FaunaTable {
    uint vertices;
    uint colors;
    uint poses;
    uint lod[3];
    uint data[];
};

vec3 faunaRead3(FaunaTable table, uint at) {
    return uintBitsToFloat(uvec3(table.data[at], table.data[at+1], table.data[at+2]));
}

vec3 poseValue(FaunaTable t, uint base, uint bounds, uint at, bool normal) {
    uint xy = t.data[base+at], zn = t.data[base+at+1];
    if (normal) {
        vec2 o = unpackUnorm4x8(zn).zw * 2.0 - 1.0;
        vec3 n = vec3(o, 1.0 - abs(o.x) - abs(o.y));
        if (n.z < 0.0) {
            n.xy = (1.0 - abs(o.yx)) * mix(vec2(-1), vec2(1), greaterThanEqual(o,vec2(0)));
        }
        return normalize(n);
    }
    vec3 q = vec3(xy & 65535u, xy >> 16, zn & 65535u);
    return faunaRead3(t,bounds) + q * faunaRead3(t,bounds+3);
}

vec3 poseKey(FaunaTable t, uint frame, uint vertex, bool normal) {
    uint base = t.poses & 0x7fffffffu;
    uint row = base + frame * 5u;
    uint bounds = base + t.data[row];
    uint groups = t.data[row+4];
    if (groups != 0u) {
        uint group = base + groups + (vertex >> 5) * 2u;
        uint mask = t.data[group];
        uint bit = 1u << (vertex & 31u);
        if ((mask & bit) != 0u) {
            uint at = t.data[group+1] + 2u * uint(bitCount(mask & (bit-1u)));
            return poseValue(t,base,bounds,at,normal);
        }
    }
    vec3 a = poseValue(t,base,bounds,t.data[row+1]+vertex*2u,normal);
    if (groups == 0u) return a;
    vec3 b = poseValue(t,base,bounds,t.data[row+2]+vertex*2u,normal);
    return mix(a,b,uintBitsToFloat(t.data[row+3]));
}

vec3 faunaPair(FaunaTable table, uint packed, uint offset, float t) {
    if ((table.poses & 0x80000000u) != 0u) {
        uint logical = offset - table.poses;
        uint v = logical / 6u;
        bool normal = (logical % 6u) == 3u;
        return mix(poseKey(table,packed & 65535u,v,normal),
                   poseKey(table,packed >> 16,v,normal),t);
    }
    uint stride = table.vertices * 6u;
    return mix(faunaRead3(table, offset + (packed & 65535u) * stride),
               faunaRead3(table, offset + (packed >> 16) * stride), t);
}

vec3 faunaBlend(FaunaTable table, uvec2 frames, uint offset, vec3 t) {
    vec3 b = faunaPair(table, frames.y, offset, t.y);
    if (t.z >= 1.0) return b;
    return mix(faunaPair(table, frames.x, offset, t.x), b, t.z);
}

vec3 coatTint(float lodAndTone) {
    uint packed = uint(fract(lodAndTone) * 65536.0);
    if (packed == 0u) return vec3(1);
    float value = (float(packed & 255u) - 128.0) / 600.0;
    float hue = (float(packed >> 8) - 128.0) / 600.0;
    return clamp(vec3(1.0 + value) + vec3(hue,0,-hue), vec3(0.85), vec3(1.15));
}

uint coatVertex(uint corner, uvec4 ref, vec4 blend, out uint block, out vec2 uv) {
    FaunaTable t = FaunaTable(ref.xy);
    uint v = t.data[t.lod[uint(blend.w)] + corner];
    block = (blend.w < 2.0 && t.poses != 0u && t.colors > t.vertices) ? t.data[v] : 0u;
    uint at = t.colors + 6u*v;
    uv = uintBitsToFloat(uvec2(t.data[at+4], t.data[at+5]));
    return v;
}

float faunaRoughness(uint corner, uvec4 ref, vec4 blend) {
    FaunaTable table = FaunaTable(ref.xy);
    uint vertex = table.data[table.lod[uint(blend.w)] + corner];
    return uintBitsToFloat(table.data[table.colors + vertex * 6u + 3u]);
}

#include "fauna_skin.glsl"

FaunaPoint faunaModel(uint corner, vec4 place, vec4 rotation, uvec4 ref, vec4 blend) {
    FaunaTable table = FaunaTable(ref.xy);
    uint vertex = table.data[table.lod[uint(blend.w)] + corner];
    uint at = table.poses + vertex * 6u;
    FaunaPoint p;
    vec3 n;
    if ((table.poses & 0xc0000000u) == 0xc0000000u) {
        skinPair(table, vertex, ref.w, blend.y, p.local, n);
        if (blend.z < 1.0) {
            vec3 oldPoint, oldNormal;
            skinPair(table, vertex, ref.z, blend.x, oldPoint, oldNormal);
            p.local = mix(oldPoint, p.local, blend.z);
            n = mix(oldNormal, n, blend.z);
        }
    } else {
        p.local = faunaBlend(table, ref.zw, at, blend.xyz);
        n = faunaBlend(table, ref.zw, at + 3u, blend.xyz);
    }
    p.local *= place.w;
    vec3 up = rotation.xyz;
    vec3 forward = vec3(sin(rotation.w), 0.0, cos(rotation.w));
    vec3 right = normalize(cross(up, forward));
    mat3 rot = mat3(right, up, cross(right, up));
    p.world = place.xyz + rot * p.local;
    p.normal = dot(n,n) > 1e-10 ? normalize(rot * n) : up;
    p.albedo = faunaRead3(table, table.colors + vertex * 6u);
    return p;
}
#endif
