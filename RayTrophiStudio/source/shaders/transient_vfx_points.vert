#version 450
#extension GL_GOOGLE_include_directive : require
#include "include/transient_vfx.glsl"
layout(set=0,binding=4) uniform sampler2DArray track;
layout(location=0) out vec2 uv;
layout(location=1) flat out vec2 detail;
layout(location=2) flat out vec4 keyLight;
layout(location=3) flat out vec4 fillLight;

// CPU selects the lamps once per clip. Evaluate their direction and cone
// at each sampled grain, using identical math for shading and contacts.
vec4 grainLight(uvec2 packedLamp, uint colorDistance, vec3 offset) {
    if (packedLamp.x == 0u) return vec4(0);
    uvec3 bits = (packedLamp.xxx >> uvec3(0, 10, 20)) & 1023u;
    vec3 axis = normalize(vec3(bits) / 511.0 - 1.0);
    uint code = colorDistance >> 24;
    if (code == 0u) return vec4(axis, 1);
    float distance = exp2((float(code) - 109.0) / 12.0);
    vec3 delta = axis * distance - offset;
    float d2 = max(dot(delta, delta), 1e-8);
    vec3 L = delta * inversesqrt(d2);
    float scale = 1.0;
    if (packedLamp.y != 0u) {
        vec4 cone = unpackUnorm4x8(packedLamp.y);
        vec3 forward = normalize(cone.xyz * 2.0 - 1.0);
        float angle = cone.w * 3.14159265;
        float outer = cos(angle);
        float inner = cos(angle * .8);
        scale = smoothstep(outer, inner, dot(-L, forward));
    }
    return vec4(L, scale);
}

void main() {
    keyLight = vec4(0);
    fillLight = vec4(0);
    const vec2 corners[6] = vec2[6](vec2(-1,-1), vec2(1,-1), vec2(1,1),
                                    vec2(-1,-1), vec2(1,1), vec2(-1,1));
    uv = corners[gl_VertexIndex];
    detail = vec2(0);
    gl_Position = vec4(2,2,2,1);
    ivec3 dims = textureSize(track, 0);
    // Older hosts send inverse VP and age. F14 selects the layer once per draw.
    mat4 vp = fx.inverseViewProjection;
    bool lit = fx.control.x == 11u || fx.control.x == 12u;
    bool localContact = fx.control.x == 13u || fx.control.x == 14u;
    int layer = int(fx.control.y & 65535u);
    float fraction = fx.eyeAge.w;
    if (!lit && !localContact && fx.control.w < 2u) {
        vp = inverse(vp);
        float time = fx.eyeAge.w / max(1e-6, fx.windLife.w);
        float frame = (fx.control.w != 0u ? fract(time) : clamp(time, 0.0, 1.0)) * float(dims.z);
        layer = min(int(frame), dims.z - 1);
        fraction = fract(frame);
    }
    bool contact = localContact ||
        (fx.control.x == 9u && (fx.control.w == 4u || fx.control.w == 5u));
    int stride = contact ? int(fx.control.z >> 16) : 1;
    int index = gl_InstanceIndex * stride * 2;
    ivec3 cell = ivec3(index % dims.x, index / dims.x, layer);
    vec4 point = texelFetch(track, cell, 0);
    if (point.w <= 0.0) return;
    // Velocity belongs to the same parcel. Array order can change between steps.
    vec3 delta = texelFetch(track, cell + ivec3(1,0,0), 0).xyz;
    float radius = fx.centerRadius.w;
    // Streamed clips use physical array slots. The host handles their logical last frame.
    bool streamed = lit || localContact ? (fx.control.x == 12u || fx.control.x == 14u)
                                         : (fx.control.w == 3u || fx.control.w == 5u);
    bool interpolate = streamed || cell.z + 1 < dims.z;
    vec3 local = point.xyz + (interpolate ? fraction * delta : vec3(0));
    vec3 center = fx.centerRadius.xyz + radius * local;
    vec3 look = fx.eyeAge.xyz - center;
    if (dot(look,look) < 1e-8) return;
    look = normalize(look);
    vec3 up = abs(look.y) > .99 ? vec3(1,0,0) : vec3(0,1,0);
    vec3 side = normalize(cross(up, look));
    if (contact) {
        // Enclose the short light ray in a camera-facing rectangle. Only
        // its fragment coverage is approximate, the receiver uses real depth.
        keyLight = localContact
            ? grainLight(floatBitsToUint(fx.windLife.xy), fx.control.w, radius * local)
            : vec4(fx.windLife.xyz, 1);
        if (keyLight.w <= 0.0) return;
        vec3 light = keyLight.xyz;
        float soft = float(fx.control.y >> 16) / 255.0;
        float grain = point.w * radius;
        float spread = grain * (min(3.5, 1.0 + sqrt(float(stride))) + 2.0 * soft);
        float reach = grain * 8.0;
        vec3 axis = cross(light, look);
        if (dot(axis, axis) > 1e-6) side = normalize(axis);
        vec3 along = cross(look, side);
        vec3 mid = center - light * (reach * .5);
        float halfLength = spread + .5 * reach * abs(dot(light, along));
        vec3 corner = mid + side * uv.x * spread + along * uv.y * halfLength;
        gl_Position = inverse(vp) * vec4(corner, 1);
        uv = center.xy;
        detail = vec2(center.z, grain);
        return;
    }
    if (lit) {
        mat3 basis = transpose(mat3(side, cross(look, side), look));
        keyLight = grainLight(floatBitsToUint(fx.windLife.xy), fx.control.z, radius * local);
        keyLight.xyz = basis * keyLight.xyz;
        if (fx.control.w != 0u) {
            fillLight = grainLight(floatBitsToUint(fx.windLife.zw), fx.control.w, radius * local);
            fillLight.xyz = basis * fillLight.xyz;
        }
    }
    vec3 world = center + (uv.x * side + uv.y * cross(look,side)) * point.w * radius;
    gl_Position = vp * vec4(world,1);
    detail = vec2(1, clamp(length(delta) * 10.0, 0.0, 1.0));
}
