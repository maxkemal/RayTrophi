#ifndef RT_PLANT_CARD_GLSL
#define RT_PLANT_CARD_GLSL

#include "plant_card_id.glsl"

// The card has no branch vertices. Use the owner's GPU spring at the crown
// and interpolate that displacement across the two triangles. The transparent
// border extends below the root, so extrapolate there to pin the actual base.
// No legacy sinusoidal fallback. Missing/disabled spring data means rest.
vec3 bendPlantCard(vec3 rest, float sourceY, WindRecord record, mat3 basis, bool previous) {
    vec3 crown = record.base + record.height * record.up;
    vec3 unused = record.up;
    vec3 bent = evalWindRecord(crown, record, basis, previous, unused);
    return rest + (bent - crown) * ((sourceY - record.base.y) / record.height);
}

// Local +Z is view 0, +X is view 2. Both triangles share one pivot.
vec3 facePlantCard(vec3 position, vec2 pivot, mat4 model, mat4 viewProj, vec3 eye,
                   out vec2 atlasUV, out vec3 normal, out uint blendBits) {
    vec3 center = vec3(pivot, position.z);
    vec2 offset = position.xy - pivot;
    vec3 worldCenter = (model * vec4(center, 1.0)).xyz;
    vec3 delta = eye - worldCenter;
    vec3 rowW = vec3(viewProj[0].w, viewProj[1].w, viewProj[2].w);
    if (dot(rowW, rowW) < 1e-16) {
        // Parallel projection: a pan must not switch sectors across the forest.
        vec3 axis = -vec3(viewProj[0].z, viewProj[1].z, viewProj[2].z);
        if (dot(axis, axis) > 1e-24) delta = normalize(axis);
#ifdef RT_PLANT_LIGHT_VIEW
    } else {
        // Local shadow faces do not carry a camera position. The inverse
        // projection of the homogeneous depth axis gives the light position.
        vec4 light = inverse(viewProj)[2];
        delta = abs(light.w) > 1e-12 ? light.xyz / light.w - worldCenter : -rowW;
#endif
    }
    mat3 basis = mat3(model);
    vec3 local = abs(determinant(basis)) > 1e-20
        ? inverse(basis) * delta : vec3(0.0, 0.0, 1.0);
    vec2 forward = dot(local.xz, local.xz) > 1e-12
        ? normalize(local.xz) : vec2(0.0, 1.0);
    vec3 right = vec3(forward.y, 0.0, -forward.x);
    normal = dot(local, local) > 1e-12 ? normalize(local) : vec3(0.0, 0.0, 1.0);
    vec3 up = cross(normal, right);
    float angle = abs(forward.y) < 1e-7
        ? sign(forward.x) * 1.57079632679 : atan(forward.x, forward.y);
    float view = angle * 1.27323954473516;
    int sector = int(floor(view)) & 7;
    // Keep the native view around each capture. Blend across the middle
    // half of the sector, including 315 -> 0, without sliding across the atlas.
    uint weight = uint(smoothstep(0.25, 0.75, fract(view)) * 1023.0 + 0.5);
    if (weight == 1023u) {
        sector = (sector + 1) & 7;
        weight = 0u;
    }
    blendBits = (uint(sector) << 16u) | (weight << 19u);
    vec2 tile = vec2(sector & 3, sector >> 2);
    vec2 corner = vec2(offset.x > 0.0 ? 1.0 : 0.0, offset.y > 0.0 ? 0.0 : 1.0);
    // 80 texels of unlit albedo plus an eight-texel gutter on each side.
    atlasUV = (tile * 96.0 + 8.0 + corner * 80.0) / vec2(384.0, 192.0);
    return center + right * offset.x + up * offset.y;
}
#endif
