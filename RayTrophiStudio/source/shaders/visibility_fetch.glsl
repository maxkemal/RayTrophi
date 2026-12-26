// Single-pass drawing (docs/dev/VISIBILITY_RENDER_PLAN.md): the surface under a
// pixel is rebuilt from {draw, instance, triangle} ids instead of being drawn a
// second time. Mirrors material_preview.vert; change both together.
// C++ mirror of VisDraw: src/Viewport/VisibilityRaster.cpp.
#ifndef RT_VISIBILITY_FETCH_GLSL
#define RT_VISIBILITY_FETCH_GLSL

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer VisFloats { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer VisUints  { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer VisMatrices { vec4 v[]; };

layout(buffer_reference, std430, buffer_reference_align = 8) writeonly buffer VisSeen { uvec2 v[]; };

const uint VIS_PREVIOUS_VALID = 1u;
const uint VIS_INDEXED        = 2u;
const uint VIS_INDIRECT       = 4u;

struct VisDraw {
    uvec2 position, normal, uv, material, index;
    uvec2 instances, previousInstances, previousPosition;
    uvec2 command;        // VkDrawIndexedIndirectCommand / VkDrawIndirectCommand
    uint  firstIndex;     // direct draws; indirect ones read the command
    int   vertexOffset;
    uint  flags;
    uint  seenFrame;
    uvec2 seen;           // raster_cull.comp Seen[]; 0 = draw is not GPU culled
};
layout(set = 1, binding = 0) uniform usampler2D visIds;
layout(set = 1, binding = 1, std430) readonly buffer VisDrawTable { VisDraw visDraws[]; };

vec3 visVec3(uvec2 address, uint i) {
    VisFloats f = VisFloats(address);
    return vec3(f.v[i * 3u], f.v[i * 3u + 1u], f.v[i * 3u + 2u]);
}

// What the vertex stage would have interpolated, plus analytic screen derivatives.
// (visFragCoord, visFrontFacing, visWorldDx/Dy, visDepthWidth are declared in
// material_preview_frag.frag: its includes read them through the MP_* names.)
vec2 visUvDx, visUvDy;
vec3 visNormalDx, visNormalDy;   // of normalize(vWorldNormal)
float visQuadKey;                // equal inside a quad only on one triangle

struct VisVertex {
    vec3 world, normal, previousOffset, object;
    vec2 uv;
};

bool visReconstruct() {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    uvec2 id = texelFetch(visIds, pixel, 0).xy;
    visQuadKey = float((id.x * 2654435761u ^ id.y * 40503u) >> 12u);
    if (id.x == 0u) return false;
    VisDraw d = visDraws[(id.x >> 20u) - 1u];
    uint instance = id.x & 0xfffffu;
    if (d.seen != uvec2(0u)) {
        uint source = uint(VisMatrices(d.previousInstances).v[instance * 4u].w);
        if (source != 0u) VisSeen(d.seen).v[source - 1u].x = d.seenFrame;
    }

    uint first = d.firstIndex;
    int base = d.vertexOffset;
    if ((d.flags & VIS_INDIRECT) != 0u) {
        VisUints c = VisUints(d.command);
        first = c.v[2];
        base = (d.flags & VIS_INDEXED) != 0u ? int(c.v[3]) : 0;
    }
    uvec3 corner = first + id.y * 3u + uvec3(0u, 1u, 2u);
    if ((d.flags & VIS_INDEXED) != 0u) {
        VisUints ix = VisUints(d.index);
        corner = uvec3(ix.v[corner.x], ix.v[corner.y], ix.v[corner.z]);
    }
    corner = uvec3(ivec3(corner) + base);

    VisMatrices im = VisMatrices(d.instances);
    vec4 c0 = im.v[instance * 4u], c1 = im.v[instance * 4u + 1u];
    vec4 c2 = im.v[instance * 4u + 2u], c3 = im.v[instance * 4u + 3u];
    vObjectRandom = c0.w;
    float packedWind = c3.w;
    vec2 windLookup = vec2(c1.w, c2.w);
    mat4 model = mat4(vec4(c0.xyz, 0.0), vec4(c1.xyz, 0.0), vec4(c2.xyz, 0.0), vec4(c3.xyz, 1.0));
    mat3 worldToObject = inverse(mat3(model));
    mat3 normalMatrix = transpose(worldToObject);

    uint material = VisUints(d.material).v[corner.x];   // flat: provoking vertex
    bool card = isPlantCard(material);
    bool moving = (d.flags & VIS_PREVIOUS_VALID) != 0u && rayFusionFrame.motionMeta.x > 0.5;
    mat4 previousModel = model;
    float previousWind = packedWind;
    if (moving) {
        VisMatrices pm = VisMatrices(d.previousInstances);
        vec4 p0 = pm.v[instance * 4u], p1 = pm.v[instance * 4u + 1u];
        vec4 p2 = pm.v[instance * 4u + 2u], p3 = pm.v[instance * 4u + 3u];
        previousWind = p3.w;
        previousModel = mat4(vec4(p0.xyz, 0.0), vec4(p1.xyz, 0.0), vec4(p2.xyz, 0.0), vec4(p3.xyz, 1.0));
    }

    VisVertex vtx[3];
    vec4 clip[3];
    uint blendBits = 0u;
    for (int k = 0; k < 3; ++k) {
        uint i = corner[k];
        vec3 position = visVec3(d.position, i);
        vec3 n = visVec3(d.normal, i);
        VisFloats uvs = VisFloats(d.uv);
        vec2 tc = vec2(uvs.v[i * 2u], uvs.v[i * 2u + 1u]);
        WindRecord record;
        bool hierarchical = loadWindRecord(i, packedWind, windLookup, record);
        vec3 rest = position, posed;
        vec2 cardUV = vec2(0.0);
        if (card) {
            uint bits;
            rest = facePlantCard(position, tc, model, pc.viewProj, pc.cameraPos.xyz, cardUV, n, bits);
            if (k == 0) blendBits = bits;
            posed = hierarchical ? bendPlantCard(rest, position.y, record, mat3(model), false) : rest;
        } else {
            posed = applyFoliageWind(position, packedWind);
            if (hierarchical) posed = evalWindRecord(posed, record, mat3(model), false, n);
        }
        vec4 world = model * vec4(posed, 1.0);
        clip[k] = pc.viewProj * world;
        vtx[k].world = world.xyz;
        vec3 wn = normalMatrix * n;
        float len = length(wn);
        vtx[k].normal = len < 1e-5 ? vec3(0.0, 1.0, 0.0) : wn / len;
        vtx[k].uv = card ? cardUV : vec2(tc.x, 1.0 - tc.y);
        vtx[k].object = card ? posed : position;
        vtx[k].previousOffset = vec3(0.0);
        if (moving) {
            vec3 before = posed;
            if (card) {
                vec4 e = inverse(rayFusionFrame.prevViewProj)[2];
                vec3 eye = abs(e.w) > 1e-12 ? e.xyz / e.w : pc.cameraPos.xyz;
                vec2 unusedUV; vec3 unusedNormal; uint unusedBits;
                before = facePlantCard(position, tc, previousModel, rayFusionFrame.prevViewProj,
                                       eye, unusedUV, unusedNormal, unusedBits);
                if (hierarchical)
                    before = bendPlantCard(before, position.y, record, mat3(previousModel), true);
            } else if (!(hierarchical && clip[k].w > 60.0)) {
                before = applyFoliageWind(visVec3(d.previousPosition, i), previousWind);
                vec3 unusedNormal = n;
                if (hierarchical)
                    before = evalWindRecord(before, record, mat3(previousModel), true, unusedNormal);
            }
            vtx[k].previousOffset = (previousModel * vec4(before, 1.0)).xyz - world.xyz;
        }
    }

    // Homogeneous edge functions about this pixel: valid with corners behind the
    // eye, and free of the cancellation screen-space areas suffer on tiny triangles.
    vec2 toNdc = 2.0 / postC.xy;
    vec2 ndc = gl_FragCoord.xy * toNdc - 1.0;
    vec2 p0 = clip[0].xy - ndc * clip[0].w;
    vec2 p1 = clip[1].xy - ndc * clip[1].w;
    vec2 p2 = clip[2].xy - ndc * clip[2].w;
    vec3 w = vec3(clip[0].w, clip[1].w, clip[2].w);
    vec3 e = vec3(p1.x * p2.y - p1.y * p2.x, p2.x * p0.y - p2.y * p0.x, p0.x * p1.y - p0.y * p1.x);
    vec3 ex = vec3(p1.y * w.z - w.y * p2.y, p2.y * w.x - w.z * p0.y, p0.y * w.y - w.x * p1.y) * toNdc.x;
    vec3 ey = vec3(w.y * p2.x - p1.x * w.z, w.z * p0.x - p2.x * w.x, w.x * p1.x - p0.x * w.y) * toNdc.y;
    float sum = e.x + e.y + e.z;
    if (sum == 0.0) return false;
    visFrontFacing = sum < 0.0;
    vec3 b = e / sum;
    // Next pixel's barycentrics; a horizon crossing keeps the first-order step.
    float sx = sum + ex.x + ex.y + ex.z, sy = sum + ey.x + ey.y + ey.z;
    vec3 bx = sx * sum > 0.0 ? (e + ex) / sx - b : (ex - b * (ex.x + ex.y + ex.z)) / sum;
    vec3 by = sy * sum > 0.0 ? (e + ey) / sy - b : (ey - b * (ey.x + ey.y + ey.z)) / sum;
    // A pixel centre is inside its triangle; rounding may leave it a hair out.
    b = clamp(b, vec3(0.0), vec3(1.0));
    b /= b.x + b.y + b.z;

#define VIS_MIX(f, t) (vtx[0].f * (t).x + vtx[1].f * (t).y + vtx[2].f * (t).z)
    vWorldPos = VIS_MIX(world, b);
    visWorldDx = VIS_MIX(world, bx);
    visWorldDy = VIS_MIX(world, by);
    vWorldNormal = VIS_MIX(normal, b);
    vec3 unit = normalize(vWorldNormal);
    visNormalDx = normalize(vWorldNormal + VIS_MIX(normal, bx)) - unit;
    visNormalDy = normalize(vWorldNormal + VIS_MIX(normal, by)) - unit;
    vTexCoord = VIS_MIX(uv, b);
    visUvDx = VIS_MIX(uv, bx);
    visUvDy = VIS_MIX(uv, by);
    vObjectPos = VIS_MIX(object, b);
    vPreviousOffset = VIS_MIX(previousOffset, b);
#undef VIS_MIX
    vec3 zs = vec3(clip[0].z, clip[1].z, clip[2].z);
    float clipW = dot(b, w);
    float depth = dot(b, zs) / clipW;
    visDepthWidth = abs(dot(b + bx, zs) / dot(b + bx, w) - depth) +
                    abs(dot(b + by, zs) / dot(b + by, w) - depth);
    visFragCoord = vec4(gl_FragCoord.xy, depth, 1.0 / clipW);

    vMaterialID = material | blendBits;
    vPlantTint = plantVertexTint(material);
    if (hasPlantTint(material)) vMaterialID &= 0xffffu;
    vObjectOrigin = model[3].xyz;
    vWorldToObject0 = worldToObject[0];
    vWorldToObject1 = worldToObject[1];
    vWorldToObject2 = worldToObject[2];

    // The frame's depth snapshot is the exact raster value the shadow, GI and
    // occlusion lookups compare against. A nearer one means a forward-drawn
    // surface covers this pixel, so shading it would be thrown away.
    bool packedDepth = rtShadowMeta.x == 0x414f4431u;
    if ((packedDepth || rtShadowMeta.x == 0x52545349u) &&
        all(lessThan(uvec2(pixel), rtShadowMeta.yz))) {
        uint at = uint(pixel.y) * rtShadowMeta.y + uint(pixel.x);
        float exact = uintBitsToFloat(packedDepth ? rtShadowPixels[at >> 1u][at & 1u]
                                                  : rtShadowPixels[at].y);
        float slack = 4e-7 + 0.02 * (1.0 - depth) + visDepthWidth;
        if (exact < depth - slack) return false;
        if (exact < 1.0 && abs(exact - depth) <= slack) visFragCoord.z = exact;
    }
    return true;
}
#endif
