#version 450
#extension GL_GOOGLE_include_directive : enable

#include "water_common.glsl"

layout(location = 0) in vec2 inLocalXZ;
layout(location = 1) in float inRingIndex;
layout(location = 2) in float inMorphFactor;

// REPEAT Texture2DArray, 4 layers per wave set (W1):
//   layer base+0 = 16 m detail, +1 = 64 m mid, +2 = 256 m swell, +3 = 1024 m long swell
layout(set = 0, binding = 0) uniform sampler2DArray uAnimatedWaves;

layout(push_constant) uniform ClipmapPush {
    mat4 viewProj;
    vec4 cameraPosElevation; // xyz = camera world pos, w = base water elevation
    vec4 cascadeOriginSpan;  // xy = snapped origin XZ, z = dominant wavelength (m), w = displacement scale
    vec4 waveSet;            // x = first wave layer + R/4 (run-up, W4a), y = water time / T, z = T (s), w = Hb (m)
    vec4 shoreRegion;        // W4a: originX, originZ, 1/sizeX, 1/sizeZ (0 = no shore field)
} pc;

// W4a baked shore field: depth-limited waves near land.
layout(set = 0, binding = 6) uniform sampler2D uShoreField;
#include "water_shore_field.glsl"
// W4b dynamic waves (wakes, footsteps, impacts): world-locked toroidal grid.
layout(set = 0, binding = 7) uniform sampler2D uDynamicWaves;
#include "water_dynamic.glsl"

layout(location = 0) out vec3 outWorldPos;
layout(location = 1) out vec2 outWaveUV;
layout(location = 2) out float outWaveHeight;
layout(location = 3) out float outCrestFoam;
// 1 when the CAMERA is below the displaced surface at its own XZ. The fragment
// shader picks the underside path from this, not from dot(normal, view): a
// steep crest seen at grazing angle from above is not "underwater" (K2).
layout(location = 4) flat out float outCameraBelowSurface;
// The same piece of surface (same rest XZ) at the previous frame (W2b).
layout(location = 5) out vec3 outPrevWorldPos;

// The wave textures as the previous frame drew them, same layers.
layout(set = 0, binding = 10) uniform sampler2DArray uPrevWaves;

// Vertex spacing of clipmap ring 0: WaterCascadeManager::buildClipmapMesh(15, 32, 6.0)
// in WaterVulkanRenderer.cpp -> 2 * 6 m / 32. Ring r has spacing * 2^r.
const float WATER_CLIPMAP_RING0_SPACING = 0.375;

// Fraction of a cascade's displacement a mesh of spacing `s` can carry. A
// wave shorter than ~4 vertices cannot be drawn as geometry: sampled anyway it
// aliases into random spikes and folded slivers (the "flat white triangles"
// at grazing view on big seas). Those waves stay in the per-pixel normal.
float waterResolvableWeight(float bandWavelength, float s) {
    return 1.0 - smoothstep(bandWavelength * 0.125, bandWavelength * 0.5, s);
}

// Horizontal + vertical displacement of the four cascades with this vertex's
// resolvability fades (the fold limit differentiates exactly what is drawn).
vec3 waterFadedDisplacement(vec2 xz, float lb, float f0, float f1, float f2, float f3) {
    return textureLod(uAnimatedWaves, vec3(xz / 16.0,   lb + 0.0), 0.0).xyz * f0 +
           textureLod(uAnimatedWaves, vec3(xz / 64.0,   lb + 1.0), 0.0).xyz * f1 +
           textureLod(uAnimatedWaves, vec3(xz / 256.0,  lb + 2.0), 0.0).xyz * f2 +
           textureLod(uAnimatedWaves, vec3(xz / 1024.0, lb + 3.0), 0.0).xyz * f3;
}

void main() {
    vec2 baseWorldXZ = pc.cascadeOriginSpan.xy + inLocalXZ;

    // Continuous spacing: morph runs 0 -> 1 toward a ring's outer edge, where
    // the next ring (twice the spacing) starts, so the weight has no seam.
    float spacing = WATER_CLIPMAP_RING0_SPACING * exp2(inRingIndex) * (1.0 + inMorphFactor);
    // Where each band carries its energy: the sea's dominant wavelength,
    // clamped into the band (WaterSpectrum.h kWaterCascadeBands edges at
    // k = 1.40, 0.35, 0.0875 rad/m -> 4.49, 17.95, 71.8 m).
    float peak = pc.cascadeOriginSpan.z;
    float detailFade = waterResolvableWeight(clamp(peak, 0.5, 4.488), spacing);
    float midFade    = waterResolvableWeight(clamp(peak, 4.488, 17.95), spacing);
    float swellFade  = waterResolvableWeight(clamp(peak, 17.95, 71.81), spacing);
    float longFade   = waterResolvableWeight(max(peak, 71.81), spacing);

    float lb = floor(pc.waveSet.x);
    vec4 w0 = textureLod(uAnimatedWaves, vec3(baseWorldXZ / 16.0,   lb + 0.0), 0.0) * detailFade;
    vec4 w1 = textureLod(uAnimatedWaves, vec3(baseWorldXZ / 64.0,   lb + 1.0), 0.0) * midFade;
    vec4 w2 = textureLod(uAnimatedWaves, vec3(baseWorldXZ / 256.0,  lb + 2.0), 0.0) * swellFade;
    vec4 w3 = textureLod(uAnimatedWaves, vec3(baseWorldXZ / 1024.0, lb + 3.0), 0.0) * longFade;

    vec3 disp = w0.xyz + w1.xyz + w2.xyz + w3.xyz;
    // Keep displacement strictly continuous across clipmap ring seams.
    // Scaling by inMorphFactor (1.0 -> 0.85) previously opened a 15% tear at every ring edge.
    float dispScale = pc.cascadeOriginSpan.w;

    // ★ Fold limit. A steep or height-scaled sea pushes neighbouring vertices
    // past each other horizontally: the triangle turns inside out and shows as
    // a flat sheet (lit as a mirror of the horizon: the "white triangles").
    // Measure the displacement Jacobian AT THIS MESH'S SPACING (what inverts a
    // triangle is the discrete one), J(s) = det(I + s A), and shrink only the
    // horizontal part to the largest s in [0,1] that keeps J >= kMinJacobian.
    const float kMinJacobian = 0.2;
    vec2 dX = (waterFadedDisplacement(baseWorldXZ + vec2(spacing, 0.0), lb,
                                      detailFade, midFade, swellFade, longFade).xz - disp.xz) * dispScale / spacing;
    vec2 dZ = (waterFadedDisplacement(baseWorldXZ + vec2(0.0, spacing), lb,
                                      detailFade, midFade, swellFade, longFade).xz - disp.xz) * dispScale / spacing;
    // A = [[dDx/dx, dDx/dz], [dDz/dx, dDz/dz]]
    float trA = dX.x + dZ.y;
    float detA = dX.x * dZ.y - dZ.x * dX.y;
    float chopScale = 1.0;
    if (1.0 + trA + detA < kMinJacobian) {
        // Smallest positive root of detA s^2 + trA s + (1 - kMinJacobian) = 0.
        float c = 1.0 - kMinJacobian;
        float sRoot;
        if (abs(detA) < 1e-6) {
            sRoot = (trA < 0.0) ? (-c / trA) : 1.0;
        } else {
            float disc = trA * trA - 4.0 * detA * c;
            float r = sqrt(max(disc, 0.0));
            float s1 = (-trA - r) / (2.0 * detA);
            float s2 = (-trA + r) / (2.0 * detA);
            sRoot = 1.0;
            if (s1 > 0.0) sRoot = min(sRoot, s1);
            if (s2 > 0.0) sRoot = min(sRoot, s2);
        }
        chopScale = clamp(sRoot * 0.95, 0.0, 1.0);
    }
    disp.xz *= chopScale;

    // W4a shoaling: a wave cannot be taller than the water under it. Without
    // this the open-sea FFT kept full height on a 20 cm beach shelf and its
    // troughs dug through the sand (the shore flickered between water and
    // ground). On land (depth 0) the surface rests at its still level.
    WaterShoreSample shore = waterSampleShore(uShoreField, pc.shoreRegion, baseWorldXZ);
    float shoal = 1.0;
    if (shore.valid > 0.5) {
        float amp = length(disp * dispScale);
        shoal = waterShoalLimit(shore.depth, amp);
        disp *= shoal;
    }
    // Swash: the surface itself climbs the beach and drains (the waterline
    // moves on the sand; foam alone pulsing on a fixed line read as fake).
    vec4 surfWave = vec4(pc.waveSet.w, pc.waveSet.z, fract(pc.waveSet.x) * 4.0, pc.waveSet.y);
    WaterSurf surf = waterSurfAt(shore, baseWorldXZ, surfWave);

    vec3 displaced = vec3(
        baseWorldXZ.x + disp.x * dispScale,
        pc.cameraPosElevation.w + disp.y * dispScale + surf.level +
            waterDynamicHeight(uDynamicWaves, baseWorldXZ, pc.cameraPosElevation.xz),
        baseWorldXZ.y + disp.z * dispScale
    );

    // Only the waves are taken back a frame. The limits above, the swash and
    // the wakes change too slowly to matter over one frame.
    vec3 prevDisp = textureLod(uPrevWaves, vec3(baseWorldXZ / 16.0,   lb + 0.0), 0.0).xyz * detailFade +
                    textureLod(uPrevWaves, vec3(baseWorldXZ / 64.0,   lb + 1.0), 0.0).xyz * midFade +
                    textureLod(uPrevWaves, vec3(baseWorldXZ / 256.0,  lb + 2.0), 0.0).xyz * swellFade +
                    textureLod(uPrevWaves, vec3(baseWorldXZ / 1024.0, lb + 3.0), 0.0).xyz * longFade;
    prevDisp.xz *= chopScale;
    outPrevWorldPos = displaced + (prevDisp * shoal - disp) * dispScale;

    outWorldPos = displaced;
    outWaveUV = baseWorldXZ / 64.0;
    outWaveHeight = disp.y * dispScale;
    // Kept for the interface; the fragment shader reads foam per pixel (a
    // per-vertex value spreads over a whole coarse triangle).
    outCrestFoam = clamp(max(w0.w, w1.w), 0.0, 1.0);

    // Surface height at the camera (undisplaced lookup; horizontal chop moves
    // it by a fraction of a metre, far inside the meniscus band).
    vec2 camXZ = pc.cameraPosElevation.xz;
    float camWave = textureLod(uAnimatedWaves, vec3(camXZ / 16.0,   lb + 0.0), 0.0).y +
                    textureLod(uAnimatedWaves, vec3(camXZ / 64.0,   lb + 1.0), 0.0).y +
                    textureLod(uAnimatedWaves, vec3(camXZ / 256.0,  lb + 2.0), 0.0).y +
                    textureLod(uAnimatedWaves, vec3(camXZ / 1024.0, lb + 3.0), 0.0).y;
    outCameraBelowSurface =
        (pc.cameraPosElevation.y < pc.cameraPosElevation.w + camWave * dispScale) ? 1.0 : 0.0;
    gl_Position = pc.viewProj * vec4(displaced, 1.0);
}
