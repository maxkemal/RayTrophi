// Parameter block shared by volumetric_light_scatter.comp and
// volumetric_light_integrate.comp. Layout: Viewport/VolumetricLight.cpp (ParamsGPU).
layout(std430, binding = 3) readonly buffer VolumetricLightParams {
    vec4 origin;      // xyz camera,            w = 1: LUTs light the medium
    vec4 lowerLeft;   // xyz image plane corner, w = 1: air scattering on
    vec4 horizontal;  // xyz,                   w = 1: height fog on
    vec4 vertical;    // xyz
    vec4 fogA;        // density (1/m), height (m), falloff (1/m), distance (m)
    vec4 fogB;        // albedo rgb, anisotropy g
    vec4 prevOrigin;  // xyz previous camera,   w = 1: the history is usable
    vec4 prevLowerLeft;
    vec4 prevHorizontal;
    vec4 prevVertical;
    vec4 dust;        // extinction (1/m), top (scene y, m), falloff (1/m), anisotropy g
    vec4 noise;       // amount 0..1, 1 / scale (1/m), frame index, history weight
    vec4 drift;       // xyz noise offset (m), w = sun gain of the dust
    vec4 lightDir;    // xyz toward the light the cascades belong to, w = cascade count
    vec4 cloud;       // shadow map centre x, z, 1 / extent, 1 = present
    vec4 shadow;      // atlas texel, reach of the cascades (m, 0 = unknown), unused
    vec4 cascadeRect[4];
    mat4 cascade[4];
} vl;
