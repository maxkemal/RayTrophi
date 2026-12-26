// Light volume grid: the near part (0..VL_RANGE) of the air + fog medium, lit
// through the sun's shadow cascades. One definition of the grid for the two
// compute passes that build it and for raster_post.comp that reads it.
// Host side: Viewport/VolumetricLight.h.
#ifndef VOLUMETRIC_LIGHT_COMMON_GLSL
#define VOLUMETRIC_LIGHT_COMMON_GLSL

const ivec3 VL_GRID = ivec3(160, 90, 64);
// MUST be a slice end of the aerial froxel (afSliceEndDepth(1) = 250 m): the
// reader subtracts the froxel's own first 250 m, and only at a slice end is
// that value exact rather than interpolated.
const float VL_RANGE = 250.0;

// Quadratic slices: 6 cm at the camera, 7.8 m at the far end.
float vlDepthOf(float w) { return VL_RANGE * w * w; }
float vlCoordOf(float viewDepth) { return sqrt(clamp(viewDepth / VL_RANGE, 0.0, 1.0)); }

#endif
