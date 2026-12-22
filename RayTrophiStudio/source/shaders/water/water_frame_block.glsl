// W2b: tail of the water UBO (no include guard: it is pasted INTO the uniform
// block of water_raster_slw.frag and water_river_common.glsl). Mirrors the end
// of GpuSlwUniforms (WaterVulkanRenderer.cpp).
    mat4 motionViewProj;     // this frame, without the temporal jitter
    mat4 prevViewProj;       // the previous frame, without its jitter
    mat4 sunCascade[4];      // the scene shadow atlas's cascades of the sun
    vec4 sunCascadeRect[4];  // their tiles in the atlas (uv offset, uv size)
    vec4 sunShadow;          // x = cascade count (0 = no atlas), y = atlas texel, z = depth bias, w = normal offset (m)
    vec4 cloudShadow;        // xy = map centre XZ (m), z = 1 / map extent, w = bound
    vec4 temporal;           // x = previous frame valid, y = water seconds since it
