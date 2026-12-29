// Push block of the three screen GI compute passes (GiPush in ScreenGi.cpp).
layout(push_constant) uniform Push {
    mat4 invViewProj;
    vec4 params;   // x = emissive triangles, y = near distance, z = max distance (bounce helper)
    vec4 params2;  // x = frame seed, y = env intensity, z = packed lights|hair, w = texture pages
    uvec4 shape;   // trace width, trace height, samples, spatial filter radius
    uvec4 full;    // viewport width, viewport height, resolution scale, unused
} pc;

bool giCheckerActive(ivec2 pixel) {
    return ((pixel.x ^ pixel.y ^ int(pc.params2.x)) & 1) == 0;
}

float giNearDistance() {
    return min(min(pc.params.y, pc.params.z), 3.0);
}

// Sample both checker colours across blocks, even on a stationary camera.
bool giStatsPixel(ivec2 p) {
    int block = (p.x >> 3) + 3*(p.y >> 3);
    return (p.y & 7) == ((block >> 1) & 7) && (p.x & 7) == (block & 7);
}
