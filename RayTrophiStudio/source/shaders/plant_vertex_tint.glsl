#ifndef RT_PLANT_VERTEX_TINT
#define RT_PLANT_VERTEX_TINT

// The high tag is distinct from cards and opaque ribbons. Strip it before
// the ordinary material lookup in both the colour and depth/shadow passes.
bool hasPlantTint(uint id) {
    return (id & 0xe0000000u) == 0x20000000u;
}

vec3 plantVertexTint(uint id) {
    if (!hasPlantTint(id)) return vec3(1.0);
    uvec3 rgb = (uvec3(id) >> uvec3(16, 20, 25)) & uvec3(15, 31, 15);
    vec3 root = vec3(rgb) / vec3(8.0, 16.0, 8.0);
    return root * root;
}
#endif
