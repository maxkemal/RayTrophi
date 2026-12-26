#include "fauna_atlas.glsl"
#include "fauna_coverage.glsl"

layout(buffer_reference, scalar, buffer_reference_align=16) readonly buffer FaunaRecords {
    vec4 record[];
};

float faunaHitCoverage(uint64_t address, vec2 bc) {
    FaunaRecords records = FaunaRecords(address);
    uint base = uint(gl_PrimitiveID) * 6u;
    uint block = floatBitsToUint(records.record[base+5].w);
    if (block == 0u) return 1.0;
    uint64_t table = uint64_t(floatBitsToUint(records.record[base+1].w)) |
                     (uint64_t(floatBitsToUint(records.record[base+3].w)) << 32);
    CoatTable t = CoatTable(table);
    if ((t.data[t.header[0]+block] & 0x80000000u) == 0u) return 1.0;
    vec3 weights = vec3(1.0 - bc.x - bc.y, bc);
    vec2 uv = vec2(0);
    for (uint i = 0; i < 3u; ++i) {
        uint vertex = floatBitsToUint(records.record[base+2u*i].w);
        uint at = t.header[1] + vertex * 6u;
        uv += weights[i] * uintBitsToFloat(uvec2(t.data[at+4], t.data[at+5]));
    }
    // Ray hits lack screen derivatives. Sample the authored LOD's base level.
    return membraneAlpha(t, block, uv, vec2(0), vec2(0));
}
