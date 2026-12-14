#version 450

// ===========================================================================
// Visibility Buffer fragment pass (docs/dev/MESHLET_STREAMING_ROADMAP.md, Faz 4B).
// Writes compact 64-bit (meshletId + 1, primitiveId) to R32G32_UINT with zero
// texture fetches and zero lighting cost.
// ===========================================================================

layout(location = 0) flat in uint vMeshletId;
layout(location = 0) out uvec2 outVis;

void main() {
    outVis = uvec2(vMeshletId + 1u, uint(gl_PrimitiveID));
}
