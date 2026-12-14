#version 450

// ===========================================================================
// Visibility Buffer vertex pass (docs/dev/MESHLET_STREAMING_ROADMAP.md, Faz 4B).
//
// Portable across Vulkan 1.1 & 1.2 (PC + Android): gl_InstanceIndex receives
// visCmds[i].firstInstance = meshletId without requiring shaderDrawParameters.
// ===========================================================================

layout(location = 0) in vec3 inPosition;

struct MeshletGpuDesc {
    vec4  boundSphere;
    vec4  cone;
    uint  firstIndex;
    uint  indexCount;
    int   vertexOffset;
    uint  lodLevel;
    float error;
    float parentError;
    uint  flags;
    uint  instanceSlot;
};

layout(set = 0, binding = 0, std430) readonly buffer Meshlets {
    MeshletGpuDesc meshlets[];
};

layout(set = 0, binding = 1, std430) readonly buffer InstanceMatrices {
    mat4 instanceMatrices[];
};

layout(push_constant) uniform VisDrawPush {
    mat4 viewProj;
} pc;

invariant gl_Position;

layout(location = 0) flat out uint vMeshletId;

void main() {
    uint meshletId = uint(gl_InstanceIndex);
    uint slot = meshlets[meshletId].instanceSlot;
    mat4 model = instanceMatrices[slot];
    model[0].w = 0.0;
    model[1].w = 0.0;
    model[2].w = 0.0;
    model[3].w = 1.0;
    vec4 worldPos = model * vec4(inPosition, 1.0);
    gl_Position = pc.viewProj * worldPos;
    vMeshletId = meshletId;
}
