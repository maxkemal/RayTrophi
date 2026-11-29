// Mirrors the 128-byte MotionParamsGPU record in VulkanMotionHistory.h.
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer MotionParamsRef {
    vec4 prevOrigin;
    vec4 prevLowerLeft;
    vec4 prevHorizontal;
    vec4 prevVertical;
    vec4 jitter;
    uvec4 instAddr;  // current instance array lo/hi, previous array lo/hi
    uvec4 info;      // instance count, flags, dispatch index, unused
    uvec4 skinInfo;  // previous skinned-position table lo/hi, BLAS count, valid
};

// VkAccelerationStructureInstanceKHR = 4 uvec4: three transform rows, then IDs.
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer TlasInstanceWords {
    uvec4 w[];
};

const uint MOTION_FLAG_HISTORY = 1u;
const uint MOTION_FLAG_OBJECTS = 2u;
const uint MOTION_FLAG_HALTON = 4u;
const uint MOTION_FLAG_PREV_CAMERA = 8u;

void motionInstanceRows(uint64_t addr, uint i, out vec4 r0, out vec4 r1, out vec4 r2) {
    TlasInstanceWords inst = TlasInstanceWords(addr);
    r0 = uintBitsToFloat(inst.w[i * 4u]);
    r1 = uintBitsToFloat(inst.w[i * 4u + 1u]);
    r2 = uintBitsToFloat(inst.w[i * 4u + 2u]);
}

vec3 motionTransformPoint(vec4 r0, vec4 r1, vec4 r2, vec3 point) {
    vec4 p = vec4(point, 1.0);
    return vec3(dot(r0, p), dot(r1, p), dot(r2, p));
}
