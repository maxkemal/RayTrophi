#version 460
#extension GL_EXT_ray_tracing : require
struct Payload { uvec4 word[8]; };
layout(location = 0) rayPayloadInEXT Payload payload;
void main()
{
    payload.word[0] = uvec4(0xA1B2C3D4u, 0u, 0u, 0u);
    payload.word[7].w = 0x01020304u;
}
