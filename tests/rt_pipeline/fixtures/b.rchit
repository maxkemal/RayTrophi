#version 460
#extension GL_EXT_ray_tracing : require
struct Payload { uvec4 word[8]; };
layout(location = 0) rayPayloadInEXT Payload payload;
void main() { payload.word[0].x ^= 0xC11E0002u; }
