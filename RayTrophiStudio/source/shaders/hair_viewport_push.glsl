#ifndef HAIR_VIEWPORT_PUSH_GLSL
#define HAIR_VIEWPORT_PUSH_GLSL
layout(push_constant) uniform HairViewportPush {
    mat4 viewProj;
    vec4 camera,ambient,postA,postB;
    uint lightCount,lightingMode,materialCount,pad;
} pc;
vec3 hairSafeNormalize(vec3 v,vec3 fallback){float d=dot(v,v);return d>1e-14?v*inversesqrt(d):fallback;}
vec3 hairView(vec3 p){return pc.camera.w>0.5?pc.camera.xyz:hairSafeNormalize(pc.camera.xyz-p,vec3(0,0,1));}
#endif
