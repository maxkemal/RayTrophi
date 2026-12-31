#version 450
#include "hair_viewport_push.glsl"
layout(lines) in;
layout(triangle_strip,max_vertices=4) out;
layout(location=0) in float vCoord[];
layout(location=1) in float vThickness[];
layout(location=2) in vec3 vTransmission[];
layout(location=0) flat out vec3 fTransmission;
layout(location=1) out vec3 fPosition;
layout(location=2) flat out vec3 fTangent;
layout(location=3) out vec2 fFiber; // across ribbon, along fiber
layout(location=4) flat out uint fMaterial;
void emitHair(vec3 p,vec3 t,vec3 color,float side,float u,uint material){
    fTransmission=color;fPosition=p;fTangent=t;fFiber=vec2(side,u);fMaterial=material;
    gl_Position=pc.viewProj*vec4(p,1.0);EmitVertex();
}
void main(){
    vec3 p0=gl_in[0].gl_Position.xyz,p1=gl_in[1].gl_Position.xyz,d=p1-p0;
    if(dot(d,d)<1e-12)return;
    vec3 t=normalize(d),v=hairView((p0+p1)*.5);
    vec3 crossT=cross(t,v);
    vec3 fallback=abs(t.y)<.9?normalize(cross(t,vec3(0,1,0))):normalize(cross(t,vec3(1,0,0)));
    vec3 right=hairSafeNormalize(crossT,fallback);
    float w0=max(vThickness[0]*.35,1e-4),w1=max(vThickness[1]*.35,1e-4);
    uint c0=uint(max(vCoord[0],0.)),c1=uint(max(vCoord[1],0.));
    uint mat=min(c0/2048u,max(pc.materialCount,1u)-1u);
    mat|=(c0&1024u)!=0u?0x80000000u:0u;
    float u0=float(c0&1023u)/1023.,u1=float(c1&1023u)/1023.;
    emitHair(p0-right*w0,t,vTransmission[0],-1.,u0,mat);
    emitHair(p0+right*w0,t,vTransmission[0], 1.,u0,mat);
    emitHair(p1-right*w1,t,vTransmission[1],-1.,u1,mat);
    emitHair(p1+right*w1,t,vTransmission[1], 1.,u1,mat);
    EndPrimitive();
}
