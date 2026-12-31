// Existing viewport line-list (two vec4s/vertex), same child CPs as RT.
// Push ABI: 120 bytes, RT names reused for raster dispatch metadata.
layout(local_size_x=64) in;
layout(std430,set=0,binding=0) readonly buffer GuideBuf {vec4 guidePts[];};
layout(std430,set=0,binding=1) writeonly buffer VertexBuf {vec4 vertices[];};
layout(std430,set=0,binding=3) readonly buffer GuideCoatBuf {uint guideCoat[];};
layout(push_constant) uniform PC {
    mat4 transform;
    uint guideOffset,guideCount,childrenPerGuide,pointsPerStrand;
    uint Kmax,useBSpline,groomIndex,segmentBase;
    float avgScale,childRadius,clumpiness,frizz;
    uint childBaseSeed,guideColorOffset;
} pc;
#define HAIR_RASTER_BIND_CACHE
#define HAIR_RASTER_SPLIT_PAYLOAD
#include "hair_expand_shared.glsl"
uint hairMatHash(uint v){uint st=v*747796405u+2891336453u,w=((st>>((st>>28u)+4u))^st)*277803737u;return (w>>22u)^w;}
void main(){
    uint lid=gl_GlobalInvocationID.x;if(lid>=pc.Kmax)return; // Kmax = chunk child count
    uint tid=pc.groomIndex+lid; // groomIndex = first child in this chunk
    uint P=pc.pointsPerStrand,kids=max(pc.childrenPerGuide,1u);
    vec4 pts[MAX_P];uint packedCoat;
    bool valid=expandStrand(tid,kids,P,pts,packedCoat);
    uint colorBase=pc.guideColorOffset+pc.guideCount;
    uint materialIndex=guideCoat[colorBase+7u];bool physical=materialIndex!=0xffffffffu;
    vec3 color=vec3(uintBitsToFloat(guideCoat[colorBase]),uintBitsToFloat(guideCoat[colorBase+1u]),uintBitsToFloat(guideCoat[colorBase+2u]));
    bool coat=(packedCoat&0xff000000u)!=0u;
    if(coat)color=vec3(packedCoat&255u,(packedCoat>>8u)&255u,(packedCoat>>16u)&255u)*(1./255.);
    if(physical){
        uint id=(materialIndex<<20u)+tid;
        color=vec3(float(packedCoat&0xffffffu),float(hairMatHash(id*1973u))*(1./4294967296.),float(hairMatHash(id*9277u+83492791u))*(1./4294967296.));
    }else if(coat){
        float tint=uintBitsToFloat(guideCoat[colorBase+3u]);
        vec3 tc=vec3(uintBitsToFloat(guideCoat[colorBase+4u]),uintBitsToFloat(guideCoat[colorBase+5u]),uintBitsToFloat(guideCoat[colorBase+6u]));
        color=mix(color,tc,tint);
    }
    uint dst=(pc.segmentBase+lid*(P-1u))*4u; // segmentBase = padding from aligned descriptor base
    for(uint i=0u;i<P-1u;++i){
        // Invalid/bare roots produce a zero-length segment, culled by the same existing geometry shader.
        vec3 a=vec3(0.),b=vec3(0.);if(valid){
            a=(pc.transform*vec4(pts[i].xyz,1.)).xyz;
            b=(pc.transform*vec4(pts[i+1u].xyz,1.)).xyz;
        }
        float u0=float(i)/float(P-1u),u1=float(i+1u)/float(P-1u);
        if(physical){u0=float(materialIndex*2048u+(coat?1024u:0u)+uint(u0*1023.+.5));u1=float(materialIndex*2048u+(coat?1024u:0u)+uint(u1*1023.+.5));}
        vertices[dst++]=vec4(a,u0);
        vertices[dst++]=vec4(pc.avgScale,color);
        vertices[dst++]=vec4(b,u1);
        vertices[dst++]=vec4(pc.avgScale,color);
    }
}
