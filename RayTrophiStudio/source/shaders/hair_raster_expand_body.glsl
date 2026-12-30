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
void main(){
    uint lid=gl_GlobalInvocationID.x;if(lid>=pc.Kmax)return; // Kmax = chunk child count
    uint tid=pc.groomIndex+lid; // groomIndex = first child in this chunk
    uint P=pc.pointsPerStrand,kids=max(pc.childrenPerGuide,1u);
    vec4 pts[MAX_P];uint packedCoat;
    bool valid=expandStrand(tid,kids,P,pts,packedCoat);
    uint colorBase=pc.guideColorOffset+pc.guideCount;
    vec3 color=vec3(uintBitsToFloat(guideCoat[colorBase]),uintBitsToFloat(guideCoat[colorBase+1u]),uintBitsToFloat(guideCoat[colorBase+2u]));
    if((packedCoat&0xff000000u)!=0u){
        color=vec3(packedCoat&255u,(packedCoat>>8u)&255u,(packedCoat>>16u)&255u)*(1./255.);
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
        vertices[dst++]=vec4(a,float(i)/float(P-1u));
        vertices[dst++]=vec4(pc.avgScale,color);
        vertices[dst++]=vec4(b,float(i+1u)/float(P-1u));
        vertices[dst++]=vec4(pc.avgScale,color);
    }
}
