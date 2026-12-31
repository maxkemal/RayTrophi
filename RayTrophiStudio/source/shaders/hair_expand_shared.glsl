const float PI     = 3.14159265358979323846;
const float TWO_PI = 6.28318530717958647692;

// ── FastChildRNG (PCG-style counter hash), byte-identical to the C++ version ──────────
uint  g_rngState;
void  rngSeed(uint s) { g_rngState = s * 747796405u + 2891336453u; }
float rngNext() {
    g_rngState = g_rngState * 747796405u + 2891336453u;
    uint w = ((g_rngState >> ((g_rngState >> 28u) + 4u)) ^ g_rngState) * 277803737u;
    w = (w >> 22u) ^ w;
    return float(w >> 8u) * (1.0 / 16777216.0);   // 24-bit mantissa -> [0,1)
}
float rngRange(float lo, float hi) { return lo + (hi - lo) * rngNext(); }

// K-1A: exactly the same packed Surface lanes / area rejection and nearest-three
// rest-guide KD query used by HairChildSurface.h. Header is appended after this
// groom's P*guideCount vec4s. No descriptor, push size or output ABI changes.
const uint NONE = 0xffffffffu;
vec3 safeUnit(vec3 a, vec3 fallback) { return dot(a,a)>1e-16 ? normalize(a) : fallback; }
vec3 surfaceTangent(vec3 e,vec3 n) { return safeUnit(e-n*dot(e,n),safeUnit(cross(n,abs(n.y)<.9?vec3(0,1,0):vec3(1,0,0)),vec3(1,0,0))); }
vec3 alignShape(vec3 x,vec3 a,vec3 b,vec3 t) {
    float c=clamp(dot(a,b),-1.,1.); if(c<-.9999){vec3 ax=surfaceTangent(t,a);return ax*(2.*dot(ax,x))-x;}
    vec3 v=cross(a,b);return x+cross(v,x)+cross(v,cross(v,x))/(1.+c);
}
void nearestThree(uint kb,vec3 root,out uvec3 guides,out vec3 weights) {
    guides=uvec3(NONE); vec3 dist=vec3(1e30);uint stack[64];float bounds[64];int n=1;stack[0]=0u;bounds[0]=0.;
    while(n>0) {
        --n;uint id=stack[n];if(id==NONE||bounds[n]>dist.z)continue;
        vec4 nd=guidePts[kb+2u*id];uvec3 lr=floatBitsToUint(guidePts[kb+2u*id+1u].xyz);
        uint gi=floatBitsToUint(nd.w);vec3 d=root-nd.xyz;float ds=dot(d,d);
        for(int i=0;i<3;++i)if(ds<dist[i]||(ds==dist[i]&&gi<guides[i])) {for(int j=2;j>i;--j){dist[j]=dist[j-1];guides[j]=guides[j-1];}dist[i]=ds;guides[i]=gi;break;}
        float delta=d[lr.z];uint nearID=delta<=0.?lr.x:lr.y,farID=delta<=0.?lr.y:lr.x;
        if(farID!=NONE&&delta*delta<=dist.z){stack[n]=farID;bounds[n++]=delta*delta;}if(nearID!=NONE){stack[n]=nearID;bounds[n++]=0.;}
    }
    weights=vec3(0);float sum=0.;for(int i=0;i<3;++i){if(guides[i]!=NONE){weights[i]=1./max(dist[i],1e-8);sum+=weights[i];}else guides[i]=guides.x;}weights/=sum;
}
// Raster stores a compact dynamic prefix and a resident static suffix.
// RT keeps its existing five-lanes-per-vertex payload and relative offsets.
#ifdef HAIR_RASTER_SPLIT_PAYLOAD
vec4 vertexLane(uint vb,uint vi,uint lane){
    uvec4 layoutInfo=floatBitsToUint(guidePts[vb]); // face, static vertices, posed vertices, useMap
    if(lane==0u){vec4 x=guidePts[layoutInfo.y+2u*vi];if(layoutInfo.w==0u)x.w=-1.;return x;}
    if(lane==4u)return layoutInfo.w!=0u?guidePts[layoutInfo.y+2u*vi+1u]:vec4(0.);
    if(lane==3u&&layoutInfo.w==0u)return vec4(0.);
    return guidePts[layoutInfo.z+3u*vi+lane-1u];
}
vec4 faceLane(uint h,uint i){return guidePts[floatBitsToUint(guidePts[h+2u].x)+i];}
uint rootOffset(uint h,uint x){return x;}
#else
// RT legacy stays valid. Bit 31 selects the same split layout as raster,
 // with offsets relative to the local header/layout for ping-pong rebase.
vec4 vertexLane(uint vb,uint vi,uint lane){
    if((pc.useBSpline&0x80000000u)==0u)return guidePts[vb+5u*vi+lane];
    uvec4 info=floatBitsToUint(guidePts[vb]);
    if(lane==0u){vec4 x=guidePts[vb+info.y+2u*vi];if(info.w==0u)x.w=-1.;return x;}
    if(lane==4u)return info.w!=0u?guidePts[vb+info.y+2u*vi+1u]:vec4(0.);
    if(lane==3u&&info.w==0u)return vec4(0.);
    return guidePts[vb+info.z+3u*vi+lane-1u];
}
vec4 faceLane(uint h,uint i){uint vb=h+2u;return (pc.useBSpline&0x80000000u)!=0u?guidePts[vb+floatBitsToUint(guidePts[vb].x)+i]:guidePts[vb+i];}
uint rootOffset(uint h,uint x){return h+x;}
#endif
vec4 baryLane(uvec3 vi,uint vb,uint lane,float u,float v) {
    return vertexLane(vb,vi.x,lane)*(1.-u-v)+vertexLane(vb,vi.y,lane)*u+vertexLane(vb,vi.z,lane)*v;
}
vec4 gp(uint gi,uint p) {return guidePts[pc.guideOffset+gi*pc.pointsPerStrand+p];}
vec3 childOffset(uvec3 gi,vec3 w,uint p) {return (gp(gi.x,p).xyz-gp(gi.x,0u).xyz)*w.x+(gp(gi.y,p).xyz-gp(gi.y,0u).xyz)*w.y+(gp(gi.z,p).xyz-gp(gi.z,0u).xyz)*w.z;}
uint packCoat(vec3 color){uvec3 c=uvec3(clamp(color,0.,1.)*255.+.5);return c.x|(c.y<<8u)|(c.z<<16u)|0xff000000u;}
const uint MAX_P=16u;
// Bind-space selection is immutable under poses. 64-byte std430 record.
struct RootBinding { uvec4 indices; vec4 bary; uvec4 guides; vec4 weights; };
RootBinding sampleRootedChild(uint localGuide,uint childIndex) {
    RootBinding binding;binding.indices=uvec4(0);binding.bary=vec4(0);binding.guides=uvec4(0);binding.weights=vec4(0);
    uint h=pc.guideOffset+pc.guideCount*pc.pointsPerStrand;
    uvec4 info=floatBitsToUint(guidePts[h]);if(info.x==0u){return binding;}vec3 params=guidePts[h+1u].xyz;uint vb=rootOffset(h,info.y),kb=rootOffset(h,info.z),mb=rootOffset(h,info.w);
    rngSeed(pc.childBaseSeed+localGuide*2654435761u+(childIndex+1u)*2246822519u);
    uvec3 vi;float u=0.,v=0.,len=-1.;bool found=false;
    for(int trial=0;trial<32;++trial){float r=rngNext();u=rngNext();v=rngNext();if(u+v>1.){u=1.-u;v=1.-v;}
        uint lo=0u,hi=info.x;while(lo<hi){uint mid=lo+(hi-lo)/2u;if(r<faceLane(h,mid).x)hi=mid;else lo=mid+1u;}
        vi=floatBitsToUint(faceLane(h,min(lo,info.x-1u)).yzw);len=baryLane(vi,vb,0u,u,v).w;
        if(vertexLane(vb,vi.x,0u).w>=0.&&vertexLane(vb,vi.y,0u).w>=0.&&vertexLane(vb,vi.z,0u).w>=0.&&len<.001)continue;
        found=true;break;
    }
    if(!found){return binding;}
    uvec3 chosen;vec3 weights;nearestThree(kb,baryLane(vi,vb,0u,u,v).xyz,chosen,weights);
    binding.indices=uvec4(vi,g_rngState);binding.bary=vec4(u,v,len,1.0);
    binding.guides=uvec4(chosen,0u);binding.weights=vec4(weights,0.0);return binding;
}
bool evalRootedChild(RootBinding binding,uint P,inout vec4 pts[MAX_P],out uint packedCoat){
    if(binding.bary.w==0.){packedCoat=0u;return false;}
    uint h=pc.guideOffset+pc.guideCount*pc.pointsPerStrand;
    uvec4 info=floatBitsToUint(guidePts[h]);vec3 params=guidePts[h+1u].xyz;uint vb=rootOffset(h,info.y),mb=rootOffset(h,info.w);
    uvec3 vi=binding.indices.xyz;float u=binding.bary.x,v=binding.bary.y,len=binding.bary.z;
    g_rngState=binding.indices.w;
    vec3 root=baryLane(vi,vb,1u,u,v).xyz;
    vec3 a=vertexLane(vb,vi.x,1u).xyz,b=vertexLane(vb,vi.y,1u).xyz,c=vertexLane(vb,vi.z,1u).xyz;
    vec3 normal=safeUnit(baryLane(vi,vb,2u,u,v).xyz,safeUnit(cross(b-a,c-a),vec3(0,1,0))),tangent=surfaceTangent(b-a,normal),bitan=cross(normal,tangent);
    bool hasDir=vertexLane(vb,vi.x,3u).w>0.&&vertexLane(vb,vi.y,3u).w>0.&&vertexLane(vb,vi.z,3u).w>0.;
    bool hasColor=vertexLane(vb,vi.x,4u).w>0.&&vertexLane(vb,vi.y,4u).w>0.&&vertexLane(vb,vi.z,4u).w>0.;
    uvec3 gi=binding.guides.xyz;vec3 w=binding.weights.xyz;
    packedCoat=hasColor?packCoat(baryLane(vi,vb,4u,u,v).xyz):guideCoat[pc.guideColorOffset+gi.x];
    rngNext();float variation=1.+(rngNext()-.5)*2.*params.y;
    vec3 aDir=safeUnit(childOffset(gi,w,1u),normal),bDir=hasDir?safeUnit(safeUnit(baryLane(vi,vb,3u,u,v).xyz,normal)*(1.-clamp(params.z,0.,1.))+normal*clamp(params.z,0.,1.),normal):aDir;
    vec2 meta=guidePts[mb+gi.x].xy*w.x+guidePts[mb+gi.y].xy*w.y+guidePts[mb+gi.z].xy*w.z;
    float scale=len>=0.?params.x*len*variation/max(meta.x,1e-6):1.;
    vec3 pull=gp(gi.x,0u).xyz*w.x+gp(gi.y,0u).xyz*w.y+gp(gi.z,0u).xyz*w.z-root;
    float d=length(pull),childRadius=-pc.childRadius-1.;if(d>childRadius&&d>0.)pull*=childRadius/d;
    for(uint p=0u;p<P;++p){float t=float(p)/float(max(P-1u,1u));vec3 q=childOffset(gi,w,p);if(hasDir)q=alignShape(q,aDir,bDir,tangent);
        vec3 pos=root+q*scale+pull*(pc.clumpiness*meta.y*t*t);
        if(pc.frizz>0.){float jx=rngNext()-.5,jy=rngNext()-.5,jz=rngNext()-.5;pos+=(tangent*jx+bitan*jy+normal*jz)*(pc.frizz*t*.01);}
        float rad=(gp(gi.x,p).w*w.x+gp(gi.y,p).w*w.y+gp(gi.z,p).w*w.z)*(.7+.3*rngNext());pts[p]=vec4(pos,rad);
    }return true;
}

bool rootedChild(uint localGuide,uint childIndex,uint P,inout vec4 pts[MAX_P],out uint packedCoat){
    return evalRootedChild(sampleRootedChild(localGuide,childIndex),P,pts,packedCoat);
}
#if defined(HAIR_RASTER_BIND_CACHE)
layout(std430, set=0,binding=2) buffer RootBindBuf {RootBinding bindRecords[];};
#elif defined(HAIR_RT_BIND_CACHE)
layout(std430, set=0,binding=4) buffer RtRootBindBuf {RootBinding rtBindRecords[];};
#endif
bool expandStrand(uint tid,uint kids,uint P,inout vec4 pts[MAX_P],out uint packedCoat) {
    uint localGuide=tid/kids,childIndex=tid-localGuide*kids;
    bool isChild=pc.childrenPerGuide>0u;
    uint gBase = pc.guideOffset + localGuide * pc.pointsPerStrand;

    packedCoat = guideCoat[pc.guideColorOffset + localGuide];
    bool validChild = true;

    if (!isChild) {
        for (uint p = 0u; p < P; ++p) pts[p] = guidePts[gBase + p];
    } else if (pc.childRadius <= -1.0) {
#if defined(HAIR_RASTER_BIND_CACHE)
        RootBinding binding;
#if defined(HAIR_RASTER_CACHED_ONLY)
        binding=bindRecords[(pc.useBSpline&0x7fffffffu)+tid];
#else
        binding=sampleRootedChild(localGuide,childIndex);
        bindRecords[(pc.useBSpline&0x7fffffffu)+tid]=binding;
#endif
        validChild=evalRootedChild(binding,P,pts,packedCoat);
#elif defined(HAIR_RT_BIND_CACHE)
        RootBinding binding;
        if((pc.useBSpline&0xc0000000u)==0xc0000000u){
            uint i=((pc.useBSpline>>1u)&0x1fffffffu)+tid;
            uint h=pc.guideOffset+pc.guideCount*P;
            uint epoch=floatBitsToUint(guidePts[h+1u].w);
            binding=rtBindRecords[i];
            if(binding.guides.w!=epoch||epoch==0u){
                binding=sampleRootedChild(localGuide,childIndex);
                binding.guides.w=epoch;
                rtBindRecords[i]=binding;
            }
        }else binding=sampleRootedChild(localGuide,childIndex);
        validChild=evalRootedChild(binding,P,pts,packedCoat);
#else
        validChild = rootedChild(localGuide, childIndex, P, pts, packedCoat);
#endif
    } else {
        // generateChildStrand: deterministic per-child RNG, offset, clumpiness, frizz.
        rngSeed(pc.childBaseSeed + localGuide * 2654435761u + (childIndex + 1u) * 2246822519u);
        rngNext();                                  // child.randomSeed (consumed, unused here)
        float childRootRadiusScale = rngRange(0.7, 1.0);   // child.rootRadius scale (unused per-point below)
        float offsetAngle = rngNext() * TWO_PI;
        vec3  offset = vec3(cos(offsetAngle) * pc.childRadius, 0.0, sin(offsetAngle) * pc.childRadius);
        float div = (P > 1u) ? float(P - 1u) : 1.0;

        for (uint p = 0u; p < P; ++p) {
            vec4 gp = guidePts[gBase + p];
            float t = float(p) / div;               // v_coord == p/(P-1)  (see restyleGroomImpl)
            float clump = pc.clumpiness;             // guide.clumpScale == 1.0 default
            float spread = (clump >= 0.0) ? (1.0 - t*t*clump) : (1.0 + t*t*(-clump));
            vec3 pos = gp.xyz + offset * spread;
            if (pc.frizz > 0.0) {
                vec3 jvec = vec3(rngNext() - 0.5, rngNext() - 0.5, rngNext() - 0.5);
                pos += jvec * (pc.frizz * t * 0.01);
            }
            float rad = gp.w * rngRange(0.7, 1.0);
            pts[p] = vec4(pos, rad);
        }
    }

    return validChild;
}
