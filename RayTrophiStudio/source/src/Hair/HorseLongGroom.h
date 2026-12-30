#pragma once
// SAÇ-1. Horse-only authoring, in normalized bind metres (Y up, +Z forward).
// No engine dependencies: the exact same root/curve builder emits the native QA fixture.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace Hair::HorseLong {
struct V { float x{},y{},z{}; };
inline V operator+(V a,V b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
inline V operator-(V a,V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
inline V operator*(V a,float b){return {a.x*b,a.y*b,a.z*b};}
inline V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
inline float length(V a){return std::sqrt(a.x*a.x+a.y*a.y+a.z*a.z);}
struct Triangle { std::array<V,3> p,n; };
enum Kind { Mane, Forelock, Tail };
inline constexpr unsigned Counts[]={1312,224,896}, Children=45, Points=16;
inline constexpr float ReferenceHeight=2.0326674f;
constexpr float pi=3.14159265359f;
inline float sat(float x){return std::clamp(x,0.f,1.f);}
inline float ease(float x){x=sat(x);return x*x*(3-2*x);}
inline float noise(uint32_t a){a^=a>>16;a*=0x7feb352du;a^=a>>15;a*=0x846ca68bu;a^=a>>16;return (a>>8)*(1.f/16777216.f);}
struct Guide { uint32_t slot{};float u{},v{},seed{},r0{},r1{},len{},layer{}; bool single{}; std::array<V,Points> p; };
struct Group {std::vector<uint32_t> faces;std::vector<Guide> guides;};

// Bucket projected triangles along Z, then intersect the actual triangular surface, not
// a cylinder, a noisy cloud of nearby vertices or a grip painted on the exported mesh.
class Neck {
    const std::vector<Triangle>& tris;
    std::array<std::vector<uint32_t>,128> rows;
    static int row(float z){return std::clamp(int((z-.12f)*100),0,127);}
public:
    explicit Neck(const std::vector<Triangle>& ts):tris(ts){
        for(unsigned i=0;i<ts.size();++i){const auto& p=ts[i].p;
            if((std::max)({p[0].y,p[1].y,p[2].y})<1.08f)continue;
            const float lo=(std::min)({p[0].z,p[1].z,p[2].z}),hi=(std::max)({p[0].z,p[1].z,p[2].z});
            if(hi<.12f||lo>1.4f)continue;
            for(int j=row(lo);j<=row(hi);++j)rows[j].push_back(i);
        }
    }
    float cast(float a,float z,bool top,float sign=1) const {
        float out=top?-9.f:0.f;
        for(auto i:rows[row(z)]){const auto& p=tris[i].p;
            auto lateral=[&](V v){return top?v.x:v.y;};
            const float x0=lateral(p[0]),x1=lateral(p[1])-x0,x2=lateral(p[2])-x0;
            const float z1=p[1].z-p[0].z,z2=p[2].z-p[0].z,det=x1*z2-x2*z1;
            if(std::abs(det)<1e-12f)continue;
            float u=((a-x0)*z2-(z-p[0].z)*x2)/det,v=(x1*(z-p[0].z)-z1*(a-x0))/det;
            if(u<-.0001f||v<-.0001f||u+v>1.0001f)continue;
            V h=p[0]+(p[1]-p[0])*u+(p[2]-p[0])*v;
            // Ear tips are not the poll. Outside the ear interval a tall point is legitimate.
            if(top&&h.y>1.95f&&z>.91f&&z<1.13f)continue;
            out=(std::max)(out,top?h.y:h.x*sign);
        }return out;
    }
};

inline std::array<Group,3> build(const std::vector<Triangle>& ts){
    Neck neck(ts);std::array<Group,3> groups;
    std::array<std::vector<double>,3> cdf;
    for(uint32_t f=0;f<ts.size();++f){
        const auto& t=ts[f];const V c=(t.p[0]+t.p[1]+t.p[2])*(1.f/3);
        const float area=.5f*length(cross(t.p[1]-t.p[0],t.p[2]-t.p[0]));if(!(area>1e-12f))continue;
        int kind=-1;
        if(c.y>.925f&&c.y<1.368f&&c.z<-.769f&&std::abs(c.x)<.034f)kind=Tail;
        if(c.z>=.443f&&c.z<1.096f&&c.y>1.48f&&c.y<1.944f&&(std::max)({std::abs(t.p[0].x),std::abs(t.p[1].x),std::abs(t.p[2].x)})<=.020f){
            const float top=neck.cast(c.x,c.z,true);
            if(top>-8&&c.y>=top-.011f&&(t.n[0].y+t.n[1].y+t.n[2].y)>.9f)
                kind=c.z<1.034f?Mane:Forelock;
        }
        if(kind<0)continue;
        groups[kind].faces.push_back(f);auto& cf=cdf[kind];cf.push_back((cf.empty()?0.:cf.back())+area);
    }
    for(unsigned k=0;k<3;++k){
        auto& g=groups[k];auto& cf=cdf[k];if(cf.empty())continue;
        for(unsigned i=0;i<Counts[k];++i){
            Guide q;auto h=[&](unsigned a){return noise((k+1)*111199u+i*3989u+a*83333u);};
            const double pick=cf.back()*(double(i)+h(1))/Counts[k];
            q.slot=uint32_t(std::lower_bound(cf.begin(),cf.end(),pick)-cf.begin());q.u=h(2);q.v=h(3);
            if(q.u+q.v>1){q.u=1-q.u;q.v=1-q.v;}
            auto& t=ts[g.faces[q.slot]];
            auto mix=[&](const std::array<V,3>& v){return v[0]*(1-q.u-q.v)+v[1]*q.u+v[2]*q.v;};
            V r=mix(t.p),n=mix(t.n);q.seed=h(4);q.r0=(k==Tail?.000088f:.000079f)*(.88f+.25f*h(5));
            q.r1=q.r0*(.034f+.025f*h(6));q.single=h(7)<.048f;
            // Root-local coherent depth: adjacent guides in a lock agree, while inner and
            // outer rows describe different arcs (rather than cancelling under nearest-3).
            float side=r.x>=0?1.f:-1.f,band=sat(std::abs(r.x)/.021f);
            float phase=r.z*53.f+side*.92f+band*1.35f;
            float lock=std::sin(phase+std::sin(phase*.57f)*.77f);
            q.layer=sat(.58f*band+.21f*(1+std::sin(phase*.70f))+.09f*(h(8)-.5f));
            float L=(.168f+.102f*q.layer+.041f*lock+.028f*(h(9)-.5f))
                  *(.50f+.50f*(std::min)(ease((r.z-.434f)/.090f),ease((1.048f-r.z)/.070f)));
            // Irregular, interleaved lock families. A broad part begins at each
            // midpoint; neighboring ribbons converge only after the root arch.
            // With no banding or source-face IDs in the seed these also survive
            // tessellation / UV splitting and nearest-three child averaging.
            const float nominal[]={.425f,.483f,.558f,.604f,.682f,.766f,.816f,.895f,.963f,1.034f,1.092f};
            const bool outer=q.layer>.59f;
            float nearest=99,coreZ=r.z,coreLen=0,twist=0;unsigned family=0;
            for(unsigned m=0;m<11;++m){
                unsigned key=951u+73*m+(side>0?71:239)+(outer?289:0);
                float middle=nominal[m]+(noise(key)-.5f)*.021f+(outer?.017f:-.008f);
                float d=std::abs(r.z-middle);
                if(d<nearest){nearest=d;coreZ=middle;family=m;coreLen=noise(key+342);twist=noise(key+76)*2-1;}
            }
            const float crown=std::exp(-nearest*nearest/.00049f);
            const float capture=q.single?.025f:(outer?.47f:.36f);
            float drift=coreZ-r.z;
            L+=(.087f*(coreLen-.44f)+.077f*(crown-.49f)+.037f*(h(12)-.5f))
                  *(.35f+.65f*ease((1.052f-r.z)/.060f));
            if(q.single)L+=.068f*(.38f+h(15));
            L=std::clamp(L,.075f,.36f);
            float angle=std::atan2(n.x,n.z),radial=std::sin(angle),aft=std::cos(angle);
            float ttl=.53f+.15f*sat((r.y-.93f)/.43f)+.074f*std::sin(3*angle+.65f)
                     +.048f*(h(11)-.5f)+.032f*std::sin(r.y*42);
            for(unsigned j=0;j<Points;++j){
                const float u=float(j)/(Points-1),wave=std::sin(pi*u),rise=ease(u/.30f);
                const float loose=q.single?.015f:.003f;
                // Broad, low-frequency S curls, coherent inside each lock but not
                // phase-locked between locks. Leave the root and attachment frame alone.
                const float swell=ease(u/.32f)*(.28f+.72f*std::sqrt(u));
                float curlPhase=.8f*family+1.6f*twist+.36f*(h(12)-.5f)+side*.4f;
                float bend=2*pi*(.91f+.48f*coreLen)*u+curlPhase;
                V p=r;
                if(k==Mane){
                    // Several overlapping diagonal fans. No rounding to a lock index, so the
                    // lower silhouette stays irregular without periodic sawtooth steps.
                    p.z-=(.041f+.073f*q.layer+.021f*lock)*u+.012f*wave*std::sin(phase*.65f);
                    p.z+=loose*(h(12)-.5f)*std::sin(pi*1.7f*u);
                    p.z+=capture*drift*ease((u-.23f)/.77f)+twist*(.026f*wave+.030f*u*u);
                    p.z+=.006f*std::sin(1.55f*pi*u)*std::sin(2.31f*family);
                    p.z+=(.014f+.015f*q.layer)*swell*std::sin(bend);
                    p.y+=(.030f+.041f*q.layer)*wave-L*std::pow(u,1.43f)+.008f*swell*std::cos(bend);
                    float depth=(.010f+.041f*q.layer+.005f*(1+lock)+loose*h(13))*rise;
                    float natural=std::abs(r.x)+(.039f+.056f*q.layer)*std::sin(1.9f*u)+.012f*u;
                    float turn=twist*(.017f*wave+.011f*u*u)+.009f*crown*wave;
                    turn+=(.009f+.013f*q.layer)*swell*std::cos(bend);
                    natural+=turn;depth=(std::max)(.004f*rise,depth+(turn+.007f*crown)*rise);
                    float w=neck.cast(p.y,p.z,false,side);
                    p.x=side*(std::max)(natural,w+depth);
                }else if(k==Forelock){
                    const unsigned fan=r.x<-.005f?0:(r.x>.0065f?2:1);
                    const float centerX[]={-.029f,-.004f,.031f},reach[]={.112f,.161f,.077f};
                    const float straggle=q.single?.037f:.009f;
                    p.z+=(reach[fan]+.018f*q.layer+straggle*(h(11)-.32f))*u;
                    p.x+=(centerX[fan]-r.x)*(.80f*std::pow(u,1.27f))+.009f*wave*side
                         +.009f*std::sin(1.5f*pi*u+fan)*u+straggle*(h(14)-.5f)*u;
                    p.x+=.0085f*swell*std::sin(2*pi*(.93f+.12f*fan)*u+fan*1.6f);
                    float top=neck.cast(p.x,p.z,true);
                    float arch=(.023f+.022f*q.layer+.005f*fan)*wave+.006f*u;
                    p.y=(top>-8?top:r.y)+arch;
                }else{
                    // Radial emergence around the dock. Preserve a substantial hollow-free
                    // cone, then gather into overlapping, off-axis lower locks, not a tube.
                    float fan=std::sin(pi*std::pow(u,.76f)),gather=1-.75f*ease((u-.43f)/.57f);
                    float spread=(.051f+.056f*h(14))*fan+.025f*u;
                    p.x=r.x*gather+radial*spread+.027f*u*std::sin(2*angle+.4f)+.016f*u*u;
                    p.z=r.z+aft*spread-(.117f+.037f*h(15))*std::pow(u,.82f)-.036f*fan;
                    float spiral=2*pi*(1.13f+.19f*std::sin(angle+.4f))*u+angle*2.f+1.2f*r.y;
                    float plume=(.018f+.015f*(.5f+.5f*std::sin(3*angle)))*swell;
                    p.x+=plume*std::sin(spiral);
                    p.z+=.77f*plume*std::cos(spiral);
                    p.y=r.y-ttl*std::pow(u,1.11f)+.010f*swell*std::cos(spiral);
                }
                if(!j)p=r;
                q.p[j]=p;if(j)q.len+=length(q.p[j]-q.p[j-1]);
            }
            // Preserve the authored waves, root frame, density and attachment region.
            // Instead of a bob-cut, let the tip lengths trail off within each tuft:
            // most strands terminate early along the SAME curve, sparse flyaways remain.
            // Smoothing the change of parameter over the last 65% avoids a kink.
            const float trim=q.single?.007f+.028f*h(17):.025f+.265f*std::pow(h(16),1.6f);
            const auto full=q.p;
            q.len=0;
            for(unsigned j=1;j<Points;++j){
                const float u=float(j)/(Points-1);
                if(u>.35f){
                    const float at=float(j)-(Points-1)*trim*ease((u-.35f)/.65f);
                    const unsigned lo=unsigned(at);
                    q.p[j]=full[lo]+(full[(std::min)(lo+1,Points-1)]-full[lo])*(at-lo);
                }
                q.len+=length(q.p[j]-q.p[j-1]);
            }
            g.guides.push_back(q);
        }
    }return groups;
}
inline float radius(const Guide& g,float u){return g.r1+(g.r0-g.r1)*std::pow(1-u,.85f);}
} // namespace Hair::HorseLong
