#include "PastureMap.h"
#include <algorithm>
#include <cmath>

namespace Vegetation {
using namespace LiveWorld;

size_t PastureMap::cell(const Vec3& p) const {
    float x=(p.x-origin_.x)/metres_, z=(p.z-origin_.z)/metres_;
    if (!(x>=0 && z>=0 && x<side_ && z<side_)) return SIZE_MAX;
    return size_t(z)*side_+size_t(x);
}

bool PastureMap::build(Vec3 origin, float metres, unsigned side, std::span<const Terrain> terrain,
                       std::span<const Plant> plants, const ScatterJournal& journal) {
    if (!side || side>32768 || terrain.size()!=size_t(side)*side ||
        !(metres>0 && std::isfinite(metres))) return false;
    origin_=origin;
    side_=side;
    metres_=metres;
    span_=1;
    while (span_<side_) span_*=2;
    tree_.assign((size_t(span_)*span_*4-1)/3,Node{});
    tiles_.clear();
    bitten_.clear();
    tiles_.resize(terrain.size());
    for (size_t i=0;i<tiles_.size();++i) tiles_[i].soil=terrain[i];
    rows_.clear();
    for (const auto& p:plants) {
        auto i=cell(p.at);
        if (i==SIZE_MAX) continue;
        Id id{p.group,p.index};
        if (rows_.emplace(id,Row{p.key,i,p.grassKg,p.browseKg,p.cover,p.visible}).second)
            tiles_[i].sources.push_back(id);
    }
    for (size_t i=0;i<tiles_.size();++i) refresh(i);
    journal.read(cursor_,[](const auto&){});
    ++revision_;
    touched_=tiles_.size();
    return true;
}

void PastureMap::refresh(size_t i) {
    ++touched_;
    auto& t=tiles_[i];
    const auto& s=t.soil;
    t.walk = s.blocked || s.waterDepth>.5f || s.slopeDeg>40 ? 0.0f :
             s.waterDepth>=0 && s.slopeDeg>=0 ? 1.0f : -1.0f;
    float area=metres_*metres_;
    float grass=s.grass<0 ? -1 : s.grass*area;
    float browse=s.browse<0 ? -1 : s.browse*area;
    float cover=s.cover;
    auto add=[](float& total,float amount,bool on){
        if (amount>=0) total=std::max(0.f,total)+(on?amount:0);
    };
    for (auto id:t.sources) {
        const auto& r=rows_.at(id);
        add(grass,r.grass,r.visible);
        add(browse,r.browse,r.visible);
        add(cover,r.cover,r.visible);
    }
    if (s.capacity>=0) {
        float sum=std::max(0.f,grass)+std::max(0.f,browse);
        if (sum>s.capacity*area) {
            float scale=s.capacity*area/sum;
            if (grass>0) grass*=scale;
            if (browse>0) browse*=scale;
        }
    }
    t.amount={grass,browse,s.waterDepth<0 ? -1.f : float(s.waterDepth>0 && s.waterDepth<=.5f),
              std::min(1.f,cover)};
    const unsigned x=unsigned(i%side_), z=unsigned(i/side_);
    size_t n=0;
    for (unsigned bit=span_/2;bit;bit/=2)
        n=4*n+1+unsigned((x&bit)!=0)+2*unsigned((z&bit)!=0);
    tree_[n].high=t.amount;
    if (t.walk==0) for (auto& v:tree_[n].high) if (v>0) v=0;
    while (n) {
        n=(n-1)/4;
        auto& high=tree_[n].high;
        high=tree_[4*n+1].high;
        for (size_t child=2;child<=4;++child)
            for (size_t r=0;r<4;++r) high[r]=std::max(high[r],tree_[4*n+child].high[r]);
    }
}

// A 30-day exponential recovery time. Integrate only at a bite, never per frame.
double PastureMap::deficit(const Tile& t,double seconds) {
    if (t.eaten==0 || seconds<t.when) return 0;
    return t.eaten*std::exp(-(seconds-t.when)/(30.0*86400));
}
float PastureMap::applyIntake(const Vec3& at,float kg,const ClockSample& clock) {
    auto i=cell(at);
    if (i==SIZE_MAX || !(kg>0)) return 0;
    auto& t=tiles_[i];
    if (t.walk==0 || t.amount[0]<=0) return 0;
    auto debt=deficit(t,clock.seconds);
    float taken=std::min(kg,float(std::max(0.,t.amount[0]-debt)));
    t.eaten=debt+taken;
    t.when=clock.seconds;
    if (taken>0 && !t.bitten) {
        t.bitten=true;
        bitten_.push_back(i);
    }
    return taken;
}

HabitatSample PastureMap::sample(const Vec3& at,const ClockSample& clock) const {
    auto i=cell(at);
    if (i==SIZE_MAX) return {};
    auto& t=tiles_[i];
    HabitatSample out;
    if (t.amount[0]>=0)
        out.pasture_kg_m2=Reading::of(float(std::max(0.,t.amount[0]-deficit(t,clock.seconds)))/(metres_*metres_));
    if (t.amount[1]>=0) out.browse_kg_m2=Reading::of(t.amount[1]/(metres_*metres_));
    if (t.amount[3]>=0) out.cover=Reading::of(t.amount[3]);
    if (t.walk>=0) out.walkable=Reading::of(t.walk);
    return out;
}

Place PastureMap::find(Resource what,const Vec3& at,float radius,const ClockSample& clock) const {
    Place best;
    const auto r=static_cast<size_t>(what);
    if (tree_.empty() || r>=4 || !(radius>=0)) return best;
    size_t chosen=SIZE_MAX;
    float score=0;
    const float x=at.x-origin_.x,z=at.z-origin_.z;
    // Upper bounds ignore grazing. This keeps the index valid as grass regrows.
    auto visit=[&](auto&& self,size_t n,unsigned a,unsigned b,unsigned width)->void {
        float high=tree_[n].high[r];
        if (high<0 || (high==0 && best.known)) return;
        float half=(width-1)*metres_*.5f;
        float cx=(a+.5f)*metres_+half, cz=(b+.5f)*metres_+half;
        float dx=std::max(0.f,std::abs(cx-x)-half), dz=std::max(0.f,std::abs(cz-z)-half);
        float distance=std::sqrt(dx*dx+dz*dz);
        if (distance>radius || high<score*(distance+10.f)*.999999f) return;
        if (width==1) {
            best.known=true;
            size_t i=size_t(b)*side_+a;
            float amount=r==0 ? high-float(deficit(tiles_[i],clock.seconds)) : high;
            float value=amount/(distance+10.f);
            if (amount>0 && (value>score || (value==score && i<chosen))) {
                chosen=i;
                score=value;
                best.at=Vec3(origin_.x+cx,tiles_[i].soil.height,origin_.z+cz);
                best.amount=amount;
                best.found=true;
            }
            return;
        }
        unsigned first=unsigned(x>=cx)+2*unsigned(z>=cz);
        for (unsigned k=0;k<4;++k) {
            unsigned q=k^first;
            self(self,4*n+1+q,a+(q&1)*width/2,b+(q>>1)*width/2,width/2);
        }
    };
    visit(visit,0,0,0,span_);
    return best;
}
} // namespace Vegetation
