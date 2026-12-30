// SAÇ-1 native export harness. Input: count, then p[3],n[3] per face (bind metres).
#include "../../RayTrophiStudio/source/src/Hair/HorseLongGroom.h"
#include <fstream>
#include <string>
using namespace Hair::HorseLong;
int main(int argc,char** argv){
    if(argc!=3)return 2;
    std::ifstream in(argv[1],std::ios::binary);uint32_t n=0;
    if(!in.read(reinterpret_cast<char*>(&n),4)||!n||n>4000000)return 3;
    std::vector<Triangle> ts(n);static_assert(sizeof(Triangle)==72);
    if(!in.read(reinterpret_cast<char*>(ts.data()),n*sizeof(Triangle)))return 4;
    auto gs=build(ts);
    for(unsigned k=0;k<3;++k){auto& g=gs[k];if(g.guides.size()!=Counts[k])return 5;
        std::ofstream o(std::string(argv[2])+std::to_string(k)+".raw",std::ios::binary);
        auto wr=[&](const auto& x){o.write(reinterpret_cast<const char*>(&x),sizeof x);};
        auto num=uint32_t(g.faces.size());wr(num);o.write(reinterpret_cast<char*>(g.faces.data()),num*4);
        for(auto& s:g.guides){wr(s.slot);wr(s.u);wr(s.v);wr(s.seed);wr(s.r0);wr(s.r1);wr(s.len);wr(s.layer);
            uint32_t single=s.single;wr(single);wr(s.p);}
        if(!o)return 6;
    }
}
