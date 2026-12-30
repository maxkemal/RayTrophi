// SIN-1C: exact production tangent helper; no renderer or GPU needed.
#include "../../RayTrophiStudio/source/src/Hair/HairGuideFramePolar.h"
#include <cstdio>
#include <cmath>
#include <cassert>
using namespace Hair::GuideFrame;
int main(int argc,char** argv) {
    float c,s;
    const Edges2 a{1,0,0,1};
    assert(twist(a,a,c,s) && c==1 && s==0);
    assert(twist(a,{0,3,-3,0},c,s) && std::abs(c)<1e-6f && std::abs(s-1)<1e-6f);
    assert(twist(a,{2,.5f,.5f,1},c,s) && std::abs(c-1)<1e-6f && std::abs(s)<1e-6f);
    const Edges2 b{1,.2f,.8f,1.6f};
    assert(twist(a,b,c,s)); const float cs=c,sn=s;
    assert(twist({0,1,1,0},{b.vx,b.vy,b.ux,b.uy},c,s) &&
           std::abs(c-cs)<1e-6f && std::abs(s-sn)<1e-6f);
    assert(!twist(a,{1,1,1,1},c,s) && c==1 && s==0);
    assert(!twist(a,{1,0,0,-1},c,s) && c==1 && s==0);
    assert(twist({.00003f,0,0,.00002f},{0,.00003f,-.00002f,0},c,s) && std::abs(s-1)<1e-6f);
    if(argc==3) {
        FILE* in=std::fopen(argv[1],"rb"); FILE* out=std::fopen(argv[2],"wb");
        if(!in||!out) return 1;
        int rows=0;
        struct Row { Edges2 a,b; } r;
        while(std::fread(&r,sizeof(r),1,in)==1) {
            (void)twist(r.a,r.b,c,s);
            const float pair[]={c,s};
            if(std::fwrite(pair,sizeof(float),2,out)!=2) return 2;
            ++rows;
        }
        if(std::ferror(in)||std::fclose(out)!=0||!rows)return 3;
        std::fclose(in); std::printf("fixture rows %d\n",rows);
    }
    std::puts("PASS 7/7");
}

