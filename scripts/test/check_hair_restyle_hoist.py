#!/usr/bin/env python3
"""Compile a narrow oracle from the actual old/new source snippets, not a
reimplemented RNG. Uses MSVC Release math options; synthetic diverse IDs/poses.
The full scene test is separate; no engine objects/PDB are produced here."""
import os,re,subprocess,shutil,argparse
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output',required=True,type=Path)
a=p.parse_args();a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=True)
root=Path.cwd();src=root/'RayTrophiStudio/source';rel=Path('RayTrophiStudio/source/src/Hair/HairSystem.cpp')
old=subprocess.check_output(['git','show','07440d85:'+rel.as_posix()]).decode('utf8').replace('\r\n','\n')
new=rel.read_text('utf8')
def grab(t,pat):
    q=re.search(pat,t,re.S);assert q,pat
    return q.group()
rng=grab(old,r'class ThreadSafeRNG \{.*?\n\};')
assert rng==grab(new,r'class ThreadSafeRNG \{.*?\n\};')
oldrest=old.split('void HairSystem::restyleGroomImpl',1)[1]
newrest=new.split('void HairSystem::restyleGroomImpl',1)[1]
older=grab(oldrest,r'if \(params\.frizz > 0\.0f\) \{\s*ThreadSafeRNG rng\(strand\.strandID \+ 12345\);.*?\n\s*\}')
hoist=grab(newrest,r'Vec3 frizzJitter\{\};.*?\n\s*\}')
newat=grab(newrest,r'if \(params\.frizz > 0\.0f\) \{\s*goalPos = goalPos \+ frizzJitter.*?\n\s*\}')
assert oldrest.count('ThreadSafeRNG rng(strand.strandID + 12345)')==1
assert newrest.count('ThreadSafeRNG rng(strand.strandID + 12345)')==1
head=r'''
#include "Vec3.h"
#include <vector>
#include <cstdint>
#include <cstring>
#include <chrono>
#include <iostream>
#include <omp.h>
struct Strand {uint32_t strandID; float strandLength; std::vector<Vec3> input;};
struct Params{float frizz;};
'''
wrapper=r'''
void RUN(const std::vector<Strand>& ss, const Params& params, unsigned P, std::vector<Vec3>& out){
 #pragma omp parallel for schedule(static)
 for (int si=0; si<int(ss.size()); ++si){
  const Strand& strand=ss[si];float strandLength=strand.strandLength;
  HOIST
  const float div=P>1?float(P-1):1.0f;
  for(unsigned p=0;p<P;++p){float t=float(p)/div; Vec3 goalPos=strand.input[p];
  ATPOINT
  out[size_t(si)*P+p]=goalPos;
  }
 }
}
'''
main=r'''
int main(){
 using clk=std::chrono::steady_clock; double om=0,nm=0;uint64_t values=0;
 omp_set_dynamic(0);omp_set_num_threads(16);std::mt19937 gen(1234567);
 const unsigned G=2432;
 for(unsigned P:{1u,4u,16u,32u}){
  std::vector<Strand> ss(G);std::vector<Vec3> x(G*P),y(G*P);
  for(unsigned iter=0;iter<25;++iter){
   Params params{iter%5?float(iter%7)*.001f:0.f};
   for(unsigned i=0;i<G;++i){
    auto& s=ss[i];s.strandID=(i==0?UINT32_MAX: i==1?0:gen());
    s.strandLength=.0001f+float(gen()%80000)*.00001f;
    s.input.resize(P);
    for(auto& v:s.input)v=Vec3(float(int(gen()%80000)-40000)*.0001f,float(gen()%30000)*.0001f,float(int(gen()%50000)-25000)*.0001f);
   }
   auto t=clk::now(); oldRun(ss,params,P,x); auto mid=clk::now();newRun(ss,params,P,y);auto end=clk::now();
   if(std::memcmp(x.data(),y.data(),x.size()*sizeof(Vec3))!=0){
     for(unsigned i=0;i<x.size();++i)if(std::memcmp(&x[i],&y[i],sizeof(Vec3))) {std::cerr<<"DIFF P="<<P<<" iter="<<iter<<" point="<<i<<"\n";return 1;}
   }
   if(P==16&&params.frizz>0){om+=std::chrono::duration<double,std::milli>(mid-t).count();nm+=std::chrono::duration<double,std::milli>(end-mid).count();}
   values+=x.size()*3;
  }
 }
 std::cout<<"BIT_EXACT synthetic floats "<<values<<" old/new P16 enabled total_ms "<<om<<" / "<<nm<<"\n";
}
'''
body=head+rng+"\n"+wrapper.replace('RUN','oldRun').replace('HOIST','').replace('ATPOINT',older)+wrapper.replace('RUN','newRun').replace('HOIST',hoist).replace('ATPOINT',newat)+main
cpp=a.output/'oracle.cpp';cpp.write_text(body,'utf8')
vc=Path(os.environ["ProgramFiles"])/'Microsoft Visual Studio/2022/Community/VC/Auxiliary/Build/vcvars64.bat'
env=os.environ.copy();envinfo=subprocess.check_output(f'"{vc}" >nul && set',shell=True,encoding='mbcs');env.update(dict(line.split('=',1) for line in envinfo.splitlines() if '=' in line and not line.startswith('=')));env={k.upper():v for k,v in env.items()}
cl=shutil.which('cl.exe',path=env['PATH']);assert cl
exe=a.output/'oracle.exe'
subprocess.run([cl,'/nologo','/O2','/arch:AVX2','/fp:precise','/openmp','/std:c++20','/EHsc','/I'+str(src/'include'),str(cpp),str(src/'src/Math/Vec3.cpp'),'/Fe:'+str(exe)],cwd=a.output,env=env,check=True)
subprocess.run([str(exe)],cwd=a.output,check=True)
