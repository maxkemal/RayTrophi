// Standalone RTANAT01 private reader test. Expected TSV is generated from
// rigs/horse.json by reference Python (not from the binary under test).
#include "../../RayTrophiStudio/source/src/Animation/CinematicAnatomyData.h"
#include <chrono>
#include <iostream>
#include <stdexcept>
int main(int argc,char** argv){
    using namespace CinematicAnatomy;
    if(argc!=4){std::cerr<<"usage: reader_test binary expected_rig.tsv explicit_temp_fixture\n";return 2;}
    const auto start=std::chrono::steady_clock::now();
    try{
        std::ifstream rigFile(argv[2]);std::vector<Joint> expected;Joint j;
        while(rigFile>>j.name>>j.parent>>j.rest[0]>>j.rest[1]>>j.rest[2])expected.push_back(j);
        if(expected.empty()||!rigFile.eof())throw std::runtime_error("expected reference fixture failure");
        auto check=[](bool ok,const std::string& why){if(!ok)throw std::runtime_error(why);};
        Asset a;std::string e;const auto asset=std::filesystem::path(argv[1]);const auto scratch=std::filesystem::path(argv[3]);
        check(read(asset,"horse",expected,a,e),e);
        check(a.rig.size()==55&&a.parts.size()==5,"rig/part count");
        check(part(a,"skin")->vertexCount==116529&&part(a,"skin")->triangles.size()/3==190144&&part(a,"fascia")->vertexCount==95074&&part(a,"bone")->triangles.size()/3==799044,"real mesh counts mismatch");
        check(part(a,"muscle")->vertexCount==8995&&part(a,"eye")->vertexCount==444,"real muscle/eye counts mismatch");
        check(part(a,"skin")->abdominal.size()==116529ull*12,"abdominal lanes missing");
        const auto* bone=part(a,"bone");check(!bone->dynamic&&bone->p1.empty()&&bone->n1.empty()&&bone->effort.empty()&&bone->flesh.empty()&&bone->abdominal.empty(),"static lane waste");
        std::cout<<"PASS actual RTANAT01 horse: "<<a.rig.size()<<" joints, "<<a.parts.size()<<" meshes\n";
        // Error paths must not replace a previously loaded valid asset.
        auto changed=expected;changed[1].name+="_bad";
        check(!read(asset,"horse",changed,a,e)&&e.find("rig_identity_mismatch")!=std::string::npos,"missing identity rejection: "+e);
        changed=expected;changed[1].rest[1]+=.001f;
        check(!read(asset,"horse",changed,a,e)&&e.find("rig_rest_mismatch")!=std::string::npos,"missing rest rejection: "+e);
        check(!read(asset,"wolf",expected,a,e)&&e.find("species_mismatch")!=std::string::npos,"missing species rejection: "+e);
        check(!read(asset.string()+".absent", "horse",expected,a,e)&&e.find("file_missing")!=std::string::npos,"missing file rejection: "+e);
        {std::ofstream f(scratch,std::ios::binary);f.write("BADMAGIC",8);uint32_t x=17;f.write(reinterpret_cast<char*>(&x),4);std::array<char,20> padding{};f.write(padding.data(),padding.size());}
        check(!read(scratch,"horse",expected,a,e)&&e.find("bad_version")!=std::string::npos,"missing version rejection: "+e);
        {std::ifstream src(asset,std::ios::binary);std::ofstream f(scratch,std::ios::binary|std::ios::trunc);std::array<char,64> prefix{};src.read(prefix.data(),prefix.size());f.write(prefix.data(),prefix.size());}
        check(!read(scratch,"horse",expected,a,e)&&e.find("truncated")!=std::string::npos,"missing truncation rejection: "+e);
        check(a.rig.size()==55&&a.parts.size()==5&&a.species=="horse","failed read changed valid output");
        std::cout<<"PASS 6 rejection checks + valid output retained ("<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<" s)\n";
    }catch(const std::exception& e){std::cerr<<"FAIL "<<e.what()<<"\n";return 1;}
}
