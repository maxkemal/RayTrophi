#include "../../RayTrophiStudio/source/src/Render/CpuAccumulationLifecycle.h"
#include <chrono>
#include <iostream>
#include <memory>
#include <stdexcept>
struct Grid {
    std::vector<uint32_t> cells = std::vector<uint32_t>(5u<<20, 17u);
    uint32_t frameSeed=12,passCount=13;uint64_t stateHash=99;int clears=0;
    void clear(){std::fill(cells.begin(),cells.end(),0);++clears;}
};
struct State {
    struct Vec4{float x,y,z,w; bool operator==(const Vec4&) const=default;};
    std::vector<Vec4> cpu_accumulation_buffer,cpu_albedo_accumulation_buffer,cpu_normal_accumulation_buffer,cpu_world_position_accumulation_buffer;
    std::vector<float> cpu_depth_accumulation_buffer,cpu_variance_buffer;
    std::vector<uint32_t> cpu_material_id_buffer;
    int cpu_accumulated_samples=7;uint64_t cpu_last_camera_hash=123;bool cpu_accumulation_valid=true,cpu_pixel_list_valid=true,cpu_denoised_valid=true,m_stylizeAOVValid=true;
    std::unique_ptr<Grid> cpu_photon_grid=std::make_unique<Grid>();
    void invalidateCPUDenoisedBuffer(){cpu_denoised_valid=false;}
    explicit State(size_t n):cpu_accumulation_buffer(n,{1,2,3,4}),cpu_albedo_accumulation_buffer(n,{5,6,7,8}),cpu_normal_accumulation_buffer(n,{9,10,11,12}),cpu_world_position_accumulation_buffer(n,{13,14,15,16}),cpu_depth_accumulation_buffer(n,19),cpu_variance_buffer(n,20),cpu_material_id_buffer(n,21){}
};
void require(bool b,const char* msg){if(!b)throw std::runtime_error(msg);}
template<class T>bool all(const std::vector<T>& a,const T& v){return std::all_of(a.begin(),a.end(),[&](const T& x){return x==v;});}
void dirty(State& s){s.cpu_accumulation_buffer[0]={1,2,3,4};s.cpu_albedo_accumulation_buffer[0]={5,6,7,8};s.cpu_normal_accumulation_buffer[0]={9,10,11,12};s.cpu_world_position_accumulation_buffer[0]={13,14,15,16};s.cpu_depth_accumulation_buffer[0]=19;s.cpu_variance_buffer[0]=20;s.cpu_material_id_buffer[0]=21;s.cpu_photon_grid->cells[0]=17;s.cpu_photon_grid->passCount=1;s.cpu_photon_grid->frameSeed=0;s.cpu_photon_grid->stateHash=5;}
void verifyClear(State& s,size_t n,uint64_t camera){
    using V=State::Vec4;require(s.cpu_accumulation_valid&&s.cpu_last_camera_hash==camera&&s.cpu_accumulated_samples==0&&!s.cpu_denoised_valid&&!s.m_stylizeAOVValid&&!s.cpu_pixel_list_valid,"state after clear");
    require(s.cpu_accumulation_buffer.size()==n&&s.cpu_albedo_accumulation_buffer.size()==n&&s.cpu_normal_accumulation_buffer.size()==n&&s.cpu_world_position_accumulation_buffer.size()==n&&s.cpu_depth_accumulation_buffer.size()==n&&s.cpu_variance_buffer.size()==n&&s.cpu_material_id_buffer.size()==n,"dimensions");
    require(all(s.cpu_accumulation_buffer,V{0,0,0,0})&&all(s.cpu_albedo_accumulation_buffer,V{0,0,0,0})&&all(s.cpu_normal_accumulation_buffer,V{0,0,0,0})&&all(s.cpu_world_position_accumulation_buffer,V{0,0,0,0})&&all(s.cpu_depth_accumulation_buffer,0.f)&&all(s.cpu_variance_buffer,0.f)&&all(s.cpu_material_id_buffer,uint32_t(0xffffffff)),"all seven lanes");
    require(s.cpu_photon_grid->frameSeed==0&&s.cpu_photon_grid->passCount==0&&s.cpu_photon_grid->stateHash==0&&all(s.cpu_photon_grid->cells,0u),"photons reset");
}
int main(){try{
    constexpr size_t N=1920u*1080u;State s(N);using clock=std::chrono::steady_clock;using V=State::Vec4;
    auto a=clock::now();for(int i=0;i<240;++i)CpuAccumulation::invalidate(s);auto b=clock::now();
    require(!s.cpu_accumulation_valid&&s.cpu_accumulated_samples==0&&s.cpu_last_camera_hash==0&&!s.cpu_pixel_list_valid&&!s.cpu_denoised_valid&&!s.m_stylizeAOVValid,"lazy invalidation flags");
    require(all(s.cpu_accumulation_buffer,V{1,2,3,4})&&all(s.cpu_albedo_accumulation_buffer,V{5,6,7,8})&&all(s.cpu_normal_accumulation_buffer,V{9,10,11,12})&&all(s.cpu_world_position_accumulation_buffer,V{13,14,15,16})&&all(s.cpu_depth_accumulation_buffer,19.f)&&all(s.cpu_variance_buffer,20.f)&&all(s.cpu_material_id_buffer,21u)&&all(s.cpu_photon_grid->cells,17u)&&s.cpu_photon_grid->clears==0,"GPU invalidations must not write accumulation memory");
    auto c=clock::now();require(CpuAccumulation::needsClear(s,N,123),"first CPU pass must clear");CpuAccumulation::clearForCPU(s,N,123);auto d=clock::now();verifyClear(s,N,123);require(s.cpu_photon_grid->clears==1,"clear exactly once");
    dirty(s);s.cpu_accumulated_samples=2;s.cpu_pixel_list_valid=true;require(!CpuAccumulation::needsClear(s,N,123),"unchanged CPU pass must preserve samples");require(s.cpu_accumulation_buffer[0]==V{1,2,3,4}&&s.cpu_photon_grid->cells[0]==17&&s.cpu_photon_grid->clears==1,"preserved accumulation");
    require(CpuAccumulation::needsClear(s,N,124),"camera change must clear");CpuAccumulation::clearForCPU(s,N,124);verifyClear(s,N,124);require(s.cpu_photon_grid->clears==2,"one camera reset");
    dirty(s);s.cpu_accumulated_samples=9;require(CpuAccumulation::needsClear(s,N/2,124),"new resolution must clear resized lanes");CpuAccumulation::clearForCPU(s,N/2,124);verifyClear(s,N/2,124);
    // GPU readback overwrites shared AOVs, but CPU denoise/display remains invalid.
    CpuAccumulation::invalidate(s);s.m_stylizeAOVValid=true;s.cpu_albedo_accumulation_buffer[0]={25,26,27,28};require(!s.cpu_accumulation_valid&&s.m_stylizeAOVValid,"GPU AOV ownership");require(CpuAccumulation::needsClear(s,N/2,124),"CPU must not trace over GPU AOVs");CpuAccumulation::clearForCPU(s,N/2,124);verifyClear(s,N/2,124);
    // Same pixel count with explicit reset (resolution/aspect changed) must clear.
    dirty(s);CpuAccumulation::invalidate(s);require(CpuAccumulation::needsClear(s,N/2,124),"same count explicit invalidation");CpuAccumulation::clearForCPU(s,N/2,124);verifyClear(s,N/2,124);
    CpuAccumulation::clearForCPU(s,N,123);auto e=clock::now();for(int i=0;i<12;++i){dirty(s);CpuAccumulation::clearForCPU(s,N,123);}auto f=clock::now();
    std::cout<<"PASS 240 GPU invalidations: all 7 CPU arrays and photon grid unchanged; first CPU clear exactly once; next unchanged pass preserves samples; camera, resolution, GPU_AOV->CPU and explicit same-size reset clear.\n";
    std::cout<<"FHD resident bytes="<<N*76+(size_t(5)<<20)*4<<" invalidation240_total_ms="<<std::chrono::duration<double,std::milli>(b-a).count()<<" first_clear_ms="<<std::chrono::duration<double,std::milli>(d-c).count()<<" eager_equivalent_12_avg_ms="<<std::chrono::duration<double,std::milli>(f-e).count()/12<<"\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
