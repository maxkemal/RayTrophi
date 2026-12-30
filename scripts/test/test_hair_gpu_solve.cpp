// Actual production compute candidate vs CPU reference on the real 61-pose
// HIZ3 horse fixture. Persist p/prev across ticks, device-local storage.
// GPU timestamps exclude upload/readback and CPU reference; no reset per pose.
#define HAIR_RASTER_GPU_USE_FIXTURE_ONLY
#include "test_hair_child_surface.cpp"
#include "../../RayTrophiStudio/source/src/Hair/HairGuideDynamicsMath.h"
#include "../../RayTrophiStudio/source/src/Hair/HorseNeckContacts.h"
#include <omp.h>
#include <numeric>
namespace N=Hair::GuideDynamics;
using V4=std::array<float,4>;
using Clock=std::chrono::steady_clock;
static V4 v4(Vec3 p,float w=0){return {p.x,p.y,p.z,w};}
static Vec3 v3(const V4& v){return Vec3(v[0],v[1],v[2]);}
static float ix(uint32_t i){return i==~0u?-1.f:float(i);}
struct Layout {uint32_t p,prev,goal,norm,pair,anchor,level;};
struct PC {uint32_t groups,guideCount,laneCount,mode;};
static Buffer allocate(GPU& g,size_t n,VkBufferUsageFlags usage,bool host){
 Buffer b{};b.size=n;VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};ci.size=n;ci.usage=usage;vk(vkCreateBuffer(g.dev,&ci,nullptr,&b.b));
 VkMemoryRequirements r;vkGetBufferMemoryRequirements(g.dev,b.b,&r);VkMemoryPropertyFlags want=host?VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT:VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
 uint32_t i=0;for(;i<g.mem.memoryTypeCount;++i)if((r.memoryTypeBits&(1u<<i))&&(g.mem.memoryTypes[i].propertyFlags&want)==want)break;check(i<g.mem.memoryTypeCount,"memory");
 VkMemoryAllocateInfo a{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};a.allocationSize=r.size;a.memoryTypeIndex=i;vk(vkAllocateMemory(g.dev,&a,nullptr,&b.m));vk(vkBindBufferMemory(g.dev,b.b,b.m,0));if(host)vk(vkMapMemory(g.dev,b.m,0,n,0,&b.p));return b;
}
static void release(GPU& g,Buffer b){if(b.p)vkUnmapMemory(g.dev,b.m);vkDestroyBuffer(g.dev,b.b,nullptr);vkFreeMemory(g.dev,b.m,nullptr);}
int main(int argc,char** argv){try{
 check(argc>=3,"fixture and SPV required");std::ifstream f(argv[1],std::ios::binary);
 auto read=[&](void* p,size_t n){check(bool(f.read(static_cast<char*>(p),n)),"truncated fixture");};
 unsigned H[4];read(H,16);auto [F,G,P,C]=H;check(F==61&&G==2432&&P==16&&C==24,"actual horse fixture");
 const unsigned gs[]={1312,224,896},starts[]={0,1312,1536};float spacing;read(&spacing,4);check(spacing==.024f,"spacing");
 std::vector<Hair::NeckContact::Pair> anchors(G*P);read(anchors.data(),anchors.size()*sizeof(anchors[0]));
 unsigned Q;read(&Q,4);std::vector<Hair::NeckContact::Plane> planes(Q);std::vector<Vec3> goals(G*P),norms(G);std::vector<N::Capsule> caps(C);
 auto frame=[&](){read(goals.data(),goals.size()*12);read(norms.data(),norms.size()*12);read(caps.data(),C*28);read(planes.data(),Q*24);};frame();
 std::array<N::Model,3> cpu;std::array<N::Task,3> tasks;
 struct Contact{N::Model* m;const Hair::NeckContact::Pair* a;const Hair::NeckContact::Plane* planes;};std::array<Contact,3> contacts;
 N::Params q;q.clear=.0005f;omp_set_dynamic(0);omp_set_num_threads(16);
 for(unsigned g=0;g<3;++g){auto& m=cpu[g];m.count=gs[g];m.points=P;m.active.assign(m.count,1);m.goals.assign(goals.begin()+starts[g]*P,goals.begin()+(starts[g]+m.count)*P);m.normals.assign(norms.begin()+starts[g],norms.begin()+starts[g]+m.count);m.p=m.prev=m.goals;m.lengths.resize(m.size());
  std::vector<Vec3> roots;for(unsigned j=0;j<m.count;++j){roots.push_back(m.p[j*P]);for(unsigned k=1;k<P;++k)m.lengths[j*P+k]=(m.goals[j*P+k]-m.goals[j*P+k-1]).length();}
  m.neighbors=N::neighborPairs(roots,m.active,spacing);contacts[g]={&m,anchors.data()+starts[g]*P,planes.data()};
  auto project=[&](unsigned gi){auto b=size_t(gi)*P;Hair::NeckContact::project(m.p.data()+b,m.prev.data()+b,contacts[g].a+b,P,.004f,[&](unsigned i){return planes[i];});};
  for(unsigned gi=0;gi<m.count;++gi)project(gi);
 }
 std::vector<V4> lanes(18);auto reserve=[&](size_t n){uint32_t off=uint32_t(lanes.size());lanes.resize(off+n);return off;};
 std::array<Layout,3> L;
 const uint32_t capOff=reserve(C*2),planeOff=reserve(Q*2);
 for(unsigned g=0;g<3;++g){auto& m=cpu[g];auto& l=L[g];l.p=reserve(m.size());l.prev=reserve(m.size());l.goal=reserve(m.size());l.norm=reserve(m.count);l.pair=reserve(m.neighbors.size());l.anchor=reserve(m.size()*2);
  for(size_t i=0;i<m.size();++i){lanes[l.p+i]=v4(m.p[i]);lanes[l.prev+i]=v4(m.prev[i]);const auto a=anchors[starts[g]*P+i];lanes[l.anchor+i*2]={ix(a.node),ix(a.mid),ix(a.nodeFront),ix(a.nodeBack)};lanes[l.anchor+i*2+1]={ix(a.midFront),ix(a.midBack),0,0};}
  std::vector<std::vector<N::Pair>> levels;std::vector<uint32_t> last(m.count,0);
  for(auto pair:m.neighbors){auto k=std::max(last[pair.a],last[pair.b]);last[pair.a]=last[pair.b]=k+1;if(k>=levels.size())levels.resize(k+1);levels[k].push_back(pair);}
  l.level=reserve(levels.size());uint32_t next=0;size_t maxWidth=0;
  for(size_t k=0;k<levels.size();++k){const uint32_t begin=next;std::vector<uint8_t> seen(m.count,0);maxWidth=std::max(maxWidth,levels[k].size());
    for(auto a:levels[k]){check(!seen[a.a]&&!seen[a.b],"conflicting PGS layer");seen[a.a]=seen[a.b]=1;lanes[l.pair+next++]={float(a.a),float(a.b),a.spacing,0};}
    lanes[l.level+k]={float(begin),float(next),0,0};}
  check(next==m.neighbors.size(),"lost pair");check(m.count<=2048,"shared lane budget");
  unsigned i=g*6;lanes[i]={float(l.p),float(l.prev),float(l.goal),float(l.norm)};lanes[i+1]={float(l.pair),float(m.neighbors.size()),float(capOff),float(C)};lanes[i+2]={float(l.anchor),float(planeOff),float(starts[g]),float(m.count)};lanes[i+3]={float(g*(P-1)),float(P),q.damping,q.restore};lanes[i+4]={q.clear,q.friction,.004f,0};lanes[i+5]={float(l.level),float(levels.size()),0,0};
  std::cout<<"group "<<g<<" guides "<<m.count<<" ordered pairs "<<m.neighbors.size()<<" levels "<<levels.size()<<" maxWidth "<<maxWidth<<"\n";
 }
 auto fillDynamic=[&](){
  for(unsigned c=0;c<C;++c){lanes[capOff+c*2]=v4(caps[c].a,caps[c].radius);lanes[capOff+c*2+1]=v4(caps[c].b);}
  for(unsigned i=0;i<Q;++i){lanes[planeOff+2*i]=v4(planes[i].p);lanes[planeOff+2*i+1]=v4(planes[i].n);}
  for(unsigned g=0;g<3;++g){auto& m=cpu[g];auto& l=L[g];for(size_t i=0;i<m.size();++i){lanes[l.goal+i]=v4(goals[starts[g]*P+i],m.lengths[i]);}for(unsigned i=0;i<m.count;++i)lanes[l.norm+i]=v4(norms[starts[g]+i],1.f);}
 };fillDynamic();
 GPU gpu;VkPhysicalDeviceProperties props{};vkGetPhysicalDeviceProperties(gpu.phys,&props);
 uint32_t n=0;vkGetPhysicalDeviceQueueFamilyProperties(gpu.phys,&n,nullptr);std::vector<VkQueueFamilyProperties> families(n);vkGetPhysicalDeviceQueueFamilyProperties(gpu.phys,&n,families.data());check(families[gpu.fam].timestampValidBits>0,"timestamp support");
 size_t bytes=lanes.size()*16;auto storage=allocate(gpu,bytes,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT,false);auto stage=allocate(gpu,bytes,VK_BUFFER_USAGE_TRANSFER_SRC_BIT,true);auto result=allocate(gpu,bytes,VK_BUFFER_USAGE_TRANSFER_DST_BIT,true);
 VkDescriptorSetLayoutBinding binding{0,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};VkDescriptorSetLayoutCreateInfo di{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};di.bindingCount=1;di.pBindings=&binding;VkDescriptorSetLayout dl{};vk(vkCreateDescriptorSetLayout(gpu.dev,&di,nullptr,&dl));
 VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(PC)};VkPipelineLayoutCreateInfo pi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};pi.setLayoutCount=1;pi.pSetLayouts=&dl;pi.pushConstantRangeCount=1;pi.pPushConstantRanges=&pr;VkPipelineLayout pl{};vk(vkCreatePipelineLayout(gpu.dev,&pi,nullptr,&pl));
 VkDescriptorPoolSize sz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1};VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};dpi.maxSets=1;dpi.poolSizeCount=1;dpi.pPoolSizes=&sz;VkDescriptorPool dp{};vk(vkCreateDescriptorPool(gpu.dev,&dpi,nullptr,&dp));VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};dai.descriptorPool=dp;dai.descriptorSetCount=1;dai.pSetLayouts=&dl;VkDescriptorSet set{};vk(vkAllocateDescriptorSets(gpu.dev,&dai,&set));
 VkDescriptorBufferInfo info{storage.b,0,bytes};VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};w.dstSet=set;w.dstBinding=0;w.descriptorCount=1;w.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;w.pBufferInfo=&info;vkUpdateDescriptorSets(gpu.dev,1,&w,0,nullptr);
 std::ifstream spv(argv[2],std::ios::binary|std::ios::ate);check(bool(spv),"shader missing");size_t len=size_t(spv.tellg());spv.seekg(0);std::vector<uint32_t> code(len/4);spv.read(reinterpret_cast<char*>(code.data()),len);
 VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};mi.codeSize=len;mi.pCode=code.data();VkShaderModule mod{};vk(vkCreateShaderModule(gpu.dev,&mi,nullptr,&mod));
 VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};ci.layout=pl;ci.stage={VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;ci.stage.module=mod;ci.stage.pName="main";VkPipeline pipe{};vk(vkCreateComputePipelines(gpu.dev,VK_NULL_HANDLE,1,&ci,nullptr,&pipe));
 VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};cpi.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;cpi.queueFamilyIndex=gpu.fam;VkCommandPool pool{};vk(vkCreateCommandPool(gpu.dev,&cpi,nullptr,&pool));VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};ai.commandPool=pool;ai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ai.commandBufferCount=1;VkCommandBuffer cmd{};vk(vkAllocateCommandBuffers(gpu.dev,&ai,&cmd));
 VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};qi.queryType=VK_QUERY_TYPE_TIMESTAMP;qi.queryCount=2;VkQueryPool query{};vk(vkCreateQueryPool(gpu.dev,&qi,nullptr,&query));
 VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};VkFence fence{};vk(vkCreateFence(gpu.dev,&fi,nullptr,&fence));
 auto startCmd=[&](){vk(vkResetCommandBuffer(cmd,0));VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};vk(vkBeginCommandBuffer(cmd,&bi));};
 auto finish=[&](){vk(vkEndCommandBuffer(cmd));vk(vkResetFences(gpu.dev,1,&fence));VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};si.commandBufferCount=1;si.pCommandBuffers=&cmd;vk(vkQueueSubmit(gpu.queue,1,&si,fence));vk(vkWaitForFences(gpu.dev,1,&fence,VK_TRUE,UINT64_MAX));};
 auto barrier=[&](VkPipelineStageFlags from,VkPipelineStageFlags to,VkAccessFlags src,VkAccessFlags dst){VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};b.srcAccessMask=src;b.dstAccessMask=dst;vkCmdPipelineBarrier(cmd,from,to,0,1,&b,0,nullptr,0,nullptr);};
 auto copy=[&](VkBuffer src,VkBuffer dst,uint32_t off,size_t n){VkBufferCopy c{uint64_t(off)*16,uint64_t(off)*16,n*16};vkCmdCopyBuffer(cmd,src,dst,1,&c);};
 std::memcpy(stage.p,lanes.data(),bytes);startCmd();copy(stage.b,storage.b,0,lanes.size());finish();
 std::vector<double> times,errors;double cpuTotal=0,maxErr=0,maxPrev=0,maxRoot=0,hostTotal=0;size_t countBad=0;
 auto dt=[](Clock::time_point s){return std::chrono::duration<double,std::milli>(Clock::now()-s).count();};
 for(unsigned fidx=1;fidx<F;++fidx){frame();
  for(unsigned g=0;g<3;++g){auto& m=cpu[g];m.goals.assign(goals.begin()+starts[g]*P,goals.begin()+(starts[g]+m.count)*P);m.normals.assign(norms.begin()+starts[g],norms.begin()+starts[g]+m.count);tasks[g]={&m,&caps,q,{}};tasks[g].postContext=&contacts[g];tasks[g].post=[](const void* p,unsigned gi){const auto& e=*static_cast<const Contact*>(p);size_t b=size_t(gi)*e.m->points;Hair::NeckContact::project(e.m->p.data()+b,e.m->prev.data()+b,e.a+b,e.m->points,.004f,[&](unsigned i){return e.planes[i];});};}
  auto t=Clock::now();N::Model::simulateBatch(tasks.data(),3);cpuTotal+=dt(t);
  fillDynamic();std::memcpy(stage.p,lanes.data(),bytes);startCmd();
  // Only pose/contact inputs change. p/prev never re-uploaded.
  barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_TRANSFER_WRITE_BIT);
  copy(stage.b,storage.b,capOff,C*2);copy(stage.b,storage.b,planeOff,Q*2);
  for(unsigned g=0;g<3;++g){copy(stage.b,storage.b,L[g].goal,cpu[g].size());copy(stage.b,storage.b,L[g].norm,cpu[g].count);}
  barrier(VK_PIPELINE_STAGE_TRANSFER_BIT|VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT|VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
  vkCmdResetQueryPool(cmd,query,0,2);vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,query,0);
  vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipe);vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,&set,0,nullptr);
  auto dispatch=[&](uint32_t mode,uint32_t n){PC pc{3,G,3*(P-1),mode};vkCmdPushConstants(cmd,pl,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(pc),&pc);vkCmdDispatch(cmd,mode==1?n:(n+63)/64,1,1);barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);};
  dispatch(0,G);for(int i=0;i<5;++i){dispatch(1,3*(P-1));dispatch(2,G);}dispatch(3,G);
  vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,query,1);
  barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_TRANSFER_READ_BIT);
  for(unsigned g=0;g<3;++g){copy(storage.b,result.b,L[g].p,cpu[g].size());copy(storage.b,result.b,L[g].prev,cpu[g].size());}
  barrier(VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_HOST_READ_BIT);
  t=Clock::now();finish();hostTotal+=dt(t);uint64_t ts[2];vk(vkGetQueryPoolResults(gpu.dev,query,0,2,sizeof(ts),ts,8,VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT));times.push_back(double(ts[1]-ts[0])*props.limits.timestampPeriod/1e6);
  const auto* out=static_cast<const V4*>(result.p);double worst=0;
  for(unsigned g=0;g<3;++g){auto& m=cpu[g];auto& l=L[g];for(size_t v=0;v<m.size();++v){
    auto x=v3(out[l.p+v]),y=v3(out[l.prev+v]);double a=(x-m.p[v]).length()*1000.,b=(y-m.prev[v]).length()*1000.;check(std::isfinite(a)&&std::isfinite(b),"nonfinite GPU");maxErr=std::max(maxErr,a);maxPrev=std::max(maxPrev,b);worst=std::max(worst,a);errors.push_back(a);if(a>.3)++countBad;if(v%P==0)maxRoot=std::max(maxRoot,a);
  }}
  if(fidx%10==0||fidx==1)std::cout<<"tick "<<fidx<<" GPU "<<times.back()<<"ms max-pos-mm "<<worst<<"\n";
 }
 std::sort(times.begin(),times.end());std::sort(errors.begin(),errors.end());double mean=std::accumulate(times.begin(),times.end(),0.)/times.size();
 std::cout<<"GPU tick mean "<<mean<<" median "<<times[times.size()/2]<<" P95 "<<times[size_t((times.size()-1)*.95)]<<" max "<<times.back()<<"ms; CPU "<<cpuTotal/(F-1)<<"ms; host upload/readback wait "<<hostTotal/(F-1)<<"ms\n";
 std::cout<<"root-max-mm "<<maxRoot<<" position-max-mm "<<maxErr<<" prev-max-mm "<<maxPrev<<" position-P99-mm "<<errors[size_t((errors.size()-1)*.99)]<<" >.3mm "<<countBad<<" / "<<errors.size()<<" data bytes "<<bytes<<"\n";
 vkDestroyFence(gpu.dev,fence,nullptr);vkDestroyQueryPool(gpu.dev,query,nullptr);vkDestroyCommandPool(gpu.dev,pool,nullptr);vkDestroyPipeline(gpu.dev,pipe,nullptr);vkDestroyShaderModule(gpu.dev,mod,nullptr);vkDestroyDescriptorPool(gpu.dev,dp,nullptr);vkDestroyPipelineLayout(gpu.dev,pl,nullptr);vkDestroyDescriptorSetLayout(gpu.dev,dl,nullptr);release(gpu,result);release(gpu,stage);release(gpu,storage);
 bool ok=maxRoot<.0003&&maxErr<=.3&&maxPrev<=.3&&mean<=2.;std::cout<<(ok?"PASS":"FAIL")<<" GPU native solver gate\n";return ok?0:1;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 2;}}
