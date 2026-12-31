// Independent Vulkan KHR ray-query proof for one strand data stream.
// Only standard triangles/AABBs on this GPU; native capability queried by feature.
#include <vulkan/vulkan.h>
#include "../../RayTrophiStudio/source/src/Hair/HairRtGeometrySelection.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>
#include <numeric>
static void ck(bool x,const char* m){if(!x)throw std::runtime_error(m);}
static void vk(VkResult r){if(r!=VK_SUCCESS)throw std::runtime_error("VkResult "+std::to_string(r));}
struct Buf{VkBuffer b{};VkDeviceMemory m{};VkDeviceAddress addr{};VkDeviceSize size{};void* ptr{};};
struct AS{VkAccelerationStructureKHR a{};VkDeviceAddress addr{};VkDeviceSize bytes{},scratch{};double ms{};};
struct Pipe{VkDescriptorSetLayout dsl{};VkPipelineLayout pl{};VkPipeline p{};VkDescriptorPool pool{};VkDescriptorSet set{};};
struct Gpu{
 VkInstance inst{};VkPhysicalDevice phys{};VkDevice dev{};VkQueue queue{};uint32_t fam{};VkCommandPool cp{};VkQueryPool qp{};float period{};
 VkPhysicalDeviceMemoryProperties mem{};VkPhysicalDeviceAccelerationStructurePropertiesKHR asp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
 PFN_vkCreateAccelerationStructureKHR createAS{};PFN_vkDestroyAccelerationStructureKHR destroyAS{};PFN_vkGetAccelerationStructureBuildSizesKHR sizes{};PFN_vkCmdBuildAccelerationStructuresKHR build{};PFN_vkGetAccelerationStructureDeviceAddressKHR address{};
 std::vector<Buf> buffers;std::vector<VkAccelerationStructureKHR> accels;std::vector<Pipe> pipes;
 Gpu(){
  VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};ai.apiVersion=VK_API_VERSION_1_2;
  VkInstanceCreateInfo ii{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};ii.pApplicationInfo=&ai;vk(vkCreateInstance(&ii,nullptr,&inst));
  uint32_t n=0;vk(vkEnumeratePhysicalDevices(inst,&n,nullptr));std::vector<VkPhysicalDevice> ps(n);vk(vkEnumeratePhysicalDevices(inst,&n,ps.data()));
  for(auto p:ps){auto s=Hair::RtGeometry::query(p);if(!s.hardwareRt)continue;uint32_t c=0;vkEnumerateDeviceExtensionProperties(p,nullptr,&c,nullptr);std::vector<VkExtensionProperties> ex(c);vkEnumerateDeviceExtensionProperties(p,nullptr,&c,ex.data());
   if(std::none_of(ex.begin(),ex.end(),[](auto& e){return !strcmp(e.extensionName,VK_KHR_RAY_QUERY_EXTENSION_NAME);} ))continue;
   uint32_t qn=0;vkGetPhysicalDeviceQueueFamilyProperties(p,&qn,nullptr);std::vector<VkQueueFamilyProperties> q(qn);vkGetPhysicalDeviceQueueFamilyProperties(p,&qn,q.data());for(uint32_t j=0;j<qn;j++)if((q[j].queueFlags&VK_QUEUE_COMPUTE_BIT)&&q[j].timestampValidBits){phys=p;fam=j;break;}if(phys)break;}
  ck(phys!=nullptr,"no hardware ray query device");
  auto support=Hair::RtGeometry::query(phys);VkPhysicalDeviceProperties pp{};vkGetPhysicalDeviceProperties(phys,&pp);period=pp.limits.timestampPeriod;
  std::cout<<"Device "<<pp.deviceName<<" nativeExt "<<support.nativeExtension<<" nativeFeature "<<support.nativeFeature<<" maintenance5 "<<support.maintenance5<<std::endl;
  ck(Hair::RtGeometry::choose({true,true,true,true,true,true})==Hair::RtGeometry::Path::NativeLss,"native policy");
  ck(Hair::RtGeometry::choose({true,false,false,true,false,true})==Hair::RtGeometry::Path::Dots,"dots policy");
  ck(Hair::RtGeometry::choose({true,true,true,true,false,false})==Hair::RtGeometry::Path::Analytic,"fallback policy");
  for(unsigned i=0;i<64;i++){
    using namespace Hair::RtGeometry;
    Support x{bool(i&1),bool(i&2),bool(i&4),bool(i&8),bool(i&16),bool(i&32)};
    auto expected=!(i&1)?Path::Analytic:((i&31)==31?Path::NativeLss:((i&32)?Path::Dots:Path::Analytic));
    ck(choose(x)==expected,"64-policy matrix");
  }
  std::cout<<"64 capability combinations PASS (actual pipeline readiness mandatory)"<<std::endl;
  VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};p2.pNext=&asp;vkGetPhysicalDeviceProperties2(phys,&p2);vkGetPhysicalDeviceMemoryProperties(phys,&mem);
  VkPhysicalDeviceBufferDeviceAddressFeatures bda{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};VkPhysicalDeviceAccelerationStructureFeaturesKHR as{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};VkPhysicalDeviceRayQueryFeaturesKHR rq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
  VkPhysicalDeviceFeatures2 f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};f.pNext=&bda;bda.pNext=&as;as.pNext=&rq;vkGetPhysicalDeviceFeatures2(phys,&f);ck(bda.bufferDeviceAddress&&as.accelerationStructure&&rq.rayQuery,"feature absent");
  bda.bufferDeviceAddressCaptureReplay=0;bda.bufferDeviceAddressMultiDevice=0;as.accelerationStructureCaptureReplay=0;as.accelerationStructureIndirectBuild=0;as.accelerationStructureHostCommands=0;as.descriptorBindingAccelerationStructureUpdateAfterBind=0;
  float pri=1;VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};qi.queueFamilyIndex=fam;qi.queueCount=1;qi.pQueuePriorities=&pri;
  const char* ex[]={VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,VK_KHR_RAY_QUERY_EXTENSION_NAME,VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME};
  VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};di.pNext=&bda;di.queueCreateInfoCount=1;di.pQueueCreateInfos=&qi;di.enabledExtensionCount=3;di.ppEnabledExtensionNames=ex;vk(vkCreateDevice(phys,&di,nullptr,&dev));vkGetDeviceQueue(dev,fam,0,&queue);
  createAS=(PFN_vkCreateAccelerationStructureKHR)vkGetDeviceProcAddr(dev,"vkCreateAccelerationStructureKHR");destroyAS=(PFN_vkDestroyAccelerationStructureKHR)vkGetDeviceProcAddr(dev,"vkDestroyAccelerationStructureKHR");sizes=(PFN_vkGetAccelerationStructureBuildSizesKHR)vkGetDeviceProcAddr(dev,"vkGetAccelerationStructureBuildSizesKHR");build=(PFN_vkCmdBuildAccelerationStructuresKHR)vkGetDeviceProcAddr(dev,"vkCmdBuildAccelerationStructuresKHR");address=(PFN_vkGetAccelerationStructureDeviceAddressKHR)vkGetDeviceProcAddr(dev,"vkGetAccelerationStructureDeviceAddressKHR");ck(createAS&&destroyAS&&sizes&&build&&address,"AS entry points");
  VkCommandPoolCreateInfo ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};ci.queueFamilyIndex=fam;ci.flags=VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;vk(vkCreateCommandPool(dev,&ci,nullptr,&cp));
  VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};qpi.queryType=VK_QUERY_TYPE_TIMESTAMP;qpi.queryCount=2;vk(vkCreateQueryPool(dev,&qpi,nullptr,&qp));
 }
 ~Gpu(){if(dev){vkDeviceWaitIdle(dev);for(auto p:pipes){vkDestroyPipeline(dev,p.p,nullptr);vkDestroyPipelineLayout(dev,p.pl,nullptr);vkDestroyDescriptorPool(dev,p.pool,nullptr);vkDestroyDescriptorSetLayout(dev,p.dsl,nullptr);}for(auto a:accels)destroyAS(dev,a,nullptr);for(auto b:buffers){if(b.ptr)vkUnmapMemory(dev,b.m);vkDestroyBuffer(dev,b.b,nullptr);vkFreeMemory(dev,b.m,nullptr);}vkDestroyQueryPool(dev,qp,nullptr);vkDestroyCommandPool(dev,cp,nullptr);vkDestroyDevice(dev,nullptr);}if(inst)vkDestroyInstance(inst,nullptr);}
 Buf make(VkDeviceSize bytes,VkBufferUsageFlags usage,bool host=false){
  Buf b;b.size=bytes;VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};ci.size=bytes;ci.usage=usage;ci.sharingMode=VK_SHARING_MODE_EXCLUSIVE;vk(vkCreateBuffer(dev,&ci,nullptr,&b.b));VkMemoryRequirements req{};vkGetBufferMemoryRequirements(dev,b.b,&req);
  auto flags=host?VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT:VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
  uint32_t t=0;for(;t<mem.memoryTypeCount;t++)if((req.memoryTypeBits&(1u<<t))&&(mem.memoryTypes[t].propertyFlags&flags)==flags)break;ck(t<mem.memoryTypeCount,"memory type");
  VkMemoryAllocateFlagsInfo af{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};af.flags=VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
  VkMemoryAllocateInfo ma{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};ma.allocationSize=req.size;ma.memoryTypeIndex=t;if(usage&VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT)ma.pNext=&af;vk(vkAllocateMemory(dev,&ma,nullptr,&b.m));vk(vkBindBufferMemory(dev,b.b,b.m,0));
  if(usage&VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT){VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};ai.buffer=b.b;b.addr=vkGetBufferDeviceAddress(dev,&ai);ck(b.addr!=0,"bda");}
  if(host)vk(vkMapMemory(dev,b.m,0,bytes,0,&b.ptr));buffers.push_back(b);return b;
 }
 VkCommandBuffer begin(){VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};ai.commandPool=cp;ai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ai.commandBufferCount=1;VkCommandBuffer c{};vk(vkAllocateCommandBuffers(dev,&ai,&c));VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};bi.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;vk(vkBeginCommandBuffer(c,&bi));vkCmdResetQueryPool(c,qp,0,2);vkCmdWriteTimestamp(c,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,qp,0);return c;}
 double finish(VkCommandBuffer c){vkCmdWriteTimestamp(c,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,qp,1);vk(vkEndCommandBuffer(c));VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};si.commandBufferCount=1;si.pCommandBuffers=&c;vk(vkQueueSubmit(queue,1,&si,VK_NULL_HANDLE));vk(vkQueueWaitIdle(queue));uint64_t q[2]{};vk(vkGetQueryPoolResults(dev,qp,0,2,sizeof(q),q,sizeof(uint64_t),VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT));vkFreeCommandBuffers(dev,cp,1,&c);return (q[1]-q[0])*double(period)*1e-6;}
 void barrier(VkCommandBuffer c,VkPipelineStageFlags a,VkPipelineStageFlags b,VkAccessFlags src,VkAccessFlags dst){VkMemoryBarrier m{VK_STRUCTURE_TYPE_MEMORY_BARRIER};m.srcAccessMask=src;m.dstAccessMask=dst;vkCmdPipelineBarrier(c,a,b,0,1,&m,0,nullptr,0,nullptr);}
 Buf upload(const void* p,size_t bytes,VkBufferUsageFlags usage){auto s=make(bytes,VK_BUFFER_USAGE_TRANSFER_SRC_BIT,true),d=make(bytes,usage|VK_BUFFER_USAGE_TRANSFER_DST_BIT);memcpy(s.ptr,p,bytes);auto cmd=begin();VkBufferCopy r{0,0,bytes};vkCmdCopyBuffer(cmd,s.b,d.b,1,&r);barrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_MEMORY_READ_BIT);finish(cmd);return d;}
 AS makeAS(VkAccelerationStructureGeometryKHR& geo,uint32_t count,VkAccelerationStructureTypeKHR type){
  VkAccelerationStructureBuildGeometryInfoKHR bi{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};bi.type=type;bi.flags=VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;bi.mode=VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;bi.geometryCount=1;bi.pGeometries=&geo;
  VkAccelerationStructureBuildSizesInfoKHR sz{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};sizes(dev,VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,&bi,&count,&sz);
  auto backing=make(sz.accelerationStructureSize,VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR|VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
  auto scratch=make(sz.buildScratchSize+asp.minAccelerationStructureScratchOffsetAlignment,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
  AS a;a.bytes=sz.accelerationStructureSize;a.scratch=sz.buildScratchSize;VkAccelerationStructureCreateInfoKHR ci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};ci.buffer=backing.b;ci.size=a.bytes;ci.type=type;vk(createAS(dev,&ci,nullptr,&a.a));accels.push_back(a.a);
  bi.dstAccelerationStructure=a.a;uint64_t align=asp.minAccelerationStructureScratchOffsetAlignment;bi.scratchData.deviceAddress=(scratch.addr+align-1)&~(align-1);
  VkAccelerationStructureBuildRangeInfoKHR range{};range.primitiveCount=count;const auto* rp=&range;
  auto c=begin();build(c,1,&bi,&rp);barrier(c,VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);a.ms=finish(c);
  VkAccelerationStructureDeviceAddressInfoKHR ai{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};ai.accelerationStructure=a.a;a.addr=address(dev,&ai);return a;
 }
 AS tlas(AS a){VkAccelerationStructureInstanceKHR instance{};instance.transform.matrix[0][0]=instance.transform.matrix[1][1]=instance.transform.matrix[2][2]=1;instance.mask=255;instance.flags=VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;instance.accelerationStructureReference=a.addr;
  auto b=upload(&instance,sizeof(instance),VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT|VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR);
  VkAccelerationStructureGeometryInstancesDataKHR ins{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};ins.data.deviceAddress=b.addr;VkAccelerationStructureGeometryKHR g{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};g.geometryType=VK_GEOMETRY_TYPE_INSTANCES_KHR;g.geometry.instances=ins;return makeAS(g,1,VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR);}
 Pipe pipeline(const char* path,const std::vector<VkDescriptorType>& types){
  std::ifstream f(path,std::ios::binary|std::ios::ate);ck(bool(f),"SPV open");std::streamoff bytes=f.tellg();ck(bytes>0&&bytes%4==0,"SPV size");std::vector<uint32_t> code(static_cast<size_t>(bytes)/4);f.seekg(0);f.read(reinterpret_cast<char*>(code.data()),bytes);
  Pipe p;std::vector<VkDescriptorSetLayoutBinding> b(types.size());std::vector<VkDescriptorPoolSize> ps;for(uint32_t i=0;i<types.size();i++){b[i]={i,types[i],1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};auto it=std::find_if(ps.begin(),ps.end(),[&](auto x){return x.type==types[i];});if(it==ps.end())ps.push_back({types[i],1});else it->descriptorCount++;}
  VkDescriptorSetLayoutCreateInfo d{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};d.bindingCount=uint32_t(b.size());d.pBindings=b.data();vk(vkCreateDescriptorSetLayout(dev,&d,nullptr,&p.dsl));VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT,0,16};VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};pl.setLayoutCount=1;pl.pSetLayouts=&p.dsl;pl.pushConstantRangeCount=1;pl.pPushConstantRanges=&range;vk(vkCreatePipelineLayout(dev,&pl,nullptr,&p.pl));
  VkShaderModule mod{};VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};sm.codeSize=code.size()*4;sm.pCode=code.data();vk(vkCreateShaderModule(dev,&sm,nullptr,&mod));
  VkComputePipelineCreateInfo pi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};pi.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;pi.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;pi.stage.module=mod;pi.stage.pName="main";pi.layout=p.pl;vk(vkCreateComputePipelines(dev,VK_NULL_HANDLE,1,&pi,nullptr,&p.p));vkDestroyShaderModule(dev,mod,nullptr);
  VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};dp.maxSets=1;dp.poolSizeCount=uint32_t(ps.size());dp.pPoolSizes=ps.data();vk(vkCreateDescriptorPool(dev,&dp,nullptr,&p.pool));VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};da.descriptorPool=p.pool;da.descriptorSetCount=1;da.pSetLayouts=&p.dsl;vk(vkAllocateDescriptorSets(dev,&da,&p.set));pipes.push_back(p);return p;
 }
 void bindStorage(Pipe p,uint32_t binding,Buf b){VkDescriptorBufferInfo bi{b.b,0,b.size};VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};w.dstSet=p.set;w.dstBinding=binding;w.descriptorCount=1;w.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;w.pBufferInfo=&bi;vkUpdateDescriptorSets(dev,1,&w,0,nullptr);}
 void bindAS(Pipe p,AS a){VkWriteDescriptorSetAccelerationStructureKHR x{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};x.accelerationStructureCount=1;x.pAccelerationStructures=&a.a;VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};w.pNext=&x;w.dstSet=p.set;w.dstBinding=0;w.descriptorCount=1;w.descriptorType=VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;vkUpdateDescriptorSets(dev,1,&w,0,nullptr);}
 double dispatch(Pipe p,std::array<uint32_t,4> pc,uint32_t n,bool asRead=false){auto c=begin();vkCmdBindPipeline(c,VK_PIPELINE_BIND_POINT_COMPUTE,p.p);vkCmdBindDescriptorSets(c,VK_PIPELINE_BIND_POINT_COMPUTE,p.pl,0,1,&p.set,0,nullptr);vkCmdPushConstants(c,p.pl,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(pc),pc.data());vkCmdDispatch(c,(n+127)/128,1,1);barrier(c,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,asRead?VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR:VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_SHADER_WRITE_BIT,asRead?VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR:VK_ACCESS_HOST_READ_BIT);return finish(c);}
};
struct Segment{float cp[4][4];uint32_t id[4];};static_assert(sizeof(Segment)==80);
struct Result{uint32_t hit,t,visits,accepted;};
int main(int argc,char** argv){try{ck(argc==3,"alt_geometry.spv geometry_bench.spv");Gpu g;
 constexpr uint32_t strands=16384,spans=16,N=strands*spans,R=65536;
 std::mt19937 gen(823);std::uniform_real_distribution<float> rnd(0,1);
 std::vector<Segment> seg(N);std::vector<VkAabbPositionsKHR> aabbs(N);
 for(uint32_t i=0;i<strands;i++){
  float x=(rnd(gen)-.5f)*.32f,y=(rnd(gen)-.5f)*.054f,phase=rnd(gen)*6.28318f,wave=.006f+rnd(gen)*.012f,rad=.00005f+rnd(gen)*.00006f,length=.28f+rnd(gen)*.06f;
  auto point=[&](int j){float u=float(j)/spans;return std::array<float,4>{x+wave*std::sin(phase+u*3.f),y+.6f*wave*std::cos(phase+u*4.f),length*u,rad*(1-.9f*u)};};
  for(uint32_t j=0;j<spans;j++){auto a=point(j),b=point(j+1);auto& s=seg[i*spans+j];
   for(int k=0;k<4;k++){s.cp[0][k]=2*a[k]-b[k];s.cp[1][k]=a[k];s.cp[2][k]=b[k];s.cp[3][k]=2*b[k]-a[k];}
   s.id[0]=i;auto& box=aabbs[i*spans+j];box={std::min(a[0]-a[3],b[0]-b[3]),std::min(a[1]-a[3],b[1]-b[3]),std::min(a[2]-a[3],b[2]-b[3]),std::max(a[0]+a[3],b[0]+b[3]),std::max(a[1]+a[3],b[1]+b[3]),std::max(a[2]+a[3],b[2]+b[3])};}
 }
 constexpr VkBufferUsageFlags input=VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT|VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
 auto segbuf=g.upload(seg.data(),seg.size()*sizeof(Segment),VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
 auto ab=g.upload(aabbs.data(),aabbs.size()*sizeof(VkAabbPositionsKHR),input);
 auto out=g.make(R*sizeof(Result),VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,true);
 auto geom=g.pipeline(argv[1],{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER});
 auto ray=g.pipeline(argv[2],{VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER});g.bindStorage(ray,1,segbuf);g.bindStorage(ray,2,out);
 // Probe native endpoint packing only: no claim that native BLAS is supported.
 auto native=g.make(uint64_t(N)*32,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,true);g.bindStorage(geom,0,segbuf);g.bindStorage(geom,1,native);double endpointMs=g.dispatch(geom,{0,N,0,3},N);
 auto* nativeFloats=static_cast<const float*>(native.ptr);double maxEndpoint=0.;
 for(uint32_t i=0;i<N;i++)for(int end=0;end<2;end++)for(int k=0;k<4;k++){
    float expected=(seg[i].cp[end][k]+4.f*seg[i].cp[end+1][k]+seg[i].cp[end+2][k])/6.f;
    maxEndpoint=std::max(maxEndpoint,double(std::abs(nativeFloats[i*8+end*4+k]-expected)));
 }
 ck(maxEndpoint<1e-6,"native endpoint pack parity");std::cout<<"native endpoint pack bytes "<<native.size<<" gpuMs "<<endpointMs<<" maxAbs "<<maxEndpoint<<" PASS (geometry data only)"<<std::endl;
 std::array<std::array<std::vector<Result>,2>,4> results;
 for(uint32_t mode=0;mode<4;mode++){
  VkAccelerationStructureGeometryKHR geo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};geo.flags=0;uint32_t count=N;double expand=0;uint64_t geomBytes=ab.size;
  if(mode==0){geo.geometryType=VK_GEOMETRY_TYPE_AABBS_KHR;geo.geometry.aabbs.sType=VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR;geo.geometry.aabbs.data.deviceAddress=ab.addr;geo.geometry.aabbs.stride=sizeof(VkAabbPositionsKHR);}
  else if(mode==3){geomBytes=uint64_t(N)*2*sizeof(VkAabbPositionsKHR);auto v=g.make(geomBytes,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|input);g.bindStorage(geom,0,segbuf);g.bindStorage(geom,1,v);expand=g.dispatch(geom,{0,N,0,4},N,true);
  geo.geometryType=VK_GEOMETRY_TYPE_AABBS_KHR;geo.geometry.aabbs.sType=VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR;geo.geometry.aabbs.data.deviceAddress=v.addr;geo.geometry.aabbs.stride=sizeof(VkAabbPositionsKHR);count=N*2;}
  else {uint32_t verts=N*(mode==1?12:24);geomBytes=uint64_t(verts)*12;auto v=g.make(geomBytes,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|input);g.bindStorage(geom,0,segbuf);g.bindStorage(geom,1,v);expand=g.dispatch(geom,{0,N,0,mode},N,true);
  geo.geometryType=VK_GEOMETRY_TYPE_TRIANGLES_KHR;geo.geometry.triangles.sType=VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;geo.geometry.triangles.vertexFormat=VK_FORMAT_R32G32B32_SFLOAT;geo.geometry.triangles.vertexData.deviceAddress=v.addr;geo.geometry.triangles.vertexStride=12;geo.geometry.triangles.maxVertex=verts-1;geo.geometry.triangles.indexType=VK_INDEX_TYPE_NONE_KHR;count=verts/3;}
  AS blas=g.makeAS(geo,count,VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR),tlas=g.tlas(blas);g.bindAS(ray,tlas);
  std::cout<<"mode "<<mode<<" segments "<<N<<" primitives "<<count<<" geometryBytes "<<geomBytes<<" blasBytes "<<blas.bytes<<" scratchBytes "<<blas.scratch<<" expandMs "<<expand<<" buildMs "<<blas.ms<<" tlasMs "<<tlas.ms<<std::endl;
  for(uint32_t shadow=0;shadow<2;shadow++){std::vector<double> timings;g.dispatch(ray,{R,mode,shadow,12345},R);for(int repeat=0;repeat<5;repeat++)timings.push_back(g.dispatch(ray,{R,mode,shadow,12345},R));std::sort(timings.begin(),timings.end());auto* q=static_cast<Result*>(out.ptr);results[mode][shadow].assign(q,q+R);uint64_t hits=0,visits=0,accept=0;for(uint32_t j=0;j<R;j++){hits+=q[j].hit;visits+=q[j].visits;accept+=q[j].accepted;}
   std::cout<<"rays "<<R<<" mode "<<mode<<" shadow "<<shadow<<" gpuMs "<<timings[2]<<" hits "<<hits<<" visits "<<visits<<" accepted "<<accept;
   if(mode){auto& old=results[0][shadow];uint64_t miss=0,extra=0,both=0,tDifferent=0;double maxTError=0;for(uint32_t j=0;j<R;j++){miss+=old[j].hit&&!q[j].hit;extra+=!old[j].hit&&q[j].hit;both+=old[j].hit&&q[j].hit;if(!shadow&&old[j].hit&&q[j].hit){float a,b;std::memcpy(&a,&old[j].t,4);std::memcpy(&b,&q[j].t,4);double e=std::abs(double(a)-b);maxTError=std::max(maxTError,e);tDifferent+=e>1e-6;}}std::cout<<" matching "<<both<<" missed "<<miss<<" extra "<<extra<<" tDiffAbove1um "<<tDifferent<<" maxTErrorM "<<maxTError;if(mode==3)ck(miss==0&&extra==0&&tDifferent==0,"micro reference parity");}std::cout<<std::endl;
  }
 }
 return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}}
