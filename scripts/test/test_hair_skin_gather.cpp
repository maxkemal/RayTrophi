// Same two production SPVs, same actual indexed skin data and deindexed corner
// streams. Native device, explicit skin -> gather barrier. Synthetic transforms
// exercise non-unit affine scales (normal inverse transpose, not M*N).
#define HAIR_RASTER_GPU_USE_FIXTURE_ONLY
#include "test_hair_child_surface.cpp"
#include "../../RayTrophiStudio/source/src/Hair/HairRasterGpu.h"
using Hair::RasterGpu::GatherPush;
struct Pipe {
    GPU& g;VkDescriptorSetLayout dl{};VkPipelineLayout pl{};VkPipeline pipe{};VkDescriptorPool pool{};VkDescriptorSet set{};
    Pipe(GPU& gpu,const char* path,const std::vector<Buffer*>& b,uint32_t pushBytes):g(gpu){
        uint32_t n=uint32_t(b.size());std::vector<VkDescriptorSetLayoutBinding> bind(n);
        for(uint32_t i=0;i<n;++i)bind[i]={i,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};li.bindingCount=n;li.pBindings=bind.data();vk(vkCreateDescriptorSetLayout(g.dev,&li,nullptr,&dl));
        VkPushConstantRange pc{VK_SHADER_STAGE_COMPUTE_BIT,0,pushBytes};VkPipelineLayoutCreateInfo pi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};pi.setLayoutCount=1;pi.pSetLayouts=&dl;pi.pushConstantRangeCount=1;pi.pPushConstantRanges=&pc;vk(vkCreatePipelineLayout(g.dev,&pi,nullptr,&pl));
        std::ifstream in(path,std::ios::binary|std::ios::ate);check(bool(in),"SPV file");auto len=size_t(in.tellg());in.seekg(0);std::vector<uint32_t> code(len/4);in.read(reinterpret_cast<char*>(code.data()),len);
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};mi.codeSize=len;mi.pCode=code.data();VkShaderModule module{};vk(vkCreateShaderModule(g.dev,&mi,nullptr,&module));
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};ci.layout=pl;ci.stage={VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;ci.stage.module=module;ci.stage.pName="main";vk(vkCreateComputePipelines(g.dev,VK_NULL_HANDLE,1,&ci,nullptr,&pipe));vkDestroyShaderModule(g.dev,module,nullptr);
        VkDescriptorPoolSize sz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,n};VkDescriptorPoolCreateInfo po{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};po.maxSets=1;po.poolSizeCount=1;po.pPoolSizes=&sz;vk(vkCreateDescriptorPool(g.dev,&po,nullptr,&pool));
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};ai.descriptorPool=pool;ai.descriptorSetCount=1;ai.pSetLayouts=&dl;vk(vkAllocateDescriptorSets(g.dev,&ai,&set));
        std::vector<VkDescriptorBufferInfo> infos(n);std::vector<VkWriteDescriptorSet> wr(n);
        for(uint32_t i=0;i<n;++i){infos[i]={b[i]->b,0,b[i]->size};wr[i]={VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};wr[i].dstSet=set;wr[i].dstBinding=i;wr[i].descriptorCount=1;wr[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;wr[i].pBufferInfo=&infos[i];}
        vkUpdateDescriptorSets(g.dev,n,wr.data(),0,nullptr);
    }
    ~Pipe(){vkDestroyDescriptorPool(g.dev,pool,nullptr);vkDestroyPipeline(g.dev,pipe,nullptr);vkDestroyPipelineLayout(g.dev,pl,nullptr);vkDestroyDescriptorSetLayout(g.dev,dl,nullptr);}
    void dispatch(VkCommandBuffer cmd,const void* pc,uint32_t bytes,uint32_t groups){vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipe);vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,&set,0,nullptr);vkCmdPushConstants(cmd,pl,VK_SHADER_STAGE_COMPUTE_BIT,0,bytes,pc);vkCmdDispatch(cmd,groups,1,1);}
};
int main(int argc,char** argv){try{
    check(argc==4,"fixture skinning.spv gather.spv");std::ifstream in(argv[1],std::ios::binary);
    auto read=[&](void* p,size_t n){check(bool(in.read(static_cast<char*>(p),n)),"fixture truncated");};
    uint32_t H[3];read(H,12);auto [N,C,B]=H;check(N>100000&&C>500000&&B>40,"real skin");
    std::vector<Vec3> p0(N),p1(N),n0(N),n1(N),dir(N);
    std::vector<std::array<uint32_t,4>> ids(N);std::vector<std::array<float,4>> w(N);std::vector<uint32_t> idx(C);
    read(p0.data(),N*12);read(p1.data(),N*12);read(n0.data(),N*12);read(n1.data(),N*12);read(ids.data(),N*16);read(w.data(),N*16);read(idx.data(),C*4);
    std::vector<uint32_t> first(N,0xffffffffu);for(uint32_t c=0;c<C;++c)if(first[idx[c]]==0xffffffffu)first[idx[c]]=c;
    SkinTupleCache::Weights weights(N);std::vector<uint32_t> demand(N);
    for(uint32_t i=0;i<N;++i){demand[i]=i;for(int k=0;k<4;++k)weights[i].emplace_back(ids[i][k],w[i][k]);}
    SkinTupleCache tuples;check(tuples.build(weights),"tuple cache build");
    std::cout<<"exact weight tuples "<<tuples.representative.size()<<" / "<<N<<"\n";
    GPU gpu;
    std::vector<Vec3> bp(C),bn(C);std::vector<std::array<uint32_t,4>> ci(C);std::vector<std::array<float,4>> cw(C);
    for(uint32_t c=0;c<C;++c){ci[c]=ids[idx[c]];cw[c]=w[idx[c]];}
    std::vector<Matrix4x4> mats(B);
    std::vector<float> lanes(size_t(N)*20+32,0.f);uint32_t xf=N*2,out=xf+8;
    for(uint32_t v=0;v<N;++v){
        dir[v]=unit(Vec3::cross(n0[v],Vec3(0,1,0)),Vec3(1,0,0));
    }
    auto mapped=buildRasterGatherMap(N,idx,dir.data());check(bool(mapped),"production map generation");
    for(uint32_t v=0;v<N;++v)check((*mapped)[size_t(v)*8]==(first[v]==0xffffffffu?-1.f:float(first[v])),"production map corner");
    std::copy(mapped->begin(),mapped->end(),lanes.begin());
    auto P=gpu.make(C*12),Nor=gpu.make(C*12),I=gpu.make(C*16,ci.data()),W=gpu.make(C*16,cw.data()),Pal=gpu.make(B*64),Sk=gpu.make(C*12),Sn=gpu.make(C*12),L=gpu.make(lanes.size()*4);
    {
        Pipe skin(gpu,argv[2],{&P,&Nor,&I,&W,&Pal,&Sk,&Sn},8);
        Pipe gather(gpu,argv[3],{&L,&Sk,&Nor,&I,&W,&Pal},sizeof(GatherPush));
        VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};cpi.queueFamilyIndex=gpu.fam;VkCommandPool pool{};vk(vkCreateCommandPool(gpu.dev,&cpi,nullptr,&pool));
        for(int pose=0;pose<3;++pose){
            for(uint32_t c=0;c<C;++c){auto v=idx[c];bp[c]=pose==0?p0[v]:pose==1?p0[v]+(p1[v]-p0[v])*.6f:p1[v];bn[c]=(pose==0?n0[v]:pose==1?n0[v]+(n1[v]-n0[v])*.6f:n1[v]).normalize();}
            for(uint32_t j=0;j<B;++j){
                Matrix4x4 a;a.setIdentity();if(pose){float theta=(float(j%9)-4.f)*.065f*pose,cs=std::cos(theta),sn=std::sin(theta);a.m[0][0]=cs*(1.f+.004f*j);a.m[0][2]=sn;a.m[2][0]=-sn*(1.f+.004f*j);a.m[2][2]=cs;a.m[1][1]=.95f+.002f*j;a.m[0][3]=.01f*float(j%7);a.m[1][3]=.015f*float(j%5);}
                mats[j]=a;
            }
            tuples.prepare(weights,&mats,demand);
            for(uint32_t v=0;v<N;++v){auto m=skinMatrix(weights[v],&mats),n=m.inverse().transpose();auto k=tuples.vertex[v];
                check(!std::memcmp(&m,&tuples.matrix[k],sizeof(m))&&!std::memcmp(&n,&tuples.normal[k],sizeof(n)),"bit-exact tuple matrix/normal");}
            Matrix4x4 x;x.setIdentity();if(pose){x.m[0][0]=1.2f;x.m[1][1]=.83f;x.m[2][2]=1.1f;x.m[0][3]=.54f;x.m[1][3]=-.13f;}
            auto nx=x.inverse().transpose();auto pack=[&](unsigned n,const Matrix4x4& m){for(unsigned c=0;c<4;++c)for(unsigned r=0;r<4;++r)lanes[4*n+4*c+r]=m.m[r][c];};pack(xf,x);pack(xf+4,nx);
            std::memcpy(P.p,bp.data(),C*12);std::memcpy(Nor.p,bn.data(),C*12);std::memcpy(Pal.p,mats.data(),B*64);std::memcpy(L.p,lanes.data(),lanes.size()*4);
            VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};ai.commandPool=pool;ai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ai.commandBufferCount=1;VkCommandBuffer cmd{};vk(vkAllocateCommandBuffers(gpu.dev,&ai,&cmd));VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};vk(vkBeginCommandBuffer(cmd,&bi));
            uint32_t pc[]{C,B};skin.dispatch(cmd,pc,8,(C+255)/256);
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};mb.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;mb.dstAccessMask=VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&mb,0,nullptr,0,nullptr);
            GatherPush gc{N,0,xf,out,B,C};gather.dispatch(cmd,&gc,sizeof(gc),(N+127)/128);
            mb.dstAccessMask=VK_ACCESS_HOST_READ_BIT;vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&mb,0,nullptr,0,nullptr);
            vk(vkEndCommandBuffer(cmd));VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};si.commandBufferCount=1;si.pCommandBuffers=&cmd;auto time=std::chrono::steady_clock::now();vk(vkQueueSubmit(gpu.queue,1,&si,VK_NULL_HANDLE));vk(vkQueueWaitIdle(gpu.queue));double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-time).count();vkFreeCommandBuffers(gpu.dev,pool,1,&cmd);
            auto* data=static_cast<float*>(L.p)+out*4;double maxP=0,maxN=0,maxD=0;size_t count=0;
            for(uint32_t v=0;v<N;++v){if(first[v]==0xffffffffu)continue;auto c=first[v];std::vector<std::pair<int,float>> ws;for(int k=0;k<4;++k)ws.emplace_back(ids[v][k],w[v][k]);const auto m=skinMatrix(ws,&mats);
                auto pp=x.transform_point(m.transform_point(bp[c]));auto nn=unit(nx.transform_vector(m.inverse().transpose().transform_vector(bn[c])),Vec3(0,1,0));auto dd=x.transform_vector(m.transform_vector(dir[v]));auto a=data+size_t(v)*12;
                auto err=[](Vec3 p,const float* f){return double((p-Vec3(f[0],f[1],f[2])).length());};
                maxP=std::max(maxP,err(pp,a));maxN=std::max(maxN,err(nn,a+4));maxD=std::max(maxD,err(dd,a+8));++count;check(a[11]==1.f&&std::isfinite(a[0])&&std::isfinite(a[4]),"finite map direction");
            }
            std::cout<<"pose "<<pose<<" indexed "<<count<<" corners "<<C<<" root-max-mm "<<maxP*1000<<" normal-max "<<maxN<<" direction-max "<<maxD<<" skin+gather-host-ms "<<ms<<"\n";
            check(maxP<=.00003&&maxN<=.0001&&maxD<=.0001,"CPU/GPU surface parity");
        }
        vkDestroyCommandPool(gpu.dev,pool,nullptr);
    }
    for(auto b:{&P,&Nor,&I,&W,&Pal,&Sk,&Sn,&L})gpu.free(*b);
    std::cout<<"PASS direct real skin buffer gather, 3 poses, affine inverse transpose\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
