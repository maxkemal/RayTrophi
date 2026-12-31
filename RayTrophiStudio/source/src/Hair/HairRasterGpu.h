#pragma once
// Shared private split transport; RT push/segment SSBO ABI stays unchanged.
#include "HairChildSurface.h"
#include "HairRasterMaterial.h"
#include "HairRasterPoseHandoff.h"
#include "HairGpuPhysicsDevice.h"
#include "Backend/VulkanBackend.h"
#include <limits>
#include <cstdlib>
namespace Hair::RasterGpu {
using Push=VulkanRT::VulkanDevice::HairExpandPush;
static_assert(sizeof(Push)==120);
struct Groom {Push pc;uint32_t count;bool rooted;};
struct Batch;
struct Request {const Batch* data=nullptr;const void* owner=nullptr;bool uploaded=false;};
inline thread_local Request* pending=nullptr;
struct StaticBlock {
    uint64_t version=0;
    std::shared_ptr<const std::vector<float>> lanes;
    uint64_t floatOffset=0;
};
struct Patch {size_t floatIndex;size_t block;uint32_t laneOffset;};
struct PoseBlock {const void* source;uint32_t offset;size_t block=SIZE_MAX;};
struct GatherPush {uint32_t count,mapBase,transformBase,outBase,boneCount,cornerCount;};
struct GatherJob {
    GatherPush pc{};
    size_t mapBlock=0,outBlock=0;
    RasterPoseHandoff::Source source;
    std::vector<std::pair<uint32_t,Vec3>> verify;
};
struct GoalPush {uint32_t count,P,records,pose,outBase,vertexCount;};
struct GoalJob {GoalPush pc{};size_t recordBlock=0,poseBlock=0;std::vector<Vec3> verify;};
struct PhysicsCopy {GpuPhysics::View source;uint64_t offset;};
struct Batch {
    std::vector<float> lanes; // ONLY frame-varying lanes and small headers
    std::vector<uint32_t> colors;
    std::vector<uint64_t> layoutKey; // O(groom/block count), no bind payload hashing
    std::vector<Groom> jobs;
    std::vector<StaticBlock> blocks;
    std::vector<Patch> patches;
    std::vector<PoseBlock> poses;
    std::vector<GatherJob> gathers;
    std::vector<GoalJob> goals;
    std::vector<PhysicsCopy> physics;
    bool allowGather=true;
    bool physicalShading=false;
    std::vector<RasterMaterial::Record> materials;
    std::vector<std::string> materialNames;
    uint64_t vertexCount=0,bindCount=0,staticFloats=0;
    bool finalized=false;
    size_t staticBlock(uint64_t version,std::shared_ptr<const std::vector<float>> b){
        for(size_t i=0;i<blocks.size();++i)if(blocks[i].version==version)return i;
        const auto index=blocks.size();blocks.push_back({version,std::move(b),staticFloats});staticFloats+=blocks.back().lanes->size();return index;
    }
    PoseBlock poseBlock(const ChildSurface::Surface& s){
        // All grooms on the same skin share the MAP-capable posed vertices.
        const auto* source=s.rasterPoseVertices.get();
        if(source)for(const auto& p:poses)if(p.source==source)return p;
        // Same actual skinning output, published only after current playback
        // pose was submitted. No handle is retained outside this synchronous batch.
        const auto* borrowed=allowGather?RasterPoseHandoff::find(s.rasterGeometry):nullptr;
        if(source&&borrowed&&s.rasterGatherMap&&s.rasterGatherScratch){
            const size_t map=staticBlock(s.rasterGatherMapVersion,s.rasterGatherMap);
            const size_t out=staticBlock(s.rasterGatherScratchVersion,s.rasterGatherScratch);
            GatherJob g;g.pc.count=uint32_t(s.rasterPoseVertices->size());g.pc.transformBase=uint32_t(lanes.size()/4);
            g.pc.boneCount=borrowed->bones;g.pc.cornerCount=borrowed->corners;g.mapBlock=map;g.outBlock=out;g.source=*borrowed;
            const auto matrix=[&](const Matrix4x4& m){for(int c=0;c<4;++c)for(int r=0;r<4;++r)lanes.push_back(m.m[r][c]);};
            matrix(s.rasterCurrentXf);matrix(s.rasterCurrentXf.inverse().transpose());
            gathers.push_back(g);PoseBlock p{source,g.pc.transformBase,out};poses.push_back(p);return p;
        }
        const auto& vertices=source?*source:s.vertices.read();const size_t start=lanes.size(),count=vertices.size();
        if(lanes.capacity()<start+12*count)lanes.reserve(start+12*count+std::max(size_t(65536),count*2));
        lanes.resize(start+12*count);float* dst=lanes.data()+start;
        #pragma omp parallel for schedule(static) if(count>=8192)
        for(int i=0;i<int(count);++i){
            const auto& v=vertices[i];float* out=dst+size_t(i)*12;
            out[0]=v.p.x;out[1]=v.p.y;out[2]=v.p.z;out[3]=0.f;
            out[4]=v.n.x;out[5]=v.n.y;out[6]=v.n.z;out[7]=0.f;
            out[8]=v.dir.x;out[9]=v.dir.y;out[10]=v.dir.z;out[11]=v.hasDir?1.f:0.f;
        }
        const uint32_t offset=uint32_t(start/4);
        PoseBlock p{source,offset};if(source)poses.push_back(p);
        return p;
    }
    bool append(const HairGroom& g,const ChildSurface::Surface& s,uint32_t children,uint32_t seed,float r,float gg,float b,bool gpuGoal=false,GpuPhysics::View physicsView={},const HairMaterialParams* materialOverride=nullptr) {
        const size_t n=g.guides.size(),P=g.params.pointsPerStrand;
        if(physicalShading&&materials.size()>=8192)return false;
        if(finalized)return false;if(!n)return true;
        if(P<2||P>16||n>UINT32_MAX)return false;
        const uint64_t total=uint64_t(n)*std::max(children,1u),verts=total*(P-1)*2;
        if(total>UINT32_MAX||verts>UINT32_MAX-vertexCount||lanes.size()/4>UINT32_MAX||colors.size()>UINT32_MAX)return false;
        const bool rooted=children&&s.hasSurface();
        if(gpuGoal&&!rooted)return false;
        if(rooted&&bindCount+total>=0x80000000ull)return false;
        Push pc{};
        for(int c=0;c<4;++c)for(int row=0;row<4;++row)pc.transform[c*4+row]=g.transform.m[row][c];
        pc.guideOffset=uint32_t(lanes.size()/4);pc.guideCount=uint32_t(n);
        pc.childrenPerGuide=children;pc.pointsPerStrand=uint32_t(P);
        pc.avgScale=g.params.rootRadius*2.f;pc.childRadius=rooted?-std::max(g.params.childRadius,0.f)-1.f:g.params.childRadius;
        pc.clumpiness=g.params.clumpiness;pc.frizz=g.params.frizz;pc.childBaseSeed=seed;
        pc.guideColorOffset=uint32_t(colors.size());pc.useBSpline=uint32_t(bindCount);
        for(const auto& h:g.guides){
            if(h.points.size()!=P)return false;
            if(children&&!rooted){
                if(h.clumpScale!=1.f)return false;
                for(size_t k=0;k<P;++k)if(std::abs(h.points[k].v_coord-float(k)/float(P-1))>1e-6f)return false;
            }
        }
        const size_t start=lanes.size(),h=start+n*P*4,meta=h+12;
        lanes.resize(rooted?meta+n*4:h);colors.resize(size_t(pc.guideColorOffset)+n+8);
        float* base=lanes.data()+start;float* metadata=rooted?lanes.data()+meta:nullptr;uint32_t* coat=colors.data()+pc.guideColorOffset;
        auto pack=[](float v){return uint32_t(std::clamp(v,0.f,1.f)*255.f+.5f);};
        #pragma omp parallel for schedule(static) if(n>=4096)
        for(int j=0;j<int(n);++j){
            const auto& guide=g.guides[j];
            coat[j]=guide.hasCoatColor?pack(guide.coatColor.x)|(pack(guide.coatColor.y)<<8u)|(pack(guide.coatColor.z)<<16u)|0xff000000u:0u;
            float* out=base+size_t(j)*P*4;
            if(!gpuGoal&&!physicsView)for(const auto& pt:guide.points){*out++=pt.position.x;*out++=pt.position.y;*out++=pt.position.z;*out++=pt.radius;}
            if(metadata){float* m=metadata+size_t(j)*4;m[0]=guide.baseLength;m[1]=guide.clumpScale;m[2]=m[3]=0.f;}
        }
        auto bits=[](float f){uint32_t u;std::memcpy(&u,&f,4);return u;};
        uint32_t* c=coat+n;c[0]=bits(r);c[1]=bits(gg);c[2]=bits(b);c[3]=bits(std::clamp(g.material.tint,0.f,1.f));
        c[4]=bits(g.material.tintColor.x);c[5]=bits(g.material.tintColor.y);c[6]=bits(g.material.tintColor.z);
        c[7]=physicalShading?uint32_t(materials.size()):RasterMaterial::Legacy;
        if(physicalShading){materials.push_back(RasterMaterial::record(materialOverride?*materialOverride:g.material));materialNames.push_back(g.name);}
        layoutKey.insert(layoutKey.end(),{uint64_t(pc.guideOffset),uint64_t(pc.guideCount),uint64_t(pc.childrenPerGuide),uint64_t(P),uint64_t(seed),uint64_t(bindCount),uint64_t(rooted),uint64_t(gpuGoal),uint64_t(bool(physicsView))});
        if(physicsView){if(physicsView.size!=n*P*16ull)return false;physics.push_back({physicsView,uint64_t(pc.guideOffset)*16});}
        if(rooted){
            const uint64_t meshVersion=s.rasterMeshVersion?s.rasterMeshVersion:ChildSurface::nextRasterVersion();
            const uint64_t groomVersion=s.rasterBindVersion?s.rasterBindVersion:ChildSurface::nextRasterVersion();
            const auto verts=s.rasterStaticVertices?s.rasterStaticVertices:ChildSurface::staticVertexLanes(s.vertices.read());
            const auto faceNodes=s.rasterFaceNodes?s.rasterFaceNodes:s.staticFaceNodeLanes();
            const size_t vb=staticBlock(meshVersion,verts),fb=staticBlock(groomVersion,faceNodes);
            const auto pose=poseBlock(s); // may reallocate; use absolute indices after
            if(gpuGoal){
                if(pose.block==SIZE_MAX||!s.rasterGoalRecords||!s.rasterGoalVersion)return false;
                GoalJob job;job.pc={uint32_t(n),uint32_t(P),0,0,pc.guideOffset,uint32_t(s.rasterPoseVertices->size())};
                job.recordBlock=staticBlock(s.rasterGoalVersion,s.rasterGoalRecords);job.poseBlock=pose.block;
                if(std::getenv("RAYTROPHI_HAIR_GOAL_VERIFY"))for(size_t i=0;i<std::min(n,size_t(24));++i)for(const auto& pt:g.guides[i].points)job.verify.push_back(pt.position);
                goals.push_back(std::move(job));
            }
            lanes[h]=ChildSurface::bits(s.valid()?uint32_t(s.faces.size()):0u);
            lanes[h+1]=ChildSurface::bits(uint32_t((h+8)/4)); // vertex layout lane
            lanes[h+3]=ChildSurface::bits(uint32_t(meta/4));
            lanes[h+4]=g.params.length;lanes[h+5]=g.params.lengthVariation;lanes[h+6]=g.params.lift;lanes[h+7]=0.f;
            lanes[h+10]=ChildSurface::bits(pose.offset);lanes[h+11]=ChildSurface::bits(s.rasterUseMap?1u:0u);
            if(pose.block!=SIZE_MAX){
                patches.push_back({h+10,pose.block,0});
                if(std::getenv("RAYTROPHI_HAIR_GATHER_VERIFY"))for(auto& job:gathers)if(job.outBlock==pose.block&&job.verify.empty()){
                    for(size_t i=0;i<g.guides.size()&&job.verify.size()<24;++i)if(const auto* f=s.boundFace(g.guides[i].triangleIndex))
                        for(auto v:f->v)job.verify.push_back({v,s.vertices[v].p});
                }
            }
            patches.push_back({h+2,fb,uint32_t(s.faces.size())}); // KD follows faces
            patches.push_back({h+8,fb,0});patches.push_back({h+9,vb,0});
            layoutKey.insert(layoutKey.end(),{meshVersion,groomVersion,uint64_t(pose.offset),uint64_t(s.faces.size()),uint64_t(s.nodes.size())});
            bindCount+=total;
        }
        jobs.push_back({pc,uint32_t(total),rooted});vertexCount+=verts;return true;
    }
    bool finalize(){
        if(finalized)return true;
        const uint64_t base=lanes.size()/4;if(base+staticFloats/4>UINT32_MAX)return false;
        for(auto p:patches)lanes[p.floatIndex]=ChildSurface::bits(uint32_t(base+blocks[p.block].floatOffset/4+p.laneOffset));
        for(auto& g:gathers){
            g.pc.mapBase=uint32_t(base+blocks[g.mapBlock].floatOffset/4);
            g.pc.outBase=uint32_t(base+blocks[g.outBlock].floatOffset/4);
        }
        for(auto& g:goals){g.pc.records=uint32_t(base+blocks[g.recordBlock].floatOffset/4);g.pc.pose=uint32_t(base+blocks[g.poseBlock].floatOffset/4);}
        layoutKey.push_back(lanes.size());
        for(const auto& block:blocks)layoutKey.insert(layoutKey.end(),{block.version,uint64_t(block.lanes->size())});
        finalized=true;return true;
    }
    // RT ping-pong rebases guideOffset by the region base. Express all
    // surface offsets relative to the header/layout lane (including shared
    // prior-groom posed data, using defined uint32 wrap), not absolute.
    bool finalizeRt(){
        if(!finalize())return false;
        auto bits=[](float v){uint32_t x;std::memcpy(&x,&v,4);return x;};
        for(auto& g:jobs)if(g.rooted){
            uint32_t h=g.pc.guideOffset+g.pc.guideCount*g.pc.pointsPerStrand;size_t at=size_t(h)*4;
            uint32_t vb=bits(lanes[at+1]);if(uint64_t(vb)*4+3>=lanes.size())return false;
            for(unsigned i=1;i<4;++i)lanes[at+i]=ChildSurface::bits(bits(lanes[at+i])-h);
            for(unsigned i=0;i<3;++i){size_t x=size_t(vb)*4+i;lanes[x]=ChildSurface::bits(bits(lanes[x])-vb);}
        }
        return true;
    }
    size_t fullFloats()const{return lanes.size()+size_t(staticFloats);}
    bool upload(Backend::VulkanBackendAdapter& adapter){
#ifndef RT_PLAYER
        if(pending||!finalize())return false;
        Request r{this,&adapter,false};struct Scope {~Scope(){pending=nullptr;}} guard;
        pending=&r;RasterMaterial::Scope materialScope(materials,materialNames);adapter.uploadHairViewportLines({},0);return r.uploaded;
#else
        (void)adapter;return false;
#endif
    }
};
} // namespace Hair::RasterGpu
