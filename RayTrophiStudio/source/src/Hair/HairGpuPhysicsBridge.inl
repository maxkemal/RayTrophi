// Included inside Hair::GuideDynamics after the normal CPU solver helpers.
// The gate is intentionally narrow: canonical skinned horse grooms, no
// external field callback, bounded graph and capsules, same fixed-clock ticks.
inline bool materialize(GroomState& st,HairGroom& g){
    if(!st.gpu)return true;
    RTPERF_FRAME_SCOPE("sim.hair.gpu_physics_materialize");
    auto state=st.gpu;auto i=st.gpuIndex;st.gpu.reset();st.gpuGroom=nullptr;
    if(i>=state->layouts.size())return false;const auto& l=state->layouts[i];auto& m=st.simulation;
    if(m.count!=l.count||m.points!=l.P||m.size()!=g.guides.size()*l.P)return false;
    std::vector<GpuPhysics::Lane> a,b,c,d;
    if(!state->read(l.p,m.size(),a)||!state->read(l.prev,m.size(),b)||!state->read(l.out,m.size(),c)||!state->read(l.outPrev,m.size(),d))return false;
    auto v=[](const GpuPhysics::Lane& x){return Vec3(x[0],x[1],x[2]);};
    for(size_t j=0;j<m.size();++j){m.p[j]=v(a[j]);m.prev[j]=v(b[j]);}
    for(size_t j=0;j<g.guides.size();++j){auto& h=g.guides[j];h.prevPositions.resize(l.P);for(unsigned k=0;k<l.P;++k){size_t x=j*l.P+k;h.points[k].position=v(c[x]);h.prevPositions[k]=v(d[x]);}}
    return true;
}
inline bool gpuOrdered(){const auto* hf=RasterPoseHandoff::active;return hf&&(hf->goals||hf->rt);}
inline void sync(const HairSystem& sys,const std::string& name){std::lock_guard lock(guard);auto i=systems.find(&sys);if(i==systems.end())return;auto j=i->second.grooms.find(name);if(j!=i->second.grooms.end()&&j->second.gpuGroom)materialize(j->second,*j->second.gpuGroom);}
inline void syncAll(const HairSystem& sys){std::lock_guard lock(guard);auto i=systems.find(&sys);if(i==systems.end())return;for(auto& [n,st]:i->second.grooms)if(st.gpuGroom)materialize(st,*st.gpuGroom);}
inline GpuPhysics::View gpuView(const HairSystem& sys,const std::string& name){std::lock_guard lock(guard);auto i=systems.find(&sys);if(i==systems.end())return {};auto j=i->second.grooms.find(name);return j!=i->second.grooms.end()&&j->second.gpu?j->second.gpu->view(j->second.gpuIndex):GpuPhysics::View{};}
inline std::vector<uint64_t> gpuKey(Job* jobs,size_t n){
    std::vector<uint64_t> key;for(size_t i=0;i<n;++i){const auto& j=jobs[i];const auto& m=j.st->simulation;key.insert(key.end(),{uint64_t(reinterpret_cast<uintptr_t>(j.st)),m.count,m.points,uint64_t(m.neighbors.size()),uint64_t(reinterpret_cast<uintptr_t>(m.neighbors.data())),uint64_t(j.caps->size()),uint64_t(j.contact?j.st->neck.now.size():0),uint64_t(reinterpret_cast<uintptr_t>(j.st->neck.support.data()))});}return key;
}
inline bool gpuRun(Job* jobs,size_t n,std::vector<Task>& tasks){
    using Lane=GpuPhysics::Lane;using Layout=GpuPhysics::Layout;
    static bool failed=false;const auto* hf=RasterPoseHandoff::active;
    const auto* opt=std::getenv("RAYTROPHI_HAIR_GPU_PHYSICS");
    if(failed||!hf||!hf->deferring||!(hf->goals||hf->rt)||!hf->physicsDevice||(opt&&std::strcmp(opt,"1")))return false;
    const auto* verify=std::getenv("RAYTROPHI_HAIR_PHYSICS_VERIFY");
    auto& dev=*hf->physicsDevice;VkPhysicalDeviceProperties props{};vkGetPhysicalDeviceProperties(dev.getPhysicalDevice(),&props);if(!opt&&(props.vendorID!=0x10de||props.deviceType!=VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU))return false;const auto ticks=jobs[0].ticks.size();
    for(size_t i=0;i<n;++i){auto& j=jobs[i];auto& g=*j.groom;auto& m=j.st->simulation;
        if(!j.gpuAllowed||j.ticks.size()!=ticks||m.count>2048||m.points<2||m.points>16||j.caps->size()>32||
           (j.force&&g.params.forceInfluence>0.f)||g.bound.meshes.size()!=1||!g.bound.legacy.empty()||g.params.interpolatedPerGuide==0)return false;
        auto mesh=g.bound.meshes[0].lock();if(!mesh||!mesh->transient||!mesh->nodeName.ends_with("__Anatomy_skin"))return false;
    }
    RTPERF_FRAME_SCOPE("sim.hair.gpu_physics_frame");
    const auto key=gpuKey(jobs,n);auto state=jobs[0].st->gpu;bool reuse=state&&state->ready&&state->dev==&dev&&state->key==key;
    for(size_t i=0;i<n&&reuse;++i)reuse=jobs[i].st->gpu==state&&jobs[i].st->gpuIndex==i;
    GpuPhysics::Packet packet;
    auto lane=[](Vec3 p,float w=0){return Lane{p.x,p.y,p.z,w};};
    auto index=[](uint32_t x){return x==~0u?-1.f:float(x);};
    if(!reuse){
        for(size_t i=0;i<n;++i)if(!materialize(*jobs[i].st,*jobs[i].groom))return false;
        std::vector<Lane> init(n*6);std::vector<Layout> ls(n);auto reserve=[&](size_t count){uint32_t off=uint32_t(init.size());init.resize(init.size()+count);return off;};
        uint32_t guides=0,lanes=0;
        for(size_t i=0;i<n;++i){auto& j=jobs[i];auto& m=j.st->simulation;auto& l=ls[i];l.count=m.count;l.P=m.points;l.pairs=uint32_t(m.neighbors.size());l.caps=uint32_t(j.caps->size());l.planes=j.contact?uint32_t(j.st->neck.now.size()):0;
            l.p=reserve(m.size());l.prev=reserve(m.size());l.goal=reserve(m.size());l.norm=reserve(m.count);l.pair=reserve(l.pairs);l.anchor=reserve(m.size()*2);l.cap=reserve(l.caps*2);l.plane=reserve(l.planes*2);l.out=reserve(m.size());l.outPrev=reserve(m.size());
            l.inputRecord=reserve(3);l.goalBefore=reserve(m.size());l.goalNow=reserve(m.size());l.normBefore=reserve(m.count);l.normNow=reserve(m.count);l.capBefore=reserve(l.caps*2);l.capNow=reserve(l.caps*2);l.planeBefore=reserve(l.planes*2);l.planeNow=reserve(l.planes*2);
            for(size_t k=0;k<m.size();++k){init[l.p+k]=lane(m.p[k]);init[l.prev+k]=lane(m.prev[k]);NeckContact::Pair a{~0u,~0u,~0u,~0u,~0u,~0u};if(j.contact&&k<j.st->neck.support.size())a=j.st->neck.support[k];init[l.anchor+k*2]={index(a.node),index(a.mid),index(a.nodeFront),index(a.nodeBack)};init[l.anchor+k*2+1]={index(a.midFront),index(a.midBack),0,0};}
            std::vector<std::vector<Pair>> levels;std::vector<uint32_t> last(m.count,0);for(auto a:m.neighbors){auto k=std::max(last[a.a],last[a.b]);last[a.a]=last[a.b]=k+1;if(k>=levels.size())levels.resize(k+1);levels[k].push_back(a);}
            l.levels=uint32_t(levels.size());l.level=reserve(l.levels);uint32_t next=0;
            for(size_t k=0;k<levels.size();++k){uint32_t begin=next;for(auto a:levels[k])init[l.pair+next++]={float(a.a),float(a.b),a.spacing,0};init[l.level+k]={float(begin),float(next),0,0};}
            if(init.size()>=16777216u)return false;
            guides+=m.count;lanes+=m.points-1;
        }
        state=GpuPhysics::make(dev,init.size());if(!state)return false;state->layouts=std::move(ls);state->key=key;state->groups=uint32_t(n);state->guides=guides;state->lanes=lanes;
        GpuPhysics::Upload cold;cold.mode=99;packet.add(cold,0,init.data(),init.size());packet.stages.push_back(std::move(cold));
    }
    tasks.resize(n);
    auto header=[&](GpuPhysics::Upload& u,bool presentation){
        std::vector<Lane> values(n*6);uint32_t first=0,lf=0;
        for(size_t i=0;i<n;++i){auto& j=jobs[i];auto& g=*j.groom;const auto& l=state->layouts[i];
            float margin=j.contact&&(presentation?(j.ticks.empty()||j.ticks.back().alpha<.99999f):true)?j.margin:0.f;
            Params q;q.damping=std::clamp(g.params.physicsDamping,0.f,1.f);q.restore=std::clamp(g.params.physicsStiffness/std::max(g.params.physicsMass,.05f),0.f,1.f);q.clear=std::max(.0005f,g.params.rootRadius);
            values[i*6]={float(l.p),float(l.prev),float(l.goal),float(l.norm)};values[i*6+1]={float(l.pair),float(l.pairs),float(l.cap),float(l.caps)};
            values[i*6+2]={float(l.anchor),float(l.plane),float(first),float(l.count)};values[i*6+3]={float(lf),float(l.P),q.damping,q.restore};values[i*6+4]={q.clear,q.friction,margin,float(l.inputRecord)};
            values[i*6+5]={float(l.level),float(l.levels),float(l.out),float(l.outPrev)};first+=l.count;lf+=l.P-1;
        }
        packet.add(u,0,values.data(),values.size());
    };
    {
        RTPERF_FRAME_SCOPE("sim.hair.gpu_physics_pose_pack");
        GpuPhysics::Upload pose;pose.mode=99;header(pose,false);std::vector<Lane> data;
        for(size_t i=0;i<n;++i){auto& j=jobs[i];auto& st=*j.st;auto& m=st.simulation;auto& g=*j.groom;const auto& l=state->layouts[i];
            Lane r[3]={{float(l.goalBefore),float(l.goalNow),float(l.normBefore),float(l.normNow)},{float(l.capBefore),float(l.capNow),float(l.planeBefore),float(l.planeNow)},{0,float(l.planes),0,0}};packet.add(pose,l.inputRecord,r,3);
            data.resize(m.size());for(size_t k=0;k<m.size();++k)data[k]=lane(st.lastGoals[k],g.guides[k/l.P].points[k%l.P].radius);packet.add(pose,l.goalBefore,data.data(),data.size());
            for(size_t k=0;k<m.size();++k)data[k]=lane(st.styled[k],st.lengths[k]);packet.add(pose,l.goalNow,data.data(),data.size());
            data.resize(m.count);for(size_t k=0;k<m.count;++k)data[k]=lane(st.lastNormals[k],float(m.active[k]));packet.add(pose,l.normBefore,data.data(),data.size());
            for(size_t k=0;k<m.count;++k)data[k]=lane(st.normals[k],float(m.active[k]));packet.add(pose,l.normNow,data.data(),data.size());
            data.resize(l.caps*2);for(size_t k=0;k<l.caps;++k){auto& c=st.lastCaps[k];data[k*2]=lane(c.a,c.radius);data[k*2+1]=lane(c.b);}packet.add(pose,l.capBefore,data.data(),data.size());
            for(size_t k=0;k<l.caps;++k){auto& c=(*j.caps)[k];data[k*2]=lane(c.a,c.radius);data[k*2+1]=lane(c.b);}packet.add(pose,l.capNow,data.data(),data.size());
            if(l.planes){data.resize(l.planes*2);for(size_t k=0;k<l.planes;++k){auto& a=st.neck.before[k];data[k*2]=lane(a.p);data[k*2+1]=lane(a.n);}packet.add(pose,l.planeBefore,data.data(),data.size());
                for(size_t k=0;k<l.planes;++k){auto& a=st.neck.now[k];data[k*2]=lane(a.p);data[k*2+1]=lane(a.n);}packet.add(pose,l.planeNow,data.data(),data.size());}
        }
        packet.stages.push_back(std::move(pose));
    }
    for(size_t k=0;k<ticks;++k){
        RTPERF_FRAME_SCOPE("sim.hair.gpu_physics_tick_pack");
        GpuPhysics::Upload u;u.mode=5;
        for(size_t i=0;i<n;++i){Lane a{jobs[i].ticks.data[k].alpha,float(state->layouts[i].planes),0,0};packet.add(u,state->layouts[i].inputRecord+2,&a,1);}
        packet.stages.push_back(std::move(u));
        if(verify){
            for(size_t i=0;i<n;++i)tickTask(jobs[i],k,tasks[i]);
            // First real live tick inputs, with independently calculated CPU
            // values. Offline native GPU mode 5 isolates arithmetic from solver.
            if(const char* prefix=std::getenv("RAYTROPHI_HAIR_TICK_INPUT_AUDIT");prefix){
                static thread_local unsigned dumped=0;if(dumped<3){
                    std::vector<Lane> input(state->size);for(const auto& u:packet.stages)for(const auto& c:u.copies)std::memcpy(reinterpret_cast<char*>(input.data())+c.dstOffset,reinterpret_cast<const char*>(packet.data.data())+c.srcOffset,size_t(c.size));
                    std::ofstream f(std::string(prefix)+std::to_string(dumped++)+".bin",std::ios::binary);
                    uint32_t h[]={state->groups,state->guides,state->lanes,uint32_t(state->size),uint32_t(n)*4};f.write(reinterpret_cast<const char*>(h),sizeof(h));f.write(reinterpret_cast<const char*>(input.data()),input.size()*16);
                    auto write=[&](unsigned off,unsigned kind,const std::vector<Lane>& x){uint32_t h[]={off,uint32_t(x.size()),kind};f.write(reinterpret_cast<const char*>(h),sizeof(h));f.write(reinterpret_cast<const char*>(x.data()),x.size()*16);};
                    for(size_t i=0;i<n;++i){auto& j=jobs[i];auto& m=j.st->simulation;auto& l=state->layouts[i];std::vector<Lane> data(m.size());
                        for(size_t v=0;v<m.size();++v)data[v]=lane(m.goals[v],m.lengths[v]);write(l.goal,0,data);
                        data.resize(m.count);for(size_t v=0;v<m.count;++v)data[v]=lane(m.normals[v],float(m.active[v]));write(l.norm,1,data);
                        data.resize(l.caps*2);for(size_t v=0;v<l.caps;++v){auto& c=(*tasks[i].caps)[v];data[v*2]=lane(c.a,c.radius);data[v*2+1]=lane(c.b);}write(l.cap,2,data);
                        data.resize(l.planes*2);for(size_t v=0;v<l.planes;++v){auto& p=(*j.planes)[v];data[v*2]=lane(p.p);data[v*2+1]=lane(p.n);}write(l.plane,3,data);
                    }
                }
            }
            Model::simulateBatch(tasks.data(),unsigned(n));
        }
    }
    GpuPhysics::Upload end;end.mode=6;header(end,true);packet.stages.push_back(std::move(end));
    if(!state->execute(packet,verify!=nullptr)){failed=true;if(verify){for(size_t i=0;i<n;++i){present(jobs[i]);jobs[i].st->gpu.reset();jobs[i].st->gpuGroom=nullptr;}return true;}return false;}
    double err=0,root=0;size_t mismatched=0,samples=0;
    for(size_t i=0;i<n;++i){auto& j=jobs[i];auto& st=*j.st;auto& g=*j.groom;auto& m=st.simulation;const auto& l=state->layouts[i];
        if(verify){
            present(j);std::vector<Lane> a,b,c,d;
            if(!state->read(l.p,m.size(),a)||!state->read(l.prev,m.size(),b)||!state->read(l.out,m.size(),c)||!state->read(l.outPrev,m.size(),d)){failed=true;return true;}
            auto cmp=[&](const Lane& x,Vec3 y){Vec3 v(x[0],x[1],x[2]);double e=(v-y).length()*1000.;err=std::max(err,e);mismatched+=std::memcmp(&v,&y,12)!=0;return e;};
            for(size_t k=0;k<m.size();++k){cmp(a[k],m.p[k]);cmp(b[k],m.prev[k]);double e=cmp(c[k],g.guides[k/l.P].points[k%l.P].position);cmp(d[k],g.guides[k/l.P].prevPositions[k%l.P]);if(k%l.P==0)root=std::max(root,e);samples+=4;}
        }else{if(j.contact)st.neck.before.swap(st.neck.now);st.lastGoals=st.styled;st.lastNormals=st.normals;st.lastCaps=*j.caps;}
        st.gpu=state;st.gpuIndex=i;st.gpuGroom=&g;
    }
    if(verify){std::ofstream log(verify,std::ios::app);log<<"ticks "<<ticks<<" guides "<<state->guides<<" samples "<<samples<<" mismatch "<<mismatched<<" max_mm "<<err<<" root_mm "<<root<<"\n";
        if(!(err<=.3&&root<=.0003)){failed=true;for(size_t i=0;i<n;++i){jobs[i].st->gpu.reset();jobs[i].st->gpuGroom=nullptr;}return true;}}
    return true;
}
