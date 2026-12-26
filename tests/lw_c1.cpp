#include "LiveWorld/AnimalBodies.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
enum class LogLevel;
void sceneLogMessage(const std::string&, LogLevel) {}
namespace Platform { std::uint64_t processResidentBytes(){return 0;} }
using namespace RayTrophiSim::JoltIntegration;
using namespace Fauna;
using namespace LiveWorld;
void check(bool ok, const char* name) {
    std::printf("%s %s\n",ok ? "PASS" : "FAIL",name);
    if (!ok) std::exit(1);
}

int main(){
    JoltWorld w;
    JoltWorld::Config cfg; cfg.num_threads=1;
    check(w.init(cfg),"C1.3 Jolt");
    JoltBodyDesc floor;
    floor.motion_type=JoltMotionType::Static;floor.dynamic=false;
    floor.half_extents=Vec3(40,.5f,40);
    floor.transform=Matrix4x4::translation(0,-.5f,0);
    w.createBody(floor);
    JoltCharacterDesc desc;
    desc.feet=Vec3(-3,.001f,0);
    auto ch=w.createCharacter(desc);
    AnimalBodies pool;
    AnimalBodies::Player player;
    player.feet=desc.feet;
    player.walkSpeed=3;
    AnimalSpeciesInfo deer;deer.shoulder_m=1.5f;deer.look.chest_m=.8f;
    AnimalPose p;p.key={1,{0,0},1};p.form=AnimalForm::Full;
    constexpr float dt=1.f/60;
    auto tick=[&](){if(!pool.update(w,{&p,1},{&deer,1},1,dt,player))std::exit(2);};
    tick();
    auto id=pool.handle(p.key);
    check(id!=kInvalidBody && w.getBodyMotionType(id)==JoltMotionType::Kinematic,"C1.1 kinematic");
    JoltCharacterStep step;
    step.desired_velocity=Vec3(3,0,0);
    JoltCharacterState state;
    for(int i=0;i<120;++i){
        tick();w.update(dt);
        if(!w.stepCharacter(ch,dt,step,state))return 3;
        player.feet=state.feet;
    }
    std::printf("player x %.4f\n",state.feet.x);
    check(state.feet.x<-.64f && state.feet.x>-.8f,"C1.1 blocks");
    step.desired_velocity=Vec3(0);
    p.at.x=-2; // within the lag a capsule may have; farther it is placed anew (C1.4)
    float speed=0,body=0;
    for(int i=0;i<40;++i){
        tick();
        body=std::max(body,w.getBodyLinearVelocity(id).length());
        w.update(dt);
        if(!w.stepCharacter(ch,dt,step,state))return 4;
        speed=std::max(speed,(state.feet-player.feet).length()/dt);
        player.feet=state.feet;
    }
    std::printf("player %.5f animal %.5f\n",speed,body);
    check(body<=3.001f && speed<=3.001f && state.feet.x< -1,"C1.1 push");
    // C1.4: a fleeing animal outruns the push limit; its capsule must not stay behind.
    float lag=0;
    for(int i=0;i<300;++i){
        p.at.x-=12*dt;
        tick();w.update(dt);
        lag=std::max(lag,std::abs(w.getBodyPosition(id).x-p.at.x));
    }
    std::printf("fleeing lag %.3f\n",lag);
    check(lag<3.3f,"C1.4 capsule keeps up");
    p.at.x=0;
    for(int i=0;i<1000;++i){
        p.form=i%2?AnimalForm::Full:AnimalForm::Light;
        p.key.candidate=i+1;
        tick();
        RaycastHit hit;
        bool blocks=w.raycast({-2,.75f,0},{1,0,0},4,hit);
        if(blocks!=(i%2==1) || w.bodyCount()!=2 || (blocks && pool.handle(p.key)!=id)){
            std::printf("FAIL C1.2 pool %d\n",i);return 1;
        }
    }
    check(pool.pooled()==1,"C1.2 1000 changes");
    AnimalPose pair[]={p,p}; pair[1].key.candidate++;
    pool.update(w,pair,{&deer,1},1,dt,player);
    check(w.bodyCount()==2 && pool.handle(pair[1].key)==kInvalidBody,"C1.2 cap");
    pool.clear(w);
    check(w.bodyCount()==1,"C1.2 clear");
}
