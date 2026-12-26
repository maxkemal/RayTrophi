#include "Api/RtApiEcosystem.h"
#include "Api/RtIpcEcosystem.h"
#include "Vegetation/BiomeRules.h"
#include "imgui.h"
#include <cstdio>
#include <cstdlib>
using Json=nlohmann::json;
using namespace Vegetation::Biome;
using namespace LiveWorld;
struct UIContext {};
namespace AppRuntime {
void drawWorldEcosystemUI(int,const std::array<float,3>&,int&,Json&);
}
struct Group {
    int id=4;
    bool transient=false;
    struct {std::string id="stable";} scatter;
    struct {int target_count=1000; float density=2; std::string density_mask_attribute="hand";} brush_settings;
    std::vector<int> instances{42,57};
} g;
static int actions,alternate;
static Target last;
static EnvironmentSample env;
bool Vegetation::Biome::inspect(int group,Vec3,Target& t,EnvironmentSample& sample){
    if(group!=g.id) return false;
    t={g.id,g.brush_settings.target_count,g.scatter.id};
    sample=env;
    return true;
}
bool Vegetation::Biome::commit(const Target& t,int count){
    ++actions;
    last=t;
    alternate=count;
    return exchangeCount(g,last,alternate);
}
static Json ipc(std::string op,const Json& p){
    Json out;
    if(!dispatchEcosystemIpc("ecosystem."+op,p,[](auto fn){UIContext c;return fn(c);},out)) std::exit(3);
    return out;
}
void check(bool ok, const char* name) {
    std::printf("%s %s\n",ok ? "PASS" : "FAIL",name);
    if (!ok) std::exit(1);
}

#include "lw_e2.inl"
int main(){
    Json p={{"group_id",4},{"at",{1,2,3}},{"species","grass"}};
    env.temperature_k=Reading::of(291.15f);
    env.soil_moisture=Reading::of(.55f);
    env.slope_deg=Reading::of(36);
    env.ground_y=Reading::of(120);
    checkWhy(p);
    auto view=ipc("preview",p);
    check(view["proposed_count"]==200 && !actions && g.brush_settings.target_count==1000,"E1.1 preview");
    check(ipc("why",p)["reason"]=="slope","E1.2 weakest");
    for(int i=0;i<4;++i){
        auto s=env;
        s.slope_deg=Reading::of(0);
        Reading* fields[]={&s.temperature_k,&s.soil_moisture,&s.slope_deg,&s.ground_y};
        *fields[i]=Reading::of(5000);
        auto result=evaluate(profiles[0],s,1000);
        check(result.count==0 && std::string(result.reason)==channels[i],"E1.2 factor");
    }
    auto plants=g.instances;
    auto applied=ipc("apply",p);
    check(actions==1 && applied["applied"]==true && g.brush_settings.target_count==200,"E1.1 apply");
    check(plants==g.instances && g.brush_settings.density==2 &&
          g.brush_settings.density_mask_attribute=="hand","E1.3 protected");
    check(exchangeCount(g,last,alternate)&&g.brush_settings.target_count==1000&&actions==1,"E1.1 undo");
    g.scatter.id="replaced";
    check(!exchangeCount(g,last,alternate)&&g.brush_settings.target_count==1000,"E1.3 stale");
    g.scatter.id="stable";
    for(auto key:{"group_id","at","species","junk"}){
        auto bad=p;
        bad[key]=false;
        check(ipc("apply",bad).contains("__error") && actions==1,"E1.4 validation");
    }
    check(evaluate(profiles[1],env,1000).count!=evaluate(profiles[2],env,1000).count,"E1.2 species");
    check(evaluate(profiles[0],{},1000).missing==15,"E1.2 unknown");
    for(float scale:{1.f,1.5f})for(float width:{240.f,640.f}){
        ImGui::CreateContext();
        auto& io=ImGui::GetIO();
        io.IniFilename=nullptr;
        io.ConfigFlags|=ImGuiConfigFlags_NavEnableKeyboard;
        io.DisplaySize={800,1000};
        ImGui::GetStyle().FontScaleMain=scale;
        unsigned char* pixels; int w,h;
        io.Fonts->GetTexDataAsRGBA32(&pixels,&w,&h);
        int choice=2;
        Json shown;
        auto frame=[&](){
            ImGui::NewFrame();
            ImGui::SetNextWindowPos({0,0});
            ImGui::SetNextWindowSize({width,900});
            ImGui::Begin("test",nullptr,ImGuiWindowFlags_NoTitleBar);
            AppRuntime::drawWorldEcosystemUI(4,{1,2,3},choice,shown);
            if(ImGui::GetScrollMaxX()>0)std::exit(2);
            ImGui::End();
            ImGui::Render();
        };
        for(int i=0;i<10;++i)frame();
        io.AddMousePosEvent(15,15);
        io.AddMouseButtonEvent(0,true);frame();
        io.AddMouseButtonEvent(0,false);frame();
        check(choice==0 && shown==view,"E1.4 pointer panel IPC");
        io.AddKeyEvent(ImGuiKey_DownArrow,true);frame();
        io.AddKeyEvent(ImGuiKey_DownArrow,false);frame();
        io.AddKeyEvent(ImGuiKey_Space,true);frame();
        io.AddKeyEvent(ImGuiKey_Space,false);frame();
        check(choice==1 && shown["species"]=="oak","E1.4 keyboard");
        io.AddMousePosEvent(45,175);
        io.AddMouseButtonEvent(0,true);frame();
        io.AddMouseButtonEvent(0,false);frame();
        frame();
        check(shown.contains("animals") && shown.contains("insects") && shown["at"][0]<0,"E2 map click");
        Json query={{"at",shown["at"]},{"group_id",4},{"species","oak"}};
        check(shown==ipc("why",query),"E2 table IPC");
        ImGui::DestroyContext();
    }
    check(actions==1,"E1.4 no preview writes");
}
