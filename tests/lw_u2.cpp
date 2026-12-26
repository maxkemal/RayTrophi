#include "UI/AnimalsUI.h"
#include "UI/WorldTimeUI.h"
#include "Api/RtApiWorldTime.h"
#include "Api/RtApiFauna.h"
#include "imgui.h"
#include <cstdio>
#include <cstdlib>
using Json=nlohmann::json;
using namespace Fauna::Population;
using namespace AppRuntime;
Json a={{"seed",123},{"enabled",false},{"density",1},{"light_m",120},{"full_m",30},{"max_light",10},{"max_full",5},
        {"population",false},{"tracks",0},{"sounds",false}};
Json c={{"hour",12},{"day_of_year",5},{"latitude",39},{"rate",1},{"drive_sun",false},{"sunrise",6},{"sunset",18}};
int reads,writes;
namespace rtapi {
Result faunaAnimalsGet(Json& o){o=a;++reads;return Result::success();}
Result faunaAnimalsSet(const Json& p,Json& o){a.update(p);o=a;++writes;return Result::success();}
Result faunaAnimalsStatus(Json& o){
    ++reads;
    o={{"population",{{"factor",1.25},{"regions",Json::array({
        {{"grass_kg",1001.0},{"count",12.0},{"water",true}}})}}}};
    return Result::success();
}
Result worldTimeGet(Json& o){o=c;++reads;return Result::success();}
Result worldTimeSet(const Json& p,Json& o){c.update(p);o=c;++writes;return Result::success();}
}
void check(bool ok, const char* name) {
    std::printf("%s %s\n",ok ? "PASS" : "FAIL",name);
    if (!ok) std::exit(1);
}

int main(){
    PopulationModel model;
    uint64_t seed=1;
    std::vector<SpeciesDef> species(1);
    std::vector<RegionInput> regions(1);
    auto draw=[&]{drawAnimalsUI(); drawWorldTimeUI();};
#ifndef REAL_UI
    draw();
    check(a["enabled"]==true && a["seed"]==124 && a["density"]==2 && a["light_m"]==121 &&
          a["full_m"]==31 && a["max_light"]==11 && a["max_full"]==6,"U2 animals");
    check(c["drive_sun"]==true && c["hour"]==13 && c["latitude"]==40 && c["rate"]==2 && c["day_of_year"]==6,"U2 calendar");
    SpeciesDef herb{};
    herb.source_id=1;
    std::vector<SpeciesDef> n1_species{herb};
    std::vector<RegionInput> n1_regions{{1,1,1001.0f,false}};
    model.reset(seed,n1_species,n1_regions);
    const float before=model.state(0,0).count;
    model.stepDays(1,n1_regions);
    check(model.regionCount()==1 && model.speciesCount()==1 &&
          model.state(0,0).count != before,"U2 N1 model smoke");
    check(ImGui::g_texts > 0,"U2 population status displayed");
    a["seed"]=501;draw();
    check(reads==5 && a["seed"]==502,"U2 reread");
#else
    for(float scale:{1.f,1.5f})for(float width:{240.f,640.f}){
        ImGui::CreateContext();
        auto& io=ImGui::GetIO();
        io.IniFilename=nullptr;
        io.ConfigFlags|=ImGuiConfigFlags_NavEnableKeyboard;
        io.DisplaySize={800,1400};
        ImGui::GetStyle().FontScaleMain=scale;
        unsigned char* pixels; int w,h;
        io.Fonts->GetTexDataAsRGBA32(&pixels,&w,&h);
        auto frame=[&](){
            ImGui::NewFrame();
            ImGui::SetNextWindowPos({0,0}); ImGui::SetNextWindowSize({width,1200});
            ImGui::Begin("test",nullptr,ImGuiWindowFlags_NoTitleBar);
            draw();
            if(ImGui::GetScrollMaxX()>0)std::exit(2);
            ImGui::End();ImGui::Render();
        };
        int before=writes;
        for(int i=0;i<10;++i)frame();
        check(writes==before,"U2 idle");
        io.AddMousePosEvent(15,15);io.AddMouseButtonEvent(0,true);frame();
        io.AddMouseButtonEvent(0,false);frame();
        check(writes==before+1,"U2 pointer");
        io.AddKeyEvent(ImGuiKey_DownArrow,true);frame();
        io.AddKeyEvent(ImGuiKey_DownArrow,false);frame();
        io.AddKeyEvent(ImGuiKey_UpArrow,true);frame();
        io.AddKeyEvent(ImGuiKey_UpArrow,false);frame();
        io.AddKeyEvent(ImGuiKey_Space,true);frame();
        io.AddKeyEvent(ImGuiKey_Space,false);frame();
        check(writes==before+2,"U2 keyboard");
        ImGui::DestroyContext();
    }
#endif
}
