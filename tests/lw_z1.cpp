#include "LiveWorld/Calendar.h"
#include "LiveWorld/LedgerIO.h"
#include "Api/RtIpcWorldTime.h"
#include "scene_data.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
using namespace LiveWorld;
using Json=nlohmann::json;
struct UIContext {};
struct Sky {
    Vec3 sun_direction{0,1,0};
    int writes=0;
    const Sky& getNishitaParams() const {return *this;}
    void setSunDirection(Vec3 v){sun_direction=v;++writes;}
};
Json call(std::string method,Json p=Json::object()){
    Json out;
    if(!dispatchWorldTimeIpc("world.time."+method,p,[](auto fn){UIContext c;return fn(c);},out))std::exit(2);
    return out;
}
void check(bool ok, const char* name) {
    std::printf("%s %s\n",ok ? "PASS" : "FAIL",name);
    if (!ok) std::exit(1);
}

int main(){
    SceneData scene;
    Sky sky;
    tickWorld(scene,0);
    syncCalendar(.25,&sky);
    check(!sky.writes && call("get")["hour"]==6,"Z1.1 sky");
    struct Date {int day,rise,set;};
    // 39 N, longitude zero, UTC minutes, non-leap year.
    for(auto d:{Date{80,363,1092},Date{172,274,1169},Date{266,348,1076},Date{355,435,1001}}){
        auto v=solarDay(d.day,12,39);
        std::printf("day %d %.2f %.2f min\n",d.day,*v.sunrise*60,*v.sunset*60);
        check(std::abs(*v.sunrise*60-d.rise)<=5 && std::abs(*v.sunset*60-d.set)<=5,"Z1.2 events");
    }
    check(!solarDay(172,12,90).sunset,"Z1.2 polar");
    auto p=call("set",{{"drive_sun",true},{"day_of_year",172},{"hour",8},{"rate",60}});
    check(p["drive_sun"]==true && p["day_of_year"]==172,"Z1.3 IPC");
    tickWorld(scene,0);
    check(worldState().clock.jumped,"Z1.3 jump");
    check(syncCalendar(.25,&sky) && sky.sun_direction.x>0 && sky.sun_direction.y>0 &&
          !syncCalendar(.25,&sky) && sky.writes==1,"Z1.1 drive");
    tickWorld(scene,60);
    check(!worldState().clock.jumped && std::abs(calendarView().hour-9)<1e-6,"Z1.3 once and rate");
    Json saved;
    saveCalendar(saved);
    encodeLedger(saved);
    auto prior=call("get");
    check(call("set",{{"rate",2},{"day_of_year",366}}).contains("__error") &&
          call("get")==prior && call("get",{{"extra",1}}).contains("__error"),"Z1.3 atomic");
    call("set",{{"drive_sun",false}});
    syncCalendar(19.74 / 24, &sky);
    check(std::abs(calendarView().hour - 9) < 1e-5, "Z1 release keeps authored hour");
    sky.sun_direction = Vec3(-1, 0, 0);
    syncCalendar(.75,&sky);
    check(sky.writes==1 && call("get")["hour"]==18,"Z1.1 release");
    std::string error;
    auto root=Json::parse(saved.dump());
    check(decodeLedger(root,error)&&loadCalendar(root,error)&&call("get")==prior,"Z1.3 project");
    call("set", {{"drive_sun", true}, {"hour", 23}});
    syncCalendar(.75, &sky);
    call("set", {{"drive_sun", false}});
    syncCalendar(19.74 / 24, &sky);
    syncCalendar(19.74 / 24, &sky);
    check(std::abs(calendarView().hour - 23) < 1e-5, "Z1 23:00 does not become 19:44");
    check(loadCalendar(Json::object(),error)&&!calendarView().drive,"Z1.3 legacy");
    call("set",{{"drive_sun",true},{"day_of_year",80},{"hour",12},{"rate",1}});
    syncCalendar(.5,&sky);
    const int before=sky.writes;
    for(int frame=1;frame<=600;++frame){
        tickWorld(scene,1./60.);
        syncCalendar(.5,&sky);
        if(frame==60) check(sky.writes==before,"Z1 quiet first second");
    }
    std::printf("60 Hz, 10 s: %d sun writes\n",sky.writes-before);
    check(sky.writes>before && sky.writes<=before+3,"Z1 bounded sun updates");
}
