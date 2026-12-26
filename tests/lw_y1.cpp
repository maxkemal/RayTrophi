#define main w6_main
#include "lw_w6.cpp"
#undef main
struct Plants {
    std::string name="grass";
    bool transient=false;
    struct { uint64_t source() const {return 1;} } scatter;
    struct Item {Vec3 position,rotation;};
    std::vector<Item> instances{{{4.1f,0,0},{1,0,2}}};
    int dirty=0;
    void markTransformsDirty(){++dirty;}
};
int main(){
    using namespace AppRuntime;
    ScatterContacts c;
    auto& b=c.batches.emplace_back();
    b.name="grass";
    b.sourceId=1;
    b.groups.push_back({"grass"});
    b.addZone({{4.1f,.1f,0},{4.1f,.8f,0},.05f,0,0},.01f);
    std::vector<Plants> g(1);
    std::vector<Fauna::AnimalSpeciesInfo> species(1);
    std::vector<Fauna::AnimalPose> poses(21);
    for(int i=0;i<20;++i){
        poses[i].form=Fauna::AnimalForm::Light;
        poses[i].at={float(23-i),0,0};
    }
    poses[19].at.x=3.9f;
    AnimalScatter a;
    a.select({},poses);
    check(a.count==16 && a.nearest[0].pose==&poses[19] && a.nearest[15].pose==&poses[4],"Y1 nearest");
    int enter=0,leave=0;
    auto notify=[&](auto&,bool inside){inside?++enter:++leave;};
    Vec3 feet{4.1f,0,0}, up{0,1,0};
    c.update(feet,up,1,.01f,notify);
    c.updateAnimals({},poses,species,g);
    auto& rot=g[0].instances[0].rotation;
    check(rot.z==-18 && rot.x==1 && g[0].dirty==1,"Y1 bend");
    c.updateAnimals({},poses,species,g);
    check(rot.z==-18,"Y1 stable");
    c.update(feet,up,1,.01f,notify);
    check(enter==1 && !leave && b.groups[0].inside,"Y1 player");
    c.updateAnimals({},{},{},g);
    check(rot.z==2 && !c.bent,"Y1 restore");
    int dirty=g[0].dirty;
    c.updateAnimals({},{},{},g);
    check(g[0].dirty==dirty,"Y1 idle");
    for(int i=0;i<16;++i) poses[i].at={0,0,0};
    c.updateAnimals({},poses,species,g);
    check(rot.z==2,"Y1 cap");
    c.update({},up,1,.01f,notify);
    check(leave==1,"Y1 exit");
}
