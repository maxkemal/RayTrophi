#include "Fauna/LightAttractors.h"
#include "Light.h"
#include <cstdio>
#include <cstdlib>
#include <new>

static size_t allocations;
void* operator new(size_t n) {
    ++allocations;
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }

struct Lamp final : Light {
    LightType kind = LightType::Point;
    LightType type() const override { return kind; }
    Vec3 random_point() const override { return {}; }
    Vec3 getDirection(const Vec3&) const override { return {}; }
    float pdf(const Vec3&,const Vec3&) const override { return 0; }
};
void check(bool ok, const char* name) {
    std::printf("%s %s\n",ok ? "PASS" : "FAIL",name);
    if (!ok) std::exit(1);
}
int main() {
    using namespace Fauna;
    LightAttractors pub;
    std::vector<std::shared_ptr<Light>> lights;
    check(!pub.update(lights) && pub.points().empty() &&
          pub.known_attractors == kindBit(AttractorKind::Light),"L1.2 known empty");
    auto sun = std::make_shared<Lamp>();
    sun->kind = LightType::Directional;
    lights = {sun,nullptr};
    pub.update(lights);
    check(pub.points().empty(),"L1.2 sun");
    auto a = std::make_shared<Lamp>(), b = std::make_shared<Lamp>();
    a->position = b->position = Vec3(1,2,3);
    b->kind = LightType::Spot;
    lights = {a,b,sun};
    check(pub.update(lights) && pub.points().size() == 2 && pub.points()[0].active &&
          pub.points()[0].kind == AttractorKind::Light,"L1.1 active");
    auto ka = pub.points()[0].key, kb = pub.points()[1].key;
    a->nodeName = "renamed";
    std::swap(lights[0],lights[1]);
    check(!pub.update(lights) && ka != kb && pub.points()[0].key == ka,"L1.3 rename reorder");
    const auto* data = pub.points().data();
    auto n = allocations, rev = pub.revision();
    bool idle = true;
    for (int i = 0; i < 10000; ++i) idle &= !pub.update(lights);
    check(idle && rev == pub.revision() && data == pub.points().data() &&
          n == allocations,"L1.1 idle zero allocations");
    a->visible = false;
    check(pub.update(lights) && !pub.points()[0].active && pub.revision() == ++rev,"L1.1 off");
    a->visible = true;
    check(pub.update(lights) && pub.points()[0].active && pub.revision() == ++rev,"L1.1 on");
    a->intensity = 0;
    check(pub.update(lights) && !pub.points()[0].active && pub.revision() == ++rev,"L1.1 zero");
    a->position.x = 60;
    a->intensity = 8;
    check(pub.update(lights) && pub.points()[0].key == ka && pub.points()[0].active,"L1.3 move");
    rev = pub.revision();
    lights = {b};
    check(pub.update(lights) && pub.revision() == rev+1 && pub.removed().size() == 1 &&
          !pub.removed()[0].active && pub.removed()[0].key == ka &&
          pub.points().size() == 1 && pub.points()[0].key == kb,"L1.1 deleted");
    lights.push_back(a);
    check(pub.update(lights) && pub.points()[1].key == ka,"L1.3 undo");
    lights.clear();
    a.reset(); b.reset();
    check(pub.update(lights) && pub.points().empty() && pub.removed().size() == 2 &&
          !pub.update(lights),"L1.2 cleared");
}
