// Compile as in scripts/vegetation/run_wood_test.ps1 with this test as main.
#include "Vegetation/PttFoliage.h"
#include "Vegetation/PttGrowShared.h"
#include <iostream>
#include <map>
#include <stdexcept>
using namespace Vegetation;
using namespace Vegetation::Ptt;

double angle(Vec3 a, Vec3 b) {
    return std::acos(std::clamp(a.normalize().dot(b.normalize()), -1., 1.))*180/kPi;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        return 2;
    }
    RecipeInput in{{"species", std::string(argv[1])}, {"seed", std::stod(argv[2])}};
    for (int i = 3; i + 1 < argc; i += 2) {
        in.emplace_back(argv[i], std::stod(argv[i+1]));
    }
    Recipe r;
    std::string error;
    GrowthTopology t;
    LeafMesh leaf;
    if (!makeRecipe(in, r, error) || !growTree(r, t) || !meshLeaves(r, t, leaf)) {
        std::cerr << error;
        return 1;
    }
    std::cout << "parameters " << r.height << " " << r.start << " " << r.spread
              << " " << r.leafSize << " " << r.branches << " " << r.bend << "\n";
    std::vector<double> lengths;
    double first = 1e9, bend = 0;
    for (const auto& limb : t.limbs) {
        auto p = t.points.data() + limb.firstPoint;
        double len = 0;
        for (int i = 1; i <= limb.segments; ++i) {
            auto delta = Vec3(p[i]).sub(p[i-1]);
            len += delta.length();
            if (limb.kind == LimbKind::Trunk && i > 1) {
                bend += angle(delta, Vec3(p[i-1]).sub(p[i-2]));
            }
        }
        lengths.push_back(len);
        if (limb.parent < 0 || limb.kind == LimbKind::Root) {
            continue;
        }
        const auto& parent = t.limbs[limb.parent];
        auto q = t.points.data() + parent.firstPoint;
        auto a = std::clamp(int(limb.attach*parent.segments), 0, parent.segments-1);
        auto tip = [&](const GrowthLimb& l) {
            return l.tip >= 0 ? l.tip : (l.level ? r.tipRadius : .027);
        };
        double radius = taperRadius(parent.radius, limb.attach, parent.level, tip(parent));
        double base = taperRadius(limb.radius, 0, limb.level, tip(limb));
        double end = taperRadius(limb.radius, 1, limb.level, tip(limb));
        if (limb.level == 1) {
            first = std::min(first, p->y);
        }
        std::cout << "branch " << limb.level << " "
                  << angle(Vec3(p[1]).sub(p[0]), Vec3(q[a+1]).sub(q[a])) << " "
                  << len/lengths.at(limb.parent) << " " << base/radius << " " << end/base << "\n";
    }
    auto point = [&](size_t i) {
        return Vec3(leaf.position[i*3], leaf.position[i*3+1], leaf.position[i*3+2]);
    };
    double lo[3]{1e9,1e9,1e9}, hi[3]{-1e9,-1e9,-1e9};
    for (size_t i = 0; i < leaf.position.size(); ++i) {
        lo[i%3] = std::min(lo[i%3], double(leaf.position[i]));
        hi[i%3] = std::max(hi[i%3], double(leaf.position[i]));
    }
    std::cout << "tree " << first << " " << bend/lengths[0] << " "
              << (hi[1]-lo[1])/std::max(hi[0]-lo[0], hi[2]-lo[2]) << " "
              << double(leaf.leaves)/t.shoots.size() << " " << hi[1] << "\n";
    for (size_t k = 0; k < leaf.leaves; k += std::max<size_t>(1, leaf.leaves/500)) {
        size_t i = k*kBladeVertices;
        auto axis = point(i+4).sub(point(i+1));
        auto normal = point(i+2).sub(point(i)).cross(axis);
        double tilt = angle(normal, Vec3(0, 1, 0));
        std::cout << "blade " << axis.length() << " " << std::min(tilt, 180-tilt) << "\n";
    }
}
