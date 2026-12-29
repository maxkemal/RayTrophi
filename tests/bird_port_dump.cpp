#include "Animation/BirdBody.h"
#include "Animation/BodyCage.h"
#include "Animation/AnimationData.h"
#include "Animation/RigAnatomy.h"
#include "Animation/RigBodyMotion.h"
#include "Animation/RigMotionSolver.h"
#include "Animation/RigTemplates.h"
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using json = nlohmann::json;

static json dumpFrames(const std::vector<BirdBody::Frame>& frames) {
    json arr = json::array();
    for (const auto& f : frames) {
        json rm = json::array();
        for (int r = 0; r < 3; ++r)
            rm.push_back({f.R.m[r][0], f.R.m[r][1], f.R.m[r][2]});
        arr.push_back({{"R", rm}, {"o", {f.o.x, f.o.y, f.o.z}}});
    }
    return arr;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: bird_dump <crow|hawk> <out.json>\n";
        return 1;
    }
    const std::string species = argv[1];
    const std::string outPath = argv[2];

    std::ifstream rfs("RayTrophiStudio/assets/characters/rigs/" + species + ".json");
    std::ifstream bfs("RayTrophiStudio/assets/characters/bodies/" + species + ".json");
    json rigDoc = json::parse(rfs);
    json bodyDoc = json::parse(bfs);

    RigMotion::Rig rig;
    std::string err;
    if (!RigMotion::readRig(rigDoc, rig, err)) {
        std::cerr << "readRig failed: " << err << "\n";
        return 2;
    }

    BirdBody::Species spec;
    if (!BirdBody::parseSpecies(bodyDoc, spec, err)) {
        std::cerr << "parseSpecies failed: " << err << "\n";
        return 3;
    }

    std::vector<std::string> bNames;
    std::vector<int> bParents;
    BirdBody::names(spec, bNames, bParents);

    std::vector<RigBody::Part> parts;
    if (!RigBody::build(bodyDoc, rig, 2, parts, err)) {
        std::cerr << "RigBody::build failed: " << err << "\n";
        return 4;
    }

    json jParts = json::object();
    for (const auto& p : parts) {
        json jp = json::array(), juv = json::array(), jw = json::array();
        for (const auto& v : p.points) jp.push_back({v.x, v.y, v.z});
        for (const auto& uv : p.uvs) juv.push_back({uv.first, uv.second});
        for (const auto& row : p.weights) {
            json jr = json::array();
            for (const auto& [bi, bw] : row) jr.push_back({bi, bw});
            jw.push_back(jr);
        }
        jParts[p.name] = {{"p", jp}, {"uv", juv}, {"t", p.triangles}, {"w", jw}};
    }

    const auto st = BirdBody::standPose(spec);
    json jPoses = json::object();
    jPoses["stand"] = dumpFrames(BirdBody::worldFrames(spec, st));
    jPoses["fly_p1_0.00"] = dumpFrames(BirdBody::worldFrames(spec, BirdBody::flyPose(spec, 0.0, 1.0)));
    jPoses["fly_p1_0.35"] = dumpFrames(BirdBody::worldFrames(spec, BirdBody::flyPose(spec, 0.35, 1.0)));
    jPoses["fly_p1_0.70"] = dumpFrames(BirdBody::worldFrames(spec, BirdBody::flyPose(spec, 0.70, 1.0)));
    jPoses["fly_p0_0.00"] = dumpFrames(BirdBody::worldFrames(spec, BirdBody::flyPose(spec, 0.0, 0.0)));
    for (double u : {0.0, 0.25, 0.5, 0.75, 1.0}) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "settle_%.2f", u);
        jPoses[buf] = dumpFrames(BirdBody::worldFrames(spec, BirdBody::settlePose(spec, u, st)));
    }

    // Also test buildBodyMotionClip FK on "settle"
    float defH = 1.0f;
    for (const auto& info : RigAuthoring::rigTemplateCatalogue()) {
        if (info.id == species) defH = info.default_height;
    }
    RayTrophi::NodeHierarchy hierarchy;
    RigAuthoring::RigAnatomy anatomy;
    if (!RigAuthoring::buildRigTemplate(species, species, defH, hierarchy, anatomy, err)) {
        std::cerr << "buildRigTemplate failed: " << err << "\n";
        return 5;
    }
    RigAuthoring::BodyMotionSettings ms;
    ms.definition = species;
    ms.motion = "settle";
    ms.fps = 24.0;
    ms.cycles = 1;
    AnimationData clip;
    if (!RigAuthoring::buildBodyMotionClip(hierarchy, anatomy, ms, clip, err)) {
        std::cerr << "buildBodyMotionClip failed: " << err << "\n";
        return 6;
    }

    const int nClipFrames = static_cast<int>(clip.duration);
    json jClipFrames = json::array();
    json jTimes = json::array();
    for (int f = 0; f < nClipFrames; ++f) {
        jTimes.push_back(double(f) / ms.fps);
        json posArr = json::array(), rotArr = json::array();
        for (size_t i = 0; i < hierarchy.size(); ++i) {
            const auto& uName = hierarchy.nodes[i].uniqueName;
            const auto& pk = clip.positionKeys.at(uName)[static_cast<size_t>(f)].value;
            const auto& rk = clip.rotationKeys.at(uName)[static_cast<size_t>(f)].value;
            posArr.push_back({pk.x, pk.y, pk.z});
            rotArr.push_back({rk.x, rk.y, rk.z, rk.w});
        }
        jClipFrames.push_back({{"pos", posArr}, {"rot", rotArr}});
    }

    json out{
        {"names", bNames},
        {"parents", bParents},
        {"parts", jParts},
        {"poses", jPoses},
        {"clip_settle", {{"seconds", 0.8}, {"times", jTimes}, {"frames", jClipFrames}}},
    };
    std::ofstream ofs(outPath);
    ofs << out.dump();
    return 0;
}
