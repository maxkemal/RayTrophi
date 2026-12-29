#include "Animation/PoseLibrary.h"
#include <cassert>
#include <fstream>
#include <limits>

int main(int argc, char** argv) {
    using namespace PoseLibrary;
    using Json = nlohmann::json;
    assert(argc == 2);
    const std::string dir = std::string(argv[1]) + "/RayTrophiStudio/assets/characters/";
    Json horse = Json::parse(std::ifstream(dir + "rigs/horse.json"));
    Rotations target;
    std::map<std::string, Vec3> rest;
    for (const auto& row : horse.at("joints")) {
        std::string name = row[0];
        target[name] = Quaternion();
        const auto& v = row[2];
        rest[name] = Vec3(v[0], v[1], v[2]);
        if (name.find("left_") == 0) {
            target["right_" + name.substr(5)] = Quaternion();
        }
    }
    Report report;
    for (std::string name : {"stand", "trot", "sniff", "alert", "sit", "lie"}) {
        Pose pose;
        auto doc = Json::parse(std::ifstream(dir + "poses/quadruped/" + name + ".json"));
        assert(read(doc, pose) && pose.name == name);
        assert(write(pose, doc) && read(doc, pose));
        doc["version"] = 2;
        assert(!read(doc, pose));
        assert(apply(pose, {}, target, report, &horse));
        for (auto& item : target) {
            auto q = item.second;
            assert(std::abs(q.w*q.w + q.x*q.x + q.y*q.y + q.z*q.z - 1) < 1e-5f);
        }
        auto check = [&](std::string limb, std::string p, std::string j, std::string c,
                         std::string rule, float sign) {
            std::string l = "left_" + limb;
            Vec3 a = rest.at(l + p) - rest.at(l + j);
            Vec3 child = rest.at(l + c) - rest.at(l + j);
            for (std::string side : {"left_", "right_"}) {
                if (side == "right_") {
                    child.x = -child.x;
                }
                assert(pose.roles.count(side + limb + j));
                Vec3 b = target.at(side + limb + j).rotate(child);
                float angle = sign * std::atan2(a.z*b.y - a.y*b.z, a.z*b.z + a.y*b.y)
                    * 57.29578f;
                if (angle < 0) {
                    angle += 360;
                }
                const auto& range = horse["limits_deg"].at(limb + rule);
                assert(angle >= range[0].get<float>() - 0.001f);
                assert(angle <= range[1].get<float>() + 0.001f);
            }
        };
        check("front.", "scapula", "upper", "lower", "shoulder", 1);
        check("front.", "upper", "lower", "wrist", "elbow", -1);
        check("front.", "lower", "wrist", "toe", "wrist", 1);
        check("hind.", "upper", "lower", "wrist", "stifle", 1);
        check("hind.", "lower", "wrist", "toe", "hock", -1);
    }
    Pose p;
    p.roles["left_ear"] = Quaternion(0, 0, 1, 0);
    p.roles["extra"] = Quaternion();
    target["right_ear"] = Quaternion();
    assert(apply(p, {{"right_ear"}, 0.5f, true}, target, report));
    assert(std::abs(target["right_ear"].y + 0.707107f) < 1e-5f && report.missing.empty());
    assert(apply(p, {{}, 0, true}, target, report));
    assert(report.missing.size() == 1 && report.missing.front() == "extra");
    assert(!apply(p, {{}, 1.5f, false}, target, report));

    Pose rooted = p;
    rooted.name = "rooted";
    rooted.root_height_delta_m = -0.4f;
    rooted.reference_hip_height_m = 0.8f;
    assert(apply(rooted, {}, target, report, &horse));
    assert(std::abs(report.root_height_delta_m + 0.68f) < 1e-4f);

    assert(apply(rooted, {{}, .5f, false}, target, report, &horse));
    assert(std::abs(report.root_height_delta_m + .34f) < 1e-4f);
    Json doc;
    Pose nan = rooted;
    nan.root_height_delta_m = std::numeric_limits<float>::quiet_NaN();
    assert(!apply(nan, {}, target, report, &horse));
    nan = rooted;
    nan.reference_hip_height_m = std::numeric_limits<float>::quiet_NaN();
    assert(!write(nan, doc));
}
