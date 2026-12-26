#include "Fauna/CreatureModel.h"
#include "Fauna/AnimalWorld.h"
#include "Fauna/BirdWorld.h"
#include "Fauna/FishWorld.h"
#include "../RayTrophiStudio/source/src/Fauna/Render/CreatureInstances.h"
#include "Animation/CharacterSkinPalette.h"
#include "Import/GltfRigSource.h"
#include "cgltf.h"
#include <cassert>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>

using namespace Fauna;

void checkModel(const std::string& path, Clip first, const char* fallback) {
    BakeSettings settings;
    settings.strideM[1] = 1.5f;
    settings.strideM[2] = 3.f;
    CreatureModel model;
    std::string error;
    assert(!bakeCreature(path, settings, model, error) && !error.empty());
    settings.fallback.fill(fallback);
    const auto begin = std::chrono::steady_clock::now();
    if (!bakeCreature(path, settings, model, error)) {
        throw std::runtime_error(path + " " + error);
    }
    const auto elapsed = std::chrono::steady_clock::now() - begin;
    const auto count = model.surface.size();
    const auto& clip = model.clips[size_t(first)];
    assert(clip.frames == 30 && clip.seconds == 1.f);
    assert(model.clips[size_t(Clip::Swim)].resolved == first);
    assert(model.surface.front().color[0] > 0 && model.surface.front().color[0] < 1);
    assert(model.surface[1].uv[0] > model.surface.front().uv[0]);
    assert(model.detail[0].indices.size() > model.detail[1].indices.size());
    assert(model.detail[1].indices.size() > model.detail[2].indices.size());
    for (const auto& level : model.detail) {
        assert(!level.indices.empty() && level.indices.size() % 3 == 0);
        assert(level.slices.size() == 1 && level.slices[0].material == 0);
        assert(level.slices[0].count == level.indices.size());
        for (auto index : level.indices) assert(index < count);
    }
    rtimport::GltfRigSource src;
    assert(rtimport::readGltfRig(path, src, error));
    const auto& mesh = src.document->meshes[0].primitives[0];
    const auto* positions = cgltf_find_accessor(&mesh, cgltf_attribute_type_position, 0);
    float xyz[3];
    assert(cgltf_accessor_read_float(positions, 0, xyz, 3));
    const Vec3 bind(xyz[0], xyz[1], xyz[2]);
    const auto& rig = src.model;
    const auto& joint = src.names.at(src.document->skins[0].joints[1]);
    const auto* joints = cgltf_find_accessor(&mesh, cgltf_attribute_type_joints, 0);
    const auto* weights = cgltf_find_accessor(&mesh, cgltf_attribute_type_weights, 0);
    const auto* skin = &src.document->skins[0];
    float worst = 0;
    for (unsigned i = 0; i < clip.frames; ++i) {
        std::unordered_map<std::string, Matrix4x4> globals;
        RayTrophi::computeAnimatedGlobalTransforms(rig.hierarchy, {{joint, rig.animations.front()}},
                                                  i / 30.f, globals);
        std::vector<Matrix4x4> palette;
        assert(Animation::publishCharacterSkinPalette(*rig.bones, rig.importName, globals, palette));
        for (size_t j = 0; j < count; ++j) {
            cgltf_uint ids[4];
            float w[4];
            assert(cgltf_accessor_read_uint(joints, j, ids, 4));
            assert(cgltf_accessor_read_float(weights, j, w, 4));
            assert(cgltf_accessor_read_float(positions, j, xyz, 3));
            Vec3 ref(0.f);
            for (unsigned k = 0; k < 4; ++k) {
                if (w[k] == 0) continue;
                const auto& bone = src.names.at(skin->joints[ids[k]]);
                const auto id = rig.bones->boneNameToIndex.at(bone);
                ref += palette.at(id).transform_point(Vec3(xyz[0], xyz[1], xyz[2])) * w[k];
            }
            const auto& v = model.poses.at((clip.firstFrame + i) * count + j);
            Vec3 got(v.position[0], v.position[1], v.position[2]);
            worst = (std::max)(worst, (ref - got).length());
            assert(std::abs(v.normal[1] - 1.f) < 1e-5f);
            if (i == 15 && j == 0) assert(std::abs(got.y - bind.y - 0.2f) < 1e-5f);
        }
    }
    assert(worst <= 0.002f);
    if (count == 5000) assert(model.poses.size() == 5000 * 6 * 30);
    std::cout << count << " vertices, bytes=" << model.payloadBytes()
              << " bake_ms=" << std::chrono::duration<double, std::milli>(elapsed).count()
              << " worst_mm=" << worst * 1000 << " triangles";
    for (const auto& d : model.detail) std::cout << " " << d.indices.size() / 3;
    std::cout << std::endl;
}

void poseTest() {
    using Render::CreatureKind;
    CreatureModel model;
    for (uint32_t i = 0; i < clipCount; ++i) {
        model.clips[i] = {i * 30, 30, 1.f, i == 1 ? 2.f : 4.f, Clip(i)};
    }
    PoseCursor c;
    PoseSelection p;
    CreatureMotion m;
    m.kind = CreatureKind::Animal;
    m.animal = AnimalAct::Walk;
    m.speedMps = 1;
    m.initialPhase = 0.99f;
    m.dt = 0.1f;
    assert(selectPose(model, m, c, p));
    assert(p.to.first == 59 && p.to.second == 30 && std::abs(p.to.mix - 0.7f) < 1e-4f);
    m.travelledM = 0.5f;
    assert(selectPose(model, m, c, p) && std::abs(c.phase - 0.24f) < 1e-5f);
    m.travelledM = 0;
    m.animal = AnimalAct::Flee;
    m.dt = 0.15f;
    assert(selectPose(model, m, c, p));
    assert(p.from.first == 37 && p.to.first == 67 && std::abs(p.blend - 0.5f) < 1e-5f);
    m.animal = AnimalAct::Walk;
    m.dt = 0;
    assert(selectPose(model, m, c, p));
    assert(p.from.first == 67 && p.to.first == 37 && std::abs(p.blend - 0.5f) < 1e-5f);
    m.dt = 0.15f;
    assert(selectPose(model, m, c, p) && p.blend == 1);
    m.travelledM = 20.f;
    assert(selectPose(model, m, c, p) && std::abs(c.phase - 0.24f) < 1e-5f);
    m.dt = -1;
    assert(!selectPose(model, m, c, p));
    m = {};
    m.kind = CreatureKind::Bird;
    m.bird = BirdState::Glide;
    c = {};
    assert(selectPose(model, m, c, p) && c.to == Clip::Glide);
    m.kind = CreatureKind::Fish;
    m.fish = FishState::School;
    c = {};
    assert(selectPose(model, m, c, p) && c.to == Clip::Swim);

    std::vector<PoseCursor> states(3000);
    std::vector<PoseSelection> poses(3000);
    std::vector<CreatureMotion> motions(3000);
    for (size_t i = 0; i < motions.size(); ++i) {
        auto& input = motions[i];
        input.kind = CreatureKind(i % 3);
        input.speedMps = 1;
        input.initialPhase = float(i) / 3000.f;
        input.dt = 1.f / 60.f;
        input.travelledM = input.dt;
    }
    std::vector<double> times;
    for (int pass = 0; pass < 320; ++pass) {
        for (auto& input : motions) {
            input.animal = pass % 40 < 20 ? AnimalAct::Walk : AnimalAct::Flee;
            input.bird = pass % 40 < 20 ? BirdState::Glide : BirdState::FlockFlight;
            input.fish = pass % 40 < 20 ? FishState::School : FishState::Rest;
        }
        const auto start = std::chrono::steady_clock::now();
        for (size_t i = 0; i < states.size(); ++i) {
            assert(selectPose(model, motions[i], states[i], poses[i]));
        }
        const auto elapsed = std::chrono::steady_clock::now() - start;
        if (pass >= 20) times.push_back(std::chrono::duration<double, std::milli>(elapsed).count());
    }
    std::sort(times.begin(), times.end());
    std::cout << "3000 poses ms median=" << times[150] << " p95=" << times[285]
              << " max=" << times.back() << std::endl;
    assert(times[285] < 0.3);
}

int main(int argc, char** argv) {
    poseTest();
    assert(argc == 2);
    std::string dir = std::string(argv[1]) + "/";
    checkModel(dir + "quadruped.gltf", Clip::Idle, "idle");
    checkModel(dir + "winged.gltf", Clip::Fly, "fly");
    checkModel(dir + "large.gltf", Clip::Idle, "idle");
    CreatureModel old;
    old.surface.resize(1);
    std::string error;
    BakeSettings settings;
    settings.fallback.fill("idle");
    settings.strideM[1] = 1.f;
    for (auto bad : {"byteOffset.gltf", "byteLength.gltf", "unbound.gltf"}) {
        assert(!bakeCreature(dir + bad, settings, old, error));
        assert(old.surface.size() == 1 && !error.empty());
    }
    for (auto bad : {"{", "{}", "glTF", R"({"asset":{"version":"2.0"},"skins":[{}]})"}) {
        std::ofstream(dir + "broken.gltf") << bad;
        assert(!bakeCreature(dir + "broken.gltf", {}, old, error));
        assert(old.surface.size() == 1 && !error.empty());
    }
}
