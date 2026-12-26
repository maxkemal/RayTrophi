#include "Fauna/Render/CreatureModelBake.h"
#include "Fauna/Render/InsectDetail.h"
#include "Fauna/Render/BirdDetail.h"
#include "Fauna/Render/CreatureBakeCache.h"
#include "Fauna/Render/CreatureResidency.h"
#include "Fauna/Render/CreatureModelStatus.h"
#include "Fauna/Render/CreatureModelGpu.h"
#include "Fauna/Render/CreatureModelBinding.h"
#include "Fauna/Models/CreatureTexture.h"
#include "Fauna/ModelSpec.h"
#include "LiveWorld/WorldState.h"
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <cassert>
#include <bit>
#include <chrono>
#include <iostream>
#include <fstream>
#include <thread>

namespace LiveWorld {
WorldState& worldState() {
    static WorldState state;
    return state;
}
}

using namespace Fauna;
using namespace Fauna::Render;

ModelStatus waitFor(const std::shared_ptr<ModelSpec>& spec) {
    const auto start = std::chrono::steady_clock::now();
    auto s = modelStatus(CreatureKind::Animal, spec);
    assert(s.state == "baking");
    while (s.state == "baking") {
        assert(std::chrono::steady_clock::now() - start < std::chrono::seconds(10));
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        s = modelStatus(CreatureKind::Animal, spec);
    }
    return s;
}

void checkMembrane(const ModelBake& level, bool expected) {
    const auto& atlas = level.model.textureWords;
    size_t opaque = 0, clear = 0;
    uint32_t map = 0;
    for (auto slot : level.model.materialOffsets) {
        if (slot && (atlas.at(slot) & 0x80000000u)) {
            map = atlas.at(slot) & 0x7fffffffu;
            ++clear;
        } else {
            ++opaque;
        }
    }
    assert(opaque && (clear != 0) == expected);
    if (!expected) return;
    const auto pixels = atlas.at(map) * atlas.at(map + 1);
    const auto start = atlas.at(map + 5);
    unsigned thin = 0, veins = 0;
    for (unsigned j = 0; j < pixels; ++j) {
        const auto alpha = atlas.at(start + j) >> 24;
        thin += alpha > 0 && alpha < 128;
        veins += alpha >= 250;
    }
    std::cout << "alpha " << thin << " thin, " << veins << " opaque" << std::endl;
    assert(thin && veins);
}

void dumpRaster(const ModelBake& asset, const std::filesystem::path& path) {
    std::vector<uint32_t> data(asset.byteSize() / 4);
    asset.pack(data.data());
    std::ofstream file(path, std::ios::binary);
    const uint64_t offset = asset.offset(2);
    file.write(reinterpret_cast<const char*>(&offset), sizeof(offset));
    file.write(reinterpret_cast<const char*>(data.data()), asset.byteSize());
    assert(file);
}

void checkBird(const std::filesystem::path& out) {
    ModelSpec spec;
    spec.path = "RayTrophiStudio/assets/fauna/models/sparrow.glb";
    spec.lods = {"sparrow_lod1.glb", "sparrow_lod2.glb"};
    spec.present = true;
    const auto asset = bakeModelAsset(spec, CreatureKind::Bird);
    if (!asset.error.empty()) throw std::runtime_error(asset.error);
    const auto& w = asset.poseWords;
    assert(asset.skeletal && w.at(0) == 56 && asset.levels.size() == 2);
    size_t bytes = w.size() * 4;
    for (const auto& child : asset.levels) bytes += child.poseWords.size() * 4;
    std::cout << "sparrow bytes=" << bytes << " L0=" << w.size() * 4
              << " frames=" << w[1] << " joints=" << w[0] << std::endl;
    dumpRaster(asset, out / "sparrow.bin");
    BakeSettings settings;
    settings.fps = 24;
    settings.authoredLod = true;
    settings.fallback.fill("fly");
    settings.strideM.fill(1);
    CreatureModel exact;
    std::string error;
    assert(bakeCreature(spec.path, settings, exact, error));
    const size_t count = exact.surface.size();
    std::ofstream reference(out / "sparrow.ref", std::ios::binary);
    for (size_t frame : {0u, 32u, 96u, 153u, 201u, 270u, 303u, 330u}) {
        for (auto v : exact.detail[0].indices) {
            reference.write(reinterpret_cast<const char*>(exact.poses.at(frame * count + v).position),
                            3 * sizeof(float));
        }
    }
    assert(reference);
    assert(asset.maxFur > .0015f);
    const auto& eye = asset.model.detail[0].slices.at(1);
    for (uint32_t j = 0; j < eye.count; ++j) {
        assert(asset.model.furMetres[asset.model.detail[0].indices.at(eye.first + j)] == 0);
    }
    for (auto action : {BirdAction::Alert, BirdAction::Rest, BirdAction::Escape}) {
        CreatureMotion motion;
        motion.kind = CreatureKind::Bird;
        motion.bird = BirdState::GroundFeed;
        motion.birdAction = action;
        motion.strideM = .105f;
        motion.travelledM = .0525f;
        PoseCursor cursor;
        PoseSelection pose;
        assert(selectPose(asset.model, motion, cursor, pose));
        if (action == BirdAction::Escape) assert(cursor.to == Clip::Run && cursor.phase == .5f);
        if (action == BirdAction::Alert) assert(cursor.to == Clip::Alert);
        if (action == BirdAction::Rest) assert(cursor.to == Clip::Rest);
    }
    CreatureMotion walk;
    walk.kind = CreatureKind::Bird;
    walk.bird = BirdState::GroundFeed;
    walk.speedMps = .2f;
    walk.strideM = .062f;
    walk.travelledM = .031f;
    PoseCursor cursor;
    PoseSelection pose;
    assert(selectPose(asset.model, walk, cursor, pose) && cursor.to == Clip::Walk && cursor.phase == .5f);
    walk.bird = BirdState::Takeoff;
    walk.wingCycles = 3.25f;
    walk.dt = .15f;
    assert(selectPose(asset.model, walk, cursor, pose) && cursor.to == Clip::Fly &&
           cursor.phase == .25f && pose.blend > 0 && pose.blend < 1);
    assert(exact.poses.size() == count * w[1]);
    const auto f = [&](size_t i) { return std::bit_cast<float>(w.at(i)); };
    float peak = 0;
    for (size_t i = 0; i < exact.poses.size(); ++i) {
        const size_t v = 2 + 12 * (i % count);
        float pos[3]{};
        for (unsigned j = 0; j < 4; ++j) {
            const auto joint = (w[v + 6 + j / 2] >> (16 * (j % 2))) & 65535u;
            const auto weight = f(v + 8 + j);
            if (weight == 0) continue;
            const auto row = 2 + 12 * (count + i / count * w[0] + joint);
            for (unsigned k = 0; k < 3; ++k) {
                const auto q = row + 4 * k;
                pos[k] += weight * (f(q) * f(v) + f(q+1) * f(v+1) + f(q+2) * f(v+2) + f(q+3));
            }
        }
        float square = 0;
        for (unsigned k = 0; k < 3; ++k) {
            float delta = pos[k] - exact.poses[i].position[k];
            square += delta * delta;
        }
        assert(std::isfinite(square));
        peak = (std::max)(peak, std::sqrt(square));
    }
    std::cout << "checked=" << exact.poses.size() << " peak_mm=" << peak * 1000 << std::endl;
    assert(peak <= .00005f && bytes <= 3000000);
}

int main(int argc, char** argv) {
    assert(argc == 2);
    checkBird(argv[1]);
    {
        BirdDetail detail;
        std::vector<BirdPose> flock(300);
        BirdSpeciesInfo species;
        species.modelSpec = std::make_shared<ModelSpec>();
        species.look.wingspan_m = .25f;
        for (unsigned j = 0; j < flock.size(); ++j) {
            flock[j].key.candidate = j;
            flock[j].at = Vec3(0, 0, j < 5 ? 1.f : j == 5 ? 5.f : j == 6 ? 25.f : 20.f);
        }
        auto select = [&] {
            detail.select(flock, {&species, 1}, Vec3(0.f), 400.f, [](Vec3, float) { return true; });
        };
        select();
        const auto& lod = detail.levels;
        assert(std::count(lod.begin(), lod.end(), 0u) == 4);
        assert(lod[5] == 1 && lod[6] == 3 && lod[7] == 2);
        flock[5].at.z = 5.5f;
        flock[6].at.z = 19.f;
        flock[7].at.z = 22.f;
        std::swap(flock[5], flock[6]);
        select();
        assert(lod[5] == 3 && lod[6] == 1 && lod[7] == 2);
    }
    InsectDetail detail;
    for (unsigned n = 0; n < 500; ++n) {
        detail.add(n, n, n < 5 ? 90.f : n == 5 ? 20.f : n == 6 ? 4.f : 5.f);
    }
    detail.add(500, 500, 1.5f);
    detail.finish();
    assert(detail.visible.size() == 500 && detail.visible[3].level == 0);
    assert(detail.visible[4].level == 1 && detail.visible[5].level == 1);
    assert(detail.visible[6].level == 2 && detail.visible.back().level == 3);
    detail.visible.clear();
    detail.add(500, 500, 1.6f);
    detail.add(0, 0, 80);
    detail.add(5, 5, 18);
    detail.add(7, 7, 4.5f);
    detail.add(6, 6, 5.5f);
    detail.finish();
    assert(detail.previous.at(500) == InsectDetail::hidden);
    assert(detail.previous.at(0) == 0 && detail.previous.at(5) == 1);
    assert(detail.previous.at(7) == 2 && detail.previous.at(6) == 3);
    Residency resident;
    const auto startTime = Residency::Clock::now();
    resident.touch(startTime);
    assert(!resident.expired(startTime + std::chrono::seconds(59), false));
    const auto expiry = startTime + std::chrono::seconds(60);
    assert(resident.expired(expiry, false));
    const auto submitted = resident.generation;
    assert(!resident.canRelease(submitted, false));
    resident.rayReader = true;
    assert(!resident.expired(expiry, true) && !resident.canRelease(submitted, true));
    resident.rayReader = false;
    assert(resident.canRelease(submitted, true));
    resident.touch(expiry);
    assert(!resident.canRelease(submitted, true));
    ModelSpec butterfly;
    butterfly.path = "RayTrophiStudio/assets/fauna/models/butterfly.glb";
    butterfly.present = true;
    butterfly.lods = {"butterfly_lod1.glb", "butterfly_lod2.glb"};
    if (std::ifstream(butterfly.path)) {
        auto asset = bakeModelAsset(butterfly, CreatureKind::Insect);
        if (!asset.error.empty()) {
            std::cerr << "butterfly: " << asset.error << std::endl;
            return 1;
        }
        CreatureMotion motion;
        motion.kind = CreatureKind::Insect;
        PoseCursor cursor;
        PoseSelection pose;
        for (Clip clip : {Clip::Fly, Clip::Idle, Clip::Graze, Clip::Rest, Clip::Alert}) {
            motion.insect = clip;
            motion.dt = .4f;
            motion.wingCycles = 7.25f;
            assert(selectPose(asset.model, motion, cursor, pose) && cursor.to == clip);
            if (clip == Clip::Fly) assert(cursor.phase == .25f);
        }
        assert(asset.levels.size() == 2 && asset.model.detail[1].indices.empty());
        std::vector<uint32_t> blob(asset.byteSize() / 4 + 1, 0xdeadbeef);
        asset.pack(blob.data());
        std::ofstream probe(std::filesystem::path(argv[1]) / "butterfly.bin", std::ios::binary);
        const uint64_t offset = asset.offset(2);
        probe.write(reinterpret_cast<const char*>(&offset), sizeof(offset));
        probe.write(reinterpret_cast<const char*>(blob.data()), asset.byteSize());
        assert(probe);
        assert(blob.back() == 0xdeadbeef);
        const uint32_t triangles[] = {8004, 604, 28};
        size_t poses = 0;
        for (unsigned lod = 0; lod < 3; ++lod) {
            const auto& level = lod ? asset.levels[lod - 1] : asset;
            checkMembrane(level, false);
            const auto& values = level.model.roughness;
            const auto wings = std::count_if(values.begin(), values.end(),
                                             [](float x) { return x >= 2; });
            std::cout << " LOD" << lod << " wing=" << wings << "/" << values.size()
                      << " pose_bytes=" << level.poseWords.size() * 4 << std::endl;
            assert(wings && wings < values.size());
            const auto* table = blob.data() + asset.offset(lod) / 4;
            assert(table[0] == level.model.surface.size());
            assert(asset.corners(lod) == triangles[lod] * 3);
            for (uint32_t j = 0; j < asset.corners(lod); ++j) {
                assert(table[6 + table[3] + j] < table[0]);
            }
            poses += level.poseWords.size() * 4;
        }
        assert(poses <= 8000000);
        std::cout << "G9 butterfly 8004/604/28 poses=" << poses
                  << " total=" << asset.byteSize() << std::endl;
    }
    for (const char* insect : {"bee", "ladybug", "dragonfly", "grasshopper"}) {
        const std::string name(insect);
        auto spec = butterfly;
        spec.path = "RayTrophiStudio/assets/fauna/models/" + name + ".glb";
        spec.lods = {name + "_lod1.glb", name + "_lod2.glb"};
        auto asset = bakeModelAsset(spec, CreatureKind::Insect);
        if (!asset.error.empty()) {
            std::cerr << name << ": " << asset.error << std::endl;
            return 1;
        }
        checkMembrane(asset, true);
        checkMembrane(asset.levels.at(0), true);
        checkMembrane(asset.levels.at(1), name != "grasshopper");
        size_t poses = asset.poseWords.size() * 4;
        for (auto& lod : asset.levels) poses += lod.poseWords.size() * 4;
        std::cout << name << " pose_bytes=" << poses << " triangles=" << asset.corners(0) / 3
                  << "/" << asset.corners(1) / 3 << "/" << asset.corners(2) / 3 << std::endl;
        assert(poses <= 8000000 && asset.corners(2) > 0);
    }
    for (const char* animal : {"red_deer", "wolf", "fox", "red_deer_female"}) {
        ModelSpec live;
        live.path = std::string("RayTrophiStudio/assets/fauna/models/") + animal + ".glb";
        if (!std::ifstream(live.path)) {
            continue;
        }
        live.present = true;
        const auto start = std::chrono::steady_clock::now();
        const auto asset = bakeModelAsset(live, CreatureKind::Animal);
        const auto end = std::chrono::steady_clock::now();
        std::cout << "cache=" << asset.cache << " elapsed_ms="
                  << std::chrono::duration<double, std::milli>(end - start).count() << " ";
        if (!asset.error.empty()) {
            std::cerr << animal << ": " << asset.error << std::endl;
            return 1;
        }
        const auto file = BakeCache::entry(live.path, live, CreatureKind::Animal);
        assert(!file.empty() && asset.cache != "bypass");
        ModelBake warm;
        assert(BakeCache::load(file, warm) && warm.cache == "hit");
        assert(warm.poseWords == asset.poseWords && warm.model.textureWords == asset.model.textureWords);
        if (std::string(animal) == "fox") {
            auto changed = live;
            changed.scale *= 0.9f;
            assert(file != BakeCache::entry(live.path, changed, CreatureKind::Animal));
            auto testFile = std::filesystem::path(argv[1]) / "damaged.fmb";
            assert(BakeCache::save(testFile, asset));
            std::filesystem::resize_file(testFile, 24);
            assert(!BakeCache::load(testFile, warm));
            assert(BakeCache::save(testFile, asset));
            std::fstream modify(testFile, std::ios::in | std::ios::out | std::ios::binary);
            modify.seekp(4);
            modify.write("test", 4);
            modify.close();
            assert(!BakeCache::load(testFile, warm));
            assert(BakeCache::save(testFile, asset));
            std::ofstream(testFile.string() + ".tmp") << "interrupted";
            assert(BakeCache::load(testFile, warm));
        }
        const auto& model = asset.model;
        assert(asset.maxFur > 0.0015f && asset.maxFur < 0.2f);
        assert(model.furMetres.size() == model.surface.size());
        std::cout << "fur_m=" << asset.maxFur << " ";
        const auto& atlas = model.textureWords;
        assert(model.surface.size() == model.materialOffsets.size());
        for (auto index : model.materialOffsets) {
            assert(index && atlas.at(index));
            const auto image = atlas.at(index);
            const auto last = atlas.at(image + 2);
            assert(last > 0 && atlas.at(image + 5 + last) < atlas.size());
        }
        std::cout << animal << " vertices=" << model.surface.size()
                  << " pose_bytes=" << asset.sourcePoseBytes
                  << " packed=" << asset.poseWords.size() * 4
                  << " error_mm=" << asset.maxErrorM * 1000
                  << " foot_mm=" << asset.footErrorM * 1000
                  << " texture_bytes=" << atlas.size() * 4 << std::endl;
        if (std::string(animal) == "red_deer") dumpRaster(asset, std::filesystem::path(argv[1]) / "deer.bin");
        assert(asset.skeletal && asset.poseWords.size() * 4 <= 8000000);
        assert(model.poses.empty() && asset.maxErrorM <= 0.002f);
        assert(asset.footErrorM < 0.00011f && asset.poseWords.size() * 4 <= 35000000);
    }
    nlohmann::json report = nlohmann::json::array();
    for (auto group : {"animals", "birds", "fish"}) {
        auto catalog = ModelReport::readCatalog(group);
        assert(!catalog.empty());
        for (const auto& s : catalog) {
            assert(!s.id.empty() && s.error.empty());
        }
    }
    auto spec = std::make_shared<ModelSpec>();
    ModelReport::append(report, CreatureKind::Animal, "animals", "absent", spec);
    assert(modelStatus(CreatureKind::Animal, spec).state == "none" && !modelMark());
    spec->present = true;
    spec->path = std::string(argv[1]) + "/quadruped.gltf";
    spec->forward = "-x";
    const auto ready = waitFor(spec);
    assert(ready.state == "ready" && ready.triangles[0] == 60 && ready.bytes);
    ModelReport::append(report, CreatureKind::Animal, "animals", "ready", spec);
    auto revision = modelMark();
    assert(modelStatus(CreatureKind::Animal, spec).state == "ready" && revision == modelMark());
    const auto bake = bakeModelAsset(*spec, CreatureKind::Animal);
    assert(bake.error.empty() && bake.radius > 0 && bake.byteSize() == ready.bytes);
    std::vector<uint32_t> words(bake.byteSize() / 4 + 1, 0xdeadbeef);
    bake.pack(words.data());
    assert(words.back() == 0xdeadbeef && words[0] == 40 && words[1] == 40);
    assert(words[2] == (0x80000000u | (40 * 7)));
    for (unsigned i = 0; i < 3; ++i) {
        const auto& indices = bake.model.detail[i].indices;
        assert(indices.size() == ready.triangles[i] * 3);
        for (size_t j = 0; j < indices.size(); ++j) {
            assert(words[6 + words[3 + i] + j] == indices[j]);
        }
    }
    auto bad = std::make_shared<ModelSpec>(*spec);
    bad->path += ".missing";
    const auto failed = waitFor(bad);
    assert(failed.state == "error" && !failed.error.empty());
    auto texture = *spec;
    texture.path = std::string(argv[1]) + "/embedded.gltf";
    const auto textured = bakeModelAsset(texture, CreatureKind::Animal);
    if (!textured.error.empty()) {
        std::cerr << textured.error << std::endl;
        return 1;
    }
    assert(std::abs(textured.model.roughness.at(0) - 0.8f * 128 / 255) < 1e-5f);
    const auto& atlas = textured.model.textureWords;
    const auto block = textured.model.materialOffsets[0];
    assert(block && atlas.at(block) && atlas.at(block + 1));
    assert(atlas.at(atlas.at(block)) == 1);
    assert(atlas.at(atlas.at(block + 1) + 1) == 1);
    const float* color = textured.model.surface[0].color;
    assert(std::abs(color[0] - 0.55f * 0.21586f) < 0.0001f && color[2] == 0);
    assert((atlas.at(atlas.at(atlas.at(block) + 5)) & 255u) == 128u);
    assert((atlas.at(atlas.at(atlas.at(block + 1) + 5)) & 255u) == 220u);
    texture.path = std::string(argv[1]) + "/srgb.gltf";
    const auto pair = bakeModelAsset(texture, CreatureKind::Animal);
    assert(pair.error.empty());
    const auto& chain = pair.model.textureWords;
    const auto colorMap = chain.at(pair.model.materialOffsets.at(0));
    assert(chain.at(colorMap + 2) == 1 && (chain.at(chain.at(colorMap + 6)) & 255u) == 188u);
    texture.path = std::string(argv[1]) + "/badimage.gltf";
    assert(!bakeModelAsset(texture, CreatureKind::Animal).error.empty());
    ModelReport::append(report, CreatureKind::Animal, "animals", "missing", bad);
    assert(report[0]["model"] == "none" && report[1]["model"] == "ready");
    assert(report[1]["lod_triangles"][0] == 60 && report[1]["memory_bytes"] == ready.bytes);
    assert(report[2]["model"] == "error" && report[2]["error"] != "");
    std::ofstream(std::string(argv[1]) + "/report.json") << nlohmann::json{{"models", report}};
    ModelDraw draw;
    assert(!selectModel(VK_NULL_HANDLE, bad, AnimalPose{}, draw));
    assert(!selectModel(VK_NULL_HANDLE, spec, AnimalPose{}, draw));
    std::cout << "PASS model async, fallback, 3 GPU index ranges, bytes=" << ready.bytes << "\n";
}
