#include "../../RayTrophiStudio/source/src/Import/OpenUsdWriter.h"
#include "../../RayTrophiStudio/source/src/Import/OpenUsdReader.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <fstream>
#include <stdexcept>

using namespace StudioUsd;
static Mat multiply(const Mat& a, const Mat& b) {
    Mat value{};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            for (int k = 0; k < 4; ++k) {
                value[i * 4 + j] += a[i * 4 + k] * b[k * 4 + j];
            }
        }
    }
    return value;
}

static float firstPointX(const Model& model, bool end) {
    const auto& rig = model.skeletons.at(0);
    const auto& samples = rig.takes.at(0).samples;
    auto pose = end ? samples.rbegin()->second : samples.begin()->second;
    for (size_t i = 0; i < pose.size(); ++i) {
        int parent = rig.joints.at(i).parent;
        if (parent >= 0) {
            pose[i] = multiply(pose.at(parent), pose[i]);
        }
    }
    for (const auto& mesh : model.meshes) {
        if (mesh.skeleton != 0) {
            continue;
        }
        auto point = mesh.positions.at(0);
        float x = 0;
        for (auto [id, weight] : mesh.weights.at(0)) {
            auto m = multiply(rig.placement, multiply(pose.at(id), rig.joints.at(id).inverseBind));
            x += weight * (m[0]*point[0] + m[1]*point[1] + m[2]*point[2] + m[3]);
        }
        return x;
    }
    throw std::runtime_error("No skinned mesh");
}

static void checkViews(const std::filesystem::path& dir) {
    auto external = dir / "external.usda";
    std::ofstream(external) << R"usd(#usda 1.0
(
    metersPerUnit = 0.01
    upAxis = "Z"
)
def Xform "Setup" {
    double3 xformOp:translate = (0, 0, 300)
    uniform token[] xformOpOrder = ["xformOp:translate"]
    def Camera "Lens" {
        float focalLength = 50
        float horizontalAperture = 36
        float verticalAperture = 24
        float focusDistance = 250
    }
    def RectLight "Panel" {
        float inputs:width = 200
        float inputs:height = 300
        float inputs:exposure = 2
        float inputs:intensity = 3
        bool inputs:normalize = false
    }
    def SphereLight "Hidden" {
        token visibility = "invisible"
    }
    def DomeLight "Sky" {}
}
)usd";
    auto setup = read(external.string());
    assert(setup.cameras.size() == 1 && setup.lights.size() == 1);
    assert(setup.unsupportedLights == 1);
    auto& lens = setup.cameras[0].lens;
    assert(lens.focalMm == 50 && lens.focus == 2.5f && lens.pose[7] == 3);
    assert(lens.pose[6] == 1 && lens.pose[9] == -1);
    assert(setup.lights[0].width == 2 && setup.lights[0].height == 3);
    assert(std::abs(setup.lights[0].value.power - 72) < .001f);
    ExportScene scene;
    ViewCamera cam;
    cam.name = "Portrait";
    cam.active = true;
    cam.lens.pose[11] = 5;
    cam.lens.verticalFov = 32;
    cam.lens.aspect = 1.5f;
    cam.lens.focalMm = 55;
    cam.lens.focus = 4;
    cam.lens.targetDistance = 7;
    cam.lens.fStop = 2.8f;
    cam.keys[0] = cam.lens;
    cam.keys[24] = cam.lens;
    cam.keys[24].pose[3] = 3;
    cam.keys[24].verticalFov = 50;
    scene.cameras.push_back(cam);
    cam.keys.clear();
    cam.active = false;
    cam.name = "Plan";
    cam.lens.ortho = true;
    cam.lens.orthoHeight = 8;
    scene.cameras.push_back(cam);
    ViewLamp lamp;
    lamp.name = "Fill";
    lamp.value.pose[3] = 2;
    lamp.value.power = 12;
    lamp.value.color = {.25f,.75f,1};
    lamp.shadows = false;
    lamp.keys[0] = lamp.value;
    lamp.keys[24] = lamp.value;
    lamp.keys[24].power = 27;
    scene.lights.push_back(lamp);
    lamp.keys.clear();
    lamp.name = "Key";
    lamp.shape = LampShape::Spot;
    lamp.cone = 31;
    lamp.radius = .05f;
    scene.lights.push_back(lamp);
    lamp.name = "Sun";
    lamp.shape = LampShape::Sun;
    lamp.radius = 4.65f;
    scene.lights.push_back(lamp);
    lamp.name = "Panel";
    lamp.shape = LampShape::Rectangle;
    lamp.width = 3;
    lamp.height = 2;
    lamp.value.pose = {0,-1,0,2, 1,0,0,3, 0,0,1,4, 0,0,0,1};
    scene.lights.push_back(lamp);
    scene.viewSamples = 4;
    for (const auto* ext : {".usd", ".usda", ".usdc", ".usdz"}) {
        auto file = (dir / (std::string("views") + ext)).string();
        writeStage(file, scene, false);
        auto model = read(file);
        assert(model.cameras.size() == 2 && model.lights.size() == 4);
        auto& view = model.cameras[0];
        assert(view.active && view.lens.pose[11] == 5 && view.lens.targetDistance == 7);
        assert(view.lens.focus == 4 && view.lens.fStop == 2.8f);
        assert(std::abs(view.lens.focalMm - 55) < .001f && view.keys.at(24).pose[3] == 3);
        assert(std::abs(view.keys.at(24).verticalFov - 50) < .001f);
        assert(model.cameras[1].lens.ortho && model.cameras[1].lens.orthoHeight == 8);
        assert(model.lights[0].keys.at(24).power == 27 && !model.lights[0].shadows);
        assert(model.lights[1].shape == LampShape::Spot && model.lights[1].cone == 31);
        assert(std::abs(model.lights[2].radius - 4.65f) < .0001f);
        assert(model.lights[3].width == 3 && model.lights[3].height == 2);
        assert(model.lights[3].value.pose == lamp.value.pose);
        if (std::string(ext) == ".usdz") {
            auto invalid = scene;
            invalid.cameras.front().lens.farClip = 0;
            try {
                writeStage(file, invalid, true);
                throw std::logic_error("Accepted invalid camera clip range");
            } catch (const std::runtime_error&) {
                assert(read(file).cameras.size() == 2);
            }
        }
        std::cout << "Views " << ext << " verified" << std::endl;
    }
}

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--views") {
        auto model = read(argv[2]);
        std::cout << "Blender: " << model.cameras.size() << " cameras, "
                  << model.lights.size() << " lights" << std::endl;
        auto& cam = model.cameras.at(0);
        assert(std::abs(cam.lens.focalMm - 55) < .001f);
        assert(std::abs(cam.keys.at(24).pose[3] - 3) < .001f);
        assert(std::abs(cam.keys.at(24).verticalFov - 50) < .001f);
        assert(std::abs(cam.lens.pose[11] - 5) < .001f);
        assert(cam.active && cam.lens.targetDistance == 7);
        assert(model.lights.size() == 4);
        for (auto shape : {LampShape::Point, LampShape::Spot, LampShape::Rectangle,
                           LampShape::Sun}) {
            assert(std::count_if(model.lights.begin(), model.lights.end(),
                                 [shape](const auto& l) { return shape == l.shape; }) == 1);
        }
        return 0;
    }
    if (argc == 3 && std::string(argv[1]) == "--motion") {
        Model back;
        try {
            back = read(argv[2]);
        } catch (const std::exception& e) {
            std::cerr << e.what() << std::endl;
            return 2;
        }
        std::cout << "Blender motion: " << back.skeletons.size() << " rigs, "
                  << back.clips << " clips, " << back.skinnedMeshes << " skins" << std::endl;
        float start = firstPointX(back, false);
        float end = firstPointX(back, true);
        std::cout << "First vertex X: " << start << " -> " << end << std::endl;
        return std::abs(start - 5) < .001f && std::abs(end - 6.5f) < .001f ? 0 : 1;
    }
    if (argc == 3 && std::string(argv[1]) == "--return") {
        auto back = read(argv[2]);
        std::cout << "Blender return: " << back.instances << " placements, "
                  << back.expanded << " triangles\n";
        return back.instances == 4 && back.expanded == 8 ? 0 : 1;
    }
    assert(argc == 2 || argc == 3);
    namespace fs = std::filesystem;
    fs::path dir(argv[1]);
    assert(fs::create_directory(dir));
    checkViews(dir);
    if (argc == 3) {
        ExportScene natural;
        natural.cloudSettings = R"({"derive_from_climate":false,"layers":[]})";
        auto& hair = natural.hair.emplace_back();
        hair.name = "Chestnut";
        hair.counts = {2, 3};
        hair.points = {{0,0,0}, {0,1,0}, {1,0,0}, {1,1,0}, {1,2,0}};
        hair.widths = {.01f, .002f, .012f, .009f, .001f};
        auto& v = natural.volumes.emplace_back();
        v.name = "Cloud";
        v.placement[3] = 12;
        v.densityScale = .75f;
        std::ifstream file(argv[2], std::ios::binary);
        assert(file.good());
        v.bytes.assign(std::istreambuf_iterator<char>(file), {});
        for (auto ext : {".usd", ".usda", ".usdc", ".usdz"}) {
            auto out = (dir / (std::string("natural") + ext)).string();
            writeStage(out, natural, false);
            auto result = read(out);
            assert(result.strands == 2 && result.hairPoints == 5);
            assert(result.hair.at(0).counts == hair.counts && result.hair[0].points == hair.points);
            assert(result.hair[0].widths == hair.widths && result.hair[0].color == hair.color);
            assert(result.cloudSettings == natural.cloudSettings);
            assert(result.volumes.at(0).bytes == v.bytes);
            assert(result.volumes[0].densityScale == .75f && result.volumes[0].placement[3] == 12);
            std::cout << "Natural " << ext << " verified" << std::endl;
        }
    }
    auto cubic = dir / "cubic.usda";
    std::ofstream(cubic) << R"usd(#usda 1.0
(
    metersPerUnit = 0.01
    upAxis = "Z"
)
def BasisCurves "Hair" {
    uniform token type = "cubic"
    uniform token basis = "bezier"
    uniform token wrap = "nonperiodic"
    int[] curveVertexCounts = [4]
    point3f[] points = [(0,0,0),(1,0,2),(1,0,3),(0,0,5)]
    float[] widths = [0.1,0.01] (
        interpolation = "varying"
    )
}
)usd";
    auto groom = read(cubic.string());
    assert(groom.strands == 1 && groom.hairPoints == 5);
    assert(std::abs(groom.hair.at(0).points.back()[1] - .05f) < 1.e-6f);
    assert(std::abs(groom.hair[0].widths.back() - .0001f) < 1.e-7f);
    ExportScene invalid;
    invalid.hair = groom.hair;
    invalid.hair[0].widths.clear();
    auto target = dir / "broken.usdz";
    try {
        writeStage(target.string(), invalid, false);
        return 8;
    } catch (const std::runtime_error&) {
        assert(!fs::exists(target));
    }
    ExportScene scene;
    scene.png.push_back({137,80,78,71,13,10,26,10,0,0,0,13,73,72,68,82,
        0,0,0,1,0,0,0,1,8,6,0,0,0,31,21,196,137,0,0,0,13,73,68,65,84,
        120,156,99,248,175,192,176,0,0,5,1,1,192,212,213,62,132,0,0,0,0,73,69,78,68,174,66,96,130});
    auto& leaf = scene.surfaces[1];
    leaf.name = "Leaf";
    leaf.base = leaf.alpha = 0;
    leaf.cutoff = .4f;
    leaf.roughness = .95f;
    scene.surfaces[2].name = "Wood";
    ExportMesh mesh;
    mesh.name = "two surfaces";
    mesh.points = {{0,0,0}, {1,0,0}, {0,1,0}, {1,1,0}};
    mesh.normals.assign(4, {0,0,1});
    mesh.uv = {{0,0},{1,0},{0,1},{1,1}};
    mesh.indices = {0,1,2,2,1,3};
    mesh.materials = {1,2};
    mesh.placements = {{1,0,0,5, 0,1,0,6, 0,0,1,7, 0,0,0,1}};
    scene.meshes.push_back(mesh);
    mesh.name = "scatter";
    mesh.instanced = true;
    mesh.placements.push_back({0,-2,0,8, 1,0,0,0, 0,0,-3,2, 0,0,0,1});
    mesh.placements.push_back({1,.25f,0,9, 0,1,0,1, 0,0,1,2, 0,0,0,1});
    scene.meshes.push_back(mesh);
    for (auto ext : {".usd", ".usda", ".usdc", ".usdz"}) {
        auto file = (dir/(std::string("fixture")+ext)).string();
        auto stats = writeStage(file, scene, false);
        assert(stats.meshes == 2 && stats.instances == 3 && stats.triangles == 4);
        auto back = read(file);
        assert(back.images.size() == 1 && back.images[0].bytes == scene.png.front());
        assert(back.textureWarnings == 0);
        assert(back.meshes.size() == 2 && back.expanded == 8 && back.instances == 4);
        for (auto& proto : back.meshes) {
            assert(proto.faces.size() == 2 && proto.faces[0] != proto.faces[1]);
            const auto& leafSurface = proto.materials.at(proto.faces[0]);
            assert(leafSurface.albedo.image == 0 && leafSurface.alpha.channel == 3);
            assert(leafSurface.cutoff == .4f);
            assert(proto.st[0][1] == 0 && proto.st[2][1] == 1 && proto.normals[0][2] == 1);
            assert(std::abs(proto.materials.at(proto.faces[0]).roughness-.95f) < .0001f);
            for (auto& placement : proto.placements) {
                auto found = std::find_if(mesh.placements.begin(), mesh.placements.end(),
                    [&](const Mat& a) { return std::abs(a[3]-placement[3]) < .0001f; });
                assert(found != mesh.placements.end());
                for (int k = 0; k < 16; ++k) {
                    assert(std::abs((*found)[k]-placement[k]) < .0001f);
                }
            }
        }
        try {
            writeStage(file, scene, false);
            return 3;
        } catch (const std::exception&) {
        }
        auto bad = scene;
        bad.meshes[0].indices[0] = 42;
        try {
            writeStage(file, bad, true);
            return 4;
        } catch (const std::exception&) {
        }
        assert(fs::file_size(file) == stats.bytes);
        auto animated = scene;
        auto& body = animated.meshes.front();
        auto& rig = animated.rigs.emplace_back();
        rig.placement = body.placements.front();
        auto identity = Mat{1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
        auto tip = identity;
        tip[7] = 1;
        rig.joints = {{"Root", -1, identity, identity}, {"Tip", 0, tip, tip}};
        for (int sign : {1, -1}) {
            auto& clip = rig.clips.emplace_back();
            clip.name = sign == 1 ? "Right" : "Left";
            clip.frames[0] = {identity, tip};
            auto end = tip;
            end[3] = 2.f * sign;
            clip.frames[24] = {identity, end};
        }
        body.rig = 0;
        for (int i = 0; i < 4; ++i) {
            body.joints.insert(body.joints.end(), {0, 1, 0, 0});
            body.weights.insert(body.weights.end(), {.25f, .75f, 0, 0});
        }
        auto prop = scene.meshes.front();
        prop.name = "Prop";
        prop.motion[0] = identity;
        prop.motion[24] = tip;
        animated.meshes.push_back(prop);
        auto rigid = scene.meshes.front();
        rigid.name = "Rigid";
        rigid.nodeClips.push_back({"Up", {{0, identity}, {24, tip}}});
        rigid.nodeClips.push_back({"Down", {{0, tip}, {24, identity}}});
        animated.meshes.push_back(rigid);
        auto out = (dir/(std::string("motion")+ext)).string();
        auto report = writeStage(out, animated, false);
        assert(report.skeletons == 1 && report.clips == 2 && report.skinnedMeshes == 1);
        assert(report.animatedObjects == 2);
        auto loaded = read(out);
        assert(loaded.skeletons.size() == 1 && loaded.skinnedMeshes == 1);
        assert(std::abs(firstPointX(loaded, false) - 5) < .0001f);
        assert(std::abs(firstPointX(loaded, true) - 6.5f) < .0001f);
        assert(loaded.clips == 5 && loaded.movingMeshes == 2);
        const auto& skeleton = loaded.skeletons.front();
        assert(skeleton.joints.size() == 2 && skeleton.joints[1].parent == 0);
        assert(skeleton.joints[1].inverseBind[7] == -1 && skeleton.placement[3] == 5);
        assert(skeleton.takes.size() == 2 && skeleton.takes[0].name == "Right");
        assert(skeleton.takes[0].samples.at(24)[1][3] == 2);
        assert(skeleton.takes[1].samples.at(24)[1][3] == -2);
        for (const auto& part : loaded.meshes) {
            if (part.skeleton >= 0) {
                assert(part.weights.size() == 6 && part.weights[5].size() == 2);
                assert(part.weights[5][1].first == 1 && part.weights[5][1].second == .75f);
            }
        }
        if (std::string(ext) == ".usda") {
            ExportScene standalone;
            standalone.rigs = animated.rigs;
            auto skeletonFile = (dir / "skeleton.usda").string();
            writeStage(skeletonFile, standalone, false);
            auto actor = read(skeletonFile);
            assert(actor.meshes.empty() && actor.skeletons.size() == 1 && actor.clips == 2);
            std::ifstream stream(out);
            std::string text((std::istreambuf_iterator<char>(stream)), {});
            auto missing = text;
            for (auto pos = missing.find("/T0.png"); pos != std::string::npos;
                 pos = missing.find("/T0.png", pos + 1)) {
                missing.replace(pos, 7, "/missing.png");
            }
            auto missingPath = (dir / "missing.usda").string();
            std::ofstream(missingPath) << missing;
            auto fallback = read(missingPath);
            assert(fallback.images.empty() && fallback.textureWarnings > 0);
            assert(fallback.skeletons.size() == 1 && fallback.clips == 5);
            auto marker = text.find("int[] primvars:skel:jointIndices");
            assert(marker != std::string::npos);
            auto reordered = text;
            reordered.insert(marker,
                R"(uniform token[] skel:joints = ["J0_Root/J1_Tip", "J0_Root"])" "\n");
            auto path = (dir / "palette.usda").string();
            std::ofstream(path) << reordered;
            assert(std::abs(firstPointX(read(path), true) - 5.5f) < .0001f);
            text.replace(text.find("[0, 1", marker), 2, "[88");
            auto broken = (dir / "bad-joint.usda").string();
            std::ofstream(broken) << text;
            try {
                read(broken);
                return 7;
            } catch (const std::runtime_error&) {
            }
        }
        animated.meshes.front().joints[0] = 99;
        try {
            writeStage(out, animated, true);
            return 5;
        } catch (const std::exception&) {
        }
        assert(fs::file_size(out) == report.bytes);
        std::cout << ext << " verified " << stats.bytes << "\n";
    }
}
