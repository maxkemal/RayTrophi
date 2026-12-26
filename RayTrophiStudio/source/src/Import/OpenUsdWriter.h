#pragma once
#include "UsdNaturalAssets.h"
#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace StudioUsd {
using Mat = std::array<float, 16>; // engine row-major, column vectors
using Triple = std::array<float, 3>;

struct ExportSurface {
    std::string name;
    Triple color{1, 1, 1};
    float roughness = .5f, metallic = 0, opacity = 1, cutoff = 0;
    int base = -1, alpha = -1, rough = -1, metal = -1, normal = -1;
    bool alphaFromRed = false;
};

struct ExportJoint {
    std::string name;
    int parent = -1;
    Mat local{}, bind{};
};

struct ExportClip {
    std::string name;
    std::map<double, std::vector<Mat>> frames;
};

struct ExportRig {
    std::vector<ExportJoint> joints;
    std::vector<ExportClip> clips;
    Mat placement{};
    std::map<double, Mat> motion;
};

struct ExportMesh {
    std::vector<std::pair<std::string, std::map<double, Mat>>> nodeClips;
    int rig = -1;
    std::vector<int> joints;
    std::vector<float> weights;
    std::map<double, Mat> motion;
    std::string name;
    std::vector<Triple> points, normals;
    std::vector<std::array<float, 2>> uv;
    std::vector<int> indices;
    std::vector<int> materials;
    std::vector<Mat> placements;
    bool instanced = false;
};

struct ExportScene : NaturalAssets {
    double fps = 24;
    std::vector<ExportRig> rigs;
    std::vector<ExportMesh> meshes;
    std::map<int, ExportSurface> surfaces;
    std::vector<std::vector<uint8_t>> png;
};

struct ExportStats {
    size_t skeletons = 0, clips = 0, animatedObjects = 0, skinnedMeshes = 0;
    uint64_t triangles = 0, instances = 0, bytes = 0;
    size_t meshes = 0, materials = 0, textures = 0, instancers = 0;
};

ExportStats writeStage(const std::string& file, const ExportScene& scene, bool overwrite);
}
