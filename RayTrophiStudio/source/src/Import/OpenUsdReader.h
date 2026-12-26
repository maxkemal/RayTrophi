#pragma once
#include "UsdNaturalAssets.h"
#include <array>
#include <map>
#include <utility>
#include <cstdint>
#include <string>
#include <vector>

namespace StudioUsd {
struct UvTransform {
    bool has = false;
    std::array<float, 2> scale{1.f, 1.f};
    float rotationDeg = 0.f;
    std::array<float, 2> translation{0.f, 0.f};
};

struct TextureInput {
    int image = -1;
    int channel = -1; // RGB, or 0..3 for a single output of UsdUVTexture
    bool srgb = false;
    std::array<float, 4> scale{1, 1, 1, 1}, bias{};
    UvTransform uvTransform;
};

struct ImageData {
    std::vector<unsigned char> bytes;
};

struct Surface {
    TextureInput albedo, rough, metal, alpha, normal, emissive;
    std::array<float, 3> emission{};
    float cutoff = 0;
    std::string name;
    std::array<float, 3> color{0.5f, 0.5f, 0.5f};
    float roughness = 0.5f;
    float metallic = 0;
    float opacity = 1;
    UvTransform uvTransform;
};

using Matrix = std::array<float, 16>;
struct Take {
    std::string name;
    std::map<double, std::vector<Matrix>> samples;
};

struct Joint {
    std::string name;
    int parent = -1;
    Matrix rest{}, inverseBind{};
};

struct Skeleton {
    std::string path;
    Matrix placement{};
    std::vector<Joint> joints;
    std::vector<Take> takes;
};

struct Prototype {
    int skeleton = -1;
    std::vector<std::vector<std::pair<int, float>>> weights;
    std::vector<Take> takes;
    std::string path;
    std::vector<std::array<float, 3>> positions, normals;
    std::vector<std::array<float, 2>> st;
    std::vector<uint16_t> faces;
    std::vector<Surface> materials;
    std::vector<std::array<float, 16>> placements;
};

struct Model : NaturalAssets {
    std::vector<ImageData> images;
    std::map<std::string, int> imageIndex;
    uint64_t imageBytes = 0, textureWarnings = 0;
    std::vector<Skeleton> skeletons;
    double timeCodesPerSecond = 24;
    size_t clips = 0, skinnedMeshes = 0, movingMeshes = 0, instancedSkins = 0;
    std::vector<Prototype> meshes;
    uint64_t triangles = 0, expanded = 0, instances = 0;
};

Model read(const std::string& file, uint64_t limit = 10000000000ull);
}
