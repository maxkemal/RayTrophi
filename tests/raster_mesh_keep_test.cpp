// cl /nologo /std:c++20 /EHsc /O2 tests\raster_mesh_keep_test.cpp : a mesh is kept only when nothing changed.
#include "../RayTrophiStudio/source/src/Viewport/RasterMeshKeep.h"
#include <cmath>
#include <cstdio>
using namespace Backend::RasterKeep;

struct Buffer { void* buffer = nullptr; };
struct Mesh {
    Buffer vertexBuffer;
    uint64_t shadowGeometryRevision = 0;
};
static int failures = 0;
static void check(bool ok, const char* what) {
    if (!ok) std::printf("FAIL  %s\n", what), ++failures;
}

int main() {
    std::vector<uint32_t> big(9000001);
    for (size_t i = 0; i < big.size(); ++i) big[i] = uint32_t(i * 7);
    const uint64_t whole = hash(big);
    check(whole == hash(big), "the same content has the same stamp");
    for (const size_t at : {size_t(0), size_t(1048576), size_t(5000000), big.size() - 1}) {
        big[at] ^= 1;
        check(whole != hash(big), "one changed corner changes the stamp");
        big[at] ^= 1;
    }
    std::swap(big[10], big[4000000]);
    check(whole != hash(big), "swapped corners change the stamp");
    check(hash(std::vector<uint32_t>{}) != hash(std::vector<uint32_t>{0}), "length counts");
    const float nan = std::nanf("");
    check(same(std::vector<float>{nan}, {nan}) && !same(std::vector<float>{0.0f}, {-0.0f}), "bits are compared");

    std::unordered_map<std::string, Mesh> meshes, now;
    int memory[3];
    meshes["a"].vertexBuffer.buffer = &memory[0];
    meshes["sculpted"].vertexBuffer.buffer = &memory[1];
    meshes["sculpted"].shadowGeometryRevision = 3;
    meshes["gone"].vertexBuffer.buffer = &memory[2];
    Previous previous(std::move(meshes));
    check(previous.candidate("a") && !previous.candidate("sculpted") && !previous.candidate("new"), "candidates");
    check(previous.take("a", now) && now["a"].vertexBuffer.buffer == &memory[0], "a kept mesh keeps its buffer");
    check(!previous.take("a", now) && previous.taken("a") && !previous.candidate("a"), "a mesh is taken once");
    check(previous.left().size() == 2 && previous.left().count("gone"), "the rest is left to destroy");
    std::printf(failures ? "%d FAILED\n" : "ALL PASS\n", failures);
    return failures != 0;
}
