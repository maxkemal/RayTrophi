// Standalone reader test. No Studio, Player or renderer dependencies.
#include "../../RayTrophiStudio/source/src/Import/OpenUsdReader.h"
#include <chrono>
#include <iostream>
#include <cmath>
#include <stdexcept>
#include <windows.h>
#include <psapi.h>

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            return 2;
        }
        auto start = std::chrono::steady_clock::now();
        auto m = StudioUsd::read(argv[1], argc > 2 ? std::stoull(argv[2]) : 10000000000ull);
        size_t affine = 0;
        if (std::string(argv[1]).find("axis.usd") != std::string::npos) {
            const auto& mesh = m.meshes.at(0);
            const auto& t = mesh.placements.at(0);
            if (std::abs(t[7] - 2.f) > .0001f || std::abs(t[6] - .01f) > .00001f ||
                std::abs(mesh.materials.at(0).roughness - .95f) > .00001f ||
                mesh.st.at(0)[1] != 1.f || mesh.st.at(2)[1] != 0.f ||
                mesh.normals.at(0)[2] != 1.f) {
                throw std::runtime_error("axis/unit, UV, normal or PreviewSurface mismatch");
            }
        }
        uint64_t count = 0, unique = 0, expanded = 0;
        for (const auto& p : m.meshes) {
            if (p.faces.size()*3 != p.positions.size() || p.normals.size() != p.positions.size()
                || p.st.size() != p.positions.size()) {
                throw std::runtime_error("attribute count");
            }
            for (const auto& m : p.placements) {
                for (int i = 0; i < 3; ++i) {
                    const int j = (i + 1) % 3;
                    float dot = 0, a = 0, b = 0;
                    for (int k = 0; k < 3; ++k) {
                        dot += m[i*4+k]*m[j*4+k];
                        a += m[i*4+k]*m[i*4+k];
                        b += m[j*4+k]*m[j*4+k];
                    }
                    if (std::abs(dot) > .001f*std::sqrt(a*b)) {
                        ++affine;
                        break;
                    }
                }
            }
            count += p.placements.size();
            unique += p.faces.size();
            expanded += p.placements.size()*p.faces.size();
        }
        if (count != m.instances || unique != m.triangles || expanded != m.expanded) {
            throw std::runtime_error("preflight mismatch");
        }
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - start).count();
        PROCESS_MEMORY_COUNTERS counters{};
        GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters));
        std::cout << m.meshes.size() << " " << count << " " << unique << " " << expanded
                  << " " << ms << " " << counters.PeakWorkingSetSize << " " << affine << " rigs " << m.skeletons.size() << " skinned "
                  << m.skinnedMeshes << " static_skins " << m.instancedSkins << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
