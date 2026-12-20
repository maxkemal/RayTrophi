#pragma once

#include "json.hpp"
#include <bitset>
#include <memory>
#include <vector>

class TriangleMesh;

namespace Vegetation {
// Scoped to one synchronous RTP save. Never remove live materials needed for history.
class MaterialSave {
    static thread_local MaterialSave* active;
    MaterialSave* previous;
    std::bitset<65536> used;
    std::bitset<65536> omitted;
    bool complete = false;

    void protect(const nlohmann::json& value, bool materialField = false);
    void collect(const std::shared_ptr<TriangleMesh>& mesh);

public:
    MaterialSave();
    ~MaterialSave();
    MaterialSave(const MaterialSave&) = delete;
    MaterialSave& operator=(const MaterialSave&) = delete;
    static void geometry(const std::vector<std::shared_ptr<TriangleMesh>>& meshes,
                         bool hasStandaloneFaces);
    void filter(nlohmann::json& shared, const nlohmann::json& scene);
    static bool omitTextures(size_t id);
};
}
