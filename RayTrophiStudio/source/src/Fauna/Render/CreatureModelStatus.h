#pragma once

#include "CreatureModelGpu.h"
#include "../ModelSpec.h"
#include <algorithm>
#include <filesystem>
#include <fstream>

namespace Fauna::Render {
namespace ModelReport {
struct Entry {
    std::string id;
    std::shared_ptr<const ModelSpec> modelSpec;
    std::string error;
};

// When a group is off there is no simulation catalog. Read its metadata once
// on explicit inspection without starting the simulation or spawning entities.
inline std::vector<Entry> readCatalog(const std::string& group) {
    namespace fs = std::filesystem;
    fs::path root = fs::path("assets/fauna") / group;
    std::error_code ec;
    if (!fs::is_directory(root, ec)) root = fs::path("RayTrophiStudio") / root;
    std::vector<Entry> entries;
    for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
        const auto& path = it->path();
        if (path.extension() != ".json") continue;
        Entry item;
        item.id = path.stem().string();
        std::ifstream in(path, std::ios::binary);
        const auto data = nlohmann::json::parse(in, nullptr, false);
        if (data.is_object() && data.contains("id") && data["id"].is_string()) {
            item.id = data["id"].get<std::string>();
            ModelSpec spec;
            if (parseOptionalModelSpec(data, spec, item.error, group == "animals") && spec.present) {
                item.modelSpec = std::make_shared<ModelSpec>(std::move(spec));
            }
        } else {
            item.error = "species.id missing or unreadable";
        }
        entries.push_back(std::move(item));
    }
    std::sort(entries.begin(), entries.end(), [](const auto& x, const auto& y) {
        return x.id < y.id;
    });
    return entries;
}

inline void append(nlohmann::json& rows, CreatureKind kind, const char* group,
                   const std::string& id, const std::shared_ptr<const ModelSpec>& spec,
                   const std::string& error = {}) {
    auto status = modelStatus(kind, spec);
    if (!error.empty()) {
        status.state = "error";
        status.error = error;
    }
    rows.push_back({{"kind", group}, {"id", id}, {"model", status.state},
                    {"error", status.error}, {"triangles", status.triangles[0]},
                    {"lod_triangles", status.triangles}, {"memory_bytes", status.bytes},
                    {"pose_bytes", status.poseBytes}, {"texture_bytes", status.textureBytes},
                    {"cache", status.cache},
                    {"gpu_bytes", status.gpuBytes}, {"gpu_resident", status.gpuBytes != 0},
                    {"gpu_idle_seconds", status.idleSeconds}, {"gpu_retiring", status.retiring},
                    {"rt_referenced", status.rtReferenced}});
    if (spec && spec->femaleModel) {
        nlohmann::json variants = nlohmann::json::array();
        append(variants, kind, group, id, spec->femaleModel);
        rows.back()["female"] = std::move(variants.front());
    }
}

template<class Span>
void groupRows(nlohmann::json& rows, CreatureKind kind, const char* group, Span active) {
    if (active.empty()) {
        static const auto entries = readCatalog(group);
        for (const auto& s : entries) append(rows, kind, group, s.id, s.modelSpec, s.error);
    } else {
        for (const auto& s : active) append(rows, kind, group, s.id, s.modelSpec);
    }
}
} // namespace ModelReport
} // namespace Fauna::Render
