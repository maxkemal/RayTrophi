#include "Vegetation/VegetationMaterials.h"
#include "Vegetation/PlantCard.h"

#include "InstanceManager.h"
#include "MaterialManager.h"
#include "TriangleMesh.h"

#include <algorithm>
#include <cctype>

namespace Vegetation {
using json = nlohmann::json;
thread_local MaterialSave* MaterialSave::active = nullptr;

MaterialSave::MaterialSave() : previous(active) {
    active = this;
}

MaterialSave::~MaterialSave() {
    active = previous;
}

void MaterialSave::collect(const std::shared_ptr<TriangleMesh>& mesh) {
    if (!mesh || !mesh->geometry) {
        return;
    }
    const auto& geo = *mesh->geometry;
    const auto card = PlantCard::lookup(mesh);
    if (!card.empty()) {
        used.set(MaterialManager::getInstance().getMaterialID(card));
    }
    if (const auto* ids = geo.get_material_ids()) {
        for (size_t i = 0; i < geo.get_vertex_count(); ++i) {
            used.set(ids[i]);
        }
    }
}

void MaterialSave::geometry(const std::vector<std::shared_ptr<TriangleMesh>>& meshes,
                            bool hasStandaloneFaces) {
    // Legacy standalone faces have no flat material channel. Retain the full table.
    if (!active || hasStandaloneFaces) {
        return;
    }
    auto& manager = MaterialManager::getInstance();
    bool candidate = false;
    for (size_t i = 0; i < manager.getMaterialCount(); ++i) {
        const auto* mat = manager.getMaterial(static_cast<uint16_t>(i));
        if (mat && mat->materialName.starts_with("Plant_")) {
            candidate = true;
            break;
        }
    }
    if (!candidate) {
        return;
    }
    active->complete = true;
    active->used.set(0);
    for (const auto& mesh : meshes) {
        active->collect(mesh);
    }
    for (const auto& group : InstanceManager::getInstance().getGroups()) {
        for (const auto& source : group.sources) {
            if (source.flat_meshes.empty() && !source.triangles.empty()) {
                active->complete = false;
                return;
            }
            for (const auto& mesh : source.flat_meshes) {
                active->collect(mesh);
            }
        }
    }
}

void MaterialSave::protect(const json& value, bool materialField) {
    if (value.is_object()) {
        for (auto it = value.begin(); it != value.end(); ++it) {
            auto key = it.key();
            std::transform(key.begin(), key.end(), key.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            // A preview lighting preset or a material count is not a slot ID.
            const bool slot = key == "material" || key == "materials" || key == "mat_id" ||
                key.ends_with("material_id") || key.ends_with("material_ids") ||
                key.ends_with("materialid") || key.ends_with("materialids") ||
                key.ends_with("material_index") || key.ends_with("material_indices");
            protect(it.value(), slot);
        }
    } else if (value.is_array()) {
        for (const auto& item : value) {
            if (materialField || item.is_structured()) {
                protect(item, materialField);
            }
        }
    } else if (materialField && value.is_number_integer() && value >= 0 && value < 65536) {
        used.set(value.get<size_t>());
    } else if (value.is_string()) {
        const auto& name = value.get_ref<const std::string&>();
        if (name.starts_with("Plant_")) {
            used.set(MaterialManager::getInstance().getMaterialID(name));
        }
    }
}

static bool generated(const json& mat, const std::string& name) {
    if (name.starts_with("Plant_Card1_")) {
        return mat.contains("albedoProperty") &&
               mat.at("albedoProperty").value("texture", "") ==
                   "generated_tex_" + name + "_base.png";
    }
    if (!name.starts_with("Plant_Bark_") && !name.starts_with("Plant_Leaf_")) {
        return false;
    }
    const auto prefix = "generated_tex_" + name;
    auto matches = [&](const char* prop, const char* suffix) {
        return mat.contains(prop) && mat.at(prop).value("texture", "") == prefix + suffix;
    };
    return matches("albedoProperty", "_base.png") && matches("normalProperty", "_normal.png") &&
           matches("roughnessProperty", "_orm.png");
}

void MaterialSave::filter(json& shared, const json& scene) {
    if (!complete) {
        return;
    }
    protect(scene);
    protect(shared.at("imported_models"));
    auto& table = shared.at("materials");
    auto& rows = table.at("materials");
    const auto graphs = scene.find("material_node_graphs");
    for (size_t i = 1; i < rows.size(); ++i) {
        if (used.test(i)) {
            continue;
        }
        auto& row = rows[i];
        auto name = row.value("name", "");
        if (!generated(row, name) || (graphs != scene.end() && graphs->contains(name))) {
            continue;
        }
        omitted.set(i);
        // Existing readers index by array position. A hole before a live slot must
        // not renumber any mesh, paint layer, graph or simulation reference.
        row = {{"id", i}, {"type", row.at("type")}, {"name", "__unused_plant_" + std::to_string(i)}};
    }
    while (!rows.empty() && omitted.test(rows.size() - 1)) {
        rows.erase(rows.end() - 1);
    }
    table["material_count"] = rows.size();
}

bool MaterialSave::omitTextures(size_t id) {
    return active && id < active->omitted.size() && active->omitted.test(id);
}
} // namespace Vegetation
