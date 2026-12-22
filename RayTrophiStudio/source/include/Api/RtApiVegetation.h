#pragma once

#include "Api/RtApiResult.h"
#include "Vec3.h"
#include "json.hpp"

#include <atomic>
#include <string>

namespace Vegetation {
struct PreviewCache;
}

// Plant generator. The panel, IPC (vegetation.*) and Python (rt.vegetation) all call these.
namespace rtapi {

// Scene thread only. Snapshot a world-space guide into a local landscape recipe.
Result vegetationPath(const nlohmann::json& request, nlohmann::json& out);

// Thread-safe, no scene access: -----------------------------------------------------------------

Result vegetationCatalogPreferences(const nlohmann::json& patch, nlohmann::json& out);

// {"species":[names], "generator":...}
Result vegetationSpecies(nlohmann::json& out, const std::string& search = {},
                         const std::string& category = "all", const std::string& sort = "catalog");

// {"species":..., "parameters":[{name,type,min,max,integer,choices,available,default}]}
// "available" lists the values that can be generated today; it is absent when all of them can.
Result vegetationParameters(const std::string& species, nlohmann::json& out);

// {"assets":[{asset,name,species,dimensions,metrics}]}: plants written by vegetationBuild, newest first.
Result vegetationList(nlohmann::json& out);

// Optional asset stem and dry_run. Publish on the main thread when writes > 0.
Result vegetationRepair(const nlohmann::json& request, nlohmann::json& out,
                        const std::atomic<bool>* cancel = nullptr);

// The stored recipe of a generated asset: {"asset","name","species","parameters":{...}}.
Result vegetationRecipe(const std::string& asset, nlohmann::json& out);

// request: species (string), parameters (object), name, overwrite (false), save (true).
// With save=false, preview={yaw,zoom} returns jpeg_hex or fills the caller's exclusive
// cache with RGB pixels. A cache may be reused across successive camera requests.
// preview.reference={species,parameters} adds a second result under reference.
// preview.true_scale shares pixels per metre. Supply distinct caches for RGB pairs.
// On failure "out" holds {"field": name} when one parameter is to blame. Generates on the calling
// thread and never touches the scene; call vegetationPublish on the main thread after a save.
Result vegetationBuild(const nlohmann::json& request, nlohmann::json& out,
                       const std::atomic<bool>* cancel = nullptr,
                       Vegetation::PreviewCache* cache = nullptr,
                       Vegetation::PreviewCache* referenceCache = nullptr);

// Only preparation may run off the main thread. Pass its output unchanged to commit.
Result vegetationPrepareScene(const nlohmann::json& request, Vegetation::PreviewCache& cache,
                              nlohmann::json& out, const std::atomic<bool>* cancel = nullptr);
Result vegetationCommitScene(const Vegetation::PreviewCache& cache, nlohmann::json& out);
Result vegetationSceneGet(const std::string& object, nlohmann::json& out);
Result vegetationScatter(const nlohmann::json& request, nlohmann::json& out);

// Main thread: ------------------------------------------------------------------------------------

// Plant Generator draft only. Mutations require the revision returned by get.
Result vegetationDraft(const nlohmann::json& request, nlohmann::json& out);

// Recipe-only presets. Load edits the draft, save exclusively creates a local JSON file.
Result vegetationPresets(nlohmann::json& out);
Result vegetationSavePreset(const nlohmann::json& request, nlohmann::json& out);
Result vegetationLoadPreset(const nlohmann::json& request, nlohmann::json& out);

// Makes a newly written asset visible to the scatter library and the Asset Browser.
Result vegetationPublish();

// Imports a generated asset as an ordinary scene object. out: {"objects":[names]}
Result vegetationAddToScene(const std::string& asset, const Vec3& position, nlohmann::json& out);

} // namespace rtapi
