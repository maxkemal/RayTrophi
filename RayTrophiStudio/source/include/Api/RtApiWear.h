#pragma once

#include "Api/RtApiResult.h"
#include "json.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

class TriangleMesh;
namespace DNA {
class GeometryDetail;
}

// Ages an object: chips and dents in its mesh, a texture atlas, and paint layers that follow its
// edges, corners, tops and bottoms. The untouched mesh and materials are kept, so every change
// starts from the new object again. IPC (wear.*), Python (rt.wear) and the panel all call these.
namespace rtapi {

struct WearJob; // one application of the settings, carried through the three steps below

// request: object, preset, amount, seed, edges, scratches, rust, dirt, dust, stains, chips, dents,
// relief, size, resolution (0 chooses), separate_layers, overwrite. What is left out keeps its last value.
Result wearPrepare(const nlohmann::json& request, std::shared_ptr<WearJob>& job, nlohmann::json& out); // main thread
Result wearCompute(WearJob& job);                                                                     // any thread, seconds
Result wearCommit(WearJob& job, nlohmann::json& out);                                                 // main thread; one undo step

Result wearGet(const std::string& object, nlohmann::json& out);                  // main thread
Result wearClear(const std::string& object, bool overwrite, nlohmann::json& out); // main thread; one undo step
Result wearPresets(nlohmann::json& out);
// 0 not worn, 1 worn, 2 its shape was edited afterwards. Unlike wearGet it never reads the painted
// pixels, which are hundreds of megabytes at 2K. `settings` stays as it is when the object is not worn.
int wearState(const std::string& object, nlohmann::json* settings = nullptr); // main thread
uint64_t wearRevision(); // another value when any object was worn, cleared, undone or loaded; main thread

// For the model text tools: the mesh before it was worn, or null when it is not worn.
std::shared_ptr<DNA::GeometryDetail> wearBase(const TriangleMesh& mesh);
// Why a new shape cannot take over the wear without losing somebody's painting. Empty when it can.
std::string wearRebaseProblem(const std::string& object);
// Puts a new shape under the wear and applies it again, in one undo step.
Result wearRebase(const std::string& object, std::shared_ptr<DNA::GeometryDetail> base, bool overwrite, nlohmann::json& out);

// Greyscale edge ("edge_wear") or dirt ("dirt") mask of one material, top row first.
Result wearMask(const std::string& object, int material, const std::string& kind, uint32_t seed, int size, std::vector<uint8_t>& out); // main thread

} // namespace rtapi

// Keeps the settings and the untouched mesh in the project file. Called by ProjectManager; Studio only.
namespace WearScene {
void clear();
void saveMesh(nlohmann::json& records, std::size_t ordinal, const TriangleMesh& mesh);
void loadMesh(const nlohmann::json& records, std::size_t ordinal, const TriangleMesh& mesh);
} // namespace WearScene
