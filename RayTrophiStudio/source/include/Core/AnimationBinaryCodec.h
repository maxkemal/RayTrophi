#pragma once

#include "Animation/AnimationData.h"
#include "json.hpp"
#include "simdjson.h"

#include <cstddef>
#include <istream>
#include <memory>
#include <ostream>
#include <string>
#include <vector>

struct SceneData;

namespace RayTrophi::Core {

// Serializes SceneData::animationDataList into a compact binary RTAN v1 chunk
// (optionally zlib/deflate compressed via miniz) appended to bin_out.
// Populates out_meta with the JSON descriptor stored in the .rtp file.
bool writeAnimationDataListBinary(
    std::ostream& bin_out,
    const std::vector<std::shared_ptr<AnimationData>>& animation_list,
    nlohmann::json& out_meta,
    std::string& out_error);

// Reads an RTAN v1 binary chunk described by meta_obj from mapped_bin_data (zero-copy
// when non-null) or bin_in (stream fallback), inflates if compressed, validates IK
// channels against scene, and populates out_list.
bool readAnimationDataListBinary(
    const char* mapped_bin_data,
    size_t mapped_bin_size,
    std::istream& bin_in,
    const simdjson::dom::object& meta_obj,
    const SceneData& scene,
    std::vector<std::shared_ptr<AnimationData>>& out_list,
    std::string& out_error);

// Fast direct simdjson reader for legacy .rtp projects that store animationDataList
// as JSON. Avoids the expensive sjsonToNlohmann (minify + re-parse) round-trip.
bool readAnimationDataListLegacySimdJson(
    const simdjson::dom::array& adl_arr,
    const SceneData& scene,
    std::vector<std::shared_ptr<AnimationData>>& out_list,
    std::string& out_error);

} // namespace RayTrophi::Core
