#pragma once

#include <memory>
#include <string>
#include <vector>

struct UIContext;
class Triangle;

namespace Hair {
struct HairGenerationParams;
struct HairGroom;

/**
 * Create native long-hair grooms for species with a mane definition. The horse
 * cinematic path separates mane/forelock/tail; game keeps one card budget.
 * Pass false when the base coat was not just created (do not change an authored material).
 */
void maybeCreateBodyManeGroom(UIContext& ctx,
                              const std::string& mesh_name,
                              const std::string& base_groom_name,
                              const HairGenerationParams& base_params,
                              const std::vector<std::shared_ptr<Triangle>>& triangles,
                              std::vector<HairGroom>* out_created,
                              bool initialize_created_coat = true);

} // namespace Hair
