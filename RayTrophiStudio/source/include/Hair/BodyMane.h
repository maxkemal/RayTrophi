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
 * @brief Creates a separate `<base_groom_name>_mane` groom when the bound `_Body`
 * mesh belongs to a species with a `"mane"` definition (e.g. horse, red_deer).
 */
void maybeCreateBodyManeGroom(UIContext& ctx,
                              const std::string& mesh_name,
                              const std::string& base_groom_name,
                              const HairGenerationParams& base_params,
                              const std::vector<std::shared_ptr<Triangle>>& triangles,
                              std::vector<HairGroom>* out_created);

} // namespace Hair
