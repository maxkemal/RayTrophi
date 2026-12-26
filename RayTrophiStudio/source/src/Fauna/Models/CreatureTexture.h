#pragma once

#include "cgltf.h"

#include <string>
#include <cstdint>
#include <vector>

namespace Fauna {

// CPU material sampler used while preparing creature materials. UVs follow
// glTF's convention: (0, 0) addresses the upper-left texel and V increases
// down the image. RGB samples returned by tint are linear; data maps stay linear.
class CreatureTexture {
public:
    CreatureTexture();

    void load(const cgltf_primitive& primitive, const std::string& modelPath,
              const cgltf_texture_view* dataMap = nullptr);
    uint32_t appendMips(std::vector<uint32_t>& words, bool srgb) const;
    void tint(float* rgba, const float* uv) const;

private:
    std::vector<float> pixels_;
    int width_ = 1;
    int height_ = 1;
    cgltf_wrap_mode wrapS_ = cgltf_wrap_mode_repeat;
    cgltf_wrap_mode wrapT_ = cgltf_wrap_mode_repeat;
};

} // namespace Fauna
