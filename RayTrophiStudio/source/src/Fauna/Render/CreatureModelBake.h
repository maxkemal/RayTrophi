#pragma once
#include "Fauna/CreatureModel.h"
#include "CreatureInstances.h"

namespace Fauna {
struct ModelSpec;
namespace Render {
// The first six words are the header of FaunaTable in fauna_model.glsl.
struct ModelBake {
    CreatureModel model;
    std::string error;
    std::string cache = "bypass";
    bool skeletal = false;
    float radius = 0;
    float maxFur = 0;
    std::vector<uint32_t> poseWords;
    uint64_t sourcePoseBytes = 0;
    float maxErrorM = 0, footErrorM = 0;
    std::vector<ModelBake> levels;
    uint64_t localBytes() const;
    uint64_t byteSize() const;
    uint64_t offset(unsigned level) const;
    // Empty when every offset, index and frame in the table stays inside it.
    std::string addressError() const;
    uint32_t corners(unsigned level) const;
    void pack(void* mapped) const;
};
ModelBake bakeModelAsset(const ModelSpec& spec, CreatureKind kind);
} // namespace Render
} // namespace Fauna
