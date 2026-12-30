#pragma once
// Cold Vulkan devices (RT and raster own separate VkDevices) must have the
// same LUT generator, even when the first consumer is a world sync rather
// than renderProgressive(). This module never initializes clouds, froxel,
// RT pipelines or swapchain state.
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace Backend::AtmosphereLutWarmup {
enum class Status { Ready, Created, AlreadyAttempted, Missing, Failed };

template<class Device>
Status ensure(Device& device, bool& attempted, const std::string& shaderDir) {
    if (device.hasAtmosphereLUTPipeline()) return Status::Ready;
    if (attempted) return Status::AlreadyAttempted;
    attempted=true;
    std::ifstream file(shaderDir+"/atmosphere_lut.spv", std::ios::binary|std::ios::ate);
    if (!file) return Status::Missing;
    const auto bytes=static_cast<std::streamoff>(file.tellg());
    if(bytes<20 || bytes%4 || bytes>1024*1024) return Status::Failed;
    std::vector<uint32_t> spv(static_cast<size_t>(bytes)/4);
    file.seekg(0);
    if(!file.read(reinterpret_cast<char*>(spv.data()),bytes) || spv[0]!=0x07230203u)
        return Status::Failed;
    return device.createAtmosphereLUTPipeline(spv)?Status::Created:Status::Failed;
}
} // namespace Backend::AtmosphereLutWarmup
