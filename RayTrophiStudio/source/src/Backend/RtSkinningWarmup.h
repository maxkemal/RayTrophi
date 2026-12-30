#pragma once
// An RTP can be opened straight into Material: the RT adapter may restore its
// skinned BLASes before its first RT image or ray-tracing pipeline exists.
// Initialize only the compute pass for that device; never create RT images,
// trace pipelines, hair BLASes or a second pose submission from this hook.
#include "Platform/Platform.h"
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace VulkanRT::RtSkinningWarmup {
inline const std::string& shaderDirectory() {
    // Same resolution order as the progressive RT renderer, cached once.
    static const std::string dir=[] {
        std::error_code ec;
        for (const char* candidate : {"shaders","source/shaders","../shaders"})
            if (std::filesystem::exists(std::filesystem::path(candidate)/"raygen.spv", ec))
                return std::string(candidate);
        const auto exe=Platform::executableDir();
        return exe.empty()?std::string("../shaders"):(exe/"shaders").string();
    }();
    return dir;
}
enum class Status { Idle, Ready, Created, Missing, Failed };

template<class Device>
Status ensure(Device& device, const std::string& dir) {
    if (device.hasSkinningPipeline()) return Status::Ready; // do not recreate live sets
    device.shapeShaderPath=dir+"/mesh_shapes.spv";
    std::ifstream file(dir+"/skinning.spv",std::ios::binary|std::ios::ate);
    if (!file) return Status::Missing;
    const auto n=static_cast<std::streamoff>(file.tellg());
    if (n<20 || n%4 || n>1024*1024) return Status::Failed;
    std::vector<uint32_t> code(static_cast<size_t>(n)/4);
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(code.data()),n) || code[0]!=0x07230203u)
        return Status::Failed;
    return device.createSkinningPipeline(code)?Status::Created:Status::Failed;
}
template<class Device>
Status beforeSkinnedBatch(Device& device) {
    if (device.hasSkinningPipeline()) return Status::Ready;
    if (std::none_of(device.m_blasList.begin(),device.m_blasList.end(),
                     [](const auto& b){return b.hasSkinning;})) return Status::Idle;
    return ensure(device,shaderDirectory());
}
} // namespace VulkanRT::RtSkinningWarmup
