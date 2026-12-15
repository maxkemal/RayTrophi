#pragma once
// Hot reload of the cloud compute pipelines from the .spv files on disk.
//
// Why it exists (2026-12-15): weather advects with the wind, so the rain area
// above the camera changes within minutes. A shader A/B across a Player
// RESTART measured a different sky each time (the same "rain, no storm" case
// read 1.06 ms in one session and 2.72 ms in the next). Before/after has to
// be measured in ONE session: reload, measure, reload the old .spv, measure.
//
// Only pipelines whose layout and descriptor sets are created separately from
// the module can be swapped in place: the shader must keep its bindings and
// push-constant block. A changed interface fails at draw time, not here.

#include <string>
#include <vector>

namespace Backend {
class IBackend;

// Shader names (file stem in the shader directory) reloadCloudShaders accepts.
const std::vector<std::string>& cloudReloadableShaders();

struct CloudShaderReloadReport {
    std::vector<std::string> reloaded;   // "name" once per device it was swapped on
    std::vector<std::string> skipped;    // "name: reason" (pipeline never created on that device)
    int devices = 0;                     // distinct Vulkan devices visited
};

// Waits for each device to go idle, rebuilds every named pipeline from
// `shaderDir/<name>.spv` and swaps it in. A module that fails to build leaves
// the old pipeline in place and fails the call. Unknown names fail before any
// device is touched.
bool reloadCloudShaders(const std::vector<IBackend*>& backends, const std::string& shaderDir,
                        const std::vector<std::string>& names, CloudShaderReloadReport& out,
                        std::string& error);
} // namespace Backend
