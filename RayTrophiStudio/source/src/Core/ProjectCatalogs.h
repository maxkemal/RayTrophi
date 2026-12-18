#pragma once

#include "globals.h"
#include "json.hpp"
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace AppRuntime {

// Use the project's registry on Save As. A normal save only fills missing
// files, so game-specific translations survive Studio updates and re-saves.
inline void seedProjectCatalogs(const std::filesystem::path& project,
                                const std::filesystem::path& previous) {
    namespace fs = std::filesystem;
    try {
        const auto target = project.parent_path() / "assets/i18n";
        std::vector<fs::path> roots{target};
        if (!previous.empty()) {
            roots.push_back(previous.parent_path() / "assets/i18n");
        }
        roots.emplace_back("assets/i18n");
        roots.emplace_back("../../RayTrophiStudio/assets/i18n");
        const auto locate = [&](const fs::path& name) -> fs::path {
            for (const auto& root : roots) {
                if (fs::is_regular_file(root / name)) {
                    return root / name;
                }
            }
            throw std::runtime_error("Missing catalog " + name.string());
        };
        const auto manifest = locate("locales.json");
        std::ifstream stream(manifest, std::ios::binary);
        const auto registry = nlohmann::json::parse(stream);
        const auto& entries = registry.at("locales");
        if (!entries.is_array() || entries.empty()) {
            throw std::runtime_error("Invalid locales.json");
        }
        std::vector<fs::path> files;
        for (const auto& entry : entries) {
            const auto code = entry.at("code").get<std::string>();
            const auto invalid = code.find_first_not_of("abcdefghijklmnopqrstuvwxyz-");
            if (code.empty() || code == "locales" || invalid != std::string::npos) {
                throw std::runtime_error("Invalid locale code");
            }
            files.push_back(locate(code + ".json"));
        }
        // Publish the registry last. Never overwrite an existing translation.
        files.push_back(manifest);
        fs::create_directories(target);
        for (const auto& file : files) {
            const auto destination = target / file.filename();
            if (!fs::exists(destination)) {
                fs::copy_file(file, destination, fs::copy_options::skip_existing);
            }
        }
    } catch (const std::exception& error) {
        // The RTP has already committed. Report optional asset failures separately.
        SCENE_LOG_WARN(std::string("[Project] Cannot seed assets/i18n: ") + error.what());
    }
}

} // namespace AppRuntime
