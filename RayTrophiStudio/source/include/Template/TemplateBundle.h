#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace raytrophi::templates {

struct TemplateBundleResult {
    std::filesystem::path startup;
    std::vector<std::string> scenes;
};

bool validateTemplateBundle(const std::filesystem::path &source, std::string &error);
bool createTemplateBundle(const std::filesystem::path &source,
                          const std::filesystem::path &destination,
                          TemplateBundleResult &result, std::string &error);

} // namespace raytrophi::templates
