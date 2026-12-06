#pragma once

#if defined(_WIN32) && !defined(RT_PLAYER)
#include <filesystem>
#include <string>
#include <string_view>

namespace rtapi::package {

struct ProcessResult {
    unsigned long exit_code = 1;
    std::string log;
};

std::filesystem::path locateScript(const std::filesystem::path &leaf);
// Arguments are supplied by the local package services; external values are JSON input.
ProcessResult runScript(const std::filesystem::path &script, const std::wstring &arguments,
                        std::string_view input = {});

} // namespace rtapi::package
#endif
