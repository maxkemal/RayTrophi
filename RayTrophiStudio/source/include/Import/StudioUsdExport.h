#pragma once
#include "Api/RtApiResult.h"
#include <string>
struct UIContext;

namespace StudioUsd {
// Studio main thread only. The result is JSON shared by menu, IPC and Python.
rtapi::Result exportScene(UIContext& ctx, const std::string& path, bool overwrite,
                          std::string& result);
void exportMenu(UIContext& ctx);
}
