/*
* RtPch.h - precompiled header (force-included into every first-party C++ TU
* of the x64 configurations; see RayTrophiStudio.vcxproj).
*
* ONLY stable standard-library headers belong here. Never add project headers
* (an RtApi slice, Vec3.h, scene types ...): a header in the PCH rebuilds every
* TU when it changes, which is exactly what docs/dev/RTAPI_HEADER_SPLIT.md
* removed. Also keep out anything configured by macros before inclusion
* (Vulkan, ImGui, windows.h, json.hpp - two copies exist, Python/pybind11).
*
* Files compiled with their own options (ExceptionHandling=Sync, third-party,
* C sources) do not use the PCH and define RT_PCH_SKIP so this body is empty
* for them. A file must still include what it uses: the Android Player build
* has no PCH.
*/
#pragma once
#if defined(__cplusplus) && !defined(RT_PCH_SKIP)
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#endif
