#pragma once

#include <pybind11/pybind11.h>

namespace rtpy {

void registerPhysicalAnimationBindings(pybind11::module_& anim);

} // namespace rtpy
