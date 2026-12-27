#pragma once

#include <pybind11/pybind11.h>

namespace rtpy {

void registerPhysicalAnimationBindings(pybind11::module_& anim);
void registerFaceMotionBindings(pybind11::module_& rig);

} // namespace rtpy
