#pragma once

#include <pybind11/pybind11.h>

namespace rtpy {

void registerBoneAttachmentBindings(pybind11::module_& anim);

} // namespace rtpy
