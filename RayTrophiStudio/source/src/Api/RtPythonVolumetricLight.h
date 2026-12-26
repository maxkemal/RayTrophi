#pragma once
#include <pybind11/pybind11.h>
namespace rtpy {
void registerVolumetricLightBindings(pybind11::module_& volume);
}
