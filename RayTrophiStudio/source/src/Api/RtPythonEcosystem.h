#pragma once
#include <pybind11/pybind11.h>
namespace rtpy {
void registerEcosystemBindings(pybind11::module_& ecosystem);
}
