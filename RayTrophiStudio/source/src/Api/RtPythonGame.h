#pragma once
#include <pybind11/pybind11.h>
namespace rtpy {
void registerGameBindings(pybind11::module_ &module);
void registerSceneAuthoringBindings(pybind11::module_& scene);
void registerNodeAuthoringBindings(pybind11::module_& nodes);
void registerSimulationAuthoringBindings(pybind11::module_& sim);
}
