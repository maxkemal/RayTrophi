#include "RtPythonHairCards.h"
#include "Api/RtApiHairCards.h"
#include <stdexcept>
namespace py = pybind11;
namespace rtpy {
void registerHairCardBindings(py::module_& hair) {
    hair.def("bake_cards", [](const std::string& name, const std::string& object, int cards, int segments, int tiles,
                              int tile_width, float width_scale, float variation, bool hide_groom) {
        const rtapi::HairCardsRequest request{name, object, cards, segments, tiles, tile_width, width_scale, variation, hide_groom};
        nlohmann::json out;
        const auto r = rtapi::bakeHairCards(request, out);
        if (!r.ok) throw std::runtime_error(r.error);
        return py::module_::import("json").attr("loads")(out.dump());
    }, "Bake a groom into a textured card mesh for games",
       py::arg("name"), py::arg("object") = "", py::arg("cards") = 600, py::arg("segments") = 6, py::arg("tiles") = 8,
       py::arg("tile_width") = 64, py::arg("width_scale") = 1.15f, py::arg("variation") = 0.2f, py::arg("hide_groom") = true);
}
} // namespace rtpy
