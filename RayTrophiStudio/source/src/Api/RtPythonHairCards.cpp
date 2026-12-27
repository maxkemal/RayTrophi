#include "RtPythonHairCards.h"
#include "Api/RtApiGameFur.h"
#include "Api/RtApiHairCards.h"
#include <stdexcept>
#include <pybind11/stl.h>
namespace py = pybind11;
namespace rtpy {
void registerHairCardBindings(py::module_& hair) {
    hair.def("bake_cards", [](const std::string& name, const std::string& object, int cards, int segments, int tiles,
                              int tile_width, float width_scale, float variation, bool hide_groom,
                              bool undercoat, bool lods, const std::vector<int>& lod_cards) {
        rtapi::HairCardsRequest request{name, object, cards, segments, tiles, tile_width, width_scale, variation, hide_groom, undercoat, lods, lod_cards};
        nlohmann::json out;
        const auto r = rtapi::bakeHairCards(request, out);
        if (!r.ok) throw std::runtime_error(r.error);
        return py::module_::import("json").attr("loads")(out.dump());
    }, "Bake a groom into a textured card mesh for games",
       py::arg("name"), py::arg("object") = "", py::arg("cards") = 600, py::arg("segments") = 6, py::arg("tiles") = 8,
       py::arg("tile_width") = 64, py::arg("width_scale") = 1.15f, py::arg("variation") = 0.2f, py::arg("hide_groom") = true,
       py::arg("undercoat") = false, py::arg("lods") = false, py::arg("lod_cards") = std::vector<int>{});

    hair.def("bake_game_fur", [](const std::string& character, const std::string& quality,
                                 int resolution, bool lods, bool hide_groom) {
        rtapi::GameFurRequest request{character, quality, resolution, lods, hide_groom};
        nlohmann::json out;
        const auto r = rtapi::bakeGameFur(request, out);
        if (!r.ok) throw std::runtime_error(r.error);
        return py::module_::import("json").attr("loads")(out.dump());
    }, "Unwrap body, bake 3D LIC skin textures, and generate fringed fur strips + whiskers",
       py::arg("character"), py::arg("quality") = "light", py::arg("resolution") = 2048,
       py::arg("lods") = true, py::arg("hide_groom") = true);
}
} // namespace rtpy
