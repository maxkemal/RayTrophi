#pragma once

#include "AuthoringKit.h"

namespace Fauna::Authoring {

// Transient correspondence for the generated surface. Only region names, UV coordinates
// and local-frame values go into the portable edit document.
struct EditSurface {
    CreatureSource source;
    std::array<std::vector<std::string>, 3> regions;
    nlohmann::json layout;
};

bool makeEditSurface(const CreatureSource& generated, const std::string& plan,
                     EditSurface& out, std::string& error);
bool captureSculpt(const EditSurface& base, std::span<const Kit::Point> positions,
                   nlohmann::json& edits, std::string& error);
bool compatibleAtlas(const nlohmann::json& stored, const nlohmann::json& generated);
const nlohmann::json* activeEdits(const nlohmann::json& document,
                                  const nlohmann::json& layout, std::string& error);
bool applySculpt(EditSurface& surface, const nlohmann::json& edits,
                 std::vector<std::string>& warnings, std::string& error);

} // namespace Fauna::Authoring
