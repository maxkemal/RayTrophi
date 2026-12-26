#pragma once
/*
* RtApiMaterial.h - rtapi facade, material parameters and material assets.
* One of the domain slices RtApi.h was split into (docs/dev/RTAPI_HEADER_SPLIT.md):
* include only the slices you use; add new capabilities to their own slice, never
* to a catch-all header. Rules for every function: see Api/RtApiCore.h.
*/
#include "Api/RtApiResult.h"
#include "Vec3.h"
#include "json.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace rtapi {

Result materialMemory(nlohmann::json& out);
Result purgeUnusedMaterials(bool dryRun, nlohmann::json& out,
                            const nlohmann::json* expected = nullptr);

// ---------------------------------------------------------------------------
// Material parameters (undoable). An object may use more than one material;
// setters update every distinct Principled BSDF material assigned to that
// flat mesh. Shared materials retain their normal shared-material semantics.
// Supported color parameters: base_color, emission,
//   resin_color, resin_dirt_color, dust_color_a, dust_color_b.
// Supported scalar parameters: roughness, metallic, specular,
// emission_strength, transmission, ior, opacity,
//   bubble_ior, bubble_film,
//   resin_density, resin_roughness, resin_inclusion, resin_dirt,
//   resin_inclusion_scale, resin_shard, resin_shard_hue.
// Booleans ride the scalar (>0.5 = true): is_bubble, resin_object_space.
// Enums ride the scalar (rounded): dust_style (0..3), shard_shape (0..1).
//
// Names match the .rtp serializer keys (MaterialNodesV2.h) so a save file and
// a script speak the same vocabulary. NOTE resin_density is the field the
// shaders call transmission_density — it is the resin COAT thickness on the
// resin path and the interior depth on the glass path.
//
// The thin-shell (is_bubble) and resin parameters also drive the fluid
// ISOSURFACE when a material is bound to a grid domain's fluid surface, so
// these are what a script needs to exercise volume_closesthit.rchit's
// thin-shell and resin branches.
// ---------------------------------------------------------------------------
struct MaterialParamValue {
    bool is_color = false;
    float scalar = 0.0f;
    Vec3 color;
};

Result getMaterialParam(const std::string& object_name, const std::string& param,
                        MaterialParamValue& out);
Result setMaterialParam(const std::string& object_name, const std::string& param,
                        float value);
Result setMaterialParam(const std::string& object_name, const std::string& param,
                        const Vec3& value);
// ---------------------------------------------------------------------------
// Material assets (Faz 5.5a, implemented in RtApiMaterial.cpp). The functions
// above edit parameters through an OBJECT; these manage the assets themselves,
// which is what lets a script build a look from scratch. Materials are addressed
// by name — MaterialManager keeps Material::materialName and its registry key
// identical, so the name is a stable handle for the asset's lifetime.
//
// createMaterial may adjust the requested name to keep it unique; the name that
// was actually registered comes back in out_name. assignMaterial replaces the
// object's WHOLE material assignment (every slot), which is the useful primitive
// for scripted look-building. Not undoable — bulk authoring, like mesh writes.
//
// Texture slots: base_color | roughness | metallic | normal | emission |
// opacity | specular | transmission | height. Principled BSDF only.
// ---------------------------------------------------------------------------
struct MaterialInfo {
    uint16_t id = 0;
    std::string name;
    std::string type;   // "principled" | "volumetric" | "other"
};

std::vector<MaterialInfo> listMaterials();
Result getMaterial(const std::string& name, MaterialInfo& out);
Result createMaterial(const std::string& type, const std::string& requested_name,
                      std::string& out_name, const std::string& clone_from = "");
std::vector<std::string> objectMaterials(const std::string& object_name);
Result assignMaterial(const std::string& object_name, const std::string& material_name,
                      const std::string& source_material_name = "");
Result setMaterialTexture(const std::string& material_name, const std::string& slot,
                          const std::string& filepath);
Result clearMaterialTexture(const std::string& material_name, const std::string& slot);
// One populated texture slot and the IDENTITY of the texture bound to it.
// The identity matters on its own: two materials that report the same texture
// name ARE sharing one decoded image. That is legitimate for a reused map and a
// defect when the two materials came from different source files -- which is how
// an import-time cache-key collision presents, and it is invisible if the readback
// only says "this slot has something in it".
struct MaterialTextureBinding {
    std::string slot;     // base_color | roughness | ... (see materialTextureSlots)
    std::string texture;  // Texture::name — a file path, or an "embedded_..." cache key
};
std::vector<MaterialTextureBinding> materialTextureSlots(const std::string& material_name);

// getMaterialParam/setMaterialParam above edit through an OBJECT: every
// Principled BSDF the object's flat meshes reference gets the same value,
// which is wrong the moment one object carries several DIFFERENT materials
// (a menu carafe's glass body + brass cap + rubber foot are one flat mesh,
// three materials — object.set would smear "transmission=1" onto the cap and
// foot too). These two edit exactly one material asset, by name, the same way
// setMaterialTexture already does, and touch nothing else that happens to
// share the object. Not undoable, matching the other asset calls in this file.
// Same param vocabulary as object-scoped get/set (see the comment above
// MaterialParamValue).
// Named ...ByName (not an overload of the object-scoped pair above): the
// object-scoped setMaterialParam(object_name, param, float) already claims
// that exact signature, and C++ cannot overload on a parameter's NAME, only
// its type — object_name and material_name are both std::string.
Result getMaterialParamByName(const std::string& material_name, const std::string& param,
                              MaterialParamValue& out);
Result setMaterialParamByName(const std::string& material_name, const std::string& param, float value);
Result setMaterialParamByName(const std::string& material_name, const std::string& param, const Vec3& value);

} // namespace rtapi
