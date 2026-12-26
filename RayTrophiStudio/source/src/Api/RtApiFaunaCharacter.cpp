#include "Api/RtApiFaunaAuthor.h"
#include "RtApiInternal.h"
#include "Animation/RigAnatomy.h"
#include "../Fauna/Authoring/AuthorPreview.h"
#include "../Fauna/Authoring/RecipeBake.h"
#include "ProjectManager.h"
#include "../Fauna/Authoring/CreatureEditLayer.h"
#include "TriangleMesh.h"

extern bool g_dense_mesh_as_hittable;

#include <cstring>
#include <map>
#include <set>
#include <sstream>
#include "Triangle.h"
#include "Paint/MeshPaintAdapter.h"
#include "stb_image.h"

namespace rtapi {
namespace {
using namespace Fauna::Authoring;
using Json = nlohmann::json;

bool mapAnatomy(const Draft &draft, const RayTrophi::NodeHierarchy &hierarchy,
                RigAuthoring::RigAnatomy &anatomy, std::string &error) {
    const bool insect = draft.recipe.plan == BodyPlan::Arthropod;
    anatomy.family = insect ? "insect" : "quadruped";
    std::map<std::string, std::string> names, roles;
    for (const auto &node : hierarchy.nodes) {
        names.emplace(node.name, node.uniqueName);
    }
    for (const auto &j : draft.source.joints) {
        if (j.role.empty()) {
            continue;
        }
        const auto found = names.find(j.name);
        if (found == names.end()) {
            error = "missing joint: " + j.name;
            return false;
        }
        anatomy.roles.push_back({j.role, found->second});
        roles.emplace(j.role, found->second);
    }
    for (const auto &[role, bone] : roles) {
        if (role.starts_with("left_")) {
            const auto other = roles.find("right_" + role.substr(5));
            if (other != roles.end()) {
                anatomy.symmetry.push_back({bone, other->second});
            }
        }
        const std::string suffix = insect ? ".tarsus" : ".paw";
        if (!role.ends_with(suffix)) {
            continue;
        }
        const auto prefix = role.substr(0, role.size() - suffix.size());
        const auto upper = roles.find(prefix + (insect ? ".femur" : ".upper"));
        const auto lower = roles.find(prefix + (insect ? ".tibia" : ".lower"));
        if (upper == roles.end() || lower == roles.end()) {
            error = "incomplete leg: " + prefix;
            return false;
        }
        RigAuthoring::RigChain chain{prefix, {upper->second, lower->second, bone}};
        if (auto tip = roles.find(prefix + ".paw_tip"); tip != roles.end()) {
            chain.bones.push_back(tip->second);
        }
        anatomy.chains.push_back(std::move(chain));
        // Numbered insect legs do not end in "_leg", so use the same two-bone
        // control definition directly and validate it against the imported hierarchy.
        anatomy.controls.push_back({prefix, upper->second, lower->second, bone});
    }
    if (anatomy.controls.empty()) {
        error = "character: no supported leg chain";
        return false;
    }
    return RigAuthoring::validateRigAnatomy(anatomy, hierarchy, error) &&
           RigAuthoring::validateIKControls(anatomy.controls, hierarchy, error);
}

struct EditBinding {
    std::weak_ptr<TriangleMesh> mesh;
    Json recipe;
    Json retained;
};

// Weak ownership prevents a deleted scene object from being reused by name.
std::map<std::string, EditBinding> bindings;

using Stack = Paint::PaintLayerStack;

Json encodePaint(const Stack& stack) {
    Json meta;
    std::ostringstream stream;
    stack.serialize(meta, stream);
    constexpr char digits[] = "0123456789abcdef";
    std::string hex;
    for (unsigned char byte : stream.str()) {
        hex += digits[byte >> 4];
        hex += digits[byte & 15];
    }
    meta["png"] = std::move(hex);
    return meta;
}

bool decodePaint(const Json& meta, Stack& stack) {
    const auto& hex = meta.at("png").get_ref<const std::string&>();
    const int size = meta.at("width").get<int>();
    const auto& layers = meta.at("layers");
    if (size < 1 || size > 8192 || meta.at("height") != size ||
        !layers.is_array() || layers.empty() || layers.size() > 256 ||
        hex.size() % 2 || hex.size() > 128 * 1024 * 1024) {
        return false;
    }
    std::string bytes;
    bytes.reserve(hex.size() / 2);
    int value = 0;
    for (size_t i = 0; i < hex.size(); ++i) {
        char c = hex[i];
        int digit = c >= '0' && c <= '9' ? c - '0' :
                    c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
        if (digit < 0) {
            return false;
        }
        value = (value & 15) * 16 + digit;
        if (i % 2) {
            bytes.push_back(char(value));
        }
    }
    size_t pixels = 0, cursor = 0;
    std::set<unsigned> ids;
    for (const auto& layer : layers) {
        unsigned id = layer.at("id").get<unsigned>();
        if (!layer.at("blend_mode").is_number_integer() ||
            layer.at("blend_mode") < 0 || layer.at("blend_mode") > 4 ||
            !layer.at("opacity").is_number() || layer.at("opacity") < 0 ||
            layer.at("opacity") > 1 || !ids.insert(id).second || id >= meta.at("next_id").get<unsigned>() ||
            !layer.at("pixel_channels").is_array()) {
            return false;
        }
        std::set<unsigned> seen;
        for (const auto& entry : layer.at("pixel_channels")) {
            const auto length = entry.at("size").get<size_t>();
            const auto ch = entry.at("ch").get<unsigned>();
            pixels += size_t(size) * size;
            if (ch >= Paint::kPaintChannelCount || !seen.insert(ch).second ||
                pixels > 128 * 1024 * 1024 || entry.at("offset") != cursor ||
                length < 33 || length > bytes.size() - cursor) {
                return false;
            }
            const auto* png = reinterpret_cast<const unsigned char*>(bytes.data() + cursor);
            int w, h, n;
            if (std::memcmp(png, "\x89PNG\r\n\x1a\n", 8) ||
                !stbi_info_from_memory(png, int(length), &w, &h, &n) ||
                w != size || h != size || n != 4) {
                return false;
            }
            cursor += length;
        }
    }
    if (cursor != bytes.size()) {
        return false;
    }
    std::istringstream stream(bytes);
    stack.deserialize(meta, stream);
    for (int i = 0; i < stack.layerCount(); ++i) {
        for (const auto& entry : layers[i].at("pixel_channels")) {
            const auto ch = entry.at("ch").get<unsigned>();
            if (stack.layerAt(i)->channel_pixels[ch].size() != size_t(size) * size) {
                return false;
            }
        }
    }
    return true;
}

Result prepareEdits(const Draft& draft, const Json& document, EditSurface& surface,
                    Stack& stack, std::vector<std::string>& warnings) {
    std::string error;
    if (!makeEditSurface(draft.source, planNames[size_t(draft.recipe.plan)], surface, error)) {
        return Result::fail(error);
    }
    const auto* active = activeEdits(document, surface.layout, error);
    if (!active) {
        return Result::fail(error);
    }
    if (!applySculpt(surface, *active, warnings, error)) {
        return Result::fail(error);
    }
    if (active->contains("paint")) {
        if (!compatibleAtlas(active->at("layout"), surface.layout)) {
            warnings.push_back("paint: retained, UV layout changed");
        } else if (!decodePaint(active->at("paint"), stack)) {
            return Result::fail("paint: invalid layer data or size limit exceeded");
        } else if (active->at("layout") != surface.layout &&
                   stack.anyLayerHasPixels(Paint::PaintChannel::BaseColor)) {
            // Only seed the previously vacant quadrant. Preserve all painted body pixels.
            auto& pixels = stack.layerAt(0)->ensurePixels(Paint::PaintChannel::BaseColor);
            const auto& atlas = surface.source.images.front();
            const unsigned w = stack.width();
            for (unsigned y = w / 2; y < w; ++y) {
                for (unsigned x = w / 2; x < w; ++x) {
                    const auto* p = &atlas.rgba[4 * ((y * atlas.height / w) * atlas.width +
                                                     x * atlas.width / w)];
                    pixels[y * w + x] = CompactVec4(p[0], p[1], p[2], p[3]);
                }
            }
        }
    }
    return Result::success();
}

std::string stackKey(const TriangleMesh& mesh, uint16_t material) {
    return mesh.nodeName + "#" + std::to_string(material);
}

Result addCreature(const Json& request, Json& out, bool editable, const Json* edits = nullptr) {
    if (!g_ctx || renderJobActive()) {
        return Result::fail("character: scene unavailable or locked");
    }
    if (!request.is_object() || request.size() != 1 || !request.contains("recipe")) {
        return Result::fail("character: expected recipe only");
    }
    std::shared_ptr<const Draft> draft;
    if (auto r = buildDraft(request.at("recipe"), draft); !r) {
        return r;
    }
    if (editable && !g_dense_mesh_as_hittable) {
        return Result::fail("editable: enable flat mesh import");
    }
    const bool rig = draft->recipe.plan == BodyPlan::Quadruped ||
                     draft->recipe.plan == BodyPlan::Arthropod;
    if (!editable && !rig) {
        return Result::fail("character: expected a quadruped or arthropod");
    }
    std::string path, error;
    RayTrophi::NodeHierarchy check;
    for (const auto &joint : draft->source.joints) {
        const auto *p = joint.position;
        check.addNode(joint.name, joint.name, Matrix4x4::translation(p[0], p[1], p[2]),
                      joint.parent);
    }
    RigAuthoring::RigAnatomy test;
    if (rig && !editable && !mapAnatomy(*draft, check, test, error)) {
        return Result::fail(error);
    }
    EditSurface surface;
    Stack stack;
    std::vector<std::string> warnings;
    if (edits) {
        if (auto r = prepareEdits(*draft, *edits, surface, stack, warnings); !r) {
            return r;
        }
    } else if (editable && !makeEditSurface(draft->source, planNames[size_t(draft->recipe.plan)],
                                     surface, error)) {
        return Result::fail(error);
    }
    RecipeFiles files;
    if (!files.stage(editable ? surface.source : draft->source, 0, path, error)) {
        return Result::fail(error);
    }
    auto &models = g_ctx->scene.importedModelContexts;
    const auto before = models.size();
    auto& objects = g_ctx->scene.world.objects;
    const auto start = objects.size();
    if (auto r = importModel(path); !r) {
        return r;
    }
    if (models.size() != before + 1) {
        return Result::fail("GLB imported but no unique character context was created");
    }
    auto &model = models.back();
    RigAuthoring::RigAnatomy anatomy;
    const bool mapped = rig && mapAnatomy(*draft, model.nodeHierarchy, anatomy, error);
    if (!mapped && !editable) {
        return Result::fail("GLB imported as " + model.importName +
                            " without rig controls: " + error);
    }
    if (mapped) {
        model.rigAnatomy = std::move(anatomy);
        ++model.rigRevision;
    }
    ProjectManager::getInstance().markModified();
    out = {{"character", model.importName},
           {"controls", model.rigAnatomy.controls.size()},
           {"roles", model.rigAnatomy.roles.size()},
           {"animated", model.hasAnimation}};
    if (editable) {
        std::shared_ptr<TriangleMesh> mesh;
        for (size_t i = start; i < objects.size(); ++i) {
            if (auto candidate = std::dynamic_pointer_cast<TriangleMesh>(objects[i])) {
                if (mesh) {
                    return Result::fail(model.importName + ": imported multiple flat meshes");
                }
                mesh = candidate;
            }
        }
        if (!mesh || !mesh->geometry || !mesh->geometry->get_uvs() ||
            !mesh->geometry->get_positions_orig() || !mesh->hasSkinWeights()) {
            return Result::fail(model.importName + ": imported without editable skin or UVs");
        }
        std::erase_if(bindings, [](const auto& entry) { return entry.second.mesh.expired(); });
        const auto* ids = mesh->geometry->get_attribute_data<uint16_t>("materialID");
        if (!ids || !mesh->num_vertices()) {
            return Result::fail(model.importName + ": missing material");
        }
        if (!stack.empty()) {
            // The existing paint adapter accepts a single hit as its material selector.
            Paint::MeshPaintAdapter adapter(&g_ctx->scene, std::make_shared<Triangle>(mesh, 0));
            if (!adapter.isValid()) {
                return Result::fail(model.importName + ": cannot restore paint");
            }
            adapter.ensureTextureSet(stack.width());
            for (unsigned i = 0; i < Paint::kPaintChannelCount; ++i) {
                const auto channel = Paint::PaintChannel(i);
                if (stack.anyLayerHasPixels(channel) && !adapter.assignTextureToChannel(channel)) {
                    return Result::fail(model.importName + ": cannot bind paint channel");
                }
            }
            g_ctx->scene.mesh_paint_layer_stacks[stackKey(*mesh, ids[0])] = std::move(stack);
            adapter.compositeAndUpload();
        }
        bindings[mesh->nodeName] = {mesh, recipeJson(draft->recipe),
                                    edits ? *edits : Json::object()};
        out["object"] = mesh->nodeName;
        out["vertices"] = mesh->num_vertices();
        out["triangles"] = mesh->num_triangles();
        out["material_id"] = ids[0];
        out["warnings"] = warnings;
    }
    return Result::success();
}
} // namespace

Result faunaAuthorAddCharacter(const Json& request, Json& out) {
    return addCreature(request, out, false);
}

Result faunaAuthorAddEditable(const Json& request, Json& out) {
    return addCreature(request, out, true);
}
Result faunaAuthorApplyEdits(const Json& request, Json& out) {
    if (!request.is_object() || request.size() != 2 || !request.contains("recipe") ||
        !request.contains("edits")) {
        return Result::fail("apply_edits: expected recipe and edits");
    }
    try {
        return addCreature({{"recipe", request.at("recipe")}}, out, true, &request.at("edits"));
    } catch (const std::exception& e) {
        return Result::fail(e.what());
    }
}

Result faunaAuthorCaptureEdits(const Json& request, Json& out) {
    if (!g_ctx || renderJobActive() || !request.is_object() || request.size() != 1 ||
        !request.contains("object") || !request.at("object").is_string()) {
        return Result::fail("capture_edits: expected object and unlocked scene");
    }
    auto it = bindings.find(request.at("object").get<std::string>());
    if (it == bindings.end()) {
        return Result::fail("capture_edits: expected a live add_editable or apply_edits object");
    }
    auto& binding = it->second;
    auto mesh = binding.mesh.lock();
    const auto& objects = g_ctx->scene.world.objects;
    if (!mesh || !mesh->geometry || mesh->nodeName != it->first ||
        std::find(objects.begin(), objects.end(), mesh) == objects.end()) {
        return Result::fail("capture_edits: object no longer in scene");
    }
    std::shared_ptr<const Draft> draft;
    if (auto r = buildDraft(binding.recipe, draft); !r) {
        return r;
    }
    EditSurface base;
    std::string error;
    if (!makeEditSurface(draft->source, planNames[size_t(draft->recipe.plan)], base, error)) {
        return Result::fail(error);
    }
    const auto& level = base.source.levels[0];
    const auto& geo = *mesh->geometry;
    const auto* p = geo.get_positions_orig();
    const auto* uv = geo.get_uvs();
    const auto* ids = geo.get_attribute_data<uint16_t>("materialID");
    if (!p || !uv || !ids || geo.get_positions_orig_count() != level.vertices.size() ||
        geo.get_core_attribute_count(DNA::Attr::UV) != level.vertices.size() ||
        geo.get_core_attribute_count(DNA::Attr::MaterialID) != level.vertices.size() ||
        mesh->num_vertices() != level.vertices.size() ||
        !std::equal(level.indices.begin(), level.indices.end(), geo.indices.begin(),
                    geo.indices.end())) {
        return Result::fail("capture_edits: topology changed");
    }
    std::vector<Kit::Point> points;
    for (size_t i = 0; i < level.vertices.size(); ++i) {
        const auto& v = level.vertices[i];
        if (std::abs(uv[i].x - v.uv[0]) > 1e-5f ||
            std::abs(uv[i].y - (1.f - v.uv[1])) > 1e-5f || ids[i] != ids[0]) {
            return Result::fail("capture_edits: UV or material layout changed");
        }
        points.push_back({p[i].x, p[i].y, p[i].z});
    }
    Json edits;
    std::vector<std::string> warnings;
    if (!captureSculpt(base, points, edits, error) ||
        !applySculpt(base, edits, warnings, error)) {
        return Result::fail(error);
    }
    float worst = 0;
    for (size_t i = 0; i < points.size(); ++i) {
        const auto* v = level.vertices[i].position;
        auto d = points[i] - Kit::Point{v[0], v[1], v[2]};
        worst = std::max(worst, std::sqrt(Kit::dot(d, d)) * 1000.f);
    }
    if (worst > .5f) {
        return Result::fail("capture_edits: ambiguous UV samples exceed 0.5 mm");
    }
    const auto& stacks = g_ctx->scene.mesh_paint_layer_stacks;
    auto paint = stacks.find(stackKey(*mesh, ids[0]));
    if (paint != stacks.end() && !paint->second.empty()) {
        const auto& original = paint->second;
        for (int i = 0; i < original.layerCount(); ++i) {
            const auto* layer = original.layerAt(i);
            for (const auto& channel : layer->channel_pixels) {
                if (!channel.empty() && (layer->width != original.width() ||
                    layer->height != original.height() ||
                    channel.size() != size_t(layer->width) * layer->height)) {
                    return Result::fail("capture_edits: inconsistent paint dimensions");
                }
            }
        }
        edits["paint"] = encodePaint(original);
        Stack check;
        if (!decodePaint(edits.at("paint"), check)) {
            return Result::fail("capture_edits: unsupported paint size or format");
        }
        static_assert(sizeof(CompactVec4) == 4);
        for (int i = 0; i < original.layerCount(); ++i) {
            for (unsigned c = 0; c < Paint::kPaintChannelCount; ++c) {
                const auto& a = original.layerAt(i)->channel_pixels[c];
                const auto& b = check.layerAt(i)->channel_pixels[c];
                if (a.size() != b.size() ||
                    (!a.empty() && std::memcmp(a.data(), b.data(), a.size() * 4))) {
                    return Result::fail("capture_edits: paint pixel mismatch");
                }
            }
        }
    }
    auto retain = [&](const Json& previous) {
        if (previous.at("layout") != base.layout) {
            auto copy = previous;
            copy.erase("retained");
            edits["retained"].push_back(std::move(copy));
            return;
        }
        for (const auto& [name, region] : previous.at("regions").items()) {
            if (!edits["regions"].contains(name)) {
                edits["regions"][name] = region;
                warnings.push_back(name + ": retained");
            }
        }
    };
    if (!binding.retained.empty()) {
        retain(binding.retained);
        if (binding.retained.contains("retained")) {
            for (const auto& old : binding.retained.at("retained")) {
                retain(old);
            }
        }
    }
    out = {{"recipe", binding.recipe}, {"max_error_mm", worst}, {"warnings", warnings}};
    out["edits"] = std::move(edits);
    return Result::success();
}

Result editedExportSource(const Draft& draft, const Json& document, CreatureSource& source,
                          std::vector<std::string>& warnings, Json* saved) {
    EditSurface surface;
    Stack stack;
    if (auto r = prepareEdits(draft, document, surface, stack, warnings); !r) {
        return r;
    }
    if (saved) {
        *saved = document;
        saved->erase("albedo_png");
    }
    source = std::move(surface.source);
    const auto channel = Paint::PaintChannel::BaseColor;
    if (stack.anyLayerHasPixels(channel)) {
        std::vector<CompactVec4> pixels;
        const unsigned w = stack.width();
        stack.compositeChannel(channel, pixels, w, w);
        auto& image = source.images.front();
        // Paint layer alpha represents brush coverage. Keep the generated card cutout.
        const bool cards = source.materials.front().name == "EditableCards";
        Image mask;
        if (cards) {
            mask = std::move(image);
        }
        image.width = image.height = std::min(w, 2048u);
        image.rgba.resize(image.width * image.height * 4);
        for (unsigned y = 0; y < image.height; ++y) {
            for (unsigned x = 0; x < image.width; ++x) {
                const auto& c = pixels[(y * w / image.height) * w + x * w / image.width];
                auto* dst = &image.rgba[4 * (y * image.width + x)];
                dst[0] = c.r;
                dst[1] = c.g;
                dst[2] = c.b;
                dst[3] = c.a;
                if (cards && x >= image.width / 2 && y >= image.height / 2) {
                    const auto row = y * mask.height / image.height;
                    const auto col = x * mask.width / image.width;
                    dst[3] = mask.rgba[4 * (row * mask.width + col) + 3];
                }
            }
        }
        if (saved) {
            std::string error;
            Json* target = saved;
            if (saved->contains("retained") && saved->at("layout") != surface.layout) {
                for (auto& old : saved->at("retained")) {
                    if (old.at("layout") == surface.layout) {
                        target = &old;
                    }
                }
            }
            if (!storePaintAtlas(image, *target, error)) {
                return Result::fail(error);
            }
        }
    }
    return Result::success();
}
} // namespace rtapi
