#include "Api/RtApiModelGen.h"

#include "Api/RtApiInternal.h"
#include "Api/RtApiMaterial.h"
#include "Api/RtApiWear.h"
#include "GeometryNodesV2.h"
#include "MeshEdit/FlatMeshGeometryCommand.h"
#include "MeshEdit/FlatMeshValidator.h"
#include "MeshEdit/ProfileAuthoringService.h"
#include "ModelGen/ModelGen.h"
#include "ModelGen/ModelScene.h"
#include "ProjectManager.h"
#include "Transform.h"
#include "TriangleMesh.h"
#include "stb_image_write.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>

namespace rtapi {
namespace {

using json = nlohmann::json;

struct Revision {
    std::string source;
    std::string quality;
    uint64_t geometry = 0;
    size_t vertices = 0, indices = 0;
    uint64_t uv = 0; // texture coordinates; 0 in projects saved before they were tracked
    std::map<std::string, ModelGen::Material> materials; // values this text gave them
};

// Saved with the project (ModelScene). Several revisions are kept because undo brings an older mesh back, and a
// patch has to start from the text of the mesh that is there now.
std::mutex g_revisions_mutex;
std::map<std::string, std::deque<Revision>> g_revisions;
constexpr size_t kMaxRevisions = 64;

uint64_t hashBytes(const void* data, size_t size, uint64_t h) {
    const auto* p = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < size; ++i) h = (h ^ p[i]) * 0x100000001B3ull;
    return h;
}

uint64_t geometryHash(const DNA::GeometryDetail& g) {
    uint64_t h = 0xCBF29CE484222325ull;
    if (const Vec3* p = g.get_attribute_data<Vec3>("P_orig"))
        for (size_t i = 0; i < g.get_vertex_count(); ++i) {
            const float xyz[3] = {p[i].x, p[i].y, p[i].z};
            h = hashBytes(xyz, sizeof xyz, h);
        }
    return hashBytes(g.indices.data(), g.indices.size() * sizeof(uint32_t), h);
}

uint64_t uvHash(const DNA::GeometryDetail& g) {
    uint64_t h = 0xCBF29CE484222325ull;
    if (const Vec2* uv = g.get_attribute_data<Vec2>("uv"))
        for (size_t i = 0; i < g.get_vertex_count(); ++i) {
            const float v[2] = {uv[i].u, uv[i].v};
            h = hashBytes(v, sizeof v, h);
        }
    return h ? h : 1;
}

// The mesh the text made: under its wear, when it has some.
std::shared_ptr<DNA::GeometryDetail> plain(const TriangleMesh& mesh) {
    const auto base = wearBase(mesh);
    return base ? base : mesh.geometry;
}

// The text that made this geometry. Revisions of the object's own name come first; a renamed or
// copied object is found by its geometry. Call with the mutex held. `hash` is filled only when
// something has the right size, so large unrelated meshes are never read.
const Revision* lookup(const std::string& name, const DNA::GeometryDetail& g, uint64_t& hash) {
    bool hashed = false;
    uint64_t uv = 0;
    const auto search = [&](const std::deque<Revision>& list) -> const Revision* {
        const Revision* found = nullptr;
        for (const Revision& r : list) {
            if (r.vertices != g.get_vertex_count() || r.indices != g.indices.size()) continue;
            if (!hashed) hash = geometryHash(g), hashed = true;
            if (r.geometry != hash) continue;
            // An unwrap made by hand is an edit too; a rebuild would lose it without a word.
            if (r.uv && !uv) uv = uvHash(g);
            if (!r.uv || r.uv == uv) found = &r;
        }
        return found;
    };
    const auto own = g_revisions.find(name);
    if (own != g_revisions.end())
        if (const Revision* r = search(own->second)) return r;
    for (const auto& other : g_revisions)
        if (const Revision* r = search(other.second)) return r;
    return nullptr;
}

void remember(const std::string& name, Revision revision) {
    auto& list = g_revisions[name];
    std::erase_if(list, [&](const Revision& r) { return r.geometry == revision.geometry; });
    list.push_back(std::move(revision));
    if (list.size() > kMaxRevisions) list.pop_front();
}

double tidy(double v) {
    // Four significant digits after the leading one: enough to place parts, cheap to read.
    if (v == 0 || !std::isfinite(v)) return 0;
    const double scale = std::pow(10.0, 4 - std::floor(std::log10(std::fabs(v))));
    const double r = std::round(v * scale) / scale;
    return std::fabs(r) < 1e-6 ? 0 : r;
}
json tidy(const std::array<double, 3>& v) { return {tidy(v[0]), tidy(v[1]), tidy(v[2])}; }
json extent(const std::array<double, 3>& lo, const std::array<double, 3>& hi) {
    return {tidy(hi[0] - lo[0]), tidy(hi[1] - lo[1]), tidy(hi[2] - lo[2])};
}

Result invalid(json& out, const char* field, const std::string& expected) {
    out = {{"field", field}};
    return Result::fail(std::string(field) + ": expected " + expected);
}

Result textError(const ModelGen::Error& e, json& out) {
    out = json::object();
    if (e.line) out["line"] = e.line;
    if (!e.hint.empty()) out["hint"] = e.hint;
    return Result::fail(e.message);
}

std::shared_ptr<TriangleMesh> findModelMesh(const std::string& name, size_t& count) {
    std::shared_ptr<TriangleMesh> found;
    count = 0;
    for (const auto& object : g_ctx->scene.world.objects) {
        const auto mesh = std::dynamic_pointer_cast<TriangleMesh>(object);
        if (!mesh || mesh->nodeName != name) continue;
        ++count;
        if (!found) found = mesh;
    }
    return found;
}

std::shared_ptr<DNA::GeometryDetail> toGeometry(const ModelGen::Mesh& m) {
    auto g = std::make_shared<DNA::GeometryDetail>();
    for (const char* name : {"P", "N", "P_orig", "N_orig"}) g->add_attribute<Vec3>(name);
    g->add_attribute<Vec2>("uv");
    g->add_attribute<uint16_t>("materialID");
    const size_t n = m.parts.size();
    g->resize_vertices(n);
    Vec3* p = g->get_attribute_data_mut<Vec3>("P");
    Vec3* pn = g->get_attribute_data_mut<Vec3>("N");
    Vec3* po = g->get_attribute_data_mut<Vec3>("P_orig");
    Vec3* no = g->get_attribute_data_mut<Vec3>("N_orig");
    Vec2* uv = g->get_attribute_data_mut<Vec2>("uv");
    uint16_t* id = g->get_attribute_data_mut<uint16_t>("materialID");
    if (!p || !pn || !po || !no || !uv || !id) return nullptr;
    for (size_t i = 0; i < n; ++i) {
        p[i] = po[i] = Vec3(m.positions[3 * i], m.positions[3 * i + 1], m.positions[3 * i + 2]);
        pn[i] = no[i] = Vec3(m.normals[3 * i], m.normals[3 * i + 1], m.normals[3 * i + 2]);
        uv[i] = Vec2(m.uvs[2 * i], m.uvs[2 * i + 1]);
        id[i] = 0;
    }
    g->indices.assign(m.indices.begin(), m.indices.end());
    return g;
}

void appendPng(void* context, void* data, int size) {
    static_cast<std::ofstream*>(context)->write(static_cast<const char*>(data), size);
}

Result writeView(const json& request, const ModelGen::Output& model, json& out) {
    std::vector<std::string> views = {"iso", "back_iso", "front", "top"};
    const auto view = request.find("view");
    if (view == request.end() || view->is_null() || (view->is_boolean() && !view->get<bool>())) return Result::success();
    if (view->is_array()) {
        views.clear();
        for (const json& v : *view) {
            if (!v.is_string()) return invalid(out, "view", "true or a list of view names");
            views.push_back(v.get<std::string>());
        }
    } else if (!view->is_boolean()) {
        return invalid(out, "view", "true or a list of view names");
    }
    int cell = 320;
    if (const auto it = request.find("size"); it != request.end() && !it->is_null()) {
        if (!it->is_number()) return invalid(out, "size", "pixels per view, 64 to 1024");
        cell = int(std::clamp(it->get<double>(), 0.0, 1e6));
    }
    namespace fs = std::filesystem;
    fs::path path;
    std::error_code ec;
    if (const auto it = request.find("path"); it != request.end() && !it->is_null() && *it != "") {
        if (!it->is_string()) return invalid(out, "path", "a .png file path");
        const std::string text = it->get<std::string>();
        path = fs::path(std::u8string(text.begin(), text.end()));
        if (path.extension() != ".png") return invalid(out, "path", "a .png file path");
    } else {
        path = fs::temp_directory_path(ec) / "RayTrophi";
        fs::create_directories(path, ec);
        path /= "model_" + model.name + ".png";
    }
    std::vector<uint8_t> rgb;
    int width = 0, height = 0;
    std::string error;
    if (!ModelGen::renderSheet(model, views, cell, rgb, width, height, error)) return invalid(out, "view", error);
    std::ofstream file(path, std::ios::binary);
    if (!file || !stbi_write_png_to_func(appendPng, &file, width, height, 3, rgb.data(), width * 3) || !file.flush())
        return Result::fail("the view could not be written");
    const std::u8string text = path.generic_u8string();
    out["view"] = std::string(text.begin(), text.end());
    // Which colour is which part. Past the palette the names repeat and would only cost reading.
    json colors = json::object();
    for (size_t i = 0; i < model.parts.size() && i < 16; ++i)
        if (model.parts[i].triangles) colors[model.parts[i].name] = ModelGen::partColorName(i);
    out["colors"] = std::move(colors);
    return Result::success();
}

json summary(const ModelGen::Output& m) {
    json out = {{"name", m.name},
                {"unit", m.unit},
                {"size", extent(m.min, m.max)},
                {"min", tidy(m.min)},
                {"triangles", m.mesh.indices.size() / 3},
                {"through_holes", m.throughHoles}};
    if (!m.warnings.empty()) out["warnings"] = m.warnings;
    return out;
}

bool same(const ModelGen::Material& a, const ModelGen::Material& b) {
    return a.color == b.color && a.roughness == b.roughness && a.metallic == b.metallic && a.glass == b.glass;
}

// A deleted object stays in the scene, hidden, until the project is saved, and its name stays taken.
// Building under that name brings the object back as a new one; undo returns to the deleted state.
class RebuildDeletedModelCommand final : public SceneCommand {
public:
    RebuildDeletedModelCommand(const std::string& name, std::shared_ptr<TriangleMesh> mesh, const Transform& placement,
                               std::shared_ptr<DNA::GeometryDetail> geometry)
        : name_(name), mesh_(std::move(mesh)), before_(mesh_->transform ? *mesh_->transform : Transform()), after_(placement), deletion_(name, {}),
          rebuild_(name, std::make_shared<DNA::GeometryDetail>(*mesh_->geometry), std::move(geometry), "Rebuild Model " + name) {}
    void execute(UIContext& ctx) override {
        if (!captured_) deletion_.execute(ctx); // records the hidden mesh so that it can be brought back
        captured_ = true;
        deletion_.undo(ctx);
        place(after_);
        rebuild_.execute(ctx);
    }
    void undo(UIContext& ctx) override {
        place(before_);
        rebuild_.undo(ctx);
        deletion_.execute(ctx);
    }
    Type getType() const override { return Type::Heavy; }
    std::string getDescription() const override { return "Build Model " + name_; }
    bool isHeavyGeometry() const override { return true; }
    size_t getTriangleCount() const override { return rebuild_.getTriangleCount(); }

private:
    void place(const Transform& t) {
        if (mesh_->transform) *mesh_->transform = t;
        else mesh_->transform = std::make_shared<Transform>(t);
    }
    std::string name_;
    std::shared_ptr<TriangleMesh> mesh_;
    Transform before_, after_;
    DeleteObjectCommand deletion_;
    FlatMeshGeometryCommand rebuild_;
    bool captured_ = false;
};

// Scene material id for every entry of Output::materials.
Result resolveMaterials(const ModelGen::Output& model, const Revision* previous, std::vector<uint16_t>& ids, Revision& next) {
    // All names are checked first, so a missing one leaves nothing half made.
    MaterialInfo info;
    for (const ModelGen::Material& m : model.materials)
        if (!m.existing.empty())
            if (const Result r = getMaterial(m.existing, info); !r.ok) return Result::fail("mat: no scene material named \"" + m.existing + "\"");
    ids.assign(model.materials.size(), 0);
    for (size_t i = 0; i < model.materials.size(); ++i) {
        const ModelGen::Material& m = model.materials[i];
        const auto user = std::find_if(model.parts.begin(), model.parts.end(),
                                       [&](const ModelGen::Part& p) { return p.material == int(i) && p.triangles > 0; });
        if (user == model.parts.end()) continue;
        if (!m.existing.empty()) {
            if (const Result r = getMaterial(m.existing, info); !r.ok) return r;
            ids[i] = info.id;
            continue;
        }
        const std::string wanted = i == 0 ? model.name : model.name + "_" + user->name;
        std::string name = wanted;
        const bool exists = getMaterial(wanted, info).ok;
        if (!exists)
            if (const Result r = createMaterial("principled", wanted, name); !r.ok) return r;
        // A look tuned in the panel survives a rebuild as long as the text did not change it.
        bool write = !exists;
        if (exists && previous) {
            const auto old = previous->materials.find(wanted);
            write = old == previous->materials.end() || !same(old->second, m);
        }
        if (write) {
            if (const Result r = setMaterialParamByName(name, "base_color", Vec3(m.color[0], m.color[1], m.color[2])); !r.ok) return r;
            if (const Result r = setMaterialParamByName(name, "roughness", m.roughness); !r.ok) return r;
            if (const Result r = setMaterialParamByName(name, "metallic", m.metallic); !r.ok) return r;
            if (m.glass > 0 || exists)
                if (const Result r = setMaterialParamByName(name, "transmission", m.glass); !r.ok) return r;
        }
        if (const Result r = getMaterial(name, info); !r.ok) return r;
        ids[i] = info.id;
        next.materials[wanted] = m;
    }
    return Result::success();
}

} // namespace

Result modelCompile(const json& request, json& out, ModelDraft& draft) {
    out = json::object();
    const auto source = request.find("source");
    if (source == request.end() || !source->is_string()) return invalid(out, "source", "the model text; see model.help");
    ModelGen::Quality quality = ModelGen::Quality::Game;
    if (const auto it = request.find("quality"); it != request.end() && !it->is_null())
        if (!it->is_string() || !ModelGen::parseQuality(it->get<std::string>(), quality))
            return invalid(out, "quality", "mobile, game or cinematic");
    draft.source = source->get<std::string>();
    draft.model = std::make_shared<ModelGen::Output>();
    ModelGen::Error error;
    if (!ModelGen::build(draft.source, quality, *draft.model, error)) return textError(error, out);
    draft.geometry = toGeometry(draft.model->mesh);
    if (!draft.geometry) return Result::fail("the mesh buffers could not be created");
    out = summary(*draft.model);
    json view = json::object();
    if (const Result r = writeView(request, *draft.model, view); !r.ok) {
        out = std::move(view);
        return r;
    }
    out.update(view);
    return Result::success();
}

Result modelCommit(const json& request, ModelDraft& draft, json& out) {
    if (!g_ctx || !g_history) return notBound();
    if (!draft.model || !draft.geometry) return Result::fail("nothing was compiled");
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    Vec3 position(0.0f);
    bool placed = false;
    if (const auto it = request.find("position"); it != request.end() && !it->is_null()) {
        if (!it->is_array() || it->size() != 3 || !(*it)[0].is_number() || !(*it)[1].is_number() || !(*it)[2].is_number())
            return invalid(out, "position", "[x, y, z] in metres");
        position = Vec3((*it)[0].get<float>(), (*it)[1].get<float>(), (*it)[2].get<float>());
        placed = true;
    }
    const auto over = request.find("overwrite");
    if (over != request.end() && !over->is_null() && !over->is_boolean()) return invalid(out, "overwrite", "true or false");
    const bool overwrite = over != request.end() && over->is_boolean() && over->get<bool>();

    if (const auto add = request.find("add"); add != request.end() && add->is_boolean() && add->get<bool>()) {
        const std::string base = draft.model->name;
        std::string name = base;
        size_t taken = 0;
        // A deleted object keeps its mesh for undo. Its name is free: the branch for deleted
        // meshes below takes it back, and undo returns the old one, as model.build does.
        const auto inUse = [&](const std::string& n) {
            const auto mesh = findModelMesh(n, taken);
            return objectExists(n) || (mesh && (taken > 1 || !mesh->geometry || !g_ctx->scene.isEditorPendingDeleteObjectName(n)));
        };
        for (int i = 2; inUse(name); ++i) name = base + "_" + std::to_string(i);
        if (name != base) out["renamed_from"] = base;
        ModelGen::Error error;
        if (!ModelGen::renameModel(draft.source, name, draft.source, error)) return textError(error, out);
        draft.model->name = name;
        out["name"] = name;
    }
    const ModelGen::Output& model = *draft.model;
    const std::string target = draft.object.empty() ? model.name : draft.object;
    size_t meshes = 0;
    const auto mesh = findModelMesh(target, meshes);
    const bool deleted = mesh && g_ctx->scene.isEditorPendingDeleteObjectName(target);
    if (draft.hasBase && deleted) return Result::fail("\"" + target + "\" was deleted while the new version was being built");
    if (meshes > 1 || (!mesh && objectExists(target)))
        return Result::fail("\"" + target + "\" is the name of another kind of object; choose a different model name");
    if (mesh && !mesh->geometry) return Result::fail("\"" + target + "\" has no geometry");

    Revision previous;
    bool known = false;
    if (mesh) {
        uint64_t current = draft.hasBase ? geometryHash(*plain(*mesh)) : 0;
        if (draft.hasBase && draft.base != current && !overwrite)
            return Result::fail("\"" + target + "\" changed while the new version was being built; try again");
        std::lock_guard<std::mutex> lock(g_revisions_mutex);
        if (const Revision* r = lookup(target, *plain(*mesh), current)) previous = *r, known = true;
    }
    if (!mesh) {
        // Its materials can outlive a removed object; compare them with the last text of that name.
        std::lock_guard<std::mutex> lock(g_revisions_mutex);
        if (const auto it = g_revisions.find(target); it != g_revisions.end() && !it->second.empty()) previous = it->second.back(), known = true;
    }
    if (mesh && !deleted && !known && !overwrite)
        return Result::fail("\"" + target + "\" exists and was not built from a known text, or was edited by hand; pass overwrite=true to replace it");

    const bool worn = mesh && !deleted && wearBase(*mesh);
    if (worn && !overwrite)
        if (const std::string problem = wearRebaseProblem(target); !problem.empty()) return Result::fail(problem);

    TriangleMesh candidate;
    candidate.nodeName = target;
    candidate.transform = mesh && !deleted && mesh->transform ? mesh->transform : std::make_shared<Transform>();
    if (!mesh || deleted) candidate.transform->setBase(Matrix4x4::translation(position));
    candidate.geometry = draft.geometry;
    GeometryNodesV2::rebakeFromOrig(candidate);
    const auto validation = MeshEdit::validateFlatMesh(candidate);
    if (!validation.valid)
        return Result::fail("the mesh failed validation: " + std::to_string(validation.degenerate_triangles) + " degenerate triangles, " +
                            std::to_string(validation.non_finite_vertices + validation.non_finite_normals) + " non-finite vertices");

    Revision next;
    next.source = draft.source;
    next.quality = ModelGen::qualityName(model.quality);
    std::vector<uint16_t> materials;
    if (const Result r = resolveMaterials(model, known ? &previous : nullptr, materials, next); !r.ok) return r;
    uint16_t* id = candidate.geometry->get_attribute_data_mut<uint16_t>("materialID");
    for (size_t i = 0; i < model.mesh.parts.size(); ++i) id[i] = materials[model.parts[model.mesh.parts[i]].material];
    next.geometry = geometryHash(*candidate.geometry);
    next.uv = uvHash(*candidate.geometry);
    next.vertices = candidate.geometry->get_vertex_count();
    next.indices = candidate.geometry->indices.size();

    if (deleted) {
        auto command = std::make_unique<RebuildDeletedModelCommand>(target, mesh, *candidate.transform, candidate.geometry);
        command->execute(*g_ctx);
        g_history->record(std::move(command));
        ProjectManager::getInstance().markModified();
    } else if (worn) {
        json wear;
        if (const Result r = wearRebase(target, candidate.geometry, overwrite, wear); !r.ok) return r;
        out["wear"] = {{"triangles", wear["triangles"]}, {"chips", wear["chips"]}, {"dents", wear["dents"]}};
        if (wear.contains("warnings"))
            for (const json& w : wear["warnings"]) out["warnings"].push_back(w);
        if (placed) out["warnings"].push_back("position was ignored: the object exists; use object transforms to move it");
    } else if (mesh) {
        auto command = std::make_unique<FlatMeshGeometryCommand>(target, std::make_shared<DNA::GeometryDetail>(*mesh->geometry),
                                                                 candidate.geometry, "Rebuild Model " + target);
        command->execute(*g_ctx);
        g_history->record(std::move(command));
        ProjectManager::getInstance().markModified();
        if (placed) out["warnings"].push_back("position was ignored: the object exists; use object transforms to move it");
    } else {
        const Matrix4x4 base = candidate.transform->getFinal();
        const auto published = MeshEdit::publishGeneratedProfile(*g_ctx, *g_history, candidate.geometry, target, "model.build", &base);
        if (!published.report.ok) return Result::fail("the object could not be added to the scene");
    }
    out["object"] = target;
    out["replaced"] = mesh != nullptr && !deleted;

    std::lock_guard<std::mutex> lock(g_revisions_mutex);
    remember(target, std::move(next));
    return Result::success();
}

Result modelFind(const std::string& name, bool latest, json& out, ModelDraft& draft) {
    out = json::object();
    if (!g_ctx) return notBound();
    size_t meshes = 0;
    const auto mesh = findModelMesh(name, meshes);
    if (!mesh || !mesh->geometry || g_ctx->scene.isEditorPendingDeleteObjectName(name)) return Result::fail("no model named \"" + name + "\" in the scene; model.inspect without a name lists them");
    const auto geometry = plain(*mesh);
    const uint64_t current = geometryHash(*geometry);
    std::lock_guard<std::mutex> lock(g_revisions_mutex);
    const auto it = g_revisions.find(name);
    uint64_t hash = 0;
    const Revision* found = lookup(name, *geometry, hash);
    if (!found && it != g_revisions.end()) {
        if (latest && !it->second.empty()) found = &it->second.back();
        if (!found && !it->second.empty())
            return Result::fail("\"" + name + "\" was edited by hand after it was built; pass overwrite=true to rebuild it from its last text");
    }
    if (!found) return Result::fail("the text of \"" + name + "\" is not known; send the whole text with model.build");
    ModelGen::Header header;
    ModelGen::Error error;
    ModelGen::readHeader(found->source, header, error);
    draft.source = found->source;
    draft.object = name;
    draft.hasBase = true;
    draft.base = current;
    out = {{"name", name}, {"model", header.name}, {"source", found->source}, {"quality", found->quality}};
    return Result::success();
}

Result modelList(json& out) {
    out = {{"models", json::array()}};
    if (!g_ctx) return notBound();
    std::lock_guard<std::mutex> lock(g_revisions_mutex);
    for (const auto& object : g_ctx->scene.world.objects) {
        const auto mesh = std::dynamic_pointer_cast<TriangleMesh>(object);
        if (!mesh || !mesh->geometry || g_ctx->scene.isEditorPendingDeleteObjectName(mesh->nodeName)) continue;
        uint64_t hash = 0;
        const auto own = g_revisions.find(mesh->nodeName);
        if ((own != g_revisions.end() && !own->second.empty()) || lookup(mesh->nodeName, *plain(*mesh), hash)) out["models"].push_back(mesh->nodeName);
    }
    return Result::success();
}

int modelState(const std::string& name) {
    if (!g_ctx) return 0;
    size_t meshes = 0;
    const auto mesh = findModelMesh(name, meshes);
    if (!mesh || !mesh->geometry) return 0;
    std::lock_guard<std::mutex> lock(g_revisions_mutex);
    uint64_t hash = 0;
    if (lookup(name, *plain(*mesh), hash)) return 1;
    const auto own = g_revisions.find(name);
    return own != g_revisions.end() && !own->second.empty() ? 2 : 0;
}

Result modelSetParameters(const json& values, bool clamp, ModelDraft& draft, json& out) {
    std::map<std::string, double> numbers;
    if (!values.is_null()) {
        if (!values.is_object()) return invalid(out, "set", "an object of parameter names and numbers");
        for (const auto& item : values.items()) {
            if (!item.value().is_number()) return invalid(out, "set", "a number for " + item.key());
            numbers[item.key()] = item.value().get<double>();
        }
    }
    std::vector<std::string> adjusted;
    ModelGen::Error error;
    if (!ModelGen::setParameters(draft.source, numbers, clamp, draft.source, adjusted, error)) return textError(error, out);
    if (!adjusted.empty()) out["adjusted"] = adjusted;
    return Result::success();
}

Result modelPatch(const std::string& lines, ModelDraft& draft, json& out) {
    std::string changed;
    ModelGen::Error error;
    if (!ModelGen::patch(draft.source, lines, changed, error)) return textError(error, out);
    draft.source = std::move(changed);
    return Result::success();
}

Result modelInspect(const ModelDraft& draft, const std::string& part, json& out) {
    if (!draft.model) return Result::fail("nothing was compiled");
    const ModelGen::Output& m = *draft.model;
    const auto describe = [](const ModelGen::Part& p) {
        return json{{"min", tidy(p.min)}, {"max", tidy(p.max)}, {"triangles", p.triangles}};
    };
    if (part.empty()) {
        out = summary(m);
        out["volume"] = tidy(m.volume);
        json parts = json::object();
        for (const ModelGen::Part& p : m.parts) parts[p.name] = describe(p);
        out["parts"] = std::move(parts);
        return Result::success();
    }
    for (const ModelGen::Part& p : m.parts) {
        if (p.name != part) continue;
        out = describe(p);
        out["part"] = p.name;
        out["op"] = p.op;
        out["line"] = p.line;
        out["anchors"] = p.anchors;
        return Result::success();
    }
    return Result::fail("no part named \"" + part + "\"");
}

Result modelHelp(const std::string& topic, json& out) {
    std::string text;
    if (!ModelGen::help(topic, text)) return invalid(out, "topic", "nothing for the whole language, or one operator name");
    out = {{"text", text}};
    return Result::success();
}

} // namespace rtapi

// Project storage: the text travels next to the mesh it built, in the sidecar's per-mesh records.
namespace ModelScene {
using json = nlohmann::json;

void clear() {
    std::lock_guard<std::mutex> lock(rtapi::g_revisions_mutex);
    rtapi::g_revisions.clear();
}

void saveMesh(json& records, size_t ordinal, const TriangleMesh& mesh) {
    if (!mesh.geometry) return;
    std::lock_guard<std::mutex> lock(rtapi::g_revisions_mutex);
    uint64_t hash = 0;
    const rtapi::Revision* r = rtapi::lookup(mesh.nodeName, *rtapi::plain(mesh), hash);
    // A mesh edited by hand keeps its last text; the stored hash tells them apart after loading.
    if (const auto own = rtapi::g_revisions.find(mesh.nodeName); !r && own != rtapi::g_revisions.end() && !own->second.empty())
        r = &own->second.back();
    if (!r) return;
    json materials = json::object();
    for (const auto& [name, m] : r->materials)
        materials[name] = {m.color[0], m.color[1], m.color[2], m.roughness, m.metallic, m.glass};
    records[std::to_string(ordinal)]["model"] = {{"schema", 1}, {"source", r->source}, {"quality", r->quality},
                                                 {"geometry", std::to_string(r->geometry)}, {"uv", std::to_string(r->uv)}, {"vertices", r->vertices},
                                                 {"indices", r->indices}, {"materials", std::move(materials)}};
}

void loadMesh(const json& records, size_t ordinal, const TriangleMesh& mesh) {
    const auto row = records.find(std::to_string(ordinal));
    if (row == records.end() || !row->is_object() || !row->contains("model")) return;
    // A damaged record costs the text, never the mesh. Types are checked: json::get aborts here.
    const json& v = (*row)["model"];
    const auto text = [&](const char* key) { return v.is_object() && v.contains(key) && v[key].is_string() ? v[key].get<std::string>() : std::string(); };
    const auto count = [&](const char* key) { return v.is_object() && v.contains(key) && v[key].is_number() ? size_t(std::max(0.0, v[key].get<double>())) : size_t(0); };
    rtapi::Revision r;
    r.source = text("source");
    r.quality = text("quality");
    r.vertices = count("vertices");
    r.indices = count("indices");
    const std::string hash = text("geometry");
    ModelGen::Quality quality;
    const auto end = std::from_chars(hash.data(), hash.data() + hash.size(), r.geometry);
    const std::string uv = text("uv");
    std::from_chars(uv.data(), uv.data() + uv.size(), r.uv);
    if (r.source.empty() || hash.empty() || end.ec != std::errc() || !ModelGen::parseQuality(r.quality, quality)) return;
    if (v.contains("materials") && v["materials"].is_object())
        for (const auto& item : v["materials"].items()) {
            const json& m = item.value();
            if (!m.is_array() || (m.size() != 5 && m.size() != 6) || !std::all_of(m.begin(), m.end(), [](const json& n) { return n.is_number(); })) continue;
            ModelGen::Material material;
            for (int k = 0; k < 3; ++k) material.color[k] = m[k].get<float>();
            material.roughness = m[3].get<float>();
            material.metallic = m[4].get<float>();
            if (m.size() > 5) material.glass = m[5].get<float>();
            r.materials[item.key()] = material;
        }
    std::lock_guard<std::mutex> lock(rtapi::g_revisions_mutex);
    rtapi::remember(mesh.nodeName, std::move(r));
}

} // namespace ModelScene
