#include "Api/RtApiMeshBoolean.h"

#include "Api/RtApiInternal.h"
#include "Api/RtApiScene.h"
#include "GeometryNodesV2.h"
#include "MeshEdit/FlatMeshGeometryCommand.h"
#include "MeshEdit/FlatMeshValidator.h"
#include "MeshEdit/MeshBoolean.h"
#include "ProjectManager.h"
#include "Transform.h"
#include "TriangleMesh.h"
#include "scene_ui.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>

namespace rtapi {
namespace {

using MeshPtr = std::shared_ptr<TriangleMesh>;

// Every flat mesh carrying the name; a boolean needs exactly one.
std::vector<MeshPtr> meshesNamed(const std::string& name) {
    std::vector<MeshPtr> found;
    for (const auto& object : g_ctx->scene.world.objects)
        if (object && object->isTriangleMesh())
            if (auto mesh = std::static_pointer_cast<TriangleMesh>(object); mesh->nodeName == name) found.push_back(std::move(mesh));
    return found;
}

std::string meshProblem(const TriangleMesh& mesh) {
    if (!mesh.geometry || mesh.geometry->indices.empty()) return "has no geometry";
    if (g_ctx->scene.isEditorPendingDeleteObjectName(mesh.nodeName)) return "is deleted";
    if (mesh.terrain_id != -1) return "is a terrain";
    if (mesh.transient) return "is made by a simulation or preview every frame";
    if (mesh.hasSkinWeights()) return "is a skinned character mesh";
    return {};
}

std::string targetProblem(const TriangleMesh& mesh) {
    if (std::string problem = meshProblem(mesh); !problem.empty()) return problem;
    const SceneData& scene = g_ctx->scene;
    // Both write the object's mesh from their own source, so the cut would vanish on the next update.
    if (const auto it = scene.mesh_modifiers.find(mesh.nodeName); it != scene.mesh_modifiers.end() && !it->second.modifiers.empty())
        return "has modifiers; apply them first";
    if (scene.geometry_node_graphs.count(mesh.nodeName)) return "is made by a geometry graph; cut the graph's inputs or remove the graph";
    if (scene.geometry_caches.count(mesh.nodeName)) return "has a baked geometry cache; clear it first";
    return {};
}

Result findMesh(const std::string& name, const char* role, bool target, MeshPtr& out) {
    if (name.empty()) return Result::fail(std::string(role) + ": an object name is required");
    const std::vector<MeshPtr> found = meshesNamed(name);
    if (found.empty())
        return Result::fail(std::string(role) + ": " + (objectExists(name) ? "\"" + name + "\" is not a mesh object" : "no object named \"" + name + "\""));
    if (found.size() > 1) return Result::fail(std::string(role) + ": \"" + name + "\" is made of several meshes");
    if (const std::string problem = target ? targetProblem(*found[0]) : meshProblem(*found[0]); !problem.empty())
        return Result::fail(std::string(role) + ": \"" + name + "\" " + problem);
    out = found[0];
    return Result::success();
}

struct Affine {
    double r[3][3];
    double t[3];
    double determinant() const {
        return r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1]) - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0]) +
               r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
    }
    // Cofactors: the inverse transpose times the determinant, which is all a normal needs.
    Affine cofactors() const {
        Affine c{};
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                const int a = (i + 1) % 3, b = (i + 2) % 3, p = (j + 1) % 3, q = (j + 2) % 3;
                c.r[i][j] = r[a][p] * r[b][q] - r[a][q] * r[b][p];
            }
        return c;
    }
};

Affine worldOf(const TriangleMesh& mesh) {
    Affine out{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, {0, 0, 0}};
    if (!mesh.transform) return out;
    const Matrix4x4& m = mesh.transform->getFinal();
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) out.r[i][j] = m.m[i][j];
        out.t[i] = m.m[i][3];
    }
    return out;
}

// inverse(target) * cutter, in double so faces that touch in the world still touch.
bool relative(const Affine& target, const Affine& cutter, Affine& out) {
    const double det = target.determinant();
    if (!std::isfinite(det) || det == 0) return false;
    const Affine c = target.cofactors();
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            out.r[i][j] = 0;
            for (int k = 0; k < 3; ++k) out.r[i][j] += c.r[k][i] / det * cutter.r[k][j];
        }
        out.t[i] = 0;
        for (int k = 0; k < 3; ++k) out.t[i] += c.r[k][i] / det * (cutter.t[k] - target.t[k]);
    }
    return true;
}

bool readMesh(const TriangleMesh& mesh, const Affine* to, MeshEdit::BooleanMesh& out) {
    const DNA::GeometryDetail& g = *mesh.geometry;
    const size_t n = g.get_vertex_count();
    const Vec3* p = g.get_attribute_data<Vec3>("P_orig");
    const Vec3* normal = g.get_attribute_data<Vec3>("N_orig");
    const Vec2* uv = g.get_attribute_data<Vec2>("uv");
    const uint16_t* id = g.get_attribute_data<uint16_t>("materialID");
    if (!p || n == 0) return false;
    out.positions.reserve(n * 3);
    out.normals.reserve(n * 3);
    out.uvs.reserve(n * 2);
    out.materials.reserve(n);
    const Affine turn = to ? to->cofactors() : Affine{};
    const auto rotate = [](const Affine& a, const double* v, double* r) {
        for (int i = 0; i < 3; ++i) r[i] = a.r[i][0] * v[0] + a.r[i][1] * v[1] + a.r[i][2] * v[2];
    };
    for (size_t v = 0; v < n; ++v) {
        double at[3] = {p[v].x, p[v].y, p[v].z}, dir[3] = {0, 0, 0};
        if (normal) dir[0] = normal[v].x, dir[1] = normal[v].y, dir[2] = normal[v].z;
        if (to) {
            double r[3];
            rotate(*to, at, r);
            for (int i = 0; i < 3; ++i) at[i] = r[i] + to->t[i];
            rotate(turn, dir, r);
            const double length = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
            for (int i = 0; i < 3; ++i) dir[i] = length > 0 ? r[i] / length : 0;
        }
        for (double x : at) out.positions.push_back(float(x));
        for (double x : dir) out.normals.push_back(float(x));
        out.uvs.push_back(uv ? uv[v].u : 0.0f);
        out.uvs.push_back(uv ? uv[v].v : 0.0f);
        out.materials.push_back(id ? id[v] : uint16_t(0));
    }
    out.indices.assign(g.indices.begin(), g.indices.end());
    return true;
}

std::shared_ptr<DNA::GeometryDetail> writeMesh(const MeshEdit::BooleanMesh& m) {
    auto g = std::make_shared<DNA::GeometryDetail>();
    for (const char* name : {"P", "N", "P_orig", "N_orig"}) g->add_attribute<Vec3>(name);
    g->add_attribute<Vec2>("uv");
    g->add_attribute<uint16_t>("materialID");
    const size_t n = m.materials.size();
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
        id[i] = m.materials[i];
    }
    g->indices.assign(m.indices.begin(), m.indices.end());
    return g;
}

// Geometry of the target plus the cutter's fate, undone and redone together.
class MeshBooleanCommand final : public SceneCommand {
public:
    MeshBooleanCommand(std::string target, std::shared_ptr<DNA::GeometryDetail> before, std::shared_ptr<DNA::GeometryDetail> after,
                       std::string cutter, const std::string& cutter_after, bool cutter_was_visible, std::string description)
        : target_(std::move(target)), cutter_(std::move(cutter)), description_(std::move(description)),
          geometry_(target_, std::move(before), std::move(after), description_), deletion_(cutter_, {}),
          delete_(cutter_after == "delete"), hide_(cutter_after == "hide" && cutter_was_visible) {}

    void execute(UIContext& ctx) override {
        // The modeling cage belongs to the old shape; left behind, the next edit would bring it back.
        auto& cages = ctx.scene.base_mesh_cache;
        if (const auto it = cages.find(target_); it != cages.end()) {
            cage_ = std::move(it->second);
            cages.erase(it);
        }
        geometry_.execute(ctx);
        if (delete_) deletion_.execute(ctx);
        if (hide_) (void)setObjectVisible(cutter_, false);
    }
    void undo(UIContext& ctx) override {
        if (hide_) (void)setObjectVisible(cutter_, true);
        if (delete_) deletion_.undo(ctx);
        geometry_.undo(ctx);
        if (cage_.empty()) ctx.scene.base_mesh_cache.erase(target_);
        else ctx.scene.base_mesh_cache[target_] = std::move(cage_);
        cage_.clear();
    }
    Type getType() const override { return Type::Heavy; }
    std::string getDescription() const override { return description_; }
    bool isHeavyGeometry() const override { return true; }
    size_t getTriangleCount() const override { return geometry_.getTriangleCount(); }

private:
    std::string target_, cutter_, description_;
    FlatMeshGeometryCommand geometry_;
    DeleteObjectCommand deletion_;
    std::vector<std::shared_ptr<Triangle>> cage_;
    bool delete_ = false, hide_ = false;
};

} // namespace

std::string meshBooleanTargetProblem(const std::string& name) {
    if (!g_ctx) return "the scene is not ready";
    const std::vector<MeshPtr> found = meshesNamed(name);
    if (found.empty()) return "is not a mesh object";
    if (found.size() > 1) return "is made of several meshes";
    return targetProblem(*found[0]);
}

std::vector<std::string> meshBooleanCutters(const std::string& target) {
    std::vector<std::string> names;
    if (!g_ctx) return names;
    std::map<std::string, int> count;
    for (const auto& object : g_ctx->scene.world.objects) {
        if (!object || !object->isTriangleMesh()) continue;
        const auto& mesh = static_cast<const TriangleMesh&>(*object);
        if (mesh.nodeName.empty() || mesh.nodeName == target || !meshProblem(mesh).empty()) continue;
        ++count[mesh.nodeName];
    }
    for (const auto& [name, meshes] : count)
        if (meshes == 1) names.push_back(name);
    return names;
}

Result meshBoolean(const MeshBooleanRequest& request, MeshBooleanInfo& out) {
    out = {};
    if (!g_ctx) return notBound();
    if (!g_history) return Result::fail("rtapi has no SceneHistory bound");
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    MeshEdit::BooleanOperation operation;
    if (!MeshEdit::parseBooleanOperation(request.operation, operation)) return Result::fail("operation: expected union, difference or intersection");
    if (request.cutter_after != "hide" && request.cutter_after != "keep" && request.cutter_after != "delete")
        return Result::fail("cutter_after: expected hide, keep or delete");
    if (request.target == request.cutter && !request.target.empty()) return Result::fail("cutter: choose an object other than the target");

    // Leaving edit mode can write the mesh, so it happens before anything is read.
    const auto check = [&](MeshPtr& target, MeshPtr& cutter) {
        const Result r = findMesh(request.target, "target", true, target);
        return r.ok ? findMesh(request.cutter, "cutter", false, cutter) : r;
    };
    MeshPtr target, cutter;
    if (const Result r = check(target, cutter); !r.ok) return r;
    if (const std::string& edited = ui.active_mesh_edit_object_name; !edited.empty() && (edited == request.target || edited == request.cutter)) {
        ui.resetMeshEditState(*g_ctx);
        if (const Result r = check(target, cutter); !r.ok) return r;
    }

    const auto start = std::chrono::steady_clock::now();
    const Affine world = worldOf(*target);
    Affine toTarget;
    if (!relative(world, worldOf(*cutter), toTarget)) return Result::fail("target: \"" + request.target + "\" is scaled to zero");
    MeshEdit::BooleanMesh a, b, result;
    if (!readMesh(*target, nullptr, a)) return Result::fail("target: \"" + request.target + "\" has no source positions");
    if (!readMesh(*cutter, &toTarget, b)) return Result::fail("cutter: \"" + request.cutter + "\" has no source positions");
    MeshEdit::BooleanReport report;
    std::string error;
    if (!MeshEdit::meshBoolean(a, b, operation, result, report, error)) return Result::fail(error);

    TriangleMesh candidate;
    candidate.nodeName = request.target;
    candidate.transform = target->transform ? target->transform : std::make_shared<Transform>();
    candidate.geometry = writeMesh(result);
    if (!candidate.geometry) return Result::fail("the mesh buffers could not be created");
    GeometryNodesV2::rebakeFromOrig(candidate);
    const auto validation = MeshEdit::validateFlatMesh(candidate);
    if (!validation.valid)
        return Result::fail("the result failed validation: " + std::to_string(validation.degenerate_triangles) + " degenerate triangles, " +
                            std::to_string(validation.non_finite_vertices + validation.non_finite_normals) + " non-finite vertices");

    std::string lost;
    for (const std::string& name : target->geometry->listCustomAttributeNames()) lost += (lost.empty() ? "" : ", ") + name;
    if (!lost.empty()) report.warnings.push_back("per-vertex data of the target was dropped: " + lost);

    ObjectVisibility seen;
    const bool visible = getObjectVisibility(request.cutter, seen).ok && seen.visible_entries > 0;
    const std::string description = "Boolean " + request.operation + " " + request.target;
    auto command = std::make_unique<MeshBooleanCommand>(request.target, std::make_shared<DNA::GeometryDetail>(*target->geometry), candidate.geometry,
                                                        request.cutter, request.cutter_after, visible, description);
    command->execute(*g_ctx);
    g_history->record(std::move(command));
    ProjectManager::getInstance().markModified();
    if (request.cutter_after == "delete") {
        // A deleted object must not stay selected.
        const auto items = g_ctx->selection.multi_selection;
        for (const SelectableItem& item : items)
            if (item.name == request.cutter) g_ctx->selection.removeFromSelection(item);
    }

    out.target = request.target;
    out.cutter = request.cutter;
    out.operation = request.operation;
    out.cutter_after = request.cutter_after;
    out.vertices = result.materials.size();
    out.triangles = result.indices.size() / 3;
    out.surfaces = report.pieces;
    const double scale = std::fabs(world.determinant());
    out.volume_before = report.volume_before * scale;
    out.volume_after = report.volume_after * scale;
    out.warnings = std::move(report.warnings);
    out.milliseconds = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return Result::success();
}

} // namespace rtapi
