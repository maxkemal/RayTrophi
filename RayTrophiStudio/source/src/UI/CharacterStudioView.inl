// Included only by CharacterStudioPanel.cpp. No editor state in the Player.
#include "../Api/RtApiInternal.h"
#include "Api/RtApiProject.h"
#include "SceneSelection.h"
#include "TriangleMesh.h"
#include "Transform.h"
#include "Camera.h"
#include "scene_ui.h"
#include <unordered_set>

namespace CharacterStudio {
namespace {
struct Session {
    std::string character;
    std::unordered_set<std::string> names;
    std::shared_ptr<Camera> original, preview;
    std::shared_ptr<TriangleMesh> ground;
    SceneSelection selection;
    std::string bone, owner, anchor, selectionOwner;
    std::vector<std::string> bones;
    int shading = 0;
};
Session session;

void refresh() {
    g_viewport_raster_cache_invalid = true;
    g_viewport_raster_rebuild_pending = true;
    g_camera_dirty = true;
    rtapi::g_ctx->start_render = true;
}

std::shared_ptr<TriangleMesh> groundAt(const Vec3& center, float radius) {
    auto mesh = std::make_shared<TriangleMesh>();
    mesh->transform = std::make_shared<Transform>();
    mesh->nodeName = "__CharacterStudioGround";
    mesh->transient = true;
    auto& g = *mesh->geometry;
    g.resize_vertices(4);
    for (const char* key : {"P", "P_orig", "N", "N_orig"}) {
        g.add_attribute<Vec3>(key);
        auto* data = g.get_attribute_data_mut<Vec3>(key);
        for (int i = 0; i < 4; ++i) {
            data[i] = key[0] == 'N' ? Vec3(0.f, 1.f, 0.f) :
                center + Vec3((i & 1) ? radius : -radius, -.002f, (i & 2) ? radius : -radius);
        }
    }
    g.add_attribute<Vec2>("uv");
    g.add_attribute<uint16_t>("materialID");
    g.indices = {0, 2, 1, 1, 2, 3};
    return mesh;
}

void leave() {
    if (!session.preview) return;
    auto* context = rtapi::g_ctx;
    if (context && context->scene.camera == session.preview) {
        auto& view = context->scene.rigView;
        context->scene.camera = session.original;
        context->selection = session.selection;
        view.character = session.owner;
        view.bone = session.bone;
        view.selected_bones = session.bones;
        view.selection_character = session.selectionOwner;
        view.selection_anchor = session.anchor;
        constexpr const char* modes[] = {"solid", "material", "rendered", "matcap"};
        rtapi::setViewportShading(modes[std::clamp(session.shading, 0, 3)]);
    }
    session = {};
    if (context) refresh();
}
} // namespace

bool isolated() {
    return session.preview && rtapi::g_ctx && rtapi::g_ctx->scene.camera == session.preview;
}

std::string currentShadingMode() {
    constexpr const char* modes[] = {"solid", "material", "rendered", "matcap"};
    return modes[std::clamp(::ui.viewport_settings.shading_mode, 0, 3)];
}

bool filter(const Objects& objects, Objects& visible) {
    if (!isolated()) return false;
    for (const auto& object : objects) {
        auto mesh = std::dynamic_pointer_cast<TriangleMesh>(object);
        if (mesh && session.names.count(mesh->nodeName)) visible.push_back(mesh);
    }
    visible.push_back(session.ground);
    return true;
}

bool pick(UIContext& ctx, const Ray& ray) {
    if (!isolated()) return false;
    float distance = 1e30f;
    int index = -1;
    std::shared_ptr<TriangleMesh> best;
    uint32_t face = 0;
    const auto& objects = ctx.scene.world.objects;
    for (size_t i = 0; i < objects.size(); ++i) {
        auto mesh = std::dynamic_pointer_cast<TriangleMesh>(objects[i]);
        if (!mesh || !session.names.count(mesh->nodeName)) continue;
        HitRecord hit;
        if (mesh->hit(ray, .001f, distance, hit)) {
            distance = hit.t;
            face = hit.tri_face;
            best = mesh;
            index = static_cast<int>(i);
        }
    }
    if (best) ctx.selection.selectObject(best, index, best->nodeName, face);
    else ctx.selection.clearSelection();
    return true;
}

void maintain(bool panelOpen) {
    if (!session.preview) return;
    if (!panelOpen || !isolated() || !rtapi::objectExists(*session.names.begin())) leave();
}

rtapi::Result enter(const std::string& character) {
    auto* context = rtapi::g_ctx;
    if (!context || !context->scene.camera) return rtapi::Result::fail("studio_requires_camera");
    if (rtapi::renderJobActive()) return rtapi::Result::fail("scene_locked");
    if (character.empty()) {
        leave();
        return rtapi::Result::success();
    }
    auto& scene = context->scene;
    std::unordered_set<std::string> names;
    for (const auto& model : scene.importedModelContexts) {
        if (model.importName == character) {
            names.insert(model.rigBoundMeshes.begin(), model.rigBoundMeshes.end());
            break;
        }
    }
    if (names.empty()) return rtapi::Result::fail("studio_requires_bound_character");
    Vec3 low(1e20f), high(-1e20f);
    for (const auto& object : scene.world.objects) {
        auto mesh = std::dynamic_pointer_cast<TriangleMesh>(object);
        if (!mesh || !names.count(mesh->nodeName)) continue;
        AABB box;
        if (!mesh->bounding_box(0.f, 0.f, box)) continue;
        low = Vec3((std::min)(low.x, box.min.x), (std::min)(low.y, box.min.y),
                   (std::min)(low.z, box.min.z));
        high = Vec3((std::max)(high.x, box.max.x), (std::max)(high.y, box.max.y),
                    (std::max)(high.z, box.max.z));
    }
    if (!(low.y < high.y)) return rtapi::Result::fail("studio_missing_geometry");
    leave();
    const int shading = ::ui.viewport_settings.shading_mode;
    auto result = rtapi::setViewportShading("material");
    if (!result) return result;
    const Vec3 center = (high + low) * .5f;
    const float span = (high - low).length();
    session.original = scene.camera;
    session.preview = std::make_shared<Camera>(*scene.camera);
    session.preview->lookat = center;
    session.preview->lookfrom = center + Vec3(1.65f, .28f, .48f) * span;
    session.preview->vup = Vec3(0.f, 1.f, 0.f);
    session.preview->vfov = 42.f;
    session.preview->orthographic = false;
    session.preview->pivot_valid = false;
    session.preview->update_camera_vectors();
    session.ground = groundAt(Vec3(center.x, low.y, center.z), 6.f * span);
    session.shading = shading;
    session.character = character;
    session.names = std::move(names);
    session.selection = context->selection;
    session.owner = scene.rigView.character;
    session.bone = scene.rigView.bone;
    session.bones = scene.rigView.selected_bones;
    session.selectionOwner = scene.rigView.selection_character;
    session.anchor = scene.rigView.selection_anchor;
    // Project serialization uses scene.cameras, never this private navigation copy.
    scene.camera = session.preview;
    context->selection.clearSelection();
    std::vector<RigAuthoring::BoneView> bones;
    if (rtapi::listRigBones(character, bones) && !bones.empty()) {
        rtapi::selectRigBone(character, bones.front().name);
    }
    requestOpen();
    refresh();
    return rtapi::Result::success();
}
} // namespace CharacterStudio

rtapi::Result rtapi::characterStudioView(const std::string& character) {
    return CharacterStudio::enter(character);
}
