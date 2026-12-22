#pragma once

#include "PlantBranchControlPoints.h"

// One gesture owns temporary tree-local points. Only release changes the recipe.
struct BranchStroke {
    struct Axis {
        std::string id;
        float radius;
        std::string host;
        double joint = 0;
        double end = 1;
        int segments = 1;

        double fraction(size_t i) const {
            return (std::min)(end, double(i) / segments);
        }
        std::vector<Vec3> path;
        std::vector<Vec3> controls;
        std::array<double, 3> controlOrigin{};
    };
    struct View {
        const Camera& camera;
        Matrix4x4 world;
        Matrix4x4 local;
        ImVec2 size = ImGui::GetIO().DisplaySize;
        Vec3 forward = (camera.lookat - camera.lookfrom).normalize();
        Vec3 right = forward.cross(camera.vup).normalize();
        Vec3 up = right.cross(forward).normalize();

        float scale(float depth) const {
            const float h = camera.orthographic ? camera.ortho_height :
                2 * depth * std::tan(camera.vfov * 3.14159265f / 360);
            return size.y / (std::max)(h, 0.001f);
        }

        float project(Vec3 point, ImVec2& pixel) const {
            const Vec3 delta = world.transform_point(point) - camera.lookfrom;
            const float depth = delta.dot(forward);
            pixel = {size.x * 0.5f + delta.dot(right) * scale(depth),
                     size.y * 0.5f - delta.dot(up) * scale(depth)};
            return depth;
        }

        Vec3 onPlane(ImVec2 mouse, Vec3 base) const {
            ImVec2 center;
            const float zoom = scale(project(base, center));
            return base + local.transform_vector(right * ((mouse.x - center.x) / zoom) +
                                                 up * ((center.y - mouse.y) / zoom));
        }
    };

    enum Tool { Idle, Draw, Edit, Shape, Prune };
    Tool mode = Idle;
    std::string source;
    uint64_t version = 0;
    std::vector<Axis> axes;
    int selected = 0;
    int handle = -1;
    bool whole = false;
    bool showAllHandles = false;
    std::string editAxis;
    int suspended = 0;
    int reattached = 0;
    json brush = {{"width", 1.0}, {"taper", 0.06}, {"shoots", 6}, {"reach", 1.0},
                  {"foliage", 1.0}, {"variation", 0}};
    bool dragging = false;
    std::string parent;
    double attach = 0;
    Vec3 origin{0.0f};
    Vec3 drawBase{0.0f};
    Vegetation::PlantDrawSurface surface;
    ImVec2 press{}, last{};
    std::vector<Vec3> path;

    void reset() {
        *this = BranchStroke{};
    }

    const json& items() const {
        static const json empty = json::array();
        return state.values.contains("branchSplines") ? state.values.at("branchSplines") : empty;
    }

    static Vec3 xyz(const json& point) {
        return Vec3(point[0].get<float>(), point[1].get<float>(), point[2].get<float>());
    }

    void apply(json branches, bool continuous = false) {
        auto params = state.values;
        if (branches.empty()) {
            params.erase("branchSplines");
        } else {
            params["branchSplines"] = std::move(branches);
        }
        submit(std::move(params), continuous);
    }

    void submit(json params, bool continuous = false) {
        json out;
        const auto gesture = continuous ? "branch/" + std::to_string(selected) : std::string{};
        const auto result = rtapi::vegetationDraft({{"action", "set"}, {"gesture", gesture},
            {"revision", state.draft.revision}, {"parameters", std::move(params)}}, out);
        updateScene(result);
    }

    void updateScene(const rtapi::Result& result) {
        if (!result.ok) {
            report(result, {});
        } else if (sceneEdit.enabled) {
            sceneEdit.queue();
        } else {
            start(false, true);
        }
    }

    static bool settings(json& b) {
        bool changed = false;
        auto preset = [&](int shoots, double foliage) {
            b["shoots"] = shoots;
            b["foliage"] = foliage;
            changed = true;
        };
        if (ImGui::Button("Leafy")) {
            preset(6, 1);
        }
        ImGui::SameLine();
        if (ImGui::Button("Twig")) {
            preset(2, 0.45);
        }
        ImGui::SameLine();
        if (ImGui::Button("Bare")) {
            preset(0, 0);
        }
        auto percent = [&](const char* name, const char* key, int lo, int hi) {
            int value = int(std::round(b.at(key).get<double>() * 100));
            ImGui::TextUnformatted(name);
            ImGui::SetNextItemWidth(-1);
            const auto label = std::string("##") + key;
            if (ImGui::SliderInt(label.c_str(), &value, lo, hi, "%d%%",
                                 ImGuiSliderFlags_AlwaysClamp)) {
                b[key] = value / 100.0;
                changed = true;
            }
        };
        percent("Thickness", "width", 20, 300);
        percent("Tip width", "taper", 1, 80);
        int shoots = b.at("shoots").get<int>();
        ImGui::TextUnformatted("Side shoots");
        ImGui::SetNextItemWidth(-1);
        if (ImGui::SliderInt("##shoots", &shoots, 0, 16, "%d", ImGuiSliderFlags_AlwaysClamp)) {
            b["shoots"] = shoots;
            changed = true;
        }
        ImGui::BeginDisabled(!shoots);
        percent("Shoot length", "reach", 20, 200);
        ImGui::EndDisabled();
        percent("Foliage", "foliage", 0, 200);
        if (ImGui::Button("Vary")) {
            b["variation"] = (b.at("variation").get<int>() + 1) % 1000001;
            changed = true;
        }
        return changed;
    }

#include "PlantBranchShape.h"

    void inspector() {
        if (ImGui::CollapsingHeader("Tree leaves")) {
            ImGui::PushID("treeLeafControls");
            SceneEditGesture gesture;
            for (const auto& field : state.schema) {
                const auto key = field.at("name").get<std::string>();
                if (key == "density" || key == "leafSize" || key == "leafWidth" ||
                    key == "leafSpacing" || key == "leafOpacity" || key == "leaf") {
                    drawField(field);
                }
            }
            ImGui::PopID();
        }
        if (suspended || reattached) {
            ImGui::TextWrapped("%d edits paused, %d strokes on a surviving parent. "
                "Restoring branch counts restores original links.", suspended, reattached);
        }
        if (mode == Prune || mode == Shape) {
            shapeInspector();
            return;
        }
        ImGui::TextUnformatted(mode == Draw ? "Draw branches" : "Edit branches");
        ImGui::TextWrapped(mode == Draw ?
            "Drag from the trunk or a branch. Release to grow. Esc cancels." :
            "Click any branch. Drag generated wood to bend it. Move the gold base "
            "to reattach a drawn fork. Esc cancels.");
        if (mode == Edit && !editAxis.empty()) {
            ImGui::TextWrapped("Selected %s", editAxis.c_str());
        }
        if (mode == Edit) {
            ImGui::Checkbox("Show all control points", &showAllHandles);
            ImGui::SetItemTooltip("Show every saved point for precise editing. The curve and source indices stay unchanged.");
        }
        if (mode == Draw) {
            ImGui::TextUnformatted("Next stroke");
            settings(brush);
        }
        ImGui::Separator();
        ImGui::Text("Drawn branches (%d / 24)", int(items().size()));
        for (const auto& b : items()) {
            const int id = b.at("id").get<int>();
            const auto name = "t/manual" + std::to_string(id);
            const auto visible = std::any_of(axes.begin(), axes.end(),
                [&](const Axis& a) { return a.id == name; });
            auto label = "Branch " + std::to_string(id);
            if (!visible && version == state.draft.revision) {
                label += " (pruned)";
            }
            if (ImGui::Selectable(label.c_str(), selected == id)) {
                selected = id;
                handle = -1;
                editAxis.clear();
                mode = Edit;
            }
        }
        if (mode != Edit) {
            return;
        }
        auto branches = items();
        for (size_t i = 0; i < branches.size(); ++i) {
            auto& b = branches[i];
            if (b.at("id") != selected) {
                continue;
            }
            ImGui::TextWrapped("Attached to %s", b.value("parent", "t").c_str());
            if (handle > 0 && handle < int(b["points"].size())) {
                auto p = b["points"][handle].get<std::array<float, 3>>();
                ImGui::Text("Point %d offset (m)", handle);
                ImGui::SetNextItemWidth(-1);
                if (ImGui::DragFloat3("##point", p.data(), 0.01f, -100, 100, "%.3f")) {
                    b["points"][handle] = p;
                    apply(std::move(branches), ImGui::IsMouseDown(0));
                    return;
                }
            }
            if (handle > 0 && handle < int(b["points"].size())) {
                auto& points = b["points"];
                ImGui::BeginDisabled(points.size() >= 32);
                const bool insert = ImGui::Button("Insert before");
                ImGui::EndDisabled();
                if (insert) {
                    const auto mid = (xyz(points[handle - 1]) + xyz(points[handle])) * 0.5f;
                    points.insert(points.begin() + handle, json::array({mid.x, mid.y, mid.z}));
                    apply(std::move(branches));
                    return;
                }
                ImGui::BeginDisabled(points.size() <= 2);
                const bool remove = ImGui::Button("Remove point");
                ImGui::EndDisabled();
                if (remove) {
                    points.erase(size_t(handle));
                    handle = -1;
                    apply(std::move(branches));
                    return;
                }
            }
            if (b.contains("brush")) {
                const auto name = "t/manual" + std::to_string(selected);
                for (const auto& axis : axes) {
                    if (axis.id == name) {
                        ImGui::Text("Base radius %.2f mm", axis.radius * 1000);
                        break;
                    }
                }
                ImGui::TextWrapped("Thickness is limited by the parent at the joint.");
                if (settings(b["brush"])) {
                    apply(std::move(branches), ImGui::IsMouseDown(0));
                    return;
                }
            } else {
                float r = b["radius"].get<float>();
                ImGui::TextUnformatted("Radius (m)");
                ImGui::SetNextItemWidth(-1);
                if (ImGui::DragFloat("##thickness", &r, 0.001f, 0.002f, 1, "%.3f",
                                     ImGuiSliderFlags_AlwaysClamp)) {
                    b["radius"] = r;
                    apply(std::move(branches), ImGui::IsMouseDown(0));
                    return;
                }
            }
            if (ImGui::Button("Fan out")) {
                json out;
                const auto result = rtapi::vegetationDraft({{"action", "fan_out"},
                    {"revision", state.draft.revision}, {"id", selected}}, out);
                updateScene(result);
                return;
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Add two rotated copies of this fork and its drawn branches.");
            }
            if (ImGui::Button("Remove branch")) {
                branches.erase(i);
                apply(std::move(branches));
            }
            break;
        }
    }

    bool refresh() {
        if (version == state.draft.revision && !axes.empty() &&
            (mode != Draw || !surface.grids.empty())) {
            return true;
        }
        dragging = false;
        axes.clear();
        json result;
        surface = {};
        const auto status = rtapi::vegetationDraftWithSurface(
            {{"action", "axes"}, {"revision", state.draft.revision}}, result,
            mode == Draw ? &surface : nullptr);
        if (!status.ok) {
            report(status, {});
            mode = Idle;
            return false;
        }
        version = state.draft.revision;
        suspended = int(result.at("inactive_edits").size());
        reattached = int(result.at("reattached_strokes").size());
        for (const auto& a : result.at("axes")) {
            Axis axis{a.at("id").get<std::string>(), a.at("radius").get<float>(),
                      a.at("parent").get<std::string>(), a.at("attach").get<double>(),
                      a.at("end").get<double>(), a.at("segments").get<int>()};
            for (const auto& p : a.at("points")) {
                axis.path.push_back(xyz(p));
            }
            if (a.contains("controls")) {
                axis.controlOrigin = a.at("control_origin").get<std::array<double, 3>>();
                for (const auto& p : a.at("controls")) {
                    axis.controls.push_back(xyz(p));
                }
            }
            axes.push_back(std::move(axis));
        }
        return true;
    }

    static float distance(ImVec2 a, ImVec2 b) {
        return std::hypot(a.x - b.x, a.y - b.y);
    }

    bool snapBark(const View& view, ImVec2 mouse) {
        const float zoom = view.scale(1.f);
        const Vec3 offset = view.right * ((mouse.x - view.size.x * 0.5f) / zoom) +
                            view.up * ((view.size.y * 0.5f - mouse.y) / zoom);
        const bool ortho = view.camera.orthographic;
        const Vec3 eye = view.local.transform_point(ortho ? view.camera.lookfrom + offset
                                                         : view.camera.lookfrom);
        const Vec3 ray = view.local.transform_vector(ortho ? view.forward
                                                          : view.forward + offset).normalize();
        Vegetation::PlantDrawSurface::Hit hit;
        if (!surface.nearest(eye, ray, hit)) {
            return false;
        }
        const auto& a = axes[hit.axis];
        const double t = a.fraction(hit.row) +
            hit.blend * (a.fraction(hit.row + 1) - a.fraction(hit.row));
        const double limit = std::clamp(a.end - 0.0001, 0.02, 0.98);
        parent = a.id;
        attach = std::clamp(t, 0.02, limit);
        const size_t k = (std::min)(a.path.size() - 2, size_t(attach * a.segments));
        const double span = a.fraction(k + 1) - a.fraction(k);
        const float u = span > 0 ? float((attach - a.fraction(k)) / span) : 0;
        origin = a.path[k] + (a.path[k + 1] - a.path[k]) * u;
        drawBase = eye + ray * hit.distance;
        return true;
    }

    bool snap(const View& view, ImVec2 mouse) {
        parent.clear();
        if (mode == Draw && snapBark(view, mouse)) {
            return true;
        }
        float best = 1e20f;
        const float unit = view.world.transform_vector(Vec3(1, 0, 0)).length();
        for (const auto& a : axes) {
            const bool graft = mode == Edit && dragging && handle == 0;
            if (graft && a.id == "t/manual" + std::to_string(selected)) {
                // Manual strokes are emitted in recipe order. Neither this limb
                // nor any later axis may be its parent.
                break;
            }
            if ((mode == Shape || mode == Prune || (mode == Edit && !graft)) && a.id == "t") {
                continue;
            }
            if (mode == Shape && a.end == 1 && a.id.rfind("t/manual", 0) == 0 &&
                a.id.find('/', 2) == std::string::npos) {
                continue; // drawn stems have precise controls in Edit
            }
            const int n = int(a.path.size()) - 1;
            ImVec2 p, q;
            float z = view.project(a.path.front(), p);
            for (int i = 0; i < n; ++i) {
                const float end = view.project(a.path[i + 1], q);
                if (z > 0.01f && end > 0.01f) {
                    const float x = q.x - p.x, y = q.y - p.y;
                    const float u = std::clamp(((mouse.x - p.x) * x + (mouse.y - p.y) * y) /
                        (std::max)(0.001f, x * x + y * y), 0.f, 1.f);
                    const float t = view.camera.orthographic ? u : u * z / ((1 - u) * end + u * z);
                    const float depth = z + t * (end - z);
                    const float d = distance(mouse, {p.x + u * x, p.y + u * y});
                    const double fraction = a.fraction(i) +
                        t * (a.fraction(i + 1) - a.fraction(i));
                    const float width = unit * a.radius * view.scale(depth) * float(1 - fraction);
                    const float score = (std::max)(0.f, d - width) + d * 0.05f + depth * 0.002f;
                    if (d <= width + ImGui::GetFontSize() * 0.48f && score < best) {
                        best = score;
                        parent = a.id;
                        const double hi = mode == Prune ? 0.999 : 0.98;
                        const auto limit = (std::max)(0.02, (std::min)(hi, a.end - 0.0001));
                        attach = std::clamp(fraction, 0.02, limit);
                        const int k = (std::min)(n - 1, int(attach * a.segments));
                        const double span = a.fraction(k + 1) - a.fraction(k);
                        const float u0 = span > 0 ? float((attach - a.fraction(k)) / span) : 0;
                        origin = a.path[k] + (a.path[k + 1] - a.path[k]) * u0;
                    }
                }
                p = q;
                z = end;
            }
        }
        drawBase = origin; // Pixel tolerance outside the silhouette of a fine twig.
        return !parent.empty();
    }

    static void curve(const View& view, const std::vector<Vec3>& points, bool smooth,
                      ImU32 color, float width) {
        std::vector<Vegetation::Ptt::Vec3> samples;
        for (const auto& p : points) {
            samples.push_back({p.x, p.y, p.z});
        }
        if (smooth && points.size() > 2) {
            samples = Vegetation::Ptt::catmullRomPoints(samples,
                std::clamp(int(points.size() - 1) * 4, 8, 48));
        }
        ImVec2 prev{}, pixel;
        bool visible = false;
        for (const auto& p : samples) {
            const bool next = view.project(Vec3(float(p.x), float(p.y), float(p.z)), pixel) > 0.01f;
            if (visible && next) {
                ImGui::GetForegroundDrawList()->AddLine(prev, pixel, color, width);
            }
            prev = pixel;
            visible = next;
        }
    }

    bool moveControl(const Axis& axis, json& offset) const {
        if (size_t(handle) >= axis.controls.size()) {
            return false;
        }
        const auto& p = path[handle];
        const auto& old = axis.controls[handle];
        const double caps[] = {state.values.value("widthCap", 0.0) * 0.5,
                               p.y > 0 ? state.values.value("heightCap", 0.0) : 0.0,
                               state.values.value("depthCap", 0.0) * 0.5};
        const float shown[] = {p.x, p.y, p.z};
        const float previous[] = {old.x, old.y, old.z};
        for (int i = 0; i < 3; ++i) {
            // Preserve exact source coordinates on untouched axes, especially
            // when float display precision is poor near the asymptote.
            if (shown[i] == previous[i]) {
                continue;
            }
            double source = 0;
            if (!Vegetation::Volume::unprojectControl(shown[i], caps[i], source)) {
                return false;
            }
            const double delta = source - axis.controlOrigin[i];
            if (std::abs(delta) > 100.0) {
                return false;
            }
            offset[i] = delta;
        }
        return true;
    }

    void finishStroke() {
        auto branches = items();
        if (mode == Draw) {
            int id = 1;
            for (const auto& b : branches) {
                id = (std::max)(id, b.at("id").get<int>() + 1);
            }
            json offsets = json::array();
            // The recipe starts on the parent axis. The next control is the
            // visible bark contact, even after simplifying a long stroke.
            offsets.push_back({0.f, 0.f, 0.f});
            const size_t first = (drawBase - origin).length() > 1e-5f ? 0 : 1;
            for (size_t i = first; i < path.size(); ++i) {
                const auto delta = path[i] - origin;
                offsets.push_back({delta.x, delta.y, delta.z});
            }
            branches.push_back({{"id", id}, {"parent", parent}, {"attach", attach},
                                {"radius", 1.0}, {"brush", brush},
                                {"points", std::move(offsets)}, {"smooth", true}});
            selected = id;
            handle = -1;
        } else {
            for (auto& b : branches) {
                if (b.at("id") == selected && handle == 0) {
                    if (parent.empty()) {
                        return;
                    }
                    b["parent"] = parent;
                    b["attach"] = attach;
                } else if (b.at("id") == selected && handle > 0 && handle < int(path.size())) {
                    const auto name = "t/manual" + std::to_string(selected);
                    const auto axis = std::find_if(axes.begin(), axes.end(),
                        [&](const Axis& a) { return a.id == name; });
                    if (axis == axes.end()) {
                        return;
                    }
                    if (axis->controls.empty()) {
                        const auto delta = path[handle] - origin;
                        b["points"][handle] = {delta.x, delta.y, delta.z};
                    } else if (!moveControl(*axis, b["points"][handle])) {
                        report(rtapi::Result::fail(
                            "Move the handle inside the pruning limits or increase them."), {});
                        return;
                    }
                }
            }
        }
        apply(std::move(branches));
    }

    void interact(const View& view, bool hover) {
        auto* ink = ImGui::GetForegroundDrawList();
        const auto mouse = ImGui::GetMousePos();
        const float dot = ImGui::GetFontSize() * 0.28f;
        constexpr auto green = IM_COL32(0, 174, 137, 255);
        constexpr auto white = IM_COL32(245, 255, 252, 255);
        const bool click = hover && ImGui::IsMouseClicked(0);
        if (mode == Shape || mode == Prune) {
            shapeGesture(view, hover, click);
            return;
        }
        if (!dragging && (sceneEdit.pending || sceneEdit.job.valid())) {
            for (const auto& axis : axes) {
                if (axis.id.rfind("t/manual", 0) == 0) {
                    if (mode == Draw || axis.id.find("/f") != std::string::npos) {
                        curve(view, axis.path, false, green, 2.0f);
                    }
                }
            }
        }
        if (mode == Draw && !dragging && hover && snap(view, mouse)) {
            ImVec2 p;
            view.project(drawBase, p);
            ink->AddCircleFilled(p, dot + 3, white);
            ink->AddCircleFilled(p, dot + 1, green);
            if (click && items().size() >= 24) {
                report(rtapi::Result::fail("Remove a branch before drawing more (limit 24)."), {});
            } else if (click) {
                dragging = true;
                press = last = mouse;
                path = {drawBase, drawBase};
            }
        }
        if (mode == Edit) {
            if (!dragging && !editAxis.empty()) {
                for (const auto& axis : axes) {
                    if (axis.id != editAxis) {
                        continue;
                    }
                    curve(view, axis.path, false, green, 3.0f);
                    for (size_t j = 1; j <= 3; ++j) {
                        const auto k = (axis.path.size() - 1) * j / 3;
                        ImVec2 marker;
                        if (k && view.project(axis.path[k], marker) > 0.01f) {
                            ink->AddCircleFilled(marker, dot, white);
                        }
                    }
                }
            }
            if (dragging && !editAxis.empty()) {
                shapeGesture(view, hover, false);
                return;
            }
            float nearest = 2.5f * dot;
            const bool picking = click && !dragging;
            for (const auto& b : items()) {
                const int id = b.at("id").get<int>();
                const auto name = "t/manual" + std::to_string(id);
                const auto axis = std::find_if(axes.begin(), axes.end(),
                    [&](const Axis& a) { return a.id == name; });
                if (axis == axes.end() || axis->end < 1) {
                    continue;
                }
                if (selected != id) {
                    curve(view, axis->path, false, IM_COL32(25, 180, 145, 160), 1.6f);
                    continue;
                }
                const Vec3 root = axis->path.front();
                auto controls = axis->controls;
                if (controls.empty()) {
                    for (const auto& offset : b.at("points")) {
                        controls.push_back(root + xyz(offset));
                    }
                }
                // Choose handles from the saved stroke, before applying the drag preview.
                const auto visibleIndices = visibleBranchControlIndices(controls, 9, showAllHandles);
                if (dragging && selected == id) {
                    if (handle == 0) {
                        if (hover && snap(view, mouse)) {
                            for (auto& p : controls) {
                                p = p + (origin - root);
                            }
                        } else {
                            parent.clear();
                        }
                    } else {
                        path[handle] = view.onPlane(mouse, path[handle]);
                        controls = path;
                    }
                }
                curve(view, controls, b.value("smooth", false), green, selected == id ? 3.f : 1.5f);
                for (const std::size_t index : visibleIndices) {
                    const int i = static_cast<int>(index);
                    ImVec2 p;
                    if (view.project(controls[i], p) <= 0.01f) {
                        continue;
                    }
                    const bool active = selected == id && handle == i;
                    ink->AddCircleFilled(p, dot + 1.5f, green);
                    ink->AddCircleFilled(p, dot, active || i == 0 ?
                        IM_COL32(255, 197, 76, 255) : white);
                    if (picking && distance(p, mouse) < nearest) {
                        nearest = distance(p, mouse);
                        selected = id;
                        editAxis.clear();
                        handle = i;
                        parent.clear();
                        origin = root;
                        path = controls;
                        press = mouse;
                        dragging = true;
                    }
                }
            }
            if (!dragging && hover && snap(view, mouse)) {
                const auto hit = std::find_if(axes.begin(), axes.end(),
                    [&](const Axis& a) { return a.id == parent; });
                if (hit != axes.end()) {
                    curve(view, hit->path, false, IM_COL32(255, 194, 68, 255), 3.0f);
                    if (click) {
                        handle = -1;
                        selected = 0;
                        editAxis = parent;
                        for (const auto& b : items()) {
                            const int id = b.at("id").get<int>();
                            if (hit->end == 1 && parent == "t/manual" + std::to_string(id)) {
                                selected = id;
                                editAxis.clear();
                                break;
                            }
                        }
                        if (!editAxis.empty()) {
                            shapeGesture(view, hover, true);
                            return;
                        }
                    }
                }
            }
        }
        if (!dragging) {
            return;
        }
        if (mode == Draw) {
            path.back() = view.onPlane(mouse, drawBase);
            if (distance(last, mouse) >= dot * 4 && ImGui::IsMouseDown(0)) {
                if (path.size() >= 31) {
                    for (int i = 1; i < 15; ++i) {
                        path[i] = path[i * 2];
                    }
                    path.resize(15);
                    path.push_back(view.onPlane(mouse, drawBase));
                }
                last = mouse;
                // Keep a distinct moving tip even if release occurs on this sample.
                path.push_back(view.onPlane(mouse, drawBase));
            }
            curve(view, path, true, IM_COL32(0, 56, 44, 230), 4);
            curve(view, path, true, green, 2.5f);
            ImVec2 base;
            view.project(drawBase, base);
            ink->AddCircleFilled(base, dot, white);
            ink->AddCircleFilled(mouse, dot, white);
        }
        if (!ImGui::IsMouseDown(0)) {
            dragging = false;
            if (hover && ImGui::IsMouseReleased(0) && distance(press, mouse) > 3) {
                if (mode == Draw && path.size() > 2 && distance(last, mouse) < 2) {
                    path.pop_back();
                }
                finishStroke();
            }
        }
    }

    bool draw(const Camera& camera, ImVec2 pos, ImVec2 size) {
        const auto key = state.target.at("source_id").get<std::string>();
        if (key != source) {
            reset();
            source = key;
        }
        const float em = ImGui::GetFontSize();
        if (size.x < 10 * em || size.y < 7 * em) {
            reset();
            return false;
        }
        const bool wasActive = mode != Idle;
        ImGui::SetNextWindowPos({pos.x + 0.5f * size.x, pos.y + size.y - em}, ImGuiCond_Always,
                                {0.5f, 1.f});
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, em * 0.65f);
        ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, em * 0.4f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(em * 0.4f, em * 0.4f));
        ImGui::Begin("##TreeBranchTools", nullptr, ImGuiWindowFlags_NoDecoration |
            ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_AlwaysAutoResize |
            ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
            ImGuiWindowFlags_NoMove);
        auto tool = [&](const char* label, Tool value) {
            const bool active = mode == value;
            if (active) {
                ImGui::PushStyleColor(ImGuiCol_Button, IM_COL32(0, 121, 95, 255));
            }
            if (ImGui::Button(label)) {
                mode = value;
                editAxis.clear();
                dragging = false;
            }
            if (active) {
                ImGui::PopStyleColor();
            }
        };
        tool("Draw", Draw);
        ImGui::SameLine();
        tool("Edit", Edit);
        if (size.x > 23 * em) {
            ImGui::SameLine();
        }
        tool("Shape", Shape);
        ImGui::SameLine();
        tool("Prune", Prune);
        if (size.x > 39 * em) {
            ImGui::SameLine();
        }
        {
            SceneEditGesture gesture;
            ImGui::BeginDisabled(dragging || !state.draft.undoCount());
            if (ImGui::Button("Undo")) {
                state.draft.step(false);
            }
            ImGui::EndDisabled();
            ImGui::SameLine();
            ImGui::BeginDisabled(dragging || !state.draft.redoCount());
            if (ImGui::Button("Redo")) {
                state.draft.step(true);
            }
            ImGui::EndDisabled();
        }
        if (mode != Idle) {
            if (size.x > 16 * em) {
                ImGui::SameLine();
            }
            tool("Done", Idle);
        }
        const float bottom = ImGui::GetWindowPos().y;
        ImGui::End();
        ImGui::PopStyleVar(3);
        if (mode == Idle) {
            return wasActive;
        }
        if (ImGui::GetIO().AppFocusLost) {
            dragging = false;
            return true;
        }
        if (ImGui::IsKeyPressed(ImGuiKey_Escape) || ImGui::IsMouseClicked(1)) {
            if (!dragging) {
                mode = Idle;
            }
            dragging = false;
            return true;
        }
        Matrix4x4 world;
        const auto object = state.target.at("object").get<std::string>();
        if (!rtapi::getObjectWorldTransform(object, world).ok || !refresh()) {
            reset();
            return true;
        }
        const ImVec2 end{pos.x + size.x, bottom};
        auto* ink = ImGui::GetForegroundDrawList();
        ink->PushClipRect(pos, end, true);
        const bool hover = ImGui::IsMouseHoveringRect(pos, end, false) &&
            !ImGui::GetIO().WantCaptureMouse && !ImGui::GetIO().WantTextInput;
        interact({camera, world, world.inverse()}, hover);
        ink->PopClipRect();
        return true;
    }
};

BranchStroke stroke;
