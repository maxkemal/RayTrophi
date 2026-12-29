#include "Api/RtApiMech.h"
#include "Api/RtApiInternal.h"
#include "Mech/MechChaseCamera.h"
#include "Mech/MechScene.h"
#include "RigidBodySystem.h"
#include "ProjectManager.h"
#include <filesystem>
#include <fstream>

namespace rtapi {
Result mechCommand(const std::string &op, const nlohmann::json &params, nlohmann::json &output) {
    if (!g_ctx) {
        return notBound();
    }
    using namespace Mech;
    try {
        if (op == "get_chase_camera") {
            const auto& cfg = chaseCamera().config();
            output = {
                {"mode", MechChaseCamera::modeName(cfg.mode)},
                {"distance", cfg.distance},
                {"height", cfg.height},
                {"stiffness", cfg.stiffness},
                {"look_ahead", cfg.lookAhead},
                {"speed_pullback", cfg.speedPullback},
                {"min_ground_clearance", cfg.minGroundClearance}
            };
            return Result::success();
        }
        if (op == "set_chase_camera") {
            auto cfg = chaseCamera().config();
            if (params.contains("mode")) {
                if (!params["mode"].is_string()) {
                    return Result::fail("mode must be a string (chase, hood, free)");
                }
                ChaseCameraMode parsed = cfg.mode;
                if (!MechChaseCamera::parseMode(params["mode"].get<std::string>(), parsed)) {
                    return Result::fail("invalid mode (expected chase, hood, or free)");
                }
                cfg.mode = parsed;
            }
            auto readFinite = [&](const char* key, float& dst) -> bool {
                if (!params.contains(key)) return true;
                if (!params[key].is_number()) return false;
                const double v = params[key].get<double>();
                if (!std::isfinite(v)) return false;
                dst = static_cast<float>(v);
                return true;
            };
            if (!readFinite("distance", cfg.distance) ||
                !readFinite("height", cfg.height) ||
                !readFinite("stiffness", cfg.stiffness) ||
                !readFinite("look_ahead", cfg.lookAhead) ||
                !readFinite("speed_pullback", cfg.speedPullback) ||
                !readFinite("min_ground_clearance", cfg.minGroundClearance)) {
                return Result::fail("chase camera numeric parameters must be finite numbers");
            }
            chaseCamera().setConfig(cfg);
            const auto& applied = chaseCamera().config();
            output = {
                {"ok", true},
                {"mode", MechChaseCamera::modeName(applied.mode)},
                {"distance", applied.distance},
                {"height", applied.height},
                {"stiffness", applied.stiffness},
                {"look_ahead", applied.lookAhead},
                {"speed_pullback", applied.speedPullback},
                {"min_ground_clearance", applied.minGroundClearance}
            };
            ProjectManager::getInstance().markModified();
            return Result::success();
        }
        const auto name = params.at("name").get<std::string>();
        if (name.empty()) {
            return Result::fail("missing rig name");
        }
        auto &scene = g_ctx->scene;
        auto &items = instances(scene);
        auto it = items.find(name);
        const bool create = op == "create" || op == "load";
        if (create && it != items.end()) {
            return Result::fail("rig exists: " + name);
        }
        if (!create && it == items.end()) {
            return Result::fail("unknown rig: " + name);
        }
        if (op == "get") {
            output = serialize(it->second.rig);
            return Result::success();
        }
        if (op == "get_channels" || op == "state") {
            auto &item = it->second;
            output = op == "state" ? saveState(item.state) : Json(item.channels);
            if (op == "state") {
                output["mode"] = item.mode;
                output["driver"] = item.driver;
                output["channels"] = item.channels;
                output["physics"] = item.mode == "vehicle"
                    ? (item.vehicle && item.vehicle->valid() ? "active" : "waiting")
                    : "kinematic";
            } else {
                for (const auto &[key, value] : item.state.derived) {
                    output[key] = value;
                }
            }
            return Result::success();
        }
        std::filesystem::path path;
        if (op == "load" || op == "save") {
            const auto file = params.at("path").get<std::string>();
            if (!file.ends_with(".mech.json") || file.find('\0') != std::string::npos) {
                return Result::fail("expected a .mech.json path");
            }
            path = std::filesystem::path(std::u8string(file.begin(), file.end()));
            if (op == "save") {
                std::ofstream stream(path);
                stream << serialize(it->second.rig).dump(2);
                stream.close();
                if (!stream) {
                    return Result::fail("cannot write rig");
                }
                output = {{"name", name}, {"path", file}};
                return Result::success();
            }
        }
        if (renderJobActive()) {
            return Result::fail("render job active");
        }
        std::string error;
        if (create) {
            Instance item;
            Json doc;
            if (op == "load") {
                std::ifstream stream(path);
                if (!stream) {
                    return Result::fail("cannot read rig");
                }
                stream >> doc;
            } else {
                doc = params.at("definition");
            }
            if (!parse(doc, item.rig, error) || !bindRig(scene, item, error)) {
                return Result::fail(error);
            }
            items.emplace(name, std::move(item));
        } else if (op == "remove") {
            restore(scene, it->second);
            items.erase(it);
        } else if (op == "set_channel") {
            const auto key = params.at("channel").get<std::string>();
            const auto value = params.at("value").get<double>();
            if (key.empty() || !std::isfinite(value) || it->second.state.derived.count(key)) {
                return Result::fail("invalid or derived channel");
            }
            if (!validDriveChannel(it->second.rig, key, value)) {
                return Result::fail("requires drivetrain, drive.range 0/1/2 or lock value 0..1");
            }
            it->second.channels[key] = value;
        } else if (op == "set_part") {
            auto &item = it->second;
            auto doc = serialize(item.rig);
            const auto &patch = params.at("part");
            const auto id = patch.at("id").get<std::string>();
            auto &parts = doc.at("parts");
            auto part = std::find_if(parts.begin(), parts.end(),
                                     [&](const Json &p) { return p.at("id") == id; });
            if (part == parts.end()) {
                return Result::fail("unknown part: " + id);
            }
            if (patch.contains("object") && patch.at("object") != part->at("object")) {
                return Result::fail("recreate rig to change bound object");
            }
            part->update(patch);
            Definition next;
            if (!parse(doc, next, error)) {
                return Result::fail(error);
            }
            restore(scene, item);
            item.state.visible.clear();
            item.rig = std::move(next);
        } else if (op == "set_mode") {
            const auto mode = params.at("mode").get<std::string>();
            if (mode != "kinematic" && mode != "vehicle") {
                return Result::fail("unsupported mode");
            }
            if (mode == "vehicle") {
                if (!scene.rigid_body_system || !scene.rigid_body_system->ensureSharedWorld()) {
                    return Result::fail("physics world unavailable");
                }
                setPhysicsWorld(scene, scene.rigid_body_system->joltWorld());
            } else if (it->second.vehicle) {
                it->second.vehicle.reset();
            }
            it->second.mode = mode;
        } else if (op == "set_driver") {
            const bool enabled = params.contains("enabled") ? params.at("enabled").get<bool>()
                               : params.value("active", true);
            setDriverVehicle(scene, name, enabled);
        } else if (op == "reset") {
            Vec3 pos;
            const Vec3* pPos = nullptr;
            if (params.contains("position")) {
                const auto& a = params.at("position");
                if (!a.is_array() || a.size() != 3) {
                    return Result::fail("position must be [x, y, z]");
                }
                pos = Vec3(a[0].get<float>(), a[1].get<float>(), a[2].get<float>());
                if (!std::isfinite(pos.x) || !std::isfinite(pos.y) || !std::isfinite(pos.z)) {
                    return Result::fail("position values must be finite");
                }
                pPos = &pos;
            }
            double yaw = 0.0;
            const double* pYaw = nullptr;
            if (params.contains("yaw")) {
                yaw = params.at("yaw").get<double>();
                if (!std::isfinite(yaw)) {
                    return Result::fail("yaw must be finite");
                }
                pYaw = &yaw;
            }
            if (!resetVehicle(scene, name, pPos, pYaw)) {
                return Result::fail("unknown rig: " + name);
            }
        } else {
            return Result::fail("unknown mechanical operation");
        }
        tick(scene, 0.);
        ProjectManager::getInstance().markModified();
        output = {{"name", name}, {"ok", true}};
        return Result::success();
    } catch (const std::exception &e) {
        return Result::fail(e.what());
    }
}
} // namespace rtapi
