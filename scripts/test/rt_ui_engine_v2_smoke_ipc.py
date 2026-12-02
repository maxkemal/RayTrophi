"""Check the shared API contracts used by the Studio game tools.

Run externally against an open Studio. The optional Playtest cycle requires
a disposable scene because game modules can change its runtime state.
"""

import argparse
import copy
import math
import time
import uuid

from rt_ipc import RtIpc, RtIpcError


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exercise-disposable", action="store_true")
    args = parser.parse_args()
    ipc = RtIpc()
    try:
        for method, params, fields in (
            ("game.playtest", {"operation": "status"},
             ("active", "paused", "ejected", "step_pending", "steps_completed", "modules")),
            ("viewport.get_presentation_status", {}, ("requested_tier", "active_tier")),
            ("game.blackboard", {"operation": "status"}, ("scopes", "timers")),
            ("game.session", {"operation": "status"}, ("state", "events", "posted_events")),
            ("game.rules_v2", {"operation": "status"}, ("rules", "authored")),
            ("game.components", {"operation": "authored.status"}, ("entities",)),
            ("hud.status", {}, ("widgets", "revision")),
        ):
            result = ipc.call(method, **params)
            assert isinstance(result, dict) and all(field in result for field in fields), (
                method, fields, result
            )
            print(f"[PASS] {method}")

        overlay = ipc.call("game.debug_overlay")
        assert set(overlay) == {"colliders", "triggers", "domains", "paths"}, overlay
        assert all(type(value) is bool for value in overlay.values()), overlay
        toggled_overlay = ipc.call(
            "game.debug_overlay", config={"paths": not overlay["paths"]}
        )
        assert toggled_overlay == {
            **overlay,
            "paths": not overlay["paths"],
        }, toggled_overlay
        assert ipc.call("game.debug_overlay", config=overlay) == overlay
        try:
            ipc.call(
                "game.debug_overlay",
                config={"colliders": not overlay["colliders"], "domains": "invalid"},
            )
        except RtIpcError:
            assert ipc.call("game.debug_overlay") == overlay
        else:
            raise AssertionError("Invalid overlay patch was accepted")
        print("[PASS] debug overlay validation and atomic rejection")

        if args.exercise_disposable:
            probe_suffix = uuid.uuid4().hex[:8]
            for mode in (
                "scene_world", "terrain_environment", "lookdev_hair_paint",
                "sim_physics", "gameplay_ui",
            ):
                workspace = ipc.call("game.inspector_workspace", mode=mode)
                assert workspace["workspace_mode"] == mode, workspace
                assert isinstance(workspace["properties_tab"], int), workspace
            print("[PASS] five Inspector workspace routes")
            assert not ipc.call("game.playtest", operation="status")["active"], (
                "Stop the existing Playtest before running the disposable cycle"
            )

            # The collider-object query is deliberately read-only and exclusive:
            # it reports the live Jolt shape (or a pending build), rather than
            # changing the three persistent overlay toggles above.
            missing = "__missing_debug_collider__"
            for config, error in (
                ({"collider_object": missing, "colliders": True}, "one nonempty object name"),
                ({"collider_object": missing}, "enabled rigid collider not found"),
            ):
                ok, result = ipc.try_call("game.debug_overlay", config=config)
                assert not ok and error in str(result), (config, result)
            assert ipc.call("game.debug_overlay") == overlay

            missing_path = "__missing_debug_path__"
            ok, result = ipc.try_call(
                "game.debug_overlay", config={"path_object": missing_path, "paths": True}
            )
            assert not ok and "one nonempty object name" in str(result), result
            ok, result = ipc.try_call(
                "game.debug_overlay", config={"path_object": missing_path}
            )
            assert not ok and "enabled mover path not found" in str(result), result

            collider_fixtures = []

            def assert_live_shape(name, expected_shape, translation):
                response = ipc.call(
                    "game.debug_overlay", config={"collider_object": name}
                )
                assert response["object"] == name, response
                assert response["state"] in ("pending", "live"), response
                deadline = time.monotonic() + 5.0
                while response["state"] != "live":
                    assert time.monotonic() < deadline, response
                    time.sleep(0.05)
                    response = ipc.call(
                        "game.debug_overlay", config={"collider_object": name}
                    )
                assert response["shape"] == expected_shape, response
                triangles = response["triangles"]
                assert isinstance(triangles, list) and triangles, response
                for triangle in triangles:
                    assert isinstance(triangle, list) and len(triangle) == 3, response
                    for point in triangle:
                        assert isinstance(point, list) and len(point) == 3, response
                        assert all(isinstance(v, (int, float)) and math.isfinite(v)
                                   for v in point), response
                assert response["truncated"] is False, response
                points = [point for triangle in triangles for point in triangle]
                if expected_shape == "Box":
                    assert len(triangles) == 12, response
                    assert len({round(point[0], 4) for point in points}) > 2, response
                elif expected_shape == "Sphere":
                    assert len({round(point[1], 4) for point in points}) > 2, response
                    centers = [(min(p[axis] for p in points) + max(p[axis] for p in points)) / 2
                               for axis in range(3)]
                    assert all(abs(a - b) < 0.001 for a, b in zip(centers, translation)), centers

            frame = ipc.call("timeline.get_frame")
            particle_system = None
            try:
                # Exercise the runtime's generated collider proxies even on a
                # fresh scene. They must not override the authored body shape.
                if not ipc.call("particle.list_systems")["systems"]:
                    particle_system = ipc.call(
                        "particle.add_system", name="__phase4_jolt_proxy_probe"
                    )["id"]
                # Rotated box exercises world-space geometry, not merely the
                # authored mesh's unrotated bounds.
                fixtures = (
                    ("box", "static", "Box", [0, 1, 0], {"rotation": [0, 27, 0]}),
                    ("sphere", "static", "Sphere", [4, 1, 0], {}),
                    ("capsule", "static", "Capsule", [-4, 1, 0], {"scale": [1, 3, 1]}),
                    ("mesh", "static", "Mesh", [8, 1, 0], {}),
                    ("mesh", "dynamic", "ConvexHull", [-8, 2, 0], {}),
                )
                probes = []
                for index, (shape, motion, expected, translation, transform) in enumerate(fixtures):
                    name = f"__phase4_debug_collider_{index}_{probe_suffix}"
                    assert not ipc.call("scene.object_exists", name=name), name
                    created = ipc.call(
                        "scene.add_primitive", type="cube", name=name, size=1.0
                    )
                    collider_fixtures.append(created)
                    ipc.call("scene.set_transform", name=created, translation=translation,
                             **transform)
                    ipc.call(
                        "physics.add_body", object=created, motion_type=motion, shape=shape
                    )
                    probes.append((created, expected, translation))
                compound = f"__phase4_debug_compound_{probe_suffix}"
                assert not ipc.call("scene.object_exists", name=compound)
                vertices = [[x + 12 + offset, y + 1, z]
                            for offset in (0, 3)
                            for x, y, z in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1))]
                tetrahedron = [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3]
                ipc.call("blueprint.apply", document={
                    "version": 1,
                    "meshes": [{
                        "name": compound,
                        "positions": vertices,
                        "indices": tetrahedron + [index + 4 for index in tetrahedron],
                    }],
                })
                collider_fixtures.append(compound)
                ipc.call("physics.add_body", object=compound, motion_type="dynamic", shape="mesh")
                probes.append((compound, "StaticCompound", None))
                jolt_solve_before = ipc.call("perf.get", name="sim.jolt.solve")
                assert isinstance(jolt_solve_before, dict), jolt_solve_before
                baseline_count = (
                    jolt_solve_before["count"]
                    if jolt_solve_before.get("found")
                    else 0
                )
                ipc.call("physics.step", dt=1 / 60)
                jolt_solve_after = ipc.call("perf.get", name="sim.jolt.solve")
                assert jolt_solve_after.get("found") is True, jolt_solve_after
                assert jolt_solve_after["count"] > baseline_count, (
                    baseline_count, jolt_solve_after
                )
                assert math.isfinite(jolt_solve_after["last_ms"])
                assert jolt_solve_after["last_ms"] >= 0.0, jolt_solve_after
                assert jolt_solve_after["rss_measured"] is False, jolt_solve_after
                for probe in probes:
                    assert_live_shape(*probe)
                print("[PASS] live Jolt collider shape debug snapshots and solve perf")
            finally:
                for name in reversed(collider_fixtures):
                    try:
                        ipc.try_call("physics.remove_body", object=name)
                    finally:
                        ipc.call("scene.delete", name=name)
                if particle_system is not None:
                    ipc.call("particle.remove_system", system_id=particle_system)
                ipc.call("timeline.set_frame", frame=frame)

            mover_entity = f"__phase4_mover_path_{probe_suffix}"
            mover_mesh = {
                "version": 1,
                "meshes": [{
                    "name": mover_entity,
                    "positions": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                    "indices": [0, 1, 2],
                }],
            }
            assert not ipc.call("scene.object_exists", name=mover_entity), mover_entity
            ipc.call("blueprint.apply", document=mover_mesh)

            def patch_mover(config):
                return ipc.call(
                    "game.components",
                    operation="authored.patch",
                    config={"entities": {mover_entity: {"mover": config}}},
                )["entities"]

            try:
                for mover_config, error in (
                    ({"enabled": False, "targets": [[0, 0, 0], [1, 0, 0]]},
                     "enabled mover path not found"),
                    ({"enabled": True, "targets": [[0, 0, 0]]},
                     "enabled mover path not found"),
                ):
                    patch_mover(mover_config)
                    ok, result = ipc.try_call(
                        "game.debug_overlay", config={"path_object": mover_entity}
                    )
                    assert not ok and error in str(result), (mover_config, result)

                valid_mover = {
                    "enabled": True,
                    "targets": [[0, 0, 0], [2, 0, 0], [2, 0, 2]],
                    "duration_s": 1.0,
                    "active": True,
                    "loop": True,
                    "ping_pong": False,
                }
                patch_mover(valid_mover)
                response = ipc.call(
                    "game.debug_overlay", config={"path_object": mover_entity}
                )
                assert set(response) == {
                    "object", "points", "active", "segment_index", "direction",
                    "loop", "ping_pong",
                }, response
                assert response["object"] == mover_entity, response
                assert response["points"] == valid_mover["targets"], response
                assert response["active"] is True, response
                assert response["segment_index"] == 0, response
                assert response["direction"] == 1, response
                assert response["loop"] is True and response["ping_pong"] is False, response
                assert ipc.call("game.debug_overlay") == overlay
                print("[PASS] mover path debug snapshot and validation")
            finally:
                ipc.call(
                    "game.components",
                    operation="authored.patch",
                    config={"entities": {mover_entity: None}},
                )
                ipc.call("scene.delete", name=mover_entity)

            entity = "__phase4_component_probe"
            authored = ipc.call("game.components", operation="authored.status")["entities"]
            assert entity not in authored, entity

            def patch(entities):
                return ipc.call(
                    "game.components", operation="authored.patch", config={"entities": entities}
                )["entities"]

            try:
                assert patch({entity: {"tags": ["probe_first"]}})[entity]["tags"] == ["probe_first"]
                assert patch({entity: {"tags": ["probe_second"]}})[entity]["tags"] == ["probe_second"]
                try:
                    patch({entity: {"tags": ["must_not_commit"]}, entity + "_invalid": 1})
                except RtIpcError:
                    pass
                else:
                    raise AssertionError("Invalid component patch was accepted")
                after = ipc.call("game.components", operation="authored.status")["entities"]
                assert after[entity]["tags"] == ["probe_second"], after
            finally:
                assert entity not in patch({entity: None})
            print("[PASS] authored component create, replace, atomic rejection and remove")

            original_rules = copy.deepcopy(
                ipc.call("game.rules_v2", operation="status")["authored"]
            )
            assert isinstance(original_rules, list), original_rules
            probe_rules = [
                {
                    "id": "__phase4_action_parameter_probe",
                    "when": {"type": "event", "event": "interaction.use"},
                    "actions": [
                        {
                            "type": "var.add",
                            "scope": "scene",
                            "name": "__phase4_action_value",
                            "delta": 1.0,
                        }
                    ],
                }
            ]
            try:
                configured = ipc.call(
                    "game.rules_v2", operation="configure", config={"rules": probe_rules}
                )
                assert configured["authored"] == probe_rules, configured

                edited_rules = copy.deepcopy(configured["authored"])
                edited_rules[0]["actions"][0]["delta"] = 7.0
                edited = ipc.call(
                    "game.rules_v2", operation="configure", config={"rules": edited_rules}
                )
                assert edited["authored"] == edited_rules, edited

                invalid_rules = copy.deepcopy(edited_rules)
                invalid_rules[0]["actions"][0]["delta"] = "not-a-number"
                try:
                    ipc.call(
                        "game.rules_v2",
                        operation="configure",
                        config={"rules": invalid_rules},
                    )
                except RtIpcError as exc:
                    assert "var_add_requires_finite_delta" in str(exc), exc
                else:
                    raise AssertionError("Invalid Rules v2 action parameter was accepted")
                after_invalid = ipc.call("game.rules_v2", operation="status")
                assert after_invalid["authored"] == edited_rules, after_invalid
            finally:
                restored = ipc.call(
                    "game.rules_v2", operation="configure", config={"rules": original_rules}
                )
                assert restored["authored"] == original_rules, restored
            print("[PASS] Rules v2 action parameter edit, validation rejection and restore")

            try:
                started = ipc.call("game.playtest", operation="start")
                assert started["active"]
                try:
                    ipc.call("game.playtest", operation="step")
                except RtIpcError as error:
                    assert "paused Playtest" in str(error), error
                else:
                    raise AssertionError("Step was accepted while Playtest was running")
                paused = ipc.call("game.playtest", operation="pause")
                assert paused["active"] and paused["paused"], paused
                queued = ipc.call("game.playtest", operation="step")
                assert queued["step_pending"], queued
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    status = ipc.call("game.playtest", operation="status")
                    if not status["step_pending"]:
                        break
                    time.sleep(0.05)
                else:
                    raise AssertionError("Queued Playtest step did not run")
                assert status["paused"] and status["steps_completed"] == paused["steps_completed"] + 1
                time.sleep(0.1)
                still_paused = ipc.call("game.playtest", operation="status")
                assert still_paused["steps_completed"] == status["steps_completed"]
                if started["third_person_ready"]:
                    ejected = ipc.call("game.playtest", operation="eject")
                    assert ejected["active"] and ejected["paused"] and ejected["ejected"]
                    possessed = ipc.call("game.playtest", operation="possess")
                    assert possessed["paused"] and not possessed["ejected"]
                else:
                    print("SKIP eject/possess: scene has no third-person character")
                resumed = ipc.call("game.playtest", operation="resume")
                assert resumed["active"] and not resumed["paused"]
            finally:
                stopped = ipc.call("game.playtest", operation="stop")
            assert not stopped["active"], stopped
            print("[PASS] Playtest transport")
        return 0
    finally:
        ipc.close()


if __name__ == "__main__":
    raise SystemExit(main())
