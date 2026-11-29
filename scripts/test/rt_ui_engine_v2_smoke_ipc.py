"""Check the shared API contracts used by the Studio game tools.

Run externally against an open Studio. The optional Playtest cycle requires
a disposable scene because game modules can change its runtime state.
"""

import argparse
import time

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
        assert set(overlay) == {"colliders", "triggers", "domains"}, overlay
        assert all(type(value) is bool for value in overlay.values()), overlay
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
