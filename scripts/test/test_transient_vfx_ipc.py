"""Opt-in external IPC smoke test for transient VFX effects.

This test never connects by default.  Run it from a separate terminal with
``--run`` while Studio (or ``--player``) is open.  It only uses transient
``game.effects`` preview operations and leaves authored effect presets intact.
"""

from __future__ import annotations

import argparse
import math
import time

from rt_ipc import PIPE_NAME, PLAYER_PIPE_NAME, RtIpc


KINDS = ("fire", "smoke", "explosion", "steam", "dust")


def config(kind: str, **overrides):
    action = {
        "type": "vfx.spawn",
        "kind": kind,
        "position": [0, 0, 0],
        "radius": 1,
        "seed": 1,
        "wind": [0, 0, 0],
    }
    duration_s = overrides.pop("duration_s", 0.3)
    if duration_s is not None:
        action["duration_s"] = duration_s
    action.update(overrides)
    return {"action": action}


def status(ipc: RtIpc):
    result = ipc.call("game.effects", operation="status", config={})
    assert isinstance(result.get("vfx", {}).get("active"), list), result
    assert isinstance(result.get("vfx", {}).get("gpu_bytes"), (int, float)), result
    return result


def expect_rejected(ipc: RtIpc, payload, label: str):
    ok, result = ipc.try_call("game.effects", operation="preview", config=payload)
    assert not ok, f"invalid {label} was accepted: {result!r}"


def wait_for(ipc, check, label):
    until = time.monotonic() + 5
    while time.monotonic() < until:
        state = status(ipc)["vfx"]
        assert not state["issue"], state
        if check(state):
            return
        time.sleep(.04)
    raise AssertionError(f"{label}: {state}")


def preview_center(ipc):
    # Player can move between previews. Off-screen fields are culled before allocation.
    camera = ipc.call("camera.get")
    eye = camera["position"]
    forward = [b - a for a, b in zip(eye, camera["target"])]
    length = math.hypot(*forward)
    assert length > .0001
    return [a + 2 * b / length for a, b in zip(eye, forward)]


def active_kind(state, kind: str):
    matches = [item for item in state["active"] if item.get("kind") == kind]
    assert matches, (kind, state)
    return matches[-1]


def run(pipe_name: str):
    ipc = RtIpc(pipe_name)
    cleanup = False
    try:
        before = status(ipc)
        vfx_before = before["vfx"]
        assert not vfx_before["active"], (
            "refusing to run with pre-existing transient VFX: "
            f"{vfx_before['active']!r}"
        )
        authored_before = before.get("authored")
        assert not vfx_before["gpu_bytes"], "field still in use"
        cleanup = True

        expect_rejected(ipc, config("not_a_vfx_kind"), "kind")
        expect_rejected(ipc, config("fire", radius=0), "radius")
        expect_rejected(ipc, config("fire", position=[0, 0]), "position")
        expect_rejected(ipc, config("fire", particles=-1), "particles below zero")
        expect_rejected(ipc, config("fire", particles=97), "particles above 96")
        expect_rejected(ipc, config("fire", particles=1.5), "fractional particles")
        expect_rejected(ipc, config("fire", light_gain=-0.01), "negative light_gain")
        expect_rejected(ipc, config("fire", light_gain=4.01), "light_gain above four")
        expect_rejected(ipc, config("fire", quality="cinematic"), "quality")
        expect_rejected(ipc, config("fire", physics_response=1), "non-bool physics_response")
        expect_rejected(ipc, config("fire", min_impact=-0.01), "negative min_impact")
        expect_rejected(ipc, config("fire", min_impact=100000.01), "min_impact above limit")
        assert status(ipc)["vfx"]["active"] == [], "invalid preview changed active VFX"

        # Omitted optional fields use the effect defaults. Keep these previews long
        # enough to inspect even when the application is servicing another viewport.
        fire_default = ipc.call(
            "game.effects", operation="preview",
            config=config("fire", position=preview_center(ipc), duration_s=None),
        )
        fire = active_kind(fire_default["vfx"], "fire")
        assert fire["particles"] > 0, fire
        assert fire["light_gain"] > 0, fire
        ipc.call("game.effects", operation="stop_preview", config={})

        smoke_default = ipc.call(
            "game.effects", operation="preview",
            config=config("smoke", position=preview_center(ipc), duration_s=None),
        )
        smoke = active_kind(smoke_default["vfx"], "smoke")
        assert smoke["duration_s"] == 2, smoke
        assert smoke["particles"] == 0 and smoke["light_gain"] == 0, smoke
        ipc.call("game.effects", operation="stop_preview", config={})
        wait_for(ipc, lambda v: not v["active"] and not v["gpu_bytes"], "default stop")

        dust = config("dust", position="$position", particles=20, physics_response=True,
                      min_impact=3, duration_s=3)
        point = preview_center(ipc)
        event = {"type": "physics.impact", "value": 2, "position": point, "normal": [1, 0, 0]}
        dust["event"] = event
        expect_rejected(ipc, dict(dust, event=dict(event, value=-1)), "preview event")
        filtered = ipc.call("game.effects", operation="preview", config=dust)
        assert not filtered["vfx"]["active"], filtered
        for name, value, scale in [("physics.impact", 12, 1), ("fracture.broken", 16, 2)]:
            event.update(type=name, value=value)
            result = ipc.call("game.effects", operation="preview", config=dust)
            item = active_kind(result["vfx"], "dust")
            assert item["radius"] == scale and item["particles"] == 20 * scale, item
            assert math.isclose(item["wind"][0], .6 * scale, abs_tol=1e-5), item
            assert math.isclose(item["position"][1], point[1] + .72 * scale, abs_tol=1e-4)
            ipc.call("game.effects", operation="stop_preview", config={})
            wait_for(ipc, lambda v: not v["active"] and not v["gpu_bytes"], "event stop")

        ipc.call("game.effects", operation="preview",
                 config=config("fire", position=preview_center(ipc), delay_s=10))
        assert status(ipc)["vfx"]["gpu_bytes"] == 0
        ipc.call("game.effects", operation="stop_preview", config={})
        for kind in KINDS:
            spawned = ipc.call("game.effects", operation="preview",
                               config=config(kind, position=preview_center(ipc), duration_s=1.2))
            active = spawned["vfx"]["active"]
            assert active, (kind, spawned)
            wait_for(ipc, lambda v: v["gpu_bytes"] > 0, kind+" GPU allocation")
            wait_for(ipc, lambda v: not v["active"] and not v["gpu_bytes"], kind+" expiry")

        ipc.call("game.effects", operation="preview",
                 config=config("smoke", position=preview_center(ipc), duration_s=15))
        wait_for(ipc, lambda v: v["gpu_bytes"] > 0, "restart")
        ipc.call("game.effects", operation="stop_preview", config={})
        wait_for(ipc, lambda v: not v["active"] and not v["gpu_bytes"], "manual stop")

        explicit = config(
            "fire",
            position=preview_center(ipc),
            duration_s=15,
            particles=48,
            light_gain=2.5,
            quality="high",
            physics_response=True,
            min_impact=12.5,
        )
        ipc.call("game.effects", operation="preview", config=explicit)
        explicit_state = status(ipc)["vfx"]
        explicit_active = active_kind(explicit_state, "fire")
        assert explicit_active["particles"] == 48, explicit_active
        assert explicit_active["light_gain"] == 2.5, explicit_active
        assert explicit_active["quality"] == "high", explicit_active
        assert explicit_active["physics_response"] is True, explicit_active
        assert explicit_active["min_impact"] == 12.5, explicit_active
        wait_for(ipc, lambda v: v["draw_lights"] == 1 and v["draw_particles"] == 48
                 and v["peak_steps"] == 36, "high quality detail draw")
        single_bytes = status(ipc)["vfx"]["gpu_bytes"]
        ipc.call("game.effects", operation="stop_preview", config={})
        wait_for(ipc, lambda v: not v["active"] and not v["gpu_bytes"], "explicit stop")

        overlap = config(
            "explosion", position=preview_center(ipc), duration_s=15,
            particles=24, light_gain=1.25, quality="low",
            physics_response=False, min_impact=0,
        )
        for _ in range(3):
            ipc.call("game.effects", operation="preview", config=overlap)
        wait_for(ipc, lambda v: len(v["active"]) == 3 and v["gpu_bytes"] > 0,
                 "three overlapping effects")
        shared_gpu_bytes = status(ipc)["vfx"]["gpu_bytes"]
        assert shared_gpu_bytes == single_bytes > 0
        wait_for(ipc, lambda v: v["draw_lights"] == 3 and v["draw_particles"] == 36
                 and v["peak_steps"] == 12, "low quality overlap")
        ipc.call("game.effects", operation="stop_preview", config={})
        wait_for(ipc, lambda v: not v["active"] and not v["gpu_bytes"], "overlap stop")
        assert not any(status(ipc)["vfx"][key] for key in
                       ("draw_lights", "draw_particles", "peak_steps"))

        after = status(ipc)
        assert after.get("authored") == authored_before, "preview changed authored effects"
        print(f"PASS transient VFX IPC preview/expiry for {', '.join(KINDS)}")
    finally:
        if cleanup:
            ipc.try_call("game.effects", operation="stop_preview", config={})
        ipc.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="connect to the running application")
    parser.add_argument("--player", action="store_true", help="use the Player pipe")
    parser.add_argument("--pipe", default=None, help="explicit named pipe path")
    args = parser.parse_args()
    if not args.run:
        print("SKIP: pass --run to execute against an already open application")
        return 0
    pipe = args.pipe or (PLAYER_PIPE_NAME if args.player else PIPE_NAME)
    run(pipe)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
