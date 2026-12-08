"""Exercise the input-acceptance RTP with real Windows keyboard events."""

import argparse
import ctypes
from ctypes import wintypes
import json
import math
from pathlib import Path
import sys
import time

from rt_game_authored_session_ipc import wait_for
from rt_game_interaction_ipc import same_matrix
from rt_ipc import PLAYER_PIPE_NAME, RtIpc


def window_input(window_prefix):
    user32 = ctypes.windll.user32
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.GetWindowTextW.argtypes = (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)

    def foreground():
        window = user32.GetForegroundWindow()
        title = ctypes.create_unicode_buffer(256)
        user32.GetWindowTextW(window, title, len(title))
        return window if title.value.startswith(window_prefix) else None

    print(f"Focus the {window_prefix} game window to start the input probe.", flush=True)
    window = wait_for("foreground game window", foreground, timeout=20)

    def press(scancode, seconds):
        assert foreground() == window, "The verified game window lost focus"
        user32.keybd_event(0, scancode, 0x8, 0)
        try:
            time.sleep(seconds)
        finally:
            user32.keybd_event(0, scancode, 0x8 | 0x2, 0)
        assert foreground() == window, "The verified game window lost focus"
        time.sleep(.3)

    def click(down, up):
        assert foreground() == window, "The verified game window lost focus"
        user32.mouse_event(down, 0, 0, 0, 0)
        try:
            time.sleep(.08)
        finally:
            user32.mouse_event(up, 0, 0, 0, 0)
        assert foreground() == window, "The verified game window lost focus"
        time.sleep(.3)

    return press, click


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--player", action="store_true", help="Use an open Player instead of Studio.")
    parser.add_argument("--pointer", action="store_true", help="Test the mouse binding from a closed door.")
    parser.add_argument("--exercise-disposable", action="store_true", required=True)
    args = parser.parse_args()
    if sys.platform != "win32":
        parser.error("This input probe requires Windows")

    ipc = RtIpc(PLAYER_PIPE_NAME) if args.player else RtIpc()
    started_here = False
    try:
        def game(operation):
            return ipc.call("game.session", operation=operation)

        project = Path(ipc.call("project.path"))
        saved = json.loads(project.read_text(encoding="utf-8-sig"))
        saved_bindings = saved["game_design"]["character_controller"]["input_bindings"]
        assert saved_bindings["forward"] == ["J"] and saved_bindings["interact"] == ["L"]
        assert saved_bindings["interact_mouse"] == "middle", saved_bindings
        profile = game("controller.status")["character_controller"]
        for action, binding in saved_bindings.items():
            assert profile["input_bindings"][action] == binding, (action, binding)

        if not args.player and not ipc.call("game.playtest", operation="status")["active"]:
            playtest = ipc.call("game.playtest", operation="start")
            started_here = playtest["active"]
            assert started_here and playtest["character_ready"], playtest

        status = game("interaction.status")
        assert status["ready"] and len(status["targets"]) == 1, status
        door = status["targets"][0]["object"]

        def door_matrix():
            return ipc.call("scene.get_world_transform", name=door)["matrix"]

        prefix = "RayTrophi Player" if args.player else "RayTrophi Studio"
        press, click = window_input(prefix)
        wait_for("door selection", lambda: (target := game("interaction.status")["selection"])
                 and target["type"] == "door")
        before = door_matrix()
        if args.pointer:
            click(0x2, 0x4)  # Left
            assert same_matrix(before, door_matrix()), "The old left-click binding moved the door"
            click(0x20, 0x40)  # Middle
        else:
            press(0x12, .12)  # E
            assert same_matrix(before, door_matrix()), "The old E binding moved the door"
            press(0x26, .12)  # L
        wait_for("door opened with the remapped binding",
                 lambda: not same_matrix(before, door_matrix()))

        def camera_target():
            return ipc.call("camera.get")["target"]

        # The door opens mid-reach: the reach animation (and the camera following it) keeps
        # moving for up to reach_duration after the door matrix first changes. Measuring W
        # from a moving origin failed intermittently, so wait for the camera to rest first.
        def camera_at_rest():
            a = camera_target()
            time.sleep(.25)
            b = camera_target()
            return b if math.dist(a, b) < .01 else None

        def snapshot():
            cam = ipc.call("camera.get")
            s = ipc.call("game.input_inject", status_only=True)
            return {"target": cam["target"], "eye": cam["position"], "feet": s["position"],
                    "yaw": s.get("yaw_deg"), "on_ground": s.get("on_ground"),
                    "velocity": s.get("velocity"), "suspended": s.get("suspended")}

        origin = wait_for("camera at rest after the door reach", camera_at_rest)
        w_before = snapshot()
        press(0x11, .55)  # W
        w_after = snapshot()
        if math.dist(origin, w_after["target"]) >= .08:
            # Tell apart "W drove the character" (feet moved) from "only the camera moved"
            # (rig/collision/editor navigation): the assert alone cannot.
            print("W diagnostics:", file=sys.stderr)
            for key in ("target", "eye", "feet"):
                print(f"  {key}: moved {math.dist(w_before[key], w_after[key]):.3f} m "
                      f"{w_before[key]} -> {w_after[key]}", file=sys.stderr)
            for key in ("yaw", "on_ground", "velocity", "suspended"):
                print(f"  {key}: {w_before[key]} -> {w_after[key]}", file=sys.stderr)
        assert math.dist(origin, w_after["target"]) < .08, "The old W binding moved the character"
        press(0x24, .55)  # J
        wait_for("character moved with J", lambda: math.dist(origin, camera_target()) > .15)
        tested = "middle click opened; left click was inactive" if args.pointer else "L opened; E was inactive"
        print(f"PASS {prefix}: J moved; W was inactive; {tested}.")
    finally:
        try:
            if started_here:
                ipc.call("game.playtest", operation="stop")
        finally:
            ipc.close()


if __name__ == "__main__":
    main()
