"""Live IPC acceptance of game.input_record (G3): record, save, load and replay player input.

Run on an EMPTY Studio scene. The script builds its own floor, configures a first-person
controller, starts Studio Playtest, records a scripted sequence (walk, turn, walk, jump, walk),
saves it to the temp dir, restarts the Playtest (player back at spawn), replays the file and
checks the divergence report:

  1. status/validation errors (unknown op, bad types, replay before any recording)
  2. start needs a possessed Playtest; frames + checkpoints accumulate while injecting
  3. save/load round trip; a wrong-version or malformed file is rejected with a clear error
  4. replay finishes, checked > 0, max_position_error_m below the tolerance
  5. the player ends where the recording ended (final checkpoint)

Everything it creates is deleted and the previous controller profile is restored on exit.
Replay accuracy note: the controller steps on a fixed 1/60 s motor, so the replay feeds the
recorded dt back (use_recorded_dt); the default tolerance here is looser than the 0.05 m default.
"""

import argparse
import json
import math
import os
import sys
import tempfile
import time

from rt_ipc import PIPE_NAME, RtIpc, RtIpcError

TOLERANCE_M = 0.25


def wait_for(label, probe, timeout=15.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = probe()
        if result:
            return result
        time.sleep(0.05)
    raise AssertionError(f"Timed out waiting for {label}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipe", default=None)
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument("--tolerance", type=float, default=TOLERANCE_M)
    args = parser.parse_args()
    ipc = RtIpc(args.pipe or PIPE_NAME)
    failures = []
    created = []
    original_cfg = None
    path = os.path.join(tempfile.gettempdir(), "rt_input_record_test.json")
    bad_path = os.path.join(tempfile.gettempdir(), "rt_input_record_bad.json")

    def check(ok, msg):
        print(("PASS " if ok else "FAIL ") + msg)
        if not ok:
            failures.append(msg)

    def rec(op, **config):
        return ipc.call("game.input_record", operation=op, config=config)

    def try_rec(op, **config):
        return ipc.try_call("game.input_record", operation=op, config=config)

    def status():
        return ipc.call("game.input_inject", status_only=True)

    def playtest(op):
        return ipc.call("game.playtest", operation=op)

    def restart_playtest():
        if playtest("status")["active"]:
            playtest("stop")
        started = playtest("start")
        assert started["active"], started
        wait_for("controller ready", lambda: status() if status()["ready"] else None, args.timeout)
        # Studio suspends the controller while unfocused unless virtual input is queued.
        ipc.call("game.input_inject", move=[0.0, 0.0], duration_s=2.5, replace=True)
        wait_for("landed", lambda: status()["on_ground"] and not status()["active"],
                 args.timeout)

    try:
        original_cfg = ipc.call("game.session", operation="controller.status").get(
            "character_controller") or {}

        # ---- 1: validation without a session -----------------------------------------------
        st = rec("status")
        check(st["recording"] is False and st["replaying"] is False, f"idle status {st}")
        ok, err = try_rec("bogus")
        check(not ok and "operation must be" in err, f"unknown op rejected: {err}")
        ok, err = try_rec("save")
        check(not ok and "path" in err, f"save without path rejected: {err}")
        ok, err = try_rec("start", watch="not-a-list")
        check(not ok, f"start with bad watch type rejected: {err}")

        real = ipc.call("scene.add_primitive", type="cube", name="ir_floor", size=1.0)
        created.append(real)
        ipc.call("scene.set_transform", name=real, translation=[0.0, -0.2, 0.0],
                 scale=[60.0, 0.4, 60.0])
        cfg = {"enabled": True, "view": "first_person", "character": "",
               "capsule_height": 1.8,
               "first_person": {"eye_height": 1.65, "fov_deg": 75.0, "body": "hidden"},
               "jump_speed": 5.0, "gravity": 9.81, "coyote_time_s": 0.1,
               "jump_buffer_s": 0.1, "colliders": [real], "spawn": [0.0, 1.0, 0.0]}
        ipc.call("game.session", operation="controller.configure", config=cfg)

        if playtest("status")["active"]:
            playtest("stop")
        ok, err = try_rec("start")
        check(not ok, f"start refused outside Playtest: {err}")

        # ---- 2: record -----------------------------------------------------------------------
        restart_playtest()
        ok, err = try_rec("replay")
        check(not ok and "no recording" in err, f"replay without recording rejected: {err}")
        start_pos = status()["position"]
        s = rec("start", checkpoint_every=15)
        check(s["recording"] is True, "recording started")
        ok, err = try_rec("start")
        check(not ok and "already recording" in err, f"double start rejected: {err}")

        ipc.call("game.input_inject", move=[0.0, 1.0], duration_s=0.8)
        ipc.call("game.input_inject", look_delta=[0.6, 0.0], duration_s=0.3)
        ipc.call("game.input_inject", move=[0.0, 1.0], sprint=True, duration_s=0.8)
        ipc.call("game.input_inject", action="jump", duration_s=0.0)
        ipc.call("game.input_inject", move=[0.5, 0.5], duration_s=0.8)
        wait_for("input queue idle", lambda: not status()["active"], args.timeout)
        time.sleep(0.6)  # let the jump land
        mid = rec("status")
        check(mid["frames"] > 30 and mid["checkpoints"] >= 2,
              f"frames={mid['frames']} checkpoints={mid['checkpoints']} while recording")
        stopped = rec("stop")
        end_pos = status()["position"]
        check(stopped["frames"] > 30 and stopped["checkpoints"] >= 3,
              f"stopped: {stopped['frames']} frames, {stopped['checkpoints']} checkpoints")

        # ---- 3: save / load -------------------------------------------------------------------
        saved = rec("save", path=path)
        check(os.path.isfile(path) and saved["frames"] == stopped["frames"],
              f"saved {path}")
        with open(path, "r", encoding="utf-8") as fh:
            doc = json.load(fh)
        check(doc.get("format") == "rt_input_recording" and doc.get("version") == 1
              and len(doc["frames"]) == stopped["frames"] and doc["frames"][0][0] == 0,
              "file has format/version/frames")
        check(any(f[7] & (1 << 6) for f in doc["frames"]), "a frame carries the jump bit")
        check(any(abs(f[5]) > 1e-4 for f in doc["frames"]), "a frame carries the look delta")
        loaded = rec("load", path=path)
        check(loaded["frames"] == stopped["frames"], "load round trip")

        doc_bad = dict(doc, version=2)
        with open(bad_path, "w", encoding="utf-8") as fh:
            json.dump(doc_bad, fh)
        ok, err = try_rec("load", path=bad_path)
        check(not ok and "version" in err, f"wrong version rejected: {err}")
        doc_bad = dict(doc, frames=[[0, "x"]])
        with open(bad_path, "w", encoding="utf-8") as fh:
            json.dump(doc_bad, fh)
        ok, err = try_rec("load", path=bad_path)
        check(not ok and "frame" in err, f"malformed frame rejected: {err}")
        ok, err = try_rec("load", path=os.path.join(tempfile.gettempdir(), "no_such_rec.json"))
        check(not ok, f"missing file rejected: {err}")

        # ---- 4/5: replay from the spawn state ---------------------------------------------------
        restart_playtest()
        rec("load", path=path)
        r = rec("replay", position_tolerance_m=args.tolerance)
        check(r["active"] is True, "replay started")
        ok, err = try_rec("start")
        check(not ok, f"start refused during replay: {err}")
        report = wait_for("replay finished",
                          lambda: (lambda t: t if t["finished"] else None)(rec("replay_status")),
                          args.timeout)
        check(report["checked"] >= 3, f"checked {report['checked']} checkpoints")
        check(report["max_position_error_m"] <= args.tolerance,
              f"max position error {report['max_position_error_m']:.4f} m <= {args.tolerance}")
        print(f"     diverged={report['diverged']} first={report['first_divergent_tick']} "
              f"mismatched={report['mismatched_total']} max_angle="
              f"{report['max_angle_error_rad']:.4f} rad")
        check(report["max_angle_error_rad"] < 0.05, "yaw/pitch followed the recorded look")
        time.sleep(0.4)
        final = status()["position"]
        d = math.dist(final, end_pos)
        check(d <= args.tolerance, f"replay ended {d:.3f} m from the recorded end")
        moved = math.dist(final, start_pos)
        check(moved > 1.0, f"player actually travelled {moved:.2f} m")
        check(report["diverged"] is False or report["max_position_error_m"] <= args.tolerance,
              "divergence report consistent")

        # replay_stop with nothing running
        ok, err = try_rec("replay_stop")
        check(not ok, f"replay_stop without replay rejected: {err}")
    except Exception as exc:  # noqa: BLE001 - report and fail
        print(f"FAIL exception: {exc}")
        failures.append(str(exc))
    finally:
        try:
            ipc.try_call("game.input_record", operation="replay_stop", config={})
            ipc.try_call("game.input_record", operation="stop", config={})
            ipc.try_call("game.input_inject", clear=True)
            if playtest("status")["active"]:
                playtest("stop")
            if original_cfg is not None:
                ipc.try_call("game.session", operation="controller.configure",
                             config=original_cfg)
            for name in created:
                ipc.try_call("scene.delete", name=name)
        except RtIpcError as exc:
            print(f"cleanup failed: {exc}", file=sys.stderr)
        for p in (path, bad_path):
            try:
                os.remove(p)
            except OSError:
                pass
        ipc.close()
    print("PASS" if not failures else f"FAIL ({len(failures)} failed)")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
