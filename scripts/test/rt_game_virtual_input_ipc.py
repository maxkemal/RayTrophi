"""Live IPC verification for the shared game.input_inject endpoint.

Default mode runs non-mutating status and error checks against an open Studio
or Player instance. Pass --exercise-disposable on a disposable scene to run
live move, look_delta, and queue-clear injections (starting Studio Playtest
when needed and restoring it on exit).
"""

import argparse
import math
import sys
import time

from rt_ipc import PIPE_NAME, PLAYER_PIPE_NAME, RtIpc, RtIpcError

STATUS_KEYS = {
    "active",
    "queued",
    "remaining_seconds",
    "ready",
    "suspended",
    "position",
    "yaw",
    "pitch",
}


def wait_for(label, probe, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = probe()
        if result is not None and result is not False:
            return result
        time.sleep(0.05)
    raise AssertionError(f"Timed out waiting for {label}")


def assert_status_schema(status):
    assert isinstance(status, dict), f"Expected dict status, got {type(status).__name__}"
    missing = STATUS_KEYS - set(status)
    assert not missing, f"Missing status keys: {sorted(missing)} in {status}"
    assert isinstance(status["active"], bool), status
    assert isinstance(status["queued"], int) and not isinstance(status["queued"], bool), status
    assert status["queued"] >= 0, status
    assert isinstance(status["remaining_seconds"], (int, float)) and not isinstance(
        status["remaining_seconds"], bool
    ), status
    assert math.isfinite(status["remaining_seconds"]) and status["remaining_seconds"] >= 0.0, status
    assert isinstance(status["ready"], bool), status
    assert isinstance(status["suspended"], bool), status
    pos = status["position"]
    assert isinstance(pos, list) and len(pos) == 3, status
    assert all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in pos
    ), status
    for angle_key in ("yaw", "pitch"):
        angle = status[angle_key]
        assert isinstance(angle, (int, float)) and not isinstance(angle, bool), status
        assert math.isfinite(angle), status


def angle_diff(a, b):
    return abs(math.atan2(math.sin(a - b), math.cos(a - b)))


def verify_validation_errors(ipc, expect_param_validation):
    ok_move, err_move = ipc.try_call("game.input_inject", move=[1.0])
    assert not ok_move, "Invalid 1-element move array unexpectedly succeeded"
    if expect_param_validation:
        assert "move must be a 2-element number array" in err_move, err_move

    ok_action, err_action = ipc.try_call("game.input_inject", action="invalid_virtual_action")
    assert not ok_action, "Unknown action unexpectedly succeeded"
    if expect_param_validation:
        assert "unknown action" in err_action, err_action

    ok_dur, err_dur = ipc.try_call("game.input_inject", duration_s="not_a_number")
    assert not ok_dur, "Non-numeric duration_s unexpectedly succeeded"
    if expect_param_validation:
        assert "duration_s must be a number" in err_dur, err_dur


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--player",
        action="store_true",
        help="Connect to an open Player pipe instead of Studio (never calls game.playtest).",
    )
    parser.add_argument(
        "--pipe",
        default=None,
        help="Explicit Windows named-pipe path (overrides --player default).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=5.0,
        help="Timeout in seconds for readiness and state polling (default: 5.0).",
    )
    parser.add_argument(
        "--exercise-disposable",
        action="store_true",
        help="Run mutating move, look_delta, and clear tests on a disposable scene.",
    )
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite")

    pipe_name = args.pipe or (PLAYER_PIPE_NAME if args.player else PIPE_NAME)
    ipc = RtIpc(pipe_name)
    started_here = False
    try:
        def status():
            result = ipc.call("game.input_inject", status_only=True)
            assert_status_schema(result)
            return result

        empty_status = ipc.call("game.input_inject")
        assert_status_schema(empty_status)
        explicit_status = status()
        print(
            f"PASS status schema (ready={explicit_status['ready']}, "
            f"active={explicit_status['active']}, queued={explicit_status['queued']})"
        )

        if not args.exercise_disposable:
            expect_param_errors = explicit_status["ready"] and (
                args.player or ipc.call("game.playtest", operation="status")["active"]
            )
            verify_validation_errors(ipc, expect_param_validation=expect_param_errors)
            print("PASS validation errors (mutating checks skipped without --exercise-disposable)")
            return 0

        if not args.player:
            playtest = ipc.call("game.playtest", operation="status")
            if not playtest["active"]:
                started = ipc.call("game.playtest", operation="start")
                started_here = bool(started["active"])
                assert started_here, f"Could not start Studio Playtest: {started}"

        def poll_ready():
            s = status()
            return s if s["ready"] else None

        def poll_idle():
            s = status()
            return s if not s["active"] else None

        ready_state = wait_for(
            "third-person controller ready",
            poll_ready,
            timeout=args.timeout,
        )
        assert ready_state["ready"], ready_state

        verify_validation_errors(ipc, expect_param_validation=True)
        print("PASS validation errors")

        cleared = ipc.call("game.input_inject", clear=True)
        assert_status_schema(cleared)
        assert cleared["active"] is False and cleared["queued"] == 0, cleared

        moved_dist = 0.0
        for move_vec in ([0.0, 1.0], [0.0, -1.0], [1.0, 0.0], [-1.0, 0.0]):
            before_move = status()
            initial_pos = list(before_move["position"])
            injected_move = ipc.call("game.input_inject", move=move_vec, duration_s=0.4)
            assert_status_schema(injected_move)
            assert injected_move["active"] is True, injected_move
            assert injected_move["remaining_seconds"] > 0.0, injected_move

            time.sleep(0.55)
            after_move = wait_for(
                "move injection completion",
                poll_idle,
                timeout=args.timeout,
            )
            moved_dist = math.dist(after_move["position"], initial_pos)
            if moved_dist > 1e-4:
                break
        assert moved_dist > 1e-4, (
            f"Expected position change after move injection, got {initial_pos} -> {after_move['position']}"
        )
        print(f"PASS move injection (delta={moved_dist:.4f}m)")

        initial_yaw = after_move["yaw"]
        injected_look = ipc.call("game.input_inject", look_delta=[0.25, 0.0], duration_s=0.1)
        assert_status_schema(injected_look)
        assert injected_look["active"] is True, injected_look

        after_look = wait_for(
            "look_delta injection completion",
            poll_idle,
            timeout=args.timeout,
        )
        yaw_delta = angle_diff(after_look["yaw"], initial_yaw)
        assert yaw_delta > 1e-3, (
            f"Expected yaw change after look_delta injection, got {initial_yaw} -> {after_look['yaw']}"
        )
        print(f"PASS look_delta injection (yaw_delta={yaw_delta:.4f}rad)")

        queued = ipc.call("game.input_inject", move=[0.0, 1.0], duration_s=2.0)
        assert_status_schema(queued)
        assert queued["active"] is True, queued
        ipc.call("game.input_inject", move=[1.0, 0.0], duration_s=1.0)
        cleared_after = ipc.call("game.input_inject", clear=True)
        assert_status_schema(cleared_after)
        assert cleared_after["active"] is False and cleared_after["queued"] == 0, cleared_after
        settled = status()
        assert settled["active"] is False and settled["queued"] == 0, settled
        print("PASS clear=true reset active=False and queued=0")
        return 0
    finally:
        cleanup_error = None
        if args.exercise_disposable:
            try:
                ipc.try_call("game.input_inject", clear=True)
                if started_here:
                    ipc.call("game.playtest", operation="stop")
            except RtIpcError as exc:
                cleanup_error = exc
        try:
            ipc.close()
        finally:
            if cleanup_error is not None and sys.exc_info()[0] is None:
                raise cleanup_error


if __name__ == "__main__":
    raise SystemExit(main())
