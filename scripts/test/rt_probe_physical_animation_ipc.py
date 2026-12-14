"""Smoke-test physical animation over the external IPC channel.

Run this against an already-playing, disposable animated character.  The
probe deliberately does not create or alter scene assets.  It configures the
target only when it is currently unconfigured, rejects malformed requests,
applies one bone impact, and waits for the response to settle.
"""

import argparse
import time

from rt_ipc import PLAYER_PIPE_NAME, RtIpc


def _wait_for(label, probe, timeout):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = probe()
        if last is not None:
            return last
        time.sleep(0.025)
    raise AssertionError(f"Timed out waiting for {label}: {last!r}")


def _check_status(status, character):
    assert isinstance(status, dict), status
    assert isinstance(status.get("configured"), bool), status
    assert isinstance(status.get("state"), str) and status["state"], status
    assert isinstance(status.get("peak_deg"), (int, float)), status
    assert isinstance(status.get("last_bone"), str), status
    if "character" in status:
        assert status["character"] == character, status
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--character", required=True,
                        help="Name of the disposable animated character")
    parser.add_argument("--bone", required=True,
                        help="Bone to use for the physical impact")
    parser.add_argument("--player", action="store_true",
                        help="Use the Player pipe instead of the Studio pipe")
    parser.add_argument("--timeout", type=float, default=4.0,
                        help="Seconds allowed for each animation phase")
    args = parser.parse_args()
    if not args.character.strip() or not args.bone.strip():
        parser.error("--character and --bone must be non-empty")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")

    ipc = RtIpc(PLAYER_PIPE_NAME if args.player else None) if args.player else RtIpc()
    configured_here = False

    def status():
        return _check_status(
            ipc.call("anim.physical.status", character=args.character),
            args.character)

    def rejected(method, **params):
        ok, message = ipc.try_call(method, **params)
        assert not ok, f"{method} unexpectedly accepted invalid input"
        assert message, f"{method} returned an empty validation error"

    try:
        before = status()
        if before["configured"]:
            raise AssertionError(
                "refusing to impact or reset an existing physical-animation configuration")
        configured = ipc.call("anim.physical.configure", character=args.character)
        configured_here = True
        assert isinstance(configured, dict), configured
        after_configure = status()
        assert after_configure["configured"], after_configure

        # These requests must fail before any runtime state is changed.
        rejected("anim.physical.configure", character="")
        rejected("anim.physical.configure", character=args.character, arms=[])
        rejected("anim.physical.configure", character=args.character,
                 arms=[dict(shoulder=args.bone, elbow=args.bone, hand=args.bone)])
        rejected("anim.physical.impact", character=args.character,
                 bone=args.bone, direction=[0.0, 0.0, 0.0], strength=0.5)
        rejected("anim.physical.impact", character=args.character,
                 bone=args.bone, direction=[1.0, 0.0, 0.0], strength=0.0)
        rejected("anim.physical.impact", character=args.character,
                 bone="", direction=[1.0, 0.0, 0.0], strength=0.5)

        def initial_balance():
            snapshot = status()
            return snapshot if snapshot["state"] == "balanced" else None

        baseline = _wait_for("initial physical animation balance",
                             initial_balance, args.timeout)
        impact = ipc.call("anim.physical.impact", character=args.character,
                          bone=args.bone, direction=[1.0, 0.0, 0.0], strength=0.5)
        assert isinstance(impact, dict), impact

        def physical_kick():
            snapshot = status()
            if (snapshot["state"] == "reacting" and
                    snapshot["peak_deg"] > baseline["peak_deg"]):
                return snapshot
            return None

        reacting = _wait_for("physical kick", physical_kick, args.timeout)
        assert reacting["last_bone"] == args.bone, reacting

        def physical_settle():
            snapshot = status()
            if (snapshot["state"] == "balanced" and
                    snapshot["peak_deg"] < reacting["peak_deg"]):
                return snapshot
            return None

        settled = _wait_for("physical response to settle", physical_settle,
                            args.timeout)
        assert settled["last_bone"] == args.bone, settled
        print("PASS physical animation IPC validation, impact, kick, and settle")
    finally:
        try:
            if configured_here:
                # Reset is limited to the configuration created by this probe.
                ipc.call("anim.physical.reset", character=args.character)
        finally:
            ipc.close()


if __name__ == "__main__":
    main()
