"""Verify park ambience in the open Player.

Run this read-only probe from a separate terminal. Use --expect-disabled for
the shipping park scenes. For a scene with an authored ambience binding, the
default check waits at least 11 seconds to verify that playback loops.
"""

import argparse
import time

from rt_ipc import PLAYER_PIPE_NAME, RtIpc


def run(ipc: RtIpc, wait_seconds: float, expect_disabled: bool) -> None:
    project = ipc.call("project.path")
    status = ipc.call("paint.wet_demo", operation="status", config={})
    park = status.get("park_life", {})
    ambience = park.get("ambience")
    assert isinstance(ambience, dict), ("park_life.ambience missing", project, park)
    if expect_disabled:
        assert not ambience["configured"] and not ambience["started"], ambience
        assert not ambience["source"] and not ambience["error"], ambience
        print("PASS: park ambience is disabled in", project)
        return
    assert ambience.get("configured") is True, ambience
    assert ambience.get("error", "") == "", ambience
    source_id = ambience["source"]
    source = next(e for e in ipc.call("audio.list")["emitters"] if e["id"] == source_id)
    assert source["loop"] and not source["spatial"], source

    time.sleep(wait_seconds)

    status = ipc.call("paint.wet_demo", operation="status", config={})
    park = status.get("park_life", {})
    ambience = park.get("ambience")
    assert ambience.get("started") is True, ambience
    assert ambience["source"] == source_id, ambience
    runtime = ipc.call("audio.source_runtime", id=source_id)
    assert runtime.get("playing") is True, (ambience, runtime)
    assert runtime.get("playback_state") == "playing", runtime
    print("PASS: park ambience autoplay is still playing after %.1f seconds" % wait_seconds)
    print("Project:", project)
    print("Ambience:", ambience)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", type=float, default=11.0,
                        help="seconds to wait before checking the looping source")
    parser.add_argument("--expect-disabled", action="store_true",
                        help="verify that the scene does not start an ambience source")
    args = parser.parse_args()
    if not args.expect_disabled and args.wait < 11.0:
        parser.error("--wait must be at least 11 seconds")
    ipc = RtIpc(pipe_name=PLAYER_PIPE_NAME)
    try:
        run(ipc, args.wait, args.expect_disabled)
    finally:
        ipc.close()


if __name__ == "__main__":
    main()
