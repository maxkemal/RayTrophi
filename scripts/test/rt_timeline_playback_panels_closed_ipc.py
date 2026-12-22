"""timeline.play must advance with every bottom editor closed.

Playback used to live in TimelineWidget::draw, so with the panel hidden IPC said
`playing: true` while the frame never moved and a dropped body hung in the air.
Run from an external terminal with an EMPTY scene:

    python scripts/test/rt_timeline_playback_panels_closed_ipc.py

Restores range, playhead and bottom editor. `--seconds N` sets the sample length.
"""
import argparse
import sys
import time

from rt_ipc import RtIpc

results = []


def check(name, passed, detail):
    results.append(bool(passed))
    print("PASS" if passed else "FAIL", name, "-", detail, flush=True)


def loop_count(call):
    section = call("perf.get", name="loop.frame")
    return section["count"] if section.get("found") else None


def measure(call, seconds):
    """Return (timeline frames/s, frame-loop iterations/s) during playback."""
    call("timeline.set_frame", frame=0)
    call("timeline.play")
    time.sleep(0.3)  # skip the start transient
    first, loops0, t0 = call("timeline.transport"), loop_count(call), time.perf_counter()
    time.sleep(seconds)
    last, loops1, t1 = call("timeline.transport"), loop_count(call), time.perf_counter()
    call("timeline.pause")
    loops = None if loops0 is None or loops1 is None else (loops1 - loops0) / (t1 - t0)
    return (last["frame"] - first["frame"]) / (t1 - t0), loops


def check_rate(call, name, fps, seconds):
    rate, loops = measure(call, seconds)
    # At most one timeline frame per loop turn: a slow viewport lowers the target.
    target = fps if loops is None else min(fps, loops)
    detail = "%.1f frames/s, animation fps %d, loop %s/s" % (
        rate, fps, "unknown" if loops is None else "%.1f" % loops)
    slack = 1.5 / seconds  # one frame of sampling error at each end
    check(name, 0.8 * target - slack <= rate <= 1.05 * fps + slack, detail)
    if loops is not None and loops < fps:
        print("  NOTE the viewport is slower than fps: a double advance would be hidden")


def play_to_stop(call, timeout):
    call("timeline.play")
    deadline = time.monotonic() + timeout
    state = call("timeline.transport")
    while state["playing"] and time.monotonic() < deadline:
        time.sleep(0.05)
        state = call("timeline.transport")
    return state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=3.0)
    seconds = parser.parse_args().seconds

    client = RtIpc()
    call = client.call
    before = call("timeline.transport")
    if "fps" not in before:
        sys.exit("old binary: timeline.transport has no 'fps'; rebuild Studio first")
    if before["playing"]:
        sys.exit("pause the timeline first")
    if call("fluid.list_domains")["domains"]:
        sys.exit("use an empty scene: playback would step the domains in this one")
    editor = call("editor.get_state")["bottom_editor"]
    fps = before["fps"]
    try:
        call("timeline.set_range", start_frame=0, end_frame=100000)
        call("editor.set_bottom_editor", name="none")
        time.sleep(0.2)
        state = call("editor.get_state")
        check("TP1 every bottom editor closed", state["bottom_editor"] == "none",
              state["bottom_editor"])
        check_rate(call, "TP2 closed panels: plays at animation fps", fps, seconds)

        held = call("timeline.transport")["frame"]
        time.sleep(0.4)
        now = call("timeline.transport")
        check("TP3 pause holds the frame", now["frame"] == held and not now["playing"],
              "%d -> %d" % (held, now["frame"]))

        # The range is changed while no panel exists to adopt it.
        call("timeline.set_frame", frame=0)
        call("timeline.set_range", start_frame=0, end_frame=12)
        time.sleep(0.2)
        if before["loop"]:
            print("SKIP TP4 end of range: Loop is on in the timeline toolbar")
        else:
            end = play_to_stop(call, 12 / fps * 5 + 5)
            check("TP4 stops at the new end frame",
                  not end["playing"] and end["frame"] == 12,
                  "frame %d, playing %s" % (end["frame"], end["playing"]))

        call("timeline.set_range", start_frame=0, end_frame=100000)
        call("editor.set_bottom_editor", name="dope_sheet")
        time.sleep(0.2)
        check_rate(call, "TP5 open panel: same speed, no double advance", fps, seconds)
    finally:
        try:
            call("timeline.pause")
            call("timeline.set_range", start_frame=before["start_frame"],
                 end_frame=before["end_frame"])
            # A resting playhead may legally sit outside the range; set_frame refuses it.
            client.try_call("timeline.set_frame", frame=before["frame"])
            call("editor.set_bottom_editor", name=editor)
        finally:
            client.close()
    if not all(results):
        sys.exit(1)
    print("PASS TP1-TP5")


if __name__ == "__main__":
    main()
