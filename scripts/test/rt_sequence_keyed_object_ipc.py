"""render.start_sequence must pose keyed objects in every saved frame.

Frame numbers advanced and no error was returned while the object stayed at its
first pose, so this checks both the scene transform and the saved pixels.
Run from a terminal with Studio open on a new scene (default camera). ~20 s.
Images go to a temporary folder and are deleted.
"""
import glob
import sys
import tempfile
import time

import numpy as np
from PIL import Image

from rt_ipc import RtIpc

NAME = "T_SeqKeyed"
LAST = 4
DISTANCE = 6.0
MOVED = 4.0   # 8-bit levels in a 160x90 box-filtered image; render noise stays <= 1


def main():
    client = RtIpc()
    call = client.call
    before = call("timeline.transport")
    if before["playing"]:
        raise SystemExit("Pause the timeline first")
    if call("project.path"):
        raise SystemExit("Use a new, unsaved scene")
    results = []

    def check(tag, passed, detail):
        results.append(passed)
        print("PASS" if passed else "FAIL", tag, "-", detail, flush=True)

    def x():
        return call("scene.get_transform", name=NAME)["translation"][0]

    def render(editor):
        call("editor.set_bottom_editor", name=editor)
        # Start away from the first frame: it must still be posed.
        call("timeline.set_frame", frame=LAST)
        time.sleep(0.3)
        seen = {}
        with tempfile.TemporaryDirectory() as folder:
            call("render.start_sequence", output_dir=folder, spp=4,
                 start_frame=0, end_frame=LAST)
            deadline = time.monotonic() + 30
            while True:
                status = call("render.sequence_status")
                if not status["active"]:
                    break
                if time.monotonic() > deadline:
                    call("render.cancel_sequence")
                    return seen, None
                seen[status["current_frame"]] = x()
                time.sleep(0.02)
            images = []
            for path in sorted(glob.glob(folder + "/*.png")):
                with Image.open(path) as image:
                    images.append(np.asarray(image.convert("RGB").resize(
                        (160, 90), Image.BOX)).astype(float))
        return seen, images

    created = False
    try:
        call("scene.add_primitive", type="cube", name=NAME, size=3.0)
        created = True
        call("timeline.set_range", start_frame=0, end_frame=24)
        call("anim.insert_key", object_name=NAME, channel="location", frame=0, value=[0, 0, 0])
        call("anim.insert_key", object_name=NAME, channel="location", frame=LAST,
             value=[DISTANCE, 0, 0])
        shots = {}
        for editor in ("none", "dope_sheet"):
            seen, images = render(editor)
            shots[editor] = images
            check(f"SQ1 {editor}: sequence finishes", images is not None and len(images) == LAST + 1,
                  "timed out" if images is None else f"{len(images)} images")
            if not images:
                continue
            xs = [round(v, 2) for _, v in sorted(seen.items())]
            check(f"SQ2 {editor}: the object moves during the render",
                  len(xs) >= 3 and max(xs) - min(xs) > DISTANCE * 0.5, str(xs))
            steps = [round(float(np.abs(a - b).max()), 1) for a, b in zip(images, images[1:])]
            check(f"SQ3 {editor}: every saved frame differs from the one before",
                  bool(steps) and min(steps) > MOVED, str(steps))
        if all(shots.get(e) for e in ("none", "dope_sheet")):
            diff = max(float(np.abs(a - b).max()) for a, b in zip(shots["none"], shots["dope_sheet"]))
            check("SQ4 closed and open panels give the same frames", diff <= MOVED, f"max {diff:.1f}")
    finally:
        call("editor.set_bottom_editor", name="none")
        if created:
            for frame in (0, LAST):
                client.try_call("anim.remove_key", object_name=NAME, frame=frame)
            client.try_call("scene.delete", name=NAME)
        call("timeline.set_range", start_frame=before["start_frame"], end_frame=before["end_frame"])
        client.try_call("timeline.set_frame", frame=before["frame"])
    if not results or not all(results):
        raise SystemExit(1)
    print("PASS SQ1-SQ4")


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    main()
