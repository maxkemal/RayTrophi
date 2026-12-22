"""Changing the shape of one object must not rebuild the scene around it.

Run from an external terminal in an EMPTY scene (about a minute):

    python scripts/test/rt_wear_crowd.py [objects]

Fills the scene with models, moves the age, dents and chips of one crate in Preview and in ray
tracing, then forces a full build and compares the picture, so a wrong swap cannot pass quietly.
"""
import base64
import io
import os
import sys
import time

from rt_ipc import RtIpc

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOG = max((p for p in (os.path.join(ROOT, "SceneLog.txt"), os.path.join(ROOT, "x64", "Release", "SceneLog.txt")) if os.path.exists(p)), key=os.path.getmtime)
FULL = ("buildRasterGeometry done", "begin rebuildAcc")
results = []


def check(name, passed, detail):
    results.append(bool(passed))
    print("PASS" if passed else "FAIL", name, "-", detail, flush=True)


def log():
    with open(LOG, encoding="utf8", errors="replace") as file:
        return file.read()


def main():
    call = RtIpc().call
    if call("scene.list_objects"):
        print("the scene is not empty")
        return 2
    run = "%d" % (time.time() % 1e6)
    made = []

    def add(model, x, z):
        made.append("wc_%s_%d" % (run, len(made)))
        call("model.add", model=model, name=made[-1], position=[x, 0, z])
        return made[-1]

    def picture(wait):
        from PIL import Image
        time.sleep(wait)
        data = base64.b64decode(call("viewport.get_screenshot")["image_base64"])
        return Image.open(io.BytesIO(data)).convert("RGB").resize((96, 54), Image.BOX)

    camera = call("camera.get")
    try:
        call("viewport.set_shading", mode="material")
        for i in range(int(sys.argv[1]) if len(sys.argv) > 1 else 60):
            add(("sofa", "barrel", "crate")[i % 3], 3 * (i % 10), 50 + 3 * (i // 10))
        crate = add("crate", 6, 40)
        call("wear.apply", object=crate, amount=0.5, resolution=512)
        call("camera.set_position", position=[7.6, 1.6, 41.8])
        call("camera.set_target", target=[6, 0.4, 40])
        for mode, wait in (("material", 3), ("rendered", 8)):
            call("viewport.set_shading", mode=mode)
            time.sleep(4)
            # The first change may still follow a full build.
            call("wear.apply", object=crate, amount=0.45)
            time.sleep(2)
            begin, slowest, shapes = len(log()), 0, set()
            for change in ({"amount": 0.55}, {"dents": 0.7}, {"chips": 0.7}, {"amount": 0.7}):
                shapes.add(call("wear.apply", object=crate, **change)["triangles"])
                start = time.time()
                call("scene.list_objects")
                slowest = max(slowest, 1000 * (time.time() - start))
                time.sleep(0.8)
            text = log()[begin:]
            counts = [text.count(line) for line in FULL]
            check("WC1 %s: no scene rebuild" % mode, not any(counts) and len(shapes) > 1,
                  "raster %d, ray tracing %d, longest stop %d ms, %d shapes" % (*counts, slowest, len(shapes)))
            try:
                from PIL import ImageChops, ImageStat
            except ImportError:
                print("SKIP WC2 - Pillow is missing")
                continue
            call("viewport.capture", enabled=True)
            swapped = picture(wait)
            add("crate", 200, 40)  # out of the picture, builds everything
            built = picture(wait)
            add("crate", 230, 40)  # builds again: what two equal scenes differ by
            again = picture(wait)
            call("viewport.capture", enabled=False)
            noise = sum(ImageStat.Stat(ImageChops.difference(built, again)).mean) / 3
            difference = sum(ImageStat.Stat(ImageChops.difference(swapped, built)).mean) / 3
            light = sum(ImageStat.Stat(built).mean) / 3
            check("WC2 %s: the same picture as a full build" % mode, light > 3 and difference < max(1.0, 1.5 * noise), "%.2f apart, two full builds %.2f, brightness %.0f" % (difference, noise, light))
    finally:
        call("viewport.capture", enabled=False)
        call("viewport.set_shading", mode="material")
        for key in ("position", "target"):
            if isinstance(camera.get(key), list):
                call("camera.set_" + key, **{key: camera[key]})
        for name in set(made) & {o if isinstance(o, str) else o["name"] for o in call("scene.list_objects")}:
            call("scene.delete", name=name)
    print("%d/%d" % (sum(results), len(results)))
    return 0 if results and all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
