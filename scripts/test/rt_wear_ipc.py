"""wear.* over IPC: age objects, change, undo, rebuild, copy, save.

Run from an external terminal in an EMPTY scene; makes its own objects and deletes them at the end:

    python scripts/test/rt_wear_ipc.py [--reopen] [--keep]

--reopen saves the scene to a temporary project and opens it again.
Masks and mesh damage are covered without the engine by scripts/test/build_wear_test.bat.
"""
import os
import sys
import tempfile
import time

from rt_ipc import RtIpc, RtIpcError

RUN = "%d" % (time.time() % 1e6)
results = []


def check(name, passed, detail=""):
    results.append(bool(passed))
    print("PASS" if passed else "FAIL", name, "-", detail, flush=True)


def ray_traced_add(call, add):
    """Adding an object must not send the textures of the others again, nor lose them."""
    try:
        import base64
        import io
        from PIL import Image, ImageChops, ImageStat
    except ImportError:
        print("SKIP WE25, WE26 - Pillow is missing")
        return None
    name = add("crate", 6)
    call("wear.apply", object=name, amount=0.9, resolution=1024, chips=0, dents=0)
    camera = call("camera.get")
    call("viewport.set_shading", mode="rendered")
    call("viewport.capture", enabled=True)
    try:
        call("camera.set_position", position=[7.6, 1.6, 41.8])
        call("camera.set_target", target=[6, 0.4, 40])

        def shot():
            time.sleep(6)
            data = base64.b64decode(call("viewport.get_screenshot")["image_base64"])
            image = Image.open(io.BytesIO(data)).convert("RGB")
            w, h = image.size
            return image.crop((int(w * 0.36), int(h * 0.3), int(w * 0.63), int(h * 0.75))).resize((24, 24), Image.BOX)

        before = shot()
        if sum(ImageStat.Stat(before).mean) < 3:
            print("SKIP WE25, WE26 - the ray tracing shaders are still being compiled")
            return None
        add("crate", 40)  # out of the picture
        begin = time.time()
        call("scene.list_objects")
        stop = 1000 * (time.time() - begin)
        return stop, sum(ImageStat.Stat(ImageChops.difference(before, shot())).mean) / 3
    finally:
        call("viewport.capture", enabled=False)
        call("viewport.set_shading", mode="material")
        for key in ("position", "target"):
            if isinstance(camera.get(key), list):
                call("camera.set_" + key, **{key: camera[key]})


def stalls(call, add):
    """How long the window stops: the commit, and the frame after it, which the reply does not count."""
    name = add("crate", 6)

    def stop(mode, resolution):
        call("viewport.set_shading", mode=mode)
        call("wear.apply", object=name, amount=0.3, resolution=resolution, chips=0, dents=0)
        time.sleep(3)
        reply = call("wear.apply", object=name, amount=0.9, resolution=resolution, chips=0, dents=0)
        begin = time.time()
        call("scene.list_objects")
        return reply["commit_milliseconds"] + 1000 * (time.time() - begin), reply["commit_steps"]

    preview, steps = stop("material", 2048)
    traced, _ = stop("rendered", 128)
    call("viewport.set_shading", mode="material")
    call("scene.delete", name=name)
    return preview, traced, steps


def on_screen(client, call, add):
    """Mean colour differences in Preview: the renderer once kept the first texture for every later wear."""
    try:
        import base64
        import io
        from PIL import Image, ImageChops, ImageStat
    except ImportError:
        print("SKIP WE22, WE23 - Pillow is missing")
        return None
    name = add("crate", 6)
    camera = call("camera.get")
    call("viewport.set_shading", mode="material")
    call("viewport.capture", enabled=True)
    try:
        call("camera.set_position", position=[7.6, 1.6, 41.8])
        call("camera.set_target", target=[6, 0.4, 40])

        def shot():
            time.sleep(2)  # lets the light settle
            data = base64.b64decode(call("viewport.get_screenshot")["image_base64"])
            image = Image.open(io.BytesIO(data)).convert("RGB")
            w, h = image.size
            # Only the crate, and coarse: the grid behind it trembles more than the paint changes.
            return image.crop((int(w * 0.36), int(h * 0.3), int(w * 0.63), int(h * 0.75))).resize((24, 24), Image.BOX)

        def apart(a, b):
            return sum(ImageStat.Stat(ImageChops.difference(a, b)).mean) / 3

        def wear(amount):
            call("wear.apply", object=name, amount=amount, resolution=1024, chips=0, dents=0)
            return shot()

        first = wear(0.15)
        for _ in range(15):  # after ray tracing the light takes long to settle
            last, first = first, shot()
            if apart(last, first) < 0.03:
                break
        other = wear(1.0)
        call("undo")
        undone = shot()
        call("redo")
        again = wear(0.15)
        return first, apart(first, other), apart(first, undone), apart(first, again)
    finally:
        call("viewport.capture", enabled=False)
        for key in ("position", "target"):
            if isinstance(camera.get(key), list):
                call("camera.set_" + key, **{key: camera[key]})


def main():
    client = RtIpc()
    made = []

    def call(method, **params):
        return client.call(method, **params)

    def refused(method, **params):
        try:
            call(method, **params)
        except RtIpcError as error:
            return str(error)
        return ""

    def add(model, x):
        name = call("model.add", model=model, name="wt_%s_%s" % (model, RUN), position=[x, 0, 40])["object"]
        made.append(name)
        return name

    def triangles(name):
        return call("scene.object_info", name=name)["triangles"]

    def layers(name, index=0):
        slot = [m for m in call("wear.get", object=name)["materials"] if m["worn"]][index]
        return slot["material_id"], [l["name"] for l in call("paint.get", object=name, material_id=slot["material_id"])["layers"]]

    text = refused("wear.apply")
    if "object name is required" not in text:
        print("wear.apply is not there:", text, "\nold binary?")
        return 2

    listed = call("wear.presets")
    check("WE1 presets and ranges", "painted_metal" in listed["presets"] and listed["limits"]["amount"] == [0, 1], ", ".join(listed["presets"]))

    crate = add("crate", 0)
    new = triangles(crate)
    started = time.time()
    worn = call("wear.apply", object=crate, amount=0.6)
    check("WE2 one call chips, unwraps and paints", worn["chips"] > 0 and worn["triangles"] == triangles(crate) > new and all(m["worn"] for m in worn["materials"]),
          "%d to %d triangles, %d chips, %d dents, %.1f s, %s" % (new, worn["triangles"], worn["chips"], worn["dents"], time.time() - started, worn.get("warnings", "")))
    check("WE2b auto takes a wooden crate for wood", {m.get("preset") for m in worn["materials"]} == {"wood"}, str([m.get("preset") for m in worn["materials"]]))
    fine = call("wear.apply", object=crate, amount=0.6, resolution=2048)
    call("wear.apply", object=crate, amount=0.6, resolution=0)
    check("WE2c the graphics card casts the rays", fine.get("rays", {}).get("device") == "gpu",
          "%s, compute %s ms, commit %s ms at 2048" % (fine.get("rays"), fine.get("milliseconds"), fine.get("commit_milliseconds")))
    steps = fine.get("commit_steps", {})
    material, names = layers(crate)
    check("WE3 the paint is in layers over the clean one", len(names) >= 3 and all(n.startswith("Wear: ") for n in names[1:]), str(names))

    old = call("wear.apply", object=crate, amount=0.9)
    again = call("wear.apply", object=crate, amount=0.6)
    check("WE4 wear does not pile up", again["triangles"] == worn["triangles"] and old["triangles"] != 0, "%d, then %d" % (old["triangles"], again["triangles"]))
    call("undo")
    check("WE5 undo returns the older look and settings", abs(call("wear.get", object=crate)["settings"]["amount"] - 0.9) < 1e-3 and triangles(crate) == old["triangles"])
    call("redo")
    check("WE6 redo", triangles(crate) == again["triangles"] and len(layers(crate)[1]) >= 3)

    call("paint.add_layer", object=crate, material_id=material, name="By Hand")
    message = refused("wear.apply", object=crate, seed=77)
    check("WE7 a new shape asks before it drops handmade layers", "painted by hand" in message, message)
    call("wear.apply", object=crate, dirt=1.6)
    check("WE8 more dirt keeps them", "By Hand" in layers(crate)[1], str(layers(crate)[1]))
    message = refused("model.set", name=crate, set={"w": 1.5})
    check("WE9 so does a new size", "painted by hand" in message, message)
    call("wear.apply", object=crate, seed=77, overwrite=True)
    check("WE10 overwrite drops them", "By Hand" not in layers(crate)[1])

    try:
        call("model.set", name=crate, set={"w": 1.0})
        after = call("wear.get", object=crate)
        check("WE11 a new size keeps the wear", after["worn"] and not after["edited"] and after["settings"]["seed"] == 77, "1 m wide")
    except RtIpcError as error:
        check("WE11 a new size keeps the wear", False, str(error))
    call("undo")

    copy = call("scene.duplicate", name=crate)
    copy = copy if isinstance(copy, str) else copy.get("name", copy.get("object", ""))
    if copy:
        made.append(copy)
        before = triangles(crate)
        call("wear.apply", object=copy, amount=1.0)
        first = {m["worn_material"] for m in call("wear.get", object=crate)["materials"]}
        second = {m["worn_material"] for m in call("wear.get", object=copy)["materials"]}
        check("WE12 a copy ages on its own", triangles(crate) == before and not first & second, "%s / %s" % (sorted(first), sorted(second)))

    call("wear.clear", object=crate, overwrite=True)
    check("WE13 clear brings back the new object", triangles(crate) == new and not call("wear.get", object=crate)["worn"])
    call("undo")
    check("WE14 and undo the worn one", call("wear.get", object=crate)["worn"])

    barrel = add("barrel", 4)
    flat = triangles(barrel)
    painted = call("wear.apply", object=barrel, chips=0, dents=0, separate_layers=True)
    check("WE15 paint only", painted["triangles"] == flat and painted["chips"] == painted["dents"] == 0, str(layers(barrel)[1]))

    aged = add("crate", 11)
    call("wear.apply", object=aged, amount=0.5, resolution=1024)
    first = call("wear.apply", object=aged, dust=1.5)
    second = call("wear.apply", object=aged, dents=1.7)
    third = call("wear.apply", object=aged, dents=1, dust=1)
    check("WE27 paint settings keep the atlas and the rays", first["reused"] == {"atlas": True, "rays": True} and first["milliseconds"] < 700,
          "%d ms, %s; steps %s" % (first["milliseconds"], first["reused"], first["commit_steps"]))
    check("WE28 another shape makes its own", not second["reused"]["atlas"] and not second["reused"]["rays"] and third["reused"]["atlas"],
          "%d ms, then back in %d ms" % (second["milliseconds"], third["milliseconds"]))

    message = refused("wear.apply", object=crate, amount=3)
    check("WE16 out of range", "from 0 to 1" in message, message)
    message = refused("wear.apply", object=crate, amount="much")
    check("WE17 wrong type", "a number" in message, message)
    message = refused("wear.apply", object=crate, rustt=1)
    check("WE18 misspelled setting", "unknown parameter" in message, message[:80])

    chair = add("crate", 8)
    info = call("uv.info", object=chair, mesh=0) if not refused("uv.info", object=chair, mesh=0) else {}
    if "revision" in info:
        call("uv.unwrap", object=chair, mesh=0, revision=info["revision"], allow_texture_change=True)
        message = refused("model.set", name=chair, set={"w": 1.0})
        check("WE19 a hand made unwrap is not lost silently", message, message)
    else:
        print("SKIP WE19 no uv.info revision")

    seen = on_screen(client, call, add)
    if seen:
        first, other, undone, back = seen
        check("WE22 a second wear reaches the screen", other > 1.5 and back < other / 3, "changed %.2f (4.35 between two new crates), first look again %.2f" % (other, back))
        check("WE23 and so does undo", other > 1.5 and undone < other / 3, "%.2f away from the first look" % undone)
    # Last: after ray tracing the light in Preview takes many seconds to settle.
    preview, traced, steps = stalls(call, add)
    check("WE2d the window hardly stops at 2048", preview < 600, "%d ms in Preview, %s" % (preview, steps))
    added = ray_traced_add(call, add)
    if added:
        check("WE25 a new object does not send every texture again", added[0] < 700, "%d ms" % added[0])
        check("WE26 and the worn one keeps its look", added[1] < 1, "%.2f" % added[1])
    check("WE24 new paint does not rebuild the ray traced scene", traced < 700, "%d ms" % traced)
    if "--reopen" in sys.argv:
        path = os.path.join(tempfile.gettempdir(), "wt_%s.rtp" % RUN).replace("\\", "/")
        before = call("wear.get", object=crate)
        call("project.save", path=path)
        call("project.open", path=path)
        deadline = time.time() + 40
        state = {}
        while time.time() < deadline:
            time.sleep(1)
            try:
                state = call("wear.get", object=crate)
                break
            except RtIpcError as error:
                state = {"error": str(error)}
        check("WE20 the wear survives save and reopen", state.get("worn") and state["settings"] == before["settings"] and not state["painted_by_hand"], str(state)[:200])
        message = refused("wear.clear", object=crate)
        check("WE21 and can still be removed", not message and triangles(crate) == new, message)

    if "--keep" not in sys.argv:
        for name in set(made) & set(call("scene.list_objects")):
            call("scene.delete", name=name)
    print("%d/%d" % (sum(results), len(results)))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
