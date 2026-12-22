"""mesh.boolean over IPC: cut, join and intersect scene objects.

Run from an external terminal; makes its own objects and deletes them at the end:

    python scripts/test/rt_mesh_boolean_ipc.py [--keep]

The geometry itself is covered without the engine by scripts/test/build_mesh_boolean_test.bat.
"""
import sys
import time

from rt_ipc import RtIpc, RtIpcError

RUN = "%d" % (time.time() % 1e6)
results = []


def check(name, passed, detail=""):
    results.append(bool(passed))
    print("PASS" if passed else "FAIL", name, "-", detail, flush=True)


def near(a, b, rel=1e-3):
    return abs(a - b) <= rel * max(abs(b), 1e-9)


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

    def add(kind, size, at, scale=None, rotation=None):
        name = call("scene.add_primitive", type=kind, size=size, name="mb_%s_%s_%d" % (RUN, kind, len(made)))
        made.append(name)
        transform = {"translation": at}
        if scale:
            transform["scale"] = scale
        if rotation:
            transform["rotation"] = rotation
        call("scene.set_transform", name=name, **transform)
        return name

    def info(name):
        return call("scene.object_info", name=name)

    def visible(name):
        return call("scene.get_visible", name=name)["visible"]

    text = refused("mesh.boolean")
    if "missing required parameter: target" not in text:
        print("mesh.boolean is not there:", text, "\nold binary?")
        return 2

    box = add("cube", 1.0, [0, 0, 0])
    side = info(box)["world_size"][0]
    half = side / 2
    before = info(box)
    cutter = add("cube", 1.0, [half, half, half])
    cut = call("mesh.boolean", target=box, cutter=cutter)
    check("MB1 difference removes an eighth", near(cut["volume_after"], side ** 3 * 7 / 8) and near(cut["volume_before"], side ** 3),
          "%.5f of %.5f, %d triangles, %.1f ms" % (cut["volume_after"], cut["volume_before"], cut["triangles"], cut["milliseconds"]))
    check("MB2 the cutter is hidden, the scene has the new mesh", not visible(cutter) and info(box)["triangles"] == cut["triangles"],
          "%d triangles" % info(box)["triangles"])
    call("undo")
    check("MB3 one undo brings back mesh and cutter", info(box)["triangles"] == before["triangles"] and visible(cutter))
    call("redo")
    check("MB4 redo", info(box)["triangles"] == cut["triangles"] and not visible(cutter))
    call("undo")

    # Scaled target, rotated and scaled cutter: volumes are in world units.
    wide = add("cube", 1.0, [10, 0, 0], scale=[2, 1, 1])
    slot = add("cube", 1.0, [10, 0, 0], scale=[0.5, 3, 0.5], rotation=[0, 45, 0])
    slotted = call("mesh.boolean", target=wide, cutter=slot, operation="difference", cutter_after="keep")
    check("MB5 transforms are respected", near(slotted["volume_after"], side ** 3 * 1.75) and visible(slot), "%.5f, expected %.5f" % (slotted["volume_after"], side ** 3 * 1.75))
    again = call("mesh.boolean", target=wide, cutter=box, operation="union", cutter_after="keep")
    check("MB6 the result can be used again, far parts are reported", "do not overlap" in " ".join(again.get("warnings", [])), str(again.get("warnings")))
    call("undo")

    # The engine's own round shapes must count as closed.
    for kind in ("sphere", "cylinder", "torus"):
        shape = add(kind, 0.5, [20, 0, 0])
        size, middle = info(shape)["world_size"], info(shape)["world_center"]
        blade = add("cube", 1.0, [middle[0], middle[1] + 0.55 * side, middle[2]], scale=[8, 1.1, 8])
        try:
            done = call("mesh.boolean", target=shape, cutter=blade, operation="intersection", cutter_after="delete")
            detail = "%.5f of %.5f %s" % (done["volume_after"], done["volume_before"], done.get("warnings", ""))
            passed = near(done["volume_after"], done["volume_before"] / 2, 5e-3) and blade not in call("scene.list_objects")
        except RtIpcError as error:
            passed, detail = False, str(error)
        check("MB7 %s" % kind, passed, detail)

    # Halved from every side: the engine sphere has vertex rows a few nanometres beside its middle.
    problems = []
    for kind in ("sphere", "cylinder", "torus"):
        for axis in range(3):
            shape = add(kind, 0.5, [30, 0, 0])
            at = [info(shape)["world_center"][k] + (half if k == axis else 0) for k in range(3)]
            blade = add("cube", 1.0, at)
            try:
                done = call("mesh.boolean", target=shape, cutter=blade, cutter_after="delete")
                if not near(done["volume_after"], done["volume_before"] / 2, 5e-3):
                    problems.append("%s %s: volume %.5f" % (kind, "xyz"[axis], done["volume_after"]))
            except RtIpcError as error:
                problems.append("%s %s: %s" % (kind, "xyz"[axis], error))
    check("MB14 round shapes cut exactly in half", not problems, "; ".join(problems) or "9 cuts")

    plane = add("plane", 1.0, [0, 0, 0])
    triangles = info(box)["triangles"]
    message = refused("mesh.boolean", target=box, cutter=plane)
    check("MB8 an open mesh is refused with the reason", "the cutter is not closed" in message, message)
    message = refused("mesh.boolean", target=box, cutter=wide)
    check("MB9 objects that do not touch", "do not overlap" in message, message)
    message = refused("mesh.boolean", target=box, cutter=box)
    check("MB10 the same object twice", "other than the target" in message, message)
    message = refused("mesh.boolean", target=box, cutter=cutter, operation="xor")
    check("MB11 unknown operation", "union, difference or intersection" in message, message)
    message = refused("mesh.boolean", target=box, cutter=5)
    check("MB12 wrong type", "expected text" in message, message)
    check("MB13 refusals change nothing", info(box)["triangles"] == triangles and visible(cutter) and visible(plane))

    if "--keep" not in sys.argv:
        for name in set(made) & set(call("scene.list_objects")):
            call("scene.delete", name=name)
    print("%d/%d" % (sum(results), len(results)))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
