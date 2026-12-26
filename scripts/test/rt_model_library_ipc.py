"""model.library, add, set and save over IPC.

    python scripts/test/rt_model_library_ipc.py            adds its own objects and deletes them
    python scripts/test/rt_model_library_ipc.py --reopen   also saves and reopens; needs a new, empty project

The models themselves are covered without the engine by scripts/test/build_model_library_test.bat.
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

    def add(model, **params):
        params.setdefault("name", "ml_%s_%s" % (model, RUN))
        out = call("model.add", model=model, **params)
        made.append(out["object"])
        return out

    try:
        listing = call("model.library")
    except RtIpcError as error:
        print("model.library is not there:", error, "\nold binary?")
        return 2
    ids = [i for group in listing["models"].values() for i in group]
    check("ML1 the library is found and readable", listing["count"] >= 86 and not listing.get("rejected"),
          "%d models, rejected %s" % (listing["count"], listing.get("rejected")))
    found = call("model.library", search="kutu profil")
    check("ML2 search, Turkish words", list(found["models"].get("profiles", {})) == ["square_tube"], str(found))
    flange = call("model.library", model="flange")
    check("ML3 settings of one model", flange["unit"] == "mm" and flange["set"]["holes"].get("int") and flange["set"]["bore"]["value"] == 50,
          ", ".join(flange["set"]))

    failed = []
    for i in ids:
        try:
            out = add(i, position=[ids.index(i) * 3.0, 0, 0])
            if out["triangles"] < 1 or out.get("warnings"):
                failed.append("%s %s" % (i, out.get("warnings")))
        except RtIpcError as error:
            failed.append("%s: %s" % (i, error))
    check("ML4 every model can be placed", not failed, "; ".join(failed) or "%d objects" % len(ids))

    box = add("box", name="ml_b_" + RUN, set={"w": 2, "h": 0.5, "d": 1}, position=[0, 1, 20])
    info = call("scene.object_info", name=box["object"])
    check("ML5 exact size in one call, base on the position", all(near(a, b) for a, b in zip(info["world_size"], [2, 0.5, 1])) and near(info["world_min"][1], 1),
          "%s from %s" % (info["world_size"], info["world_min"]))
    second = add("box", name="ml_b_" + RUN)
    check("ML6 a taken name gets a number and says so", second["object"] == "ml_b_" + RUN + "_2" and second.get("renamed_from") == "ml_b_" + RUN, second["object"])
    call("scene.delete", name=second["object"])
    again = add("box", name="ml_b_" + RUN + "_2")
    check("ML6b the name of a deleted object is free", again["object"] == second["object"] and "renamed_from" not in again, again["object"])

    call("model.set", name=box["object"], set={"h": 0.8})
    height = call("scene.object_info", name=box["object"])["world_size"][1]
    call("undo")
    back = call("scene.object_info", name=box["object"])["world_size"][1]
    check("ML7 set changes one size, one undo returns it", near(height, 0.8) and near(back, 0.5), "%s then %s" % (height, back))
    check("ML8 inspect shows the size that is in the scene", near(call("model.inspect", name=box["object"])["set"]["h"]["value"], 0.5))

    message = refused("model.add", model="flange", set={"holes": 100})
    check("ML9 a value outside its range names the range", "2 to 24" in message, message)
    message = refused("model.add", model="flange", set={"boltz": 1})
    check("ML10 an unknown setting lists the known ones", "bore" in message, message)
    message = refused("model.add", model="no_such")
    check("ML11 an unknown model lists the known ones", "flange" in message, message)
    message = refused("model.add", model="box", set={"w": "2"})
    check("ML12 wrong type", "a number for w" in message, message)

    drill = add("cylinder", name="ml_c_" + RUN, set={"d": 0.3, "h": 2}, position=[0, 0, 20])
    cut = call("mesh.boolean", target=box["object"], cutter=drill["object"], cutter_after="delete")
    check("ML13 library shapes work in mesh.boolean", near(cut["volume_after"], 1.0 - 3.14159 * 0.15 ** 2 * 0.5, 5e-3), "%.5f" % cut["volume_after"])
    message = refused("model.set", name=box["object"], set={"h": 1})
    check("ML14 a shape edited by hand is not overwritten silently", "overwrite" in message, message)
    call("undo")

    message = refused("model.save", name=box["object"], id="box")
    check("ML15 a built-in model cannot be replaced", "already has" in message, message)
    if "ml_test" not in ids:
        call("model.save", name=box["object"], id="ml_test", title="Test")
        saved = call("model.library", model="ml_test")
        check("ML16 save to My Models", saved["category"] == "my_models" and near(saved["set"]["w"]["value"], 2), "assets/models/my_models/ml_test.model can be deleted")

    gear = add("gear", name="ml_g_" + RUN, set={"teeth": 40, "d": 120}, position=[0, 0, 30])
    size = call("scene.object_info", name=gear["object"])["world_size"]
    check("ML19 a gear takes several settings at once", near(size[0], 0.12, 5e-3) and near(size[2], 0.12, 5e-3), str(size))
    rock = [add("rock", name="ml_r%d_%s" % (seed, RUN), set={"seed": seed}, position=[2 * seed, 0, 33]) for seed in (1, 2)]
    size = call("scene.object_info", name=rock[0]["object"])["world_size"]
    check("ML20 a rock fills its box", near(size[0], 1) and near(size[1], 0.65) and near(size[2], 0.85), str(size))
    window = add("window", name="ml_w_" + RUN, position=[3, 0, 30])
    glass = [m["name"] for m in call("material.list") if window["object"] in m["name"] and "glass" in m["name"]]
    check("ML21 a window brings its own glass material", len(glass) == 1, str(glass))
    unknown = [i for i in ("open_stairs", "brick_wall", "rock", "sofa", "street_lamp", "vase", "crate", "sword", "spring") if i not in ids]
    check("ML22 the second batch is listed", not unknown, str(unknown))

    sword = add("sword", name="ml_s_" + RUN, position=[6, 0, 30])
    sofa = add("sofa", name="ml_f_" + RUN, set={"seats": 2}, position=[9, 0, 30])
    size = call("scene.object_info", name=sofa["object"])["world_size"]
    check("ML23 the new shapes build in the engine", sword["triangles"] > 1000 and near(size[0], 2 * 0.62 + 2 * 0.62 * 0.28), str(size))

    if "--reopen" in sys.argv:
        path = os.path.join(tempfile.gettempdir(), "ml_%s.rtp" % RUN).replace("\\", "/")
        call("project.save", path=path)
        call("project.open", path=path)
        deadline = time.time() + 40
        state = {}
        while time.time() < deadline:
            time.sleep(1)
            try:
                state = call("model.inspect", name=box["object"])
                break
            except RtIpcError as error:
                state = {"error": str(error)}
        check("ML17 sizes survive save and reopen", near(state.get("set", {}).get("w", {}).get("value", 0), 2), str(state)[:200])
        changed = refused("model.set", name=box["object"], set={"w": 3})
        check("ML18 and can still be changed", not changed and near(call("scene.object_info", name=box["object"])["world_size"][0], 3), changed)

    if "--keep" not in sys.argv:
        for name in set(made) & set(call("scene.list_objects")):
            call("scene.delete", name=name)
    print("%d/%d" % (sum(results), len(results)))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
