"""model.* over IPC: text in, one mesh object out.

Run from an external terminal; uses its own names and deletes them at the end:

    python scripts/test/rt_model_gen_ipc.py [--keep]

The language itself is covered without the engine by scripts/test/build_model_gen_test.bat.
"""
import os
import sys
import time

from rt_ipc import RtIpc, RtIpcError

BRACKET = """model mg_bracket mm
body = extrude 0,0 120,0 120,10 10,10 10,80 0,80 depth=60 round=3 fillet=8
- hole d=12 at=70,5,0 grid=2,2,50,30
- hole d=10 axis=x at=5,55,0 grid=1,2,0,30
mat body color=.8,.2,.1 rough=.3 metal=1
"""
SCREW = """model mg_tiny mm
body = cyl d=1.6 h=4 round=.1
head = cyl d=3 h=1.2 round=.1 on=body.top
- cyl d=1.4 h=.7 on=top
"""

# The primitive cannot take a name deleted earlier in the session, so every run uses a new one.
FOREIGN = "mg_foreign_%d" % (time.time() % 1e6)
results = []


def check(name, passed, detail=""):
    results.append(bool(passed))
    print("PASS" if passed else "FAIL", name, "-", detail, flush=True)


def refused(call, method, **params):
    try:
        call(method, **params)
    except RtIpcError as error:
        return str(error)
    return ""


def main():
    client = RtIpc()

    def call(method, **params):
        return client.call(method, **params)

    text = refused(call, "model.help")
    if text:
        print("model.help is refused:", text, "\nold binary?")
        return 2
    page = call("model.help")["text"]
    check("MG1 help", "ring=" in page and "extrude" in page, "%d characters" % len(page))

    listed = call("scene.list_objects")
    names = set(listed)
    if names & {"mg_bracket", "mg_tiny", "mg_again", "mg_arc"}:
        print("the scene already has mg_* objects; delete them first")
        return 2

    started = time.perf_counter()
    built = call("model.build", source=BRACKET, position=[0, 0, 0], view=True)
    check("MG2 build", built["through_holes"] == 6 and built["size"] == [120, 80, 60] and "warnings" not in built,
          "%d triangles, %.0f ms" % (built["triangles"], 1000 * (time.perf_counter() - started)))
    picture = built["view"]
    check("MG3 picture", os.path.getsize(picture) > 1000, picture)
    os.remove(picture)
    call("undo")
    check("MG4 one undo step", "no model" in refused(call, "model.inspect", name="mg_bracket"))
    call("redo")

    call("material.set_param", material_name="mg_bracket_body", param="roughness", value=0.77)
    patched = call("model.patch", name="mg_bracket",
                   lines="body = extrude 0,0 140,0 140,10 10,10 10,80 0,80 depth=60 round=3 fillet=8")
    check("MG5 patch keeps the holes", patched["size"][0] == 140 and patched["through_holes"] == 6 and patched["replaced"],
          str(patched["size"]))
    value = call("material.get_param", material_name="mg_bracket_body", param="roughness")
    value = value.get("value", value) if isinstance(value, dict) else value
    check("MG6 a material tuned by hand survives", abs(float(value) - 0.77) < 1e-3, str(value))
    call("undo")
    check("MG7 undo is followed", call("model.inspect", name="mg_bracket")["size"][0] == 120)
    check("MG8 patch starts from the undone text",
          "extrude 0,0 120,0" in call("model.inspect", name="mg_bracket", source=True)["source"])

    tiny = call("model.build", source=SCREW, position=[0.2, 0, 0], quality="cinematic")
    check("MG9 a 3 mm part is accepted at real size", tiny["triangles"] > 500, "%d triangles" % tiny["triangles"])

    message = refused(call, "model.build", source="model mg_bad mm\nb = box 10,20,30 round=9\n")
    check("MG10 the error carries line, reason and a usable value", "line 2" in message and "at most 5" in message, message)
    check("MG11 a misspelled key is refused", "qualty" in refused(call, "model.build", source=SCREW, qualty="game"))

    call("scene.add_primitive", type="cube", size=0.05, name=FOREIGN)
    message = refused(call, "model.build", source="model %s m\nb = box .1,.1,.1\n" % FOREIGN)
    check("MG12 a foreign object is not overwritten", "overwrite" in message, message)

    # A deleted object keeps its name until the project is saved: building it again has to show it.
    call("model.build", source="model mg_again m\nb = box .1,.1,.1\nmat * color=1,0,0\n", position=[1, 0, 0])
    call("scene.delete", name="mg_again")
    again = call("model.build", source="model mg_again m\nb = box .2,.1,.1\nmat * color=0,1,0\n", position=[2, 0, 0])
    info = call("scene.object_info", name="mg_again") if "mg_again" in call("scene.list_objects") else {}
    check("MG13 a deleted name can be built again, at the new place", not again["replaced"] and info.get("visible") is True and abs(info["world_max"][0] - 2.1) < 1e-4, str(info)[:300])

    # Tapered pipe, arc and at= on a drawn shape.
    try:
        arc = call("model.build", source="model mg_arc mm\nleg = pipe 0,0,0 0,100,0 d=20 d2=30\n"
                                         "rail = pipe -50,0,0 ~0,0,-50 50,0,0 box=10,20 at=0,100,0\n")
        passed, detail = abs(arc["size"][1] - 110) < 0.01 and abs(arc["size"][0] - 110) < 0.1, str(arc["size"])
    except RtIpcError as error:
        passed, detail = False, "%s   (old binary?)" % error
    check("MG14 tapered pipe and arc", passed, detail)

    if "--keep" not in sys.argv:
        for name in {"mg_bracket", "mg_tiny", FOREIGN, "mg_again", "mg_arc"} & set(call("scene.list_objects")):
            call("scene.delete", name=name)
    print("%d/%d" % (sum(results), len(results)))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
