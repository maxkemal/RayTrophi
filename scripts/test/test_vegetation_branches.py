"""Run from an external terminal. --scene requires a new disposable Studio session."""

import argparse
import math
import time

from rt_ipc import RtIpc, RtIpcError
from vegetation_session_guard import require_clean_draft


def reject(call, method, **params):
    try:
        call(method, **params)
    except RtIpcError as exc:
        assert any(k in str(exc) for k in ("branchSplines", "spline", "branchEdits")), exc
    else:
        raise AssertionError(f"Accepted invalid request: {params}")


def check_build(q):
    branch = {"id": 3, "attach": 0.41, "radius": 0.09,
              "points": [[0, 0, 0], [1, 0.3, 0], [2, 0.6, 0.3], [3, 1.1, 0.4]]}
    for name in ("English Oak", "Scots Pine", "Weeping Willow"):
        params = {"seed": 7, "meshQuality": "scatter"}
        plain = q("vegetation.build", species=name, parameters=params, save=False)
        params["branchSplines"] = [branch]
        changed = q("vegetation.build", species=name, parameters=params, save=False)
        assert changed["recipe"]["branchSplines"] == [branch]
        assert changed["stats"]["limbs"] == plain["stats"]["limbs"] + 1
        assert changed["stats"]["wood_triangles"] > plain["stats"]["wood_triangles"]
        assert changed["stats"]["spline_branches"] == 1
        assert "branchSplines" not in plain["recipe"]
        child = dict(branch, id=4, parent="t/manual3", smooth=True)
        params["branchSplines"] = [branch, child]
        nested = q("vegetation.build", species=name, parameters=params, save=False)
        assert nested["recipe"]["branchSplines"] == [branch, child]
        assert nested["stats"]["limbs"] == plain["stats"]["limbs"] + 2
        assert nested["stats"]["wood_triangles"] > changed["stats"]["wood_triangles"]
        for at, keep in ((0.30, 1), (0.70, 2)):
            edits = [dict(axis="t/manual3", prune=True, at=at)]
            trimmed = q("vegetation.build", species=name, save=False,
                        parameters=dict(params, branchEdits=edits))
            assert trimmed["recipe"]["branchEdits"] == edits
            assert trimmed["stats"]["limbs"] == plain["stats"]["limbs"] + keep
        brush = dict(width=3, taper=0.06, shoots=0, reach=1, foliage=0, variation=0)
        bare = dict(child, brush=brush)
        params["branchSplines"] = [branch, bare]
        stripped = q("vegetation.build", species=name, parameters=params, save=False)
        assert stripped["recipe"]["branchSplines"] == [branch, bare]
        assert stripped["stats"]["limbs"] == changed["stats"]["limbs"] + 1
        brush.update(shoots=3, foliage=1)
        leafy = q("vegetation.build", species=name, parameters=params, save=False)
        assert leafy["stats"]["limbs"] >= stripped["stats"]["limbs"] + 6
        params["branchEdits"] = [{"axis": "t/manual3", "prune": True}]
        cut = q("vegetation.build", species=name, parameters=params, save=False)
        assert cut["recipe"]["branchEdits"] == params["branchEdits"]
        for metric in ("limbs", "leaves", "wood_triangles", "leaf_triangles"):
            assert cut["stats"][metric] == plain["stats"][metric], metric
    def preview(opacity):
        return q("vegetation.build", species="English Oak", save=False, preview={"yaw": 30},
                 parameters=dict(meshQuality="scatter", leafOpacity=opacity))["jpeg_hex"]

    assert preview(1) != preview(0.1)
    for edit in (dict(axis="t/b0", prune=True, at=1), dict(axis="t", prune=True), dict(axis="t/b999999", prune=True),
                 dict(axis="t/b0", at=0, delta=[0, 1, 0]), dict(axis="t/b0", prune=False)):
        reject(q, "vegetation.build", species="English Oak", save=False,
               parameters={"branchEdits": [edit]})
    for invalid in ([dict(branch, brush=dict(brush, shoots=17))], [child], [child, branch],
                    [dict(branch, smooth=1)],
                    [dict(branch, parent="t/manual3")], [dict(branch, parent="missing")],
                    [branch, branch], [dict(branch, attach=1.1)], [dict(branch, radius=0)],
                    [dict(branch, points=[[0, 0, 0]] * 3)], [dict(branch, points=[[1, 2, 3]])],
                    [dict(branch, points=[[0, 0, 0], [1, 0, 0], [0, 0, 0]])]):
        reject(q, "vegetation.build", species="English Oak", save=False,
               parameters={"branchSplines": invalid})


def check_recovery(q, d):
    strokes = [dict(id=i, parent="t/b10", attach=at, radius=0.05,
                    points=[[0, 0, 0], [1, 1, 1]]) for i, at in ((1, 0.25), (2, 0.8))]
    edits = [dict(axis="t/b10", prune=True, at=0.55),
             dict(axis="t/b10/f1", at=0.5, delta=[0, 0.1, 0])]

    def change(count):
        nonlocal d
        params = dict(branches=count, forks=2, branchEdits=edits, branchSplines=strokes)
        if count == 2:
            params.update(height=13.5, lean=0.35)
        d = q("vegetation.draft", action="set", revision=d["revision"], parameters=params)
        # The canonical recipe omits the default trunk parent.
        actual = d["parameters"]["branchSplines"]
        assert [dict(b, parent=b.get("parent", "t")) for b in actual] == strokes
        if count == 2:
            assert d["parameters"]["height"] == 13.5
            assert d["parameters"]["lean"] == 0.35
        result = q("vegetation.draft", action="axes", revision=d["revision"])
        axes = {a["id"]: a for a in result["axes"]}
        if count == 12:
            assert not result["inactive_edits"] and not result["reattached_strokes"]
            assert axes["t/b10"]["end"] == 0.55
            assert axes["t/manual1"]["parent"] == "t/b10"
            assert "t/manual2" not in axes
        else:
            assert set(result["inactive_edits"]) == {"t/b10", "t/b10/f1"}
            assert set(result["reattached_strokes"]) == {1, 2}
            assert axes["t/manual1"]["parent"] == axes["t/manual2"]["parent"] == "t"
        if len(strokes) == 3:
            assert axes["t/manual3"]["parent"] == "t"

    change(12)
    change(2)
    strokes.append(dict(strokes[0], id=3, parent="t"))
    change(2)
    change(12)
    for _ in range(4):
        d = q("vegetation.draft", action="undo", revision=d["revision"])
    assert not d["parameters"]
    return d


def check_volume_controls(q, draft):
    stroke = dict(id=9, attach=0.5, radius=0.05, smooth=True,
                  points=[[0, 0, 0], [2, 1, -2], [-2, -20, 2]])
    params = dict(seed=7, growthAge=35, branchSplines=[stroke])

    def axis(current):
        result = q("vegetation.draft", action="axes", revision=current["revision"])
        return next(a for a in result["axes"] if a["id"] == "t/manual9")

    def limit(value, cap):
        if abs(value) <= 0.8 * cap:
            return value
        return math.copysign(cap * (1 - 0.2 / (5 * abs(value) / cap - 3)), value)

    raw = q("vegetation.draft", action="set", revision=draft["revision"], parameters=params)
    original = axis(raw)
    assert "controls" not in original
    capped = q("vegetation.draft", action="set", revision=raw["revision"],
               parameters=dict(params, widthCap=1.2, heightCap=1, depthCap=0.8))
    shown = axis(capped)
    assert capped["parameters"]["branchSplines"] == [stroke]
    assert shown["control_origin"] == original["points"][0]
    assert shown["controls"][0] == shown["points"][0]
    assert len(shown["controls"]) == len(stroke["points"])
    for offset, control in zip(stroke["points"], shown["controls"]):
        x, y, z = [a + b for a, b in zip(shown["control_origin"], offset)]
        expected = [limit(x, 0.6), limit(y, 1) if y > 0 else y, limit(z, 0.4)]
        assert all(math.isclose(a, b, abs_tol=1e-8) for a, b in zip(control, expected))
    assert shown["controls"][-1][1] < 0
    restored = q("vegetation.draft", action="undo", revision=capped["revision"])
    assert axis(restored) == original
    return q("vegetation.draft", action="undo", revision=restored["revision"])


def check_scene(q):
    require_clean_draft(q)
    if q("project.path") or q("scene.list_objects") not in ([], ["Default_Cube"]):
        raise RuntimeError("Use a disposable new project for --scene")
    d = q("vegetation.draft", action="open")
    assert not d["parameters"] and not d["undo_count"] and not d["redo_count"]
    d = check_recovery(q, d)
    d = check_volume_controls(q, d)
    assert not d["parameters"]
    axes = q("vegetation.draft", action="axes", revision=d["revision"])
    assert axes["revision"] == d["revision"]
    assert axes["axes"][0]["id"] == "t"
    parent = next(a["id"] for a in axes["axes"] if a["id"].startswith("t/b"))
    branch = dict(id=1, parent=parent, attach=0.4, smooth=True, radius=0.02,
                  brush=dict(width=1, taper=0.06, shoots=0, reach=1, foliage=0, variation=0),
                  points=[[0, 0, 0], [1, 1, 0], [2, 0, 0]])
    child = dict(branch, id=2, parent="t/manual1", attach=0.5,
                 brush=dict(width=3, taper=0.06, shoots=3, reach=1, foliage=1, variation=0))

    def draw(revision):
        current = q("vegetation.draft", action="set", revision=revision,
                    parameters={"meshQuality": "reference", "curveRes": 1, "height": 10,
                                "branchSplines": [branch, child]})
        result = q("vegetation.draft", action="axes", revision=current["revision"])
        paths = {a["id"]: a["points"] for a in result["axes"]}
        radii = {a["id"]: a["radius"] for a in result["axes"]}
        parent_radius = radii["t/manual1"]
        assert 0 < radii["t/manual2"] <= parent_radius * 0.59
        if child["attach"] == 0.98:
            assert radii["t/manual2"] < parent_radius * 0.1
        assert radii["t/manual2/f0"] < radii["t/manual2"]
        n = len(paths["t/manual1"]) - 1
        assert 8 <= n <= 44
        if child["attach"] == 0.5:
            midpoint = [(a + b) / 2 for a, b in zip(paths["t/manual1"][n // 2],
                                                   paths["t/manual1"][(n + 1) // 2])]
            assert all(abs(a - b) < 1e-6 for a, b in zip(midpoint, paths["t/manual2"][0]))
        return current["revision"], paths["t/manual2"][0]

    rev, anchor = draw(d["revision"])
    def axes_for(revision):
        response = q("vegetation.draft", action="axes", revision=revision)
        return {a["id"]: a for a in response["axes"]}

    before = axes_for(rev)
    # ProcThreeTree v2.20.0 strokeCurve, height 10, points [.1,.1,0], [.2,0,0].
    line = before["t/manual1"]["points"]
    assert len(line) == 16
    assert abs(line[4][0] - line[0][0] - 0.4810424457732563) < 1e-6
    assert abs(line[4][1] - line[0][1] - 0.601130175919285) < 1e-6
    fan = q("vegetation.draft", action="fan_out", id=1, revision=rev)
    copies = fan["parameters"]["branchSplines"]
    assert len(copies) == 6 and len({b["id"] for b in copies}) == 6
    for base, tip in ((copies[2], copies[3]), (copies[4], copies[5])):
        assert base["parent"] == parent
        assert tip["parent"] == "t/manual" + str(base["id"])
        assert base["points"] != branch["points"]
    undone = q("vegetation.draft", action="undo", revision=fan["revision"])
    bend = dict(axis=parent, at=0.2, delta=[0, 0.5, 0])
    params = dict(undone["parameters"], branchEdits=[bend])
    shaped = q("vegetation.draft", action="set", revision=undone["revision"], parameters=params)
    after = axes_for(shaped["revision"])
    assert before[parent]["points"][0] == after[parent]["points"][0]
    assert before["t"] == after["t"]
    for axis in ("t/manual1", "t/manual2", "t/manual2/f0"):
        assert abs(after[axis]["points"][0][1] - before[axis]["points"][0][1] - 0.5) < 1e-6
    params["branchEdits"].append(dict(axis=parent, prune=True))
    cut = q("vegetation.draft", action="set", revision=shaped["revision"], parameters=params)
    tree = axes_for(cut["revision"])
    assert parent not in tree and "t/manual1" not in tree and "t/manual2" not in tree
    assert all(a["parent"] in tree for a in tree.values() if a["id"] != "t")
    restored = q("vegetation.draft", action="undo", revision=cut["revision"])
    assert axes_for(restored["revision"]) == after
    rev = q("vegetation.draft", action="undo", revision=restored["revision"])["revision"]
    assert axes_for(rev) == before
    branch["points"][1][1] += 1
    rev, moved = draw(rev)
    assert moved[1] > anchor[1] + 0.5
    child["attach"] = 0.98
    rev, _ = draw(rev)
    back = q("vegetation.draft", action="undo", revision=rev)
    previous = q("vegetation.draft", action="undo", revision=back["revision"])
    d = q("vegetation.draft", action="undo", revision=previous["revision"])
    assert not d["parameters"]
    guide = q("spline.create", name="VEG_Guide", primitive="empty", plane="free")
    for point in ([0, 0, 0], [1, 0.4, 0], [2, 1, 0.3]):
        q("spline.append_point", name=guide, position=point)
    args = dict(action="branch", spline=guide, attach=0.35, radius=0.08)
    first = q("vegetation.draft", revision=d["revision"], **args)
    item = first["parameters"]["branchSplines"][0]
    assert len(item["points"]) == 25
    tree = q("vegetation.scene_apply", species=first["species"], parameters=first["parameters"])
    q("spline.append_point", name=guide, position=[3, 1.5, 0.7])
    second = q("vegetation.draft", revision=first["revision"], id=item["id"], **args)
    updated = second["parameters"]["branchSplines"]
    assert len(updated) == 1 and updated[0]["id"] == item["id"]
    assert updated[0]["points"] != item["points"]
    q("scene.delete", name=guide)
    reject(q, "vegetation.draft", revision=second["revision"], **args)
    assert q("vegetation.draft") == second
    identity = {k: tree[k] for k in ("object", "source_id", "revision", "species")}
    q("vegetation.scene_apply", **identity, parameters=second["parameters"])

    def read():
        return q("vegetation.scene_get", object=tree["object"])["parameters"]["branchSplines"]

    assert read() == updated
    q("undo")
    assert read() == [item]
    q("redo")
    assert read() == updated

    other = q("vegetation.scene_apply", species="Scots Pine", parameters={"height": 7.25})
    assert other["source_id"] != tree["source_id"]
    kept = q("vegetation.draft", action="scene", revision=q("vegetation.draft")["revision"])
    assert kept["parameters"]["branchSplines"] == updated
    for obj in (tree, other):
        q("select.object", name=obj["object"])
        for _ in range(10):
            time.sleep(0.05)
            assert q("vegetation.draft") == kept, "Selection discarded a manual draft"
    assert read() == updated


def check_selection(q):
    require_clean_draft(q)
    if q("project.path") or q("scene.list_objects") not in ([], ["Default_Cube"]) or q("scatter.list_groups"):
        raise RuntimeError("Use a disposable new project for --selection")
    draft = q("vegetation.draft", action="open")
    q("vegetation.draft", action="scene", revision=draft["revision"])
    updated = [{"id": 1, "attach": 0.35, "radius": 0.08,
                "points": [[0, 0, 0], [1, 0.4, 0], [2, 1, 0.3]]}]
    tree = q("vegetation.scene_apply", species="English Oak", parameters={"branchSplines": updated})
    updated = q("vegetation.scene_get", object=tree["object"])["parameters"]["branchSplines"]
    other = q("vegetation.scene_apply", species="Scots Pine", parameters={"height": 7.25})
    for obj, expected in ((other, []), (tree, updated), (other, [])):
        q("select.object", name=obj["object"])
        deadline = time.monotonic() + 5
        while True:
            opened = q("vegetation.draft")
            params = opened["parameters"]
            if (opened["species"] == obj["species"] and
                    params.get("branchSplines", []) == expected and
                    (expected or params.get("height") == 7.25)):
                break
            if time.monotonic() >= deadline:
                raise AssertionError(("Selection failed to restore tree", obj["object"], opened))
            time.sleep(0.05)
    assert q("vegetation.scene_get", object=tree["object"])["parameters"]["branchSplines"] == updated


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--scene", action="store_true")
    mode.add_argument("--selection", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O")
    ipc = RtIpc()
    try:
        check_build(ipc.call)
        if args.selection:
            check_selection(ipc.call)
        if args.scene:
            check_scene(ipc.call)
        print("VEGETATION BRANCH CHECKS PASSED")
    finally:
        ipc.close()
