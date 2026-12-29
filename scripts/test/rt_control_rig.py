"""C6. Default is offline. --live --species wolf uses a disposable empty,
untitled Studio session and resets it afterwards. Repeat separately with horse,
cat, crow, --import-rig file.glb or --vehicle. Requires numpy.
--panel observations.json supplies independent UI measurements per control:
{"control_id":{"displayed":{...},"edited":{...},"ipc_after_edit":{...},
"visible":true}}. Record the UI edit and IPC readback in a separate pass.
Without these or without
the relevant engine surfaces the live run reports incomplete, never a pass.
"""
import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np

PAWS = ("paw_FL", "paw_FR", "paw_HL", "paw_HR")
WOLF = set(("root body hips chest neck head look_at jaw ear_L ear_R tail scapula_L scapula_R "
            "pole_FL pole_FR pole_HL pole_HR").split()).union(PAWS)
# Every generated quadruped must expose the same core control contract. Birds do
# not have quadruped paws/poles, so keep their smaller expected set explicit.
EXPECTED_CONTROLS = {
    "wolf": WOLF,
    "horse": WOLF,
    "cat": WOLF,
    "crow": set("root body hips chest neck head look_at jaw tail wing_L wing_R foot_L foot_R".split()),
}

# The direct exporter prefers bind positions (P_orig). Re-exporting POSITION
# after a move would therefore miss skinning. Evaluate the exported weights
# with the live solved hierarchy, excluding hidden and unreferenced vertices.
_skin_cache = {}


def _skin_data(call, path, character):
    import struct
    import json
    import numpy as np
    from pathlib import Path

    path = Path(path)
    key = (path, character)
    if key in _skin_cache and path.is_file():
        return _skin_cache[key]
    call("scene.export_gltf", path=str(path), materials=False, animations=False,
         skinning=True, gpu_instancing=False)
    data = path.read_bytes()
    magic, version, total, size, tag = struct.unpack_from("<4sIII4s", data)
    if (magic, version, total, tag) != (b"glTF", 2, len(data), b"JSON"):
        raise ValueError("invalid GLB snapshot")
    doc = json.loads(data[20:20 + size])
    binary = memoryview(data)[28 + size:]

    def read(index):
        acc = doc["accessors"][index]
        view = doc["bufferViews"][acc["bufferView"]]
        dtype = np.dtype({5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[acc["componentType"]])
        width = {"SCALAR": 1, "VEC3": 3, "VEC4": 4, "MAT4": 16}[acc["type"]]
        offset = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        return np.ndarray((acc["count"], width), dtype=dtype, buffer=binary, offset=offset,
                          strides=(view.get("byteStride", width * dtype.itemsize), dtype.itemsize))

    nodes = doc["nodes"]
    parents = {child: i for i, n in enumerate(nodes) for child in n.get("children", [])}
    parts = []
    for node in nodes:
        if "mesh" not in node or "skin" not in node:
            continue
        if not call("scene.object_info", name=node["name"])["visible"]:
            continue
        skin = doc["skins"][node["skin"]]
        inverse = read(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
        for prim in doc["meshes"][node["mesh"]]["primitives"]:
            attrs = prim["attributes"]
            ids = np.unique(read(prim["indices"]))
            p = read(attrs["POSITION"])[ids]
            parts.append((skin["joints"], inverse, np.c_[p, np.ones(len(p))],
                          read(attrs["JOINTS_0"])[ids], read(attrs["WEIGHTS_0"])[ids]))
    if not parts:
        raise ValueError("no indexed visible skinned mesh in exported fixture")
    _skin_cache.clear()
    _skin_cache[key] = nodes, parents, parts
    return _skin_cache[key]


def bone_world(call, path, character):
    import numpy as np
    nodes, parents, parts = _skin_data(call, path, character)
    locals_ = call("rig.get_pose_state", character=character)["local_transforms"]
    world = {}

    def visit(index):
        name = nodes[index]["name"]
        if name not in world:
            local = np.asarray(locals_[name], dtype=float).reshape(4, 4)
            world[name] = visit(parents[index]) @ local if index in parents else local
        return world[name]

    for joints, *_ in parts:
        for index in joints:
            if nodes[index]["name"] in locals_:
                visit(index)
    if not world:
        raise ValueError("exported joint names do not match the evaluated rig")
    return world


def visible_vertices(call, path, character):
    import numpy as np
    nodes, _, parts = _skin_data(call, path, character)
    world = bone_world(call, path, character)
    clouds = []
    for joints, inverse, points, indices, weights in parts:
        matrices = np.zeros_like(inverse, dtype=float)
        for j in np.unique(indices[weights > 0]):
            matrices[j] = world[nodes[joints[j]]["name"]] @ inverse[j]
        if not np.allclose(weights.sum(axis=1), 1, atol=1e-4):
            raise ValueError("unweighted visible vertex")
        vertices = np.zeros((len(points), 3))
        for slot in range(4):
            transformed = np.einsum("nij,nj->ni", matrices[indices[:, slot], :3], points)
            vertices += weights[:, slot, None] * transformed
        clouds.append(vertices)
    result = np.concatenate(clouds)
    if not result.size or not np.isfinite(result).all():
        raise ValueError("empty or non-finite skin")
    return result


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def stable(before, after):
    require(before.keys() == after.keys() and before, "joint set changed")
    for name, a in before.items():
        b = after[name]
        require(np.linalg.norm(a[:3, 3] - b[:3, 3]) < 1e-4, name + " moved >=0.1 mm")
        for u, v in zip(a[:3, :3].T, b[:3, :3].T):
            require(np.linalg.norm(u) > 0 and np.linalg.norm(v) > 0 and
                    np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v)), u @ v)) < 0.05,
                    name + " turned >=0.05 degrees")


def change(row):
    values = row["values"]
    if row["id"].startswith("pole_"):
        pole = list(values["pole"])
        pole[0] += .08
        return {"pole": pole}
    if row["binding"] in ("ik", "aim"):
        return {"tx": values["tx"] + .04}
    if row["binding"] == "driven":
        return {"value": .35 if values["value"] < .2 else .05}
    channels = [c for c in row["channels"] if not c["locked"]]
    for key in ("tx", "rx", "ry", "rz", "ty", "tz"):
        if any(c["id"] == key for c in channels):
            return {key: .025 if key.startswith("t") else 8.0}
    ch = channels[0]
    return {ch["id"]: ch["min"] + .65 * (ch["max"] - ch["min"])}


def moved(before, after):
    a, b = np.asarray(before), np.asarray(after)
    require(a.shape == b.shape and a.ndim == 2 and a.shape[1] == 3 and len(a),
            "inconsistent geometry")
    return float(np.linalg.norm(a - b, axis=1).max())


def exercise(call, character, path, species, panel, snapshot=visible_vertices, bones=bone_world):
    errors = []
    start = time.monotonic()

    def check(label, fn):
        try:
            fn()
        except Exception as exc:
            errors.append(f"{label}: {exc}")

    def op(method, control, **kw):
        return call("control." + method, character=character, control=control, **kw)

    def pose():
        return bones(call, path, character)

    def points():
        return snapshot(call, path, character)

    def listing():
        return call("control.list", character=character)["controls"]

    initial = pose() if bones else None
    initial_points = points()
    if snapshot is visible_vertices and species != "import":
        nodes, _, parts = _skin_data(call, path, character)
        joints, inverse, *_ = parts[0]
        rest = {nodes[j]["name"]: np.linalg.inv(m)
                for j, m in zip(joints, inverse) if nodes[j]["name"] in initial}
        check("generated bind pose", lambda: stable(rest, {k: initial[k] for k in rest}))
    if snapshot is visible_vertices:
        call("rig.studio", character=character)
    rows = listing()
    if species == "vehicle":
        require(len(rows) >= 6 and all(r["shape"] for r in rows), "missing vehicle handles")
    if bones:
        check("setup joint transforms", lambda: stable(initial, pose()))
    by_id = {row["id"]: row for row in rows}
    require(len(rows) == len(by_id) and rows, "missing or duplicate controls")
    check("automatic setup", lambda: require(moved(initial_points, points()) < .0001,
                                              "setup moved pre-existing vertices"))
    expected = EXPECTED_CONTROLS.get(species)
    if expected is not None:
        missing = expected - by_id.keys()
        if missing:
            errors.append(f"incomplete default {species}: {sorted(missing)}")
    for key, row in by_id.items():
        if time.monotonic() - start >= 60:
            errors.append("60 s budget exceeded")
            break
        if row.get("readonly"):
            errors.append(key + ": read-only control needs provider motion")
            continue

        def probe():
            op("select", key)
            state = op("get", key)
            require(state["selected"], "selection not reflected")
            before = points()
            try:
                op("set", key, value=change(state))
                displacement = moved(before, points())
                require(displacement > 1e-4, "no visible vertex moved >=0.1 mm")
                print(f"{key}: {displacement * 1000:.4f} mm")
                if panel is not None:
                    observed = panel[key]
                    current = op("get", key)["values"]
                    require(observed["displayed"] == current, "panel readback mismatch")
                    require(observed["visible"], "missing viewport handle")
                    require(observed["ipc_after_edit"] == observed["edited"] and
                            observed["edited"] != current, "panel edit mismatch")
            finally:
                op("reset", key)
            require(moved(before, points()) < .0001, "reset did not restore skin")
        check(key, probe)

    if "ear_L" in by_id:
        def mirror():
            try:
                op("set", "ear_L", value=change(op("get", "ear_L")))
                before = points()
                op("mirror", "ear_L")
                require(moved(before, points()) > 1e-4, "mirror did not move skin >=0.1 mm")
            finally:
                op("reset", "ear_L")
                op("reset", "ear_R")
        check("mirror", mirror)

    if "body" in by_id and set(PAWS) <= by_id.keys():
        def pinned():
            before = pose()
            try:
                op("set", "body", value={"ty": -.1})
                after = pose()
                body = by_id["body"]["anchor_bone"]
                require(abs(after[body][1, 3] - before[body][1, 3] + .1) < .001,
                        "body did not descend 10 cm")
                for paw in PAWS:
                    name = by_id[paw]["anchor_bone"]
                    require(np.linalg.norm(before[name][:3, 3] - after[name][:3, 3]) < .001,
                            paw + " slipped >=1mm")
            finally:
                op("reset", "body")
        check("paw pinning", pinned)

        def switch(key, field, value):
            before = pose()
            try:
                op("set", key, value={field: value})
                current = op("get", key)
                actual = current["values"].get(field, current.get(field))
                require(actual == value, field + " was ignored")
                stable(before, pose())
            finally:
                op("reset", key)
        paw = by_id["paw_FL"]
        check("IK/FK", lambda: switch("paw_FL", "ik_weight", 0))
        check("space", lambda: switch("paw_FL", "space",
              next(x for x in paw["spaces"] if x != paw["space"])))

    if panel is None:
        errors.append("panel comparison outstanding")
    return errors


class Fake:
    def __init__(self, dead=None):
        self.keys = sorted(WOLF)
        self.dead = dead
        self.delta = {}
        self.selected = None

    def row(self, key):
        return dict(id=key, selected=key == self.selected, anchor_bone=key,
                    binding="ik" if key in PAWS else "fk", space="world",
                    spaces=["world", "body"], channels=[dict(id="tx", locked=False)],
                    values=dict({"tx": 0, "pole": [0, 0, 1]}, **self.delta.get(key, {})))

    def call(self, method, character, control=None, **kw):
        if method == "control.list":
            return {"controls": [self.row(k) for k in self.keys]}
        if method == "control.set":
            self.delta[control] = kw["value"]
        elif method == "control.reset":
            self.delta.pop(control, None)
        elif method == "control.mirror":
            self.delta["ear_R"] = self.delta[control]
        elif method == "control.select":
            self.selected = control
        elif method != "control.get":
            raise ValueError(method)
        return self.row(control)

    def bones(self, *_):
        out = {k: np.eye(4) for k in self.keys}
        for k, v in self.delta.items():
            out[k][:3, 3] = [v.get("tx", v.get("pole", [0])[0]), v.get("ty", 0), 0]
        return out

    def vertices(self, *_):
        return np.array([m[:3, 3] for k, m in self.bones().items() if k != self.dead])


def rigid_vertices(call, path, character):
    import json
    import struct
    del character
    call("scene.export_gltf", path=str(path), materials=False, animations=False,
         skinning=False, gpu_instancing=False)
    data = path.read_bytes()
    size, = struct.unpack_from("<I", data, 12)
    doc = json.loads(data[20:20 + size])
    parts = []
    for node in doc["nodes"]:
        if "mesh" not in node or not call("scene.object_info", name=node["name"])["visible"]:
            continue
        matrix = np.asarray(node.get("matrix", np.eye(4))).reshape(4, 4).T
        for prim in doc["meshes"][node["mesh"]]["primitives"]:
            a = doc["accessors"][prim["attributes"]["POSITION"]]
            v = doc["bufferViews"][a["bufferView"]]
            require(a["componentType"] == 5126 and a["type"] == "VEC3", "unexpected positions")
            p = np.ndarray((a["count"], 3), dtype="<f4", buffer=data,
                           offset=28 + size + v.get("byteOffset", 0) + a.get("byteOffset", 0),
                           strides=(v.get("byteStride", 12), 4))
            parts.append(p @ matrix[:3, :3].T + matrix[:3, 3])
    return np.concatenate(parts)


def vehicle(call, path, panel):
    parts, wheels = [], []
    call("scene.add_primitive", type="cube", name="C6Chassis", size=1)
    for i in range(4):
        name = "C6Wheel" + str(i)
        call("scene.add_primitive", type="cylinder", name=name, size=.35)
        parts.append(dict(id=name, object=name, parent="", joint="spin", axis=[1, 0, 0],
                          pivot=[-.8 if i % 2 else .8, 0, 1.2 if i < 2 else -1.2]))
        wheels.append(dict(part=name, radius=.35, steer=int(i < 2)))
    definition = dict(body=dict(object="C6Chassis", mass=1200, center_of_mass=[0, .45, 0]),
                      parts=parts, wheels=wheels)
    before = rigid_vertices(call, path, "C6Car")
    call("mech.create", name="C6Car", definition=definition)
    require(moved(before, rigid_vertices(call, path, "C6Car")) < .0001, "vehicle setup moved geometry")
    return exercise(call, "C6Car", path, "vehicle", panel, rigid_vertices, None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--panel", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--species", default="wolf")
    group.add_argument("--import-rig", type=Path)
    group.add_argument("--vehicle", action="store_true")
    args = parser.parse_args()
    start = time.monotonic()
    if not args.live:
        for dead in (None, "jaw"):
            fake = Fake(dead)
            errors = exercise(fake.call, "fixture", None, "wolf", None, fake.vertices, fake.bones)
            expected = (["jaw: no visible vertex moved >=0.1 mm"] if dead else []) + ["panel comparison outstanding"]
            require(errors == expected, str(errors))
        fake = Fake()
        fake.keys.remove("paw_FL")
        fake.keys.remove("body")
        fake.keys.remove("ear_L")
        errors = exercise(fake.call, "fixture", None, "wolf", None, fake.vertices, fake.bones)
        require("incomplete default wolf: ['body', 'ear_L', 'paw_FL']" in errors, str(errors))
        print("PASS fake IPC: dead jaw and missing body, ear and paw detected")
        return 0

    from rt_ipc import RtIpc
    ipc = RtIpc()
    call = ipc.call
    try:
        require(not call("project.path") and not call("scene.list_objects") and
                not call("rig.list_characters"), "disposable empty untitled Studio required")
        with tempfile.TemporaryDirectory(prefix="rt_codex_controls_") as temp:
            path = Path(temp)
            try:
                panel = json.loads(args.panel.read_text()) if args.panel else None
                if args.vehicle:
                    errors = vehicle(call, path / "vehicle.glb", panel)
                else:
                    name = "C6Fixture"
                    if args.import_rig:
                        call("scene.import_model", path=str(args.import_rig.resolve()))
                        name, = call("rig.list_characters")
                    else:
                        call("rig.create_body", character=name, body=args.species)
                    errors = exercise(call, name, path / "skin.glb",
                                      "import" if args.import_rig else args.species, panel)
                    first = call("control.list", character=name)["controls"][0]
                    call("control.set", character=name, control=first["id"], value=change(first))
                    def values():
                        rows = call("control.list", character=name)["controls"]
                        return {row["id"]: row["values"] for row in rows}
                    before = values()
                    project = str(path / "roundtrip.rtp")
                    call("project.save", path=project)
                    call("project.open", path=project)
                    if values() != before:
                        errors.append("persisted controls differ")
            finally:
                call("project.new")
    finally:
        ipc.close()
    if time.monotonic() - start > 60:
        errors.append("run exceeded 60 seconds")
    for error in errors:
        print("INCOMPLETE", error)
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())

