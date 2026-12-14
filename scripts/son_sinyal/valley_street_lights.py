"""Bake the RoadValley street lamps into an existing local RTP8. See VALLEY_STREET_LIGHTS.md."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np
from PIL import Image

from station_grass import SCENE, ROOT, Mesh, append_geometry, read_groups, road


PROJECT = SCENE / "Son_Sinyal_Highlands_RoadValley.rtp"
EXPORT = ROOT / "docs/dev/.captures/street_light_mesh.json"
PACK = Path(r"E:\3d model_arsiv\lights\Street_Lights_Pack_A1")
ZONE = "ss_verge_outside"
DAY = "environment.daylight"
PREFIX = "ss_valley_pole_"
# Road station, shoulder, daylight threshold, sample interval, output.
LAYOUT = [(25, -1, .32, .81, 103), (39, 1, .29, 1.64, 96),
          (53, -1, .35, 1.12, 111), (66, 1, .31, 2.39, 106),
          (78, -1, .28, 1.98, 94),
          (14.8, -1, .34, .94, 84), (14.7, 1, .33, 1.42, 87),
          (13.5, -1, .30, 2.15, 68)]
YARD_X = {6: 23., 7: 38.4, 8: 14.1}
# Wait after ignition or recovery, reduced output, time to recover.
FAULTS = {
    2: [(2.4, 0, .72), (.36, 9, .31), (13.6, 3, .54), (7.8, 21, .38),
        (24.2, 0, 1.15), (.55, 12, .22), (17.4, 6, .6)],
    5: [(7.1, 8, .94), (19.7, 0, .58), (11.3, 15, .45), (29.1, 6, .73)],
    7: [(4.2, 0, .86), (.48, 11, .38), (18.6, 5, .71), (9.4, 0, .45),
        (31.2, 9, 1.23), (12.9, 0, .57)],
}


def event(kind, target):
    return dict(type="event", event=kind, target=target)


def var(name, value, op="==", scope="scene"):
    return dict(type="var", scope=scope, name=name, op=op, value=value)


def put(name, value, scope="scene"):
    return dict(type="var.set", scope=scope, name=name, value=value)


def timer(name, seconds, repeat=False):
    return dict(type="timer.start", id=name, duration_s=seconds, repeat=repeat)


def rule(game, name, conditions, actions):
    assert 0 < len(actions) <= 32
    when = dict(type="all", conditions=conditions) if len(conditions) > 1 else conditions[0]
    game["rules_v2"].append(dict(id=name, when=when, actions=actions))


def room_lights(root):
    game = root["game_design"]
    rules = game["rules_v2"]
    rules[:] = [r for r in rules if not r["id"].startswith("ss-verge-")]
    guards = {}
    for r in rules:
        if not r["id"].startswith("ss_lens_") or not r["id"].endswith("-break"):
            continue
        name, = [a["light"] for a in r["actions"] if a["type"] == "light.set"]
        key, = [a["name"] for a in r["actions"] if a["type"] == "var.set"]
        assert game["variables"]["scene"][key] is False
        guards[name] = key
    assert len(guards) == 32 and set(guards) <= {l["name"] for l in root["lights"]}
    enter, leave = event("zone.enter", ZONE), event("zone.exit", ZONE)
    zone, = [z for z in game["game_session"]["zones"] if z["name"] == ZONE]
    zone["min"][2] = 6.8  # Just beyond the last indoor light box (6.6 m).
    outside = "ss_verge.outside"
    game["variables"]["scene"][outside] = False
    for r in rules:
        if ((r["id"].startswith("son-sinyal-annex-") and "-flicker" in r["id"])
                or (r["id"].startswith("son-sinyal-wide-") and "_fault" in r["id"])):
            r["when"]["conditions"].append(var(outside, False))
    restart, = [r["actions"] for r in rules if r["id"] == "son-sinyal-wide-fault-start"]
    rule(game, "ss-verge-resume-faults", [leave], deepcopy(restart))
    for i, (name, broken) in enumerate(guards.items()):
        rule(game, f"ss-verge-restore-{i}", [leave, var(broken, False)],
             [dict(type="light.set", light=name, visible=True)])
    # Only visibility is gated. Preserve the output selected by gameplay.
    rule(game, "ss-verge-hide", [enter],
         [dict(type="light.set", light=name, visible=False) for name in guards])
    indicators = ["ss_front_sentry_status", "ss_east_sentry_status"]
    for condition, visible in [(enter, False), (leave, True)]:
        rule(game, f"ss-verge-indicators-{int(visible)}", [condition],
             [put(outside, not visible)] +
             [dict(type="light.set", light=name, visible=visible) for name in indicators])


def wire(game, pole, threshold, interval, power, color, faults):
    light = pole + "_light"
    broken, lit = pole + ".broken", pole + ".lit"
    game["variables"].setdefault("persistent", {}).setdefault(broken, False)
    game["variables"]["scene"][lit] = False
    healthy = var(broken, False, scope="persistent")
    running = var(lit, True)
    watch = pole + ".check"
    check = event("timer.fired", watch)
    start = [timer(watch, interval, True)]
    stop = [dict(type="timer.stop", id=watch)]
    off = [put(lit, False), dict(type="light.set", light=light, intensity=0.)]
    # The point light loader normalizes a zero-power color to white.
    on = dict(type="light.set", light=light, intensity=power, color=color)
    ignite = [put(lit, True), on]
    if faults:
        # Chain one-shots with unequal gaps and depths. There is no per-frame
        # animation and no delayed unconditional command to re-light a broken lamp.
        fault = pole + ".fault"
        phase = pole + ".phase"
        game["variables"]["scene"][phase] = 0
        recover = pole + ".recover"
        ignite += [put(phase, 0), timer(fault, faults[0][0])]
        off += [dict(type="timer.stop", id=k) for k in (fault, recover)]
        for i, (_, depth, duration) in enumerate(faults):
            nxt = (i + 1) % len(faults)
            rule(game, f"{pole}-dip-{i}", [event("timer.fired", fault), healthy, running,
                 var(phase, i)],
                 [dict(type="light.set", light=light, intensity=depth),
                  put(phase, nxt), timer(recover, duration)])
            rule(game, f"{pole}-recover-{i}", [event("timer.fired", recover), healthy,
                 running, var(phase, nxt)], [on, timer(fault, faults[nxt][0])])
    rule(game, pole + "-enter", [event("zone.enter", ZONE), healthy], start)
    rule(game, pole + "-leave", [event("zone.exit", ZONE)], stop + off)
    rule(game, pole + "-on", [check, healthy, var(lit, False), var(DAY, threshold, "<=")],
         ignite)
    rule(game, pole + "-off", [check, running, var(DAY, threshold + .11, ">=")], off)
    # The housing and lens stay in the static geometry. Reassert off after the
    # event batch in case a timer and damage were queued in the same tick.
    latch = pole + ".latched"
    rule(game, pole + "-break", [event("character.hit", pole + "_head"), healthy],
         [put(broken, True, "persistent"), *stop, *off, timer(latch, .01)])
    rule(game, pole + "-latch", [event("timer.fired", latch)], stop + off)


def materials(root, shared, blob, pack):
    mats = shared["materials"]["materials"]
    textures = shared["textures"]
    folder = pack / "Street_Lights_Pack_A1_Textures"
    slots = {}
    for name, prefix in [("Street_Light_A", "Street_Light_A"), ("Street_Light_Glass",
                         "Street_Light_Glass"), ("Light", None)]:
        slot = len(mats)
        slots[name] = slot
        mat = deepcopy(mats[6])
        mat.update(id=slot, name="Valley / " + name)
        for field in ("albedoProperty", "normalProperty", "roughnessProperty"):
            mat[field].pop("texture", None)
        mat["roughnessProperty"]["intensity"] = .52 if slot == slots["Street_Light_A"] else .29
        mat["metallicProperty"]["intensity"] = .38 if name == "Street_Light_A" else .02
        if prefix:
            for suffix, prop, usage in [("BaseMap", "albedoProperty", "albedo"),
                                        ("Normal", "normalProperty", "normal")]:
                path = folder / f"{prefix}_{suffix}.png"
                data = path.read_bytes()
                with Image.open(path) as image:
                    w, h = image.size
                key = "assets/station/valley_" + path.name
                textures.append(dict(id=max(t["id"] for t in textures) + 1,
                    mode="embed", usage=usage, original_name=key, format=".png",
                    width=w, height=h, offset=len(blob), size=len(data)))
                blob.extend(data)
                mat[prop]["texture"] = key
        mats.append(mat)
    shared["materials"]["material_count"] = len(mats)
    root["next_texture_id"] = max(t["id"] for t in textures) + 1
    return slots


def place(parts, slots, terrain, height, pole, z, side, yard_x):
    slope = float(road(z + .5) - road(z - .5))
    inward = -side * np.array([1., 0., -slope]) / math.hypot(1., slope)
    rot = np.array([inward, [0., 1., 0.], [-inward[2], 0., inward[0]]])
    base = np.array([float(road(z)), 0., float(z)]) - 4.59 * inward
    if yard_x is not None:
        base[0] = yard_x
    origin = np.array(terrain["transform"]["position"])
    u, v = (base - origin)[[0, 2]] * (len(height) - 1) / terrain["heightmap"]["scale_xz"]
    i, j = int(u), int(v)
    patch = height[j:j+2, i:i+2]
    base[1] = origin[1] + [1-v+j, v-j] @ patch @ [1-u+i, u-i] - .075
    meshes = [Mesh(pole, tuple(base)), Mesh(pole + "_head", tuple(base))]
    for part in parts:
        name = part["material"]
        points = np.asarray(part["positions"]) @ rot * 2.15
        triangles = np.asarray(part["indices"]).reshape(-1, 3)
        # Include the metal shade around the lens, leaving the shaft independent.
        head = np.asarray(part["positions"])[triangles, 0].min(axis=1) > .45
        for mesh, mask in zip(meshes, (~head, head)):
            ids = triangles[mask].ravel()
            first = len(mesh.positions)
            mesh.indices.extend(range(first, first + len(ids)))
            mesh.positions.extend(points[ids].tolist())
            mesh.normals.extend((np.asarray(part["normals"])[ids] @ rot).tolist())
            mesh.uv.extend(np.asarray(part["uvs"])[ids].tolist())
            mesh.material_ids.extend([slots[name]] * len(ids))
        if name == "Street_Light_Glass":
            lamp = base + (points.min(0) + points.max(0)) * .5
            lamp[1] = base[1] + points[:, 1].min() - .17
    print(pole, "base", base.round(2), "light", lamp.round(2))
    return meshes, lamp.tolist()


def relocate(obj, end, delta):
    if isinstance(obj, list):
        for item in obj:
            relocate(item, end, delta)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("instances_binary_offset", "offset") and isinstance(v, int) and v >= end:
                obj[k] += delta
            elif isinstance(v, (dict, list)):
                relocate(v, end, delta)


def build(project, pack, export, apply):
    files = [Path(str(project) + s) for s in ("", ".shared", ".bin")]
    versions = [f.stat().st_mtime_ns for f in files]
    root, shared = [json.loads(f.read_bytes()) for f in files[:2]]
    existing = {l["name"]: l for l in root["lights"] if l["name"].startswith(PREFIX)}
    if existing and set(existing) != {f"{PREFIX}{i}_light" for i in range(1, 6)}:
        raise ValueError("Expected either the original scene or exactly five road lights")
    blob = bytearray(files[2].read_bytes())
    end = read_groups(blob)[3]
    parts = json.loads(export.read_bytes())["parts"]
    terrain = root["terrain_system"]["terrains"][0]
    hm = terrain["heightmap"]
    height = np.fromfile(project.parent / hm["binary_file"], "<f4", offset=16)
    height = height.reshape(hm["height"], hm["width"]) * hm["scale_y"]
    game = root["game_design"]
    if existing:
        slots = {m["name"].removeprefix("Valley / "): m["id"]
                 for m in shared["materials"]["materials"] if m["name"].startswith("Valley / ")}
        game["rules_v2"] = [r for r in game["rules_v2"] if not r["id"].startswith(PREFIX)]
    else:
        room_lights(root)
        game["variables"]["scene"][DAY] = 1.
        slots = materials(root, shared, blob, pack)
    meshes = []
    for i, (z, side, threshold, interval, power) in enumerate(LAYOUT, 1):
        pole = PREFIX + str(i)
        if pole + "_light" in existing:
            wire(game, pole, threshold, interval, power, existing[pole + "_light"]["color"],
                 FAULTS.get(i))
            continue
        nodes, pos = place(parts, slots, terrain, height, pole, z, side, YARD_X.get(i))
        meshes.extend(nodes)
        root["lights"].append(dict(id=max(l["id"] for l in root["lights"]) + 1,
            name=pole + "_light", type=0, intensity=0., radius=.32, position=pos,
            color=[1., .69 + .02 * i, .44 + .02 * i], direction=[0., 0., 0.],
            influence_range=15.5, influence_box_enabled=False, distance_falloff=2.,
            cast_shadows=False))
        light = root["lights"][-1]
        if i in YARD_X:
            light.update(influence_range=12., influence_box_enabled=True,
                         influence_box_min=[pos[0]-12., -1., 6.85],
                         influence_box_max=[pos[0]+12., 9., pos[2]+12.])
        wire(game, pole, threshold, interval, power, light["color"], FAULTS.get(i))
    previous = len(blob)
    append_geometry(shared, blob, meshes)
    delta = len(blob) - previous
    relocate(root, end, delta)
    assert delta > 0 and read_groups(blob)[3] == end + delta
    assert all(blob[t["offset"]:t["offset"]+8] == b"\x89PNG\r\n\x1a\n"
               for t in shared["textures"][-4:])
    assert len({r["id"] for r in game["rules_v2"]}) == len(game["rules_v2"]) <= 1024
    print(len(game["rules_v2"]), "rules,", delta, "geometry bytes")
    if not apply:
        return
    suffix = ".before_yard_lights" if existing else ".before_street_lights"
    backup = project.parent / (project.name + suffix)
    backup.mkdir()
    with tempfile.TemporaryDirectory(dir=project.parent) as tmp:
        for f, obj in zip(files, (root, shared, blob)):
            shutil.copy2(f, backup / f.name)
            data = obj if obj is blob else json.dumps(obj, ensure_ascii=False, allow_nan=False,
                                                     separators=(",", ":")).encode() + b"\n"
            (Path(tmp) / f.name).write_bytes(data)
        if versions != [f.stat().st_mtime_ns for f in files]:
            raise RuntimeError("Scene changed during bake, no files published")
        published = []
        try:
            for f in reversed(files):
                (Path(tmp) / f.name).replace(f)
                published.append(f)
        except Exception:
            for f in published:
                shutil.copy2(backup / f.name, f)
            raise
    print("Installed", project, "backup", backup)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--pack", type=Path, default=PACK)
    parser.add_argument("--export", type=Path, default=EXPORT)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    build(args.project, args.pack, args.export, args.apply)
