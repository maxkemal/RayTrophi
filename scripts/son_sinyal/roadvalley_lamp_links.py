"""Upgrade the existing eight RoadValley lights without rebuilding geometry."""
import argparse
from copy import deepcopy
import json
import mmap
from pathlib import Path
import shutil
import tempfile

import numpy as np

from valley_street_lights import FAULTS, LAYOUT, PREFIX, PROJECT, ROOT, read_groups


def emission(pole, fraction):
    return {pole + "_glass": round(.92 * fraction, 5),
            pole + "_bulb": round(3.2 * fraction, 5)}


def encode(value, indent):
    return json.dumps(value, indent=2).replace("\n", "\r\n" + " " * indent).encode()


def upgrade(scene, shared, binary):
    raw = scene.read_bytes()
    root = json.loads(raw)
    before = shared.read_bytes()
    library = json.loads(before)
    materials = library["materials"]["materials"]
    initial = len(materials)
    if initial != 262 or [m["id"] for m in materials] != list(range(initial)):
        raise ValueError("Expected the original 262-slot RoadValley library")
    rules = root["game_design"]["rules_v2"]
    lights = {light["name"]: light for light in root["lights"]}
    with binary.open("r+b") as f, mmap.mmap(f.fileno(), 0) as data:
        groups = dict(read_groups(data)[2])
        for number, layout in enumerate(LAYOUT, 1):
            pole = PREFIX + str(number)
            light = lights[pole + "_light"]
            old = encode(light, 4)
            light.update(type=2, direction=[0., -1., 0.], angle=70., falloff=.2)
            if raw.count(old) != 1:
                raise ValueError("Unexpected light record")
            raw = raw.replace(old, encode(light, 4), 1)
            if number in FAULTS:
                _, _, _, n, _, start, _ = groups[pole + "_head"]
                offset = start + 32 * n
                ids = np.frombuffer(data, "<u2", n, offset).copy()
                if set(ids) != {252, 253, 254}:
                    raise ValueError("Unexpected fixture materials")
                for original, name in zip((253, 254), emission(pole, 1.)):
                    material = deepcopy(materials[original])
                    material.update(id=len(materials), name=name)
                    material["emissionProperty"].update(color=light["color"], intensity=0.)
                    ids[ids == original] = material["id"]
                    materials.append(material)
                data[offset:offset + n * 2] = ids.tobytes()
            for rule in rules:
                if not rule["id"].startswith(pole + "-"):
                    continue
                prior = encode(rule, 6)
                for action in rule["actions"]:
                    if action.get("light") != light["name"] or action["type"] != "light.set":
                        continue
                    # Keep the shadow slot during short dips. Release it at daylight/exit.
                    action["cast_shadows"] = action["intensity"] > 0 or "-dip-" in rule["id"]
                    if number in FAULTS:
                        action["emission"] = emission(pole, action["intensity"] / layout[-1])
                if raw.count(prior) != 1:
                    raise ValueError("Unexpected lamp rule " + rule["id"])
                raw = raw.replace(prior, encode(rule, 6), 1)
        data.flush()
    if json.loads(raw) != root:
        raise ValueError("Unexpected scene changes")
    scene.write_bytes(raw)
    library["materials"]["material_count"] = len(materials)
    extra = json.dumps(materials[initial:], separators=(",", ":")).encode()[1:-1]
    marker = b'],"version":3},"textures":'
    after = before.replace(marker, b',' + extra + marker, 1).replace(
        b'"material_count":262', b'"material_count":268', 1)
    if json.loads(after) != library:
        raise ValueError("Unexpected material library changes")
    shared.write_bytes(after)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    files = [Path(str(PROJECT) + suffix) for suffix in ("", ".shared", ".bin")]
    versions = [p.stat().st_mtime_ns for p in files]
    base = ROOT / ".tmp"
    base.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base) as folder:
        staged = [Path(folder) / p.name for p in files]
        for src, dst in zip(files, staged):
            shutil.copyfile(src, dst)
        upgrade(*staged)
        if args.write:
            backup = Path(tempfile.mkdtemp(prefix="before_lamp_links_", dir=base))
            for p in files:
                shutil.copy2(p, backup / p.name)
            if [p.stat().st_mtime_ns for p in files] != versions:
                raise RuntimeError("Scene changed during staging")
            replaced = []
            try:
                for index in (1, 2, 0):
                    staged[index].replace(files[index])
                    replaced.append(files[index])
            except OSError:
                for p in reversed(replaced):
                    shutil.copy2(backup / p.name, p)
                raise
            print("Backup", backup)
        print("Checked eight spot lights and three independent emission pairs")


if __name__ == "__main__":
    main()
