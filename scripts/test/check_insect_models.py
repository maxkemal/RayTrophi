"""P19. Read GLB counts and bound procedural topology. --live verifies generated counts."""
import argparse
import json
from pathlib import Path
import re
import struct

ROOT = Path(__file__).resolve().parents[2] / "RayTrophiStudio"
LIMIT = (8500, 700, 80)


def triangles(path):
    data = path.read_bytes()
    assert data[:4] == b"glTF"
    size = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20:20 + size])
    return sum(doc["accessors"][p["indices"]]["count"] // 3
               for mesh in doc["meshes"] for p in mesh["primitives"])


def recipe_counts(recipe, source):
    preset = recipe["preset"]
    block = source.split('preset == "' + preset + '"')[1].split("};")[0]
    p = {name: float(value) for name, value in
         re.findall(r'[{]"([a-z_]+)", ([0-9.]+)[}]', block)}
    p.update(recipe["params"])
    legs = 2 * int(p["leg_pairs"])
    assert legs == (8 if preset == "spider" else 6)
    wing_pairs = int(p["wing_pairs"])
    antenna = int(p["antenna_length"] > .01)
    jaws = int(p["mandible_length"] > .02)
    teeth = int(p["mandible_length"] > p["head_ratio"])
    shell = int('"shell_dome", true' in block)
    # Two capped tubes, head and eyes, antennae, mandibles, elytra, wings and legs.
    return [4*18*13 + 224 + 200 + antenna*60 + jaws*72 + teeth*80 +
            shell*320 + wing_pairs*256 + legs*96,
            4*6*6 + 36 + 60 + antenna*24 + jaws*24 + shell*64 + wing_pairs*48 + legs*12,
            4*3*3 + 12 + shell*16 + int(wing_pairs > 0)*8]


def main(live):
    if live:
        from rt_ipc import RtIpc
        client = RtIpc()
    source = (ROOT / "source/src/Fauna/Authoring/ArthropodFamily.cpp").read_text(encoding="utf8")
    files = sorted((ROOT / "assets/fauna/insects").glob("*.json"))
    assert len(files) == 12
    migrated = {"firefly", "gnat_swarm", "butterfly", "grasshopper"}
    for file in files:
        spec = json.loads(file.read_text(encoding="utf8"))
        model = spec.get("model", {})
        if file.stem in migrated:
            assert model["recipe"]["preset"] == file.stem
            assert model["recipe"]["id"] == spec["id"]
            assert "path" not in model and "lods" not in model
        if "path" in model:
            path = file.parent / model["path"]
            counts = [triangles(path.with_name(path.stem + suffix + ".glb"))
                      for suffix in ("", "_lod1", "_lod2")]
            kind = "GLB"
        elif "recipe" in model:
            recipe = model["recipe"]
            counts = recipe_counts(recipe, source)
            kind = "predicted"
            if live:
                report = client.call("fauna.author.build", recipe=recipe)
                assert report["triangles"] == counts, (file, counts, report["triangles"])
                kind = "generated"
        else:
            raise AssertionError(f"{file}: expected a model")
        assert all(0 < n <= limit for n, limit in zip(counts, LIMIT)), (file, counts)
        print(file.stem, kind, counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    main(parser.parse_args().live)
