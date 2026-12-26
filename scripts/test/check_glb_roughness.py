"""Compare an already loaded fresh scatter library material with its GLB.
    python scripts/test/check_glb_roughness.py path/to/alder_a.glb foliage_..._alder_leaves
No scene changes. Use a fresh project to avoid intentional saved overrides.
"""
import argparse
import json
import math
from pathlib import Path
from rt_ipc import RtIpc


def roughness(path, registered):
    with path.open("rb") as f:
        if f.read(4) != b"glTF":
            raise ValueError("expected GLB")
        f.seek(12)
        size = int.from_bytes(f.read(4), "little")
        if f.read(4) != b"JSON":
            raise ValueError("missing GLB JSON chunk")
        data = json.loads(f.read(size))
    matches = [m for m in data["materials"] if m.get("name") and
               registered.endswith("_" + m["name"])]
    if len(matches) != 1:
        raise ValueError("choose a uniquely suffixed material from material.list")
    return matches[0]["pbrMetallicRoughness"].get("roughnessFactor", 1.0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("material")
    args = parser.parse_args()
    expected = roughness(args.path, args.material)
    actual = RtIpc().call("material.get_param", material_name=args.material, param="roughness")
    assert math.isclose(actual, expected, abs_tol=1e-5), (expected, actual)
    print(args.material, actual)
