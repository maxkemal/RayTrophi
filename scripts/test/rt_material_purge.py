"""No arguments: inventory GLB base-color images in the Island asset directory.
--scratch: destructive IPC test on an open disposable RTP copy under docs/dev/.captures/.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import struct
import time
import uuid

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def atlas_budget(folder):
    before = 0
    unique = {}
    slots = 0
    files = sorted(folder.glob("*_[abcd].glb"))
    for path in files:
        data = path.read_bytes()
        size = struct.unpack_from("<I", data, 12)[0]
        doc = json.loads(data[20:20+size])
        seen = set()
        for material in doc["materials"]:
            ref = material.get("pbrMetallicRoughness", {}).get("baseColorTexture")
            if not ref:
                continue
            source = doc["textures"][ref["index"]]["source"]
            image = doc["images"][source]
            view = doc["bufferViews"][image["bufferView"]]
            start = 28 + size + view.get("byteOffset", 0)
            with Image.open(io.BytesIO(data[start:start+view["byteLength"]])) as im:
                rgba = im.convert("RGBA")
            digest = (rgba.size, hashlib.sha256(rgba.tobytes()).digest())
            byte_count = rgba.width * rgba.height * 4
            unique[digest] = byte_count
            roles = ["base"]
            if material.get("alphaMode", "OPAQUE") != "OPAQUE" and rgba.getextrema()[3][0] < 255:
                roles.append("alpha")
            for role in roles:
                if (source, role) not in seen:
                    before += byte_count
                    slots += 1
                    seen.add((source, role))
    assert files and 0 < sum(unique.values()) <= before
    print(len(files), "GLBs,", slots, "views ->", len(unique), "images")
    print("RGBA8 base-level model only, bytes:", before, "->", sum(unique.values()))


def live(path):
    from rt_ipc import RtIpc
    path = path.resolve(strict=True)
    assert path.is_relative_to((ROOT / "docs/dev/.captures").resolve())
    ipc = RtIpc()
    call = ipc.call
    if path.suffix != ".rtp" or Path(call("project.path")).resolve() != path:
        raise ValueError("Open the specified disposable project copy")
    prefix = "test_" + uuid.uuid4().hex[:12]
    names = [call("material.create", type="principled", name=prefix+str(i)) for i in range(3)]
    for name in names[1:]:
        file = path.parent / (name+".png")
        with file.open("xb") as f:
            Image.new("RGBA", (16, 16), (13, 44, 201, 145)).save(f, "PNG")
        for slot in ["base_color", "opacity"]:
            call("material.set_texture", material_name=name, slot=slot, path=str(file))
    rows = call("material.memory")["textures"]
    row = next(r for r in rows if any(names[1] in x for x in r["names"]))
    assert row["shares"] >= 2 and row["bindings"] >= 4
    print("Shared GPU bytes before purge:", row["gpu_bytes"])
    preview = call("material.purge_unused")
    assert preview["dry_run"] and set(names[1:]) <= {x["name"] for x in preview["materials"]}
    before = time.perf_counter()
    call("material.clear_texture", material_name=names[1], slot="opacity")
    print("clear_texture seconds", time.perf_counter()-before)
    assert call("material.purge_unused", dry_run=True)["count"] == preview["count"]
    removed = {r["id"] for r in preview["materials"]}
    retained = {r["name"]: r["id"] for r in call("material.list") if r["id"] not in removed}
    call("material.purge_unused", dry_run=False)
    assert {r["name"]: r["id"] for r in call("material.list")} == retained
    assert not call("material.purge_unused")["count"]
    rows = call("material.memory")["textures"]
    assert not any(names[1] in x for row in rows for x in row["names"])
    print("PASS purge and shared bindings")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--assets", type=Path, default=ROOT/"x64/Release/assets/vegetation/island")
    args = parser.parse_args()
    if args.scratch:
        live(args.scratch)
    else:
        atlas_budget(args.assets)
