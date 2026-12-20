"""Reads a generated plant asset back and compares it with the upstream buffers of the same recipe.

    python scripts/vegetation/check_asset.py <asset folder> <stem> <upstream dump folder>
"""
import io
import json
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

folder, stem, dump = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
failures = 0


def check(ok, text):
    global failures
    if not ok:
        failures += 1
        print("  FAIL " + text)


data = (folder / (stem + ".glb")).read_bytes()
magic, version, length, json_size, json_tag = struct.unpack("<5I", data[:20])
check((magic, version, length, json_tag) == (0x46546C67, 2, len(data), 0x4E4F534A), "GLB header")
doc = json.loads(data[20:20 + json_size])
blob = data[28 + json_size:]
check(json_size % 4 == 0 and len(blob) % 4 == 0, "chunk alignment")


def view(index):
    v = doc["bufferViews"][index]
    check(v["byteOffset"] % 4 == 0, "view alignment")
    return blob[v["byteOffset"]:v["byteOffset"] + v["byteLength"]]


def accessor(index):
    a = doc["accessors"][index]
    width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]]
    out = np.frombuffer(view(a["bufferView"]), {5125: "<u4", 5126: "<f4"}[a["componentType"]])
    check(out.size == a["count"] * width, "accessor size")
    return out.reshape(-1, width)


def image(slot):
    raw = view(doc["images"][doc["textures"][slot["index"]]["source"]]["bufferView"])
    return np.asarray(Image.open(io.BytesIO(raw)))


check(len(doc["nodes"]) == 1 and not {"matrix", "translation", "rotation", "scale"} & doc["nodes"][0].keys(), "identity node")
primitives = doc["meshes"][0]["primitives"]
check(len(primitives) == 2, "two primitives")
for index, part in enumerate(("bark", "leaf")):
    primitive, material = primitives[index], doc["materials"][primitives[index]["material"]]
    for name, file in (("POSITION", "position"), ("NORMAL", "normal"), ("TEXCOORD_0", "uv"), ("COLOR_0", "color")):
        got = accessor(primitive["attributes"][name])
        want = np.fromfile(dump / f"{part}.{file}.bin", "<f4").reshape(got.shape)
        check(np.abs(got - want).max() <= 1e-4, f"{part} {name}")
    position = doc["accessors"][primitive["attributes"]["POSITION"]]
    got = accessor(primitive["attributes"]["POSITION"])
    check(np.allclose(position["min"], got.min(0), atol=0) and np.allclose(position["max"], got.max(0), atol=0), "bounds")
    raw = (dump / f"{part}.index.bin").read_bytes()
    got = accessor(primitive["indices"]).ravel()
    check(np.array_equal(got, np.frombuffer(raw, "<u2" if len(raw) == got.size * 2 else "<u4")), f"{part} indices")

    albedo, normal = image(material["pbrMetallicRoughness"]["baseColorTexture"]), image(material["normalTexture"])
    orm = image(material["occlusionTexture"])
    for got, file in ((albedo, "albedo"), (normal, "normal"), (orm, "orm")):
        want = np.fromfile(dump / f"{part}.map.{file}.bin", "u1").reshape(got.shape[0], got.shape[1], 4)
        difference = np.abs(got[..., :3].astype(int) - want[..., :3])
        check(np.quantile(difference, 0.999) <= 2, f"{part} {file} texels")
        if file == "albedo" and part == "leaf":
            check(got.shape[2] == 4, "leaf alpha")
            flipped = ((got[..., 3] / 255 >= 0.5) != (want[..., 3] / 255 >= 0.43)).mean()
            print(f"  leaf alpha: {flipped:.6%} of texels on the other side of the cutoff")
            check(flipped < 0.002, "leaf alpha scale")
        else:
            check(got.shape[2] == 3, f"{part} {file} must not carry alpha")
    if part == "leaf":
        check(material.get("alphaMode") == "MASK" and material.get("alphaCutoff") == 0.5, "leaf MASK 0.5")
    else:
        check("alphaMode" not in material, "bark OPAQUE")
check(doc["materials"][0]["name"] != doc["materials"][1]["name"], "material names")

meta = json.loads((folder / (stem + ".asset.json")).read_text("utf-8"))
check(meta["placementPivot"]["mode"] == "asset-origin" and meta["entry"] == stem + ".glb", "sidecar")
check(meta["fileSizeBytes"] == len(data), "sidecar size")
recipe = json.loads((folder / (stem + ".recipe.json")).read_text("utf-8"))["recipe"]
check(recipe == json.loads((dump / "recipe.json").read_text("utf-8")), "recipe")
check(Image.open(folder / (stem + ".jpg")).size == (320, 320), "preview")
print(f"{failures} FAILED" if failures else "ASSET PASSED")
sys.exit(1 if failures else 0)
