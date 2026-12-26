"""Run externally against an OPEN disposable RTP copy under docs/dev/.captures/.
python scripts/test/rt_asset_content_refresh.py --scratch <copy.rtp> --assets <Studio asset root>
Overwrites the scratch project. The temporary GLB is unique and removed on exit.
Without arguments only check the fixture and its two same-size PNG revisions.
"""
import argparse
import io
import json
import math
import os
from pathlib import Path
import struct
import uuid

from PIL import Image


def fixture(red):
    buf = io.BytesIO()
    Image.new("RGBA", (8, 8), (red, 35, 255-red, 245)).save(buf, "PNG", compress_level=0)
    png = buf.getvalue()
    data = struct.pack("<15f", 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1) + png
    doc = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}], "meshes": [{"primitives": [
            {"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "material": 0}]}],
        "buffers": [{"byteLength": len(data)}],
        "bufferViews": [{"buffer": 0, "byteOffset": start, "byteLength": size}
                        for start, size in [(0, 36), (36, 24), (60, len(png))]],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                       "min": [0, 0, 0], "max": [1, 1, 0]},
                      {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2"}],
        "images": [{"name": "same", "bufferView": 2, "mimeType": "image/png"}],
        "textures": [{"source": 0}],
        "materials": [{"name": "same", "alphaMode": "MASK",
                       "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
    }
    meta = json.dumps(doc).encode()
    meta += b" " * (-len(meta) % 4)
    data += bytes(-len(data) % 4)
    return (struct.pack("<4sIII4s", b"glTF", 2, 28+len(meta)+len(data), len(meta), b"JSON")
            + meta + struct.pack("<I4s", len(data), b"BIN\0") + data)


def saved_pixel(project, name):
    shared = Path(str(project)+".shared")
    manifest = json.loads((shared if shared.exists() else project).read_text("utf-8-sig"))
    row = next(x for x in manifest["textures"] if x["original_name"] == name)
    if row["mode"] == "embed":
        with Path(str(project)+".bin").open("rb") as stream:
            stream.seek(row["offset"])
            raw = stream.read(row["size"])
    else:
        raw = (project.parent / row["path"]).read_bytes()
    with Image.open(io.BytesIO(raw)) as image:
        return image.convert("RGB").getpixel((0, 0))


def exercise(project, assets):
    from rt_ipc import RtIpc
    root = Path(__file__).resolve().parents[2]
    project = project.resolve(strict=True)
    if project.suffix.lower() != ".rtp" or not project.is_relative_to(
            (root / "docs/dev/.captures").resolve()):
        raise ValueError("Use a disposable project copy in docs/dev/.captures")
    ipc = RtIpc()
    call = ipc.call
    if Path(call("project.path")).resolve() != project:
        raise ValueError("Open the specified scratch copy first")
    group = "c17_" + uuid.uuid4().hex[:12]
    path = assets / (group + ".glb")
    material = "foliage_" + group + "_glb_same"
    param = dict(material_name=material, param="roughness")

    def binding():
        slots = {x["slot"]: x["texture"] for x in
                 call("material.textures", material_name=material)}
        assert slots["base_color"] == slots["opacity"]
        return slots["base_color"]

    def add():
        call("scatter.add_library_source", group=group, relative_path=path.name)
        return binding()

    with path.open("xb") as f:
        f.write(fixture(225))
    try:
        call("scatter.create_group", name=group)
        original = add()
        call("material.set_param", **param, value=.73)
        call("project.save", path=str(project))
        assert saved_pixel(project, original)[0] > 180
        stamp = path.stat().st_mtime_ns
        path.write_bytes(fixture(25))
        os.utime(path, ns=(stamp, stamp))
        assert path.stat().st_mtime_ns == stamp
        current = add()
        assert current != original and "_rtimg_" in current
        assert math.isclose(call("material.get_param", **param), .73, abs_tol=.001)
        # Force re-import with unchanged pixels, then check the saved bytes.
        os.utime(path, ns=(stamp, stamp+4_000_000_000))
        assert add() == current
        call("project.save", path=str(project))
        assert saved_pixel(project, current)[2] > 180
        call("project.open", path=str(project))
        assert current in binding() or Path(current).stem in binding()
        assert math.isclose(call("material.get_param", **param), .73, abs_tol=.001)
        print("PASS same-name GLB, alpha, scalar, scatter and RTP")
    finally:
        path.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--assets", type=Path)
    args = parser.parse_args()
    a, b = fixture(225), fixture(25)
    assert a != b and len(a) == len(b) == struct.unpack_from("<I", a, 8)[0]
    for payload, red in [(a, 225), (b, 25)]:
        start = 28 + struct.unpack_from("<I", payload, 12)[0] + 60
        assert Image.open(io.BytesIO(payload[start:])).getpixel((0, 0))[0] == red
    if args.scratch and args.assets:
        exercise(args.scratch, args.assets)
    elif args.scratch or args.assets:
        parser.error("Provide both --scratch and --assets")
    else:
        print("PASS offline GLB fixtures only")
