"""Add a one-texel PNG to a temporary rig. No model or texture is downloaded."""
import base64
import json
import struct
import sys
import zlib
from pathlib import Path


def chunk(tag, data):
    return (struct.pack(">I", len(data)) + tag + data +
            struct.pack(">I", zlib.crc32(tag + data)))


root = Path(sys.argv[1])
png = (b"\x89PNG\r\n\x1a\n" +
       chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)) +
       chunk(b"IDAT", zlib.compress(bytes([0, 128, 255, 0]))) + chunk(b"IEND", b""))
data = json.loads((root / "quadruped.gltf").read_text(encoding="utf-8"))
# The stock box rig has collinear UVs on each box. Give the normal map a basis.
buf = data["buffers"][0]
prefix, payload = buf["uri"].split(",", 1)
blob = bytearray(base64.b64decode(payload))
attrs = data["meshes"][0]["primitives"][0]["attributes"]
uv = data["accessors"][attrs["TEXCOORD_0"]]
offset = data["bufferViews"][uv["bufferView"]]["byteOffset"]
for i in range(uv["count"]):
    struct.pack_into("<ff", blob, offset + i * 8, float(i % 2), float(i // 4 % 2))
buf["uri"] = prefix + "," + base64.b64encode(blob).decode()
data["textures"] = [{"source": 0}]
data["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0}
maps = png[:33] + chunk(b"IDAT", zlib.compress(bytes([0, 220, 128, 230]))) + chunk(b"IEND", b"")
data["textures"].append({"source": 1})
data["materials"][0]["normalTexture"] = {"index": 1}
data["materials"][0]["pbrMetallicRoughness"]["metallicRoughnessTexture"] = {"index": 1}
# A black/white sRGB pair must downsample to 188, not 128.
pair = (png[:8] + chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 1, 8, 2, 0, 0, 0)) +
        chunk(b"IDAT", zlib.compress(bytes([0, 0, 0, 0, 255, 255, 255]))) + chunk(b"IEND", b""))
for name, uri in [("embedded", "data:image/png;base64," + base64.b64encode(png).decode()),
                  ("srgb", "data:image/png;base64," + base64.b64encode(pair).decode()),
                  ("badimage", "data:image/png;base64,AA==")]:
    data["images"] = [{"uri": uri}, {"uri": "data:image/png;base64," + base64.b64encode(maps).decode()}]
    (root / (name + ".gltf")).write_text(json.dumps(data), encoding="utf-8")
