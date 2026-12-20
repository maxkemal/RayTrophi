"""Offline GTAO snapshot contracts. Run with python -B scripts/test/check_raster_gtao.py."""
from pathlib import Path
import struct

root = Path(__file__).resolve().parents[2] / "RayTrophiStudio/source"
cpp = (root / "src/Viewport/MaterialPreviewRtShadow.cpp").read_text(encoding="utf8")
vs = (root / "src/Backend/VulkanViewportBackend.cpp").read_text(encoding="utf8")
frag = (root / "shaders/material_preview_frag.frag").read_text(encoding="utf8")
shadow = (root / "shaders/material_preview_rt_shadow.glsl").read_text(encoding="utf8")
assert "0x414f4431u" in cpp and "0x414f4431u" in frag
assert "rtShadowMeta.x != 0x52545349u" in shadow
assert "rtShadowPixels[index >> 1][index & 1]" in frag
assert "rtShadowPixels[index].y" in frag
assert "ambient *= previewGtao(N, V)" in frag
assert "VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT" in vs
assert "copy.bufferOffset = kRtShadowHeaderBytes" in cpp
assert "kRtShadowHeaderBytes = 32u" in cpp
assert "return s.rasterAo;" in cpp
assert cpp.index("s.rasterAo = false;") < cpp.index("s.rasterAo = s.mask.size >= bytes;")
for width, height in [(1, 1), (3, 3), (1920, 1080), (1919, 1079)]:
    count = width * height
    data = bytearray(32 + 8 * ((count + 1) // 2))
    for index in {0, width - 1, count // 2, count - 1}:
        struct.pack_into("<I", data, 32 + index * 4, index + 1)
        pair = struct.unpack_from("<II", data, 32 + (index >> 1) * 8)
        assert pair[index & 1] == index + 1
print("PASS raster GTAO header, odd/even D32 addressing and shadow isolation")
