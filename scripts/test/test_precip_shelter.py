"""Offline check for the RoadValley overhead precipitation shelter map.

The test mirrors weather_shelter.glsl's world XZ UV lookup and packed RGB
height test. It never launches Studio or Player and does not mutate the scene.
"""

from __future__ import annotations

import io
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / "RayTrophiStudio" / "assets" / "scenes" / "son_sinyal"
RTP = SCENE / "Son_Sinyal_Highlands_RoadValley.rtp"
SHARED = SCENE / "Son_Sinyal_Highlands_RoadValley.rtp.shared"
BINARY = SCENE / "Son_Sinyal_Highlands_RoadValley.rtp.bin"


def load_shelter():
    shared = json.loads(SHARED.read_bytes())
    materials = shared["materials"]["materials"]
    material = materials[205]
    assert material["name"] == "Weather / Overhead heights"
    assert material["roughnessProperty"]["texture"].endswith("ops_shelter_roughness.png")
    texture = next(
        item for item in shared["textures"]
        if item["original_name"].endswith("ops_shelter_roughness.png")
    )
    with BINARY.open("rb") as stream:
        stream.seek(texture["offset"])
        payload = stream.read(texture["size"])
    try:
        from PIL import Image
    except ImportError as error:
        raise SystemExit("Pillow is required for the shelter texture check") from error
    image = Image.open(io.BytesIO(payload)).convert("RGB")
    transform = material["uvTransform"]
    return image, tuple(transform["scale"]), tuple(transform["offset"])


def sheltered(image, scale, offset, x, y, z):
    # Exact equivalent of weather_shelter.glsl, including nearest texel and
    # the blue marker that distinguishes an occupied height sample.
    u = x * scale[0] + offset[0]
    v = z * scale[1] + offset[1]
    if not (0.0 <= u < 1.0 and 0.0 <= v < 1.0):
        return False
    width, height = image.size
    px = image.getpixel((min(width - 1, int(u * width)), min(height - 1, int(v * height))))
    code = px[0] + 256 * px[1]
    roof_height = code / 128.0 - 128.0
    return px[2] == 73 and code != 0 and y + 0.065 < roof_height


def packed_height(pixel):
    return pixel[0] + 256 * pixel[1] if pixel[2] == 73 else 0


def check_packing():
    for even, odd in [((0, 66, 73), (15, 200, 73)), ((1, 2, 0), (0, 0, 73))]:
        word = packed_height(even) | (packed_height(odd) << 16)
        for index, pixel in enumerate((even, odd)):
            assert ((word >> ((index & 1) * 16)) & 65535) == packed_height(pixel)
    assert packed_height((1, 2, 0)) == 0
    source = ROOT / "RayTrophiStudio/source"
    backend = (source / "src/Backend/VulkanDeviceClouds.cpp").read_text(encoding="utf-8")
    assert "VkDescriptorBufferInfo params{m_cloudRtParamsBuffer.buffer, 0, kCloudDrawBytes}" in backend
    assert "VkDescriptorBufferInfo bi{m_cloudRtParamsBuffer.buffer, 0, kCloudDrawBytes}" in backend
    shader = (source / "shaders/near_precip.glsl").read_text(encoding="utf-8")
    assert "nearUnderRoof(o + d * s)" in shader and "nearUnderRoof(o + d * zm)" in shader


def main() -> None:
    check_packing()
    if not SHARED.exists() or not BINARY.exists():
        print("PASS packing and shader contract; skipped local RoadValley map")
        return
    image, scale, offset = load_shelter()
    assert image.size == (512, 512)
    # The indoor and outdoor samples are from the same live Player session.
    assert sheltered(image, scale, offset, 17.453308, 1.650000, 3.366900)
    assert not sheltered(image, scale, offset, 17.453308, 4.200000, 3.366900)
    assert not sheltered(image, scale, offset, 20.970417, 1.429919, 17.942623)
    assert not sheltered(image, scale, offset, 30.0, 1.0, 30.0)
    assert not sheltered(image, scale, offset, 65.0, 1.0, 30.0)
    print("PASS RoadValley precipitation shelter map")


if __name__ == "__main__":
    main()
