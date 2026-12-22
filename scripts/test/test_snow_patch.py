"""Offline contracts and small numeric checks for the near snow patch."""

from __future__ import annotations

import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "RayTrophiStudio" / "source"
TRACKS = SRC / "src" / "Atmosphere" / "SnowTracks.h"
VERT = SRC / "shaders" / "snow_patch.vert"
PATCH = SRC / "src" / "Backend" / "SnowPatch.h"
FIELD = SRC / "include" / "Atmosphere" / "WeatherSurfaceField.h"


def stamp(relief: list[float], x: float, z: float, fx: float, fz: float) -> None:
    """Mirror SnowTracks::stamp for deterministic shape checks."""
    for k in range(4):
        u = x + (0.025 if k & 1 else -0.025)
        v = z + (0.025 if k & 2 else -0.025)
        along = u * fx + v * fz
        across = u * fz - v * fx
        toe = (along - 0.060) / 0.104
        heel = (along + 0.091) / 0.065
        side = across / 0.071
        radius = min(toe * toe + side * side,
                     heel * heel + 1.35 * side * side)
        if radius < 1.0:
            relief[k] = min(relief[k], -0.8 * min(max((1.0 - radius) * 2.4, 0), 1))
        elif radius < 2.65 and relief[k] >= 0:
            lip = 0.2 * (1 - abs(radius - 1.825) / 0.825)
            relief[k] = max(relief[k], lip)


def test_track_shape_and_refill() -> None:
    relief = [0.0] * 4
    stamp(relief, 0.0, 0.0, 1.0, 0.0)
    assert any(value < -0.1 for value in relief), relief
    assert all(-0.8 <= value <= 0.2 for value in relief)

    before = relief[:]
    amount = 0.15
    for index, value in enumerate(relief):
        relief[index] -= min(max(value, -amount), amount)
    assert all(abs(after) <= abs(old) for old, after in zip(before, relief))
    for x, z, sign in ((0.060, 0, -1), (-0.091, 0, -1), (0.060, 0.095, 1),
                       (0.4, 0, 0)):
        values = [0.0] * 4
        stamp(values, x - 0.025, z - 0.025, 1.0, 0.0)
        assert values[3] * sign > 0 if sign else values[3] == 0


def test_nibble_round_trip_and_indexing() -> None:
    values = [-0.8, -0.2, 0.0, 0.2]
    word = 0
    for index, value in enumerate(values):
        quantized = min(max(12 + value * 15, 0), 15)
        word |= int(quantized + 0.5) << (4 * index)
    decoded = [(float((word >> (4 * index)) & 15) - 12) / 15 for index in range(4)]
    assert all(abs(a - b) <= 1 / 15 + 1e-6 for a, b in zip(values, decoded))

    # CPU scroll and shader indexing must preserve the same world sample.
    for left in (-97, -32, 0, 61):
        for p in range(8, 121):
            x = left * 0.1 + (p + 0.5) * 0.05
            assert math.floor(x / 0.1) == left + p // 2
            assert math.floor(x / 0.05) % 2 == p % 2
            assert 0 <= (p - 1) // 2 <= 61
    for p in range(7, 122):
        for q in range(7, 122):
            cell = (q // 2) * 64 + p // 2
            shift = (cell % 2) * 16 + (q % 2) * 8 + (p % 2) * 4
            assert 0 <= cell // 2 < 2048 and 0 <= shift <= 28


def test_patch_contracts() -> None:
    tracks = TRACKS.read_text(encoding="utf-8")
    vert = VERT.read_text(encoding="utf-8")
    patch = PATCH.read_text(encoding="utf-8")
    field = FIELD.read_text(encoding="utf-8")

    assert "struct SnowTracks" in tracks
    assert "void stamp" in tracks and "void fill" in tracks
    assert "std::uint16_t encode" in tracks
    assert "layout(std430, set = 0, binding = 27)" in vert
    assert "layout(std140, set = 0, binding = 28)" in vert
    assert "gl_InstanceIndex % 112" in vert
    assert "2.70 * 2.70" in vert
    assert "depth * (1.0 + sole(p))" in vert
    assert "vkCmdDraw(cmd, 4, 112 * 112" in patch
    assert "VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP" in patch
    assert "static constexpr unsigned patch = 4 + cells * 2" in field
    assert "static constexpr unsigned tracks = patch + 12" in field


def test_trail() -> None:
    cpp = (SRC / "src/Atmosphere/WeatherSurfaceField.cpp").read_text(encoding="utf-8")
    frag = (SRC / "shaders/SnowPowder.glsl").read_text(encoding="utf-8")
    assert "trackFillScale = 2400.f" in cpp and "applyContact(grid, mark, false)" in cpp
    assert 'restoredTrail.restore(config.at("trail"))' in cpp
    assert 39 < 0.8 * 2400 / 48.6 < 40
    assert "16016 + id * 3" in frag and "dist2 >= 64.0" in frag
    # Interleaved bins retain their two most recent IDs independently.
    words = [0] * 512
    for index in (1, 25, 96):
        for x, z in ((0, 0), (31, 31), (30, 31)):
            addr, shift = z * 16 + x // 2, (x & 1) * 16
            pair = ((words[addr] >> shift & 255) << 8) | index
            words[addr] = (words[addr] & ~(65535 << shift)) | (pair << shift)
    assert words[0] == 0x1960 and words[511] == 0x19601960
    assert 16016 + 95 * 3 + 2 == 16303


def test_snow_material_interface() -> None:
    import re

    vertex = VERT.read_text(encoding="utf-8")
    fragment = (VERT.parent / "material_preview_frag.frag").read_text(encoding="utf-8")
    # Exclude the alternate sphere input layout, which has its own vertex stage.
    common = fragment[fragment.index("layout(location = 0) in vec3 vWorldNormal;"):]
    pattern = r"layout\(location\s*=\s*(\d+)\)\s+(flat\s+)?{}\s+(\w+)\s+(\w+);"
    inputs = set(re.findall(pattern.format("in"), common))
    outputs = set(re.findall(pattern.format("out"), vertex))
    assert inputs and not inputs - outputs, inputs - outputs
    main = vertex.split("void main()", 1)[1]
    assert "vPlantTint = vec3(1.0);" in main.split("return;", 1)[0]


def test_patch_budget() -> None:
    cells = 64 * 64
    metadata = 12
    track_words = cells // 2
    packet_words = 4 + (64 * 64 + 40 * 40 + 32 * 32) * 2
    assert packet_words + metadata + track_words == 15504
    assert (packet_words + metadata + track_words + 800) * 4 == 65216 < 65536
    # 112² instances, each four vertices and two triangles in the strip.
    assert 112 * 112 * 4 == 50176


if __name__ == "__main__":
    test_snow_material_interface()
    test_trail()
    test_track_shape_and_refill()
    test_nibble_round_trip_and_indexing()
    test_patch_contracts()
    test_patch_budget()
    print("PASS offline near snow patch contracts")
