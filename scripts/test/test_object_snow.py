"""Offline contracts and numeric checks for nearby object snow."""

from __future__ import annotations

import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "RayTrophiStudio" / "source"
GRID = SRC / "src" / "Atmosphere" / "ObjectSnowGrid.h"
PACKET = SRC / "include" / "Atmosphere" / "ObjectSnow.h"
VERT = SRC / "shaders" / "snow_patch.vert"
DEVICE = SRC / "src" / "Backend" / "VulkanDeviceClouds.cpp"
FIELD = SRC / "src" / "Atmosphere" / "WeatherSurfaceField.cpp"
IMPACT = SRC / "shaders" / "WeatherSurfaceImpact.glsl"
NEAR = SRC / "shaders" / "near_precip.glsl"


def pack_height(height: float, base: float) -> int:
    return min(65535, max(0, int(round((height - base) * 2048.0 + 32768.0))))


def unpack_height(word: int, base: float) -> float:
    return (word - 32768.0) / 2048.0 + base


def test_height_round_trip() -> None:
    base = -1.25
    for height in (-9.0, -1.25, 0.0, 2.5, 8.0):
        decoded = unpack_height(pack_height(height, base), base)
        assert abs(decoded - height) <= 1.0 / 2048.0 + 1e-6


def test_patch_contracts() -> None:
    packet = PACKET.read_text(encoding="utf-8")
    grid = GRID.read_text(encoding="utf-8")
    vert = VERT.read_text(encoding="utf-8")
    device = DEVICE.read_text(encoding="utf-8")
    field = FIELD.read_text(encoding="utf-8")

    assert "static constexpr unsigned capacity = 4095" in packet
    assert "std::array<std::uint32_t, 32768> words" in packet
    assert "static_assert(sizeof(ObjectSnow) == 131072)" in packet
    assert "static constexpr int side = 161" in grid
    assert "static constexpr float pitch = 0.10f" in grid
    assert "terrain_id >= 0" in grid
    assert "num_triangles() > 100000" in grid
    assert "mesh->hasSkinWeights()" in grid
    assert "roof.covered" in grid
    assert "std::nth_element" in grid
    assert "RTPERF_FRAME_SCOPE(\"atmosphere.object_snow.build\")" in grid

    assert "int block = tracks + 2048" in vert
    assert "field.data[meta + 10] == 16304u" in vert
    assert "gl_InstanceIndex - 112 * 112" in vert
    assert "field.data[index + 4 + k]" in vert
    assert "atmosphereFrozenSurfaceShare" in vert
    assert "wind.xz" in vert

    # The object block is copied in safe vkCmdUpdateBuffer chunks.
    assert "start += 65536u" in device
    assert "bytes - start" in device
    assert "sizeof(atmosphere::surface::ObjectSnow)" in device
    assert "objectGrid.update(scene" in field
    assert 'operation == "atmosphere.field_object_snow"' in field
    assert 'config.at("enabled").is_boolean()' in field
    assert 'if (field.objectSnow && weather.type == WEATHER_SNOW' in field


def test_support_and_shared_edges() -> None:
    # Upward triangle at negative world coordinates with a sloping top.
    dx, dz = -5.7 - (-6.0), -3.6 - (-4.0)
    ux, uy, uz = 0, 0.2, 1
    vx, vy, vz = 1, 0.1, 0
    normal_y = uz * vx - ux * vz
    s = (vx * dz - vz * dx) / normal_y
    t = (uz * dx - ux * dz) / normal_y
    assert normal_y > 0 and min(s, t, 1 - s - t) >= 0
    assert math.isclose(1 + s * uy + t * vy, 1.11)
    for i in (1, 79, 158):
        for j in (1, 79, 158):
            corners = [j * 161 + i + (k & 1) * 161 + (k >> 1) for k in range(4)]
            assert min(corners) - 161 >= 0 and max(corners) + 161 < 161 * 161
            assert corners[2:] == [j * 161 + i + 1, (j + 1) * 161 + i + 1]
    assert 384 + 65216 + 131072 == 196672  # lamp offset, 16-byte aligned


def test_object_packet_budget_and_chunking() -> None:
    words = 32768
    assert words * 4 == 131072
    # A full packet needs two writes, each at most 64 KiB.
    payload = 4 + 8 * 4095
    assert payload * 4 == 131056
    chunks = [min(65536, payload * 4 - start) for start in range(0, payload * 4, 65536)]
    assert chunks == [65536, 65520]
    assert sum(chunks) == payload * 4


def test_object_grid_sampling_shape() -> None:
    side = 161
    pitch = 0.10
    left, top = 10.0, -6.0
    # World-snapped cell centers are stable when the camera remains in a tile.
    p0 = (left + 17 * pitch, top + 42 * pitch)
    p1 = (left + 17 * pitch + 0.89, top + 42 * pitch + 0.89)
    assert round((p0[0] - left) / pitch) == 17
    assert round((p0[1] - top) / pitch) == 42
    assert round((p1[0] - left) / pitch) == 26
    assert round((p1[1] - top) / pitch) == 51
    assert left + (side - 1) * pitch == 26.0
    assert top + (side - 1) * pitch == 10.0


def test_closed_rims() -> None:
    # Every nonempty 3x3 arrangement including holes and diagonal contacts.
    for bits in range(1, 512):
        tiles = {(i % 3, i // 3) for i in range(9) if bits & (1 << i)}
        coverage = {}
        for x, z in tiles:
            for k in range(4):
                p = x + (k >> 1), z + (k & 1)
                coverage[p] = coverage.get(p, 0) | (1 << k)
        for x, z in tiles:
            corners = [coverage[x + (k >> 1), z + (k & 1)] for k in range(4)]
            outline = [(x-1, z), (x+1, z), (x, z-1), (x, z+1)]
            for edge, neighbour in enumerate(outline):
                first = (0, 2, 0, 1)[edge]
                mask = (4, 1, 2, 1)[edge]
                assert bool(corners[first] & mask) == (neighbour in tiles)
            has_rim = (corners[0] & 6) != 6 or not corners[2] & 1 or not corners[1] & 1
            assert has_rim == any(p not in tiles for p in outline)
    assert 4 + 4095 * 8 < 32768 - 1
    assert "std::partition" in GRID.read_text(encoding="utf-8")
    assert "contactMask(code[first])" in VERT.read_text(encoding="utf-8")


def test_projected_powder() -> None:
    grid = GRID.read_text(encoding="utf-8")
    vert = VERT.read_text(encoding="utf-8")
    frag = (SRC / "shaders/material_preview_frag.frag").read_text(encoding="utf-8")
    assert "0xffff0000u" in grid and "material == 65535u" in vert
    assert "get_uvs()" not in grid and "preparePowder(mat)" in frag
    assert "pitch * 0.25f" in grid and "count >= 2" in grid
    assert "return neighbours >= 2" in grid
    assert "occupied >= 16" in grid
    assert "projectWind" in grid and "groundDrift" in FIELD.read_text(encoding="utf-8")
    # A 3 cm straight rail should be detected at any subcell offset, including
    # when it straddles two tiles. The previous four-corner rule misses it.
    for offset_mm in range(100):
        bins = [0, 0]
        for i in range(8):
            if offset_mm <= 12.5 + 25 * i < offset_mm + 30:
                bins[i // 4] += 4
        assert max(bins) >= 2
    for value in range(-127, 128):
        packed = sum((128 + value) << shift for shift in (0, 8, 16, 24))
        for shift in (0, 8, 16, 24):
            assert ((packed >> shift) & 255) - 128 == value
    # Downwind relief fades over 90 cm and cannot invert a footprint.
    for speed in (0, 4, 16, 40):
        weights = [(10 - k) * 0.022 * min(speed / 16, 1) for k in range(1, 10)]
        assert 0 <= weights[-1] <= weights[0] < 0.2
        assert -0.8 + weights[0] * 0.2 < 0
    # The reduced warm-weather cover never becomes negative on steep slopes.
    assert 1 - 1.35 * (2 * 0.195 + 0.34 * 0.7) > 0
    assert "phase += 1.35 * strength * projection" in vert


def test_rain_visibility_contracts() -> None:
    impact = IMPACT.read_text(encoding="utf-8")
    field = (SRC / "shaders" / "WeatherSurfaceField.glsl").read_text(encoding="utf-8")
    near = NEAR.read_text(encoding="utf-8")
    assert "floor(xz * 2.5)" in impact
    assert "0.85 + 1.25" in impact
    assert "age < 0.46" in impact
    assert "front = radius - (0.008 + age * 0.33)" in field
    assert "smoothstep(0.24, 0.46, age)" in field
    assert "age >= 0.18" in near
    assert "for (int k = 0; k < 3; ++k)" in near
    assert "launch = 0.61 + 0.23" in near
    assert "max(0.00165, 0.92 * angle * along)" in near
    assert "cloudParams.nearState.state[0].x" in near
    assert "wind *= 1.0 + 0.32 * storm" in near


if __name__ == "__main__":
    test_height_round_trip()
    test_patch_contracts()
    test_support_and_shared_edges()
    test_closed_rims()
    test_object_packet_budget_and_chunking()
    test_object_grid_sampling_shape()
    test_projected_powder()
    test_rain_visibility_contracts()
    print("PASS offline object snow and rain impact contracts")
