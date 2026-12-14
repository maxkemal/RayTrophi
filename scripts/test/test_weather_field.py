"""Offline contract checks and an opt-in read-only Player surface-field probe.

The live mode never changes weather, captures, or camera state. It only asks an
already running Player for atmosphere status and, when an active field exists,
samples its centre and reads the packed capture metadata.
"""

from __future__ import annotations

import argparse
import math
import struct
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "RayTrophiStudio" / "source"
FIELD_H = SOURCE / "include" / "Atmosphere" / "WeatherSurfaceField.h"
FIELD_CPP = SOURCE / "src" / "Atmosphere" / "WeatherSurfaceField.cpp"
FIELD_GLSL = SOURCE / "shaders" / "WeatherSurfaceField.glsl"


def pack_cell(film: float, water_mm: float, snow: float, dust: float) -> int:
    def byte(value: float) -> int:
        return int(max(0.0, min(1.0, value)) * 255.0 + 0.5)

    return (byte(film) | (byte(water_mm / 12.0) << 8) |
            (byte(snow) << 16) | (byte(dust) << 24))


def unpack_cell(word: int) -> tuple[float, float, float, float]:
    return (word & 255) / 255.0, ((word >> 8) & 255) * 12.0 / 255.0, \
        ((word >> 16) & 255) / 255.0, ((word >> 24) & 255) / 255.0


def test_packet_layout() -> None:
    header_words = 4
    cells = 64 * 64 + 40 * 40 + 32 * 32
    assert cells == 6720
    assert 4 + cells * 2 == 13444
    assert (4 + cells * 2) * 4 < 65536
    source = FIELD_H.read_text(encoding="utf-8")
    assert "patch = 4 + cells * 2" in source
    assert "tracks = patch + 12" in source
    assert "trail = tracks + 64 * 64 / 2" in source
    assert "trail + 512 + 96 * 3" in source
    assert (13444 + 12 + 2048 + 512 + 96 * 3) * 4 == 65216 < 65536
    assert "static_assert(sizeof(Packet) < 65536" in source
    cpp = FIELD_CPP.read_text(encoding="utf-8")
    assert "data[i++] = pack(cell)" in cpp
    assert "data[i++] = bits(cell.covered ? 1.0e20f : cell.ground)" in cpp
    # Packed RGBA8 is reversible to the documented precision and uses no bytes
    # outside the 32-bit word.
    for values in ((0, 0, 0, 0), (1, 12, 1, 1), (0.37, 2.4, 0.61, 0.08)):
        word = pack_cell(*values)
        assert 0 <= word <= 0xFFFFFFFF
        got = unpack_cell(word)
        assert all(abs(a - b) <= (12 / 255 if i == 1 else 1 / 255)
                   for i, (a, b) in enumerate(zip(values, got)))


def test_conservative_flow() -> None:
    # Mirror the two-pass transfer bound in Grid::advance. A downhill transfer
    # can never spend more than the source water, and the total remains stable.
    water = [3.0, 0.0, 0.0]
    ground = [2.0, 1.0, 0.0]
    dt = 0.1
    flux = [0.0, 0.0, 0.0]
    for i in range(2):
        drop = (ground[i] - ground[i + 1]) * 1000.0 + water[i] - water[i + 1]
        if drop > 0:
            amount = min(water[i] * 0.24, drop * dt * 0.24)
            flux[i] -= amount
            flux[i + 1] += amount
    updated = [max(0.0, min(12.0, w + f)) for w, f in zip(water, flux)]
    assert all(value >= 0.0 for value in updated)
    assert math.isclose(sum(updated), sum(water), rel_tol=0, abs_tol=1e-6)
    assert updated[1] > 0.0

    # The shader and host use the same 64/40/32 bases and 0.10/0.50/2.0 m
    # spacing. This catches a silent packet/index mismatch before a build.
    shader = FIELD_GLSL.read_text(encoding="utf-8")
    for token in ("fieldLevel(pos, center, 64, 0, 0.10",
                  "fieldLevel(pos, center, 40, 4096, 0.50",
                  "fieldLevel(pos, center, 32, 5696, 2.0",
                  "unpackUnorm4x8(FIELD_WORD(index))"):
        assert token in shader, token


def test_glaze() -> None:
    shader = FIELD_GLSL.read_text(encoding="utf-8")
    # Rain impact/ripple and downhill streaks are analytic and cheap. Keep this
    # contract tied to the implementation so a future refactor does not remove
    # the visible response while retaining only the wetness scalar.
    for token in ("void rainImpact", "void rainFilm", "FIELD_TIME",
                  "roughness = mix(roughness, 0.046, pool)",
                  "surfaceFlowScale"):
        assert token in shader, token
    cpp = FIELD_CPP.read_text(encoding="utf-8")
    assert "c.water = std::clamp(c.water + flux[i]" in cpp
    assert "c.film = (std::max)(c.film, (std::min)(1.f, c.water))" in cpp
    near = (SOURCE / "shaders/near_precip.glsl").read_text(encoding="utf-8")
    assert "0.72 * f.radius / speed" in near and "float sparkle" in near
    assert "nearSplash" in near and "4.905 * age" in near
    for wind in (0, 4, 15, 60):
        speed = math.hypot(wind, 0.78)
        radius = 0.0025
        assert speed * min(0.026, 0.72 * radius / speed) <= radius
    for launch_speed in (0.61, 0.50, 0.39, 0.84, 0.73, 0.62):
        flight_time = 2 * launch_speed / 9.81
        assert flight_time < 0.18
        assert launch_speed**2 / (2 * 9.81) < 0.037
        assert math.isclose(launch_speed * flight_time - 4.905 * flight_time**2,
                            0, abs_tol=1e-8)
    assert 0.008 + 0.46 * 0.33 < 0.40 * 0.43
    assert 0.18 < 0.46 < 1 / (0.85 + 1.25)


def live_probe() -> None:
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from rt_ipc import PLAYER_PIPE_NAME, RtIpc

    ipc = RtIpc(PLAYER_PIPE_NAME)
    try:
        status = ipc.call("player.operator", operation="atmosphere.status", config={})
        assert isinstance(status, dict)
        print("status", {key: status.get(key) for key in
                          ("surface", "amount", "observer_xz", "ground_temperature_c")})
        assert status.get("observer_xz") and status.get("surface_field", {}).get("active"), \
            "Use the updated Player with surface weather active and simulation running"
        x, z = status["observer_xz"]
        sample = ipc.call("player.operator", operation="atmosphere.field_sample",
                          config={"x": x, "z": z})
        capture = ipc.call("player.operator", operation="atmosphere.field_capture",
                           config={})
        assert isinstance(sample, dict) and isinstance(capture, dict)
        assert capture.get("version") == 1
        assert len(capture.get("cells", [])) == 6720
        if status.get("surface") == "snow":
            assert len(capture["tracks"]) == 4096
            assert all(0 <= t <= 65535 for t in capture["tracks"])
            assert 0 <= sample["snow_depth_m"] <= 0.097
            assert "snow_patch_ready" in status["surface_field"]
        print("sample", {key: sample.get(key) for key in
                          ("wetness", "water_mm", "snow", "dust", "covered")})
        print("PASS read-only weather field sample/capture")
    finally:
        ipc.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true",
                        help="query an already running Player without mutations")
    args = parser.parse_args()
    test_packet_layout()
    test_conservative_flow()
    test_glaze()
    print("PASS offline weather surface field contracts")
    if args.live:
        live_probe()


if __name__ == "__main__":
    main()
