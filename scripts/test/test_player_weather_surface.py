"""Offline contract and opt-in live probe for Player lens weather and snow.

The live mode connects to an already running Player through the external IPC
client.  It never launches the game and restores the camera and atmosphere
state before returning.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "RayTrophiStudio" / "source"


def check_contract() -> None:
    lens = (SOURCE / "src" / "Backend" / "VulkanLensWeather.cpp").read_text(encoding="utf-8")
    policy = (SOURCE / "src" / "Api" / "RtPlayerIpcPolicy.h").read_text(encoding="utf-8")
    manifest = (ROOT / "scripts" / "player_shader_manifest.json").read_text(encoding="utf-8")
    surface = (SOURCE / "shaders" / "weather_surface.glsl").read_text(encoding="utf-8")

    # Player must be able to load the pipelines after a camera is enabled.
    assert "loadLensWeatherPipelines(r.shaderDirectory)" in lens
    assert "lensUnderRoof" in lens and "push.up[3] = 2.0f" in lens
    ui = (SOURCE / "src/UI/PlayerAtmosphereUI.cpp").read_text(encoding="utf-8")
    core = (SOURCE / "src/Core/PlayerAtmosphere.cpp").read_text(encoding="utf-8")
    for method in ("lens_set", "lens_clear", "lens_undo"):
        assert "atmosphere." + method in ui and "atmosphere." + method in core
    snow = surface.split("float weatherSnowCover(", 1)[1].split("\n}", 1)[0]
    assert "state.z" not in snow and "state.w" not in snow
    assert "weatherSurfaceFrozenShare" in snow and "weatherSurfaceGeometricSupport" in snow
    # Flat, fully frozen, zero extra settling. Test the documented exposure range.
    for exposure in (0.0, 0.45, 1.0):
        values = []
        for i in range(101):
            amount = i / 100
            depth = amount * (0.78 + 0.22 * exposure)
            t = min(1, (depth + 0.20 * amount * exposure) / 0.76)
            values.append(0.2 * depth + 0.8 * t * t * (3 - 2 * t))
        assert values == sorted(values) and values[0] == 0 and values[-1] >= 0.95
    assert "lens_water_sim.spv" in manifest and "lens_water_draw.spv" in manifest
    for method in ("camera.get_lens_weather", "camera.set_lens_weather",
                   "camera.reset_lens_weather", "camera.sample_lens_weather"):
        assert method in policy, method
    # Both the direct accumulation and shelter/settling paths must remain
    # visible to the surface shader.  This catches accidental regressions to
    # the old flat colour-only snow treatment.
    for symbol in ("weatherSurfaceAccumulation", "weatherSurfaceSettling",
                   "weatherSurfaceHeight", "weatherSurfaceFrozenShare"):
        assert symbol in surface, symbol
    print("PASS offline Player lens/snow contracts")


def live_check() -> None:
    from rt_ipc import PLAYER_PIPE_NAME, RtIpc

    ipc = RtIpc(PLAYER_PIPE_NAME)
    def operator(name, **config):
        return ipc.call("player.operator", operation="atmosphere." + name, config=config)

    def wait_for(read, ready):
        deadline = time.monotonic() + 8
        while True:
            result = read()
            if ready(result):
                return result
            if time.monotonic() >= deadline:
                raise AssertionError(result)
            time.sleep(0.1)

    try:
        original = ipc.call("camera.get_lens_weather")
        assert not operator("status")["lens_orthographic"], "Use a perspective camera"
        try:
            ipc.call("camera.set_lens_weather", patch={"enabled": False})
            status = operator("lens_set", enabled=True, diameter_mm=64, hood_deg=10)
            assert status["lens_weather"] == ipc.call("camera.get_lens_weather")
            assert status["can_undo_lens"]
            wait_for(lambda: ipc.call("camera.sample_lens_weather", backend="viewport"),
                     lambda s: s["pipelines_ready"] and s["initialized"]
                     and s["state_matches_camera"])
            operator("lens_clear")
            assert not operator("lens_undo")["lens_weather"]["enabled"]
            print("PASS live lens activation, camera sync, clear and undo")
        finally:
            ipc.call("camera.set_lens_weather", patch=original)
            assert ipc.call("camera.get_lens_weather") == original

        for automatic in (False, True):
            operator("apply", temperature_c=-8.0, form="snow", rain_mm_h=12.0,
                     coverage=0.8, surface="snow", amount=0.25, auto_surface=automatic)
            try:
                status = wait_for(lambda: operator("status"),
                                  lambda s: not automatic or s["amount"] > 0.25)
                assert status["surface"] == "snow" and status["auto_surface"] == automatic
                if not automatic:
                    assert status["amount"] == 0.25
            finally:
                operator("undo")
        print("PASS live manual and automatic snow")
    finally:
        ipc.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true",
                        help="probe an already running Player; never launches one")
    args = parser.parse_args()
    check_contract()
    if args.live:
        live_check()


if __name__ == "__main__":
    main()
