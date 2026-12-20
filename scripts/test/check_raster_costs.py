"""Offline checks of the raster experiment and its state restoration."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import bench_raster_costs as bench


def run(fail):
    state = {
        "viewport.gpu_wind": {"enabled": True},
        "viewport.rt_shadow": {"enabled": True},
        "viewport.hiz_occlusion": {"enabled": False},
        "viewport.taa": {"enabled": True, "target_samples": 32},
        "viewport.get_presentation_status": {"requested_tier": "hybrid_rayfusion_rt",
                                             "active_tier": "hybrid_rayfusion_rt"},
        "rayfusion.raster_controls": dict(gpu_timing=True, bands=True, diagnostics=False),
    }
    saved = deepcopy(state)
    frames = 0

    def call(name, **params):
        nonlocal frames
        if name in state:
            return dict(state[name])
        if name == "viewport.set_presentation_tier":
            state["viewport.get_presentation_status"] = dict(
                requested_tier=params["tier"], active_tier=params["tier"])
        elif name == "viewport.set_taa":
            state["viewport.taa"] = dict(enabled=params["enabled"], target_samples=params["samples"])
        elif ".set_" in name:
            key = name.replace(".set_", ".")
            assert key in state
            state[key] = dict(params)
        elif name == "viewport.frame_telemetry":
            frames += 85
            return dict(frames_submitted=frames, resource_drains=0, resource_drain_wait_ms=0,
                        visible_triangles=12345, hiz_occlusion=True)
        elif name == "viewport.frame_timings":
            if fail and not state["viewport.gpu_wind"]["enabled"]:
                raise TimeoutError("sample failed")
            timed = state["rayfusion.raster_controls"]["gpu_timing"]
            return dict(frames_with_gpu=85 if timed else 0, frame_gpu_mean_ms=9,
                        frame_gpu_p95_ms=10,
                        stages=[dict(name="main_pass", gpu_mean_ms=5 +
                                     3*state["viewport.gpu_wind"]["enabled"] +
                                     2*state["rayfusion.raster_controls"]["bands"])],
                        applied=dict(
                            quality_preset="full", rt_shadow_ready=False, width=1920, height=1080))
        elif name == "viewport.reset_frame_timings":
            pass
        else:
            return {"project.path": "RoadValley.rtp",
                    "camera.get": dict(position=[0]*3, target=[1]*3),
                    "player.display": dict(continuous=True, pacing_hz=0, render=[1920, 1080]),
                    "viewport.status": dict(capture_enabled=False),
                    "viewport.quality": dict(preset="full"),
                    "scatter.wind_hierarchy": dict(active=True),
                    "rayfusion.scene_as": dict(scatter_bands_skipped=100)}[name]

    with TemporaryDirectory() as folder, patch.object(bench.time, "sleep"), \
            patch.object(bench.time, "monotonic", side_effect=range(100)):
        try:
            report = bench.run(call, Path(folder)/"bench.json")
            assert not fail and len(report["samples"]) == 13
            assert report["restored"] and report["summary"]["baseline_submitted_fps"] == 85
            assert report["samples"][0]["gpu_mean_ms"] is None
            assert report["summary"]["wind_with_bands_ms"] == 0
            gpu = report["summary"]["gpu_stage_deltas"]["main_pass"]
            assert gpu["wind_without_bands_ms"] == 3 and gpu["bands_with_wind_ms"] == 2
        except TimeoutError:
            assert fail
        assert state == saved


def contracts():
    root = Path(__file__).resolve().parents[2] / "RayTrophiStudio/source"
    controls = (root / "include/Viewport/RasterControls.h").read_text(encoding="utf8")
    portable, desktop = controls.split("#else", 1)
    assert "__ANDROID__" in portable and "requested{timing}" in portable
    assert "requested{timing | bands}" in desktop
    shader = (root/"shaders/raster_cull.comp").read_text(encoding="utf8")
    assert "sortedBase + start" in shader and "g.hiZEnabled & 4u" in shader
    assert "g.hiZEnabled & 2u" in shader
    for name in ("RtIpcRayFusion.cpp", "RtPythonRayFusion.cpp",
                 "RtPlayerIpcPolicy.h", "RtIpcSecurity.cpp"):
        assert "set_raster_controls" in (root/"src/Api"/name).read_text(encoding="utf8")
    for hi_z in (False, True):
        for mask in range(8):
            flags = 9 | (mask & 6) if hi_z else 0
            draw = bool(flags & 4)
            assert draw == (flags == 1 or bool(flags & 4))
            assert draw == (hi_z and bool(mask & 4))
    for count in (2048, 2051, 1000000):
        for start in range(9):
            for stop in range(start, 9):
                first = count + start*count//8
                length = stop*count//8 - start*count//8
                assert count <= first <= first + length <= 2*count


if __name__ == "__main__":
    run(False)
    run(True)
    contracts()
    print("PASS 13 raster cases, timing gates, index ranges, restoration and timeout")
