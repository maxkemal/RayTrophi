"""Read-only Player startup report. Run externally, without resetting perf.list."""
import argparse
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "RayTrophiStudio/source/src"


def report(load, rows, baseline=False):
    assert load["state"] == "ready" and load["progress"] == 100, load["state"]
    stages = load["stages"]
    first = sum(row["ms"] for row in stages if row["stage"] == "first_frame")
    total = load["elapsed_ms"]
    assert total >= first > 0
    print(f"Open {total:.1f} ms, first frame {first:.1f} ms ({100*first/total:.1f}%)")
    for row in sorted(stages, key=lambda item: -item["ms"])[:7]:
        print(f"{row['ms']:9.2f} ms   {row.get('detail') or row['stage']}")
    perf = {row["name"]: row for row in rows}
    for key, row in sorted(perf.items()):
        if key.startswith(("startup.", "viewport.resource_setup", "viewport.cloud.setup",
                           "paint.wet.rebuild", "paint.wet.channel_", "simulation.wet_paint")):
            print(f"{key:38} {row['count']:6} calls   max {row['max_ms']:.3f} ms")
    if not baseline:
        assert "startup.cloud.join" not in perf, "Frame setup waited for the cloud worker"
        assert "startup.cloud.failed" not in perf, "Cloud pipeline failed"
        assert "startup.cloud.cache_write_failed" not in perf, "Cloud cache write failed"
        assert "startup.material.group" in perf, "Use rebuilt Player without perf reset"
        assert "viewport.resource_setup" in perf
        assert any("startup.viewport.cache_" + state in perf for state in ("seed", "empty"))


def verify_cloud(client, expectation, timeout):
    deadline = time.monotonic() + timeout
    while True:
        perf = {row["name"]: row for row in client.call("perf.list")}
        assert "startup.cloud.join" not in perf, "Unexpected blocking cloud join"
        assert "startup.cloud.failed" not in perf, "Worker failed"
        assert "startup.cloud.cache_write_failed" not in perf
        if expectation == "idle":
            assert "startup.cloud.enqueue" not in perf, "Cloud job already requested"
            return
        if "startup.cloud.published" in perf:
            devices = client.call("world.cloud_stats")["backends"]
            assert any(d.get("scene_depth_pipeline_available") for d in devices)
            assert "startup.cloud.cache_saved" in perf, "No dedicated cache written"
            if expectation == "warm":
                assert "startup.cloud.cache_seed" in perf, "Dedicated seed was not loaded"
            print("Cloud compile ms", perf["startup.cloud.scene"]["max_ms"])
            return
        assert time.monotonic() < deadline, "No cloud publication before timeout"
        time.sleep(0.25)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--baseline", action="store_true", help="allow older counters")
    parser.add_argument("--cloud", choices=("idle", "ready", "warm"))
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()
    if not args.live:
        viewport = (SRC / "Backend/VulkanViewportBackend.cpp").read_text(encoding="utf-8")
        init = viewport[viewport.index("bool VulkanViewportBackend::ensureInteractiveViewportResourcesImpl"):]
        assert init.index("acquireViewportPipelineCache") < init.index("ensureCloudPipelines")
        assert "cloudBuild.finish()" not in init
        jobs = (SRC / "Backend/CloudSceneBuild.h").read_text(encoding="utf-8")
        device = (SRC / "Backend/VulkanDeviceClouds.cpp").read_text(encoding="utf-8")
        assert "std::launch::async" in jobs and "std::chrono::seconds(0)" in jobs
        assert 'cache.open(device, physical, key, "cloud_scene")' in jobs
        assert "CloudSceneBuild::publish(m_device.get())" in init
        assert "CloudSceneBuild::ready(m_device.get())" in init
        destroy = device[device.index("void VulkanDevice::destroyCloudRaster()"):]
        assert destroy.index("retiring.retire(m_device)") < destroy.index("vkDestroyPipelineLayout")
        assert jobs.index("cancelled->load()") < jobs.index("if (!compile(")
        retire = jobs[jobs.index("void retire("):]
        assert retire.index("cancelled->store(true)") < retire.index("take()")
        main_src = (SRC / "Core/PlayerMain.cpp").read_text(encoding="utf-8")
        quit_path = main_src[main_src.index("const auto shutdown_t0"):]
        assert quit_path.index("!viewer->asyncOpenInFlight()") < quit_path.index("silencePlayerExit")
        assert quit_path.index("silencePlayerExit") < quit_path.index("SDL_HideWindow")
        viewer = (SRC / "Core/RuntimeSceneViewer.cpp").read_text(encoding="utf-8")
        teardown = viewer[viewer.index("RuntimeSceneViewer::~RuntimeSceneViewer"):]
        assert teardown.index(".join();") < teardown.index("silencePlayerExit") < teardown.index("releaseBackend();")
        audio = (SRC / "Core/PlayerExitAudio.h").read_text(encoding="utf-8")
        assert audio.index('"preview_mute"') < audio.index('"stop_all"')
        assert "state.hasLastParams && !contributes(state.lastParams)" in device
        assert init.index("ViewportStartup::buildMaterials") < init.index("captureMaterialPreviewSpecRecipe")
        compact = "".join(viewport.split())
        assert "materialPreviewShadingPipeline(rmb,depthPrepassActive)" in compact
        assert "createMaterialPreviewCoveredPipeline(mpPCI,shaderDir)" in compact
        assert "destroyMaterialPreviewCoveredPipeline();" in compact
        paint = (SRC / "Paint/WetPaintGpu.cpp").read_text(encoding="utf-8")
        assert "WetPaintStartup::finishGeometry" in paint
        assert "WetPaintStartup::uploadChannels" in paint
        print("PASS startup wiring and wet paint upload paths")
        return
    from rt_ipc import PLAYER_PIPE_NAME, RtIpc
    client = RtIpc(PLAYER_PIPE_NAME)
    try:
        print(client.call("project.path"))
        load = client.call("player.operator", operation="status", config={})["scene_load"]
        report(load, client.call("perf.list"), args.baseline)
        if args.cloud:
            verify_cloud(client, args.cloud, args.timeout)
    finally:
        client.close()


if __name__ == "__main__":
    main()
