"""Exercise the copied Player scene only, stopping at the first Vulkan error."""
import argparse
import time
from pathlib import Path
from rt_ipc import PLAYER_PIPE_NAME, RtIpc

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "x64/Release/SceneLog.txt"
PROJECT = ROOT / "docs/dev/.captures/f12-copy/RoadValley.rtp"


def offline():
    """Source ordering guards only. These cannot prove absence of a GPU race."""
    src = ROOT / "RayTrophiStudio/source/src"
    backend = (src / "Backend/VulkanViewportBackend.cpp").read_text(encoding="utf-8")
    resize = backend.split('drainInteractiveViewportInFlight("target_recreate");', 1)[1]
    assert (resize.index("presenter.discard(") < resize.index("presenter.failed()")
            < resize.index("destroyInteractiveViewportResourcesImpl(true)"))
    view = src / "Viewport"
    presenter = (view / "PlayerSwapchainPresenter.cpp").read_text(encoding="utf-8")
    retire = presenter.split("void PlayerSwapchainPresenter::discard(", 1)[1].split("\n}", 1)[0]
    assert (retire.index("frame.submittedSource != image") < retire.index("waitFenceBounded")
            < retire.index("frame.submittedSource = VK_NULL_HANDLE"))
    assert presenter.index("if (!check(submitResult") < presenter.index("frame.submittedSource = s.source")
    pyramid = (view / "RasterHiZPyramid.cpp").read_text(encoding="utf-8")
    invalidate = pyramid.split("void RasterHiZPyramid::invalidate()", 1)[1].split("}", 1)[0]
    assert "boundDepthView = VK_NULL_HANDLE" in invalidate
    assert backend.count("m_rasterHiZ->invalidate()") == 1
    print("PASS resize retirement order and depth descriptor invalidation (source only)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--plasma", action="store_true")
    args = parser.parse_args()
    if args.offline:
        return offline()
    ipc = RtIpc(PLAYER_PIPE_NAME)
    call = ipc.call
    try:
        path = call("project.path")
        if Path(path["path"] if isinstance(path, dict) else path).resolve() != PROJECT.resolve():
            raise RuntimeError("Expected disposable Player project")
        original = call("player.display")
        print(original["render"], original["render_scale"], flush=True)
        offset = LOG.stat().st_size
        with LOG.open("rb") as log:
            log.seek(offset)
            steps = [1., .85, .75, .70, .50, .85, .75, 1.]
            for index, scale in enumerate(steps * args.cycles + [original["render_scale"]]):
                if args.plasma and index % len(steps) == 0 and index < len(steps)*args.cycles:
                    from stress_plasma import volley
                    fx = call("game.effects", operation="status")["vfx"]
                    if not any(a.get("phase") for a in fx["active"]):
                        call("game.effects", operation="launch",
                             config={"actions": volley(call("camera.get"))})
                call("player.set_display", render_scale=scale)
                time.sleep(.12 if args.fast else .85)
                issues = [s[:650] for s in log.read().decode(errors="replace").splitlines()
                          if "Validation Error" in s or "Device lost observed" in s]
                if issues:
                    raise RuntimeError(issues[:2])
                d = call("player.display")
                print(scale, d["render"], d["frame"].get("presented_fps"), flush=True)
                if abs(d["render_scale"] - scale) > .001:
                    raise RuntimeError("Scale not applied")
    finally:
        ipc.close()


if __name__ == "__main__":
    main()
