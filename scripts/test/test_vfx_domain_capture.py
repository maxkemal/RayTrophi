"""Offline contract and optional external IPC acceptance on the disposable RoadValley copy.

--live DOMAIN creates a project preset and leaves it available for visual inspection.
No automatic saves, timeline changes, project opens or application launches.
"""
import argparse
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "RayTrophiStudio/source/src"
COPY = ROOT / "docs/dev/.captures/f12-copy/RoadValley.rtp"
sys.path.insert(0, str(ROOT / "scripts/vfx"))
import fx_asset


def offline():
    def read(path):
        return (SRC / path).read_text(encoding="utf-8")

    frames = read("Api/VfxDomainFrames.inl")
    service = read("Api/VfxDomainCommand.inl")
    publish = read("Api/VfxDomainPublish.inl")
    assert frames.count("runtime.step(context)") == 1
    assert frames.index("runtime.step(context)") < frames.index("sampleGas(compute)")
    assert frames.index("sampleGas(compute)") < frames.index("sampleMatter(compute)")
    assert "listMatterOwners" in frames and "mixed_step_held" in frames
    for forbidden in ("stepOnce(", "stepFluidSimulation(", "addSystem(", "setMode("):
        assert forbidden not in frames + service
    assert 'fs::create_directory(candidate)' in publish
    assert publish.index("transaction.write") < publish.index("Game::setAuthoredEffects")
    assert publish.index("recordDesignEdit") < publish.index("transaction.committed = true")
    assert "readStreamFrame" in read("Game/VfxDependencies.h")
    assert "actorPointView(i, vp)" in read("Backend/TransientVfxRaster.cpp")
    assert "projectClipFrame" in read("UI/VfxClipPreview.inl")
    for op in ("capture.start", "capture.status", "capture.cancel"):
        assert op in service and op in read("UI/VfxDomainUI.h")
    from test_vfx_library import source_json
    ids = {row["id"] for row in source_json()}
    hidden = read("UI/VfxLibraryCards.inl").split("hidden = {")[1].split("};")[0]
    retired = set(re.findall(r'"([a-z_]+)"', hidden))
    assert len(ids) == 66 and len(ids - retired) == 60
    assert all(name + "_v2" in ids for name in retired)
    print("PASS domain capture source contract and 60 visible builtins")


def live(domain, expected):
    from rt_ipc import RtIpc
    ipc = RtIpc()

    def fx(op, **cfg):
        return ipc.call("game.effects", operation=op, config=cfg)

    try:
        project = ipc.call("project.path")
        path = Path(project["path"] if isinstance(project, dict) else project)
        if path.resolve() != COPY.resolve() or not COPY.is_file():
            raise RuntimeError("Only the disposable RoadValley copy is allowed")
        if fx("capture.status")["state"] == "recording":
            raise RuntimeError("Another capture is active")
        before = ipc.call("timeline.get_frame")
        presets = fx("status")["authored"]
        fx("capture.start", domain=domain, name="test_domain", frames=80)
        assert fx("capture.cancel")["state"] == "cancelled"
        assert fx("status")["authored"] == presets
        fx("capture.start", domain=domain, name="test_domain", frames=16, fps=30, loop=True)
        deadline = time.monotonic() + 180
        while (result := fx("capture.status"))["state"] == "recording":
            if time.monotonic() >= deadline:
                fx("capture.cancel")
                raise TimeoutError(result)
            time.sleep(.1)
        assert result["state"] == "complete", result
        assert before == ipc.call("timeline.get_frame")
        assert result["id"] not in presets
        saved = fx("status")["authored"]
        layers = saved.pop(result["id"])["actions"][0]["layers"]
        assert saved == presets and len(layers) == len(result["clips"])
        assert [row["action"]["cache_asset"] for row in layers] == result["clips"]
        info = [fx_asset.inspect(COPY.parent / name) for name in result["clips"]]
        assert all(row["frames"] == 16 and row["loop"] for row in info)
        assert all(row["recipe"] == info[0]["recipe"] for row in info)
        assert {row["format"] for row in info} == set(expected.split(","))
        print("PASS", result)
    finally:
        ipc.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", metavar="DOMAIN")
    parser.add_argument("--expect", default="rgba8,surface,points")
    args = parser.parse_args()
    offline()
    if args.live:
        live(args.live, args.expect)
