"""R9 offline SPIR-V checks or read-only live timing on a running RT view."""
import argparse
import re
import statistics
import subprocess
import time
from pathlib import Path


def offline():
    root = Path(__file__).resolve().parents[2]
    shaders = root / "RayTrophiStudio/source/shaders"
    for name in ("fauna_rt", "fauna_rt_sun"):
        binary = shaders / (name + ".spv")
        subprocess.run(["spirv-val", "--target-env", "vulkan1.2", binary], check=True)
        assert binary.read_bytes() == (root / "x64/Release/shaders" / binary.name).read_bytes()
        dis = subprocess.check_output(["spirv-dis", binary], text=True)
        assert "ArrayStride 96" in dis
        assert "OpCapability Int64" not in dis
        offsets = {}
        for block, off in re.findall(r"OpMemberDecorate (%\w+) \d+ Offset (\d+)", dis):
            offsets.setdefault(block, []).append(int(off))
        assert [0, 16, 32, 48, 64] in offsets.values()
        assert [0, 16, 32, 48, 56, 60, 64, 80] in offsets.values()
        if name == "fauna_rt":
            assert "RayQuery" not in dis
            assert sorted(re.findall(r" Binding (\d+)", dis)) == ["1", "4"]
            assert [0, 8, 12, 16, 24, *range(40, 72, 4)] in offsets.values()
        else:
            assert dis.count("OpRayQueryInitializeKHR") == 1
            assert "OpConvertUToAccelerationStructureKHR" in dis
            assert " Binding " not in dis
        print(name, "OK")


def shape():
    """The compute pass that writes the creatures into the ray traced scene."""
    root = Path(__file__).resolve().parents[2]
    binary = root / "RayTrophiStudio/source/shaders/fauna_rt_shape.spv"
    subprocess.run(["spirv-val", "--target-env", "vulkan1.2", "--scalar-block-layout", binary], check=True)
    assert binary.read_bytes() == (root / "x64/Release/shaders" / binary.name).read_bytes()
    dis = subprocess.check_output(["spirv-dis", binary], text=True)
    assert "OpCapability Int64" not in dis and " Binding " not in dis
    assert "ArrayStride 128" in dis and "Offset 2560" in dis and "ArrayStride 12" in dis
    print("fauna_rt_shape OK")


def live(player, samples):
    """Needs a rendered (ray traced) view with creatures that move."""
    from rt_ipc import PIPE_NAME, PLAYER_PIPE_NAME, RtIpc
    client = RtIpc(PLAYER_PIPE_NAME if player else PIPE_NAME)
    values = {}
    deadline = time.monotonic() + 30
    try:
        while time.monotonic() < deadline and len(values) < samples:
            state = client.call("fauna.status")["rt_scene"]
            if state["creatures"] and state["gpu_us"] >= 0:
                values[state["frames"]] = state["gpu_us"]
            time.sleep(0.05)
    finally:
        client.close()
    if len(values) < samples:
        raise SystemExit(f"FAIL: only {len(values)} new frames in 30 s. Last state {state}")
    us = list(values.values())
    print(f"{state['creatures']} creatures, {state['triangles']} triangles, {len(us)} frames: "
          f"median {statistics.median(us):.0f} us, max {max(us):.0f} us")
    if state["issue"] or state["dropped"]:
        raise SystemExit(f"FAIL: issue={state['issue']!r} dropped={state['dropped']}")
    if statistics.median(us) >= 1500:
        raise SystemExit("FAIL: the creature geometry costs 1.5 ms or more")
    print("PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", choices=("studio", "player"))
    parser.add_argument("--samples", type=int, default=30)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("samples must be positive")
    if args.live:
        live(args.live == "player", args.samples)
    else:
        offline()
        shape()
