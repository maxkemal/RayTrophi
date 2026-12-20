"""Offline contract tests for the GPU matter RTVFX recorder."""

import sys
from pathlib import Path
import zlib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "vfx"))

import fx_gpu_matter  # noqa: E402


def test_records_gpu_frames(tmp_path):
    calls = []
    frame = bytes(32 * 32 * 32 * 4)

    def effects(operation, config):
        calls.append((operation, config))
        if operation == "matter_arm":
            return {"ticket": len([x for x in calls if x[0] == operation])}
        if operation == "matter_finish":
            return {"lane": "liquid", "format": "surface", "edge": 128,
                    "count": 4, "bytes": len(frame), "crc32": zlib.crc32(frame) & 0xffffffff,
                    "payload_hex": frame.hex(),
                    "dispatch_readback_ms": 1.5}
        raise AssertionError(operation)

    result = fx_gpu_matter.record(lambda dt: None, effects, "water", tmp_path / "water.rtvfx",
                                  lane="liquid", center=[0, 0, 0], half_extent_m=1,
                                  frames=2, edge=128)
    assert result["kind"] == "liquid"
    assert [item[0] for item in calls] == ["matter_arm", "matter_finish"] * 2


def test_cancels_ticket_on_step_failure(tmp_path):
    calls = []

    def effects(operation, config):
        calls.append(operation)
        if operation == "matter_arm":
            return {"ticket": 9}
        if operation == "matter_cancel":
            return {"cancelled": True}
        raise AssertionError(operation)

    try:
        fx_gpu_matter.record(lambda dt: (_ for _ in ()).throw(RuntimeError("step")), effects,
                            "sand", tmp_path / "sand.rtvfx", lane="dem", center=[0, 0, 0],
                            half_extent_m=1, frames=2, edge=8)
    except RuntimeError as error:
        assert str(error) == "step"
    else:
        raise AssertionError("step failure was swallowed")
    assert calls == ["matter_arm", "matter_cancel"]


def test_dem_crc(tmp_path):
    raw = bytes(8*8*8)
    target = tmp_path / "bad.rtvfx"

    def effects(op, config):
        if op == "matter_arm":
            assert config["isolated"] and config["format"] == "points"
            return {"ticket": 17}
        if op == "matter_cancel":
            raise RuntimeError("ticket already consumed")
        return dict(lane="dem", format="points", edge=8, payload_hex=raw.hex(),
                    bytes=len(raw), crc32=1, count=8, dispatch_readback_ms=.1)

    try:
        fx_gpu_matter.record(lambda dt: None, effects, "sand", target, lane="dem",
                             center=[0, 0, 0], half_extent_m=1, isolated=True, frames=2, edge=8)
    except RuntimeError as error:
        assert "CRC" in str(error) and not target.exists()
    else:
        raise AssertionError("invalid CRC accepted")


if __name__ == "__main__":
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as folder:
        test_records_gpu_frames(Path(folder))
        test_cancels_ticket_on_step_failure(Path(folder))
        test_dem_crc(Path(folder))
    print("ok")
