"""Offline checks for gas-backed RTVFX003 baking."""
import importlib.util
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "vfx"))
SPEC = importlib.util.spec_from_file_location(
    "bake_volume_library", ROOT / "scripts" / "vfx" / "bake_volume_library.py"
)
BAKE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BAKE)


def _write_frames(folder, count=3, shape=(8, 4, 6)):
    for index in range(count):
        density = np.zeros(shape, dtype=np.float32)
        density[:, 1:-1, 1:-1] = index + 1
        temperature = np.full(shape, index + 2, dtype=np.float32)
        np.savez(
            folder / f"gas_{index:03d}.npz",
            density=density,
            temperature=temperature,
            origin=np.array([1, 2, 3], dtype=np.float32),
            voxel_m=np.array(0.25, dtype=np.float32),
            version=np.array(index, dtype=np.int32),
        )


def test_gas_frames_resample_temporal_and_centered():
    with tempfile.TemporaryDirectory() as raw:
        folder = Path(raw)
        _write_frames(folder)
        frames = list(BAKE.gas_frames(folder, 8, density_scale=0.5, heat_scale=0.25))
        assert len(frames) == 48
        assert frames[0][0].shape == (32, 8, 8)
        assert np.all(frames[0][0][:, :2] == 0)
        assert np.max(frames[-1][0]) <= 1
        assert np.isclose(np.max(frames[0][1]), 0.5)
        assert np.max(frames[0][2]) == np.max(frames[0][1])


def test_bake_replaces_only_first_variant():
    with tempfile.TemporaryDirectory() as raw:
        folder = Path(raw)
        _write_frames(folder)
        output = folder / "gas.rtvfx"
        BAKE.bake(output, 64, False, folder)
        header = output.read_bytes()[:28]
        magic, width, frame_count, _, variants, fmt, flags = struct.unpack("<8sIIIIHH", header)
        assert magic == b"RTVFX003"
        assert (width, frame_count, variants, fmt, flags) == (128, 80, 3, 0, 7)
        assert output.stat().st_size == 28 + 80 * 3 * 2 * (2 * 64) ** 2 * 4


def test_gas_metadata_validation():
    with tempfile.TemporaryDirectory() as raw:
        folder = Path(raw)
        _write_frames(folder, count=2)
        bad = folder / "gas_001.npz"
        np.savez(
            bad, density=np.ones((8, 4, 6), np.float32),
            temperature=np.ones((8, 4, 6), np.float32),
            origin=np.zeros(3, np.float32), voxel_m=np.array(0.25), version=np.array(1),
        )
        try:
            list(BAKE.gas_frames(folder, 8))
        except ValueError as error:
            assert "shape/space" in str(error)
        else:
            raise AssertionError("mismatched gas origin was accepted")


if __name__ == "__main__":
    test_gas_frames_resample_temporal_and_centered()
    test_bake_replaces_only_first_variant()
    test_gas_metadata_validation()
    print("test_solver_vfx_bake: PASS")
