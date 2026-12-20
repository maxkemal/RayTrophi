"""Offline tests for RTVFX004 gas and particle asset writers."""

import importlib.util
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
VFX = ROOT / "scripts" / "vfx"
sys.path.insert(0, str(VFX))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


FX = _load("fx_asset_under_test", VFX / "fx_asset.py")
sys.modules["fx_asset"] = FX
POINTS = _load("fx_asset_points_under_test", VFX / "fx_asset_points.py")


class FxAssetTests(unittest.TestCase):
    def test_header_is_32_bytes_and_gas_callbacks_write_asset(self):
        steps = []

        def step(dt):
            steps.append(dt)

        def effects(operation, config):
            self.assertEqual(operation, "solver_bake")
            self.assertEqual(config["domain"], "smoke_domain")
            edge = config["tile"] * 2
            payload = bytes([len(steps)]) * (2 * edge * edge * 4)
            return {
                "domain": config["domain"], "tile": config["tile"],
                "format": config["format"], "shape": [2, 2, 2],
                "origin": [0.0, 0.0, 0.0], "voxel_m": 0.5,
                "version": len(steps), "source": "gpu_gas",
                "bytes": len(payload), "payload_hex": payload.hex(),
                "crc32": zlib.crc32(payload) & 0xffffffff,
            }

        with tempfile.TemporaryDirectory() as raw:
            output = Path(raw) / "gas.rtvfx"
            result = FX.record_gas(step, effects, "smoke_domain", output,
                                   kind="smoke", frames=2, dt=0.02, tile=64,
                                   fmt="rgba8")
            self.assertEqual(len(steps), 2)
            self.assertEqual(result["magic"], "RTVFX004")
            self.assertEqual(FX.HEADER.size, 32)
            self.assertEqual(output.read_bytes()[:32],
                             struct.pack("<8sIIIIHHI", b"RTVFX004", 128, 2,
                                         result["crc32"], 1, 0, 0,
                                         result["metadata_bytes"]))
            self.assertEqual(FX.inspect(output)["payload_bytes"], 2 * 2 * 128 * 128 * 4)

    def test_extract_template_and_crc_mismatch(self):
        edge = 128
        fmt = 1
        payload = b"".join(bytes([frame * 3 + column]) * (edge * 4)
                           for frame in range(80) for row in range(edge // 2)
                           for column in range(3))
        header = struct.pack("<8sIIIIHH", b"RTVFX003", edge, 80,
                             zlib.crc32(payload) & 0xffffffff, 3, fmt, 7)

        class Args:
            template = None
            destination = None
            kind = "fire"
            column = 1
            duration = 2.0
            loop = None

        with tempfile.TemporaryDirectory() as raw:
            folder = Path(raw)
            template = folder / "template.rtvfx"
            template.write_bytes(header + payload)
            Args.template = template
            Args.destination = folder / "extracted.rtvfx"
            result = FX._extract(Args)
            self.assertEqual(result["format"], "bc7")
            self.assertEqual(FX.inspect(Args.destination)["frames"], 32)
            clip = Args.destination.read_bytes()[32 + result["metadata_bytes"]:]
            self.assertEqual(clip, b"".join(bytes([f * 3]) * (edge * edge * 2)
                                            for f in range(48, 80)))
            damaged = folder / "damaged.rtvfx"
            data = bytearray(Args.destination.read_bytes())
            data[-1] ^= 1
            damaged.write_bytes(data)
            with self.assertRaisesRegex(ValueError, "bad RTVFX004 CRC"):
                FX.inspect(damaged)

    def test_points_two_frames_pack_velocities_and_reject_bad_input(self):
        with tempfile.TemporaryDirectory() as raw:
            folder = Path(raw)
            paths = []
            for index, velocity in enumerate((1.0, 2.0)):
                path = folder / f"frame{index}.npz"
                np.savez(path, position=np.array([[index, 0, 0]], dtype=np.float32),
                         velocity=np.array([[velocity, 0, 0]], dtype=np.float32),
                         radius=np.array([0.25], dtype=np.float32), version=index + 1,
                         domain="liquid", lane="liquid", source="synthetic")
                paths.append(path)
            output = folder / "points.rtvfx"
            info = POINTS.write_points(output, "liquid", 8, paths, lane="liquid", dt=0.5)
            self.assertEqual(info["format"], "points")
            self.assertEqual(info["frames"], 2)
            raw_asset = output.read_bytes()
            metadata_size = info["metadata_bytes"]
            payload = raw_asset[FX.HEADER.size + metadata_size:]
            first = np.frombuffer(payload[:8], dtype="<f2").reshape(4)
            second = np.frombuffer(payload[8:16], dtype="<f2").reshape(4)
            self.assertAlmostEqual(float(first[3]), 1.0 / 3.0, places=3)
            self.assertAlmostEqual(float(second[0]), 2.0 / 3.0, places=3)
            with self.assertRaises(FileExistsError):
                POINTS.write_points(output, "liquid", 8, paths, lane="liquid", dt=0.5)
            with self.assertRaises(ValueError):
                POINTS.write_points(folder / "bad.rtvfx", "liquid", 8, [paths[0]], lane="liquid")
            bad = folder / "bad_input.npz"
            np.savez(bad, position=np.zeros((1, 3)), velocity=np.zeros((1, 3)),
                     radius=np.array([-1.0]), version=1, domain="liquid", lane="liquid")
            with self.assertRaisesRegex(ValueError, "radii"):
                POINTS.write_points(folder / "bad2.rtvfx", "liquid", 8,
                                    [bad, paths[1]], lane="liquid")


if __name__ == "__main__":
    unittest.main()
