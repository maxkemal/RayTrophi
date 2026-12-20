"""Offline RTVFX004 points round-trip and capacity checks.

This intentionally exercises the largest supported point grid without Studio,
GPU, or IPC.  A frame stores two RGBA16F texels per particle, so the test
checks the populated texel count rather than relying only on the metadata.
"""

import sys
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
VFX = ROOT / "scripts" / "vfx"
sys.path.insert(0, str(VFX))


import fx_asset as ASSET
import fx_asset_points as POINTS
import fx_gpu_matter as GPU


class VfxPointsScaleTests(unittest.TestCase):
    def _frames(self, folder, count):
        paths = []
        for frame in range(2):
            positions = np.zeros((count, 3), dtype=np.float32)
            positions[:, 0] = np.arange(count, dtype=np.float32) % 1000 * 0.001
            positions[:, 1] = frame * 0.01
            velocity = np.full((count, 3), 0.25 + frame, dtype=np.float32)
            path = folder / f"frame_{count}_{frame}.npz"
            np.savez(path, position=positions, velocity=velocity,
                     radius=np.full(count, 0.02, dtype=np.float32),
                     version=frame + 1, domain="dem", lane="dem", source="offline")
            paths.append(path)
        return paths

    def test_10k_50k_100k_roundtrip_without_particle_loss(self):
        cases = ((10_000, 144), (32_768, 256), (32_769, 264), (50_000, 320),
                 (100_000, 448), (131_072, 512))
        with tempfile.TemporaryDirectory() as raw:
            folder = Path(raw)
            for count, edge in cases:
                paths = self._frames(folder, count)
                output = folder / f"points_{count}.rtvfx"
                info = POINTS.write_points(output, "dem", edge, paths, lane="dem")
                self.assertEqual(info["format"], "points")
                self.assertEqual(info["edge"], edge)
                self.assertEqual(info["recipe"]["max_count"], count)
                self.assertEqual(info["payload_bytes"], 2 * edge * edge * 8)
                payload = output.read_bytes()[ASSET.HEADER.size + info["metadata_bytes"]:]
                image = np.frombuffer(payload, dtype="<f2").reshape(2, edge * edge, 4)
                self.assertEqual(np.count_nonzero(image[0, 0:count * 2:2, 3]), count)
                self.assertEqual(np.count_nonzero(image[0, 1:count * 2:2, :3]), count * 3)
                self.assertEqual(ASSET.inspect(output)["recipe"]["max_count"], count)

    def test_edge_and_memory_boundaries_are_explicit(self):
        with tempfile.TemporaryDirectory() as raw:
            folder = Path(raw)
            paths = self._frames(folder, 100_000)
            with self.assertRaisesRegex(ValueError, "edge must be 8..512"):
                POINTS.write_points(folder / "too_wide.rtvfx", "dem", 520,
                                    paths, lane="dem")
            with self.assertRaisesRegex(ValueError, "requires .* limit"):
                POINTS._preflight(512, 80)
            over_capacity = self._frames(folder, 131_073)
            with self.assertRaisesRegex(ValueError, "exceeds 131072"):
                POINTS.write_points(folder / "too_many.rtvfx", "dem", 512,
                                    over_capacity, lane="dem")

    def test_budget_before_step(self):
        self.assertEqual(POINTS._preflight(512, 32), 64 << 20)
        with tempfile.TemporaryDirectory() as folder:
            for recorder, kwargs in ((POINTS, {}), (GPU, dict(center=[0, 0, 0], half_extent_m=2))):
                with self.assertRaisesRegex(ValueError, "payload"):
                    recorder.record(self.fail, self.fail, "dem", Path(folder) / "too_big.rtvfx",
                                    lane="dem", edge=512, frames=33, **kwargs)

    def test_streaming_verification(self):
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "large.rtvfx"
            data = bytearray(448 * 448 * 8 * 2)
            info = ASSET.write(path, "dem", 448, 2, "points", True, 1., {}, memoryview(data))
            original = path.read_bytes()
            self.assertEqual(info["crc32"], zlib.crc32(original[ASSET.HEADER.size:]))
            for damaged in (original[:-1], original + b"x"):
                path.write_bytes(damaged)
                with self.assertRaisesRegex(ValueError, "size"):
                    ASSET.inspect(path)
            path.write_bytes(original[:-1] + b"x")
            with self.assertRaisesRegex(ValueError, "CRC"):
                ASSET.inspect(path)

    def test_non_points_assets_keep_the_256_edge_limit(self):
        with self.assertRaisesRegex(ValueError, "8 to 256"):
            ASSET._payload_bytes(0, 512, 2, 0)


if __name__ == "__main__":
    unittest.main()
