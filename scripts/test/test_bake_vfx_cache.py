"""Offline tests for the RTVFX001 fluid cache baker."""

from pathlib import Path
import struct
import sys
import tempfile
import unittest
import zlib

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "vfx"))
from bake_vfx_cache import HEADER, MAGIC, bake_vfx_cache
from capture_gas_frame import capture


V2_HEADER = struct.Struct("<8sIIIIHH")


def _check_v2_asset(raw: bytes) -> None:
    magic, side, frames, crc, variants, fmt, flags = V2_HEADER.unpack_from(raw)
    if (magic, side, frames, variants, fmt, flags) != (b"RTVFX002", 256, 48, 3, 0, 2):
        raise AssertionError("Unexpected production cache header")
    if zlib.crc32(memoryview(raw)[V2_HEADER.size:]) != crc:
        raise AssertionError("RTVFX002 checksum mismatch")
    tiles = np.frombuffer(raw, np.uint8, offset=V2_HEADER.size).reshape(48, 3, 256, 3, 256, 4)
    signatures = set()
    for i in range(3):
        alpha = tiles[:, 0, :, i, :, 0]
        if not alpha.any() or np.array_equal(alpha[4], alpha[25]):
            raise AssertionError("Missing silhouette animation")
        if not tiles[:, 0, :, i, :, 2].any() or not (tiles[:, 2, :, i, :, 2:] != 128).any():
            raise AssertionError("Missing emission or motion")
        signatures.add(zlib.crc32(alpha.tobytes()))
    if len(signatures) != 3:
        raise AssertionError("Repeated silhouette")


class BakeVfxCacheTests(unittest.TestCase):
    def test_studio_capture_checks_version_and_uv_units(self):
        def slab(op, config):
            self.assertEqual(op, "gas_frame")
            data = np.array([.7, .5, .3, 1., 2.], dtype="<f4")
            start = config["offset"]
            return dict(shape=[1, 1, 2], offset=start, next=start+1, version=8,
                        voxel_m=.5, origin=[0, 0, 0], f32le_hex=data.tobytes().hex())

        frame = capture(slab, "cloud", 40)
        np.testing.assert_allclose(frame["flow"][:, 0, 0, 0], [.025, -.1, 0])
        with self.assertRaisesRegex(ValueError, "grid changed"):
            capture(lambda op, c: dict(slab(op, c), version=c["offset"]), "cloud", 40)

    def test_axis_order_absorption_and_motion(self):
        with tempfile.TemporaryDirectory() as directory:
            src = Path(directory) / "test.npz"
            dst = src.with_suffix(".rtvfx")
            d = np.zeros((2, 5, 8, 8), np.float32)
            d[:, :, 4:7, 1:5] = .6
            flow = np.zeros((2, 3, 5, 8, 8), np.float32)
            flow[:, 0] = 1/32
            flow[:, 1] = -1/64
            np.savez(src, density=d, temperature=d*.5, emission=d*.25, flow=flow)
            bake_vfx_cache(dst, source=src, side=8)
            result = np.fromfile(dst, np.uint8, offset=HEADER.size).reshape(2, 3, 8, 8, 4)
            material, sides, depth = result[0, :, 1, 1]
            self.assertGreater(material[0], 245)
            self.assertAlmostEqual(int(material[1]), 77, delta=1)
            self.assertAlmostEqual(int(material[2]), 38, delta=1)
            self.assertEqual(result[0, 0, 6, 1, 0], 0)
            self.assertLess(sides[0], sides[1])
            self.assertGreater(sides[2], sides[3])
            self.assertGreater(depth[0], depth[1])
            self.assertEqual(depth[2:].tolist(), [160, 112])

    def test_v2_generator(self):
        with tempfile.TemporaryDirectory() as directory:
            dst = Path(directory) / "three.rtvfx"
            bake_vfx_cache(dst, side=32, frames=3, variants=3)
            raw = dst.read_bytes()
            crc = zlib.crc32(raw[28:])
            self.assertEqual(V2_HEADER.unpack_from(raw), (b"RTVFX002", 32, 3, crc, 3, 0, 2))
            tiles = np.frombuffer(raw, np.uint8, offset=28).reshape(3, 3, 32, 3, 32, 4)
            self.assertEqual(len({tiles[1, 0, :, v, :, 0].tobytes() for v in range(3)}), 3)
            with self.assertRaises(ValueError):
                bake_vfx_cache(dst, side=32, frames=3, variants=2)

    def test_deployed_asset(self):
        root = Path(__file__).resolve().parents[2]
        name = "transient_vfx.rtvfx"
        source = root / "RayTrophiStudio/assets/vfx" / name
        if not source.is_file():
            source = root / "RayTrophiStudio/source/shaders" / name
        raw = source.read_bytes()
        runtime = root / "x64/Release/assets/vfx" / name
        if not runtime.is_file():
            runtime = root / "x64/Release/shaders" / name
        if runtime.parent.exists():
            self.assertEqual(raw, runtime.read_bytes())

    def test_deployed_asset_v2_has_three_animated_strips(self):
        root = Path(__file__).resolve().parents[2]
        name = "transient_vfx.rtvfx"
        source = root / "RayTrophiStudio/assets/vfx" / name
        if not source.is_file():
            source = root / "RayTrophiStudio/source/shaders" / name
        raw = source.read_bytes()
        _check_v2_asset(raw)

    def test_demo_is_deterministic_and_has_contract_shape(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.rtvfx"
            second = Path(directory) / "second.rtvfx"
            bake_vfx_cache(first, side=8, frames=3, demo_size=16)
            bake_vfx_cache(second, side=8, frames=3, demo_size=16)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            magic, side, frames, checksum = HEADER.unpack(first.read_bytes()[:HEADER.size])
            payload = first.read_bytes()[HEADER.size:]
            self.assertEqual(magic, MAGIC)
            self.assertEqual((side, frames), (8, 3))
            self.assertEqual(len(payload), 3 * 3 * 8 * 8 * 4)
            self.assertEqual(checksum, zlib.crc32(payload) & 0xffffffff)

    def test_npz_source_and_streaming_frames(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            volume = np.zeros((2, 4, 4, 4), np.float32)
            volume[:, 1:3, 1:3, 1:3] = 1.0
            temperature = volume * .5
            np.savez(root / "volume.npz", density=volume, temperature=temperature)
            result = bake_vfx_cache(root / "volume.rtvfx", source=root / "volume.npz", side=4, frames=2)
            self.assertEqual(result["shape"], [2, 3, 4, 4, 4])
            stream_root = root / "stream"
            stream_root.mkdir()
            np.savez(stream_root / "frame_a.npz", density=volume[0])
            np.savez(stream_root / "frame_b.npz", density=volume[1])
            streamed = bake_vfx_cache(root / "stream.rtvfx", source_dir=stream_root, side=4, frames=2)
            self.assertEqual(streamed["frames"], 2)

    def test_source_options_and_shapes_are_validated(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            np.savez(root / "bad.npz", density=np.zeros((3, 4), np.float32))
            with self.assertRaises(ValueError):
                bake_vfx_cache(root / "bad.rtvfx", source=root / "bad.npz", side=4, frames=2)
            with self.assertRaises(ValueError):
                bake_vfx_cache(root / "bad.rtvfx", source=root / "bad.npz", source_dir=root)


if __name__ == "__main__":
    unittest.main()
