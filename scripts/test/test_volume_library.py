"""Validate the volume tile layout, shipped BC7 data and loop boundaries offline."""
from pathlib import Path
import sys
import unittest
import zlib

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/vfx"))
from bake_volume_library import HEADER, KINDS, field, header, pack
from bc7_volume import decode


def validate(data):
    magic, width, count, crc, columns, fmt, flags = HEADER.unpack_from(data)
    if (magic, count, columns, flags) != (b"RTVFX003", 80, 3, 7) or fmt not in (0, 1):
        raise ValueError("format")
    payload = memoryview(data)[HEADER.size:]
    if header(width // 2, payload, fmt) != data[:HEADER.size]:
        raise ValueError("dimensions or CRC")
    return payload


class LibraryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        name = "transient_vfx_library.rtvfx"
        source = ROOT / "RayTrophiStudio/assets/vfx" / name
        if not source.is_file():
            source = ROOT / "RayTrophiStudio/source/shaders" / name
        cls.blob = source.read_bytes()
        cls.runtime = ROOT / "x64/Release/assets/vfx" / name
        if not cls.runtime.is_file():
            cls.runtime = ROOT / "x64/Release/shaders" / name

    def test_tile_addressing(self):
        density = np.broadcast_to(np.arange(8)[:, None, None] / 7, (8, 8, 8))
        packed = pack((density, density, density, None))
        for z in range(8):
            pixel = packed[z >> 2, ((z >> 1) & 1)*8, (z & 1)*8]
            self.assertAlmostEqual(pixel[0] / 255, z / 7, delta=.002)
            self.assertAlmostEqual(pixel[1] / 255, (z / 7)**2, delta=.002)

    def test_deployment_and_corruption(self):
        if self.runtime.parent.exists():
            self.assertEqual(self.blob, self.runtime.read_bytes())
        self.assertEqual(len(validate(self.blob)), 192 * 576 * 160)
        for index in (0, 8, 12, 16, 20, 24, 26, -1):
            broken = bytearray(self.blob)
            broken[index] ^= 1
            with self.assertRaises(ValueError):
                validate(broken)
        with self.assertRaises(ValueError):
            validate(self.blob[:-16])
        with self.assertRaises(ValueError):
            header(65, b"", False)
        raw = bytes(128 * 384 * 160 * 4)
        self.assertEqual(len(validate(header(64, raw, False) + raw)), len(raw))

    def test_animation_and_rollover(self):
        payload = validate(self.blob)
        plane_size = 192 * 576

        def frame(n):
            parts = []
            for layer in (2*n, 2*n+1):
                block = payload[layer*plane_size:(layer+1)*plane_size]
                parts.append(decode(bytes(block), 576, 192))
            return np.stack(parts).reshape(2, 192, 3, 192, 4).astype(np.float32)

        burst = frame(11)
        self.assertEqual(len({zlib.crc32(burst[:, :, k].tobytes()) for k in range(3)}), 3)
        self.assertTrue(np.all(burst[..., 2].max(axis=(0, 1, 3)) > 100))
        def slices(planes, column):
            tiles = planes[:, :, column].reshape(2, 2, 96, 2, 96, 4)
            return tiles.transpose(0, 1, 3, 2, 4, 5).reshape(8, 96, 96, 4) / 255

        contrast = []
        for n in range(8, 20):
            planes = frame(n)
            for k in range(3):
                projection = slices(planes, k).sum(axis=0)
                density = projection[..., 0]
                heat = projection[..., 1] / np.maximum(.001, density)
                detail = heat - gaussian_filter(heat, 3)
                contrast.append(detail[density > 1].std())
        self.assertGreater(np.mean(contrast), .05)
        first = prev = frame(48)
        steps = []
        tongues = []
        for n in range(49, 81):
            sample = frame(n) if n < 80 else first
            emission = slices(sample, 0)[..., 2].sum(axis=0)
            profile = gaussian_filter(emission[30:45].mean(axis=0), 1)
            tongues.append(len(find_peaks(profile, prominence=.13, distance=5)[0]))
            steps.append(np.abs(sample[..., 0] - prev[..., 0]).mean(axis=(0, 1, 3)))
            prev = sample
        self.assertGreater(np.mean(tongues), 2)
        print("Mean tongue peaks / interior heat contrast", np.mean(tongues), np.mean(contrast))
        self.assertTrue(np.all(np.mean(steps, axis=0) > .01))
        self.assertTrue(np.all(steps[-1] < 2 * np.mean(steps, axis=0)))
        for k, kind in enumerate(KINDS):
            source = pack(field(kind, 0, 96))
            delta = first[:, :, k] - source
            self.assertLess(float(np.sqrt(np.mean(delta**2))), 4)


if __name__ == "__main__":
    unittest.main()
