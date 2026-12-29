"""Offline checks for the 24-byte wire format and DI merge expectation."""
import itertools
import math
from pathlib import Path
import struct
import unittest


class RestirR4(unittest.TestCase):
    def test_wire(self):
        for m, age, mat, flags in itertools.product(
                range(21), range(8), (0, 123, 65535), range(4)):
            tag = mat | m << 16 | age << 21 | flags << 30
            data = struct.pack("<3fIHeI", 1, 2, 3, 123456, 65535, 0.5, tag)
            self.assertEqual(len(data), 24)
            value = struct.unpack_from("<I", data, 20)[0]
            self.assertEqual((value & 65535, value >> 16 & 31,
                              value >> 21 & 7, value >> 30), (mat, m, age, flags))

    def test_merge_expectation(self):
        # Enumerate every pair of draws and both replacement outcomes.
        # Distinct proposal densities and target, full support, no visibility reuse.
        pdf = (0.1, 0.7, 0.2)
        old = (0.6, 0.3, 0.1)
        target = (0.7, 0.05, 0.25)
        light = (3.0, 0.0, 13.0)
        for m in range(1, 8):
            mean = 0.0
            for i, j in itertools.product(range(3), repeat=2):
                fresh = target[i] / pdf[i]
                history = m * target[j] / old[j]
                total = fresh + history
                for winner, mass in ((i, fresh), (j, history)):
                    w = total / ((1 + m) * target[winner])
                    mean += pdf[i] * old[j] * mass / total * w * light[winner]
            self.assertTrue(math.isclose(mean, sum(light)))

    def test_shader_layout(self):
        root = Path(__file__).resolve().parents[2] / "RayTrophiStudio/source/shaders"
        if not (root / "raygen_di.spv").exists():
            self.skipTest("Compile both R4 packages to inspect local SPIR-V")
        for suffix in ("", "_di"):
            for name in ("raygen", "restir_gi_temporal", "restir_gi_spatial"):
                data = (root / (name + suffix + ".spv")).read_bytes()
                words = struct.unpack("<%dI" % (len(data) // 4), data)
                offset = 5
                strides = []
                while offset < len(words):
                    size, op = divmod(words[offset], 65536)
                    self.assertGreater(size, 0)
                    if op == 71 and words[offset + 2] == 6:  # OpDecorate ArrayStride
                        strides.append(words[offset + 3])
                    if suffix and name != "raygen":
                        self.assertNotEqual(op, 4473)  # OpRayQueryInitializeKHR
                    offset += size
                self.assertIn(24, strides)


if __name__ == "__main__":
    unittest.main()
