import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "vfx"))
from bc7_volume import decode, encode


class Bc7VolumeTests(unittest.TestCase):
    def test_full_range_anchor(self):
        source = np.zeros((4, 4, 4), np.uint8)
        source[::2] = 255
        np.testing.assert_array_equal(decode(encode(source), 4, 4), source)

    def test_payload_length_and_independent_decode(self):
        rng = np.random.default_rng(17)
        source = rng.integers(0, 256, (8, 12, 4), dtype=np.uint8)
        payload = encode(source)
        self.assertEqual(len(payload), (8 // 4) * (12 // 4) * 16)
        result = decode(payload, 12, 8)
        self.assertEqual(result.shape, source.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertGreater(np.abs(result.astype(int) - source.astype(int)).mean(), 0)

    def test_solid_channels_are_preserved(self):
        for color in ([0, 0, 0, 0], [255, 127, 31, 203], [12, 240, 96, 255]):
            source = np.empty((4, 4, 4), dtype=np.uint8)
            source[:] = color
            result = decode(encode(source), 4, 4)
            np.testing.assert_allclose(result, source, atol=1)

    def test_validation(self):
        with self.assertRaises(ValueError):
            encode(np.zeros((3, 4, 4), np.uint8))
        with self.assertRaises(ValueError):
            encode(np.zeros((4, 4, 3), np.uint8))
        with self.assertRaises(ValueError):
            encode(np.zeros((4, 4, 4), np.float32))
        with self.assertRaises(ValueError):
            decode(bytes(16), 8, 4)


if __name__ == "__main__":
    unittest.main()
