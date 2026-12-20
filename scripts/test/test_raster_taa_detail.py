"""CPU checks for raster_taa.comp's thin foreground and history safeguards."""
import itertools
from pathlib import Path
import unittest


SHADER = (Path(__file__).resolve().parents[2] /
          "RayTrophiStudio/source/shaders/raster_taa.comp").read_text(encoding="utf8")


def paired_gaps(samples):
    bits = 0
    for sample in samples:
        bits = (bits << 1) | int(sample)
    reversed_bits = int(f"{bits:032b}"[::-1], 2)
    return (bits & (reversed_bits >> 23) & 15).bit_count()


def candidate(distances):
    depth = [1 - .01 / z for z in distances]
    gap = 1 - depth[4]
    return gap > .0004 and paired_gaps([z - depth[4] > .06 * gap for z in depth]) >= 2


class RasterDetail(unittest.TestCase):
    def test_opposite_bits(self):
        for cells in itertools.product((False, True), repeat=9):
            expected = sum(cells[i] and cells[8-i] for i in range(4))
            self.assertEqual(paired_gaps(cells), expected)

    def test_wall_and_background(self):
        for a, b in itertools.product(range(-4, 5), repeat=2):
            for offset in range(5):
                self.assertFalse(candidate([
                    50 if a*x + b*y > offset else 3
                    for y in range(-1, 2) for x in range(-1, 2)
                ]))
        self.assertFalse(candidate([2, 5, 2] * 3))

    def test_near_and_far(self):
        for stripe in ([20, 4, 20] * 3, [4, 20, 20, 20, 4, 20, 20, 20, 4]):
            self.assertTrue(candidate(stripe))
            self.assertFalse(candidate([z * 10 for z in stripe]))
        self.assertFalse(candidate([4.1, 4, 4.1] * 3))

    def test_response(self):
        # The new tap must not increase the normalized history contribution,
        # including bright sky behind a dark needle and the reverse case.
        for wc, wh, base, motion, reactive in itertools.product(
                (.001, .2, 1), (.001, .2, 1), (1/32, .125, .62, 1), (0, .5, 1), (0, 1)):
            def history(blend):
                b = (1 - blend) * wh
                return b / (blend * wc + b)
            new = max(base, motion * (.32 + .30 * reactive))
            self.assertLessEqual(history(new), history(base))

    def test_camera_pan(self):
        self.assertIn("float travel = smoothstep(0.15, 1.75, motionPx)", SHADER)
        self.assertIn("blend = max(blend, travel * mix(0.22, 0.36, max(reactive, disagreement)))", SHADER)
        self.assertIn("mix(0.42, 0.24, travel) * edge", SHADER)
        def response(px, mismatch, base=.125):
            u = min(1, max(0, (px - .15) / 1.6))
            return max(base, u*u*(3-2*u)*(.22 + .14*mismatch))
        self.assertEqual(response(.1, 1, 1/32), 1/32)
        self.assertGreater(response(2, 0), .125)
        self.assertGreater(response(2, 1), response(2, 0))
        self.assertEqual(response(4, 1, .62), .62)

    def test_shader_contract(self):
        self.assertIn("bitfieldReverse(behind) >> 23u", SHADER)
        self.assertIn("float(bitCount(pairs) >= 2)", SHADER)
        self.assertIn("smoothstep(0.0004, 0.001, depthGap)", SHADER)
        self.assertIn("float safe = (1.0 - boundary) * (1.0 - mixedSky)", SHADER)
        self.assertIn("blend = max(blend, thin * motion * mix(0.32, 0.62, reactive))", SHADER)
        self.assertLess(SHADER.index("const float wc = karisWeight(current)"),
                        SHADER.index("current = mix(current, center,"))


if __name__ == "__main__":
    unittest.main()
