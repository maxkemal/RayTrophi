"""Numerical reference checks for the raster sun filter. No GPU required."""
import itertools
import math
import unittest
from pathlib import Path


def paired(f, wide):
    if wide:
        a, b = 4-3*f, 1+3*f
        return [(-2+(3-2*f)/a, a/12), ((3+f)/7, 7/12), (2+f/b, b/12)]
    a, b = 3-2*f, 1+2*f
    return [(-1+(2-f)/a, a/4), (1+f/b, b/4)]


class SunFilterTests(unittest.TestCase):
    def test_all_binary_comparisons(self):
        for wide, kernel in [(False, [1, 2, 1]), (True, [1, 3, 4, 3, 1])]:
            radius = len(kernel)//2
            for sample in range(65):
                f = sample/64
                taps = paired(f, wide)
                self.assertAlmostEqual(sum(w*x for x, w in taps), f)
                for row in itertools.product((0, 1), repeat=len(kernel)+1):
                    expected = sum(k*((1-f)*row[i]+f*row[i+1])
                                   for i, k in enumerate(kernel))/sum(kernel)
                    actual = 0.
                    for x, weight in taps:
                        pos = x+radius
                        i = math.floor(pos)
                        t = pos-i
                        actual += weight*((1-t)*row[i]+t*row[i+1])
                    self.assertAlmostEqual(actual, expected)

    def test_cascade_weight_conservation(self):
        for margins in itertools.product((0., .01, .03, .05, .06, .5), repeat=3):
            remaining = 1.
            weights = []
            for edge in margins:
                t = min(1., edge/.06)
                weight = t*t*(3-2*t)
                weights.append(remaining*weight)
                remaining *= 1-weight
            self.assertAlmostEqual(sum(weights)+remaining, 1.)
            self.assertTrue(all(0 <= w <= 1 for w in weights))

    def test_shader_paths(self):
        root = Path(__file__).resolve().parents[2]
        shader = root / "RayTrophiStudio/source/shaders/material_preview_shadow_data.glsl"
        text = shader.read_text(encoding="utf8")
        self.assertIn("type == 1u && !screenShadow", text)
        self.assertIn("smoothstep(0.0, 0.06, edge)", text)
        self.assertIn("clamp((base + vec2(x[i], y[j])) * texel, lo, hi)", text)
        self.assertIn("return lit + remaining;", text)


if __name__ == "__main__":
    unittest.main()
