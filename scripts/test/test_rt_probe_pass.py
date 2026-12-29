"""CPU checks for HB-1c. No Vulkan instance or application required."""
import itertools
import math
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2] / "RayTrophiStudio/source"


def tag(cell):
    x, y, z = (v & 65535 for v in cell)
    return x | (y & 255) << 16, z | (y >> 8) << 16


def direction(i):
    x, y = ((v + 0.5) / 4 - 1 for v in (i % 8, i // 8))
    z = 1 - abs(x) - abs(y)
    if z < 0:
        x, y = math.copysign(1 - abs(y), x), math.copysign(1 - abs(x), y)
    length = math.sqrt(x*x + y*y + z*z)
    return x / length, y / length, z / length


class ProbePass(unittest.TestCase):
    def test_slot_and_scroll(self):
        n = (8, 4, 8)
        for low in [(-15, -4, 8), (0, 1, 0), (173, 77, -4097)]:
            visited = set()
            for tick, batch in itertools.product(range(32), range(16)):
                local = ((tick * 8 + batch // 2) * 73) % 256
                coord = local % 8, (local // 8) % 4, local // 32
                cell = tuple(a + (b - a) % c for a, b, c in zip(low, coord, n))
                self.assertEqual(tuple(v % c for v, c in zip(cell, n)), coord)
                for axis in range(3):
                    alias = list(cell)
                    alias[axis] += n[axis]
                    self.assertNotEqual(tag(cell), tag(alias))
                visited.add((batch % 2) * 256 + local)
            self.assertEqual(visited, set(range(512)))

    def test_constant_radiance(self):
        directions = list(map(direction, range(64)))
        for n in directions:
            weights = [max(0, sum(a*b for a, b in zip(n, d))) * sum(map(abs, d))**3
                       for d in directions]
            light = 2.73
            e = math.pi * sum(light*w for w in weights) / sum(weights)
            self.assertAlmostEqual(e / math.pi, light)

    def test_owner_and_flags(self):
        bridge = (ROOT / "src/Viewport/RayFusionProbeTrace.cpp").read_text(encoding="utf8")
        device = (ROOT / "src/Backend/VulkanBackend.cpp").read_text(encoding="utf8")
        self.assertNotIn("g_liveFieldByOwner.begin()", bridge)
        self.assertNotIn("getLiveFieldBuffers(nullptr", device)
        self.assertIn("prepareRtProbeField(this, *m_device", device)
        self.assertIn("getLiveFieldBuffers(this, probeTexels, probeGrid)", device)
        for tick in (0, 1, 65535):
            flags = (3 << 28) | (tick << 2)
            self.assertEqual(flags & ((3 << 30) | (3 << 26) | 3), 0)


if __name__ == "__main__":
    unittest.main()
