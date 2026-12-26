"""Offline regression checks for the cloud vertical-profile interpolation."""

from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[2]
SHADER = ROOT / "RayTrophiStudio/source/shaders/cloud_common.glsl"


def profile_components(height):
    """Mirror the four scalar GLSL profile expressions for test inputs."""
    def smoothstep(edge0, edge1, value):
        x = max(0.0, min(1.0, (value - edge0) / (edge1 - edge0)))
        return x * x * (3.0 - 2.0 * x)

    return (
        smoothstep(0.0, 0.05, height) * (1.0 - smoothstep(0.18, 0.40, height)),
        smoothstep(0.0, 0.08, height) * (1.0 - smoothstep(0.35, 0.60, height)),
        smoothstep(0.0, 0.05, height) * (1.0 - smoothstep(0.75, 1.00, height)),
        smoothstep(0.0, 0.04, height) * (1.0 - smoothstep(0.88, 1.00, height)),
    )


def profile(profile_type, height):
    st, sc, cu, cb = profile_components(height)
    value = max(0.0, min(1.0, profile_type))
    if value < 1.0 / 3.0:
        amount = value * 3.0
        return st * (1.0 - amount) + sc * amount
    if value < 0.5:
        amount = value * 6.0 - 2.0
        return sc * (1.0 - amount) + cu * amount
    amount = max(0.0, value * 3.0 - 2.0)
    return cu * (1.0 - amount) + cb * amount


class CloudProfileContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        text = SHADER.read_text(encoding="utf-8")
        match = re.search(r"\bcloudProfile\s*\([^{}]*\)\s*\{(?P<body>.*?)\n\}", text, re.S)
        if match is None:
            raise AssertionError("cloudProfile definition is missing")
        cls.body = match.group("body")

    def test_shader_has_four_profiles_and_piecewise_interpolation(self):
        for name in ("st", "sc", "cu", "cb"):
            self.assertRegex(self.body, rf"\bfloat\s+{name}\s*=")
        self.assertRegex(self.body, r"if\s*\(\s*type\s*<\s*1\.0\s*/\s*3\.0\s*\)")
        self.assertRegex(self.body, r"if\s*\(\s*type\s*<\s*0\.5\s*\)")
        self.assertRegex(self.body, r"type\s*\*\s*3\.0")
        self.assertRegex(self.body, r"type\s*\*\s*6\.0\s*-\s*2\.0")
        self.assertRegex(self.body, r"type\s*\*\s*3\.0\s*-\s*2\.0")
        self.assertIn("mix(st, sc", self.body)
        self.assertIn("mix(sc, cu", self.body)
        self.assertIn("mix(cu, cb", self.body)

    def test_preset_contract_and_continuity(self):
        # Authored controls are 0=stratus, 0.5=cumulus, 1=cumulonimbus;
        # the internal stratocumulus join is at one third.
        self.assertAlmostEqual(profile(0.0, 0.5), profile_components(0.5)[0])
        self.assertAlmostEqual(profile(0.5, 0.5), profile_components(0.5)[2])
        self.assertAlmostEqual(profile(1.0, 0.5), profile_components(0.5)[3])
        for height in (0.1, 0.5, 0.9):
            left = profile(1.0 / 3.0 - 1e-7, height)
            right = profile(1.0 / 3.0 + 1e-7, height)
            self.assertLess(abs(left - right), 1e-5)
            left = profile(0.5 - 1e-7, height)
            right = profile(0.5 + 1e-7, height)
            self.assertLess(abs(left - right), 1e-5)

    def test_authored_and_legacy_cumulus_anchors(self):
        presets = SHADER.parents[1] / "src/Atmosphere/AtmosphereClouds.cpp"
        preset = presets.read_text(encoding="utf-8").split(
            'name == "fair_weather_cumulus"', 1
        )[1].split("}", 1)[0]
        self.assertRegex(preset, r"low\.type\s*=\s*0\.5f")
        self.assertIn("max(0.0, type * 3.0 - 2.0)", self.body)
        for step in range(101):
            h = step / 100
            self.assertAlmostEqual(profile(0.5, h), profile(2 / 3, h))
        self.assertAlmostEqual(profile(0.5, 0.7), 1.0)

    def test_deep_tower_erosion_cutoff(self):
        text = SHADER.read_text(encoding="utf-8")
        self.assertIn("towerD > 0.0 && inside < 160.0", text)
        self.assertIn("mix(90.0, 60.0, lift)", text)
        self.assertIn("smoothstep(0.0, 70.0, inside - dent)", text)
        for lift in (0, 0.5, 1):
            for bubbles in (0, 0.25, 0.75, 1):
                dent = (1 - bubbles) * (90 - 30 * lift)
                self.assertGreaterEqual(160 - dent, 70)


if __name__ == "__main__":
    unittest.main()
