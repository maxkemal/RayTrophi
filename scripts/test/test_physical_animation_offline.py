"""Offline tests for :mod:`rt_probe_physical_animation_ipc`.

The fake client records calls and supplies deterministic status transitions;
these tests never create a named-pipe handle or start the application.
"""

import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
import unittest
from unittest.mock import patch


TEST_DIR = Path(__file__).resolve().parent
if str(TEST_DIR) not in sys.path:
    sys.path.insert(0, str(TEST_DIR))

import rt_probe_physical_animation_ipc as probe  # noqa: E402
import rt_probe_physical_animation_r07 as robot  # noqa: E402
import rt_probe_physical_animation_death as death  # noqa: E402
import rt_probe_mixamo_trip as trip  # noqa: E402


class FakeIpc:
    def __init__(self, *, existing=False, reject_invalid=False):
        self.configured = existing
        self.reject_invalid = reject_invalid
        self.status_count = 0
        self.calls = []
        self.reset_called = False
        self.closed = False

    def call(self, method, /, **params):
        self.calls.append((method, params))
        if method == "anim.physical.status":
            self.status_count += 1
            if self.configured and self.status_count >= 5:
                return {"configured": True, "state": "balanced",
                        "peak_deg": 0.0, "last_bone": "spine"}
            if self.configured and self.status_count == 4:
                return {"configured": True, "state": "reacting",
                        "peak_deg": 4.0, "last_bone": "spine"}
            return {"configured": self.configured, "state": "balanced",
                    "peak_deg": 0.0, "last_bone": ""}
        if method == "anim.physical.configure":
            self.configured = True
            return {"configured": True}
        if method == "anim.physical.impact":
            return {"accepted": True}
        if method == "anim.physical.reset":
            self.reset_called = True
            self.configured = False
            return {"configured": False}
        raise AssertionError(f"unexpected method: {method}")

    def try_call(self, method, /, **params):
        self.calls.append((method, params))
        return (False, "invalid input") if not self.reject_invalid else (True, {})

    def close(self):
        self.closed = True


def run_probe(fake, *extra):
    argv = ["rt_probe_physical_animation_ipc.py", "--character", "hero",
            "--bone", "spine", "--timeout", "0.1", *extra]
    with patch.object(sys, "argv", argv), patch.object(probe, "RtIpc",
                                                        return_value=fake):
        probe.main()


class PhysicalAnimationProbeTests(unittest.TestCase):
    def test_existing_configuration_is_not_touched(self):
        fake = FakeIpc(existing=True)
        with self.assertRaisesRegex(AssertionError, "refusing"):
            run_probe(fake)
        methods = [method for method, _ in fake.calls]
        self.assertEqual(methods, ["anim.physical.status"])
        self.assertFalse(fake.reset_called)
        self.assertTrue(fake.closed)

    def test_validation_error_resets_only_probe_configuration(self):
        fake = FakeIpc(reject_invalid=True)
        with self.assertRaisesRegex(AssertionError, "unexpectedly accepted"):
            run_probe(fake)
        self.assertTrue(fake.reset_called)
        self.assertTrue(fake.closed)
        self.assertEqual(
            [method for method, _ in fake.calls][-1], "anim.physical.reset")

    def test_success_reaches_reacting_and_settled_states(self):
        fake = FakeIpc()
        run_probe(fake)
        self.assertTrue(fake.reset_called)
        self.assertTrue(fake.closed)
        methods = [method for method, _ in fake.calls]
        self.assertIn("anim.physical.impact", methods)
        self.assertEqual(methods[-1], "anim.physical.reset")


class PhysicalAnimationContractTests(unittest.TestCase):
    @unittest.skipUnless(robot.DEFAULT_PROJECT.exists(), "local Son Sinyal RTP unavailable")
    def test_both_sentry_profiles_match_authored_rigs(self):
        scene = json.loads(robot.DEFAULT_PROJECT.read_text(encoding="utf-8-sig"))
        data = scene["boneData"]
        characters = robot.load_character_ids(robot.DEFAULT_PROJECT)
        for character, entity in zip(characters, robot.SENTRY_ENTITIES):
            profile = robot.robot_profile(character, entity, 0.0)
            self.assertEqual(profile["target"], entity)
            used = set()
            for link in profile["links"]:
                bone = link["bone"]
                self.assertIn(bone, data["weightedBoneNames"])
                self.assertIn(bone, data["boneNameToIndex"])
                self.assertIn(bone, data["boneOffsetMatrices"])
                self.assertNotIn(bone, used)
                if used:
                    self.assertIn(data["boneParents"][bone], used)
                    self.assertAlmostEqual(math.hypot(*link["axis"]), 1.0)
                used.add(bone)
            self.assertIn(f"{character}_head", used)

    def test_mixamo_arm_chains_and_descriptor(self):
        profile = trip.profile("1", 0.0)
        bones = [link["bone"] for link in profile["links"]]
        self.assertEqual(len(set(bones)), len(bones))
        self.assertLessEqual(len(bones), 32)
        for side, arm in zip(("Left", "Right"), profile["arms"], strict=True):
            expected = ["1_mixamorig:" + side + suffix for suffix in ("Arm", "ForeArm", "Hand")]
            self.assertEqual([arm[key] for key in ("shoulder", "elbow", "hand")], expected)
            indices = [bones.index(bone) for bone in expected]
            self.assertEqual(indices, list(range(indices[0], indices[0] + 3)))
        overlay = json.loads((TEST_DIR.parent / "ipc_descriptor_overlay.json").read_text(
            encoding="utf-8"))
        params = overlay["anim.physical.configure"]["params"]
        self.assertEqual(params["arms"]["type"], "array")
        self.assertFalse(set(profile) - set(params))

    def test_death_measurement_excludes_whole_body_motion(self):
        base = (0, -1, 0, 4, 1, 0, 0, 3, 0, 0, 1, -2, 0, 0, 0, 1)
        local = (1, 0, 0, 0, 0, 0, -1, 1, 0, 1, 0, 0, 0, 0, 0, 1)
        world = death._mul(base, local)
        self.assertEqual(death._mul(death._inverse_affine(base), world), local)
        self.assertIsNone(death._inverse_affine([0] * 16))

    def test_fall_clock_rejects_drift_and_wrap(self):
        trip.assert_frozen_animation([{"time": 0.7}, {"time": 0.7}])
        for clocks in ([], [0.5, 0.6], [1.41, 0.02]):
            with self.assertRaises(AssertionError):
                trip.assert_frozen_animation([{"time": t} for t in clocks])

    def test_project_and_filter_registrations(self):
        root = robot.ROOT / "RayTrophiStudio"
        for host in ("Studio", "Player"):
            for suffix in ("", ".filters"):
                project = root / f"RayTrophi{host}.vcxproj{suffix}"
                sources = [item.get("Include", "").replace("\\", "/")
                           for item in ET.parse(project).iterfind(".//{*}ClCompile")]
                for unit in ("PhysicalPose", "PhysicalAnimation", "PhysicalBalance",
                             "PhysicalFall", "RtApiPhysicalAnimation", "RtIpcPhysicalAnimation",
                             "RtPythonPhysicalAnimation"):
                    expected = int(host == "Studio" or not unit.startswith("RtPython"))
                    count = sum(path.endswith("/" + unit + ".cpp") for path in sources)
                    self.assertEqual(count, expected, (project, unit))

    def test_spring_reference_at_common_sample_times(self):
        # Analytical reference for the live pose regression. This test does
        # not load the native runtime or assume a particular frame cadence.
        w = 2 * math.pi * 3.5
        for sign in (-1, 1):
            initial = sign * 0.5 * 18 * math.e * w
            for rate in (30, 60, 120):
                dt = 1 / rate
                angle, speed = 0, initial
                for frame in range(1, rate + 1):
                    b = speed + w * angle
                    angle = (angle + b * dt) * math.exp(-w * dt)
                    speed = (speed - w * b * dt) * math.exp(-w * dt)
                    t = frame * dt
                    self.assertAlmostEqual(angle, initial * t * math.exp(-w * t))
                    self.assertLessEqual(abs(angle), 9.0)
                self.assertLess(abs(angle), .001)


if __name__ == "__main__":
    unittest.main()
