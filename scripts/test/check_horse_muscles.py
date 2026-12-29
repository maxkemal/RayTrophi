"""Offline checks for the horse muscle pose prototype.

This deliberately exercises the Python reference path only; no Studio, Player, or
Windows build is required.  Matrices use the same column-vector affine convention as
``body_viewer`` (the last column is the translation).
"""

import copy
import json
import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/character"))

import body_cage as bc  # noqa: E402
import body_viewer as bv  # noqa: E402
import muscle_pose  # noqa: E402
import rig_motion as rm  # noqa: E402


BODY_PATH = rm.ASSETS / "bodies/horse.json"
RIG_PATH = rm.ASSETS / "rigs/horse.json"
PROFILE_PATH = rm.ASSETS / "tissues/horse.json"


class HorseMuscleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body = json.loads(BODY_PATH.read_text(encoding="utf-8"))
        cls.rig = bv.Recorder(json.loads(RIG_PATH.read_text(encoding="utf-8")))
        cls.mesh = bc.make(cls.rig, cls.body)
        cls.profile = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
        cls.pose = muscle_pose.MusclePose(cls.rig, cls.body, cls.mesh, cls.profile)
        cls.rest_matrices = np.zeros((len(cls.rig.names), 3, 4), dtype=float)
        cls.rest_matrices[:, :, :3] = np.eye(3)
        cls.rest_points = np.asarray(cls.mesh["points"], dtype=float)
        cls.frames = {}
        for gait_name in ("walk", "trot", "gallop", "sprint"):
            cls.rig.log = {}
            frames = rm.measure(cls.rig, cls.rig.motions["gaits"][gait_name], 48)[0]
            cls.frames[gait_name] = [bv.matrices(cls.rig, cls.rig.log[id(frame)])
                                     for frame in frames]

    def test_identity_is_rest_mesh(self):
        np.testing.assert_allclose(self.pose.apply(self.rest_matrices), self.rest_points, atol=1e-10)
        np.testing.assert_allclose(self.pose.coefficients(self.rest_matrices), 0.0, atol=1e-10)

    def test_global_rigid_transform_preserves_offsets(self):
        theta = np.radians(23.0)
        rotation = np.array([[np.cos(theta), 0.0, -np.sin(theta)],
                             [0.0, 1.0, 0.0],
                             [np.sin(theta), 0.0, np.cos(theta)]])
        # A common world transform must not change the pre-skin displacement.
        pose = self.frames["trot"][7]
        transform = rotation @ pose
        transform[:, :, 3] += np.array([1.2, -0.35, 0.8])
        np.testing.assert_allclose(self.pose.apply(transform), self.pose.apply(pose), atol=1e-12)

    def test_viewer_targets_reproduce_reference(self):
        targets = list(self.pose.targets())
        for frames in self.frames.values():
            frame = frames[12]
            result = self.rest_points.copy()
            for w, t in zip(self.pose.coefficients(frame).round(6), targets):
                result[t["ids"]] += w * t["dp"].astype("f4")
            np.testing.assert_allclose(result, self.pose.apply(frame), rtol=0, atol=1e-7)

    def test_gaits_produce_bilateral_activity(self):
        activity = np.concatenate([self.pose.coefficients(frame) for frames in self.frames.values()
                                   for frame in frames])
        self.assertGreater(float(np.max(np.abs(activity))), 1e-5)
        self.assertTrue(np.all(np.ptp(activity, axis=0) > 1e-5))
        # Coefficients are [left, right] for every driver, so at least one frame
        # must retain the expected asymmetry of a four-beat motion.
        pairs = np.asarray([self.pose.coefficients(frame) for frame in self.frames["walk"]])
        self.assertTrue(np.any(np.abs(pairs[:, 0::2] - pairs[:, 1::2]) > 1e-6))

    def test_displacement_budget_and_repeatability(self):
        maxima = []
        for gait, frames in self.frames.items():
            self.assertEqual(len(frames), 48)
            for frame in frames:
                a = self.pose.apply(frame)
                maxima.append(float(np.max(np.linalg.norm(a - self.rest_points, axis=1)) * 1000.0))
                np.testing.assert_allclose(a, self.pose.apply(frame), atol=1e-12)
            print(gait, "peak mm", round(max(maxima[-48:]), 3))
        self.assertLessEqual(max(maxima), 25.0 + 1e-6)

    def test_invalid_attachment_rejected(self):
        bad = copy.deepcopy(self.profile)
        bad["drivers"][0]["origin"] = "not_a_rig_attachment"
        with self.assertRaises(ValueError):
            muscle_pose.MusclePose(self.rig, self.body, self.mesh, bad)

    def test_skinned_volume_and_surface_difference(self):
        # Use the same four skin weights and diagonal as the WebGL viewer.
        weights = self.mesh["weights"]
        ids = np.argsort(-weights, axis=1)[:, :4]
        influences = np.take_along_axis(weights, ids, axis=1)
        np.testing.assert_allclose(influences.sum(axis=1), 1)
        quads = np.array(self.mesh["faces"])
        tris = np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])

        def volume(points):
            cross = np.cross(points[tris[:, 1]], points[tris[:, 2]])
            return np.einsum("ij,ij->", points[tris[:, 0]], cross) / 6

        full = volume(self.rest_points)
        clips = self.frames.copy()
        kick = bv.clips(self.rig, ["kick"])["kick"]
        clips["kick"] = [bv.matrices(self.rig, f) for f in kick["frames"]]
        for name, frames in clips.items():
            rows = []
            for frame in frames:
                transforms = np.einsum("ij,ijkl->ikl", influences, frame[ids])

                def skin(points):
                    return (np.einsum("ijk,ik->ij", transforms[:, :, :3], points)
                            + transforms[:, :, 3])

                base = skin(self.rest_points)
                active = skin(self.pose.apply(frame))
                peak = np.max(np.linalg.norm(active - base, axis=1)) * 1000
                rows.append((volume(base) / full, volume(active) / full, peak))
            off, on, mm = np.array(rows).T
            self.assertTrue(np.isfinite(rows).all())
            self.assertLess(np.max(np.abs(on - off)), .005)
            self.assertGreater(mm.max(), 1.)
            self.assertLessEqual(mm.max(), 25.)
            print(f"{name} frames={len(rows)} min volume={off.min():.5f}/{on.min():.5f}"
                  f" peak skinned={mm.max():.3f} mm")

    def test_duplicate_driver_name_rejected(self):
        bad = copy.deepcopy(self.profile)
        bad["drivers"].append(copy.deepcopy(bad["drivers"][0]))
        with self.assertRaises(ValueError):
            muscle_pose.MusclePose(self.rig, self.body, self.mesh, bad)


def main():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(HorseMuscleTests)
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        test = HorseMuscleTests
        print("PASS horse muscles: 4 gaits x 48 frames, identity, rigid transform, bilateral activity")
        print("metrics drivers=%d vertices=%d max_displacement_mm<=25" %
              (len(test.profile["drivers"]), len(test.rest_points)))
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
