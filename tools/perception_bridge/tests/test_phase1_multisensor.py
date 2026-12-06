import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

_BRIDGE_DIR = Path(__file__).resolve().parents[1]
if str(_BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(_BRIDGE_DIR))

_PRELOADED_CV2 = "cv2" in sys.modules
_PRELOADED_MEDIAPIPE = "mediapipe" in sys.modules

import schema
import multisensor


class Phase1MultisensorTests(unittest.TestCase):
    def test_cross_platform_import_safety(self):
        expected_exports = (
            "PinholeIntrinsics",
            "CameraRigEntry",
            "RoomBounds",
            "RoomRig",
            "look_at_extrinsics",
            "SensorFrame",
            "PersonObservation",
            "CameraObservation",
            "StreamConfig",
            "SensorAdapter",
            "PoseEstimator",
            "OpenCvRgbAdapter",
            "default_kiosk_rig",
            "SyntheticNoiseConfig",
            "SyntheticRigProducer",
            "SyntheticSensorAdapter",
        )
        for name in expected_exports:
            self.assertTrue(hasattr(multisensor, name), f"missing export: {name}")

        if not _PRELOADED_CV2:
            self.assertNotIn("cv2", sys.modules)
        if not _PRELOADED_MEDIAPIPE:
            self.assertNotIn("mediapipe", sys.modules)

        probe_script = (
            "import sys\n"
            f"sys.path.insert(0, {str(_BRIDGE_DIR)!r})\n"
            "import multisensor\n"
            "import multisensor.rig_schema\n"
            "import multisensor.sensor_adapter\n"
            "import multisensor.synthetic\n"
            "assert 'cv2' not in sys.modules, 'cv2 imported unexpectedly'\n"
            "assert 'mediapipe' not in sys.modules, 'mediapipe imported unexpectedly'\n"
        )
        res = subprocess.run(
            [sys.executable, "-c", probe_script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr or res.stdout)

        blocked_script = (
            "import sys\n"
            "sys.modules['cv2'] = None\n"
            "sys.modules['mediapipe'] = None\n"
            f"sys.path.insert(0, {str(_BRIDGE_DIR)!r})\n"
            "import multisensor\n"
            "rig = multisensor.default_kiosk_rig(2)\n"
            "assert len(rig.cameras) == 2\n"
        )
        res_blocked = subprocess.run(
            [sys.executable, "-c", blocked_script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_blocked.returncode, 0, msg=res_blocked.stderr or res_blocked.stdout)

    def test_pinhole_project_unproject_roundtrip(self):
        intr = multisensor.PinholeIntrinsics(
            width=1280,
            height=720,
            fx=900.0,
            fy=910.0,
            cx=640.0,
            cy=360.0,
            dist_coeffs=(0.0, 0.0, 0.0, 0.0, 0.0),
        )
        self.assertEqual(intr.project((0.0, 0.0, 2.5)), (640.0, 360.0))

        test_points = (
            (0.0, 0.0, 2.5),
            (0.6, -0.35, 2.4),
            (-1.2, 0.8, 3.5),
            (0.15, 0.25, 0.8),
        )
        for pt in test_points:
            uv = intr.project(pt)
            self.assertIsNotNone(uv)
            pt_back = intr.unproject_depth(uv[0], uv[1], pt[2])
            np.testing.assert_allclose(pt_back, pt, atol=1e-7)

            ray = intr.unproject_ray(uv[0], uv[1])
            self.assertAlmostEqual(float(np.linalg.norm(ray)), 1.0, delta=1e-7)
            self.assertGreater(float(ray[2]), 0.0)
            scaled = ray * (pt[2] / float(ray[2]))
            np.testing.assert_allclose(scaled, pt, atol=1e-7)
            uv_from_ray = intr.project(ray)
            self.assertIsNotNone(uv_from_ray)
            np.testing.assert_allclose(uv_from_ray, uv, atol=1e-7)

        self.assertTrue(intr.in_frame(0.0, 0.0))
        self.assertTrue(intr.in_frame(640.0, 360.0))
        self.assertTrue(intr.in_frame(1279.5, 719.5))
        self.assertFalse(intr.in_frame(-0.1, 100.0))
        self.assertFalse(intr.in_frame(1280.0, 100.0))
        self.assertFalse(intr.in_frame(100.0, -0.1))
        self.assertFalse(intr.in_frame(100.0, 720.0))
        self.assertFalse(intr.in_frame(float("nan"), 100.0))

        self.assertIsNone(intr.project((0.0, 0.0, 0.0)))
        self.assertIsNone(intr.project((0.1, 0.2, -0.5)))
        self.assertIsNone(intr.project((0.0, 0.0, -1e-9)))

        intr_rt = multisensor.PinholeIntrinsics.from_dict(intr.to_dict())
        self.assertEqual(intr_rt, intr)

        invalid_kwargs = (
            {"width": 0},
            {"width": -640},
            {"height": 0},
            {"height": -480},
            {"width": True},
            {"height": False},
            {"fx": 0.0},
            {"fx": -900.0},
            {"fy": 0.0},
            {"fy": -910.0},
            {"fx": float("nan")},
            {"fy": float("inf")},
            {"cx": float("nan")},
            {"cy": float("-inf")},
        )
        base = dict(width=1280, height=720, fx=900.0, fy=910.0, cx=640.0, cy=360.0)
        for bad in invalid_kwargs:
            params = {**base, **bad}
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    multisensor.PinholeIntrinsics(**params)

    def test_look_at_extrinsics_and_transforms(self):
        intr = multisensor.PinholeIntrinsics(640, 480, 500.0, 500.0, 320.0, 240.0)
        cases = (
            ((0.0, 2.0, 4.2), (0.0, 0.9, 1.5)),
            ((-2.5, 1.8, 3.1), (0.4, 0.8, 1.2)),
            ((2.2, 2.6, -1.8), (-0.5, 0.5, 0.7)),
        )
        for idx, (pos, target) in enumerate(cases):
            extr = multisensor.look_at_extrinsics(pos, target)
            self.assertEqual(extr.shape, (4, 4))
            np.testing.assert_allclose(extr[3], [0.0, 0.0, 0.0, 1.0], atol=1e-7)

            rot = extr[:3, :3]
            np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-7)
            self.assertAlmostEqual(float(np.linalg.det(rot)), 1.0, delta=1e-7)

            expected_z = np.asarray(target, dtype=np.float64) - np.asarray(pos, dtype=np.float64)
            dist = float(np.linalg.norm(expected_z))
            expected_z /= dist
            np.testing.assert_allclose(rot[:, 2], expected_z, atol=1e-7)

            entry = multisensor.CameraRigEntry(
                camera_id=f"cam_{idx}",
                kind="rgbd",
                intrinsics=intr,
                extrinsics_room=extr,
            )
            np.testing.assert_allclose(entry.camera_center_room(), pos, atol=1e-7)
            np.testing.assert_allclose(entry.room_to_camera(pos), [0.0, 0.0, 0.0], atol=1e-7)
            np.testing.assert_allclose(entry.room_to_camera(target), [0.0, 0.0, dist], atol=1e-7)

            z_dir_room = entry.camera_to_room((0.0, 0.0, 1.0)) - entry.camera_center_room()
            np.testing.assert_allclose(z_dir_room, expected_z, atol=1e-7)

            r2c_mat = entry.room_to_camera_matrix()
            np.testing.assert_allclose(r2c_mat @ extr, np.eye(4), atol=1e-7)

            for pt in ((1.2, 0.7, -0.4), (-0.8, 1.5, 2.3), (0.0, 0.0, 0.0)):
                pt_cam = entry.room_to_camera(pt)
                pt_room_rt = entry.camera_to_room(pt_cam)
                np.testing.assert_allclose(pt_room_rt, pt, atol=1e-7)

                pt_hom = r2c_mat @ np.array([pt[0], pt[1], pt[2], 1.0], dtype=np.float64)
                np.testing.assert_allclose(pt_hom[:3], pt_cam, atol=1e-7)

                pt_room = entry.camera_to_room(pt)
                pt_cam_rt = entry.room_to_camera(pt_room)
                np.testing.assert_allclose(pt_cam_rt, pt, atol=1e-7)

    def test_room_rig_validation_and_json_roundtrip(self):
        intr = multisensor.PinholeIntrinsics(1280, 720, 700.0, 700.0, 640.0, 360.0)
        extr0 = multisensor.look_at_extrinsics((0.0, 2.0, 4.0), (0.0, 0.9, 1.5))
        extr1 = multisensor.look_at_extrinsics((-2.5, 2.0, 3.0), (0.0, 0.9, 1.5))
        extr2 = multisensor.look_at_extrinsics((2.5, 2.0, 3.0), (0.0, 0.9, 1.5))

        cam0 = multisensor.CameraRigEntry("cam_front", "rgbd", intr, extr0, rotation_deg=0, enabled=True)
        cam1 = multisensor.CameraRigEntry("cam_left", "rgb", intr, extr1, rotation_deg=90, enabled=True)
        cam2 = multisensor.CameraRigEntry("cam_right", "rgb", intr, extr2, rotation_deg=180, enabled=False)
        bounds = multisensor.RoomBounds(-2.0, 2.0, 0.0, 3.0)

        self.assertTrue(bounds.contains(0.0, 1.5, margin=0.5))
        self.assertTrue(bounds.contains(-2.4, 3.4, margin=0.5))
        self.assertFalse(bounds.contains(-2.6, 1.5, margin=0.5))
        self.assertFalse(bounds.contains(2.1, 1.5, margin=0.0))

        rig = multisensor.RoomRig(
            cameras=[cam0, cam1, cam2],
            hero_camera_id="cam_front",
            room_bounds=bounds,
        )
        self.assertEqual([c.camera_id for c in rig.enabled_cameras()], ["cam_front", "cam_left"])
        self.assertEqual(rig.hero_camera().camera_id, "cam_front")
        self.assertEqual(rig.camera("cam_left").rotation_deg, 90)

        with tempfile.TemporaryDirectory() as tmpdir:
            rig_path = Path(tmpdir) / "room_rig.json"
            rig.save_json(rig_path)
            raw = json.loads(rig_path.read_text(encoding="utf-8"))
            self.assertEqual(raw["schema_version"], "room_rig.v1")
            loaded = multisensor.RoomRig.load_json(rig_path)
            self.assertEqual(loaded.to_dict(), rig.to_dict())
            self.assertEqual(loaded.hero_camera().camera_id, "cam_front")
            self.assertEqual(loaded.room_bounds, bounds)

        # Reject 0 cameras
        with self.assertRaises(ValueError):
            multisensor.RoomRig(cameras=[], hero_camera_id="cam_front", room_bounds=bounds)

        # Reject 5 cameras
        five_cams = [
            multisensor.CameraRigEntry(f"cam_{i}", "rgb", intr, extr0)
            for i in range(5)
        ]
        with self.assertRaises(ValueError):
            multisensor.RoomRig(cameras=five_cams, hero_camera_id="cam_0", room_bounds=bounds)

        # Reject duplicate IDs
        dup_cams = [
            multisensor.CameraRigEntry("cam_dup", "rgb", intr, extr0),
            multisensor.CameraRigEntry("cam_dup", "rgbd", intr, extr1),
        ]
        with self.assertRaises(ValueError):
            multisensor.RoomRig(cameras=dup_cams, hero_camera_id="cam_dup", room_bounds=bounds)

        # Reject missing hero_camera_id
        with self.assertRaises(ValueError):
            multisensor.RoomRig(cameras=[cam0, cam1], hero_camera_id="missing_cam", room_bounds=bounds)

        # Reject invalid kind
        with self.assertRaises(ValueError):
            multisensor.CameraRigEntry("cam_bad_kind", "lidar", intr, extr0)

        # Reject invalid rotation_deg
        for bad_rot in (45, -90, 360, True):
            with self.subTest(bad_rot=bad_rot):
                with self.assertRaises(ValueError):
                    multisensor.CameraRigEntry("cam_bad_rot", "rgb", intr, extr0, rotation_deg=bad_rot)

        # Reject non-orthonormal extrinsics
        scaled = np.eye(4, dtype=np.float64)
        scaled[0, 0] = 2.0
        with self.assertRaises(ValueError):
            multisensor.CameraRigEntry("cam_scaled", "rgb", intr, scaled)

        sheared = np.eye(4, dtype=np.float64)
        sheared[0, 1] = 0.5
        with self.assertRaises(ValueError):
            multisensor.CameraRigEntry("cam_sheared", "rgb", intr, sheared)

        # Reject det == -1 reflection extrinsics
        reflection = np.eye(4, dtype=np.float64)
        reflection[0, 0] = -1.0
        with self.assertRaises(ValueError):
            multisensor.CameraRigEntry("cam_reflect", "rgb", intr, reflection)

    def test_synthetic_rig_producer_noiseless_all_topologies(self):
        topologies = (
            (1, ["rgb"]),
            (1, ["rgbd"]),
            (2, ["rgb", "rgb"]),
            (2, ["rgbd", "rgbd"]),
            (4, ["rgbd", "rgb", "rgbd", "rgb"]),
        )
        frames = (0, 15, 45)
        canonical_joints = set(schema.JOINTS)

        for camera_count, kinds in topologies:
            rig = multisensor.default_kiosk_rig(camera_count=camera_count, kinds=kinds)
            for child_count in (4, 10):
                producer = multisensor.SyntheticRigProducer(rig=rig, child_count=child_count)
                for frame_idx in frames:
                    with self.subTest(
                        camera_count=camera_count,
                        kinds=kinds,
                        child_count=child_count,
                        frame_idx=frame_idx,
                    ):
                        gt, observations = producer.step(frame_idx)
                        schema.validate_pose(gt)
                        self.assertEqual(len(gt["persons"]), child_count)
                        gt_by_id = {p["id"]: p for p in gt["persons"]}

                        self.assertEqual(len(observations), camera_count)
                        obs_by_cam = {obs.camera_id: obs for obs in observations}
                        self.assertEqual(
                            set(obs_by_cam.keys()),
                            {entry.camera_id for entry in rig.enabled_cameras()},
                        )

                        for entry in rig.enabled_cameras():
                            obs = obs_by_cam[entry.camera_id]
                            self.assertEqual(obs.kind, entry.kind)
                            self.assertEqual(obs.frame_index, frame_idx)
                            self.assertEqual(len(obs.persons), child_count)

                            for person_obs in obs.persons:
                                self.assertIn(person_obs.local_id, gt_by_id)
                                gt_person = gt_by_id[person_obs.local_id]
                                self.assertEqual(set(person_obs.joints_2d.keys()), canonical_joints)
                                if entry.kind == "rgbd":
                                    self.assertIsNotNone(person_obs.joints_3d_room)
                                    self.assertEqual(
                                        set(person_obs.joints_3d_room.keys()),
                                        canonical_joints,
                                    )
                                else:
                                    self.assertIsNone(person_obs.joints_3d_room)

                                visible_count = 0
                                for jname in schema.JOINTS:
                                    u, v, conf = person_obs.joints_2d[jname]
                                    if conf <= 0.0:
                                        continue
                                    visible_count += 1
                                    gt_xyz = gt_person["joints"][jname][:3]
                                    expected_uv = entry.intrinsics.project(
                                        entry.room_to_camera(gt_xyz)
                                    )
                                    self.assertIsNotNone(expected_uv)
                                    self.assertLess(abs(u - expected_uv[0]), 1e-6)
                                    self.assertLess(abs(v - expected_uv[1]), 1e-6)

                                    if entry.kind == "rgbd":
                                        j3d = person_obs.joints_3d_room[jname]
                                        err_m = math.sqrt(
                                            (j3d[0] - gt_xyz[0]) ** 2
                                            + (j3d[1] - gt_xyz[1]) ** 2
                                            + (j3d[2] - gt_xyz[2]) ** 2
                                        )
                                        self.assertLess(err_m, 1e-6)

                                self.assertGreater(visible_count, 0)

    def test_synthetic_rig_producer_noise_occlusion_and_determinism(self):
        rig = multisensor.default_kiosk_rig(
            camera_count=4,
            kinds=["rgbd", "rgb", "rgbd", "rgb"],
        )
        noise_a = multisensor.SyntheticNoiseConfig(
            pixel_sigma=2.0,
            depth_sigma_m=0.03,
            occlusion_prob=0.25,
            camera_drop_prob=0.2,
            seed=42,
        )
        noise_b = multisensor.SyntheticNoiseConfig(
            pixel_sigma=2.0,
            depth_sigma_m=0.03,
            occlusion_prob=0.25,
            camera_drop_prob=0.2,
            seed=42,
        )
        prod_a = multisensor.SyntheticRigProducer(rig=rig, child_count=4, noise=noise_a, child_seed=417)
        prod_b = multisensor.SyntheticRigProducer(rig=rig, child_count=4, noise=noise_b, child_seed=417)

        occluded_joints = 0
        dropped_camera_frames = 0
        for frame_idx in range(60):
            gt_a, obs_a = prod_a.step(frame_idx)
            gt_b, obs_b = prod_b.step(frame_idx)

            self.assertEqual(gt_a, gt_b)
            self.assertEqual(obs_a, obs_b)

            if len(obs_a) < len(rig.enabled_cameras()):
                dropped_camera_frames += 1

            for cam_obs in obs_a:
                for person in cam_obs.persons:
                    self.assertTrue(math.isfinite(person.confidence))
                    if person.bbox is not None:
                        self.assertTrue(all(math.isfinite(v) for v in person.bbox))
                    for jname in schema.JOINTS:
                        u, v, conf = person.joints_2d[jname]
                        self.assertTrue(math.isfinite(u))
                        self.assertTrue(math.isfinite(v))
                        self.assertTrue(math.isfinite(conf))
                        if conf == 0.0:
                            occluded_joints += 1
                        if person.joints_3d_room is not None:
                            x, y, z, c3 = person.joints_3d_room[jname]
                            self.assertTrue(all(math.isfinite(val) for val in (x, y, z, c3)))
                            if conf == 0.0:
                                self.assertEqual(c3, 0.0)

        self.assertGreater(occluded_joints, 0)
        self.assertGreater(dropped_camera_frames, 0)

    def test_synthetic_sensor_adapter_lifecycle(self):
        rig = multisensor.default_kiosk_rig(camera_count=2, kinds=["rgbd", "rgb"])

        for entry, allocate in ((rig.camera("cam_front"), False), (rig.camera("cam_front"), True), (rig.camera("cam_left"), True)):
            adapter = multisensor.SyntheticSensorAdapter(
                entry,
                fps=30,
                max_frames=5,
                allocate_arrays=allocate,
            )
            with self.assertRaises(RuntimeError):
                adapter.read()

            self.assertEqual(adapter.camera_id, entry.camera_id)
            self.assertEqual(adapter.kind, entry.kind)

            frames = []
            with adapter as opened:
                self.assertIs(opened, adapter)
                while True:
                    frame = opened.read()
                    if frame is None:
                        break
                    self.assertIsInstance(frame, multisensor.SensorFrame)
                    frames.append(frame)
                self.assertIsNone(opened.read())

            self.assertEqual(len(frames), 5)
            for idx, frame in enumerate(frames):
                self.assertEqual(frame.camera_id, entry.camera_id)
                self.assertEqual(frame.frame_index, idx)
                self.assertEqual(frame.intrinsics, entry.intrinsics)
                np.testing.assert_allclose(frame.extrinsics_room, entry.extrinsics_room)
                if idx > 0:
                    self.assertGreater(frame.timestamp_ns, frames[idx - 1].timestamp_ns)
                if allocate:
                    self.assertIsNotNone(frame.rgb)
                    self.assertEqual(frame.rgb.shape, (entry.intrinsics.height, entry.intrinsics.width, 3))
                    self.assertEqual(frame.rgb.dtype, np.uint8)
                    if entry.kind == "rgbd":
                        self.assertIsNotNone(frame.depth_m)
                        self.assertEqual(frame.depth_m.shape, (entry.intrinsics.height, entry.intrinsics.width))
                        self.assertEqual(frame.depth_m.dtype, np.float32)
                    else:
                        self.assertIsNone(frame.depth_m)
                else:
                    self.assertIsNone(frame.rgb)
                    self.assertIsNone(frame.depth_m)

            with self.assertRaises(RuntimeError):
                adapter.read()
            adapter.close()


if __name__ == "__main__":
    unittest.main()
