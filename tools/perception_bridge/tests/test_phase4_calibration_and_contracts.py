from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

_BRIDGE_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _BRIDGE_DIR.parents[1]
if str(_BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(_BRIDGE_DIR))

from multisensor import (
    CameraRigEntry,
    RoomRig,
    calibrate_camera_from_correspondences,
    calibrate_rig_from_observations,
    default_kiosk_rig,
)


def _project_room_points(cam: CameraRigEntry, points_room: np.ndarray) -> np.ndarray:
    pixels = []
    for pt in points_room:
        pt_cam = cam.room_to_camera(pt)
        uv = cam.intrinsics.project(pt_cam)
        if uv is None:
            raise AssertionError(f"Point {pt.tolist()} projected behind camera {cam.camera_id}")
        pixels.append(uv)
    return np.asarray(pixels, dtype=np.float64)


def _noncoplanar_room_points() -> np.ndarray:
    return np.array(
        [
            [-1.4, 0.15, 0.5],
            [1.3, 0.25, 0.6],
            [-1.1, 1.45, 0.8],
            [1.2, 1.50, 0.9],
            [-0.8, 0.40, 1.3],
            [0.9, 1.15, 1.4],
            [0.0, 0.75, 1.6],
            [-1.3, 1.25, 1.9],
            [1.4, 0.35, 2.0],
            [-0.5, 1.55, 2.2],
            [0.6, 0.20, 2.4],
            [0.1, 1.35, 2.5],
            [-1.2, 0.90, 2.55],
            [1.1, 0.85, 1.1],
            [-0.2, 0.25, 1.8],
            [0.4, 1.40, 0.55],
        ],
        dtype=np.float64,
    )


class Phase4CalibrationAndContractsTests(unittest.TestCase):
    def test_calibrate_camera_noiseless_noncoplanar_and_coplanar(self):
        rig = default_kiosk_rig(2)
        cam_left = rig.camera("cam_left")
        gt_center = cam_left.camera_center_room()
        gt_rot = cam_left.extrinsics_room[:3, :3]

        # Test A: general non-coplanar 3D room points (>= 10)
        pts_3d = _noncoplanar_room_points()[:12]
        self.assertGreaterEqual(len(pts_3d), 10)
        self.assertTrue(np.all((pts_3d[:, 0] >= -1.5) & (pts_3d[:, 0] <= 1.5)))
        self.assertTrue(np.all((pts_3d[:, 1] >= 0.1) & (pts_3d[:, 1] <= 1.6)))
        self.assertTrue(np.all((pts_3d[:, 2] >= 0.4) & (pts_3d[:, 2] <= 2.6)))

        px_3d = _project_room_points(cam_left, pts_3d)
        est_extrinsics, rmse_px = calibrate_camera_from_correspondences(
            pts_3d, px_3d, cam_left.intrinsics
        )
        self.assertLess(rmse_px, 1e-4)
        self.assertLess(float(np.linalg.norm(est_extrinsics[:3, 3] - gt_center)), 1e-4)
        self.assertLess(
            float(np.linalg.norm(est_extrinsics[:3, :3] - gt_rot, ord="fro")),
            1e-4,
        )

        # Test B: coplanar floor corners on y = 0.0 (4 corners and 6 floor points)
        floor_corners_4 = np.array(
            [
                [-1.4, 0.0, 0.4],
                [1.4, 0.0, 0.4],
                [1.4, 0.0, 2.6],
                [-1.4, 0.0, 2.6],
            ],
            dtype=np.float64,
        )
        floor_points_6 = np.vstack(
            [
                floor_corners_4,
                np.array([[0.0, 0.0, 1.4], [0.7, 0.0, 2.0]], dtype=np.float64),
            ]
        )
        for floor_pts in (floor_corners_4, floor_points_6):
            px_floor = _project_room_points(cam_left, floor_pts)
            est_floor_extrinsics, floor_rmse_px = calibrate_camera_from_correspondences(
                floor_pts, px_floor, cam_left.intrinsics
            )
            self.assertLess(floor_rmse_px, 1e-4)
            self.assertLess(
                float(np.linalg.norm(est_floor_extrinsics[:3, 3] - gt_center)),
                1e-4,
            )

    def test_calibrate_rig_2_and_4_cameras_noisy(self):
        pts_3d = _noncoplanar_room_points()
        self.assertEqual(len(pts_3d), 16)

        for camera_count in (2, 4):
            gt_rig = default_kiosk_rig(camera_count)
            rng = np.random.default_rng(123)
            camera_specs = []
            correspondences_by_cam = {}

            for cam in gt_rig.cameras:
                clean_px = _project_room_points(cam, pts_3d)
                noisy_px = clean_px + rng.normal(0.0, 1.0, size=clean_px.shape)
                camera_specs.append(
                    {
                        "camera_id": cam.camera_id,
                        "kind": cam.kind,
                        "intrinsics": cam.intrinsics,
                        "rotation_deg": cam.rotation_deg,
                        "enabled": cam.enabled,
                    }
                )
                correspondences_by_cam[cam.camera_id] = (pts_3d, noisy_px)

            cal_rig, rmse_by_cam = calibrate_rig_from_observations(
                camera_specs=camera_specs,
                correspondences_by_cam=correspondences_by_cam,
                hero_camera_id=gt_rig.hero_camera_id,
                room_bounds=gt_rig.room_bounds,
            )

            self.assertEqual(len(cal_rig.cameras), camera_count)
            for gt_cam in gt_rig.cameras:
                cam_id = gt_cam.camera_id
                self.assertIn(cam_id, rmse_by_cam)
                self.assertLess(rmse_by_cam[cam_id], 2.5)
                cal_cam = cal_rig.camera(cam_id)
                center_err = float(
                    np.linalg.norm(cal_cam.camera_center_room() - gt_cam.camera_center_room())
                )
                self.assertLess(center_err, 0.05)

            with tempfile.TemporaryDirectory() as tmp_dir:
                rig_path = Path(tmp_dir) / f"rig_{camera_count}.json"
                cal_rig.save_json(rig_path)
                loaded_rig = RoomRig.load_json(rig_path)

                self.assertEqual(loaded_rig.hero_camera_id, cal_rig.hero_camera_id)
                self.assertEqual(loaded_rig.room_bounds, cal_rig.room_bounds)
                self.assertEqual(len(loaded_rig.cameras), len(cal_rig.cameras))
                for orig_cam, round_cam in zip(cal_rig.cameras, loaded_rig.cameras):
                    self.assertEqual(round_cam.camera_id, orig_cam.camera_id)
                    self.assertEqual(round_cam.kind, orig_cam.kind)
                    self.assertEqual(round_cam.intrinsics, orig_cam.intrinsics)
                    self.assertEqual(round_cam.rotation_deg, orig_cam.rotation_deg)
                    self.assertEqual(round_cam.enabled, orig_cam.enabled)
                    np.testing.assert_allclose(
                        round_cam.extrinsics_room,
                        orig_cam.extrinsics_room,
                        atol=1e-12,
                    )

    def test_cross_platform_import_safety_calibration(self):
        script = (
            "import sys\n"
            "import numpy as np\n"
            "sys.modules['cv2'] = None\n"
            f"sys.path.insert(0, {str(_BRIDGE_DIR)!r})\n"
            "import multisensor\n"
            "import multisensor.calibration_rig as cal\n"
            "rig = multisensor.default_kiosk_rig(2)\n"
            "cam = rig.camera('cam_left')\n"
            "pts = np.array([\n"
            "    [-1.2, 0.2, 0.6], [1.1, 0.3, 0.7], [-0.9, 1.4, 0.9], [1.0, 1.3, 1.1],\n"
            "    [-0.7, 0.5, 1.6], [0.8, 1.1, 1.8], [0.0, 0.8, 2.2], [-1.1, 1.2, 2.4],\n"
            "    [1.2, 0.4, 2.5], [0.2, 1.5, 1.4],\n"
            "], dtype=np.float64)\n"
            "px = np.array([cam.intrinsics.project(cam.room_to_camera(p)) for p in pts], dtype=np.float64)\n"
            "ext, rmse = cal.calibrate_camera_from_correspondences(pts, px, cam.intrinsics)\n"
            "assert rmse < 1e-4, f'unexpected rmse: {rmse}'\n"
            "assert np.linalg.norm(ext[:3, 3] - cam.camera_center_room()) < 1e-4\n"
        )
        res = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr or res.stdout)

    def test_cpp_perception_contracts_and_game_boundary(self):
        rel_paths = (
            "RayTrophiStudio/source/include/Input/PerceptionState.h",
            "RayTrophiStudio/source/src/Input/PerceptionState.cpp",
            "RayTrophiStudio/source/include/Api/RtApiBodyPose.h",
            "RayTrophiStudio/source/src/Api/RtApiBodyPose.cpp",
            "RayTrophiStudio/source/src/Api/RtIpcBodyPose.cpp",
            "RayTrophiStudio/source/src/Api/RtPythonBodyPose.cpp",
            "RayTrophiStudio/source/src/Api/RtPlayerIpcPolicy.h",
            "RayTrophiStudio/source/src/Api/RtIpcSecurity.cpp",
            "RayTrophiStudio/source/src/Api/RtIpcMethodDescriptors.cpp",
            "RayTrophiStudio/RayTrophiStudio.vcxproj",
            "RayTrophiStudio/RayTrophiPlayer.vcxproj",
        )
        texts: dict[str, str] = {}
        for rel in rel_paths:
            path = _REPO_ROOT / rel
            self.assertTrue(path.is_file(), f"missing file: {path}")
            texts[rel] = path.read_text(encoding="utf-8", errors="replace")

        for rel in (
            "RayTrophiStudio/source/src/Api/RtIpcBodyPose.cpp",
            "RayTrophiStudio/source/src/Api/RtPlayerIpcPolicy.h",
            "RayTrophiStudio/source/src/Api/RtIpcMethodDescriptors.cpp",
        ):
            self.assertIn('"perception.status"', texts[rel], msg=rel)
            self.assertIn('"perception.set_streams"', texts[rel], msg=rel)

        self.assertIn('"perception."', texts["RayTrophiStudio/source/src/Api/RtIpcSecurity.cpp"])

        py_body = texts["RayTrophiStudio/source/src/Api/RtPythonBodyPose.cpp"]
        self.assertIn('"perception"', py_body)
        self.assertIn('"set_streams"', py_body)

        studio_vcxproj = texts["RayTrophiStudio/RayTrophiStudio.vcxproj"]
        player_vcxproj = texts["RayTrophiStudio/RayTrophiPlayer.vcxproj"]
        self.assertIn("PerceptionState.h", studio_vcxproj)
        self.assertIn("PerceptionState.cpp", studio_vcxproj)
        self.assertIn("PerceptionState.cpp", player_vcxproj)
        if "<ClInclude" in player_vcxproj:
            self.assertIn("PerceptionState.h", player_vcxproj)

        perception_api_files = (
            "RayTrophiStudio/source/include/Input/PerceptionState.h",
            "RayTrophiStudio/source/src/Input/PerceptionState.cpp",
            "RayTrophiStudio/source/include/Api/RtApiBodyPose.h",
            "RayTrophiStudio/source/src/Api/RtApiBodyPose.cpp",
            "RayTrophiStudio/source/src/Api/RtIpcBodyPose.cpp",
            "RayTrophiStudio/source/src/Api/RtPythonBodyPose.cpp",
            "RayTrophiStudio/source/src/Api/RtPlayerIpcPolicy.h",
            "RayTrophiStudio/source/src/Api/RtIpcSecurity.cpp",
        )
        for rel in perception_api_files:
            content = texts[rel]
            lowered = content.lower()
            self.assertNotIn("Paint/", content, msg=f"game boundary violation in {rel}")
            self.assertNotIn("balloon", lowered, msg=f"game boundary violation in {rel}")
            self.assertNotIn("boyama", lowered, msg=f"game boundary violation in {rel}")

        descriptors = texts["RayTrophiStudio/source/src/Api/RtIpcMethodDescriptors.cpp"]
        start_marker = "params_perception_set_streams"
        end_marker = "reg_perception_status"
        start_idx = descriptors.find(start_marker)
        end_idx = descriptors.find(end_marker, start_idx)
        self.assertNotEqual(start_idx, -1)
        self.assertNotEqual(end_idx, -1)
        perception_desc_slice = descriptors[start_idx : end_idx + len(end_marker)]
        self.assertNotIn("Paint/", perception_desc_slice)
        self.assertNotIn("balloon", perception_desc_slice.lower())
        self.assertNotIn("boyama", perception_desc_slice.lower())


if __name__ == "__main__":
    unittest.main()
