import math
from pathlib import Path
import sys
import unittest

import numpy as np

_BRIDGE_DIR = Path(__file__).resolve().parents[1]
if str(_BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(_BRIDGE_DIR))

import schema
import multisensor
from multisensor.fusion import (
    FusionConfig,
    FusionPipeline,
    TimeSyncBuffer,
    associate_persons,
)
from multisensor.sensor_adapter import CameraObservation, PersonObservation
from multisensor.triangulation import (
    camera_ray_room,
    fuse_3d_points,
    fuse_hybrid_joint,
    point_to_ray_distance,
    projection_matrix,
    ray_to_ray_distance,
    triangulate_dlt,
)


def _match_persons_by_pelvis(
    gt_persons: list[dict],
    out_persons: list[dict],
) -> list[tuple[dict, dict]]:
    """Greedily pair each output person with its nearest ground-truth person by pelvis."""
    pairs: list[tuple[float, int, int]] = []
    for oi, op in enumerate(out_persons):
        op_pelvis = np.asarray(op["joints"]["pelvis"][:3], dtype=np.float64)
        for gi, gp in enumerate(gt_persons):
            gp_pelvis = np.asarray(gp["joints"]["pelvis"][:3], dtype=np.float64)
            dist = float(np.linalg.norm(op_pelvis - gp_pelvis))
            pairs.append((dist, oi, gi))
    pairs.sort(key=lambda item: item[0])

    matched: list[tuple[dict, dict]] = []
    used_out: set[int] = set()
    used_gt: set[int] = set()
    for _, oi, gi in pairs:
        if oi in used_out or gi in used_gt:
            continue
        used_out.add(oi)
        used_gt.add(gi)
        matched.append((gt_persons[gi], out_persons[oi]))
    return matched


def _pose_joint_errors_m(
    gt: dict,
    out: dict,
    only_visible: bool = False,
) -> list[float]:
    errors: list[float] = []
    for gt_person, out_person in _match_persons_by_pelvis(gt["persons"], out["persons"]):
        for jname in schema.JOINTS:
            gx, gy, gz, gconf = gt_person["joints"][jname]
            ox, oy, oz, oconf = out_person["joints"][jname]
            if only_visible and (oconf <= 0.0 or gconf <= 0.0):
                continue
            errors.append(math.sqrt((ox - gx) ** 2 + (oy - gy) ** 2 + (oz - gz) ** 2))
    return errors


def _rmse(errors: list[float]) -> float:
    return math.sqrt(sum(e * e for e in errors) / len(errors))


def _make_stationary_noisy_observations(
    rig: multisensor.RoomRig,
    gt_person: dict,
    frame_index: int,
    timestamp_ns: int,
    rng: np.random.Generator,
    pixel_sigma: float = 2.0,
    depth_sigma_m: float = 0.03,
) -> list[CameraObservation]:
    observations: list[CameraObservation] = []
    for entry in rig.enabled_cameras():
        joints_2d: dict[str, tuple[float, float, float]] = {}
        joints_3d_room: dict[str, tuple[float, float, float, float]] | None = (
            {} if entry.kind == "rgbd" else None
        )
        visible_uv: list[tuple[float, float]] = []

        for jname in schema.JOINTS:
            jx, jy, jz, jconf = gt_person["joints"][jname]
            pt_cam = entry.room_to_camera((jx, jy, jz))
            proj = entry.intrinsics.project(pt_cam)
            assert proj is not None
            u = float(proj[0] + rng.normal(0.0, pixel_sigma))
            v = float(proj[1] + rng.normal(0.0, pixel_sigma))
            conf = float(jconf)
            joints_2d[jname] = (u, v, conf)
            visible_uv.append((u, v))

            if joints_3d_room is not None:
                depth_m = max(0.05, float(pt_cam[2]) + float(rng.normal(0.0, depth_sigma_m)))
                pt_cam_noisy = entry.intrinsics.unproject_depth(u, v, depth_m)
                pt_room_noisy = entry.camera_to_room(pt_cam_noisy)
                joints_3d_room[jname] = (
                    float(pt_room_noisy[0]),
                    float(pt_room_noisy[1]),
                    float(pt_room_noisy[2]),
                    conf,
                )

        us = [p[0] for p in visible_uv]
        vs = [p[1] for p in visible_uv]
        observations.append(
            CameraObservation(
                camera_id=entry.camera_id,
                timestamp_ns=timestamp_ns,
                frame_index=frame_index,
                kind=entry.kind,
                persons=[
                    PersonObservation(
                        local_id=int(gt_person["id"]),
                        confidence=float(gt_person["confidence"]),
                        joints_2d=joints_2d,
                        joints_3d_room=joints_3d_room,
                        bbox=(min(us), min(vs), max(us), max(vs)),
                    )
                ],
            )
        )
    return observations


class Phase2FusionTests(unittest.TestCase):
    def test_phase2_exports_available(self):
        expected = (
            "projection_matrix",
            "camera_ray_room",
            "ray_to_ray_distance",
            "point_to_ray_distance",
            "triangulate_dlt",
            "fuse_3d_points",
            "fuse_hybrid_joint",
            "FusionConfig",
            "TimeSyncBuffer",
            "associate_persons",
            "FusionPipeline",
        )
        for name in expected:
            self.assertTrue(hasattr(multisensor, name), f"missing multisensor export: {name}")

    def test_triangulation_noiseless_2_and_4_rgb(self):
        for cam_count in (2, 4):
            with self.subTest(camera_count=cam_count):
                rig = multisensor.default_kiosk_rig(cam_count, kinds=["rgb"] * cam_count)
                producer = multisensor.SyntheticRigProducer(rig, child_count=4)
                pipeline = FusionPipeline(rig, FusionConfig(enable_smoothing=False))

                prev_t = None
                all_errors: list[float] = []
                for frame_idx in range(10):
                    gt, observations = producer.step(frame_idx)
                    out = pipeline.fuse(observations)
                    schema.validate_pose(out, previous_t=prev_t)
                    prev_t = out["t"]

                    self.assertEqual(len(out["persons"]), 4)
                    all_errors.extend(_pose_joint_errors_m(gt, out))

                self.assertLess(_rmse(all_errors), 1e-4)

    def test_triangulation_noisy_2_rgb_rmse_under_35mm(self):
        rig = multisensor.default_kiosk_rig(2, kinds=["rgb", "rgb"])
        noise = multisensor.SyntheticNoiseConfig(pixel_sigma=1.5, seed=7)
        producer = multisensor.SyntheticRigProducer(rig, child_count=4, noise=noise)
        pipeline = FusionPipeline(rig, FusionConfig(enable_smoothing=False))

        prev_t = None
        all_errors: list[float] = []
        for frame_idx in range(30):
            gt, observations = producer.step(frame_idx)
            out = pipeline.fuse(observations)
            schema.validate_pose(out, previous_t=prev_t)
            prev_t = out["t"]

            self.assertEqual(len(out["persons"]), 4)
            all_errors.extend(_pose_joint_errors_m(gt, out))

        self.assertLess(_rmse(all_errors), 0.035)

    def test_rgbd_fusion_2_and_4_cameras_noisy_and_occluded(self):
        for cam_count in (2, 4):
            with self.subTest(camera_count=cam_count):
                rig = multisensor.default_kiosk_rig(cam_count, kinds=["rgbd"] * cam_count)
                noise = multisensor.SyntheticNoiseConfig(
                    pixel_sigma=1.5,
                    depth_sigma_m=0.02,
                    occlusion_prob=0.25,
                    seed=11,
                )
                producer = multisensor.SyntheticRigProducer(rig, child_count=4, noise=noise)
                pipeline = FusionPipeline(rig, FusionConfig(enable_smoothing=False))

                prev_t = None
                visible_errors: list[float] = []
                for frame_idx in range(25):
                    gt, observations = producer.step(frame_idx)
                    out = pipeline.fuse(observations)
                    schema.validate_pose(out, previous_t=prev_t)
                    prev_t = out["t"]

                    self.assertGreater(len(out["persons"]), 0)
                    visible_errors.extend(_pose_joint_errors_m(gt, out, only_visible=True))

                self.assertGreater(len(visible_errors), 0)
                self.assertLess(_rmse(visible_errors), 0.035)

    def test_hybrid_rgbd_plus_rgb_fusion(self):
        rig = multisensor.default_kiosk_rig(3, kinds=["rgbd", "rgb", "rgb"])
        producer = multisensor.SyntheticRigProducer(rig, child_count=4)
        pipeline = FusionPipeline(rig, FusionConfig(enable_smoothing=False))

        gt, observations = producer.step(5)
        for cam_obs in observations:
            if cam_obs.camera_id == "cam_front":
                for person in cam_obs.persons:
                    person.joints_2d["r_wrist"] = (0.0, 0.0, 0.0)
                    if person.joints_3d_room is not None:
                        person.joints_3d_room["r_wrist"] = (0.0, 0.0, 0.0, 0.0)

        out = pipeline.fuse(observations)
        schema.validate_pose(out)
        self.assertEqual(len(out["persons"]), 4)

        for gt_person, out_person in _match_persons_by_pelvis(gt["persons"], out["persons"]):
            gx, gy, gz, _ = gt_person["joints"]["r_wrist"]
            ox, oy, oz, oconf = out_person["joints"]["r_wrist"]
            self.assertGreater(oconf, 0.0)
            err = math.sqrt((ox - gx) ** 2 + (oy - gy) ** 2 + (oz - gz) ** 2)
            self.assertLess(err, 0.02)

        # Direct fuse_hybrid_joint check: occluded RGB-D + 2 RGB views falls back to DLT.
        cam_left = rig.camera("cam_left")
        cam_right = rig.camera("cam_right")
        pt_room = np.array([0.25, 0.95, 1.45], dtype=np.float64)
        uv_l = cam_left.intrinsics.project(cam_left.room_to_camera(pt_room))
        uv_r = cam_right.intrinsics.project(cam_right.room_to_camera(pt_room))
        assert uv_l is not None and uv_r is not None
        res = fuse_hybrid_joint(
            rgbd_points=[],
            rgb_views=[
                (cam_left, uv_l[0], uv_l[1], 0.9),
                (cam_right, uv_r[0], uv_r[1], 0.9),
            ],
        )
        self.assertIsNotNone(res)
        assert res is not None
        self.assertGreater(res[1], 0.0)
        self.assertLess(float(np.linalg.norm(res[0] - pt_room)), 1e-4)

    def test_graceful_degradation_on_camera_drop_and_stale_timestamp(self):
        rig = multisensor.default_kiosk_rig(2, kinds=["rgbd", "rgbd"])
        producer = multisensor.SyntheticRigProducer(rig, child_count=4)

        # Verify TimeSyncBuffer accepts synced frames and excludes 100 ms stale frames.
        buf = TimeSyncBuffer(sync_window_ms=40.0)
        _, obs0 = producer.step(0)
        for obs in obs0:
            buf.push(obs)
        self.assertEqual(len(buf.collect()), 2)

        stale_buf = TimeSyncBuffer(sync_window_ms=40.0)
        _, obs1 = producer.step(1)
        fresh_cam1 = obs1[0]
        stale_cam2 = CameraObservation(
            camera_id=obs1[1].camera_id,
            timestamp_ns=fresh_cam1.timestamp_ns - 100_000_000,
            frame_index=obs1[1].frame_index,
            kind=obs1[1].kind,
            persons=obs1[1].persons,
        )
        stale_buf.push(fresh_cam1)
        stale_buf.push(stale_cam2)
        collected = stale_buf.collect()
        self.assertEqual([c.camera_id for c in collected], [fresh_cam1.camera_id])

        # Verify FusionPipeline gracefully degrades when camera 2 drops or goes stale.
        pipeline = FusionPipeline(
            rig,
            FusionConfig(sync_window_ms=40.0, enable_smoothing=False),
        )

        out0 = pipeline.fuse(obs0)
        schema.validate_pose(out0)
        self.assertEqual(pipeline.stats()["last_camera_count"], 2)
        self.assertEqual(len(out0["persons"]), 4)

        # Camera 2 omitted completely
        out1 = pipeline.fuse(obs1[:1])
        schema.validate_pose(out1, previous_t=out0["t"])
        self.assertEqual(pipeline.stats()["last_camera_count"], 1)
        self.assertEqual(len(out1["persons"]), 4)

        # Camera 2 present but 100 ms stale vs sync_window_ms=40.0
        _, obs2 = producer.step(2)
        cam1_f2 = obs2[0]
        stale_cam2_f2 = CameraObservation(
            camera_id=obs2[1].camera_id,
            timestamp_ns=cam1_f2.timestamp_ns - 100_000_000,
            frame_index=obs2[1].frame_index,
            kind=obs2[1].kind,
            persons=obs2[1].persons,
        )
        out2 = pipeline.fuse([cam1_f2, stale_cam2_f2])
        schema.validate_pose(out2, previous_t=out1["t"])
        self.assertEqual(pipeline.stats()["last_camera_count"], 1)
        self.assertEqual(len(out2["persons"]), 4)

    def test_multi_person_association_4_and_10_children(self):
        for kinds in (["rgbd", "rgbd"], ["rgb", "rgb"]):
            for child_count in (4, 10):
                with self.subTest(kinds=kinds, child_count=child_count):
                    rig = multisensor.default_kiosk_rig(2, kinds=kinds)
                    producer = multisensor.SyntheticRigProducer(rig, child_count=child_count)
                    pipeline = FusionPipeline(rig, FusionConfig(enable_smoothing=True))

                    prev_t = None
                    for frame_idx in range(20):
                        _, observations = producer.step(frame_idx)
                        if frame_idx == 0:
                            clusters = associate_persons(rig, observations)
                            self.assertEqual(len(clusters), child_count)
                            for cluster in clusters:
                                self.assertEqual(len(cluster), 2)

                        out = pipeline.fuse(observations)
                        schema.validate_pose(out, previous_t=prev_t)
                        prev_t = out["t"]
                        self.assertEqual(len(out["persons"]), child_count)

                    tracker_stats = pipeline.stats()["tracker"]
                    self.assertEqual(tracker_stats["max_concurrent"], child_count)
                    self.assertEqual(tracker_stats["ids_minted"], child_count)
                    self.assertEqual(tracker_stats["short_tracks"], 0)

    def test_outlier_rejection_in_dlt_and_rgbd(self):
        rig = multisensor.default_kiosk_rig(3, kinds=["rgb", "rgb", "rgb"])
        cam0, cam1, cam2 = rig.cameras
        gt_point = np.array([0.3, 1.0, 1.6], dtype=np.float64)

        # Verify geometry primitives
        P0 = projection_matrix(cam0)
        self.assertEqual(P0.shape, (3, 4))
        hom_proj = P0 @ np.append(gt_point, 1.0)
        uv0_from_P = (float(hom_proj[0] / hom_proj[2]), float(hom_proj[1] / hom_proj[2]))

        uv0 = cam0.intrinsics.project(cam0.room_to_camera(gt_point))
        uv1 = cam1.intrinsics.project(cam1.room_to_camera(gt_point))
        uv2 = cam2.intrinsics.project(cam2.room_to_camera(gt_point))
        assert uv0 is not None and uv1 is not None and uv2 is not None
        self.assertAlmostEqual(uv0_from_P[0], uv0[0], delta=1e-6)
        self.assertAlmostEqual(uv0_from_P[1], uv0[1], delta=1e-6)

        o0, d0 = camera_ray_room(cam0, uv0[0], uv0[1])
        o1, d1 = camera_ray_room(cam1, uv1[0], uv1[1])
        self.assertLess(point_to_ray_distance(gt_point, o0, d0), 1e-6)
        self.assertAlmostEqual(
            point_to_ray_distance(gt_point + np.array([0.0, 0.25, 0.0]), o0, d0),
            0.25,
            delta=0.05,
        )
        ray_dist, ray_mid = ray_to_ray_distance(o0, d0, o1, d1)
        self.assertLess(ray_dist, 1e-6)
        self.assertLess(float(np.linalg.norm(ray_mid - gt_point)), 1e-6)

        # 3 RGB views where view 2 has +200 px corruption -> rejected
        corrupted_views = [
            (cam0, uv0[0], uv0[1], 0.95),
            (cam1, uv1[0], uv1[1], 0.95),
            (cam2, uv2[0] + 200.0, uv2[1], 0.95),
        ]
        dlt_res = triangulate_dlt(corrupted_views)
        self.assertIsNotNone(dlt_res)
        assert dlt_res is not None
        self.assertLess(float(np.linalg.norm(dlt_res[0] - gt_point)), 0.02)

        # 3 RGB-D points where 1 point has a +2.0 m Z spike -> rejected
        rgbd_res = fuse_3d_points(
            [
                (gt_point + np.array([0.004, -0.003, 0.002]), 0.9),
                (gt_point + np.array([-0.003, 0.002, -0.004]), 0.9),
                (gt_point + np.array([0.0, 0.0, 2.0]), 0.95),
            ]
        )
        self.assertIsNotNone(rgbd_res)
        assert rgbd_res is not None
        self.assertLess(float(np.linalg.norm(rgbd_res[0] - gt_point)), 0.02)

    def test_one_euro_smoothing_reduces_stationary_jitter(self):
        rig = multisensor.default_kiosk_rig(2, kinds=["rgbd", "rgbd"])
        producer = multisensor.SyntheticRigProducer(rig, child_count=1)
        gt0, _ = producer.step(0)
        gt_person = gt0["persons"][0]

        rng = np.random.default_rng(1234)
        sequence = [
            _make_stationary_noisy_observations(
                rig,
                gt_person,
                frame_index=idx,
                timestamp_ns=int(round((idx / 30.0) * 1_000_000_000)),
                rng=rng,
                pixel_sigma=2.0,
                depth_sigma_m=0.03,
            )
            for idx in range(40)
        ]

        pipe_unsmoothed = FusionPipeline(rig, FusionConfig(enable_smoothing=False))
        pipe_smoothed = FusionPipeline(rig, FusionConfig(enable_smoothing=True))

        unsmoothed_outs = [pipe_unsmoothed.fuse(obs) for obs in sequence]
        smoothed_outs = [pipe_smoothed.fuse(obs) for obs in sequence]

        for out in unsmoothed_outs:
            schema.validate_pose(out)
        for out in smoothed_outs:
            schema.validate_pose(out)

        for joint_name in ("pelvis", "l_wrist", "r_wrist"):
            pts_raw = np.array(
                [out["persons"][0]["joints"][joint_name][:3] for out in unsmoothed_outs[5:]],
                dtype=np.float64,
            )
            pts_smooth = np.array(
                [out["persons"][0]["joints"][joint_name][:3] for out in smoothed_outs[5:]],
                dtype=np.float64,
            )
            std_raw = float(np.sqrt(np.sum(np.var(pts_raw, axis=0))))
            std_smooth = float(np.sqrt(np.sum(np.var(pts_smooth, axis=0))))
            self.assertLess(std_smooth, std_raw, msg=f"smoothing did not reduce jitter for {joint_name}")


if __name__ == "__main__":
    unittest.main()
