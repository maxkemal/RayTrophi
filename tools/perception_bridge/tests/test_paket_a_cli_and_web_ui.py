import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import urllib.request

import numpy as np

_BRIDGE_DIR = Path(__file__).resolve().parents[1]
if str(_BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(_BRIDGE_DIR))

from multisensor import (
    CameraRigEntry,
    CardFrame,
    PerceptionClient,
    PerceptionServer,
    PerceptionWebUI,
    RoomRig,
    SensorFrame,
    cli,
    default_kiosk_rig,
    extract_hero_card,
    look_at_extrinsics,
    sample_depth_median,
    validate_pose,
)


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
        ],
        dtype=np.float64,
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


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data: bytes | None = None
    headers: dict[str, str] = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        body = resp.read().decode("utf-8")
        return resp.status, json.loads(body)


def _readline_with_timeout(stream: io.TextIOBase, timeout_s: float) -> str:
    result: list[str] = []
    err: list[BaseException] = []

    def _reader() -> None:
        try:
            result.append(stream.readline())
        except BaseException as exc:  # pragma: no cover - defensive
            err.append(exc)

    thread = threading.Thread(target=_reader, daemon=True)
    thread.start()
    thread.join(timeout=timeout_s)
    if thread.is_alive():
        raise TimeoutError(f"Timed out after {timeout_s}s waiting for stdout line")
    if err:
        raise err[0]
    return result[0] if result else ""


class PaketACliAndWebUiTests(unittest.TestCase):
    def test_cross_platform_import_safety_paket_a(self):
        script = (
            "import sys\n"
            "for mod in ('cv2', 'mediapipe', 'pyrealsense2', 'pyorbbecsdk'):\n"
            "    sys.modules[mod] = None\n"
            f"sys.path.insert(0, {str(_BRIDGE_DIR)!r})\n"
            "import multisensor\n"
            "import multisensor.backends\n"
            "import multisensor.web_ui\n"
            "import multisensor.cli\n"
            "avail = multisensor.backends.probe_available_backends()\n"
            "assert isinstance(avail, dict), avail\n"
            "for mod in ('cv2', 'mediapipe', 'pyrealsense2', 'pyorbbecsdk'):\n"
            "    assert avail.get(mod) is False, (mod, avail)\n"
            "assert avail.get('numpy') is True, avail\n"
        )
        res = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr or res.stdout)

    def test_sample_depth_median_and_extract_hero_card(self):
        rig = default_kiosk_rig(1)
        cam = rig.hero_camera()

        rgb = np.zeros((240, 320, 3), dtype=np.uint8)
        rgb[40:200, 100:220] = np.array([60, 140, 220], dtype=np.uint8)

        depth_m = np.zeros((240, 320), dtype=np.float32)
        depth_m[40:200, 100:220] = 1.6
        depth_m[120, 160] = 99.0
        depth_m[120, 161] = np.nan

        median_depth = sample_depth_median(depth_m, 160.0, 120.0)
        self.assertIsNotNone(median_depth)
        self.assertAlmostEqual(float(median_depth), 1.6, places=4)

        empty_depth = np.full((16, 16), np.nan, dtype=np.float32)
        empty_depth[8, 8] = 99.0
        self.assertIsNone(sample_depth_median(empty_depth, 8.0, 8.0))

        frame = SensorFrame(
            camera_id=cam.camera_id,
            timestamp_ns=1_000_000_000,
            frame_index=0,
            intrinsics=cam.intrinsics,
            extrinsics_room=cam.extrinsics_room,
            rgb=rgb,
            depth_m=depth_m,
        )

        mask = np.zeros((240, 320), dtype=np.float32)
        mask[40:200, 100:220] = 0.95

        person_pose = {
            "id": 0,
            "joints": {
                "head": [0.25, 1.65, 1.60, 0.95],
                "l_ankle": [0.15, 0.05, 1.58, 0.90],
                "r_ankle": [0.35, 0.05, 1.62, 0.90],
                "pelvis": [0.25, 0.90, 1.60, 0.95],
            },
        }

        card_full = extract_hero_card(frame, person_pose, mask, seq=1, max_side=640)
        self.assertIsInstance(card_full, CardFrame)
        assert card_full is not None
        self.assertEqual(card_full.seq, 1)
        self.assertEqual(card_full.rgba.shape, (160, 120, 4))
        self.assertEqual(card_full.rgba.dtype, np.uint8)
        self.assertIsNotNone(card_full.depth_m)
        assert card_full.depth_m is not None
        self.assertEqual(card_full.depth_m.shape, (160, 120))
        self.assertEqual(card_full.depth_m.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(card_full.depth_m)))
        self.assertAlmostEqual(card_full.anchor_x, 0.25, places=5)
        self.assertAlmostEqual(card_full.anchor_z, 1.60, places=5)
        self.assertTrue(0.1 <= card_full.card_height <= 5.0)
        self.assertAlmostEqual(card_full.card_height, 1.60, places=5)

        card_default_down = extract_hero_card(frame, person_pose, mask, seq=2, max_side=80)
        self.assertIsInstance(card_default_down, CardFrame)
        assert card_default_down is not None
        self.assertLessEqual(max(card_default_down.rgba.shape[:2]), 80)
        self.assertEqual(card_default_down.rgba.dtype, np.uint8)
        self.assertIsNotNone(card_default_down.depth_m)
        assert card_default_down.depth_m is not None
        self.assertEqual(card_default_down.depth_m.dtype, np.float32)
        self.assertEqual(card_default_down.depth_m.shape, card_default_down.rgba.shape[:2])

        half_mask = np.zeros((120, 160), dtype=np.float32)
        half_mask[20:100, 50:110] = 0.95
        with mock.patch.dict(sys.modules, {"cv2": None}):
            card_no_cv2 = extract_hero_card(frame, person_pose, half_mask, seq=3, max_side=80)

        self.assertIsInstance(card_no_cv2, CardFrame)
        assert card_no_cv2 is not None
        self.assertEqual(card_no_cv2.seq, 3)
        self.assertLessEqual(max(card_no_cv2.rgba.shape[:2]), 80)
        self.assertEqual(card_no_cv2.rgba.dtype, np.uint8)
        self.assertIsNotNone(card_no_cv2.depth_m)
        assert card_no_cv2.depth_m is not None
        self.assertEqual(card_no_cv2.depth_m.dtype, np.float32)
        self.assertEqual(card_no_cv2.depth_m.shape, card_no_cv2.rgba.shape[:2])
        self.assertTrue(0.1 <= card_no_cv2.card_height <= 5.0)
        self.assertAlmostEqual(card_no_cv2.anchor_x, 0.25, places=5)
        self.assertAlmostEqual(card_no_cv2.anchor_z, 1.60, places=5)

    def test_web_ui_endpoints_and_live_calibration(self):
        rig = default_kiosk_rig(2)
        with tempfile.TemporaryDirectory() as tmp_dir:
            rig_path = Path(tmp_dir) / "room_rig.v1.json"
            rig.save_json(rig_path)

            with PerceptionServer(
                rig,
                host="127.0.0.1",
                control_port=0,
                card_port=0,
            ) as server:
                with PerceptionWebUI(
                    rig,
                    server=server,
                    rig_path=rig_path,
                    host="127.0.0.1",
                    port=0,
                ) as ui:
                    base_url = ui.url.rstrip("/")

                    with urllib.request.urlopen(f"{base_url}/", timeout=5.0) as resp:
                        self.assertEqual(resp.status, 200)
                        content_type = resp.headers.get("Content-Type", "")
                        self.assertIn("text/html", content_type)
                        html = resp.read().decode("utf-8")
                        self.assertIn("<html", html.lower())

                    status_code, status_json = _http_json(f"{base_url}/api/status")
                    self.assertEqual(status_code, 200)
                    for key in ("rig_summary", "server", "streams", "backends"):
                        self.assertIn(key, status_json)
                    self.assertEqual(status_json["server"]["control_port"], server.control_port)

                    rig_code, rig_json = _http_json(f"{base_url}/api/rig")
                    self.assertEqual(rig_code, 200)
                    self.assertEqual(rig_json["schema_version"], "room_rig.v1")
                    parsed_rig = RoomRig.from_dict(rig_json)
                    self.assertEqual(parsed_rig.hero_camera_id, "cam_front")

                    hero_code, hero_res = _http_json(
                        f"{base_url}/api/hero",
                        method="POST",
                        payload={"camera_id": "cam_left"},
                    )
                    self.assertEqual(hero_code, 200)
                    self.assertTrue(hero_res["ok"])
                    self.assertEqual(hero_res["hero_camera_id"], "cam_left")
                    self.assertEqual(RoomRig.load_json(rig_path).hero_camera_id, "cam_left")

                    orig_left = rig.camera("cam_left")
                    target_left = CameraRigEntry(
                        camera_id="cam_left",
                        kind=orig_left.kind,
                        intrinsics=orig_left.intrinsics,
                        extrinsics_room=look_at_extrinsics((-2.5, 2.1, 3.4), (0.0, 0.9, 1.5)),
                    )
                    pts_3d = _noncoplanar_room_points()
                    px_2d = _project_room_points(target_left, pts_3d)

                    cal_code, cal_res = _http_json(
                        f"{base_url}/api/calibrate/correspondences",
                        method="POST",
                        payload={
                            "camera_id": "cam_left",
                            "points_room_3d": pts_3d.tolist(),
                            "pixels_2d": px_2d.tolist(),
                        },
                    )
                    self.assertEqual(cal_code, 200)
                    self.assertTrue(cal_res["ok"])
                    self.assertEqual(cal_res["camera_id"], "cam_left")
                    self.assertLess(cal_res["rmse_px"], 1e-4)
                    np.testing.assert_allclose(
                        cal_res["camera_center_room"],
                        target_left.camera_center_room(),
                        atol=1e-4,
                    )

                    persisted_rig = RoomRig.load_json(rig_path)
                    np.testing.assert_allclose(
                        persisted_rig.camera("cam_left").extrinsics_room,
                        target_left.extrinsics_room,
                        atol=1e-4,
                    )

                    streams_code, streams_res = _http_json(
                        f"{base_url}/api/streams",
                        method="POST",
                        payload={"want_card": True},
                    )
                    self.assertEqual(streams_code, 200)
                    self.assertTrue(streams_res["ok"])
                    self.assertTrue(streams_res["streams"]["want_card"])
                    self.assertTrue(server.stream_config().want_card)

    def test_cli_probe_and_calibrate_init_and_solve(self):
        probe_buf = io.StringIO()
        with contextlib.redirect_stdout(probe_buf):
            rc_probe = cli.main(["probe"])
        self.assertEqual(rc_probe, 0)
        probe_data = json.loads(probe_buf.getvalue())
        self.assertIn("platform", probe_data)
        self.assertIn("python", probe_data)
        self.assertIn("backends", probe_data)
        self.assertIsInstance(probe_data["backends"], dict)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            init_path = tmp / "init_rig.json"
            init_buf = io.StringIO()
            with contextlib.redirect_stdout(init_buf):
                rc_init = cli.main(
                    [
                        "calibrate",
                        "--init-default",
                        "--cameras",
                        "2",
                        "--kinds",
                        "rgbd,rgb",
                        "--output",
                        str(init_path),
                    ]
                )
            self.assertEqual(rc_init, 0)
            init_summary = json.loads(init_buf.getvalue())
            self.assertEqual(init_summary["hero_camera_id"], "cam_front")

            loaded_init = RoomRig.load_json(init_path)
            self.assertEqual(len(loaded_init.cameras), 2)
            self.assertEqual([c.kind for c in loaded_init.cameras], ["rgbd", "rgb"])

            gt_rig = default_kiosk_rig(2, kinds=["rgbd", "rgb"])
            pts_3d = _noncoplanar_room_points()
            corr_payload = {
                "hero_camera_id": gt_rig.hero_camera_id,
                "room_bounds": gt_rig.room_bounds.to_dict(),
                "cameras": [
                    {
                        "camera_id": cam.camera_id,
                        "kind": cam.kind,
                        "intrinsics": cam.intrinsics.to_dict(),
                        "rotation_deg": cam.rotation_deg,
                        "enabled": cam.enabled,
                    }
                    for cam in gt_rig.cameras
                ],
                "correspondences": {
                    cam.camera_id: {
                        "points_room_3d": pts_3d.tolist(),
                        "pixels_2d": _project_room_points(cam, pts_3d).tolist(),
                    }
                    for cam in gt_rig.cameras
                },
            }
            corr_json = tmp / "correspondences.json"
            out_json = tmp / "calibrated_rig.json"
            corr_json.write_text(json.dumps(corr_payload), encoding="utf-8")

            solve_buf = io.StringIO()
            with contextlib.redirect_stdout(solve_buf):
                rc_solve = cli.main(
                    [
                        "calibrate",
                        "--input",
                        str(corr_json),
                        "--output",
                        str(out_json),
                    ]
                )
            self.assertEqual(rc_solve, 0)
            solve_summary = json.loads(solve_buf.getvalue())
            rmse_by_cam = solve_summary["rmse_by_cam"]
            for cam in gt_rig.cameras:
                self.assertIn(cam.camera_id, rmse_by_cam)
                self.assertLess(rmse_by_cam[cam.camera_id], 1e-4)

            recovered_rig = RoomRig.load_json(out_json)
            for gt_cam in gt_rig.cameras:
                rec_cam = recovered_rig.camera(gt_cam.camera_id)
                np.testing.assert_allclose(
                    rec_cam.camera_center_room(),
                    gt_cam.camera_center_room(),
                    atol=1e-4,
                )

    def test_cli_synthetic_server_with_web_ui_and_client(self):
        cli_path = _BRIDGE_DIR / "multisensor" / "cli.py"
        cmd = [
            sys.executable,
            str(cli_path),
            "server",
            "--synthetic",
            "--cameras",
            "2",
            "--kinds",
            "rgbd,rgb",
            "--host",
            "127.0.0.1",
            "--control-port",
            "0",
            "--card-port",
            "0",
            "--web-port",
            "0",
            "--print-ports",
            "--fps",
            "30",
            "--max-frames",
            "30",
        ]
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(_BRIDGE_DIR),
        )
        client: PerceptionClient | None = None
        try:
            assert proc.stdout is not None
            first_line = _readline_with_timeout(proc.stdout, timeout_s=10.0).strip()
            if not first_line:
                stderr_out = proc.stderr.read() if proc.stderr is not None else ""
                self.fail(f"Server exited before printing ports: {stderr_out}")

            ports_info = json.loads(first_line)
            control_port = int(ports_info["control_port"])
            web_url = str(ports_info["web_url"])
            self.assertGreater(control_port, 0)
            self.assertTrue(web_url.startswith("http://127.0.0.1:"))

            client = PerceptionClient(
                server_host="127.0.0.1",
                control_port=control_port,
            )
            client.connect(timeout=5.0)

            status_url = f"{web_url.rstrip('/')}/api/status"
            code, status_json = _http_json(status_url)
            self.assertEqual(code, 200)
            self.assertEqual(status_json["rig_summary"]["camera_count"], 2)
            self.assertEqual(status_json["server"]["control_port"], control_port)

            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                if client.stats()["poses_received"] >= 5 and proc.poll() is not None:
                    break
                time.sleep(0.02)

            returncode = proc.wait(timeout=15.0)
            stderr_text = proc.stderr.read() if proc.stderr is not None else ""
            self.assertEqual(returncode, 0, msg=stderr_text)

            stats = client.stats()
            self.assertGreaterEqual(stats["poses_received"], 5)
            latest_pose = client.latest_pose()
            self.assertIsNotNone(latest_pose)
            assert latest_pose is not None
            validate_pose(latest_pose)
        finally:
            if client is not None:
                client.close()
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5.0)
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()


if __name__ == "__main__":
    unittest.main()
