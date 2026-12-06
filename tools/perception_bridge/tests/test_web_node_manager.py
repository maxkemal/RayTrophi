import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from unittest import mock

_BRIDGE_DIR = Path(__file__).resolve().parents[1]
if str(_BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(_BRIDGE_DIR))

from multisensor import PerceptionWebUI
from multisensor.node_manager import PerceptionNodeManager
from multisensor import cli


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


class WebNodeManagerTests(unittest.TestCase):
    def test_player_role_delivers_poses_over_the_camera_pcs_lan_address(self):
        camera = PerceptionNodeManager()
        player = PerceptionNodeManager()
        self.addCleanup(camera.shutdown)
        self.addCleanup(player.shutdown)
        if not camera.status()["lan_addresses"]:
            self.skipTest("No private IPv4 network interface")

        running = camera.start_server({
            "setup": "camera", "mode": "synthetic", "control_port": 0, "card_port": 0,
        })
        config = {
            "setup": "player",
            "server_host": running["lan_addresses"][0],
            "control_port": running["control_port"],
            "representation": "avatar",
        }
        with mock.patch("transport.connect", side_effect=OSError("Player closed")):
            with self.assertRaisesRegex(OSError, "Player closed"):
                player.start_relay(config)
        health = player.status()["health"]
        self.assertTrue(health["camera_verified"])
        self.assertFalse(health["player_verified"])
        self.assertEqual(health["relay_phase"], "player_unavailable")

        ipc = mock.Mock()
        with mock.patch("transport.connect", return_value=ipc):
            player.start_relay(config)
            deadline = time.monotonic() + 4
            node = player.status()
            while node["health"]["relay_phase"] != "streaming" and time.monotonic() < deadline:
                time.sleep(0.05)
                node = player.status()
            self.assertEqual(node["health"]["relay_phase"], "streaming", node)
            self.assertTrue(node["health"]["player_verified"])
            self.assertTrue(node["health"]["pose_live"])
            self.assertGreater(node["client_stats"]["udp_port"], 0)
            self.assertTrue(any(
                entry.args[0] == "input.set_body_poses" for entry in ipc.call.call_args_list
            ))
            player.stop_relay()
            ipc.call.assert_any_call("perception.set_streams", config={"connected": False})

    def test_manager_cli_uses_per_user_rig_path_by_default(self):
        with tempfile.TemporaryDirectory() as appdata:
            args = cli.build_parser().parse_args(["manager"])
            self.assertIsNone(args.rig)
            with mock.patch.object(cli.sys, "platform", "win32"):
                with mock.patch.dict(os.environ, {"LOCALAPPDATA": appdata}, clear=False):
                    self.assertEqual(
                        cli._default_manager_rig_path(),
                        Path(appdata) / "RayTrophi" / "Perception" / "room_rig.v1.json",
                    )

            with tempfile.TemporaryDirectory() as config_home:
                with mock.patch.object(cli.sys, "platform", "linux"):
                    with mock.patch.dict(
                        os.environ,
                        {"XDG_CONFIG_HOME": config_home, "LOCALAPPDATA": ""},
                        clear=False,
                    ):
                        self.assertEqual(
                            cli._default_manager_rig_path(),
                            Path(config_home) / "raytrophi" / "perception" / "room_rig.v1.json",
                        )

    def test_two_pc_camera_setup_persists_explicit_rig_and_reports_health(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            rig_path = Path(tmp_dir) / "nested" / "room_rig.v1.json"
            mgr = PerceptionNodeManager(rig_path=rig_path)
            ui = PerceptionWebUI(
                mgr.rig,
                host="127.0.0.1",
                port=0,
                rig_path=rig_path,
                node_manager=mgr,
            )
            self.addCleanup(mgr.shutdown)
            self.addCleanup(ui.stop)
            ui.start()
            base_url = ui.url.rstrip("/")

            status_code, before = _http_json(f"{base_url}/api/node/status")
            self.assertEqual(status_code, 200)
            self.assertEqual(Path(before["rig_path"]), rig_path)
            self.assertFalse(before["rig_saved"])
            self.assertIsInstance(before["lan_addresses"], list)
            for field in (
                "capture_live",
                "lan_enabled",
                "camera_verified",
                "player_verified",
                "relay_phase",
                "pose_live",
                "card_live",
                "relay_error",
            ):
                self.assertIn(field, before["health"])
            self.assertEqual(before["health"]["relay_phase"], "idle")

            status_code, started = _http_json(
                f"{base_url}/api/node/start",
                method="POST",
                payload={
                    "setup": "camera",
                    "mode": "synthetic",
                    "control_port": 0,
                    "card_port": 0,
                },
            )
            self.assertEqual(status_code, 200)
            self.assertTrue(started["server_running"])
            self.assertEqual(started["host"], "0.0.0.0")
            self.assertGreater(started["control_port"], 0)
            self.assertGreater(started["card_port"], 0)
            self.assertFalse(rig_path.is_file())

            status_code, hero = _http_json(
                f"{base_url}/api/hero",
                method="POST",
                payload={"camera_id": "cam_left"},
            )
            self.assertEqual(status_code, 200)
            self.assertTrue(hero["ok"])
            self.assertTrue(rig_path.is_file())

            status_code, relay_started = _http_json(
                f"{base_url}/api/relay/start",
                method="POST",
                payload={
                    "server_host": "127.0.0.1",
                    "control_port": started["control_port"],
                    "want_card": True,
                    "representation": "card",
                    "dry_run": True,
                },
            )
            self.assertEqual(status_code, 200)
            self.assertTrue(relay_started["health"]["camera_verified"])
            self.assertNotEqual(relay_started["health"]["relay_phase"], "idle")

            status_code, relay_stopped = _http_json(
                f"{base_url}/api/relay/stop",
                method="POST",
                payload={},
            )
            self.assertEqual(status_code, 200)
            self.assertEqual(relay_stopped["health"]["relay_phase"], "idle")
            self.assertFalse(relay_stopped["health"]["camera_verified"])

            status_code, after = _http_json(f"{base_url}/api/node/status")
            self.assertEqual(status_code, 200)
            self.assertEqual(Path(after["rig_path"]), rig_path)
            self.assertIsInstance(after["lan_addresses"], list)
            self.assertIsInstance(after["health"], dict)
            self.assertTrue(after["health"]["capture_live"])

            _http_json(f"{base_url}/api/node/stop", method="POST", payload={})
            ui.stop()
            mgr.shutdown()
            restored = PerceptionNodeManager(rig_path=rig_path)
            self.addCleanup(restored.shutdown)
            self.assertEqual(restored.rig.hero_camera_id, "cam_left")

    def test_web_node_manager_full_lifecycle(self):
        mgr = PerceptionNodeManager()
        ui = PerceptionWebUI(mgr.rig, host="127.0.0.1", port=0, node_manager=mgr)
        self.addCleanup(mgr.shutdown)
        self.addCleanup(ui.stop)
        ui.start()
        base_url = ui.url.rstrip("/")

        status_code, node_status = _http_json(f"{base_url}/api/node/status")
        self.assertEqual(status_code, 200)
        self.assertFalse(node_status["server_running"])
        self.assertFalse(node_status["relay_running"])
        self.assertTrue(node_status["privacy"]["local_lan_only"])

        status_code, devices_payload = _http_json(f"{base_url}/api/devices")
        self.assertEqual(status_code, 200)
        devices = devices_payload["devices"]
        self.assertTrue(
            any(dev.get("driver") == "synthetic" for dev in devices),
            f"Expected synthetic camera device in {devices!r}",
        )

        status_code, started = _http_json(
            f"{base_url}/api/node/start",
            method="POST",
            payload={
                "mode": "synthetic",
                "cameras": 2,
                "kinds": ["rgbd", "rgb"],
                "children": 4,
                "host": "127.0.0.1",
                "control_port": 0,
                "card_port": 0,
                "fps": 30,
            },
        )
        self.assertEqual(status_code, 200)
        self.assertTrue(started["server_running"])
        self.assertIsInstance(started["control_port"], int)
        self.assertGreater(started["control_port"], 0)

        with self.assertRaises(urllib.error.HTTPError) as ctx:
            _http_json(
                f"{base_url}/api/relay/start",
                method="POST",
                payload={"server_host": "8.8.8.8", "dry_run": True},
            )
        self.assertEqual(ctx.exception.code, 400)
        err_body = json.loads(ctx.exception.read().decode("utf-8"))
        self.assertFalse(err_body.get("ok", True))
        self.assertIn("error", err_body)
        ctx.exception.close()

        status_code, relay_started = _http_json(
            f"{base_url}/api/relay/start",
            method="POST",
            payload={
                "server_host": "127.0.0.1",
                "want_card": True,
                "representation": "card",
                "dry_run": True,
            },
        )
        self.assertEqual(status_code, 200)
        self.assertTrue(relay_started["relay_running"])

        deadline = time.monotonic() + 2.0
        last_status: dict = {}
        while time.monotonic() < deadline:
            _, last_status = _http_json(f"{base_url}/api/node/status")
            stats = last_status.get("relay_stats") or {}
            if (
                stats.get("poses_relayed", 0) >= 5
                and stats.get("cards_relayed", 0) >= 1
                and stats.get("errors", -1) == 0
            ):
                break
            time.sleep(0.05)

        final_stats = last_status.get("relay_stats") or {}
        self.assertGreaterEqual(final_stats.get("poses_relayed", 0), 5, last_status)
        self.assertGreaterEqual(final_stats.get("cards_relayed", 0), 1, last_status)
        self.assertEqual(final_stats.get("errors"), 0, last_status)

        status_code, relay_stopped = _http_json(
            f"{base_url}/api/relay/stop",
            method="POST",
            payload={},
        )
        self.assertEqual(status_code, 200)
        self.assertFalse(relay_stopped["relay_running"])

        status_code, node_stopped = _http_json(
            f"{base_url}/api/node/stop",
            method="POST",
            payload={},
        )
        self.assertEqual(status_code, 200)
        self.assertFalse(node_stopped["server_running"])

    def test_selected_camera_preview_and_correspondence_calibration_are_scoped(self):
        import cv2
        import numpy as np
        from multisensor import default_kiosk_rig
        from multisensor.rig_schema import CameraRigEntry, look_at_extrinsics

        rig = default_kiosk_rig(3, kinds=["rgbd", "rgb", "rgb"])
        frames = {
            "cam_front": np.full((18, 24, 3), (32, 96, 160), dtype=np.uint8),
            "cam_left": np.full((18, 24, 3), (192, 64, 32), dtype=np.uint8),
        }
        callback_calls: list[str] = []

        def get_preview_jpeg(camera_id: str) -> bytes | None:
            callback_calls.append(camera_id)
            frame = frames.get(camera_id)
            if frame is None:
                return None
            ok, encoded = cv2.imencode(".jpg", frame)
            self.assertTrue(ok)
            return encoded.tobytes()

        ui = PerceptionWebUI(
            rig,
            host="127.0.0.1",
            port=0,
            get_preview_jpeg=get_preview_jpeg,
        )
        self.addCleanup(ui.stop)
        ui.start()
        base_url = ui.url.rstrip("/")

        preview_payloads = {}
        for camera_id in ("cam_front", "cam_left"):
            with urllib.request.urlopen(
                f"{base_url}/api/preview/{camera_id}.jpg", timeout=5.0
            ) as response:
                self.assertEqual(response.status, 200)
                self.assertEqual(response.headers.get_content_type(), "image/jpeg")
                payload = response.read()
            self.assertTrue(payload.startswith(b"\xff\xd8"))
            self.assertTrue(payload.endswith(b"\xff\xd9"))
            preview_payloads[camera_id] = payload

        self.assertNotEqual(preview_payloads["cam_front"], preview_payloads["cam_left"])
        self.assertEqual(callback_calls, ["cam_front", "cam_left"])

        selected = rig.camera("cam_left")
        untouched = rig.camera("cam_right")
        selected_before = selected.extrinsics_room.copy()
        untouched_before = untouched.extrinsics_room.copy()

        target_extrinsics = look_at_extrinsics((-2.62, 2.0, 3.6), (0.0, 0.9, 1.5))
        target = CameraRigEntry(
            camera_id=selected.camera_id,
            kind=selected.kind,
            intrinsics=selected.intrinsics,
            extrinsics_room=target_extrinsics,
        )
        points_room = np.asarray(
            [
                [-1.0, 0.25, 0.4],
                [1.0, 0.25, 0.4],
                [-1.0, 1.6, 0.4],
                [1.0, 1.6, 0.4],
                [-1.0, 0.25, 2.5],
                [1.0, 0.25, 2.5],
                [-1.0, 1.6, 2.5],
                [1.0, 1.6, 2.5],
            ],
            dtype=np.float64,
        )
        pixels_2d = [
            [float(value) for value in target.intrinsics.project(target.room_to_camera(point))]
            for point in points_room
        ]

        status_code, result = _http_json(
            f"{base_url}/api/calibrate/correspondences",
            method="POST",
            payload={
                "camera_id": selected.camera_id,
                "points_room_3d": points_room.tolist(),
                "pixels_2d": pixels_2d,
            },
        )
        self.assertEqual(status_code, 200)
        self.assertTrue(result["ok"])
        self.assertEqual(result["camera_id"], selected.camera_id)
        self.assertLess(result["rmse_px"], 1e-3)

        selected_after = ui.rig.camera(selected.camera_id).extrinsics_room
        untouched_after = ui.rig.camera(untouched.camera_id).extrinsics_room
        self.assertFalse(np.allclose(selected_after, selected_before, atol=1e-4))
        self.assertTrue(np.allclose(selected_after, target_extrinsics, atol=1e-3))
        self.assertTrue(np.array_equal(untouched_after, untouched_before))

    def test_floor_corners_calibration_html_tabs_and_vbs_launcher(self):
        import numpy as np
        from multisensor import default_kiosk_rig

        rig = default_kiosk_rig(2, kinds=["rgbd", "rgb"])
        ui = PerceptionWebUI(rig, host="127.0.0.1", port=0)
        self.addCleanup(ui.stop)
        ui.start()
        base_url = ui.url.rstrip("/")

        with urllib.request.urlopen(f"{base_url}/", timeout=5.0) as resp:
            html = resp.read().decode("utf-8")
        for token in ("Kontrol", "Kalibrasyon", "canvas", "floor_corners",
                      "Yalnız Yerel Ağ (LAN)", "Local LAN Only"):
            with self.subTest(token=token):
                self.assertIn(token, html)

        width_m, depth_m = 4.0, 3.0
        entry = rig.camera("cam_front")
        floor = [(-width_m / 2, 0.0, depth_m), (width_m / 2, 0.0, depth_m),
                 (width_m / 2, 0.0, 0.0), (-width_m / 2, 0.0, 0.0)]
        corners = []
        for point in floor:
            u, v = entry.intrinsics.project(entry.room_to_camera(np.array(point)))
            corners.append([float(u), float(v)])

        status_code, result = _http_json(
            f"{base_url}/api/calibrate/floor_corners",
            method="POST",
            payload={"camera_id": "cam_front", "width_m": width_m,
                     "depth_m": depth_m, "corners": corners},
        )
        self.assertEqual(status_code, 200)
        self.assertTrue(result["ok"])
        self.assertLess(result["rmse_px"], 1e-3)

        with self.assertRaises(urllib.error.HTTPError) as ctx:
            _http_json(
                f"{base_url}/api/calibrate/floor_corners",
                method="POST",
                payload={"camera_id": "cam_front", "width_m": -1.0,
                         "depth_m": depth_m, "corners": corners},
            )
        self.assertEqual(ctx.exception.code, 400)
        ctx.exception.close()

        vbs = _BRIDGE_DIR / "launchers" / "RayTrophi_Kontrol_Paneli.vbs"
        self.assertTrue(vbs.is_file())
        vbs_text = vbs.read_text(encoding="utf-8")
        for token in ("9710", "manager", "127.0.0.1"):
            self.assertIn(token, vbs_text)

    def test_service_installers_exist_and_linux_lf(self):
        launchers_dir = _BRIDGE_DIR / "launchers"
        win_ps1 = launchers_dir / "Kur_Web_Servisi_Windows.ps1"
        linux_sh = launchers_dir / "install_service_linux.sh"

        self.assertTrue(win_ps1.is_file(), f"Missing launcher file: {win_ps1}")
        self.assertTrue(linux_sh.is_file(), f"Missing launcher file: {linux_sh}")

        raw_linux = linux_sh.read_bytes()
        self.assertNotIn(b"\r", raw_linux, "install_service_linux.sh must use strict LF line endings")
        linux_text = raw_linux.decode("utf-8")
        self.assertIn("multisensor.cli manager", linux_text)

        win_text = win_ps1.read_text(encoding="utf-8")
        for token in ("RayTrophiPerceptionWeb", "manager", "9710"):
            with self.subTest(token=token):
                self.assertIn(token, win_text)


if __name__ == "__main__":
    unittest.main()
