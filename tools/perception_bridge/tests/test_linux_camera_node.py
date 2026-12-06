"""Regression tests for the standalone Linux camera-node startup contract.

These tests deliberately mock camera startup.  A Linux CI host should verify the
profile and HTTP lifecycle without requiring OpenCV hardware or a pose model.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
import urllib.error
import urllib.request
from unittest import mock

_BRIDGE_DIR = Path(__file__).resolve().parents[1]
if str(_BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(_BRIDGE_DIR))

from multisensor import PerceptionWebUI
from multisensor import cli
from multisensor.node_manager import PerceptionNodeManager
from package_camera_node import build_archive


def _http_json(
    url: str,
    method: str = "GET",
    payload: dict | None = None,
    extra_headers: dict[str, str] | None = None,
) -> tuple[int, dict]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {} if payload is None else {"Content-Type": "application/json"}
    headers.update(extra_headers or {})
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(request, timeout=5.0) as response:
        return response.status, json.loads(response.read().decode("utf-8"))


def _http_error_json(
    url: str,
    method: str,
    payload: dict,
) -> tuple[int, dict]:
    try:
        _http_json(url, method=method, payload=payload)
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read().decode("utf-8"))
    raise AssertionError("request unexpectedly succeeded")


def _http_error_json_with_headers(
    url: str,
    extra_headers: dict[str, str],
    method: str = "GET",
    payload: dict | None = None,
) -> tuple[int, dict]:
    try:
        _http_json(url, method=method, payload=payload, extra_headers=extra_headers)
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read().decode("utf-8"))
    raise AssertionError("request unexpectedly succeeded")


class LinuxCameraNodeTests(unittest.TestCase):
    def test_camera_archive_can_probe_with_only_its_extracted_bridge(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace = Path(tmp_dir)
            model = workspace / "fixture.task"
            model.write_bytes(b"probe does not load a model")
            archive_path = workspace / "camera.tar.gz"
            manifest = build_archive(archive_path, model)
            with tarfile.open(archive_path) as archive:
                self.assertFalse(any(name.endswith((".exe", ".dll", ".vbs"))
                                     for name in archive.getnames()))
                archive.extractall(workspace)
            package = workspace / manifest["top_level"]
            output = subprocess.run(
                [sys.executable, "-I", "-B", str(package / manifest["bridge"] / "cli.py"), "probe"],
                cwd=workspace,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(output.returncode, 0, output.stderr)
            self.assertTrue(json.loads(output.stdout)["backends"]["numpy"])

    def test_profile_is_atomic_persistent_and_rejects_synthetic(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            profile_path = Path(tmp_dir) / "nested" / "camera-profile.json"
            manager = PerceptionNodeManager(camera_profile_path=profile_path)
            self.addCleanup(manager.shutdown)

            profile = {
                "version": 1,
                "auto_start": True,
                "live_camera_count": 1,
                "driver": ["opencv"],
                "sources": [0],
                "fps": 30,
            }
            saved = manager.save_camera_profile(profile)
            self.assertEqual(saved, profile)
            self.assertEqual(json.loads(profile_path.read_text(encoding="utf-8")), profile)
            self.assertFalse(list(profile_path.parent.glob("*.tmp")))

            status = manager.status()
            self.assertTrue(status["camera_node"])
            self.assertEqual(status["camera_profile"], profile)
            self.assertEqual(Path(status["camera_profile_path"]), profile_path)
            self.assertEqual(status["camera_profile_error"], "")

            with self.assertRaises(ValueError):
                manager.save_camera_profile({**profile, "driver": "synthetic"})
            with self.assertRaises(ValueError):
                manager.save_camera_profile({**profile, "live_camera_count": 0})

    def test_saved_camera_start_uses_live_setup_and_contains_hardware_errors(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            profile_path = Path(tmp_dir) / "camera-profile.json"
            manager = PerceptionNodeManager(camera_profile_path=profile_path)
            self.addCleanup(manager.shutdown)
            profile = {
                "version": 1,
                "auto_start": True,
                "live_camera_count": 1,
                "driver": ["opencv"],
                "sources": [0],
                "fps": 30,
            }
            manager.save_camera_profile(profile)

            with mock.patch.object(
                manager,
                "start_server",
                return_value={"server_running": True, "mode": "live"},
            ) as start_server:
                result = manager.start_saved_camera()
            self.assertTrue(result["camera_node"])
            start_server.assert_called_once_with(
                {
                    "setup": "camera",
                    "mode": "live",
                    "live_camera_count": 1,
                    "driver": ["opencv"],
                    "sources": [0],
                    "fps": 30,
                }
            )

            failing = PerceptionNodeManager(camera_profile_path=profile_path)
            self.addCleanup(failing.shutdown)
            with mock.patch.object(
                failing,
                "start_server",
                side_effect=OSError("camera unavailable"),
            ):
                contained = failing.start_saved_camera()
            self.assertTrue(contained["camera_node"])
            self.assertIn("camera unavailable", contained["camera_profile_error"])

    def test_http_profile_routes_keep_panel_reachable_after_invalid_start(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            profile_path = Path(tmp_dir) / "camera-profile.json"
            manager = PerceptionNodeManager(camera_profile_path=profile_path)
            ui = PerceptionWebUI(
                manager.rig,
                host="127.0.0.1",
                port=0,
                node_manager=manager,
            )
            self.addCleanup(manager.shutdown)
            self.addCleanup(ui.stop)
            ui.start()
            base_url = ui.url.rstrip("/")

            status_code, saved = _http_json(
                f"{base_url}/api/camera/profile",
                method="POST",
                payload={
                    "version": 1,
                    "auto_start": False,
                    "live_camera_count": 1,
                    "driver": ["opencv"],
                    "sources": [0],
                    "fps": 30,
                },
            )
            self.assertEqual(status_code, 200)
            self.assertEqual(saved["camera_profile"]["driver"], ["opencv"])

            status_code, profile = _http_json(f"{base_url}/api/camera/profile")
            self.assertEqual(status_code, 200)
            self.assertEqual(profile["camera_profile"]["sources"], [0])

            status_code, invalid = _http_error_json(
                f"{base_url}/api/camera/profile",
                method="POST",
                payload={
                    "version": 1,
                    "auto_start": True,
                    "live_camera_count": 1,
                    "driver": ["synthetic"],
                    "sources": [0],
                    "fps": 30,
                },
            )
            self.assertEqual(status_code, 400)
            self.assertFalse(invalid["ok"])

            status_code, node_status = _http_json(f"{base_url}/api/node/status")
            self.assertEqual(status_code, 200)
            self.assertIn("camera_node", node_status)
            self.assertIn("camera_profile_error", node_status)

            with mock.patch.object(manager, "start_saved_camera") as start_saved:
                status_code, opted_out = _http_json(
                    f"{base_url}/api/camera/profile",
                    method="POST",
                    payload={
                        "version": 1,
                        "auto_start": False,
                        "live_camera_count": 1,
                        "driver": ["opencv"],
                        "sources": [0],
                        "fps": 30,
                    },
                )
            self.assertEqual(status_code, 200)
            start_saved.assert_not_called()
            self.assertEqual(opted_out["camera_profile"]["auto_start"], False)

            status_code, denied = _http_error_json_with_headers(
                f"{base_url}/api/camera/profile",
                method="POST",
                payload={
                    "version": 1,
                    "auto_start": False,
                    "live_camera_count": 1,
                    "driver": ["opencv"],
                    "sources": [0],
                    "fps": 30,
                },
                extra_headers={"Origin": "https://evil.example"},
            )
            self.assertEqual(status_code, 403)
            self.assertFalse(denied["ok"])

    def test_camera_only_node_start_applies_saved_profile_without_changing_legacy_start(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            profile_path = Path(tmp_dir) / "camera-profile.json"
            manager = PerceptionNodeManager(camera_profile_path=profile_path)
            ui = PerceptionWebUI(
                manager.rig,
                host="127.0.0.1",
                port=0,
                node_manager=manager,
            )
            self.addCleanup(manager.shutdown)
            self.addCleanup(ui.stop)
            ui.start()
            base_url = ui.url.rstrip("/")
            manager.save_camera_profile(
                {
                    "version": 1,
                    "auto_start": False,
                    "live_camera_count": 1,
                    "driver": ["opencv"],
                    "sources": [0],
                    "fps": 30,
                }
            )

            with mock.patch.object(
                manager,
                "start_server",
                return_value={"server_running": True, "mode": "live"},
            ) as start_server:
                status_code, started = _http_json(
                    f"{base_url}/api/node/start",
                    method="POST",
                    payload={"setup": "camera"},
                )
            self.assertEqual(status_code, 200)
            self.assertEqual(started, {"server_running": True, "mode": "live"})
            start_server.assert_called_once()

            with mock.patch.object(manager, "start_server", return_value={"mode": "synthetic"}) as legacy:
                _http_json(
                    f"{base_url}/api/node/start",
                    method="POST",
                    payload={"mode": "synthetic", "cameras": 2},
                )
            self.assertEqual(legacy.call_args.args[0], {"mode": "synthetic", "cameras": 2})

    def test_invalid_profile_json_keeps_status_panel_reachable(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            profile_path = Path(tmp_dir) / "camera-profile.json"
            profile_path.write_text("{not-json", encoding="utf-8")
            manager = PerceptionNodeManager(camera_profile_path=profile_path)
            ui = PerceptionWebUI(
                manager.rig,
                host="127.0.0.1",
                port=0,
                node_manager=manager,
            )
            self.addCleanup(manager.shutdown)
            self.addCleanup(ui.stop)
            ui.start()

            status_code, status = _http_json(f"{ui.url.rstrip('/')}/api/node/status")
            self.assertEqual(status_code, 200)
            self.assertTrue(status["camera_node"])
            self.assertIsNone(status["camera_profile"])
            self.assertIn("Cannot load camera profile", status["camera_profile_error"])

    def test_manager_cli_exposes_camera_profile_flag(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            profile_path = Path(tmp_dir) / "camera-profile.json"
            args = cli.build_parser().parse_args(
                ["manager", "--camera-profile", str(profile_path)]
            )
            self.assertEqual(Path(args.camera_profile), profile_path)


if __name__ == "__main__":
    unittest.main()
