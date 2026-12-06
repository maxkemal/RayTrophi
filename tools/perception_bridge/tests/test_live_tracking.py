"""HTTP contract tests for the synthetic live-tracking preview surface."""

import base64
import json
from pathlib import Path
import sys
import time
import unittest
import urllib.parse
import urllib.request

import cv2
import numpy as np

_BRIDGE_DIR = Path(__file__).resolve().parents[1]
if str(_BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(_BRIDGE_DIR))

from multisensor import PerceptionWebUI
from multisensor.live_monitor import LiveMonitor
from multisensor.node_manager import PerceptionNodeManager
from multisensor.sensor_adapter import CameraObservation, PersonObservation


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {} if payload is None else {"Content-Type": "application/json"}
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(request, timeout=5.0) as response:
        return json.loads(response.read().decode("utf-8"))


class LiveTrackingPreviewTests(unittest.TestCase):
    def setUp(self) -> None:
        self.manager = PerceptionNodeManager()
        self.ui = PerceptionWebUI(
            self.manager.rig,
            host="127.0.0.1",
            port=0,
            node_manager=self.manager,
        )
        self.addCleanup(self.ui.stop)
        self.addCleanup(self.manager.shutdown)
        self.ui.start()
        self.base_url = self.ui.url.rstrip("/")

    def _start_synthetic(self) -> dict:
        return _http_json(
            f"{self.base_url}/api/node/start",
            method="POST",
            payload={
                "setup": "same_pc",
                "mode": "synthetic",
                "cameras": 2,
                "kinds": ["rgbd", "rgb"],
                "children": 2,
                "fps": 30,
                "control_port": 0,
                "card_port": 0,
            },
        )

    def _wait_for_pose(self, previous_session: str | None = None) -> dict:
        deadline = time.monotonic() + 3.0
        latest: dict = {}
        while time.monotonic() < deadline:
            latest = _http_json(f"{self.base_url}/api/live/pose")
            if (
                latest.get("session")
                and (latest.get("pose") or {}).get("persons")
                and (
                    previous_session is None
                    or latest.get("session") != previous_session
                )
            ):
                return latest
            time.sleep(0.03)
        self.fail(f"synthetic pose did not become live: {latest!r}")

    def test_synthetic_pose_camera_and_on_demand_card_preview(self):
        started = self._start_synthetic()
        self.assertTrue(started["server_running"])
        self.assertGreater(started["control_port"], 0)
        self.assertGreater(started["card_port"], 0)

        status = _http_json(f"{self.base_url}/api/node/status")
        self.assertFalse(status["relay_running"])
        self.assertEqual(status["health"]["relay_phase"], "idle")

        pose_payload = self._wait_for_pose()
        self.assertIsInstance(pose_payload["session"], str)
        self.assertIn(pose_payload["mode"], ("synthetic", "live"))
        self.assertGreaterEqual(pose_payload["age_seconds"], 0.0)
        self.assertIsInstance(pose_payload["pose"]["t"], (int, float))
        self.assertGreater(len(pose_payload["pose"]["persons"]), 0)
        self.assertIn("room_bounds", pose_payload)
        self.assertIn("calibration_revision", pose_payload)
        self.assertIsInstance(pose_payload["cameras"], list)
        self.assertGreaterEqual(len(pose_payload["cameras"]), 2)
        self.assertTrue(pose_payload["hero_camera_id"])

        camera_id = pose_payload["cameras"][0]["camera_id"]
        camera_url = (
            f"{self.base_url}/api/live/camera/"
            f"{urllib.parse.quote(camera_id, safe='')}"
        )
        camera_payload = _http_json(camera_url)
        self.assertEqual(camera_payload["camera_id"], camera_id)
        self.assertIsInstance(camera_payload["seq"], int)
        self.assertGreaterEqual(camera_payload["seq"], 0)
        self.assertGreaterEqual(camera_payload["age_seconds"], 0.0)
        self.assertGreater(camera_payload["width"], 0)
        self.assertGreater(camera_payload["height"], 0)
        self.assertIsNone(camera_payload["image_jpeg"])
        self.assertGreater(len(camera_payload["persons"]), 0)
        joints = next(iter(camera_payload["persons"]))["joints"]
        self.assertTrue(joints)
        self.assertTrue(all(len(point) == 3 for point in joints.values()))

        card_url = (
            f"{self.base_url}/api/live/card?camera_id="
            f"{urllib.parse.quote(camera_id, safe='')}"
        )
        first_card = _http_json(card_url)
        self.assertEqual(first_card["camera_id"], pose_payload["hero_camera_id"])
        self.assertIsNone(first_card["card"])

        deadline = time.monotonic() + 3.0
        card_payload = first_card
        while time.monotonic() < deadline:
            card_payload = _http_json(card_url)
            if card_payload.get("png"):
                break
            time.sleep(0.04)
        self.assertTrue(card_payload.get("png"), card_payload)
        png = base64.b64decode(card_payload["png"], validate=True)
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertGreaterEqual(card_payload["seq"], 1)
        self.assertGreater(card_payload["card_height"], 0.0)
        self.assertIsInstance(card_payload["anchor_x"], (int, float))
        self.assertIsInstance(card_payload["anchor_z"], (int, float))

    def test_camera_snapshot_matches_rgb_and_observation_from_the_same_frame(self):
        monitor = LiveMonitor("live")
        for seq, color, u in ((10, (255, 0, 0), 12), (11, (0, 0, 255), 24)):
            image = np.full((64, 80, 3), color, dtype=np.uint8)
            detection = PersonObservation(1, 0.8, {"head": (u, 20, 0.9)})
            monitor.record_camera(CameraObservation("cam", 1, seq, "rgb", [detection]), 80, 64, image)
            frame = monitor.camera_payload("cam")
            self.assertEqual(frame["seq"], seq)
            self.assertEqual(frame["persons"][0]["joints"]["head"], [u, 20, 0.9])
            data = np.frombuffer(base64.b64decode(frame["image_jpeg"]), dtype=np.uint8)
            decoded = cv2.imdecode(data, cv2.IMREAD_COLOR)
            self.assertEqual(tuple(decoded.shape[:2]), (frame["height"], frame["width"]))
            self.assertEqual(int(np.argmax(decoded[30, 40, ::-1])), int(np.argmax(color)))

    def test_restart_rotates_session_and_discards_old_capture_identity(self):
        self._start_synthetic()
        before = self._wait_for_pose()
        old_session = before["session"]

        stopped = _http_json(
            f"{self.base_url}/api/node/stop",
            method="POST",
            payload={},
        )
        self.assertFalse(stopped["server_running"])
        restarted = self._start_synthetic()
        self.assertTrue(restarted["server_running"])

        after = self._wait_for_pose(previous_session=old_session)
        self.assertNotEqual(after["session"], old_session)
        self.assertGreaterEqual(after["pose"]["t"], 0.0)

        camera_id = after["hero_camera_id"]
        card_url = (
            f"{self.base_url}/api/live/card?camera_id="
            f"{urllib.parse.quote(camera_id, safe='')}"
        )
        fresh_demand = _http_json(card_url)
        self.assertEqual(fresh_demand["camera_id"], camera_id)
        self.assertIsNone(fresh_demand["card"])


if __name__ == "__main__":
    unittest.main()
