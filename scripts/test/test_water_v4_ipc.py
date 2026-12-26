"""Live IPC smoke test for Water V4 (water.* namespace).

Run from a separate terminal while RayTrophi Studio is open:
    python scripts/test/test_water_v4_ipc.py
"""

from __future__ import annotations

import sys
import unittest

from rt_ipc import RtIpc


class WaterV4IpcTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ipc = RtIpc()
        cls.created_ids: list[int] = []

    @classmethod
    def tearDownClass(cls) -> None:
        for body_id in cls.created_ids:
            try:
                cls.ipc.call("water.remove", id=body_id)
            except Exception:
                pass
        try:
            cls.ipc.call("water.set_time", time_mode="realtime", time_seconds=0.0)
        except Exception:
            pass

    def test_status_and_cascade_info(self) -> None:
        status = self.ipc.call("water.status")
        self.assertEqual(status.get("version"), 4)
        self.assertIn("layout_version", status)
        self.assertIn("cascade", status)

        cascade = self.ipc.call("water.cascade_info", camera_position=[0.0, 2.0, 0.0])
        self.assertIn("active_slices", cascade)
        self.assertIn("culled_slices", cascade)
        self.assertIn("slices", cascade)

    def test_turbidity(self) -> None:
        from rt_ipc import RtIpcError
        body = self.ipc.call("water.create", kind="ocean", preset="calm_ocean")["body"]
        key = int(body["id"])
        self.created_ids.append(key)
        self.assertEqual(body["material"]["turbidity"], 0.0)
        self.ipc.call("water.update", id=key, patch={"material": {"turbidity": 0.37}})
        for invalid in (-0.1, 1.01, "mud"):
            with self.assertRaises(RtIpcError):
                self.ipc.call("water.update", id=key, patch={"material": {"turbidity": invalid}})
        saved = self.ipc.call("water.get", id=key)["body"]
        self.assertAlmostEqual(saved["material"]["turbidity"], 0.37, places=5)

    def test_create_query_clip_and_remove(self) -> None:
        ocean = self.ipc.call(
            "water.create",
            name="__ipc_test_ocean",
            kind="ocean",
            preset="calm_ocean",
            is_infinite=True,
            elevation=0.0,
        )
        ocean_id = int(ocean["body"]["id"])
        self.created_ids.append(ocean_id)

        river = self.ipc.call(
            "water.create",
            name="__ipc_test_river",
            kind="river",
            preset="river",
            input_priority=10,
            river_points=[
                {"position": [0.0, 5.0, 0.0], "width": 8.0, "depth": 2.0, "flow_speed": 2.5},
                {"position": [40.0, 3.0, 0.0], "width": 10.0, "depth": 2.5, "flow_speed": 2.0},
            ],
        )
        river_id = int(river["body"]["id"])
        self.created_ids.append(river_id)

        clip = self.ipc.call(
            "water.create",
            name="__ipc_test_clip",
            kind="volume",
            volume_mode="clip",
            bounds_min=[100.0, -2.0, 100.0],
            bounds_max=[106.0, 2.0, 104.0],
        )
        clip_id = int(clip["body"]["id"])
        self.created_ids.append(clip_id)

        river_q = self.ipc.call("water.query", position=[20.0, 2.0, 0.0])
        self.assertTrue(river_q["valid"])
        self.assertEqual(river_q["body_kind"], "river")
        self.assertTrue(river_q["submerged"])
        self.assertGreater(river_q["flow_velocity"][0], 1.0)

        clip_q = self.ipc.call("water.query", position=[103.0, -1.0, 102.0])
        self.assertTrue(clip_q["clipped"])
        self.assertFalse(clip_q["valid"])

        stale_q = self.ipc.call(
            "water.query",
            position=[0.0, 0.0, 0.0],
            expected_layout_version=999999999,
        )
        self.assertTrue(stale_q["layout_mismatch"])
        self.assertFalse(stale_q["valid"])

        self.ipc.call("water.set_preset", id=ocean_id, preset="stormy_ocean")
        self.ipc.call("water.set_time", time_mode="static", time_seconds=42.5)
        status = self.ipc.call("water.status")
        self.assertAlmostEqual(status["time_seconds"], 42.5, places=3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
