import math
import unittest
from rt_trail_walk import points, walk


class Player:
    def __init__(self):
        self.x = self.y = self.z = self.t = self.yaw = 0.
        self.speed = 2.
        self.ready = True
        self.cleared = self.drop = self.fail = False

    def call(self, method, **kw):
        if method == "camera.get":
            return {"position": [0, 0, 0], "target": [1, 0, 0]}
        if method == "viewport.frame_telemetry":
            return {"frames_submitted": round(self.t * 60)}
        if method == "game.objectives" and kw["operation"] == "respawn":
            self.x = 0.
            return {}
        assert method == "game.input_inject"
        if kw.get("status_only"):
            if self.fail and self.t:
                raise RuntimeError("disconnected")
            return {"ready": self.ready, "position": [self.x, self.y, self.z],
                    "yaw": self.yaw, "on_ground": not self.drop}
        if kw.get("clear"):
            self.cleared = True
            return {}
        self.yaw += kw["look_delta"][0]
        distance = self.speed * kw["move"][1] * .05
        self.x += math.cos(self.yaw) * distance
        self.z += math.sin(self.yaw) * distance
        if self.drop:
            self.y -= .15
        return {}

    def run(self, **kw):
        return walk(self.call, [[0, 0], [4, 0], [4, 4]], clock=lambda: self.t,
                    sleep=lambda dt: setattr(self, "t", self.t + dt), **kw)


class Trail(unittest.TestCase):
    def test_turn(self):
        p = Player()
        r, code = p.run()
        self.assertTrue(p.cleared)
        self.assertEqual(code, 0)
        self.assertEqual(len(r["points"]), 3)
        self.assertAlmostEqual(r["average_frame_ms"], 1000 / 60)
        self.assertLess(r["max_deviation_m"], .26)
        self.assertGreater(r["total_s"], 3)

    def test_stalled(self):
        for speed in (0, .2):
            p = Player()
            p.speed = speed
            r, code = p.run()
            self.assertEqual(code, 1)
            self.assertAlmostEqual(r["total_s"], 2)
            self.assertAlmostEqual(r["stuck_at"][0], speed * 2)
            self.assertTrue(p.cleared)

    def test_fall(self):
        p = Player()
        p.drop = True
        r, code = p.run()
        self.assertEqual(code, 1)
        self.assertEqual(len(r["falls"]), 1)

    def test_missing_controller(self):
        p = Player()
        p.ready = False
        with self.assertRaisesRegex(RuntimeError, "kontrolcüsü"):
            p.run()
        self.assertFalse(p.cleared)

    def test_start(self):
        p = Player()
        p.x = 2
        with self.assertRaisesRegex(RuntimeError, "ilk noktada"):
            p.run()
        self.assertEqual(p.run(respawn=True)[1], 0)

    def test_disconnect(self):
        p = Player()
        p.fail = True
        with self.assertRaisesRegex(RuntimeError, "disconnected"):
            p.run()
        self.assertTrue(p.cleared)

    def test_invalid(self):
        for route in ([], [[0, 0]], [[0, 0], [1]], [[0, 0], [True, 1]],
                      [[0, 0], [0, float("nan")]]):
            with self.assertRaises(ValueError):
                points(route)


if __name__ == "__main__":
    unittest.main()
