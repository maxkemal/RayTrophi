"""Four ground correspondences -> projective pixel to room X/Z mapping."""
import json
import math
from pathlib import Path


def solve(matrix, rhs):
    rows = [list(map(float, row)) + [float(b)] for row, b in zip(matrix, rhs)]
    n = len(rhs)
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(rows[r][col]))
        if abs(rows[pivot][col]) < 1e-10:
            raise ValueError("degenerate calibration: use four distinct floor corners")
        rows[col], rows[pivot] = rows[pivot], rows[col]
        divisor = rows[col][col]
        rows[col] = [v / divisor for v in rows[col]]
        for r in range(n):
            if r != col:
                factor = rows[r][col]
                rows[r] = [a - factor * b for a, b in zip(rows[r], rows[col])]
    return [row[-1] for row in rows]


class GroundCalibration:
    def __init__(self, config):
        self.width, self.height = config["image_size"]
        if (type(self.width) is not int or type(self.height) is not int
                or min(self.width, self.height) <= 0):
            raise ValueError("image_size must contain positive integer pixels")
        self.yaw = float(config.get("camera_yaw_degrees", 0))
        self.pitch = float(config.get("camera_pitch_degrees", 0))
        self.roll = float(config.get("camera_roll_degrees", 0))
        if not all(math.isfinite(a) for a in (self.yaw, self.pitch, self.roll)):
            raise ValueError("camera rotation must be finite")
        pairs = config["points"]
        if len(pairs) != 4:
            raise ValueError("four pixel/room_xz correspondences required")
        matrix, rhs = [], []
        for pair in pairs:
            u, v = pair["pixel"]
            x, z = pair["room_xz"]
            if not all(math.isfinite(a) for a in (u, v, x, z)):
                raise ValueError("calibration coordinates must be finite")
            if not 0 <= u < self.width or not 0 <= v < self.height:
                raise ValueError("floor pixel outside calibrated resolution")
            # Normalize pixels to avoid unnecessarily ill-conditioned fitting.
            u, v = u / self.width, v / self.height
            matrix.extend(([u, v, 1, 0, 0, 0, -x*u, -x*v],
                           [0, 0, 0, u, v, 1, -z*u, -z*v]))
            rhs.extend((x, z))
        self.h = solve(matrix, rhs) + [1.0]
        # Centre and extent of the measured floor rectangle in room metres.
        self.room_center = (sum(p["room_xz"][0] for p in pairs) / 4.0,
                            sum(p["room_xz"][1] for p in pairs) / 4.0)
        self.room_min = (min(p["room_xz"][0] for p in pairs), min(p["room_xz"][1] for p in pairs))
        self.room_max = (max(p["room_xz"][0] for p in pairs), max(p["room_xz"][1] for p in pairs))
        a, b, c, d, e, f, g, h, i = self.h
        if abs(a*(e*i-f*h) - b*(d*i-f*g) + c*(d*h-e*g)) < 1e-10:
            raise ValueError("degenerate room coordinates")

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def project(self, u, v):
        if not all(math.isfinite(a) for a in (u, v)):
            raise ValueError("nonfinite foot pixel")
        u, v = u / self.width, v / self.height
        h = self.h
        denominator = h[6]*u + h[7]*v + h[8]
        if abs(denominator) < 1e-8:
            raise ValueError("foot pixel is on calibration horizon")
        result = ((h[0]*u + h[1]*v + h[2]) / denominator,
                  (h[3]*u + h[4]*v + h[5]) / denominator)
        if not all(math.isfinite(a) for a in result):
            raise ValueError("nonfinite calibrated position")
        return result

    def contains(self, x, z, margin=0.5):
        """Inside the measured rectangle plus margin: beyond it the homography only guesses
        (a 1 x 1 m square filling 11 % of the picture mapped the frame centre to 3.7 m)."""
        return (self.room_min[0] - margin <= x <= self.room_max[0] + margin and
                self.room_min[1] - margin <= z <= self.room_max[1] + margin)

    def camera_axes(self, u, v):
        """Room-floor unit directions of camera-right and away-from-camera at pixel (u, v).

        A horizontal image step is camera-right on the floor; an upward image step goes away
        from the camera. Orthonormalised (perspective skews the pair), sign kept, so a limb
        offset in the camera frame lands in room space without a hand-entered yaw.
        """
        try:
            x0, z0 = self.project(u, v)
            xr, zr = self.project(u + 1.0, v)
            xa, za = self.project(u, v - 1.0)
        except ValueError:
            return (1.0, 0.0), (0.0, -1.0)
        rx, rz = xr - x0, zr - z0
        ax, az = xa - x0, za - z0
        n = math.hypot(rx, rz)
        if n < 1e-9:
            return (1.0, 0.0), (0.0, -1.0)
        rx, rz = rx / n, rz / n
        dot = ax*rx + az*rz
        ax, az = ax - dot*rx, az - dot*rz
        n = math.hypot(ax, az)
        if n < 1e-9:
            return (rx, rz), (rz, -rx)
        return (rx, rz), (ax / n, az / n)

    def rotate(self, x, y, z):
        # Camera Y-up -> room: pitch about X, yaw about Y, roll about Z.
        pitch, yaw, roll = map(math.radians, (self.pitch, self.yaw, self.roll))
        y, z = math.cos(pitch)*y - math.sin(pitch)*z, math.sin(pitch)*y + math.cos(pitch)*z
        x, z = math.cos(yaw)*x + math.sin(yaw)*z, -math.sin(yaw)*x + math.cos(yaw)*z
        x, y = math.cos(roll)*x - math.sin(roll)*y, math.sin(roll)*x + math.cos(roll)*y
        return x, y, z


class RoomPlacement:
    """Room floor metres -> scene world X/Z.

    Operator calibrations (v2) are in camera space: X runs left -> right across the camera
    image, Z runs from the back edge (0) to the front edge nearest the camera, Y up. The
    scene has its own origin, so the floor is placed around its centre:
      mirror      reflect room X about the centre (players see themselves as in a mirror),
      step_scale  stretch FOOT positions away from the centre (limbs keep their real size),
      yaw         rotate about +Y (the scene's own Y-rotation sense),
      center      where the room centre lands in the scene.
    Height (Y) is unchanged: the calibrated floor is the scene's y = 0.
    """

    def __init__(self, room_center, center=(0.0, 0.0), yaw_degrees=0.0, mirror=False,
                 step_scale=1.0):
        values = (*room_center, *center, yaw_degrees, step_scale)
        if len(values) != 6 or not all(math.isfinite(float(v)) for v in values):
            raise ValueError("room placement must be finite")
        if (abs(float(yaw_degrees)) > 360 or max(abs(float(v)) for v in center) > 10000
                or not 1.0 <= float(step_scale) <= 2.0 or type(mirror) is not bool):
            raise ValueError("room placement is out of range")
        self.room_center = tuple(map(float, room_center))
        self.center = tuple(map(float, center))
        self.mirror = mirror
        self.step_scale = float(step_scale)
        yaw = math.radians(float(yaw_degrees))
        self.cos, self.sin = math.cos(yaw), math.sin(yaw)

    def _turn(self, dx, dz):
        return self.cos*dx + self.sin*dz, -self.sin*dx + self.cos*dz

    def vector(self, dx, dz):
        """A room-space offset (limb) in scene space: mirrored and turned, never scaled."""
        return self._turn(-dx if self.mirror else dx, dz)

    def point(self, x, z):
        """A room-space floor point (feet) in scene space."""
        dx, dz = x - self.room_center[0], z - self.room_center[1]
        dx, dz = self.vector(dx * self.step_scale, dz * self.step_scale)
        return self.center[0] + dx, self.center[1] + dz

    apply = point
