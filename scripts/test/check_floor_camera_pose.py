"""Offline reference + round trip for Core/FloorCameraPose.cpp (camera pose + focal from 4 floor points).

  python scripts/test/check_floor_camera_pose.py [calibration.json]

The synthetic round trip must recover a known camera exactly; with a calibration file it
prints what the Player panel's Calibration check will show (estimated and two manual FOVs).
Keep in step with the C++: same homography, focal constraints, sign rule and frames.

Room frame: x right, y up, z toward the camera (front edge). Floor = y 0.
Pixels: u right, v down (OpenCV camera: x right, y down, z forward), principal point = centre.
"""
import json, math, sys
import numpy as np


def homography(room, pix):
    A, b = [], []
    for (X, Z), (u, v) in zip(room, pix):
        A.append([X, Z, 1, 0, 0, 0, -u * X, -u * Z]); b.append(u)
        A.append([0, 0, 0, X, Z, 1, -v * X, -v * Z]); b.append(v)
    h = np.linalg.solve(np.array(A, float), np.array(b, float))
    return np.array([[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]])


def estimate(room, pix, w, h, vfov=None):
    cx, cy = w / 2, h / 2
    H = homography(room, [(u - cx, v - cy) for u, v in pix])
    h1, h2, h3 = H[:, 0], H[:, 1], H[:, 2]
    cands = []
    den_a = h1[2] * h2[2]
    if abs(den_a) > 1e-12:
        f2 = -(h1[0] * h2[0] + h1[1] * h2[1]) / den_a
        if f2 > 0: cands.append((f2, abs(den_a)))
    den_b = h1[2] ** 2 - h2[2] ** 2
    if abs(den_b) > 1e-12:
        f2 = -(h1[0] ** 2 + h1[1] ** 2 - h2[0] ** 2 - h2[1] ** 2) / den_b
        if f2 > 0: cands.append((f2, abs(den_b)))
    if vfov:
        f = (h / 2) / math.tan(math.radians(vfov) / 2); source = "manual"
    elif cands:
        f = math.sqrt(sum(f2 * wt for f2, wt in cands) / sum(wt for _, wt in cands)); source = "estimated"
    else:
        return None
    Kinv = np.diag([1 / f, 1 / f, 1.0])
    a1, a2, a3 = Kinv @ h1, Kinv @ h2, Kinv @ h3
    lam = 2.0 / (np.linalg.norm(a1) + np.linalg.norm(a2))
    r1, r2, t = lam * a1, lam * a2, lam * a3
    if t[2] < 0:
        r1, r2, t = -r1, -r2, -t
    r1 = r1 / np.linalg.norm(r1)
    r2 = r2 - r1 * (r1 @ r2); r2 = r2 / np.linalg.norm(r2)
    r3 = np.cross(r1, r2)
    R = np.column_stack([r1, r2, r3])
    C = -R.T @ t                      # plane basis (X, Z, N), N = x cross z = -y
    pos = np.array([C[0], -C[2], C[1]])
    fwd = np.array([R[2, 0], -R[2, 2], R[2, 1]])
    up = np.array([-R[1, 0], R[1, 2], -R[1, 1]])
    vf = math.degrees(2 * math.atan((h / 2) / f))
    return {"source": source, "focal_px": f, "vfov_deg": vf, "position": pos, "forward": fwd,
            "up": up, "height_m": pos[1], "pitch_deg": math.degrees(math.asin(max(-1, min(1, fwd[1]))))}


def project(pos, fwd, up, f, w, h, P):
    z = fwd / np.linalg.norm(fwd); y = -up / np.linalg.norm(up); x = np.cross(y, z)
    d = np.array(P) - pos
    pc = np.array([d @ x, d @ y, d @ z])
    return (f * pc[0] / pc[2] + w / 2, f * pc[1] / pc[2] + h / 2)


def synthetic():
    w, h = 640, 480
    pos = np.array([2.0, 1.4, 5.0])           # 2 m in front of a 4 x 3 room, 1.4 m high
    target = np.array([2.0, 0.0, 1.0])
    fwd = target - pos; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 1, 0]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    f = (h / 2) / math.tan(math.radians(48) / 2)
    room = [(0, 0), (4, 0), (4, 3), (0, 3)]
    pix = [project(pos, fwd, up, f, w, h, (X, 0, Z)) for X, Z in room]
    e = estimate(room, pix, w, h)
    print("synthetic truth: pos", pos, "vfov 48 pitch", round(math.degrees(math.asin(fwd[1])), 2))
    print("estimated: pos", np.round(e["position"], 3), "vfov", round(e["vfov_deg"], 2),
          "pitch", round(e["pitch_deg"], 2), "up", np.round(e["up"], 3))
    assert np.allclose(e["position"], pos, atol=1e-3) and abs(e["vfov_deg"] - 48) < 0.05


def real(path):
    d = json.load(open(path, encoding="utf-8"))
    w, h = d["image_size"]
    room = [tuple(p["room_xz"]) for p in d["points"]]
    pix = [tuple(p["pixel"]) for p in d["points"]]
    for vfov in (None, 45, 55):
        e = estimate(room, pix, w, h, vfov)
        if e is None:
            print("vfov", vfov, "-> no focal estimate"); continue
        print(e["source"], "vfov %.1f" % e["vfov_deg"], "pos", np.round(e["position"], 2),
              "height %.2f pitch %.1f" % (e["height_m"], e["pitch_deg"]))
    H = homography(room, pix)
    def v_at(X, Z):
        p = H @ [X, Z, 1]; return p[1] / p[2]
    cx = d["room_size"][0] / 2
    for Z, name in ((0.0, "back"), (d["room_size"][1] - 0.05, "front")):
        print(name, "depth cm/px %.1f" % (5.0 / abs(v_at(cx, Z + 0.05) - v_at(cx, Z))))


synthetic()
if len(sys.argv) > 1:
    real(sys.argv[1])
