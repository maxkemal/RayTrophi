"""Whole-body actions on the same rig: leap, lie down and rise, roll over.

An action is a set of keyed channels. Each paw is either planted on the ground or carried by the
trunk; the body rests on whichever contact sphere is lowest and rolls on it without sliding.
    python rig_actions.py ../../RayTrophiStudio/assets/characters/rigs/wolf.json --out DIR
"""
import argparse, json, pathlib
import numpy as np
import rig_motion as rm
from rig_motion import rot, pitch, LEGS

G = 9.81
FPS = 60
Y, Z = [0, 1, 0], [0, 0, 1]


def track(keys, t):
    """Hermite through (time, value); flat at both ends, no overshoot between keys."""
    ts = [k[0] for k in keys]; vs = np.array([k[1] for k in keys], float)
    if t <= ts[0]: return vs[0]
    if t >= ts[-1]: return vs[-1]
    i = max(j for j in range(len(ts)) if ts[j] <= t)
    def slope(j):
        if j in (0, len(ts) - 1): return np.zeros_like(vs[0])
        a = (vs[j] - vs[j-1]) / (ts[j] - ts[j-1]); b = (vs[j+1] - vs[j]) / (ts[j+1] - ts[j])
        s = a + b
        return np.where(a * b > 0, 2 * a * b / np.where(s == 0, 1, s), 0)
    h = ts[i+1] - ts[i]; u = (t - ts[i]) / h
    return ((1+2*u)*(1-u)**2 * vs[i] + u*u*(3-2*u) * vs[i+1]
            + h * (u*(1-u)**2 * slope(i) + u*u*(u-1) * slope(i+1)))


def mix(a, b, w):  # rotation a -> b
    q = a.T @ b
    ang = np.degrees(np.arccos(np.clip((np.trace(q) - 1) / 2, -1, 1)))
    if ang < 1e-6: return a
    ax = np.array([q[2, 1] - q[1, 2], q[0, 2] - q[2, 0], q[1, 0] - q[0, 1]])
    return a if np.linalg.norm(ax) < 1e-9 else a @ rot(ax, ang * w)


class Action:
    def __init__(self, seconds, channels, legs, phases, flight=None):
        self.seconds, self.c, self.legs, self.phases, self.flight = seconds, channels, legs, phases, flight

    def get(self, name, t):
        return track(self.c.get(name, [(0, 0)]), t)

    def centre(self, t):
        c = np.array([self.get("x", t) if "x" in self.c else 0, self.get("y", t), self.get("z", t)], float)
        if self.flight:
            t0, t1, y0, y1, z0, z1 = self.flight
            vy = (y1 - y0) / (t1 - t0) + G * (t1 - t0) / 2; vz = (z1 - z0) / (t1 - t0)
            if t0 <= t <= t1:
                u = t - t0; c[1:] = y0 + vy * u - G * u * u / 2, z0 + vz * u
            else:  # meet the flight with its own velocity on both sides
                for near, far, edge, vyy in ((t0, self.crouch, (y0, z0), vy), (t1, self.settle, (y1, z1), vy - G * (t1 - t0))):
                    if min(near, far) < t < max(near, far):
                        h = near - far; u = (t - far) / h
                        a = np.array([self.get("y", far), self.get("z", far)]); b = np.array(edge)
                        v = np.array([vyy, vz])
                        c[1:] = (1+2*u)*(1-u)**2 * a + u*u*(3-2*u) * b + h * u*u*(u-1) * v
        return c


def trunk(rig, act, t):
    """Joint rotations of the trunk, head and tail, with the body frame applied to the pelvis."""
    g = lambda n: float(act.get(n, t)); local = {}
    flex, twist, bend = g("flex"), g("twist"), g("bend")
    for n, k in (("spine.1", 1.1), ("spine.2", 1.1), ("spine.3", .5), ("chest", .2)):
        local[n] = rot(Z, twist * k / 2.9) @ rot(Y, bend * k / 2.9) @ pitch(flex * k)
    line = lambda p: np.degrees(np.arctan2(p["chest"][1] - p["pelvis"][1], p["chest"][2] - p["pelvis"][2]))
    pos, _ = rig.fk(local, np.zeros(3))
    body = rot(Y, g("yaw")) @ rot(Z, g("roll")) @ pitch(g("pitch"))
    local["pelvis"] = body @ rot(Z, -twist * .5) @ pitch(line(pos) - line(rig.rest))
    neck, nod, turn = g("neck"), g("nod"), g("look")
    local["neck.1"] = rot(Y, turn * .4) @ pitch(neck * .7)
    local["neck.2"] = rot(Y, turn * .15) @ pitch(neck * .15)
    local["neck.3"] = rot(Y, turn * .2) @ pitch(neck * .15)
    local["head"] = rot(Y, turn * .25) @ pitch(nod)
    if "jaw" in rig.rest and "jaw" in act.c:
        local["jaw"] = pitch(np.clip(g("jaw"), 0, 35))
    if "jaw" in rig.rest and "jaw_yaw" in act.c:
        local["jaw"] = rot(Y, np.clip(g("jaw_yaw"), -12, 12)) @ local.get("jaw", np.eye(3))
    if "blink" in act.c:
        axis = np.array([g("blink_axis_x"), g("blink_axis_y"), g("blink_axis_z")])
        blink = float(np.clip(g("blink"), 0, 1))
        if np.linalg.norm(axis) > 1e-6:
            for side, direction in (("left_", axis), ("right_", axis * [1, -1, -1])):
                for lid, angle in (("lid.upper", g("blink_upper")), ("lid.lower", -g("blink_lower"))):
                    if side + lid in rig.rest:
                        local[side + lid] = rot(direction, blink * angle)
    for i in range(1, 5):  # each tail joint follows a little later
        late = max(0, t - .05 * i)
        local[f"tail.{i}"] = rot(Y, float(act.get("wag", late)) / 4) @ pitch(float(act.get("tail", late)) / 4 + (float(act.get("curl", late)) / 2 if i > 2 else 0))
    if "tail_base" in act.c:  # Optional gravity-hang correction, only at the tail root.
        local["tail.1"] = local["tail.1"] @ pitch(g("tail_base"))
    ear = g("ears")
    for s in ("left_", "right_"):
        local[s + "ear"] = pitch(-ear * .85); local[s + "ear.mid"] = pitch(-ear * .15)
        side = s[:-1]
        if "ear_" + side in act.c or "ear_yaw_" + side in act.c:
            own = g("ear_" + side) if "ear_" + side in act.c else ear
            local[s + "ear"] = rot(Y, g("ear_yaw_" + side)) @ pitch(-own * .85)
            local[s + "ear.mid"] = pitch(-own * .15)
    return local, body


def drape(rig, pos, world, back):
    """Soft chains (tail, ears) lie on the ground instead of passing through it."""
    for chain, r in (([f"tail.{i}" for i in (1, 2, 3, 4)] + ["tail.tip"], .018),
                     *(([s + "ear", s + "ear.mid", s + "ear.tip"], .006) for s in ("left_", "right_"))):
        for a, b in zip(chain, chain[1:]):
            d = pos[b] - pos[a]; size = np.linalg.norm(d)
            radius = max([r] + [v for joint, offset, v in rig.limb if joint == b and not any(offset)])
            if pos[b][1] < radius:
                y = float(np.clip(radius - pos[a][1], -size, size))
                flat = d * [1, 0, 1]
                flat = flat - back * min(0, flat @ back) + back * .4 * size
                want = flat / np.linalg.norm(flat) * np.sqrt(size**2 - y**2) + np.array([0, y, 0])
                axis = np.cross(d, want); s = np.linalg.norm(axis)
                if s > 1e-9:
                    turn = rot(axis, np.degrees(np.arctan2(s, d @ want)))
                    rest = chain[chain.index(a):]
                    for n in rest: world[n] = turn @ world[n]
                    for p, n in zip(rest, rest[1:]): pos[n] = pos[p] + world[p] @ (rig.rest[n] - rig.rest[p])


def soften(rig, frames, ground_push=True):
    """Tail and ears cannot snap: average each segment's direction over about a tenth of a second."""
    k = np.exp(-.5 * (np.arange(-7, 8) / 2.8)**2); k /= k.sum(); n = len(frames)
    for chain in ([f"tail.{i}" for i in (1, 2, 3, 4)] + ["tail.tip"],
                  *([s + "ear", s + "ear.mid", s + "ear.tip"] for s in ("left_", "right_"))):
        new = []
        for a, b in zip(chain, chain[1:]):
            d = np.array([f["pos"][b] - f["pos"][a] for f in frames])
            pad = np.pad(d, ((7, 7), (0, 0)), "edge")
            m = np.stack([np.convolve(pad[:, c], k, "valid") for c in range(3)], 1)
            new.append(m / np.linalg.norm(m, axis=1, keepdims=True) * np.linalg.norm(d, axis=1, keepdims=True))
        for i, f in enumerate(frames):
            for (a, b), v in zip(zip(chain, chain[1:]), new):
                r_b = max([0.0] + [rad for jj, off, rad in rig.limb if jj == b and not any(off)])
                nxt = f["pos"][a] + v[i]
                if ground_push and r_b > 0.0 and nxt[1] < r_b:
                    size = float(np.linalg.norm(v[i]))
                    dy = float(np.clip(r_b - f["pos"][a][1], -size, size))
                    flat = v[i] * [1.0, 0.0, 1.0]
                    fn = float(np.linalg.norm(flat))
                    horiz = np.sqrt(max(0.0, size * size - dy * dy))
                    ref = f["world"]["pelvis"] @ np.array([0.0, 0.0, -1.0]) * [1.0, 0.0, 1.0]
                    rn = float(np.linalg.norm(ref))
                    ref = ref / rn if rn > 1e-6 else np.array([0.0, 0.0, -1.0])
                    ref_scale = 0.25 * size
                    u_h = float(np.clip(fn / max(ref_scale, 1e-9), 0.0, 1.0))
                    w_h = u_h * u_h * (3.0 - 2.0 * u_h)
                    u_p = float(np.clip((r_b - nxt[1]) / max(0.15 * size, 1e-9), 0.0, 1.0))
                    push_w = u_p * u_p * (3.0 - 2.0 * u_p)
                    blend = flat + ref * (ref_scale * (1.0 - w_h) * push_w)
                    bn = float(np.linalg.norm(blend))
                    hdir = blend / bn if bn > 1e-6 else ref
                    nxt = f["pos"][a] + hdir * horiz + np.array([0.0, dy, 0.0])
                f["pos"][b] = nxt
    return frames


def _whittaker_smooth(y, lo, hi, lam):
    """Minimize sum_{i=lo..hi} (x_i - y_i)^2 + lam * sum_{i=lo-1..hi+1} (x_{i+1}-2x_i+x_{i-1})^2
    with x_i = y_i fixed outside [lo..hi]. Exact banded pentadiagonal Cholesky solve (1:1 C++)."""
    n = len(y)
    m = hi - lo + 1
    if m <= 0 or lam <= 0.0:
        return y.copy()
    # Build symmetric pentadiagonal matrix A (stored as d0, d1, d2) and RHS b (m x 3).
    d0 = np.ones(m, float)
    d1 = np.zeros(max(0, m - 1), float)
    d2 = np.zeros(max(0, m - 2), float)
    b = y[lo:hi + 1].copy()
    c_start = max(1, lo - 1)
    c_end = min(n - 2, hi + 1)
    for c in range(c_start, c_end + 1):
        # Term: lam * (x[c-1] - 2*x[c] + x[c+1])^2
        st = ((c - 1, 1.0), (c, -2.0), (c + 1, 1.0))
        fixed = np.zeros(3, float)
        for idx, w in st:
            if idx < lo or idx > hi:
                fixed += w * y[idx]
        for idx, w in st:
            if lo <= idx <= hi:
                r = idx - lo
                b[r] -= lam * w * fixed
                for idx2, w2 in st:
                    if lo <= idx2 <= hi and idx2 >= idx:
                        diff = idx2 - idx
                        val = lam * w * w2
                        if diff == 0:
                            d0[r] += val
                        elif diff == 1:
                            d1[r] += val
                        elif diff == 2:
                            d2[r] += val
    # Banded Cholesky factorization A = L * L^T (bandwidth 2).
    l0 = np.zeros(m, float)
    l1 = np.zeros(max(0, m - 1), float)
    l2 = np.zeros(max(0, m - 2), float)
    for i in range(m):
        s = d0[i]
        if i >= 1:
            s -= l1[i - 1] * l1[i - 1]
        if i >= 2:
            s -= l2[i - 2] * l2[i - 2]
        l0[i] = float(np.sqrt(max(s, 1e-12)))
        if i + 1 < m:
            s1 = d1[i]
            if i >= 1:
                s1 -= l1[i - 1] * l2[i - 1]
            l1[i] = s1 / l0[i]
        if i + 2 < m:
            l2[i] = d2[i] / l0[i]
    # Forward substitution L * z = b
    z = np.zeros_like(b)
    for i in range(m):
        s = b[i].copy()
        if i >= 1:
            s -= l1[i - 1] * z[i - 1]
        if i >= 2:
            s -= l2[i - 2] * z[i - 2]
        z[i] = s / l0[i]
    # Back substitution L^T * x = z
    x = np.zeros_like(b)
    for i in range(m - 1, -1, -1):
        s = z[i].copy()
        if i + 1 < m:
            s -= l1[i] * x[i + 1]
        if i + 2 < m:
            s -= l2[i] * x[i + 2]
        x[i] = s / l0[i]
    out = y.copy()
    out[lo:hi + 1] = x
    return out


def soften_legs(rig, act, frames):
    """H-4D: Whittaker-Henderson C2 smoothing of non-planted leg joints with fixed planted frames,
    preserving bone lengths, ground clearance, and bit-exact planted paws."""
    n = len(frames)
    if n < 5:
        return frames
    for leg in LEGS:
        limb = leg.split("_")[1]
        ch = {**act.legs[limb], **act.legs.get(leg, {})}
        h_keys = ch.get("hold", [(0, 1)])
        holds = np.array([float(track(h_keys, i / FPS)) for i in range(n)], float)
        air_mask = holds < 0.999
        if not np.any(air_mask):
            continue
        chain = [f"{leg}.{p}" for p in ("upper", "lower", "wrist", "toe", "tip")]
        intervals = []
        i = 0
        while i < n:
            if air_mask[i]:
                j = i
                while j + 1 < n and air_mask[j + 1]:
                    j += 1
                intervals.append((i, j))
                i = j + 1
            else:
                i += 1
        # Smooth each joint in chain order (world positions), then project onto exact bone length
        # and ground clearance. Two passes ensure ground clearance lifts stay C2 smooth.
        lens = [
            np.array([float(np.linalg.norm(f["pos"][b] - f["pos"][a])) for f in frames], float)
            for a, b in zip(chain, chain[1:])
        ]
        limb_spheres = [
            [(np.asarray(off, float), float(rad)) for jj, off, rad in rig.limb if jj == b]
            for b in chain[1:]
        ]
        # Freeze the collision sphere orientation before both smoothing passes.
        # Rendering rotations must not change the next pass's ground branch.
        collision_rotations = [np.array([f["world"][b] for f in frames])
                               for b in chain[1:]]
        tip_floor = min(0.010, float(rig.rest[f"{leg}.tip"][1]))
        for lam in (120.0, 40.0):
            for seg_idx, (a_j, b_j) in enumerate(zip(chain, chain[1:])):
                spheres_b = limb_spheres[seg_idx]
                is_tip = (b_j == f"{leg}.tip")
                seg_len = lens[seg_idx]
                pts = np.array([f["pos"][b_j] for f in frames], float)
                for lo, hi in intervals:
                    pts = _whittaker_smooth(pts, lo, hi, lam)
                for i, f in enumerate(frames):
                    if not air_mask[i]:
                        continue
                    r_b = tip_floor if is_tip else 0.0
                    if spheres_b:
                        wb = collision_rotations[seg_idx][i]
                        for off, rad in spheres_b:
                            wy = float((wb @ off)[1]) if np.any(off) else 0.0
                            r_b = max(r_b, rad - wy)
                    v = pts[i] - f["pos"][a_j]
                    vn = float(np.linalg.norm(v))
                    size = seg_len[i]
                    v = v / vn * size if vn > 1e-9 else (f["pos"][b_j] - f["pos"][a_j])
                    nxt = f["pos"][a_j] + v
                    if r_b > 0.0 and nxt[1] < r_b:
                        dy = float(np.clip(r_b - f["pos"][a_j][1], -size, size))
                        flat = v * [1.0, 0.0, 1.0]
                        fn = float(np.linalg.norm(flat))
                        horiz = float(np.sqrt(max(0.0, size * size - dy * dy)))
                        hdir = flat / fn if fn > 1e-6 else np.array([0.0, 0.0, 1.0])
                        nxt = f["pos"][a_j] + hdir * horiz + np.array([0.0, dy, 0.0])
                    f["pos"][b_j] = nxt
    return frames


def lowest(pos, world, spheres):
    best = min(((pos[j] + world[j] @ np.array(o))[1] - r, k) for k, (j, o, r) in enumerate(spheres))
    j, o, r = spheres[best[1]]
    return best[0], j, world[j].T @ (np.array([0, -r, 0]) + world[j] @ np.array(o))


def _smoothstep(x):
    u = float(np.clip(x, 0.0, 1.0))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def _fk_roll_leg(rig, leg, rest_ang, roll_deg, t_norm, extra_tuck, w_tuck=1.0):
    """Body-attached joint angles for rolling: tucked near ground, relaxed in air, within limits."""
    front = leg.endswith("front")
    side_sign = 1.0 if leg.startswith("left") else -1.0
    r_rad = np.radians(roll_deg)
    up_phase = 0.5 * (1.0 - np.cos(r_rad))
    side_phase = np.sin(r_rad) * side_sign
    wave = np.sin(2.0 * np.pi * t_norm * 2.0 + (0.0 if front else 1.2) + (0.0 if side_sign > 0 else 0.7))
    raw_tuck = (0.68 + 0.16 * (1.0 - up_phase) - 0.08 * side_phase + 0.04 * wave) * w_tuck + extra_tuck
    tuck = float(0.5 * (1.0 + np.tanh(2.0 * (raw_tuck - 0.5)))) * w_tuck
    spread = side_sign * (5.0 + 7.0 * up_phase) * w_tuck * (1.0 - 0.5 * extra_tuck)
    if front:
        el_span = max(0.0, rest_ang["front.elbow"] - (rig.limits["front.elbow"][0] + 4.0))
        wr_span = max(0.0, rest_ang["front.wrist"] - (rig.limits["front.wrist"][0] + 4.0))
        d_sh = (16.0 + 38.0 * tuck) * w_tuck
        d_el = min(el_span, 74.0) * (0.25 + 0.75 * tuck) * w_tuck
        d_wr = min(wr_span, 78.0) * (0.25 + 0.75 * tuck) * w_tuck
        return {
            f"{leg}.scapula": pitch(-6.0 * tuck * w_tuck),
            f"{leg}.upper": rot(Z, spread) @ pitch(d_sh),
            f"{leg}.lower": pitch(-d_el),
            f"{leg}.wrist": pitch(d_wr),
            f"{leg}.toe": pitch(12.0 * tuck * w_tuck),
        }
    st_span = max(0.0, rest_ang["hind.stifle"] - (rig.limits["hind.stifle"][0] + 4.0))
    hk_span = max(0.0, rest_ang["hind.hock"] - (rig.limits["hind.hock"][0] + 4.0))
    d_hip = (20.0 + 40.0 * tuck) * w_tuck
    d_st = min(st_span, 74.0) * (0.25 + 0.75 * tuck) * w_tuck
    d_hk = min(hk_span, 72.0) * (0.25 + 0.75 * tuck) * w_tuck
    return {
        f"{leg}.upper": rot(Z, spread) @ pitch(-d_hip),
        f"{leg}.lower": pitch(d_st),
        f"{leg}.wrist": pitch(-d_hk),
        f"{leg}.toe": pitch(-12.0 * tuck * w_tuck),
    }


def _limb_signed_pen(rig, pos, world, leg):
    """Signed deepest ground penetration (metres; negative above ground, positive below)."""
    prefix = leg + "."
    pen = -(pos[leg + ".tip"][1] - min(.010, rig.rest[leg + ".tip"][1]))
    for j, o, r in rig.body + rig.limb:
        if j.startswith(prefix):
            y = (pos[j] + world[j] @ np.array(o))[1] - r
            if -y > pen:
                pen = -y
    return float(pen)


def _limb_ground_pen(rig, pos, world, leg):
    return max(0.0, _limb_signed_pen(rig, pos, world, leg))


def solve(rig, act, mirror=False):
    n = int(round(act.seconds * FPS)) + 1
    mean = (rig.rest["chest"] + rig.rest["pelvis"]) / 2
    roll_fk = max((abs(float(v)) for _, v in act.c.get("roll", [(0, 0)])), default=0.0) > 120.0
    if roll_fk:
        r_pos, r_world = rig.fk({}, np.zeros(3))
        rest_ang = {leg: leg_angles(r_pos, r_world, leg) for leg in LEGS}
        leg_len = {
            leg: sum(float(np.linalg.norm(rig.rest[f"{leg}.{b}"] - rig.rest[f"{leg}.{a}"]))
                     for a, b in (("upper", "lower"), ("lower", "wrist"), ("wrist", "toe"), ("toe", "tip")))
            for leg in LEGS
        }
        # Precompute calm standing IK leg locals at t=0 (including settle and ground clearance).
        stand_local, _ = trunk(rig, act, 0.0)
        s_settle = float(act.get("settle", 0.0))
        for _ in range(4 if s_settle > 0 else 0):
            s_pos, s_world = rig.fk(stand_local, np.zeros(3))
            s_fore, s_rear = (lowest(s_pos, s_world, [b for b in rig.body if test(b[0])])[0] for test in
                              (lambda j: j == "chest" or "front" in j, lambda j: j in ("pelvis", "spine.1") or "hind" in j))
            s_along = (s_pos["chest"] - s_pos["pelvis"]) * [1, 0, 1]
            s_tilt = np.degrees(np.arctan2(s_fore - s_rear, np.linalg.norm(s_along)))
            stand_local["pelvis"] = rot(np.cross([0, 1, 0], s_along), s_settle * s_tilt) @ stand_local["pelvis"]
        s_pos, s_world = rig.fk(stand_local, np.zeros(3))
        s_root = act.centre(0.0) + mean - (s_pos["chest"] + s_pos["pelvis"]) / 2
        s_pos, s_world = rig.fk(stand_local, s_root)
        s_low = lowest(s_pos, s_world, rig.body)[0]
        s_root[1] -= min(s_low, 0.0)
        s_pos, s_world = rig.fk(stand_local, s_root)
        s_reach = []
        stand_ik = {}
        for leg in LEGS:
            limb = leg.split("_")[1]; side = 1 if leg.startswith("left") else -1
            ch = act.legs[limb]; ch = {**ch, **act.legs.get(leg, {})}
            tk0 = lambda name, d=0: track(ch.get(name, [(0, d)]), 0.0)
            rest = rig.rest[leg + ".tip"]
            m = np.array([side, 1, 1.0])
            tip = rest + np.asarray(tk0("plant", (0, 0, 0))) * m
            tip[1] = max(tip[1], min(.010, rest[1]))
            foot = rot(Y, float(tk0("toe")) * side)
            rm.solve_leg(rig, leg, s_pos, s_world, tip - rest, float(tk0("lean", -8)), float(tk0("heel")), stand_local, s_reach, 0.0, foot, 1.0)
            leg_joints = [f"{leg}.{k}" for k in (("scapula", "upper", "lower", "wrist", "toe") if limb == "front" else ("upper", "lower", "wrist", "toe"))]
            stand_ik[leg] = {k: stand_local[k].copy() for k in leg_joints}
    slide = np.zeros(3); grip = None; out = []
    for i in range(n):
        t = i / FPS
        local, body = trunk(rig, act, t)
        settle = float(act.get("settle", t))
        for _ in range(4 if settle > 0 else 0):  # weight goes to shoulders and hips, not to one point
            pos, world = rig.fk(local, np.zeros(3))
            fore, rear = (lowest(pos, world, [b for b in rig.body if test(b[0])])[0] for test in
                          (lambda j: j == "chest" or "front" in j, lambda j: j in ("pelvis", "spine.1") or "hind" in j))
            along = (pos["chest"] - pos["pelvis"]) * [1, 0, 1]
            tilt = np.degrees(np.arctan2(fore - rear, np.linalg.norm(along)))
            local["pelvis"] = rot(np.cross([0, 1, 0], along), settle * tilt) @ local["pelvis"]
        pos, world = rig.fk(local, np.zeros(3))
        root = act.centre(t) + mean - (pos["chest"] + pos["pelvis"]) / 2
        pos, world = rig.fk(local, root + slide)
        low, joint, point = lowest(pos, world, rig.body)
        carried = low < 0
        root[1] -= min(low, 0)
        if carried and grip and act.get("grip", t) > .5:  # the touching skin point stays where it was
            j, p, was = grip
            now = pos[j] + world[j] @ p
            slide[0] -= now[0] - was[0]
        pos, world = rig.fk(local, root + slide)
        low, joint, point = lowest(pos, world, rig.body)
        grip = (joint, point, pos[joint] + world[joint] @ point) if carried else None
        in_flight = act.flight is not None and act.flight[0] <= t <= act.flight[1]
        if roll_fk:
            roll_deg = float(act.get("roll", t))
            t_norm = t / max(act.seconds, 1e-6)
            ramp = max(0.55, min(0.85, act.seconds * 0.18))
            tuck_ramp = max(0.80, min(1.15, act.seconds * 0.25))
            w_fk_frame = min(_smoothstep(t / ramp), _smoothstep((act.seconds - t) / ramp))
            w_tuck = min(_smoothstep(t / tuck_ramp), _smoothstep((act.seconds - t) / tuck_ramp))
            reach, planted, wanted, hold_w, fk_w = [(0.0, "left_front", t)], {}, {}, {}, {}
            for leg in LEGS:
                limb = leg.split("_")[1]; side = 1 if leg.startswith("left") else -1
                ch = act.legs[limb]; ch = {**ch, **act.legs.get(leg, {})}
                tk = lambda name, d=0: track(ch.get(name, [(0, d)]), t)
                hold = float(tk("hold", 1))
                w_fk = w_fk_frame
                fk_w[leg] = w_fk
                rest = rig.rest[leg + ".tip"]
                m = np.array([side, 1, 1.0])
                ground = rest + np.asarray(tk("plant", (0, 0, 0))) * m + np.array([slide[0] * float(tk("follow")), 0, 0])
                planted[leg] = (w_fk_frame <= 1e-6) and hold > .999 and ground[1] < rest[1] + 1e-6
                wanted[leg] = np.array([ground[0], max(ground[1], min(.010, rest[1])), ground[2]])
                hold_w[leg] = 1.0 - w_fk
                fk_loc = _fk_roll_leg(rig, leg, rest_ang[leg], roll_deg, t_norm, 0.0, w_tuck)
                if w_fk >= 1.0 - 1e-6:
                    local.update(fk_loc)
                elif w_fk <= 1e-6:
                    local.update(stand_ik[leg])
                else:
                    for k, mat in fk_loc.items():
                        local[k] = mix(stand_ik[leg][k], mat, w_fk)
            pos, world = rig.fk(local, root + slide)
            # Step 1: smoothly increase flexion of any leg touching ground (within joint limits).
            changed = False
            for leg in LEGS:
                pen = _limb_ground_pen(rig, pos, world, leg) * w_fk_frame
                if pen > 0.0:
                    ex = _smoothstep(pen / (0.35 * leg_len[leg]))
                    fk_loc = _fk_roll_leg(rig, leg, rest_ang[leg], roll_deg, t_norm, ex, w_tuck)
                    if w_fk_frame >= 1.0 - 1e-6:
                        local.update(fk_loc)
                    else:
                        for k, mat in fk_loc.items():
                            local[k] = mix(stand_ik[leg][k], mat, w_fk_frame)
                    changed = True
            if changed:
                pos, world = rig.fk(local, root + slide)
            # Step 2: if flexion alone is not enough, lift the body smoothly (C-inf softplus
            # over signed penetration) so limbs never penetrate and root.y has no max(0,x) kink.
            signed_lift = max(_limb_signed_pen(rig, pos, world, k) for k in LEGS)
            eps_lift = 0.045 * min(leg_len.values())
            soft_lift = 0.5 * (signed_lift + float(np.sqrt(signed_lift * signed_lift + eps_lift * eps_lift))) * w_fk_frame
            lift = max(max(0.0, signed_lift), soft_lift)
            if lift > 0.0:
                root[1] += lift
                pos, world = rig.fk(local, root + slide)
        else:
            for attempt in range(6):  # a leg folded to its limit props the body up
                reach, planted, wanted, hold_w = [], {}, {}, {}
                for leg in LEGS:
                    limb = leg.split("_")[1]; side = 1 if leg.startswith("left") else -1
                    ch = act.legs[limb]; ch = {**ch, **act.legs.get(leg, {})}
                    tk = lambda name, d=0: track(ch.get(name, [(0, d)]), t)
                    hold = float(tk("hold", 1))
                    s_hold = _smoothstep(hold)
                    base = world["chest" if limb == "front" else "pelvis"]
                    anchor = pos["chest" if limb == "front" else "pelvis"]
                    rest = rig.rest[leg + ".tip"]; trunk_rest = rig.rest["chest" if limb == "front" else "pelvis"]
                    m = np.array([side, 1, 1.0])
                    ground = rest + np.asarray(tk("plant", (0, 0, 0))) * m + np.array([slide[0] * float(tk("follow")), 0, 0])
                    air = anchor + base @ (rest + np.asarray(tk("carry", (0, 0, 0))) * m - trunk_rest)
                    foot = mix(base, rot(Y, float(tk("toe")) * side), hold)
                    tip = air * (1 - hold) + ground * hold
                    tip[1] = max(tip[1], min(.010, rest[1]))     # a small paw rests lower than a centimetre
                    foot_r = foot @ rm.pitch(float(tk("heel")))
                    rest_meta = rig.rest[leg + ".wrist"] - rig.rest[leg + ".toe"]
                    rest_lean = np.degrees(np.arctan2(rest_meta[2], rest_meta[1]))
                    foot_w = foot @ rm.pitch(float(tk("lean", -8)) - rest_lean)
                    for joint, offset, radius in rig.limb:
                        if joint in (leg + ".tip", leg + ".toe"):
                            pad = rig.rest[joint] - rest + np.array(offset)
                            tip[1] = max(tip[1], radius - (foot_r @ pad)[1])
                        elif joint == leg + ".wrist":
                            ball_off = foot_r @ (rig.rest[leg + ".toe"] - rest)
                            wrist_off = foot_w @ (rest_meta + np.array(offset))
                            tip[1] = max(tip[1], radius - (ball_off[1] + wrist_off[1]))
                    rm.solve_leg(rig, leg, pos, world, tip - rest, float(tk("lean", -8)), float(tk("heel")), local, reach, t, foot, hold)
                    on_ground = ground[1] < rest[1] + 1e-6
                    planted[leg] = hold > .999 and on_ground; wanted[leg] = tip
                    hold_w[leg] = 0.0 if in_flight else (s_hold if on_ground else 0.0)
                pos, world = rig.fk(local, root + slide)
                lift = max(max(0.0, (min(.010, rig.rest[k + ".tip"][1]) * (1.0 - hold_w[k]) + wanted[k][1] * hold_w[k]) - pos[k + ".tip"][1]) for k in LEGS)
                if lift >= 2e-4:
                    root[1] += lift
                    pos, world = rig.fk(local, root + slide)
                    continue
                # H-4B: smoothly lower root within body ground clearance using smoothstep(hold).
                body_low = lowest(pos, world, rig.body)[0]
                drop = max(max(0.0, pos[k + ".tip"][1] - wanted[k][1]) * hold_w[k] for k in LEGS)
                drop = min(drop, max(0.0, body_low))
                if drop < 2e-4:
                    break
                root[1] -= drop
                pos, world = rig.fk(local, root + slide)
        drape(rig, pos, world, world["pelvis"] @ np.array([0, 0, -1.0]) * [1, 0, 1])
        out.append(dict(pos=pos, world=world, planted=planted, wanted=wanted, carried=carried,
                        touch={j for j, o, r in rig.body + rig.limb if (pos[j] + world[j] @ np.array(o))[1] - r < .006},
                        reach=max(reach)))
    frames = soften(rig, out, ground_push=True)
    if not roll_fk:
        frames = soften_legs(rig, act, frames)
    if mirror:
        reflection = np.diag([-1., 1., 1.])
        for frame in frames:
            for key in ("pos", "wanted"):
                frame[key] = rm.reflect(frame[key])
            frame["world"] = {rm.opposite(k): reflection @ r @ reflection
                              for k, r in frame["world"].items()}
            frame["planted"] = {rm.opposite(k): v for k, v in frame["planted"].items()}
            frame["touch"] = {rm.opposite(k) for k in frame["touch"]}
    return frames


def leg_angles(pos, world, leg):
    g = lambda k: pos[f"{leg}.{k}"]
    def ang(a, b, c, bone):
        u, v = a - b, c - b; h = world[f"{leg}.{bone}"] @ rm.X
        return np.degrees(np.arctan2(np.cross(v, u) @ h, u @ v)) % 360
    front = leg.endswith("front")
    femur = world["chest" if front else "pelvis"].T @ rm.unit(g("lower") - g("upper"))
    out = {"front.spread" if front else "hind.spread": np.degrees(np.arcsin(femur[0])) * (1 if leg.startswith("left") else -1)}
    if front:
        out.update({"front.shoulder": ang(g("scapula"), g("upper"), g("lower"), "upper"),
                    "front.elbow": 360 - ang(g("upper"), g("lower"), g("wrist"), "lower"),
                    "front.wrist": ang(g("lower"), g("wrist"), g("toe"), "lower")})
    else:
        out.update({"hind.stifle": ang(g("upper"), g("lower"), g("wrist"), "lower"),
                    "hind.hock": 360 - ang(g("lower"), g("wrist"), g("toe"), "lower")})
    return out


def report(rig, act, frames):
    limits = rig.limits; miss, span = {}, {}
    slip = deep = gap = 0.0; where = None
    soft = min((f["pos"][n][1], n, round(i / FPS, 2)) for i, f in enumerate(frames) for n in rig.names if "tail" in n or "ear" in n)
    for i, f in enumerate(frames):
        for leg in LEGS:
            if f["planted"][leg]:
                gap = max(gap, np.linalg.norm(f["pos"][leg + ".tip"] - f["wanted"][leg]) * 1000)
                if i and frames[i-1]["planted"][leg]:
                    d = np.linalg.norm(f["pos"][leg + ".tip"] - frames[i-1]["pos"][leg + ".tip"])
                    w = np.linalg.norm(f["wanted"][leg] - frames[i-1]["wanted"][leg])
                    if w < 1e-6: slip = max(slip, d * 1000)
            for k, v in leg_angles(f["pos"], f["world"], leg).items():
                a, b = span.get(k, (v, v)); span[k] = (min(a, v), max(b, v))
                over = max(limits[k][0] - v, v - limits[k][1])
                if over > miss.get(k, (0,))[0]: miss[k] = (round(float(over), 1), leg, round(i / FPS, 2))
        for j, o, r in rig.body + rig.limb:
            d = (f["pos"][j] + f["world"][j] @ np.array(o))[1] - r
            if d < deep: deep, where = d, (j, round(i / FPS, 2))
    q = np.array([[f["pos"][n] for n in rig.names] for f in frames])
    kick = np.abs(q[2:] - 2 * q[1:-1] + q[:-2]).max(axis=(0, 2)); worst = int(kick.argmax())
    out = dict(seconds=act.seconds, slip_mm_per_frame=round(slip, 2), paw_miss_mm=round(gap, 1),
               deepest_mm=[round(deep * 1000, 1), where], step_mm=[round(kick[worst] * 1000, 1), rig.names[worst]],
               outside_limits=miss, angles={k: [round(float(a)), round(float(b))] for k, (a, b) in span.items()})
    # How far each limb is from being a mirrored twin of the other one, in the trunk's own frame.
    twin = {}
    for limb, trunk_joint in (("front", "chest"), ("hind", "pelvis")):
        sides = [np.array([f["world"][trunk_joint].T @ (f["pos"][f"{s}_{limb}.tip"] - f["pos"][trunk_joint]) for f in frames])
                 for s in ("left", "right")]
        twin[limb] = round(float(np.linalg.norm(sides[0] * [-1, 1, 1] - sides[1], axis=1).max() * 1000))
    out["left_right_gap_mm"] = twin
    out["tail_ear_lowest_mm"] = [round(float(soft[0]) * 1000, 1), soft[1], soft[2]]
    if act.flight:
        c = np.array([(f["pos"]["chest"][1] + f["pos"]["pelvis"][1]) / 2 for f in frames])
        i0, i1 = int(np.ceil(act.flight[0] * FPS)) + 1, int(act.flight[1] * FPS) - 1
        out["flight_g"] = round(float(-np.mean(np.diff(c[i0:i1+1], 2)) * FPS**2), 2)
        out["airborne_paws_down"] = int(sum(any(f["planted"].values()) for f in frames[i0:i1]))
    return out


def actions(rig=None):
    out = {}
    for name, a in (rig.motions if rig else rm.MOTIONS)["actions"].items():
        f = a.get("flight")
        act = Action(a["seconds"], a["channels"], a["legs"], [(t, tr) for t, _, tr in a["phases"]],
                     tuple(f[k] for k in ("start", "end", "y0", "y1", "z0", "z1")) if f else None)
        if f: act.crouch, act.settle = f["crouch"], f["settle"]
        out[name] = act
    return out


def sheet(rig, solved, path):
    from PIL import Image, ImageDraw
    W, H, S = 300, 250, 215; cols = 10
    im = Image.new("RGB", (W * cols, H * 2 * len(solved)), (24, 26, 30)); dr = ImageDraw.Draw(im)
    for row, (name, frames) in enumerate(solved.items()):
        for k in range(cols):
            f = frames[round(k * (len(frames) - 1) / (cols - 1))]; p = f["pos"]
            c = (p["chest"] + p["pelvis"]) / 2
            for v in (0, 1):
                ox, oy = k * W, (row * 2 + v) * H; gy = oy + H - 30
                xy = lambda q: (ox + W / 2 + ((q[2] - c[2]) if v == 0 else -(q[0] - c[0])) * S, gy - q[1] * S)
                dr.line([(ox + 5, gy), (ox + W - 5, gy)], fill=(90, 94, 102))
                for j, o, r in rig.body:
                    x, y = xy(p[j] + f["world"][j] @ np.array(o)); r *= S; dr.ellipse([x-r, y-r, x+r, y+r], outline=(62, 66, 74))
                for n in rig.names:
                    q = rig.parent[n]
                    if q in (None, "root"): continue
                    col = (235, 150, 70) if n.startswith("left") else (80, 130, 200) if n.startswith("right") else (225, 225, 225)
                    dr.line([xy(p[q]), xy(p[n])], fill=col, width=4)
                dr.text((ox + 6, oy + 4), f"{name} {k * (len(frames)-1) / (cols-1) / FPS:.2f}s {'side' if v == 0 else 'front'}", fill="white")
    im.save(path)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("rig"); ap.add_argument("--out", required=True); a = ap.parse_args()
    rig = rm.Rig(json.loads(pathlib.Path(a.rig).read_text(encoding="utf-8")))
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    acts = actions(rig); solved = {k: solve(rig, v) for k, v in acts.items()}
    rep = {k: report(rig, acts[k], solved[k]) for k in acts}
    for k, v in rep.items(): print(k, json.dumps(v))
    (out / "actions.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    sheet(rig, solved, out / "actions.png")
    gaits = {k: rm.measure(rig, g, 48) for k, g in rm.GAITS.items()}
    clips = rm.gait_clips(rig, {k: v[0] for k, v in gaits.items()}, {k: v[1] for k, v in gaits.items()})
    parts = {"Sol ön ayak": lambda j: j in ("left_front.tip", "left_front.toe"), "Sağ ön ayak": lambda j: j in ("right_front.tip", "right_front.toe"),
             "Sol arka ayak": lambda j: j in ("left_hind.tip", "left_hind.toe"), "Sağ arka ayak": lambda j: j in ("right_hind.tip", "right_hind.toe"),
             "Göğüs, omuz": lambda j: j == "chest" or j.endswith("front.upper"), "Kalça": lambda j: j == "pelvis" or j.endswith("hind.upper"),
             "Bel": lambda j: j.startswith("spine"), "Boyun, baş": lambda j: j.startswith(("neck", "head"))}
    for k, act in acts.items():
        fr = solved[k]
        clips[k] = dict(seconds=act.seconds, action=True, phases=act.phases, report=rep[k], frames=rm.flat(rig, [f["pos"] for f in fr]),
                        contacts={n: [int(any(map(test, f["touch"]))) for f in fr] for n, test in parts.items()})
    rm.write_viewer(rig, clips, out / "viewer.html")


if __name__ == "__main__":
    main()
