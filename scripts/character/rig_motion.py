"""Reference solver for an anatomical quadruped rig: digitigrade IK, gaits, measurements.

Engine independent; src/Animation/RigMotionSolver.cpp is the C++ port and must reproduce its numbers
(check_port.py compares them). Both read the same rig and motion files.
    python rig_motion.py ASSETS/rigs/wolf.json --out DIR      writes report.json, viewer.html, sheet.png
with ASSETS = RayTrophiStudio/assets/characters
"""
import argparse, copy, json, pathlib
import numpy as np

X = np.array([1.0, 0, 0])
LEGS = ("left_hind", "left_front", "right_hind", "right_front")
ASSETS = pathlib.Path(__file__).resolve().parents[2] / "RayTrophiStudio/assets/characters"
MOTIONS = json.loads((ASSETS / "motions/quadruped.json").read_text(encoding="utf-8"))


def motion_library(name):
    """A motion set by name. A set with a "base" lists only what it changes or adds."""
    if name == "quadruped": return MOTIONS
    own = json.loads((ASSETS / f"motions/{name}.json").read_text(encoding="utf-8")); base = motion_library(own["base"])
    return {**own, **{group: {**base[group], **own.get(group, {})} for group in ("gaits", "actions")}}


def unit(v):
    return v / np.linalg.norm(v)


def rot(axis, degrees):
    a = np.radians(degrees); x, y, z = unit(np.asarray(axis, float))
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def pitch(d):  # positive tips the front end down
    return rot(X, d)


def frame(direction, hinge):
    y = unit(direction); z = unit(np.cross(hinge, y))
    return np.column_stack([np.cross(y, z), y, z])


def scale_motions(motions, scale):
    """Scale lengths by species hip ratio and times by sqrt(ratio) so gravity stays 9.81 m/s^2."""
    if abs(scale - 1.0) < 1e-12:
        return motions
    out = copy.deepcopy(motions)
    ts = float(np.sqrt(scale))
    for g in out.get("gaits", {}).values():
        g["seconds"] *= ts
        for k in ("stride", "lift", "drop", "bob"):
            if k in g:
                g[k] *= scale
    for a in out.get("actions", {}).values():
        a["seconds"] *= ts
        if "phases" in a:
            a["phases"] = [[p[0] * ts, *p[1:]] for p in a["phases"]]
        for cname, keys in a.get("channels", {}).items():
            ls = scale if cname in ("x", "y", "z") else 1.0
            a["channels"][cname] = [[t * ts, v * ls] for t, v in keys]
        for leg in a.get("legs", {}).values():
            for cname, keys in leg.items():
                if cname in ("plant", "carry"):
                    leg[cname] = [[t * ts, [v[0] * scale, v[1] * scale, v[2] * scale]] for t, v in keys]
                else:
                    leg[cname] = [[t * ts, v] for t, v in keys]
        if a.get("flight"):
            f = a["flight"]
            for k in ("start", "end", "crouch", "settle"):
                f[k] *= ts
            for k in ("y0", "y1", "z0", "z1"):
                f[k] *= scale
        for ev in a.get("events", []):
            ev["time"] *= ts
    return out


class Rig:
    def __init__(self, spec):
        rows = [(n, p, np.array(q, float)) for n, p, q in spec["joints"]]
        flip = np.array([-1.0, 1, 1])
        rows += [(n.replace("left_", "right_", 1), p.replace("left_", "right_", 1), q * flip)
                 for n, p, q in rows if n.startswith("left_")]
        self.names = [r[0] for r in rows]
        self.parent = {n: p for n, p, _ in rows}
        self.rest = {n: q for n, _, q in rows}
        self.limits = spec["limits_deg"]
        motions = motion_library(spec.get("motions", spec["plan"]))
        ref_hip = float(motions.get("reference_hip_height", 0.645))
        self.motions = scale_motions(motions, float(self.rest["pelvis"][1]) / ref_hip)
        self.body, self.limb = spec["body_contacts"], spec["limb_contacts"]  # joint, offset at rest, radius
        for key, length in spec["bone_lengths_m"].items():  # exact published bone lengths
            limb, bone = key.split(".")
            nxt = {"upper": "lower", "lower": "wrist"}[bone]
            for side in ("left_", "right_"):
                a, b = f"{side}{limb}.{bone}", f"{side}{limb}.{nxt}"
                got = np.linalg.norm(self.rest[b] - self.rest[a])
                assert abs(got - length) < 0.004, (key, got)

    def fk(self, local, root):
        """local: joint -> 3x3 rotation relative to the parent. Returns world positions, rotations."""
        pos, world = {}, {}
        for n in self.names:
            p = self.parent[n]
            r = local.get(n, np.eye(3))
            if p is None:
                pos[n], world[n] = root, r
            else:
                pos[n] = pos[p] + world[p] @ (self.rest[n] - self.rest[p])
                world[n] = world[p] @ r
        return pos, world


def keyed(keys, t):
    """Periodic monotone-tangent Hermite through (phase, value) keys."""
    k = sorted(keys); n = len(k)
    xs = [a for a, _ in k]; ys = [b for _, b in k]
    i = max((j for j in range(n) if xs[j] <= t), default=n - 1)
    def at(j):
        return xs[j % n] + j // n, ys[j % n]
    base = i if xs[i] <= t else i - n
    def slope(j):
        (x0, y0), (x1, y1), (x2, y2) = at(j - 1), at(j), at(j + 1)
        a, b = (y1 - y0) / (x1 - x0), (y2 - y1) / (x2 - x1)
        return 0.0 if a * b <= 0 else 2 * a * b / (a + b)
    (x0, y0), (x1, y1) = at(base), at(base + 1)
    h = x1 - x0; u = (t - x0) / h
    return ((1 + 2*u) * (1-u)**2 * y0 + u*u * (3 - 2*u) * y1
            + h * (u * (1-u)**2 * slope(base) + u*u * (u-1) * slope(base + 1)))


# touchdown: phase at which the paw lands. Angles in degrees.
GAITS = MOTIONS["gaits"]

# Ear cartilage: (natural frequency Hz, damping ratio). The muscle sets the pose, this only adds lag.
EAR = {"base": (8.0, .60), "mid": (5.5, .40)}
EAR_LIMIT = 9.0  # degrees either way; cartilage stiffens before it folds


def paw(gait, limb, tt):
    """Paw-ball offset, metapodial lean (forward +) and heel-off angle at this leg's phase."""
    d, s = gait["duty"], gait["stride"]
    f = (tt - d) / (1 - d)
    z = s * (d / 2 - tt)
    y = 0.0
    if f > 0:
        # Leaves and meets the ground at ground speed, without a long overshoot at high speed.
        w, settle = 1 - d, min(1 - d, .26)
        fade = lambda u: u * (1 - u)**3 if u < 1 else 0.0
        z = s * d * (f**3 * (10 - 15*f + 6*f*f) - .5)
        z += s * settle * (fade((1 - f) * w / settle) - fade(f * w / settle))
        y = gait["lift"] * 64 * (f * (1 - f))**3
    w = 1 - d
    if limb == "front":
        lean = keyed([(0, -20), (d*.5, -9), (d, 30), (d + w*.38, gait.get("fold", 86)), (d + w*.78, 5)], tt)
    else:
        lean = keyed([(0, -24), (d*.5, -6), (d, 30),
                      (d + w*.35, gait.get("hind_swing_lean", 22)),
                      (d + w*.80, gait.get("hind_reach_lean", -24))], tt)
    heel = keyed([(0, 0), (d*.68, 0), (d, 34), (d + w*.35, 48), (d + w*.85, -4)], tt)
    return np.array([0, y, z]), lean, heel


def front_swing(gait, rig, leg, phase, lean, heel):
    """H-5: share swing flexion between elbow/carpus, curl the digit
    toward the palm. Keep the old paw timing and all planted samples exact."""
    cfg = gait.get("front_swing")
    if not cfg or not leg.endswith("front") or not gait["duty"] < phase < 1.0:
        return lean, heel
    f = (phase - gait["duty"]) / (1.0 - gait["duty"])
    def smooth(x):
        u = float(np.clip(x, 0.0, 1.0))
        return u*u*u*(10.0 - 15.0*u + 6.0*u*u)
    blend = smooth(f/.12) * smooth((1-f)/.12)
    ramp = cfg["digit_release_fraction"]
    toe_blend = smooth(f/ramp) * smooth((1-f)/ramp)
    middle = cfg["lean_peak_deg"]
    authored = (30 + (middle-30)*smooth(f/.38) if f < .38 else
                middle + (-20-middle)*smooth((f-.38)/.62))
    meta = rig.rest[leg+".wrist"] - rig.rest[leg+".toe"]
    rest_lean = np.degrees(np.arctan2(meta[2], meta[1]))
    # The toe's local pitch is heel - (lean - restLean). Positive flexes
    # the distal toe toward the palmar side; the old swing drove it negative.
    old_curl = heel - (lean-rest_lean)
    target = cfg["digit_curl_deg"] * np.sin(np.pi*f)**2
    lean += (authored-lean)*blend
    curl = old_curl + (target-old_curl)*toe_blend
    return lean, lean-rest_lean+curl


def solve_leg(rig, leg, pos, world, target, lean, heel, local, reach, frame_id, foot=None, hold=0.0):
    """target: toe tip minus its rest position. foot: world rotation of the paw for actions; the
    knee then bends in the trunk's own frame, or along the paw when it is planted (hold = 1), and the joint limits hold even if the paw must miss."""
    front = leg.endswith("front")
    J = {k: f"{leg}.{k}" for k in ("scapula", "upper", "lower", "wrist", "toe", "tip")}
    R = rig.rest
    trunk = rig.parent[J["scapula"] if front else J["upper"]]
    # Heel-off: the ball rises around the planted toe tip.
    F = np.eye(3) if foot is None else foot
    foot_r = F @ pitch(heel)
    tip = R[J["tip"]] + target
    ball = tip + foot_r @ (R[J["toe"]] - R[J["tip"]])
    rest_meta = R[J["wrist"]] - R[J["toe"]]
    rest_lean = np.degrees(np.arctan2(rest_meta[2], rest_meta[1]))
    wrist = ball + F @ pitch(lean - rest_lean) @ rest_meta
    if front:  # the shoulder blade swings and glides on the rib cage with the paw
        if foot is None:
            swing = float(np.clip(target[2] * 62, -17, 17))
        else:
            inside = world[trunk].T @ (tip - pos[trunk]) - (R[J["tip"]] - R[trunk])
            swing = float(20 * np.tanh(inside[2] * 3.1))
        local[J["scapula"]] = pitch(-swing)
        world[J["scapula"]] = world[trunk] @ local[J["scapula"]]
        base = pos[trunk] + world[trunk] @ (R[J["scapula"]] - R[trunk])
        hip = base + world[J["scapula"]] @ (R[J["upper"]] - R[J["scapula"]])
        up = world[J["scapula"]]
    else:
        hip = pos[trunk] + world[trunk] @ (R[J["upper"]] - R[trunk])
        up = world[trunk]
    a = np.linalg.norm(R[J["lower"]] - R[J["upper"]])
    b = np.linalg.norm(R[J["wrist"]] - R[J["lower"]])
    smoothstep = lambda x: (lambda u: u * u * (3.0 - 2.0 * u))(float(np.clip(x, 0.0, 1.0)))
    side_sign = 1.0 if leg.startswith("left") else -1.0
    # H-4B: smoothly blend metapodial upright rotation with smoothstep(hold) so planted paws
    # stay locked without snapping across hold == 0.999.
    eff_lean = lean
    if foot is not None and hold > 1e-6:
        h_w = smoothstep(hold)
        lo, hi = rig.limits["front.elbow" if front else "hind.stifle"]
        d_max = float(np.sqrt(a*a + b*b - 2*a*b * np.cos(np.radians(hi - .5))))
        if np.linalg.norm(wrist - hip) > d_max:
            to_hip = F.T @ (hip - ball)
            if abs(to_hip[1]) > 1e-6 or abs(to_hip[2]) > 1e-6:
                hip_lean = np.degrees(np.arctan2(to_hip[2], to_hip[1]))
                meta_len = float(np.linalg.norm(rest_meta))
                # Binary search smallest blend from authored lean toward hip_lean that fits d_max.
                t_lo, t_hi = 0.0, 1.0
                diff = ((hip_lean - lean + 180.0) % 360.0) - 180.0
                for _ in range(10):
                    tm = 0.5 * (t_lo + t_hi)
                    cand_lean = lean + diff * tm
                    cand_w = ball + F @ pitch(cand_lean - rest_lean) @ rest_meta
                    if np.linalg.norm(cand_w - hip) <= d_max:
                        t_hi = tm
                    else:
                        t_lo = tm
                if meta_len > 1e-6:
                    eff_lean = lean + diff * t_hi * h_w
                    wrist = ball + F @ pitch(eff_lean - rest_lean) @ rest_meta
    delta = wrist - hip; dist = np.linalg.norm(delta)
    reach.append((dist / (a + b), leg, frame_id))
    dist_c = min(dist, 0.9995 * (a + b))
    if foot is not None:
        lo, hi = rig.limits["front.elbow" if front else "hind.stifle"]
        span = lambda deg: np.sqrt(a*a + b*b - 2*a*b * np.cos(np.radians(deg)))
        dist_c = float(np.clip(dist, span(lo + .5), span(hi - .5)))
    axis = delta / dist if dist > 1e-9 else np.array([0.0, -1.0, 0.0])
    # H-4B: keep carried/rolling distal limb contact spheres (wrist, toe, tip) above ground
    # with smoothstep(1 - hold) blend and a smooth horizontal fallback near vertical.
    air_w = 1.0 - smoothstep(hold) if foot is not None else 0.0
    if foot is not None and air_w > 1e-6 and dist_c > 1e-6:
        r_wrist = max([0.0] + [v for joint, offset, v in rig.limb if joint == J["wrist"] and not any(offset)])
        r_toe = max([0.0] + [v for joint, offset, v in rig.limb if joint == J["toe"] and not any(offset)])
        r_tip = max([0.0] + [v for joint, offset, v in rig.limb if joint == J["tip"] and not any(offset)])
        meta_down = (F @ pitch(eff_lean - rest_lean)) @ (R[J["toe"]] - R[J["wrist"]])
        tip_down = foot_r @ (R[J["tip"]] - R[J["toe"]])
        min_end_y = max(r_wrist, r_toe - meta_down[1], r_tip - (meta_down[1] + tip_down[1]))
        if hip[1] + axis[1] * dist_c < min_end_y:
            want_y = float(np.clip((min_end_y - hip[1]) / dist_c, -1.0, 1.0))
            new_y = float(axis[1] + (want_y - axis[1]) * air_w)
            push_w = smoothstep((new_y - axis[1]) / 0.15)
            hx, hz = float(axis[0]), float(axis[2])
            hlen = float(np.hypot(hx, hz))
            hscale = float(np.sqrt(max(0.0, 1.0 - new_y * new_y)))
            ref_v = world[trunk] @ np.array([side_sign, 0.0, 0.35 if front else -0.35])
            rx, rz = float(ref_v[0]), float(ref_v[2])
            rlen = float(np.hypot(rx, rz))
            if rlen < 1e-6:
                ref_v = world[trunk] @ np.array([0.0, 0.0, 1.0 if front else -1.0])
                rx, rz = float(ref_v[0]), float(ref_v[2])
                rlen = float(np.hypot(rx, rz))
            if rlen > 1e-6:
                rx /= rlen; rz /= rlen
            else:
                rx, rz = side_sign, 0.0
            # Blend horizontal direction smoothly toward the stable trunk axis only as much as
            # the ground push actually lifts the limb (push_w) and when near vertical (1 - w_h).
            ref_scale = 0.45
            w_ref = (1.0 - smoothstep(hlen / ref_scale)) * push_w
            px, pz = -rz * side_sign, rx * side_sign
            opp = float(np.clip(-(hx * rx + hz * rz) / max(hlen, 1e-6), 0.0, 1.0))
            bx = hx + rx * (ref_scale * w_ref) + px * (0.20 * ref_scale * w_ref * opp)
            bz = hz + rz * (ref_scale * w_ref) + pz * (0.20 * ref_scale * w_ref * opp)
            blen = float(np.hypot(bx, bz))
            if blen > 1e-6:
                bx /= blen; bz /= blen
            else:
                bx, bz = rx, rz
            axis = np.array([bx * hscale, new_y, bz * hscale])
    pole = np.array([0, 0, -1.0 if front else 1.0])
    rest_pole = pole
    if foot is not None: pole = unit(world[trunk] @ pole * (1.05 - hold) + foot @ pole * hold)
    bend_raw = pole - axis * (pole @ axis)
    if foot is not None:
        bn = float(np.linalg.norm(bend_raw))
        if bn < 0.35:
            # Near pole||axis singularity, blend smoothly toward world +Y (never flips during roll).
            up_fb = np.array([0.0, 1.0, 0.0]) - axis * axis[1]
            un = float(np.linalg.norm(up_fb))
            if un > 1e-6:
                bend_raw = bend_raw + (up_fb / un) * (0.35 * (1.0 - smoothstep(bn / 0.35)))
    bend = unit(bend_raw)
    along = (a*a - b*b + dist_c**2) / (2 * dist_c)
    rad = np.sqrt(max(0, a*a - along**2))
    if foot is not None:
        r_knee = max([0.0] + [v for joint, offset, v in rig.limb if joint == J["lower"] and not any(offset)])
        center = hip + axis * along
        if r_knee > 0.0 and rad > 1e-6 and center[1] + bend[1] * rad < r_knee:
            up_perp = np.array([0.0, 1.0, 0.0]) - axis * axis[1]
            amp = float(np.linalg.norm(up_perp))
            if amp > 1e-9:
                up_hat = up_perp / amp
                need = (r_knee - center[1]) / rad
                if need >= amp * 0.999:
                    bend = up_hat
                else:
                    # Continuous closed-form lift from bend toward up_hat (no atan2/branch flip).
                    c = float(np.clip(bend @ up_hat, -0.9999, 0.9999))
                    s = float(np.clip(need / amp, -0.9999, 0.9999))
                    if s > c:
                        k = -c + s * float(np.sqrt(max(0.0, (1.0 - c * c) / max(1e-6, 1.0 - s * s))))
                        cand = bend + up_hat * max(0.0, k)
                        cn = float(np.linalg.norm(cand))
                        bend = cand / cn if cn > 1e-6 else up_hat
    knee = hip + axis * along + bend * rad
    end = hip + axis * dist_c
    side = 1.0 if front else -1.0
    hinge = unit(np.cross(axis, bend)) * side
    rd = R[J["wrist"]] - R[J["upper"]]; rb = unit(rest_pole - unit(rd) * (rest_pole @ unit(rd)))
    rest_hinge = unit(np.cross(unit(rd), rb)) * side
    for joint, now, was in ((J["upper"], knee - hip, R[J["lower"]] - R[J["upper"]]),
                            (J["lower"], end - knee, R[J["wrist"]] - R[J["lower"]])):
        world[joint] = frame(now, hinge) @ frame(was, rest_hinge).T
        local[joint] = up.T @ world[joint]; up = world[joint]
    local[J["wrist"]] = up.T @ F @ pitch(eff_lean - rest_lean)
    local[J["toe"]] = pitch(eff_lean - rest_lean).T @ pitch(heel)


def aim_head(rig, gait, t, beat, local, world):
    """Neck base carries the reach, the middle keeps its curve, the skull joint keeps the gaze level."""
    lean = np.degrees(np.arcsin(np.clip(-world["chest"][1, 2], -1, 1)))  # chest pitch, + is nose down
    pump = 2.0 * np.sin(2 * np.pi * (beat * t + .35))  # small counterweight nod
    level = world["chest"].T @ pitch(lean * .15)       # gives back 85 % of what the trunk does
    local["neck.1"] = level @ pitch(gait["neck"] * .75 + pump)
    local["neck.2"] = pitch(gait["neck"] * .15 - .2 * pump)
    local["neck.3"] = pitch(-gait["neck"] * .25 - .3 * pump)
    up = world["chest"] @ local["neck.1"] @ local["neck.2"] @ local["neck.3"]
    local["head"] = up.T @ pitch(gait["nose"] + .1 * lean)


def ears(rig, gait, solved, dt):
    """Damped springs driven by the head's own acceleration, run until the cycle repeats."""
    heads = np.array([pos["head"] for pos, *_ in solved]); n = len(solved)
    acc = (np.roll(heads, -1, 0) - 2 * heads + np.roll(heads, 1, 0)) / dt**2
    length = np.linalg.norm(rig.rest["left_ear.tip"] - rig.rest["left_ear"])
    swing = {}
    for part, (hz, zeta) in EAR.items():
        w = 2 * np.pi * hz; x = v = 0.0; out = np.zeros(n); steps = 16; h = dt / steps
        back = np.radians(gait["ears"] * (.85 if part == "base" else 1))
        for lap in range(14):
            for i in range(n):
                a = acc[i]
                # Inertia pushes the ear against the head's acceleration, across its own direction.
                push = (a[2] * np.cos(back) + a[1] * np.sin(back)) / length
                for _ in range(steps):
                    v += (push - w * w * x - 2 * zeta * w * v) * h; x += v * h
                out[(i + 1) % n] = EAR_LIMIT * np.tanh(np.degrees(x) / EAR_LIMIT)
        swing[part] = out
    result = []
    for i, (_, targets, local, root) in enumerate(solved):
        for side, sign in (("left_", 1), ("right_", -1)):
            flat = gait["ears"] / 90
            local[side + "ear"] = (rot([0, 0, 1], sign * -10 * max(flat, 0))
                                   @ pitch(-(gait["ears"] * .85 + swing["base"][i])))
            local[side + "ear.mid"] = pitch(-(gait["ears"] * .15 + swing["mid"][i]))
        result.append((rig.fk(local, root)[0], targets))
    return result, {k: round(float(np.ptp(v)), 1) for k, v in swing.items()}


def opposite(name):
    if name.startswith("left_"):
        return "right_" + name[5:]
    if name.startswith("right_"):
        return "left_" + name[6:]
    return name


def reflect(points):
    return {opposite(k): v * [-1, 1, 1] for k, v in points.items()}


def step_signal(gait, t, channel):
    strength = gait.get("variation", 0)
    if not strength:
        return 0.0
    phase = (gait.get("seed", 0) * 0.61803398875 + channel * .38196601125) % 1
    return strength * np.sin(2 * np.pi * (phase + t / gait.get("cycles", 1)))


def pose(rig, gait, t, reach):
    tau = 2 * np.pi
    local = {}
    flex = gait["flex"] * np.sin(tau * (t + .18))
    yaw = gait["yaw"] * np.sin(tau * (t + .12)); roll = gait["roll"] * np.sin(tau * (t + .02))
    beat = 1 if gait["flex"] > 5 else 2
    bob = gait["bob"] * np.sin(tau * (beat * t + .1))
    if gait.get("variation"):
        bob += .001 * step_signal(gait, t, 10)
    root = np.array([0, bob - gait["drop"], 0])
    Y, Z = [0, 1, 0], [0, 0, 1]
    local["pelvis"] = rot(Y, yaw) @ rot(Z, roll) @ pitch(-1.4 * flex)
    for n, share in (("spine.1", 1.1), ("spine.2", 1.1), ("spine.3", .4), ("chest", .1)):
        local[n] = rot(Y, -yaw * .44) @ rot(Z, -roll * .42) @ pitch(flex * share)
    for i, n in enumerate(("tail.1", "tail.2", "tail.3", "tail.4")):
        lift = (18 if gait["flex"] > 5 else 6 if beat == 2 and gait["duty"] < .5 else 0)
        lift += gait.get("tail_pose", (0, 0, 0, 0))[i]  # how the species carries its tail
        local[n] = rot(Y, gait["tail"] * np.sin(tau * (t - .13 * i))) @ pitch(lift - .35 * flex)
    # Bending the back must not throw the shoulders up and down: keep the hip-shoulder line level.
    level = lambda p: np.degrees(np.arctan2(p["chest"][1] - p["pelvis"][1], p["chest"][2] - p["pelvis"][2]))
    mean = lambda p: (p["chest"] + p["pelvis"]) / 2
    pos, _ = rig.fk(local, root)
    sway = .25 * flex
    local["pelvis"] = pitch(level(pos) - level(rig.rest) + sway) @ local["pelvis"]
    pos, _ = rig.fk(local, root)
    shift = mean(rig.rest) - mean(pos) + root
    root = root + np.array([0, shift[1], shift[2]])
    pos, world = rig.fk(local, root)
    aim_head(rig, gait, t, beat, local, world)
    pos, world = rig.fk(local, root)
    targets = {}
    for leg in LEGS:
        tt = (t - gait["touchdown"][leg]) % 1
        swing = (tt - gait["duty"]) / (1 - gait["duty"])
        change = 0.0
        if swing > 0 and gait.get("variation"):
            change = step_signal(gait, t, LEGS.index(leg)) * (4 * swing * (1 - swing))**3
            tt += .005 * (1 - gait["duty"]) * change
        offset, lean, heel = paw(gait, leg.split("_")[1], tt)
        lean, heel = front_swing(gait, rig, leg, tt, lean, heel)
        if change:
            offset[1] *= 1 + .025 * change
            offset[2] += .002 * change
        targets[leg] = (offset, tt < gait["duty"])
        solve_leg(rig, leg, pos, world, offset, lean, heel, local, reach, t)
    pos, _ = rig.fk(local, root)  # the answer is what the stored rotations give
    return pos, targets, local, root


def interior(a, b, c):
    """Joint angle in the walking plane; above 180 is hyperextension (paw folded forward)."""
    u, v = a - b, c - b
    ang = np.degrees(np.arctan2(u[2], u[1]) - np.arctan2(v[2], v[1])) % 360
    return ang


def angles(rig, pos, leg):
    limb = leg.split("_")[1]; g = lambda k: pos[f"{leg}.{k}"]
    if limb == "front":
        return {"front.shoulder": interior(g("scapula"), g("upper"), g("lower")),
                "front.elbow": 360 - interior(g("upper"), g("lower"), g("wrist")),
                "front.wrist": interior(g("lower"), g("wrist"), g("toe"))}
    return {"hind.stifle": interior(g("upper"), g("lower"), g("wrist")),
            "hind.hock": 360 - interior(g("lower"), g("wrist"), g("toe"))}


def measure(rig, gait, frames):
    reach = []
    per_cycle = frames
    frames *= gait.get("cycles", 1)
    solved = [pose(rig, gait, i / per_cycle, reach) for i in range(frames)]
    solved, flutter = ears(rig, gait, solved, gait["seconds"] / per_cycle)
    poses, targets = [p for p, _ in solved], [q for _, q in solved]
    gaze = [np.degrees(np.arctan2(p["head"][1] - p["head.tip"][1], p["head.tip"][2] - p["head"][2])) for p in poses]
    chest = [np.degrees(np.arctan2(p["neck.1"][1] - p["chest"][1], p["neck.1"][2] - p["chest"][2])) for p in poses]
    speed = gait["stride"] / gait["seconds"]; dt = gait["seconds"] / per_cycle
    slip, low, span = 0.0, 0.0, {}
    for leg in LEGS:
        for i in range(frames):
            j = (i + 1) % frames
            tip = f"{leg}.tip"
            low = min(low, poses[i][tip][1], poses[i][f"{leg}.toe"][1] - (rig.rest[f"{leg}.toe"][1] - rig.rest[f"{leg}.tip"][1]))
            if targets[i][leg][1] and targets[j][leg][1]:
                d = poses[j][tip] - poses[i][tip] + np.array([0, 0, speed * dt])
                slip = max(slip, np.linalg.norm(d) * 1000)
            for k, v in angles(rig, poses[i], leg).items():
                a, b = span.get(k, (v, v)); span[k] = (min(a, v), max(b, v))
    where = {}
    for leg in LEGS:
        for i in range(frames):
            for k, v in angles(rig, poses[i], leg).items():
                lo, hi = rig.limits[k]; miss = max(lo - v, v - hi)
                if miss > where.get(k, (0,))[0]:
                    where[k] = (round(miss, 1), leg, round((i / per_cycle - gait["touchdown"][leg]) % 1, 2))
    jerk = 0.0
    for n in rig.names:  # largest change of velocity between frames, metres per frame
        q = np.array([p[n] for p in poses])
        jerk = max(jerk, np.abs(np.roll(q, -1, 0) - 2*q + np.roll(q, 1, 0)).max())
    worst = max(reach)
    if gait.get("mirror"):
        poses = [reflect(p) for p in poses]
    return poses, dict(speed_mps=round(speed, 2), slip_mm_per_frame=round(slip, 3),
                       deepest_mm=round(low * 1000, 2), reach=[round(worst[0], 3), worst[1], round(worst[2], 2)],
                       step_mm=round(jerk * 1000, 1),
                       gaze_wobble_deg=round(float(np.ptp(gaze)), 1), chest_wobble_deg=round(float(np.ptp(chest)), 1),
                       head_bob_mm=round(float(np.ptp([p["head"][1] for p in poses])) * 1000, 1),
                       ear_back_deg=gait["ears"], ear_swing_deg=flutter, outside_limits=where,
                       angles={k: [round(a), round(b)] for k, (a, b) in span.items()})


def sheet(rig, clips, path):
    from PIL import Image, ImageDraw
    W, H, S = 300, 250, 215
    im = Image.new("RGB", (W * 8, H * (len(clips) + 1)), (24, 26, 30)); dr = ImageDraw.Draw(im)
    def draw(p, ox, oy, axis):
        def xy(q): return (ox + W * .45 + (q[2] if axis == 2 else q[0]) * S, oy + H - 30 - q[1] * S)
        dr.line([(ox + 8, oy + H - 30), (ox + W - 8, oy + H - 30)], fill=(80, 84, 92))
        for n in sorted(rig.names, key=lambda n: n.startswith("left")):
            q = rig.parent[n]
            if q in (None, "root"): continue
            c = (235, 150, 70) if n.startswith("left") else (80, 130, 200) if n.startswith("right") else (225, 225, 225)
            dr.line([xy(p[q]), xy(p[n])], fill=c, width=4)
            x, y = xy(p[n]); dr.ellipse([x-3, y-3, x+3, y+3], fill=c)
    draw(rig.rest, 0, 0, 2); draw(rig.rest, W, 0, 0); dr.text((8, 6), "rest: side, front", fill="white")
    for r, (name, poses) in enumerate(clips.items(), 1):
        for k in range(8): draw(poses[k * len(poses) // 8], k * W, r * H, 2)
        dr.text((8, r * H + 6), name, fill="white")
    im.save(path)


def write_viewer(rig, clips, path):
    template = pathlib.Path(__file__).with_name("rig_viewer.html").read_text(encoding="utf-8")
    data = dict(names=rig.names, clips=clips,
                parents=[rig.names.index(rig.parent[n]) if rig.parent[n] else -1 for n in rig.names])
    path.write_text(template.replace("/*DATA*/null", json.dumps(data)), encoding="utf-8")


def flat(rig, poses):
    return [[round(float(c), 4) for n in rig.names for c in p[n]] for p in poses]


def gait_clips(rig, clips, report):
    gaits = rig.motions["gaits"]
    return {k: dict(seconds=gaits[k]["seconds"], stride=gaits[k]["stride"], duty=gaits[k]["duty"],
                    touchdown=gaits[k]["touchdown"], report=report[k], frames=flat(rig, v)) for k, v in clips.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("rig"); ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=48); a = ap.parse_args()
    rig = Rig(json.loads(pathlib.Path(a.rig).read_text(encoding="utf-8")))
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    clips, report = {}, {}
    for name, gait in rig.motions["gaits"].items():
        clips[name], report[name] = measure(rig, gait, a.frames)
    print('\n'.join(f'{k}: {json.dumps(v)}' for k, v in report.items()))
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    sheet(rig, clips, out / "sheet.png")
    write_viewer(rig, gait_clips(rig, clips, report), out / "viewer.html")


if __name__ == "__main__":
    main()
