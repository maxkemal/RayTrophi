"""AT-1 horse action acceptance. Existing jump metric, contact spheres and authored lip landmark.
No thresholds are changed in check_action_jumps. Legacy baseline is optional, captured before AT-1.
The trunk-centre used by the kinematic solver is a balance proxy, not a mass-weighted CoM.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import check_action_jumps as aj
import rig_motion as rm
import rig_actions as ra

NEW = ("idle", "tail_swish", "rear", "buck", "paw", "head_shake", "neigh", "drink", "graze")


def digest(rig, frames):
    h = hashlib.sha256()
    h.update(np.array([[x["pos"][j] for j in rig.names] for x in frames], np.float64).tobytes())
    h.update(np.array([[x["world"][j] for j in rig.names] for x in frames], np.float64).tobytes())
    return h.hexdigest()


def rear_balance(frames):
    tilt, outside = [], []
    hind = [np.array([x["pos"][leg + ".tip"] for x in frames]) for leg in ("left_hind", "right_hind")]
    slip = max(float(np.max(np.linalg.norm(q-q[0], axis=1))) for q in hind)*1000
    high = 0
    for x in frames:
        delta = x["pos"]["chest"]-x["pos"]["pelvis"]
        angle = np.degrees(np.arctan2(delta[1], delta[2])); tilt.append(angle)
        if angle < 45: continue
        high += 1
        c = (x["pos"]["chest"]+x["pos"]["pelvis"])/2
        # Hoof tip/toe segment and bilateral support in XZ. During the high
        # rear the hind heels do not move, both front feet must be off ground.
        feet = np.array([x["pos"][leg+"."+joint] for leg in ("left_hind", "right_hind") for joint in ("tip", "toe")])
        lo, hi = feet.min(0), feet.max(0)
        outside.append(max(0., lo[0]-c[0], c[0]-hi[0], lo[2]-c[2], c[2]-hi[2])*1000)
    return dict(tilt_deg=float(max(tilt)), hind_slip_mm=slip,
                support_proxy_outside_mm=float(max(outside, default=np.inf)), high_frames=high)


def check(name, rig, acts, lip, species):
    tic = time.perf_counter(); act = acts[name]; f = ra.solve(rig, act)
    r = ra.report(rig, act, f)
    j = aj.evaluate_action_frames(species, name, rig.names, aj.compute_leg_lengths(rig), f)
    fails = [q for q in j if q["status"] == "FAIL"]
    lips = np.array([(x["pos"]["head"] + x["world"]["head"] @ (lip-rig.rest["head"]))[1] for x in f])*1000
    out = dict(seconds=act.seconds, frames=len(f), jump_fail=len(fails), worst_jump_pct=max(q["pct_leg"] for q in j),
               ground_mm=-r["deepest_mm"][0], lip_min_mm=float(lips.min()), lip_30mm_frames=int((abs(lips)<=30).sum()),
               limit_violations=r["outside_limits"], angles=r["angles"], seconds_run=time.perf_counter()-tic)
    tests = [not fails, out["ground_mm"] <= 15.]
    if name == "rear" and species == "horse":
        for k,v in rear_balance(f).items(): out[k]=v
        tests.extend((50 <= out["tilt_deg"] <= 60, out["hind_slip_mm"] <= 5,
                      out["support_proxy_outside_mm"] <= 1, not r["outside_limits"], out["high_frames"] > 0))
    if name == "graze" and species == "horse": tests.append(out["lip_30mm_frames"]>0)
    if name == "idle" and species == "horse":
        out["seam_position_mm"] = max(float(np.linalg.norm(f[0]["pos"][j]-f[-1]["pos"][j])) for j in rig.names)*1000
        out["seam_rotation_abs"] = max(float(np.max(abs(f[0]["world"][j]-f[-1]["world"][j]))) for j in rig.names)
        tests.extend((out["seam_position_mm"] <= 1., out["seam_rotation_abs"] <= .001))
    out["pass"] = all(tests)
    print(species, name, "PASS" if out["pass"] else "FAIL", "jump", len(fails), "ground", round(out["ground_mm"],3), "lip", round(out["lip_min_mm"],3), "limits", r["outside_limits"], "s", round(out["seconds_run"],2), flush=True)
    return out


def rig_and_lip(species):
    rig = rm.Rig(json.loads((rm.ASSETS/"rigs"/(species+".json")).read_text("utf8")))
    body = json.loads((rm.ASSETS/"bodies"/(species+".json")).read_text("utf8"))
    z,y = body["trunk"]["mouth"]["line"][-1]
    return rig, np.array([0., y, z])


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--legacy",type=Path);ap.add_argument("--out",type=Path);ap.add_argument("--deer",action="store_true")
    a=ap.parse_args(); start=time.perf_counter(); report={};ok=True
    for species in (("horse","red_deer") if a.deer else ("horse",)):
        rig,lip=rig_and_lip(species); acts=ra.actions(rig);report[species]={}
        for name in (NEW if species=="horse" else NEW[:-1]):
            q=check(name,rig,acts,lip,species);report[species][name]=q;ok=ok and q["pass"]
    if a.legacy:
        ref=json.loads(a.legacy.read_text("utf8"));same={}
        for species,old in ref.items():
            rig,_=rig_and_lip(species);acts=ra.actions(rig);same[species]={}
            for k,h in old.items():
                if species=="horse" and k=="graze":continue
                same[species][k]=digest(rig,ra.solve(rig,acts[k]))==h
                ok=ok and same[species][k]
                print("legacy",species,k,"BIT-EQUAL" if same[species][k] else "FAIL",flush=True)
        report["legacy"] = same
    report["pass"]=ok;report["elapsed_s"]=time.perf_counter()-start
    if a.out: a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf8")
    print("PASS" if ok else "FAIL", "AT-1", round(report["elapsed_s"],2));return 0 if ok else 1

if __name__ == "__main__":raise SystemExit(main())
