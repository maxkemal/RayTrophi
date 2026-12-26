"""Fit tree dimensions and primary branch traits by proportional feedback. No mesh export."""
from pathlib import Path
import json
import math
import statistics
import subprocess
import sys

PAIRS = {"English Oak": "English_Oak_Forest", "Boxelder": "Norway_Maple",
         "Red Alder": "Black_Alder", "Goat Willow": "Goat_Willow",
         "Aleppo Pine": "Aleppo_Pine"}
FIELDS = ["height_m", "crown_ratio", "leaf_length_m"]
PARS = ["height", "start", "spread", "leafSize", "branches", "bend"]
MED = statistics.median


def generate(exe, name, seed, params):
    command = [exe, name, str(seed)]
    for key, value in params.items():
        command.extend([key, str(value)])
    rows = subprocess.check_output(command, text=True).splitlines()
    levels, leaves, tilts = {}, [], []
    for row in rows:
        kind, *text = row.split()
        values = list(map(float, text))
        if kind == "branch":
            levels.setdefault(str(int(values[0])), []).append(values[1:])
        elif kind == "tree":
            first, curve, crown, density, height = values
        elif kind == "blade":
            leaves.append(values[0])
            tilts.append(values[1])
        elif kind == "parameters":
            effective = dict(zip(PARS, values))
    orders = {}
    for level, branches in levels.items():
        columns = zip(*branches)
        orders[level] = dict(zip(["angle_deg", "length_ratio", "thickness_ratio", "taper"],
                                 [MED(c) for c in columns]))
        orders[level]["count"] = len(branches)
    return dict(height_m=height, crown_ratio=crown, leaf_length_m=MED(leaves),
                leaf_tilt_deg=MED(tilts), leaves_per_tip=density, first_branch_height_m=first,
                trunk_curvature_deg_per_m=curve, orders=orders, parameters=effective)


def summary(rows):
    return {k: MED([r[k] for r in rows]) for k in FIELDS}


def fit(exe, scans):
    results = {}
    for species, target in PAIRS.items():
        variants = [v for k, v in scans.items() if k.startswith("Tree_"+target+"_")]
        goal = summary(variants)
        curve = MED(r['trunk_curvature_deg_per_m'] for r in variants)
        start = MED(r['first_branch_height_m']/r['height_m'] for r in variants)
        taper = MED(r['orders']['1']['taper'] for r in variants)
        branches = round(MED(r['orders']['1']['count'] for r in variants))
        def sample(params, seeds):
            return [generate(exe, species, i, params) for i in seeds]
        params = dict(branches=branches, start=round(min(.85, max(.02, start)), 5),
                      tipRadius=round(min(.5, max(.01, 1.28*taper)), 5))
        best, best_loss = {}, float("inf")
        for _ in range(9):
            batch = sample(params, range(1, 5))
            observed = summary(batch)
            loss = sum(abs(math.log(observed[k]/goal[k])) for k in goal)
            curvature = MED(r['trunk_curvature_deg_per_m'] for r in batch)
            loss += abs(math.log(curvature/curve))
            if loss < best_loss:
                best, best_loss = dict(params), loss
            p = batch[0]["parameters"]
            for key, metric, sign in zip(("height", "spread", "leafSize"), FIELDS, (1,-1,1)):
                params[key] = round(p[key]*(goal[metric]/observed[metric])**(.75*sign), 5)
            params["bend"] = round(min(2, p["bend"]*(curve/curvature)**.7), 5)
            params["leafSize"] = max(.04, min(.8, params["leafSize"]))
            params["spread"] = max(.05, min(1.5, params["spread"]))
        before = sample({}, range(11, 15))
        after = sample(best, range(11, 15))
        results[species] = dict(target=target, parameters=best, goal=goal, before=before, after=after)
        print(species, best, summary(before), summary(after), flush=True)
    return results


if __name__ == "__main__":
    data = json.loads(Path(sys.argv[2]).read_text())
    result = fit(sys.argv[1], data.get("scans", data))
    Path(sys.argv[3]).write_text(json.dumps(result, indent=2, allow_nan=False))
