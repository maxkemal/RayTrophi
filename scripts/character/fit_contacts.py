"""Adds small ground-contact spheres just under the skin until the body stays on the floor in every action.

    python fit_contacts.py BODY [--write] [--tolerance 4]

BODY is a name such as puma. Without --write it only measures.
"""
import argparse, concurrent.futures, json, re
import numpy as np
import body_cage as bc
import body_viewer as bv
import rig_actions as ra
import rig_motion as rm


def deepest(job):
    """One action: per frame the height and number of the lowest skin point, and the joint that carries it."""
    spec, name, points, weights, step = job; rig = rm.Rig(spec); h = np.c_[points, np.ones(len(points))]; out = []
    for f in ra.solve(rig, ra.actions(rig)[name])[::step]:
        m = bv.matrices(rig, (f["pos"], f["world"])); y = (weights @ m[:, 1, :] * h).sum(1); v = int(y.argmin()); j = int(weights[v].argmax())
        out.append((float(y[v]), v, rig.names[j]))
    return name, out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("body"); ap.add_argument("--write", action="store_true"); ap.add_argument("--tolerance", type=float, default=4)
    a = ap.parse_args(); body = json.loads((rm.ASSETS / f"bodies/{a.body}.json").read_text(encoding="utf-8"))
    path = rm.ASSETS / f"rigs/{body['rig']}.json"; text = path.read_text(encoding="utf-8"); spec = json.loads(text)
    rig = rm.Rig(spec); mesh = bc.make(rig, body); names = list(ra.actions(rig)); allowed = a.tolerance / 1000; busy = names
    normal = bc.normals(mesh["points"], mesh["faces"]); R = .02 * float(rig.rest["chest"][1]) / .64; R = round(R, 4)
    have = {r[0] for r in spec["limb_contacts"] if not any(r[1])}
    spec["limb_contacts"] += [[n, [0, 0, 0], R] for n in rig.names if n.startswith("tail.") and n != "tail.1" and n not in have]
    soft = [r for r in spec["limb_contacts"] if not any(r[1])]; tail, ears = ([r for r in soft if x in r[0]] for x in ("tail.", "_ear"))
    with concurrent.futures.ProcessPoolExecutor(4) as pool:
        def run(which, thin, step):
            return dict(pool.map(deepest, [(spec, n, mesh["points"][::thin], mesh["weights"][::thin], step) for n in which]))
        for lap in range(8 if a.write else 0):
            found = run(busy, 3, 4); busy = [n for n in busy if min(f[0] for f in found[n]) < -allowed]
            if not busy:
                break
            grow = {}
            for n in busy:                                # the deepest frame of every stretch of twelve
                for part in (found[n][k:k + 12] for k in range(0, len(found[n]), 12)):
                    y, v, owner = min(part)
                    if y > -allowed:
                        continue
                    if "tail" in owner or "ear" in owner:     # soft chains use one thickness per joint
                        chain = [r for r in tail + ears if r[0] == owner or rig.parent[r[0]] == owner]
                        for r in chain:
                            grow[r[0]] = max(grow.get(r[0], 0), -y - allowed / 2)
                    elif "front." not in owner and "hind." not in owner:   # the solver places legs by their paws alone
                        v *= 3; place = mesh["points"][v] - normal[v] * R; offset = [round(float(x), 4) for x in place - rig.rest[owner]]
                        for row in ([owner, offset, R], [owner, [-offset[0], *offset[1:]], R]):
                            if row not in spec["body_contacts"]:
                                spec["body_contacts"].append(row)
            for r in tail + ears:
                r[2] = round(max(r[2], r[2] + .7 * max(grow.get(r[0], 0), grow.get(rm.opposite(r[0]), 0))), 4)
        found = run(names, 1, 3)
    legs = {n: round(min([f[0] for f in found[n] if "front." in f[2] or "hind." in f[2]] or [0]) * 1000, 1) for n in names}
    worst = {n: round(min(f[0] for f in found[n]) * 1000, 1) for n in names}
    rest = round(float(np.median([f[0] for f in found["lie"]])) * 1000, 1)
    print(a.body, "lowest skin point mm", worst, "\n  legs only", {k: v for k, v in legs.items() if v < -4}, "| lying, median mm", rest, "| spheres", len(spec["body_contacts"]), len(spec["limb_contacts"]))
    if a.write:
        for key in ("body_contacts", "limb_contacts"):
            rowtext = ",\n".join("    " + json.dumps(r) for r in spec[key])
            text = re.sub(r'"%s": \[\n.*?\n\s*\]' % key, lambda _: f'"{key}": [\n{rowtext}\n  ]', text, count=1, flags=re.S)
        json.loads(text); path.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
