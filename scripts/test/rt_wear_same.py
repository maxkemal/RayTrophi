"""Does wear.apply still paint the same pixels? Run with the old exe, then with the new one:

    python scripts/test/rt_wear_same.py FILE [model.gltf ...]

The first run writes the hash of every worn material's layers to FILE, later runs compare.
Needs an EMPTY scene; deletes its objects and saves a temporary project.
"""
import json
import os
import sys
import tempfile
import time

from rt_ipc import RtIpc


def names(c):
    return {o if isinstance(o, str) else o["name"] for o in c.call("scene.list_objects")}


def main():
    c = RtIpc()
    if names(c):
        print("the scene is not empty")
        return 2
    for i, model in enumerate(("crate", "barrel", "sofa")):
        c.call("model.add", model=model, name="ws_%s_%d" % (model, time.time() % 1e6), position=[3 * i, 0, 40])
    for path in sys.argv[2:]:
        c.call("scene.import_model", path=path)
    made = sorted(names(c))
    for n in made:
        r = c.call("wear.apply", object=n, amount=0.6, resolution=1024)
        print(n, "commit", r["commit_milliseconds"], "ms", r.get("commit_steps", ""))
    path = os.path.join(tempfile.gettempdir(), "wear_same.rtp")
    c.call("project.save", path=path)
    with open(path, encoding="utf-8") as f:
        text = f.read()
    found = []

    def walk(v):
        if isinstance(v, dict):
            for k, x in v.items():
                found.append(x) if k == "wear" else walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)

    walk(json.loads(text))
    hashes = sorted(slot[5] for f in found for slot in f["slots"])  # "result" also covers material numbers
    for n in made:
        c.call("scene.delete", name=n)
    if not hashes:
        print("FAIL no hashes in the project")
        return 1
    if not os.path.exists(sys.argv[1]):
        json.dump(hashes, open(sys.argv[1], "w"))
        print("wrote", len(hashes), "hashes")
        return 0
    same = json.load(open(sys.argv[1])) == hashes
    print("PASS" if same else "FAIL", "same paint,", len(hashes), "materials")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
