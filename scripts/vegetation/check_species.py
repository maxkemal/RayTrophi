"""Check VEG1 reference determinism, instrumentation and per-species V8 coverage."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
FIXTURES = HERE.parents[1] / "tests/vegetation_fixtures"
LOCAL = FIXTURES / "local"
SPECIES = {"oak": "English Oak", "pine": "Scots Pine", "willow": "Weeping Willow"}


def require_equal(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label} differs")


def check(key, args):
    name = key + "_seed1"
    species = SPECIES[key]
    command = [args.node, HERE / "fixture.mjs", "--species", species, "--seed", "1"]
    with TemporaryDirectory(dir=LOCAL) as temp:
        root = Path(temp)
        coverage = root / "coverage"
        runs = []
        for mode in ("trace", "repeat", "plain"):
            out = root / mode
            env = os.environ.copy()
            env.pop("NODE_V8_COVERAGE", None)
            flags = []
            if mode == "plain":
                env["NODE_V8_COVERAGE"] = str(coverage)
                flags.append("--plain")
            subprocess.run([*command, "--out", out, *flags], env=env, check=True,
                           stdout=subprocess.DEVNULL)
            recipe = json.loads((out / "recipe.json").read_bytes())
            require_equal((recipe["species"], recipe["seed"]), (species, 1), name)
            runs.append((recipe, json.loads((out / "summary.json").read_bytes())))
        require_equal(runs[0], runs[1], name + " repeat")
        require_equal((root / "trace/trace.json").read_bytes(),
                      (root / "repeat/trace.json").read_bytes(), name + " branch trace")
        recipe, summary = runs[0]
        require_equal(recipe, runs[2][0], name + " plain recipe")
        plain = runs[2][1]
        for field in ("geometry", "leaves", "maps"):
            require_equal(summary[field], plain[field], name + " " + field)
        for buffer, descriptor in plain["buffers"].items():
            require_equal(summary["buffers"][buffer], descriptor, name + " " + buffer)
        report = subprocess.check_output([sys.executable, HERE / "coverage_report.py",
                                          coverage, LOCAL / "upstream/ptt"])
        hits = {path: counts[0] for path, counts in json.loads(report).items() if counts[0]}
        if not all(hits.get("src/" + file) for file in ("grow.js", "maps.js")):
            raise ValueError(name + " missing growth or texture coverage")
        for kind, value in (("recipe", recipe), ("summary", summary)):
            target = FIXTURES / f"{name}.{kind}.json"
            if args.record_missing and not target.exists():
                with target.open("xb") as dest:
                    dest.write((root / "trace" / (kind + ".json")).read_bytes())
            expected = json.loads(target.read_bytes())
            if kind == "summary":
                expected["node"] = value["node"]  # compare output across Node patch versions
            require_equal(value, expected, target.name)
        (LOCAL / (name + ".coverage.json")).write_bytes(report)
        print(species, summary["geometry"], summary["leaves"], summary["limbs"], flush=True)
        return hits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node", default="node")
    parser.add_argument("--record-missing", action="store_true")
    options = parser.parse_args()
    subprocess.run([options.node, HERE / "recipe_table.mjs", "--check", *SPECIES.values()],
                   check=True)
    oak = check("oak", options)
    for key in ("pine", "willow"):
        hits = check(key, options)
        print("Additional files vs oak:", sorted(hits.keys() - oak.keys()), flush=True)
