"""Check one Player SceneLog per run. A partial last layout cannot pass."""
import argparse
from pathlib import Path
import re


def check(lines):
    jobs = visible = words = samples = skipped = 0
    spans = {}
    for line in lines:
        if "[ScatterCut] budget skip" in line:
            skipped += 1
        if "[ScatterCutCheck]" not in line:
            continue
        row = line.split("[ScatterCutCheck]", 1)[1].strip()
        fields = dict(re.findall(r"(\w+)=(\d+)\b", row))
        if row.startswith("jobs="):
            jobs = int(fields["jobs"])
            spans.clear()
            visible = words = samples = 0
            continue
        if not jobs or not row.startswith("mesh="):
            raise ValueError(row)
        mesh, first, n, total, seen, size, wrong = (
            int(fields[key]) for key in
            ("mesh", "first", "instances", "total", "visible", "words", "mismatched_words"))
        if wrong or not (0 < n <= 4096 and first+n <= total and seen <= n
                         and size >= n and size % n == 0):
            raise ValueError(row)
        end, expected = spans.get(mesh, (0, total))
        if first > end or total != expected:
            raise ValueError("missing batch or inconsistent layout: " + row)
        spans[mesh] = max(end, first+n), total
        visible += seen
        words += size
        samples += 1
    if not visible or len(spans) != jobs or any(end != total for end, total in spans.values()):
        raise ValueError(f"incomplete coverage: jobs={jobs} spans={spans} visible={visible}")
    return (f"PASS jobs={jobs} batches={samples} visible_samples={visible} "
            f"words={words} mismatched_words=0 budget_skip_events={skipped}")


def self_test():
    tag = "[ScatterCutCheck] "
    header = tag + "jobs=1"
    first = tag + "mesh=3 first=0 instances=4096 total=4097 visible=8 words=8192 mismatched_words=0"
    last = tag + "mesh=3 first=4096 instances=1 total=4097 visible=0 words=2 mismatched_words=0"
    assert "words=8194" in check([header, first, last])
    for bad in ([], [header, first], [header, last], [header, first, last, header],
                [header, first.replace("visible=8", "visible=0"), last],
                [header, first, last[:-1]+"1"], [header, first, last, tag+"invalid hierarchy"]):
        try:
            check(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    print("PASS scatter cut log fixtures")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="*")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif not args.logs:
        parser.error("provide a SceneLog.txt or --self-test")
    for path in args.logs:
        with path.open(encoding="utf-8", errors="replace") as stream:
            try:
                print(path, check(stream))
            except (KeyError, ValueError) as error:
                raise SystemExit(f"FAIL {path}: {error}") from error
