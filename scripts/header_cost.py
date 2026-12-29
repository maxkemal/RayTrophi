"""How many .cpp files does a header change recompile?

  python scripts/header_cost.py              headers changed since the last commit
  python scripts/header_cost.py World.h ...  the named headers
  python scripts/header_cost.py --top 30     the most expensive headers

A header over LIMIT needs the coordinator's approval (docs/dev/AJAN_KOORDINASYON.md, rule 4).
"""
import collections
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE = os.path.join(ROOT, "RayTrophiStudio", "source")
LIMIT = 100
INCLUDE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.M)


def scan():
    by_name, texts = collections.defaultdict(list), {}
    for folder, _, names in os.walk(SOURCE):
        for name in names:
            if name.endswith((".h", ".hpp", ".cpp")):
                path = os.path.relpath(os.path.join(folder, name), SOURCE).replace("\\", "/")
                by_name[name].append(path)
                with open(os.path.join(folder, name), encoding="utf-8", errors="replace") as f:
                    texts[path] = f.read()
    users = collections.defaultdict(set)
    for path, text in texts.items():
        for raw in INCLUDE.findall(text):
            wanted = raw.replace("\\", "/")
            while wanted.startswith("../") or wanted.startswith("./"):
                wanted = wanted.split("/", 1)[1]
            same = by_name.get(os.path.basename(wanted), [])
            for target in [p for p in same if ("/" + p).endswith("/" + wanted)] or same:
                users[target].add(path)
    return texts, users


def cost(header, users):
    seen, stack = {header}, [header]
    while stack:
        for user in users[stack.pop()]:
            if user not in seen:
                seen.add(user)
                stack.append(user)
    return sum(p.endswith(".cpp") for p in seen)


def main():
    texts, users = scan()
    headers = [p for p in texts if not p.endswith(".cpp")]
    args = sys.argv[1:]
    if args[:1] == ["--top"]:
        rows = sorted(((cost(h, users), h) for h in headers), reverse=True)[:int(args[1])]
    else:
        if args:
            chosen = [h for h in headers if any(("/" + h).endswith("/" + a) for a in args)]
        else:
            out = subprocess.run(["git", "diff", "--name-only", "HEAD", "--", SOURCE],
                                 cwd=ROOT, capture_output=True, text=True).stdout.split("\n")
            changed = {p.split("source/", 1)[1] for p in out if "source/" in p}
            chosen = [h for h in headers if h in changed]
        rows = sorted(((cost(h, users), h) for h in chosen), reverse=True)
    for count, header in rows:
        print(f"{count:5d}  {'WIDE ' if count > LIMIT else '     '} {header}")


if __name__ == "__main__":
    main()
