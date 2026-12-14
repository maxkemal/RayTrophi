"""RtApi slice map + guard. Plan: docs/dev/RTAPI_HEADER_SPLIT.md

  python scripts/rtapi_include_map.py RayTrophiStudio/source           # report
  python scripts/rtapi_include_map.py RayTrophiStudio/source --check   # FAIL on regressions

The rtapi facade lives in domain slices include/Api/RtApi<Domain>.h (Core, Scene,
Render, Fluid ...) plus Api/RtApiResult.h. There is deliberately NO umbrella
header: a catch-all RtApi.h made every capability edit rebuild ~331 TUs.

Report: per slice its line count, direct includers and the .cpp files that reach
it transitively (= what an edit to that slice rebuilds).
--check fails when:
  * include/Api/RtApi.h exists again (an umbrella came back),
  * a slice grows past MAX_SLICE_LINES (split the domain instead),
  * a slice includes another slice that is not in ALLOWED_SLICE_DEPS,
  * RtPch.h includes anything but standard headers (a project header in the
    PCH rebuilds everything when it changes).
"""
import os
import re
import sys
import collections

MAX_SLICE_LINES = 2000
ALLOWED_SLICE_DEPS = {("Fluid", "Particle")}
SLICE_RX = re.compile(r"^RtApi(Core|Scene|Camera|Material|World|Render|Viewport|SimGraph|Editor|Perf|"
                      r"Project|Animation|Nodes|Scatter|Physics|Particle|Fluid|Terrain|MeshTools)\.h$")

SRC = sys.argv[1] if len(sys.argv) > 1 else "RayTrophiStudio/source"
CHECK = "--check" in sys.argv
API = os.path.join(SRC, "include", "Api")

inc = re.compile(r'^[ \t]*#[ \t]*include[ \t]+"([^"]+)"', re.M)
files = {}
for root, _, names in os.walk(SRC):
    for n in names:
        if n.endswith((".cpp", ".h", ".hpp", ".inl")):
            p = os.path.join(root, n)
            rel = os.path.relpath(p, SRC).replace("\\", "/")
            files[rel] = open(p, encoding="utf-8", errors="replace").read()


def resolve(frm, spec):
    for c in (os.path.normpath(os.path.join(os.path.dirname(frm), spec)).replace("\\", "/"), "include/" + spec):
        if c in files:
            return c
    return None


graph = {f: [x for x in (resolve(f, s) for s in inc.findall(t)) if x] for f, t in files.items()}
slices = sorted(f for f in files if f.startswith("include/Api/") and SLICE_RX.match(f.split("/")[-1]))
dom = {f: SLICE_RX.match(f.split("/")[-1]).group(1) for f in slices}

# reverse transitive reach
rev = collections.defaultdict(set)
for f, deps in graph.items():
    for d in deps:
        rev[d].add(f)


def reach(h):
    seen, st = set(), [h]
    while st:
        for y in rev.get(st.pop(), ()):
            if y not in seen:
                seen.add(y)
                st.append(y)
    return seen


fails = []
print(f"{'slice':12s} {'lines':>6s} {'direct':>7s} {'cpp reach':>10s}")
total_lines = 0
weighted = 0
for s in slices:
    n = files[s].count("\n")
    direct = len(rev.get(s, ()))
    cpp = sum(1 for x in reach(s) if x.endswith(".cpp"))
    total_lines += n
    weighted += n * cpp
    print(f"{dom[s]:12s} {n:6d} {direct:7d} {cpp:10d}")
    if n > MAX_SLICE_LINES:
        fails.append(f"{s}: {n} lines > {MAX_SLICE_LINES}; split the domain")
    for d in graph[s]:
        if d in dom and (dom[s], dom[d]) not in ALLOWED_SLICE_DEPS:
            fails.append(f"{s} includes {d}: new slice dependency (allow it in ALLOWED_SLICE_DEPS on purpose)")
if total_lines:
    print(f"expected .cpp rebuilt per slice edit (line-weighted): {weighted / total_lines:.1f}")
res = "include/Api/RtApiResult.h"
if res in files:
    print(f"RtApiResult.h cpp reach: {sum(1 for x in reach(res) if x.endswith('.cpp'))} (stable; edits here are rare)")

if os.path.exists(os.path.join(API, "RtApi.h")):
    fails.append("include/Api/RtApi.h exists again: no umbrella header; add the capability to its RtApi<Domain>.h")
pch = files.get("include/RtPch.h", "")
if inc.search(pch):
    fails.append("RtPch.h includes a project header; only standard headers belong in the PCH")

if CHECK:
    if fails:
        print("FAIL:")
        for f in fails:
            print("  -", f)
        sys.exit(1)
    print("PASS: rtapi slices")
elif fails:
    print("would FAIL --check:")
    for f in fails:
        print("  -", f)
