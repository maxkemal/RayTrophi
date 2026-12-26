"""List objects MSBuild can no longer keep up to date.

A CL.read tlog that names no project header for a source that includes one means the
dependency record was lost: editing a header never rebuilds that object, and it links
with an old class layout. On 2026-12-24 this left Player tree cards unbuilt.

    python scripts/check_stale_objects.py            # report, exit 1 if any
    python scripts/check_stale_objects.py --delete   # remove them so the next build recompiles
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent / "RayTrophiStudio"
LOCAL_INCLUDE = re.compile(r'^\s*#\s*include\s*"', re.M)


def lost(folder):
    headers, sources = {}, {}
    for log in folder.glob("*.tlog/CL*.read.*.tlog"):
        current = []
        for line in log.read_text(encoding="utf-16", errors="ignore").splitlines():
            if line.startswith("^"):
                current = line[1:].split("|")
                for path in current:
                    sources[path.upper()] = path
                    headers.setdefault(path.upper(), 0)
            elif not line.upper().endswith(".PCH") and "\\RAYTROPHISTUDIO\\" in line.upper():
                for path in current:
                    headers[path.upper()] += 1
    for key, count in sorted(headers.items()):
        source = pathlib.Path(sources[key])
        obj = folder / (source.stem + ".obj")
        if count or not source.exists() or not obj.exists() or obj.stem.lower() == "rtpch":
            continue
        if LOCAL_INCLUDE.search(source.read_text(encoding="utf-8", errors="ignore")):
            yield obj


def main():
    delete, total = "--delete" in sys.argv[1:], 0
    for name in ("x64/Release", "x64/Release/Player"):
        rows = list(lost(ROOT / name))
        total += len(rows)
        print(f"{name}: {len(rows)} object(s) without a header record")
        for obj in rows:
            print("   ", obj.name)
            if delete:
                obj.unlink()
    return 0 if delete or not total else 1


if __name__ == "__main__":
    sys.exit(main())
