"""List objects MSBuild can no longer keep up to date.

A CL.read tlog that names no project header for a source that includes one means the
dependency record was lost: editing a header never rebuilds that object, and it links
with an old class layout. On 2026-12-24 this left Player tree cards unbuilt.

A record can also be only partly lost (2026-12-28: MatterSeedViewport.obj listed 43
headers but not scene_data.h, and Studio crashed at start). So a second check ignores
the tlog: it walks every ClCompile's #include closure over the project's own files and
compares those timestamps with the obj.

    python scripts/check_stale_objects.py            # report, exit 1 if any
    python scripts/check_stale_objects.py --delete   # remove them so the next build recompiles
"""
import functools
import os
import pathlib
import re
import sys
import xml.etree.ElementTree as ET

ROOT = pathlib.Path(__file__).resolve().parent.parent / "RayTrophiStudio"
LOCAL_INCLUDE = re.compile(r'^\s*#\s*include\s*"', re.M)
DIRECTIVE = re.compile(r'^[ \t]*#[ \t]*(\w+)[ \t]*([^\r\n]*)', re.M)
INCLUDE_TARGET = re.compile(r'(["<])([^">]+)[">]')
COMMENT = re.compile(r'//[^\n]*|/\*.*?\*/', re.S)
MSBUILD = "{http://schemas.microsoft.com/developer/msbuild/2003}"
CONFIG = "Release|x64"
PROJECTS = (("RayTrophiStudio.vcxproj", "x64/Release"),
            ("RayTrophiPlayer.vcxproj", "x64/Release/Player"))


@functools.lru_cache(maxsize=None)
def key(path):
    return os.path.normcase(os.path.normpath(str(path)))


class Includes:
    """Include closure over files below <root>/source, with per-file caches."""

    def __init__(self, root):
        self.root = pathlib.Path(root)
        self.prefix = key(self.root / "source") + os.sep
        self.directives, self.resolved, self.mtimes, self.edges = {}, {}, {}, {}

    def mtime(self, path):
        if path not in self.mtimes:
            try:
                self.mtimes[path] = os.stat(path).st_mtime
            except OSError:
                self.mtimes[path] = None
        return self.mtimes[path]

    def parse(self, path):
        """Includes of one file as (quote, name, inside an #if)."""
        if path not in self.directives:
            with open(path, encoding="utf-8", errors="ignore") as handle:
                found = DIRECTIVE.findall(COMMENT.sub(" ", handle.read()))
            # An include guard is not a condition.
            guard = (len(found) > 1 and found[0][0] == "ifndef" and found[1][0] == "define"
                     and found[1][1].split()[:1] == found[0][1].split()[:1])
            rows, depth = [], -1 if guard else 0
            for word, rest in found:
                if word in ("if", "ifdef", "ifndef"):
                    depth += 1
                elif word == "endif":
                    depth -= 1
                elif word == "include":
                    target = INCLUDE_TARGET.match(rest)
                    if target:
                        rows.append((target[1], target[2], depth > 0))
            self.directives[path] = rows
        return self.directives[path]

    def resolve(self, name, quoted, folder, dirs):
        cached = (name, folder if quoted else None, dirs)
        if cached not in self.resolved:
            self.resolved[cached] = None
            for base in ((folder,) if quoted else ()) + dirs:
                candidate = key(os.path.join(base, name))
                if self.mtime(candidate) is not None:
                    # An external hit shadows later directories and is not followed.
                    if candidate.startswith(self.prefix):
                        self.resolved[cached] = candidate
                    break
        return self.resolved[cached]

    def children(self, current, dirs, conditional):
        """Resolved project includes of one file, cached per header."""
        cached = (current, dirs, conditional)
        if cached not in self.edges:
            folder = os.path.dirname(current)
            found = (self.resolve(name, quote == '"', folder, dirs)
                     for quote, name, guarded in self.parse(current) if conditional or not guarded)
            self.edges[cached] = tuple(path for path in found if path)
        return self.edges[cached]

    def closure(self, source, dirs, forced=(), conditional=True):
        """Keys of the source and every project header it can reach.

        conditional=False leaves out whatever is only reachable through an #if.
        """
        seen, todo = {source}, [source]
        for name in forced:
            path = self.resolve(name, True, os.path.dirname(source), dirs)
            if path and path not in seen:
                seen.add(path)
                todo.append(path)
        while todo:
            current = todo.pop()
            if not current.startswith(self.prefix):
                continue
            for path in self.children(current, dirs, conditional):
                if path not in seen:
                    seen.add(path)
                    todo.append(path)
        return seen


def applies(element, root):
    """Evaluate the condition forms these projects use."""
    condition = element.get("Condition")
    if not condition:
        return True
    exists = re.fullmatch(r"\s*Exists\('(.*)'\)\s*", condition, re.I)
    if exists:
        return (root / exists[1].replace("$(ProjectDir)", "").replace("\\", "/")).exists()
    equals = re.search(r"==\s*'(.*)'", condition)
    return not equals or equals[1] == CONFIG


def compile_units(project, folder, root):
    """Yield (source key, obj path, include dirs, forced includes) for Release|x64."""
    tree = ET.parse(project).getroot()

    def absolute(text):
        text = text.replace("$(ProjectDir)", "").replace("\\", "/")
        return key(root / text)

    def setting(element, name, inherited=""):
        value = inherited
        for child in element.findall(MSBUILD + name):
            if applies(child, root):
                value = (child.text or "").replace(f"%({name})", value)
        return value

    common = {"AdditionalIncludeDirectories": "", "ForcedIncludeFiles": "",
              "PrecompiledHeader": "", "ObjectFileName": ""}
    for group in tree.findall(MSBUILD + "ItemDefinitionGroup"):
        if applies(group, root):
            for defaults in group.findall(MSBUILD + "ClCompile"):
                for name in common:
                    common[name] = setting(defaults, name, common[name])

    source_root = key(root / "source")
    for item in tree.iter(MSBUILD + "ClCompile"):
        if "Include" not in item.attrib or not applies(item, root):
            continue
        if setting(item, "ExcludedFromBuild").lower() == "true":
            continue
        own = {name: setting(item, name, value) for name, value in common.items()}
        dirs = [source_root + os.sep + "include", source_root + os.sep + "src"]
        for entry in own["AdditionalIncludeDirectories"].split(";"):
            entry = entry.strip()
            if entry and "$(" not in entry.replace("$(ProjectDir)", ""):
                path = absolute(entry)
                if path == source_root or path.startswith(source_root + os.sep):
                    dirs.append(path)
        forced = []
        if own["PrecompiledHeader"] != "NotUsing":
            forced = [n for n in own["ForcedIncludeFiles"].split(";") if n and "%" not in n]
        source = absolute(item.get("Include"))
        stem = pathlib.PureWindowsPath(item.get("Include")).stem
        name = own["ObjectFileName"].replace("$(IntDir)", "").replace("\\", "/")
        obj = root / folder / name
        if not name or name.endswith("/"):
            obj = obj / (stem + ".obj")
        yield source, obj, tuple(dict.fromkeys(dirs)), tuple(forced)


def records(folder):
    """Map each source in the CL.read tlogs to (path as written, files it read)."""
    found = {}
    for log in folder.glob("*.tlog/CL*.read.*.tlog"):
        current = []
        for line in log.read_text(encoding="utf-16", errors="ignore").splitlines():
            if line.startswith("^"):
                current = line[1:].split("|")
                for path in current:
                    found.setdefault(key(path), (path, set()))
            elif not line.upper().endswith(".PCH"):
                for path in current:
                    found[key(path)][1].add(key(line))
    return found


def lost(folder):
    for _, (written, read) in sorted(records(folder).items()):
        source = pathlib.Path(written)
        obj = folder / (source.stem + ".obj")
        if any("\\raytrophistudio\\" in path.lower() for path in read):
            continue
        if not source.exists() or not obj.exists() or obj.stem.lower() == "rtpch":
            continue
        if LOCAL_INCLUDE.search(source.read_text(encoding="utf-8", errors="ignore")):
            yield obj


def outdated(units, includes, tlog, obj_time=None):
    """Judge every obj without MSBuild's help; return four lists of (obj, files).

    stale: headers (or the source) newer than the obj.
    partial: headers absent from the source's tlog record.
    maybe_stale, maybe_partial: the same, for files reachable only through an #if.
    obj_time overrides how an obj's timestamp is read (for testing).
    """
    obj_time = obj_time or (lambda obj: obj.stat().st_mtime if obj.exists() else None)
    stale, partial, maybe_stale, maybe_partial = [], [], [], []
    for source, obj, dirs, forced in units:
        built = obj_time(obj)
        if built is None or obj.stem.lower() == "rtpch" or includes.mtime(source) is None:
            continue
        files = includes.closure(source, dirs, forced)
        newer = {f for f in files if includes.mtime(f) > built}
        missing = set()
        if source in tlog:
            # Headers that arrive through the PCH never appear in a tlog record.
            missing = includes.closure(source, dirs) - tlog[source][1] - {source}
        if not newer and not missing:
            continue
        sure = includes.closure(source, dirs, forced, conditional=False)
        for found, certain, unsure in ((newer, stale, maybe_stale),
                                       (missing, partial, maybe_partial)):
            if found & sure:
                certain.append((obj, sorted(found & sure)))
            elif found:
                unsure.append((obj, sorted(found)))
    return stale, partial, maybe_stale, maybe_partial


def main():
    delete, bad = "--delete" in sys.argv[1:], set()
    includes = Includes(ROOT)

    def short(files):
        names = ", ".join(os.path.basename(f) for f in files[:3])
        return names + (f" (+{len(files) - 3} more)" if len(files) > 3 else "")

    def show(folder, label, found):
        print(f"{folder.relative_to(ROOT).as_posix()}: {len(found)} object(s) {label}")
        for obj, files in found:
            print(f"    {obj.relative_to(folder).as_posix()}: {short(files)}")

    for project, name in PROJECTS:
        folder = ROOT / name
        rows = list(lost(folder))
        print(f"{name}: {len(rows)} object(s) without a header record")
        for obj in rows:
            print("   ", obj.name)
        bad.update(rows)
        units = compile_units(ROOT / project, name, ROOT)
        stale, partial, maybe_stale, maybe_partial = outdated(units, includes, records(folder))
        show(folder, "older than a file they include", stale)
        show(folder, "with project headers missing from the tlog", partial)
        bad.update(obj for obj, _ in stale + partial)
        # Not counted in the exit code and not deleted: the #if may be off.
        for label, found in (("older than", maybe_stale), ("missing a record of", maybe_partial)):
            if found:
                show(folder, f"LOWER CONFIDENCE, {label} a conditionally included file", found)
    if delete:
        for obj in bad:
            obj.unlink(missing_ok=True)
    return 0 if delete or not bad else 1


if __name__ == "__main__":
    sys.exit(main())
