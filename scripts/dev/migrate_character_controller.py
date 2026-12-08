"""One-shot migration: game_design.third_person_controller -> character_controller.

2026-12-08 (docs/dev/FIRST_PERSON_CONTROLLER.md, F0). The engine no longer reads the old
key and rejects flat camera_* fields, so a project that is not migrated opens with no
player character (SceneLog says why).

What changes:
  * RTP (*.rtp, JSON): game_design.third_person_controller -> game_design.character_controller
  * <project>.controller.json sidecars: the object itself
  * camera_distance/height/shoulder/smoothing -> third_person.{distance,height,shoulder,smoothing}

Usage (dry run by default; --write applies and keeps a .bak next to each file):
  python scripts/dev/migrate_character_controller.py <file-or-folder> [...] [--write]
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

FLAT = {
    "camera_distance": "distance",
    "camera_height": "height",
    "camera_shoulder": "shoulder",
    "camera_smoothing": "smoothing",
}


def migrate_controller(config):
    """Returns (new_config, changed)."""
    if not isinstance(config, dict):
        return config, False
    changed = False
    view = config.get("third_person")
    if view is None:
        view = {}
    for old, new in FLAT.items():
        if old in config:
            view.setdefault(new, config.pop(old))
            changed = True
    if changed:
        config["third_person"] = view
    return config, changed


def migrate_rtp(doc):
    design = doc.get("game_design") if isinstance(doc, dict) else None
    if not isinstance(design, dict):
        return False
    changed = False
    if "third_person_controller" in design:
        old = design.pop("third_person_controller")
        if "character_controller" in design:
            raise ValueError("both third_person_controller and character_controller present")
        design["character_controller"] = old
        changed = True
    if "character_controller" in design:
        design["character_controller"], moved = migrate_controller(design["character_controller"])
        changed = changed or moved
    return changed


def detect_indent(text):
    for line in text.splitlines()[1:20]:
        stripped = line.lstrip(" ")
        if stripped and len(stripped) != len(line):
            return len(line) - len(stripped)
    return None


def process(path, write):
    text = path.read_text(encoding="utf-8")
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as error:
        print(f"SKIP {path}: not JSON ({error})")
        return False
    if path.name.endswith(".controller.json"):
        doc, changed = migrate_controller(doc)
    else:
        changed = migrate_rtp(doc)
    if not changed:
        return False
    print(("MIGRATE " if write else "WOULD MIGRATE ") + str(path))
    if write:
        shutil.copy2(path, path.with_name(path.name + ".bak"))
        out = json.dumps(doc, ensure_ascii=False, indent=detect_indent(text))
        newline = "\r\n" if "\r\n" in text else "\n"
        path.write_text(out.replace("\n", newline) + ("" if not text.endswith(("\n", "\r\n")) else newline),
                        encoding="utf-8", newline="")
    return True


def candidates(root):
    if root.is_file():
        yield root
        return
    for pattern in ("*.rtp", "*.controller.json"):
        yield from root.rglob(pattern)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--write", action="store_true", help="apply (default: dry run)")
    args = parser.parse_args()
    count = 0
    for root in args.paths:
        for path in candidates(root):
            count += process(path, args.write)
    print(f"{count} file(s) {'migrated' if args.write else 'need migration'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
