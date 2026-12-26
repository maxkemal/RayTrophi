"""Creature Studio X3. Default is offline. --live requires an open disposable RoadValley copy.

Run from an external terminal. --live saves and reopens the disposable project and removes
the temporary definitions afterwards. No installed species file is modified.
"""
import argparse
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "RayTrophiStudio/assets/fauna"
GROUPS = {"animals": "animal", "birds": "bird", "fish": "fish", "insects": "insect"}


def fixtures():
    for group, prefix in GROUPS.items():
        docs = [json.loads(p.read_text(encoding="utf-8-sig"))
                for p in sorted((ASSETS / group).glob("*.json"))]
        assert docs and len({entry["id"] for entry in docs}) == len(docs)
        assert all(entry["id"].startswith(prefix + ".") for entry in docs)
        example = dict(docs[0], id=prefix + ".catalog_test")
        assert all(entry["id"] != example["id"] for entry in docs)
        yield group, example


def live(path):
    from rt_ipc import RtIpc, RtIpcError

    copy = path.resolve(strict=True)
    if copy.name != "RoadValley.rtp" or not copy.is_relative_to(
            (ROOT / "docs/dev/.captures").resolve()):
        raise RuntimeError("Use a disposable RoadValley.rtp under docs/dev/.captures")
    call = RtIpc().call

    def active():
        current = call("project.path")
        return Path(current["path"] if isinstance(current, dict) else current).resolve() == copy

    def catalog():
        result = call("fauna.species")
        assert isinstance(result["species"], list)
        assert set(result["groups"]) == set(GROUPS)
        return {entry["id"]: entry for rows in result["groups"].values() for entry in rows}

    if not active():
        raise RuntimeError("Open the disposable project first")
    initial = catalog()
    created = []
    try:
        for group, doc in fixtures():
            key = dict(group=group, id=doc["id"])
            assert key["id"] not in initial
            call("fauna.species_set", **key, definition=doc, enabled=False, density=0.5)
            created.append(key)
            row = catalog()[key["id"]]
            assert row["project"] and not row["enabled"] and row["density"] == 0.5
            for bad in ({"density": -1}, {"enabled": 1}, {"extra": True}):
                try:
                    call("fauna.species_set", **key, **bad)
                except RtIpcError:
                    pass
                else:
                    raise AssertionError(bad)
                assert catalog()[key["id"]] == row
            call("fauna.species_set", **key, enabled=True)
            assert catalog()[key["id"]]["enabled"]
        call("fauna.reload")
        call("project.save", path=str(copy))
        call("project.new")
        call("project.open", path=str(copy))
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if active() and all(k["id"] in catalog() for k in created):
                break
            time.sleep(0.25)
        else:
            raise AssertionError("project catalog was not restored")
        for key in created:
            row = catalog()[key["id"]]
            assert row["project"] and row["enabled"] and row["density"] == 0.5
    finally:
        if active():
            for key in created:
                if key["id"] in catalog():
                    call("fauna.species_remove", **key)
            assert catalog() == initial
            call("project.save", path=str(copy))
    print("PASS X3 project species, validation, reload and RTP round trip")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", type=Path, metavar="COPY")
    args = parser.parse_args()
    assert len(list(fixtures())) == 4
    print("PASS X3 offline fixtures for four groups")
    if args.live:
        live(args.live)
