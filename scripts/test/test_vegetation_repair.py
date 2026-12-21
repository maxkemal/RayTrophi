"""External IPC contract for recipe-backed vegetation asset recovery.

The probe owns one uniquely named Daisy asset and removes only files returned
by that asset's response. It never scans or deletes a shared vegetation folder.
Run from a separate terminal while Studio is open.
"""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

from rt_ipc import RtIpc


def _owned_sidecars(glb: Path) -> list[Path]:
    return [glb, glb.with_suffix(".recipe.json"), glb.with_suffix(".asset.json"),
            glb.with_suffix(".jpg")]


def _assert_report(report: dict, stem: str, *, repaired: bool) -> None:
    assert isinstance(report, dict), report
    assert set(report) >= {"repaired", "pending", "errors", "backed_up"}, report
    assert isinstance(report["errors"], list), report
    if repaired:
        assert stem in report["repaired"], report
    else:
        assert stem in report["pending"], report
    assert not [error for error in report["errors"] if error.get("asset") == stem], report


def main() -> None:
    if not __debug__:
        raise RuntimeError("Run without -O to keep assertions enabled.")

    client = RtIpc()
    name = "RepairProbe_" + uuid.uuid4().hex
    owned: list[Path] = []
    try:
        built = client.call(
            "vegetation.build",
            species="Daisy",
            parameters={"seed": 42},
            name=name,
            save=True,
            overwrite=False,
        )
        asset = built["asset"]
        backup_path = Path(built["backup_path"])
        assert backup_path.is_file(), backup_path
        glb = Path(built["asset_path"])
        assert glb.is_absolute() and glb.name == name + ".glb"
        assert Path(asset).name == glb.name and glb.parent.name == "Generated"
        assert backup_path.is_absolute() and backup_path.name == name + ".recipe.json"
        assert "VegetationBackups" in backup_path.parts
        owned = _owned_sidecars(glb) + [backup_path]
        assert all(path.is_file() for path in owned), owned
        original_bytes = glb.read_bytes()
        original = {p: p.read_bytes() for p in owned}
        times = {p: p.stat().st_mtime_ns for p in owned[1:]}

        full = client.call("vegetation.repair", asset=Path(asset).stem, dry_run=True)
        assert not full["pending"] and not full["errors"] and not full["writes"], full
        assert not full["backed_up"], full
        assert glb.read_bytes() == original_bytes

        glb.unlink()
        assert not glb.exists()
        pending = client.call("vegetation.repair", asset=Path(asset).stem, dry_run=True)
        _assert_report(pending, Path(asset).stem, repaired=False)
        assert not glb.exists()

        repaired = client.call("vegetation.repair", asset=Path(asset).stem, dry_run=False)
        _assert_report(repaired, Path(asset).stem, repaired=True)
        assert glb.is_file() and glb.stat().st_size > 0
        rebuilt_bytes = glb.read_bytes()
        assert rebuilt_bytes == original_bytes
        assert all(path.stat().st_mtime_ns == before for path, before in times.items())
        assert Path(backup_path).is_file()
        assert Path(backup_path).stat().st_size > 0

        again = client.call("vegetation.repair", asset=Path(asset).stem, dry_run=False)
        assert not again["pending"] and not again["errors"] and not again["writes"], again
        assert glb.read_bytes() == rebuilt_bytes
        assert not again["backed_up"], again

        for path in owned[:-1]:
            path.unlink()
        recovered = client.call("vegetation.repair", asset=name)
        _assert_report(recovered, name, repaired=True)
        for path, data in original.items():
            if path.suffix == ".json":
                assert json.loads(path.read_bytes()) == json.loads(data)
            else:
                assert path.read_bytes() == data
        assert not backup_path.samefile(glb.with_suffix(".recipe.json"))

        # Simulate a library created before backups existed.
        backup_path.unlink()
        migrated = client.call("vegetation.repair", asset=name)
        assert migrated["backed_up"] == [name] and not migrated["errors"], migrated
        previous = Path(str(backup_path) + ".previous")
        assert not previous.exists()
        owned.append(previous)
        client.call("vegetation.build", species="Daisy", parameters={"seed": 7},
                    name=name, save=True, overwrite=True)
        assert json.loads(previous.read_bytes())["recipe"]["seed"] == 42
        assert json.loads(backup_path.read_bytes())["recipe"]["seed"] == 7
        recipe = glb.with_suffix(".recipe.json")
        saved = recipe.read_bytes()
        recipe.write_bytes(b"{")
        conflict = client.call("vegetation.repair", asset=name)
        assert conflict["errors"] and not conflict["writes"] and recipe.read_bytes() == b"{"
        recipe.write_bytes(saved)

        # Refuse to attach a recipe to a different mesh.
        sentinel = b"owned-sentinel"
        glb.write_bytes(sentinel)
        glb.with_suffix(".recipe.json").unlink()
        no_overwrite = client.call("vegetation.repair", asset=Path(asset).stem, dry_run=False)
        assert glb.read_bytes() == sentinel
        assert not glb.with_suffix(".recipe.json").exists()
        assert any(error.get("asset") == Path(asset).stem for error in no_overwrite["errors"]), no_overwrite
    finally:
        for path in owned:
            try:
                path.unlink()
            except FileNotFoundError:
                pass
            except OSError as error:
                print(f"cleanup warning for {path}: {error}", file=sys.stderr)


if __name__ == "__main__":
    main()
