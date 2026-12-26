"""IPC verification suite for the Online & Local Asset Library (P6).

Offline mode (default) creates a synthetic Megascans folder in %TEMP%,
verifies asset.* IPC endpoints without network access, restores the
original megascans_root setting, and cleans up the synthetic folder.

Online mode (--online) explicitly tests downloading and placing
kitchenware_fork_k01 from NVIDIA SimReady and verifying CC-BY-4.0 credits.

Run from a separate terminal with RayTrophiStudio open:
    python scripts/test/rt_asset_library_ipc.py
    python scripts/test/rt_asset_library_ipc.py --online
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rt_ipc  # noqa: E402


# Minimal valid 1x1 transparent PNG
_PNG_1X1_B64 = (
    b"iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk"
    b"+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


def _create_fake_megascans(root: Path) -> None:
    """Create a tiny synthetic Megascans tree under root."""
    if root.exists():
        shutil.rmtree(root, ignore_errors=True)

    door_dir = root / "3d" / "3d_interior_wcusci3dw"
    door_dir.mkdir(parents=True, exist_ok=True)
    (door_dir / "wcusci3dw.json").write_text(
        json.dumps(
            {
                "id": "wcusci3dw",
                "name": "Wooden Door Interior",
                "tags": ["door", "wood", "interior"],
                "categories": ["3d", "interior", "door"],
                "meta": [
                    {"key": "length", "value": "0.95m"},
                    {"key": "width", "value": "0.10m"},
                    {"key": "height", "value": "2.10m"},
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (door_dir / "wcusci3dw_Preview.png").write_bytes(base64.b64decode(_PNG_1X1_B64))
    (door_dir / "wcusci3dw_LOD0.fbx").write_bytes(b"; Kaydara FBX dummy\n")

    surface_dir = root / "surface" / "surface_test"
    surface_dir.mkdir(parents=True, exist_ok=True)
    (surface_dir / "test.json").write_text(
        json.dumps(
            {
                "id": "surface_test_01",
                "name": "Test Concrete Surface",
                "tags": ["concrete", "surface"],
                "categories": ["surface"],
                "physicalSize": "2x2 m",
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _assert_no_raw_paths(payload: object, fake_root: Path) -> None:
    """Verify serialized IPC payloads do not leak local filesystem paths."""
    serialized = json.dumps(payload).lower()
    forbidden = [
        str(fake_root).lower(),
        fake_root.as_posix().lower(),
        fake_root.name.lower(),
        "wcusci3dw_lod0.fbx",
        "wcusci3dw_preview.png",
        ":\\",
        ":/",
    ]
    for marker in forbidden:
        if marker in serialized:
            raise AssertionError(f"Raw local path marker leaked in IPC response: {marker!r}")


def _run_offline_checks(ipc: rt_ipc.RtIpc, fake_root: Path) -> None:
    """Run all offline asset.* checks against the synthetic Megascans folder."""
    # 1. asset.sources returns both simready and megascans
    sources_res = ipc.call("asset.sources")
    assert isinstance(sources_res, dict), f"asset.sources expected dict, got {type(sources_res)}"
    sources = {item["id"]: item for item in sources_res.get("sources", [])}
    assert "simready" in sources, f"Missing 'simready' in asset.sources: {list(sources)}"
    assert "megascans" in sources, f"Missing 'megascans' in asset.sources: {list(sources)}"
    assert sources["megascans"].get("count", 0) >= 2, (
        f"Expected >= 2 synthetic Megascans assets, got {sources['megascans']}"
    )
    assert sources["simready"].get("count", 0) > 0, (
        f"Expected loaded SimReady catalog, got {sources['simready']}"
    )
    print("[PASS] 1. asset.sources returned simready and megascans")

    # 2. asset.search(source="megascans", text="door") finds wcusci3dw without leaking paths
    ms_search = ipc.call("asset.search", source="megascans", text="door")
    assert isinstance(ms_search, dict), "asset.search must return a dict"
    ms_ids = [item.get("id") for item in ms_search.get("items", [])]
    assert "wcusci3dw" in ms_ids, f"Expected 'wcusci3dw' in megascans door search, got {ms_ids}"
    _assert_no_raw_paths(ms_search, fake_root)
    ms_info = ipc.call("asset.info", source="megascans", id="wcusci3dw")
    _assert_no_raw_paths(ms_info, fake_root)
    print("[PASS] 2. asset.search(megascans, 'door') found wcusci3dw with no raw paths")

    # 3. asset.search(source="simready", text="fork") finds kitchenware_fork_k01 offline
    sr_search = ipc.call("asset.search", source="simready", text="fork")
    assert isinstance(sr_search, dict), "asset.search must return a dict"
    sr_ids = [item.get("id") for item in sr_search.get("items", [])]
    assert "kitchenware_fork_k01" in sr_ids, (
        f"Expected 'kitchenware_fork_k01' in simready fork search, got {sr_ids}"
    )
    print("[PASS] 3. asset.search(simready, 'fork') found kitchenware_fork_k01 offline")

    # 4. asset.info(source="simready", id="kitchenware_fork_k01") metadata check
    fork_info = ipc.call("asset.info", source="simready", id="kitchenware_fork_k01")
    assert isinstance(fork_info, dict), "asset.info must return a dict"
    assert isinstance(fork_info.get("bytes"), int) and fork_info["bytes"] > 0, (
        f"Expected positive integer bytes, got {fork_info.get('bytes')!r}"
    )
    assert fork_info.get("license") == "CC-BY-4.0", (
        f"Expected license 'CC-BY-4.0', got {fork_info.get('license')!r}"
    )
    assert isinstance(fork_info.get("local"), bool), (
        f"Expected bool 'local', got {fork_info.get('local')!r}"
    )
    assert isinstance(fork_info.get("attribution"), str) and fork_info["attribution"].strip(), (
        f"Expected non-empty 'attribution', got {fork_info.get('attribution')!r}"
    )
    print("[PASS] 4. asset.info(simready, 'kitchenware_fork_k01') returned valid metadata")

    # 5. asset.jobs() and asset.credits() return valid dicts
    jobs_res = ipc.call("asset.jobs")
    assert isinstance(jobs_res, dict) and isinstance(jobs_res.get("jobs"), list), (
        f"asset.jobs() returned invalid shape: {jobs_res!r}"
    )
    credits_res = ipc.call("asset.credits")
    assert isinstance(credits_res, dict) and isinstance(credits_res.get("credits"), list), (
        f"asset.credits() returned invalid shape: {credits_res!r}"
    )
    print("[PASS] 5. asset.jobs() and asset.credits() returned valid dicts")

    # 6. Invalid inputs behave cleanly
    ok_bogus, err_bogus = ipc.try_call("asset.search", source="bogus")
    assert not ok_bogus, f"Expected failure for source='bogus', got success: {err_bogus}"

    ok_limit, limit_res = ipc.try_call("asset.search", source="simready", limit=999)
    if ok_limit:
        assert isinstance(limit_res, dict), "Clamped asset.search must return a dict"
        assert limit_res.get("limit", 999) <= 200 and len(limit_res.get("items", [])) <= 200, (
            f"Expected limit=999 to be clamped <= 200, got {limit_res.get('limit')}"
        )

    ok_evil_info, err_evil_info = ipc.try_call("asset.info", source="simready", id="../evil")
    assert not ok_evil_info, f"Expected failure for id='../evil', got success: {err_evil_info}"

    ok_evil_fetch, err_evil_fetch = ipc.try_call("asset.fetch", source="simready", id="../evil")
    assert not ok_evil_fetch, (
        f"Expected failure for fetch id='../evil', got success: {err_evil_fetch}"
    )
    print("[PASS] 6. Invalid inputs handled cleanly")


def _wait_download_job(ipc: rt_ipc.RtIpc, job_id: str, timeout_s: float = 180.0) -> dict:
    """Poll asset.jobs() until job_id completes or fails."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        jobs_res = ipc.call("asset.jobs")
        for job in jobs_res.get("jobs", []):
            if job.get("job") == job_id:
                state = job.get("state")
                if state == "completed":
                    return job
                if state in ("failed", "cancelled"):
                    raise RuntimeError(f"Download job {job_id} {state}: {job.get('error')}")
        time.sleep(0.25)
    raise TimeoutError(f"Timed out waiting for asset job {job_id}")


def _wait_usd_import(ipc: rt_ipc.RtIpc, timeout_s: float = 60.0) -> None:
    """Wait for an active StudioUsd import to settle if scene.usd_status is available."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        ok, status = ipc.try_call("scene.usd_status")
        if not ok or not isinstance(status, dict):
            return
        state = status.get("state", "")
        if state in ("", "idle", "done"):
            return
        if state == "error":
            raise RuntimeError(f"USD import failed: {status.get('error')}")
        time.sleep(0.25)
    raise TimeoutError("Timed out waiting for scene.usd_status")


def _run_online_checks(ipc: rt_ipc.RtIpc) -> None:
    """Opt-in online checks: fetch and add kitchenware_fork_k01 and verify CC-BY-4.0 credit."""
    fetch_res = ipc.call("asset.fetch", source="simready", id="kitchenware_fork_k01")
    assert isinstance(fetch_res, dict), f"asset.fetch returned invalid result: {fetch_res!r}"
    if not (fetch_res.get("local") and fetch_res.get("state") == "completed"):
        job_id = fetch_res.get("job")
        assert job_id, f"Expected non-empty job id from asset.fetch, got {fetch_res!r}"
        _wait_download_job(ipc, job_id)
    print("[PASS] Online 1. asset.fetch(simready, 'kitchenware_fork_k01') completed")

    add_res = ipc.call(
        "asset.add",
        source="simready",
        id="kitchenware_fork_k01",
        position=[0, 0, 0],
        name="TestFork",
    )
    assert isinstance(add_res, dict), f"asset.add returned invalid result: {add_res!r}"
    add_state = add_res.get("state")
    add_job = add_res.get("job", "")
    if add_state == "queued" and add_job:
        _wait_download_job(ipc, add_job)
        _wait_usd_import(ipc)
    elif add_state == "importing":
        _wait_usd_import(ipc)

    credits_res = ipc.call("asset.credits")
    credits_list = credits_res.get("credits", [])
    fork_credits = [
        c for c in credits_list
        if c.get("id") == "kitchenware_fork_k01" and c.get("license") == "CC-BY-4.0"
    ]
    assert fork_credits, (
        f"Expected CC-BY-4.0 credit for kitchenware_fork_k01, got {credits_list!r}"
    )
    print("[PASS] Online 2. asset.add placed TestFork and asset.credits lists CC-BY-4.0")


def main() -> int:
    parser = argparse.ArgumentParser(description="Asset Library IPC verification suite")
    parser.add_argument(
        "--online",
        action="store_true",
        help="Explicitly run online fetch/add test for kitchenware_fork_k01",
    )
    args = parser.parse_args()

    temp_base = Path(os.environ.get("TEMP") or tempfile.gettempdir())
    fake_root = temp_base / "rt_antigravity_ipc_fake_ms"
    _create_fake_megascans(fake_root)

    ipc = rt_ipc.RtIpc()
    orig_root = None
    try:
        orig_settings = ipc.call("asset.settings")
        orig_root = orig_settings.get("megascans_root", "")

        updated = ipc.call("asset.settings", megascans_root=str(fake_root))
        if updated.get("megascans_error"):
            raise RuntimeError(f"Failed to scan fake Megascans folder: {updated['megascans_error']}")

        _run_offline_checks(ipc, fake_root)
        if args.online:
            _run_online_checks(ipc)
    finally:
        if orig_root is not None:
            try:
                ipc.call("asset.settings", megascans_root=orig_root)
            except Exception as exc:
                print(f"[WARN] Failed to restore megascans_root: {exc}", file=sys.stderr)
        ipc.close()
        shutil.rmtree(fake_root, ignore_errors=True)

    print("ALL ASSET LIBRARY IPC CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
