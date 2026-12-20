"""Offline API wiring checks or matching live tests for IPC and embedded rt.

python -B scripts/test/check_scatter_page_controls.py
python -B scripts/test/check_scatter_page_controls.py --player
python -B scripts/test/check_scatter_page_controls.py --studio
Embedded Python: import check_scatter_page_controls as check; check.embedded()
"""
from pathlib import Path
import argparse
import json


def contract(status, configure, errors):
    initial = status()
    saved = initial["config"]
    assert set(saved) == {"enabled", "page_kib", "vram_mib", "ram_mib", "reads", "uploads"}
    assert {"active", "bound", "reason", "startup_supported", "binding_pending",
            "generation", "index_generation", "total_cells", "fine_cells", "coarse_cells",
            "assets", "resident", "pinned", "requests", "hits", "evictions", "pending",
            "failures", "uploaded_bytes", "ram_bytes", "vram_bytes", "fallbacks",
            "triangles", "original", "overflows", "culled", "missing", "peak_ram_bytes",
            "reloads", "read_bytes", "pending_evictions", "as_bytes", "scratch_bytes",
            "peak_tracked_bytes", "io_latency_us", "shadow_requests", "pool_overflows",
            "used_slots", "capacity_slots", "level0", "level1", "level2_plus"} <= initial.keys()
    invalid = [{}, {"enabled": 1}, {"page_kib": 96}, {"vram_mib": -1},
               {"ram_mib": 0}, {"uploads": 257}, {"reads": 1.5},
               {"reads": True}, {"reads": 2, "uploads": -1},
               {"reads": 3, "unknown_option": 1}, {"uploads": 2**32 + 1}]
    if not initial["startup_supported"]:
        invalid.append({"enabled": True})
    try:
        for args in invalid:
            try:
                configure(**args)
            except errors:
                assert status()["config"] == saved
            else:
                raise AssertionError(f"configuration accepted invalid patch {args!r}")
        for reads, uploads in [(1, 2), (5, 3)]:
            updated = configure(reads=reads, uploads=uploads)
            assert updated["config"] == dict(saved, reads=reads, uploads=uploads)
            assert updated["bound"]["uploads"] == uploads
            assert status()["config"] == updated["config"]
    finally:
        configure(**saved)
    assert status()["config"] == saved
    print("PASS strict rejection, atomic updates, live quotas, status and restoration")


def embedded():
    import rt
    geometry = rt.streaming.geometry
    contract(geometry.status, geometry.configure, (ValueError, TypeError))


def ipc(player):
    from rt_ipc import RtIpc, PLAYER_PIPE_NAME, RtIpcError
    client = RtIpc(PLAYER_PIPE_NAME) if player else RtIpc()
    try:
        contract(lambda: client.call("streaming.geometry.status"),
                 lambda **kw: client.call("streaming.geometry.configure", **kw), RtIpcError)
    finally:
        client.close()


def offline():
    root = Path(__file__).resolve().parents[2]
    api = root / "RayTrophiStudio/source/src/Api"
    def read(name):
        return (api / name).read_text(encoding="utf-8-sig")
    methods = json.loads((root / "scripts/ipc_descriptor_overlay.json").read_bytes())
    settings = methods["streaming.geometry.configure"]["params"]
    controls = read("ScatterPageControls.inl")
    for key in settings:
        assert f'key == "{key}"' in controls
    assert len(settings) == 6
    for action in ("status", "configure"):
        name = "streaming.geometry." + action
        assert name in read("RtPlayerIpcPolicy.h")
        assert name in read("RtIpcMethodDescriptors.cpp")
        for layer in ("RtIpcStreaming.cpp", "RtPythonStreaming.cpp"):
            assert f"Streaming::Pages::{action}(" in read(layer)
    assert 'def_submodule("geometry"' in read("RtPythonStreaming.cpp")
    assert "rtapi::getStreamingStatus(info)" in controls
    assert "mgr.indexedGeneration() != gen" in read("RtApiStreaming.cpp")
    assert "throw " not in controls and "catch (" not in controls
    assert "rtapi::Result configure(" in controls and "Result::fail(" in controls
    assert controls.count("s.requested = next;") == 1
    assert controls.index("if (next.enabled && !s.supported)") < controls.index("s.requested = next;")
    for project in ("RayTrophiStudio/RayTrophiPlayer.vcxproj",
                    "RayTrophiStudio/RayTrophiStudio.vcxproj",
                    "android/app/src/main/cpp/player_sources.cmake"):
        text = (root / project).read_text(encoding="utf-8-sig")
        for unit in ("RtApiStreaming.cpp", "RtIpcStreaming.cpp"):
            assert unit in text, project
    print("PASS geometry service, Player allowlist, descriptors, scene generation and build wiring")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--studio", action="store_true")
    mode.add_argument("--player", action="store_true")
    args = parser.parse_args()
    if args.studio or args.player:
        ipc(args.player)
    else:
        offline()
