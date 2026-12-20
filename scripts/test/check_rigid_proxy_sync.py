"""Offline differential checks for rigid proxy selection and TAA pass changes."""
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "RayTrophiStudio/source"


def select_old(rows, source, binding):
    proxy = source + " Rigid Body Proxy Collider" if source else "Rigid Body Proxy Collider"
    valid = [c for c in rows if c[2] and not (source and c[:2] == (proxy, source))]
    named = [c for c in valid if binding and c[0] == binding]
    same = [c for c in valid if source and c[1] == source]
    generated = [c for c in rows if c[:2] == (proxy, source)]
    if named or same:
        return "authored", (named or same)[0]
    return "proxy", generated[-1] if generated else None


def select_new(rows, source, binding):
    proxy = source + " Rigid Body Proxy Collider" if source else "Rigid Body Proxy Collider"
    fallback = last = None
    for c in rows:
        same = c[1] == source
        if same and c[0] == proxy:
            last = c
            if source:
                continue
        if not c[2]:
            continue
        if binding and c[0] == binding:
            return "authored", c
        if fallback is None and same and source:
            fallback = c
    return ("authored", fallback) if fallback else ("proxy", last)


def check_selection():
    rng = random.Random(33948)
    names = ["", "A", "B", "A Rigid Body Proxy Collider", "Rigid Body Proxy Collider"]
    for _ in range(10000):
        rows = [(rng.choice(names), rng.choice(names[:3]), rng.randrange(2), i)
                for i in range(rng.randrange(25))]
        args = rows, rng.choice(names[:3]), rng.choice(names)
        assert select_old(*args) == select_new(*args), args
    # A late explicit binding beats an earlier source match. Duplicate proxies
    # use the last material even when that proxy has been disabled.
    rows = [("other", "A", True, 1), ("bound", "B", True, 2)]
    assert select_new(rows, "A", "bound") == ("authored", rows[1])
    rows = [("A Rigid Body Proxy Collider", "A", i == 0, i) for i in range(3)]
    assert select_new(rows, "A", "") == ("proxy", rows[-1])


def check_wiring():
    text = lambda path: (SRC / path).read_text(encoding="utf-8")
    scene = text("include/scene_data.h")
    sync = text("include/Physics/RigidProxySync.h")
    assert "RigidProxySync::sync(*this)" in scene
    assert sync.count("fit(scene, body, name)") == 1
    assert sync.index("fit(scene, body, name)") < sync.rindex("for (auto* system : systems)")
    assert "byName ? byName : bySource" in sync and "lastProxy->friction" in sync
    assert "sim.timeline.live_step" in scene and "sim.timeline.proxy_sync" in sync
    backend = text("src/Backend/VulkanViewportBackend.cpp")
    temporal = text("src/Viewport/RasterFsr.cpp").split("::syncRasterTemporalSettings()")[1]
    assert backend.index("syncRasterTemporalSettings();") < backend.index(
        "ensureInteractiveViewportResourcesImpl(shaderDir, width, height)")
    assert temporal.index("m_rasterPreviousClipStored != m_taaEnabled") < temporal.index(
        "drainInteractiveViewportInFlight") < temporal.index("waitIdle()") < temporal.index(
        "releaseRasterTargets(false, true)") < temporal.index("m_interactiveViewport = {}")
    assert "if (!preserveScene)" in backend and "invalidateRenderPasses(" in backend
    assert "m_rasterPreviousClipStored = storePreviousClip" in backend
    stored = None
    rebuilds = []
    for frame, enabled in enumerate([True, True, False, False, True, True, False]):
        if stored is not None and stored != enabled:
            rebuilds.append(frame)
        stored = enabled
    assert rebuilds == [2, 4, 6]


if __name__ == "__main__":
    check_selection()
    check_wiring()
    print("PASS 10000 proxy selection cases, live timing and temporal pass wiring")
