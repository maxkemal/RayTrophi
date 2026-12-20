"""Offline numerical and source checks. No hardware RT or Player required."""
import math
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import bench_rayfusion_shadow as bench

ROOT = Path(__file__).resolve().parents[2] / "RayTrophiStudio/source"


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def shadow_publication():
    # A mapped input, a second queue in the same family and a dedicated
    # transfer family must all converge on one complete AS generation.
    for family in (None, 0, 3):
        for fail in (None, "signal", "wait", "fence", "blas"):
            events = []
            if family is not None:
                events.append("copy")
                if family != 0:
                    events.append("release")
                events += ["signal", "wait"]
                if family != 0:
                    events.append("acquire")
                events.append("fence")
            events += ["blas", "tlas", "ray"]
            completed = events[:events.index(fail)] if fail in events else events
            if "ray" in completed:
                assert completed[-3:] == ["blas", "tlas", "ray"]
                if family is not None:
                    assert completed.index("wait") < completed.index("blas")
                    assert ("acquire" in completed) == (family != 0)
            else:
                assert "tlas" not in completed

    # Two owners sharing a pool. Replace A during construction, then recycle
    # its slot. A queued request cannot bless the new data, B stays resident.
    pages = {"a": 1, "b": 2}
    surfaces = {"a": (1, [10]), "b": (2, [20, 21])}

    def select(key):
        token, parts = surfaces[key]
        return tuple(parts) if pages.get(key) == token and len(parts) == 2 else ()

    assert not select("a")
    pages["a"] = 3
    surfaces["a"][1].append(11)
    assert not select("a") and select("b") == (20, 21)
    surfaces["a"] = (3, [30, 31])
    assert select("a") == (30, 31)
    del pages["a"]
    assert not select("a")
    pages["a"] = 4
    assert not select("a") and select("b") == (20, 21)

    queue = read("src/Viewport/RayFusionShadowQueue.h")
    mega = read("src/Viewport/MeshletMegaBuffer.cpp")
    geometry = read("src/Viewport/RayFusionShadowGeometry.h")
    host = read("src/Viewport/RayFusionShadowInstances.h")
    backend = read("src/Backend/VulkanBackend.cpp")
    assert "families[main].queueCount > 1" in queue and "if (src != dst)" in queue
    assert "handoff.srcQueueFamilyIndex = src" in queue
    assert "handoff.dstQueueFamilyIndex = dst" in queue
    assert "signal.pSignalSemaphores = &ready" in queue and "wait.pWaitSemaphores = &ready" in queue
    assert queue.index("vkQueueSubmit(producer") < queue.index("vkQueueSubmit(consumer")
    assert queue.index("vkQueueSubmit(consumer") < queue.index("waitFenceBounded")
    assert "waitFenceBounded(device, sent" in queue and "waitFenceBounded(device, done" in queue
    assert "if (!endSingleTimeCommands(cmd))" in backend
    assert "m_pendingCompactions.pop_back()" in read("src/Viewport/RayFusionSceneAS.cpp")
    assert geometry.index("transfer.upload(") < geometry.rindex("device.createTriangleBLAS_Device(")
    assert "request.plan.lock()" in geometry and "request.page !=" in geometry
    assert "surface.publication = ++nextPublication" in geometry
    assert "found->second.page != page" in host and "record.publication" in host
    assert "shadow.pagesCurrent" in read("src/Viewport/MaterialPreviewRtShadow.cpp")
    assert mega.index("impl_->uploadPage(") < mega.index("entry.generation = same")
    assert "waitFenceBounded" in mega and "old->generation : ++serial" in mega
    assert "pages(m_meshletPageMutex)" in backend
    assert "pages(m_meshletPageMutex, m_mutex)" in read("src/Backend/VulkanBackend_ScatterLod.cpp")
    print("PASS queue handoff, page replacement, stale requests and publication (offline)")


def shadow_groups():
    # Morton sort on a welded grid, including coincident centroids and a
    # zero-extent axis. Compare oriented triangles with multiplicity.
    from collections import Counter
    side = 92
    triangles = []
    for y in range(side - 1):
        for x in range(side - 1):
            a = y * side + x
            triangles.extend([(a, a + 1, a + side), (a + side, a + 1, a + side + 1)])
    triangles.extend(triangles[:7])

    def code(tri):
        coords = [sum(v % side for v in tri), sum(v // side for v in tri), 0]
        q = [int(c * 1023 / (3 * (side - 1))) for c in coords]
        return sum(((v >> b) & 1) << (3*b + axis)
                   for axis, v in enumerate(q) for b in range(10))

    leaves = [[]]
    vertices = set()
    for tri in sorted(triangles, key=code):
        if len(vertices.union(tri)) > 64 or len(leaves[-1]) == 124:
            leaves.append([])
            vertices.clear()
        leaves[-1].append(tri)
        vertices.update(tri)
    for width in (8, 32, 128):
        packs = [leaves[i:i+width] for i in range(0, len(leaves), width)]
        assert len(packs) > 1 and 0 < len(packs[-1]) <= width
        assert Counter(t for p in packs for leaf in p for t in leaf) == Counter(triangles)
        for completed in range(len(packs) + 1):
            for same_generation in (False, True):
                ready = same_generation and completed == len(packs)
                # Original slot 1 culled, slot 2 expanded, procedural tail intact.
                rows = [0, 2, 3] + ([2] * (len(packs) - 1) if ready else [])
                extra = len(rows) - 3
                assert 4 - (len(rows) - extra) == 1
                assert rows.count(2) == (len(packs) if ready else 1)
                assert rows[:len(rows) - extra] == [0, 2, 3]

    budget = 64 << 20
    for free in (0, 1, 4095, 4096, 4097, budget):
        scratch, staging, blas = 1024, 1024, 1024
        fits = free >= staging + scratch and blas <= (free - staging - scratch) // 2
        assert fits == (free >= 4096)
    plan = read("src/Viewport/RayFusionShadowGroups.h")
    host = read("src/Viewport/RayFusionShadowInstances.h")
    cache = read("src/Viewport/RayFusionShadowGeometry.h")
    scene = read("src/Viewport/RayFusionSceneAS.cpp")
    assert "used + added > 64 || triangles == 124" in plan
    assert "mesh.indexCount != indices.size()" in plan and "v >= mesh.vertexCount" in plan
    assert "allocated.fetch_sub(reservation)" in plan
    assert "ri.shadowWind || ri.simPoolSlot" in host and "Mode::Static" in host
    assert "found->second.plan != mesh.shadowGroups" in host
    assert "parts.size() != plan.ends.size()" in host and "hits[i].materialIds = 0" in host
    assert "extraGroups + extra > 4096" in host and "changes[count + i]" in host
    assert "hits[restore.slot].materialIds = restore.materialIds" in host
    assert "shadow.revertGroups(hits)" in read("src/Viewport/MaterialPreviewRtShadow.cpp")
    assert "MATERIAL_FLAGS_PREVIEW_CUTOUT" in cache.split("static bool eligible")[1].split("void releaseParts")[0]
    assert "releaseParts(device, surface);" in cache and "surface.failed = true" in cache
    assert "budget - bytes - ci.size" in cache and "scratchBytes > buildBudget" in scene
    assert "shadow.sourceCount - (selected - shadow.extraGroups)" in read(
        "src/Viewport/MaterialPreviewRtShadow.cpp")


def pivot():
    # Nonzero local pivot, rotated and scaled instance, world tilt towards +X.
    base = (2, 1, -3)
    original = [(0, 0, 2, 5), (0, 2, 0, -7), (-2, 0, 0, 3)]

    def point(rows, p):
        return [sum(a*b for a, b in zip(row, (*p, 1))) for row in rows]

    root = point(original, base)
    for angle in (0, 0.13, -0.13):
        c, s = math.cos(angle), math.sin(angle)
        rows = []
        for x, y, z, t in original:
            new_y, new_z = y*c + z*s, z*c - y*s
            rows.append((x, new_y, new_z, t + (y-new_y)*base[1] + (z-new_z)*base[2]))
        assert math.dist(root, point(rows, base)) < 1e-9
        crown = point(rows, (2, 5, -3))
        assert math.dist(crown, (root[0]+8*s, root[1]+8*c, root[2])) < 1e-9
        if angle == 0:
            assert rows == original
    record = bytearray(struct.pack("<12fIIQ", *sum(original, ()), 0x05000015, 7, 123))
    header = record[:56]
    struct.pack_into("<II", record, 56, 0xabcdef00, 0x12345678)
    assert len(record) == 64 and record[:56] == header
    assert struct.unpack_from("<Q", record, 56)[0] == 0x12345678abcdef00


def volumes():
    # Independent +Z 90-degree perspective reference. Each plane bounds the
    # same ray parameter. Local t is a fraction, sun t is world distance.
    planes = [(1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1), (0, 0, 1)]

    def keep(point, extent, lights):
        if not lights or not all(map(math.isfinite, (*point, extent))) or extent < 0:
            return True
        dot = lambda a, b: sum(x*y for x, y in zip(a, b))
        for sun, source, *size in lights:
            radius = size[0] if size else 0
            if not math.isfinite(radius) or radius < 0:
                return True
            if not all(map(math.isfinite, source)) or (sun and not any(source)):
                return True
            lo, hi = 0, 100001 if sun else 1
            for n in planes:
                edge = dot(n, point) + sum(map(abs, n))*extent + 0.25*math.sqrt(dot(n, n))
                slope = dot(n, source) - radius * math.sqrt(dot(n, n))
                if slope < 0:
                    lo = max(lo, edge / slope)
                elif slope > 0:
                    hi = min(hi, edge / slope)
                elif edge < 0:
                    hi = -1
            if lo <= hi:
                return True
        return False

    local = (False, (0, 0, -10))
    sun = (True, (0.8, 0, -0.6))
    assert keep((8, 0, -4), 0, [sun])  # receiver (0,0,2), ten units to caster
    assert not keep((-8, 0, -4), 0, [sun])
    assert keep((0, 0, -4), 0, [sun, local])
    assert not keep((0, 0, -11), 0, [local])
    assert keep((0, 0, -10.25), 0, [local])
    assert not keep((0, 0, -10.26), 0, [local])
    assert keep((0, 0, -11), 1, [local])
    assert keep((math.nan, 0, 0), 0, [sun])
    assert keep((0, 0, -25), -1, [local])
    assert keep((0, 0, -25), 0, [local, (True, (0, 0, 0))])
    assert keep((0, 0, -25), 0, [])
    # An off-screen corner can cast even when the light center cannot.
    area = (False, (0, 0, 2), 10)
    assert not keep((8, 0, 2), 0, [area[:2]])
    assert keep((8, 0, 2), 0, [sun, area])
    assert keep((100, 0, 2), 0, [(*area[:2], math.nan)])
    for sx in (-1, 1):
        for sy in (-1, 1):
            for step in range(101):
                t = step / 100
                assert keep((8*sx*t, 6*sy*t, 2), 0, [area])
    # Grazing direction and near-parallel plane. Any point on the sampled
    # segment to the light must survive, even across a camera-plane crossing.
    for step in range(1, 100):
        t = step / 100
        assert keep((8*t, 0, 2-6*t), 0, [sun])
        assert keep((1-t, 0, 2-12*t), 0, [local])
        assert keep((100*t, 2+0.001*t, 2), 0, [(True, (1, 0.00001, 0))])

    # Sparse custom indices, unrelated wind slots, and a procedural tail.
    records = [(0, 9), (1, None), (2, 77), (3, 11), (0xfffffe, None)]
    selected = [(i+1, wind) for i, (_, wind) in enumerate(records) if i not in (0, 3)]
    assert [(records[src-1][0], wind) for src, wind in selected] == [
        (1, None), (2, 77), (0xfffffe, None)]


def receiver_depth():
    # CPU reference of the completed-slot histogram, including overflow.
    def cutoff(distances):
        if len(distances) < 64:
            return 0
        rank = math.ceil(len(distances) * 0.97)
        bucket = int(sorted(distances)[rank-1] // 4)
        return 0 if bucket >= 127 else 4*(bucket+1)+12

    assert cutoff([]) == cutoff([2]*63) == cutoff([600]*100) == 0
    radius = cutoff([11]*97 + [1000]*3)
    assert radius == 24
    assert cutoff([11]*96 + [1000]*4) == 0
    # A stale short cutoff can only redirect a ray to the main scene.
    for distance, expected in ((24, 0), (24.01, 1), (float("nan"), 1)):
        assert int(not distance <= radius) == expected

    # Any caster on a retained receiver-light segment belongs to its capsule,
    # even if the source is behind the eye or the sun nearly horizontal.
    import random
    rand = random.Random(622)
    dot = lambda a, b: sum(x*y for x, y in zip(a, b))
    for _ in range(2000):
        r = [rand.uniform(-13, 13) for _ in range(3)]
        l = [rand.uniform(-500, 500) for _ in range(3)]
        t = rand.random()
        for sun in (True, False):
            point = [(1 if sun else 1-t)*x+t*y for x, y in zip(r, l)]
            u = min(1, max(0, dot(point, l) / dot(l, l)))
            assert math.dist(point, [u*x for x in l]) <= radius

    raster = read("shaders/raster_cull.comp")
    assert "texelFetch(hiZTex, ivec2(x, y), level)" in raster
    assert "greaterThan(hi - lo, ivec2(3))" in raster
    # A hole in any covered cell keeps the instance, including interior cells.
    for hole in range(16):
        cells = [0.9]*16
        cells[hole] = 1
        assert not all(0.99 > z+1e-4 for z in cells)


def local_hulls():
    # Sample actual ray segments between balls, with caster centers offset
    # from those rays by the bounding radius. Include both taper directions.
    from random import Random
    rng = Random(801)

    def misses(r, s, length, x, y, pad):
        if not 0 < x < length or abs(s-r) >= length:
            return False
        k = (s-r)/length
        return y*y*(1-k*k) > (r+k*x+pad+1e-5*(length+r+s))**2

    assert misses(10, 0, 100, 95, 8, .5)
    assert not misses(10, 12, 100, 95, 11, .5)
    for r, s in ((10, 0), (10, 2), (2, 10), (0.01, 0.01), (120, 2), (1, 100)):
        for _ in range(2000):
            a, b, c = (rng.random()*math.tau for _ in range(3))
            t = rng.random()
            pad = rng.uniform(.5, 4)
            x = (1-t)*r*math.cos(a) + t*(100+s*math.cos(b)) + pad*math.cos(c)
            y = (1-t)*r*math.sin(a) + t*s*math.sin(b) + pad*math.sin(c)
            assert not misses(r, s, 100, x, y, pad)


def regional_and_bands():
    # Odd viewport sizes and pixel centres must fit the same padded tile
    # planes on both sides of every internal edge.
    import random
    rng = random.Random(4913)
    limits = [16, 28, 100, 0, 80, 16, 200, 44]
    for width, height in ((1, 1), (1279, 721), (1920, 1080)):
        for _ in range(1500):
            x, y = rng.randrange(width), rng.randrange(height)
            tile = 4*(2*y//height) + 4*x//width
            limit = limits[tile]
            if not limit:
                continue
            u = (2*x+1)/width - 1
            v = (2*y+1)/height - 1
            left, top = (tile % 4)*0.5-1, tile//4-1
            z = limit/math.sqrt(1+u*u+v*v)
            point = (u*z, v*z, z)
            for source, sun in (((12, -3, -20), False), ((100, 3, -20), True)):
                t = rng.random()
                caster = tuple((1 if sun else 1-t)*a + t*b for a, b in zip(point, source))
                for axis, lo, span, dim in ((0, left, .5, width), (1, top, 1, height)):
                    for sign, edge in ((1, lo), (-1, lo+span)):
                        def side(p):
                            return sign*p[axis] + (4/dim - sign*edge)*p[2]
                        assert side(caster) + 1e-9 >= t*side(source)
    # Every combination retains the contiguous range enclosing all visible
    # bands, even when the LOD has a non-divisible triangle count.
    for n in (2048, 2051, 999999):
        for mask in range(256):
            visible = [j for j in range(8) if mask & (1 << j)]
            first = min(visible, default=8)
            last = max(visible, default=-1)+1
            low, high = 8, 0
            for step in range(8):
                j = 8 - (step-low) if low < 8 else step
                if mask & (1 << j):
                    high = j+1
                    if low < 8 or high == 8:
                        low = min(low, j)
                        break
                    low = j
            assert (low, high) == (first, last)
            start = n*first//8
            stop = max(start, n*last//8)
            assert 0 <= start <= stop <= n
            assert all(start <= n*j//8 and stop >= n*(j+1)//8 for j in visible)
            assert bool(stop-start) == bool(mask)
    # All eight corners of an affine box fit the four opposite pairs.
    for _ in range(500):
        axes = [[rng.uniform(-2, 2) for _ in range(3)] for _ in range(3)]
        corners = [math.hypot(*(sum((-1 if k & (1 << j) else 1)*axes[j][i]
                                     for j in range(3)) for i in range(3))) for k in range(8)]
        assert math.isclose(max(corners[:4]), max(corners))
    shader = read("shaders/rayfusion_rt_shadow.comp")
    assert "tile*128u" in shader and "receiverDistance <= limit" in shader
    assert "reachesRegion(light" in read("src/Viewport/RayFusionShadowVolume.h")
    assert "tiles = 8" in read("src/Viewport/RayFusionReceiverDepth.h")
    raster = read("shaders/raster_cull.comp")
    assert "cmds[o+4u] = relative" in raster and "!stable || !valid" in raster
    assert "meshes[meshIndex].autoHalfExtent.w > 0.0" in raster
    assert "vkCmdCopyBuffer" in read("src/Viewport/RayFusionUpload.h")
    delta = read("src/Viewport/RayFusionPlacementDelta.h")
    assert "changed == dirty.size()" in delta and "staticSlots[i] != static_cast<uint8_t>(stationary)" in delta
    assert "refits < 60" in delta and "cursor != count" in delta
    assert "MODE_UPDATE_KHR" in read("src/Viewport/RayFusionShadowBuild.h")


def split_tables():
    # Mirror the prefix and overflow in one buffer across count and mode changes.
    gpu = [None] * 10000
    prefix, overflow = [], []
    for n, bounded, variant in [(4000, True, 0), (4000, True, 1), (3999, True, 1),
                                (4000, False, 1), (4000, True, 1), (4000, True, 2),
                                (4100, True, 2), (8200, False, 2), (4099, True, 2)]:
        full = list(range(n))
        if variant == 2:
            full[23] = -100
        lod = full.copy()
        lod[variant:150:2] = [-7] * len(lod[variant:150:2])
        for start, old, new in [(0, prefix, lod), (n, overflow, full if bounded else [])]:
            common = len(old) if not start or len(old) == n else 0
            common = min(common, len(new))
            limit = len(new)
            if common == limit:
                while limit and old[limit-1] == new[limit-1]:
                    limit -= 1
            if start and bounded and variant == 1 and full == overflow:
                assert limit == 0
            if start and bounded and len(old) != n:
                assert limit == n
            i = runs = 0
            while i < limit:
                if runs < 32 and i < common and old[i] == new[i]:
                    i += 1
                    continue
                end = min(limit, i + 65536//48)
                runs += 1
                if runs < 32:
                    end = i+1
                gpu[start+i:start+end] = new[i:end]
                i = end
        prefix, overflow = lod, full if bounded else []
        assert gpu[:n+len(overflow)] == lod + overflow
    host = read("src/Viewport/MaterialPreviewRtShadow.cpp")
    assert "s.uploadedOriginal, sameBase, hitBytes" in host
    assert "s.uploadedOriginal.clear()" in host
    assert "base + first * sizeof(T)" in read("src/Viewport/RayFusionUpload.h")


def placement_runs():
    from itertools import product
    # Include invisible rows between runs and changes to a previous run boundary.
    for rows in product(("a", "b", "", None), repeat=4):
        visible = [key for key in rows if key]
        for previous in product(("a", "b"), repeat=len(visible)):
            i = 0
            last = None
            for key in rows:
                if key is None:
                    continue
                if key:
                    if not (last == key and previous[i] == previous[i-1]) and previous[i] != key:
                        break
                    i += 1
                last = key
            assert (i == len(visible)) == (tuple(visible) == previous)
    # Compare the shared prefix optimization with two independent ordered scans.
    for kinds in product(("normal", "pool", "excluded"), repeat=6):
        full, environment = [], None
        for i, kind in enumerate(kinds):
            if kind == "excluded":
                continue
            if kind == "pool" and environment is None:
                environment = full.copy()
            full.append(i)
            if environment is not None and kind != "pool":
                environment.append(i)
        assert full == [i for i, kind in enumerate(kinds) if kind != "excluded"]
        assert (full if environment is None else environment) == [
            i for i, kind in enumerate(kinds) if kind == "normal"]
    volume = read("src/Viewport/RayFusionShadowVolume.h")
    assert "cached.record != words[entry] || cached.bounds != bounds" in volume
    assert volume.index("distanceSq = dx") < volume.index("if (!prepared)")
    assert "light.regionSlope[t][k]" in volume
    scene = read("src/Viewport/RayFusionSceneAS.cpp")
    assert "state->delta.scan(" in scene and "state->shadow.byRasterSlot[" in scene


def scatter_cache():
    from itertools import product

    # S = visible scatter, H = hidden, X = excluded, D = dynamic, P = pool.
    for rows in product("SHXDP", repeat=5):
        runs = {}
        for i, kind in enumerate(rows):
            if kind in "SHX":
                if not i or rows[i-1] not in "SHX":
                    first = i
                runs[first] = i+1
        full, environment, visible = [], [], []
        i = cursor = 0
        while i < len(rows):
            stop = runs.get(i, i+1)
            group = rows[i:stop]
            full.extend(j for j in range(i, stop) if rows[j] != "X")
            environment.extend(j for j in range(i, stop) if rows[j] not in "XP")
            if i not in runs:
                visible.append((i, cursor))
            cursor += sum(k in "SDP" for k in group)
            i = stop
        assert full == [j for j, k in enumerate(rows) if k != "X"]
        assert environment == [j for j, k in enumerate(rows) if k not in "XP"]
        assert visible == [(j, sum(k in "SDP" for k in rows[:j]))
                           for j, k in enumerate(rows) if k in "DP"]
        # Audio independently folds the same stationary spans around pool slots.
        chunks = [tuple(j for j in range(start, stop) if rows[j] != "X")
                  for start, stop in runs.items()]
        pending, audio = [], []
        for j, k in enumerate(rows):
            if k in "SHX":
                if k != "X":
                    pending.append(j)
            else:
                if pending:
                    audio.append(tuple(pending))
                    pending.clear()
        if pending:
            audio.append(tuple(pending))
        assert audio == [chunk for chunk in chunks if chunk]
    code = read("src/Viewport/RayFusionScatterRuns.h")
    assert "revision == now && size == rows.size()" in code
    assert "ri.scatterGroupId < 0 || ri.simPoolSlot" in code
    assert "cursor += run.visible" in read("src/Viewport/RayFusionPlacementDelta.h")
    assert "RayFusionScatter::invalidate()" in read("src/Backend/VulkanBackend.cpp")
    assert "RayFusionScatter::changed(ri)" in read("src/Backend/VulkanBackend_Raster.cpp")
    assert read("src/Backend/VulkanViewportBackend.cpp").count("RayFusionScatter::changed(ri)") >= 2
    assert "windTables.fetch_add" in read("src/Backend/VulkanBackend_FoliageWind.cpp")


def shadow_cells():
    from random import Random
    rng = Random(3652)
    cells = {}
    for slot in range(35698):
        x, z = (rng.uniform(-320, 320) for _ in range(2))
        y = rng.uniform(-4, 4)
        e = tuple(rng.uniform(0.1, 6) for _ in range(3))
        cells.setdefault((math.floor(x/16), math.floor(z/16)), []).append((slot, (x,y,z), e))

    # Segment to a local light and an oblique sun behind the camera.
    lights = [(0, 5, -24), (80000, 0, -60000)]
    def possible(c, e):
        for light in lights:
            t = min(1, max(0, sum(x*y for x,y in zip(c, light)) / sum(x*x for x in light)))
            if math.dist(c, [v*t for v in light]) <= 84.5 + math.hypot(*e):
                return True
        return False

    reference, selected = set(), set()
    tested = 0
    for items in cells.values():
        lo = [min(c[k]-e[k] for _,c,e in items) for k in range(3)]
        hi = [max(c[k]+e[k] for _,c,e in items) for k in range(3)]
        center = [(a+b)/2 for a,b in zip(lo,hi)]
        extent = [(b-a)/2+2e-6*(1+abs(a)+abs(b)) for a,b in zip(lo,hi)]
        active = possible(center, extent)
        for slot,c,e in items:
            if possible(c,e):
                reference.add(slot)
            if active:
                tested += 1
                if possible(c,e):
                    selected.add(slot)
    assert selected == reference and 0 < tested < 35698
    print(f"Synthetic cells: {len(cells)}, individual tests {tested}/35698, "
          f"selected {len(selected)}, no lost candidates")
    cell = read("src/Viewport/RayFusionShadowCells.h")
    assert "hierarchy != tables" in cell and "wind != active" in cell
    host = read("src/Viewport/RayFusionShadowInstances.h")
    assert "byRasterSlot[item.slot]" in host and "changes[i].source = item.source" in host
    assert "group.first != mesh.firstInstance" in host and "!mesh.hasSkinning" in host


def shadow_filter():
    def filtered(center, pairs, depth=0.98):
        total = weight = opposed = aligned = 0
        for i, (a,b,za,zb) in enumerate(pairs):
            step = max(abs(za-depth), abs(zb-depth))
            if not (0 <= za < 1 and 0 <= zb < 1 and step <= max(8e-7, .05*(1-depth))
                    and abs((za-depth)+(zb-depth)) <= 4e-7+.04*step):
                continue
            w = 1 if i < 2 else .5
            total += w*(a+b)
            weight += 2*w
            opposed += a == b != center
            aligned += a == b == center
        if opposed == 4:
            return 1 - center
        amount = .9 if opposed >= 3 and not aligned else .45
        return center + amount*(total/weight-center) if weight else center

    lit = (1,1,.98,.98)
    dark = (0,0,.98,.98)
    assert filtered(0,[dark]*4) == 0 and filtered(1,[lit]*4) == 1
    assert filtered(0,[lit]*4) == 1 and filtered(1,[dark]*4) == 0
    assert filtered(0,[lit]*3+[(1,1,.98,1)]) == .9
    for direction in range(4):
        pairs = [lit]*4
        pairs[direction] = dark
        assert filtered(0,pairs) < .5
        pairs[direction] = (0,1,.98,.98)
        assert filtered(0,pairs) < 1
    assert filtered(0,[dark,lit,lit,lit]) < .5  # thin continuous branch
    assert filtered(0,[(1,1,.9798,.9802)]*4) >= .89  # sloped receiver
    for z in (.9801, .8, 1, math.nan):
        assert filtered(0,[(1,1,.98,z)]*4) == 0
    backend = read("src/Backend/VulkanViewportBackend.cpp")
    host = read("src/Viewport/MaterialPreviewRtShadow.cpp")
    assert backend.index("prefetchRtShadowTables();") < backend.index(
        "beginFrame(&frameRingSlotWaitMs)") < backend.index("prepareRtShadowFrame(")
    cpu = host.split("::collectRtShadowTables() {", 1)[1].split("::prefetchRtShadowTables()", 1)[0]
    assert "getRayFusionHitInstances" in cpu and "rtShadowHashMix" in cpu
    assert "depthHistory" not in cpu and "vkCmd" not in cpu and "drainInteractive" not in cpu
    assert "if (!s.cpuTablesReady && !collectRtShadowTables())" in host
    shader = read("shaders/material_preview_rt_shadow.glsl")
    assert "rtReceiverVisibility(pixel, 1u << light" in shader
    assert "if (opposed == 4) return 1.0 - center;" in shader
    assert "opposed >= 3 && aligned == 0" in shader
    assert "size - 1" in shader and "stepZ <= maxStep" in shader


def recurrent_roster():
    # Pool rows can move the customIndex of every scatter object behind them.
    # Alternate A/B, then change the identity at equal counts and invalidate.
    active, alternate = None, None
    hits = 0
    for frame, (mask, revision) in enumerate(((1,1), (0,1), (1,1), (0,1), (2,1),
                                               (0,1), (2,2), (0,2), (2,2))):
        rows = [(0, "pool", mask, frame*2), (1, "tree", 1, revision),
                (2, "tree", 1, revision), (3, "actor", 1, -frame)]
        expected = [row for row in rows if row[2]]
        identity = (revision, tuple(r[:3] for r in expected))
        if active and active[0][0] != revision:
            active = alternate = None
        if alternate and alternate[0] == identity:
            hits += 1
            actual = [(slot, mesh, bits, rows[slot][3] if mesh != "tree" else transform)
                      for slot, mesh, bits, transform in alternate[1]]
            assert actual == expected
        alternate, active = active, (identity, expected)
    assert hits == 4
    roster = read("src/Viewport/RayFusionPlacementRoster.h")
    assert "delta.rosterChanged()" in roster and "state.instancesSkipped" in roster
    assert "index != cursor" in roster and "active[cursor++].transform = ri.transform" in roster
    assert "skin.swap(state.skinnedSlotInstances)" in roster
    scene = read("src/Viewport/RayFusionSceneAS.cpp")
    assert "state->alternate = {};" in scene and "state->alternate.rotate(" in scene
    assert "collectEnvironmentKeys(m_rasterInstances" in scene


def receiver_pixels():
    # Independent perspective camera, looking down +Z. A cone swept from
    # the emitter through any point of the caster has to stay inside the
    # projected endpoint discs. Test points on rays, not just endpoints.
    from random import Random
    rng = Random(807)
    focal = 1000
    def project(p):
        return tuple(focal*v/p[2] for v in p[:2])

    def bound(center, radius, light, local=False, source_radius=0, limit=400):
        reach = math.hypot(*center) + radius + limit
        if center[2] <= radius or limit <= 0:
            return math.inf
        if local:
            delta = tuple(c-s for c,s in zip(center,light))
            separation = math.hypot(*delta)-radius-source_radius
            if separation <= 0:
                return math.inf
            t = reach/separation
            end_radius = radius+t*(radius+source_radius)
        else:
            delta = tuple(-s for s in light)
            t, end_radius = reach, radius
        end = tuple(c+t*d for c,d in zip(center,delta))
        def disc(p,r):
            if p[2] <= r:
                return math.inf
            return math.hypot(*((abs(focal*v-base*p[2])+r*(focal+abs(base)))/(p[2]-r)
                                for base,v in zip(project(center),p)))
        return 2*max(disc(center,radius),disc(end,end_radius))

    center = (0,0,200)
    sun = (0,0,-1)
    assert bound(center,.01,sun) < .5
    assert bound(center,.1,sun) > .5
    assert bound(center,.01,sun,limit=0) == math.inf
    assert bound((0,0,1),.01,sun) > .5
    assert bound(center,.01,center,True) == math.inf
    assert bound(center,.01,(0,0,0),True,4) > .5
    assert max(bound(center,.01,l) for l in (sun,(1,0,0))) > .5
    assert bound(center,.01,(0,0,1)) == math.inf
    for local in (True,False):
        for _ in range(4000):
            c = (rng.uniform(-10,10),rng.uniform(-5,5),rng.uniform(10,350))
            r = rng.uniform(.0001,.03)
            light = (0,0,0) if local else sun
            s = rng.uniform(0,.01) if local else 0
            error = bound(c,r,light,local,s)
            def ball(radius):
                v = [rng.uniform(-1,1) for _ in range(3)]
                return [radius*x/math.hypot(*v) for x in v]
            caster = [a+b for a,b in zip(c,ball(r))]
            direction = [x-y for x,y in zip(caster,ball(s))] if local else (0,0,1)
            t = rng.uniform(0,400)/math.hypot(*direction)
            point = [x+t*d for x,d in zip(caster,direction)]
            if math.hypot(*point) <= 400:
                assert 2*math.dist(project(c),project(point)) <= error+1e-9


def selection_and_shading():
    query = read("src/Viewport/RayFusionShadowVolume.h")
    for key in ("width", "height", "mask", "view", "limits", "matrix", "lights", "emitterRadii"):
        assert f"{key} == rhs.{key}" in query
    cells = read("src/Viewport/RayFusionShadowCells.h")
    assert query.count("p.w - light.emitterRadius") == 2
    assert "light.missesHull(tile.radius" in query and "light.missesHull(receiverRadius" in query
    assert "extent.length() + emitterRadius" in query
    rt = read("src/Viewport/MaterialPreviewRtShadow.cpp")
    assert "(u + v).length(), (u - v).length()" in rt and "limits, emitterRadii" in rt
    geometry = read("src/Viewport/RayFusionShadowGeometry.h")
    assert 'std::getenv("RT_SHADOW_LOD_AB")' in geometry
    assert 'std::strcmp(value, "1") == 0' in geometry
    assert 'std::strcmp(value, "0") == 0' in geometry
    assert "shadowLodReference() || owner.hasSkinning" in geometry
    assert "owner.materialUsage.ids(owner.cpuMatIds).size() != 1" in geometry
    assert "MATERIAL_FLAGS_PREVIEW_CUTOUT" in geometry and "mat.opacity_tex" in geometry
    assert "canReduce == eligible" in cells and "volume.subpixelShadow" in cells
    assert "shadowLodExperiment() && diameter" in cells
    assert "item.source == UINT32_MAX" in cells
    assert "double separation" in query and "0.249 * nearW*nearW" in query
    assert "for (unsigned i = 0; i < count; ++i)" in query.split("bool subpixelShadow")[1]
    instances = read("src/Viewport/RayFusionShadowInstances.h")
    assert "placements[item.slot].shadowWind" in instances
    assert instances.index("scene.pending.insert_or_assign") < instances.index("changes[i].address = address")
    assert "cached->second.key == ShadowGeometry::identity(*lod)" in instances
    assert "lod.shadowLodGeneration" in geometry and "identity(*lod) != request.mapped()" in geometry
    assert geometry.index("device.finishPendingBlasCompactions()") < geometry.index("device.m_blasList.pop_back()")
    assert "built.buffer.size > budget - bytes" in geometry
    assert "device.destroyOwnedBLASRange(index, 1)" in geometry
    scene = read("src/Viewport/RayFusionSceneAS.cpp")
    assert "state->shadow.service" in scene and "shadowLod(" not in scene
    assert "state->asBytes + state->shadow.bytes" in scene
    assert scene.count("state->shadow.clear(*m_device)") == 1
    assert scene.count("state->shadow.service(") == 2
    assert "group.lodGeneration != generationId" in instances
    assert "uploaded.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT" in scene
    assert "previousFocal != focal" in cells and "selected == version" in cells
    assert "distance > 12.f + diameter * 0.5f" in cells
    assert "diameter * focal < 96.f * (distance - diameter * 0.5f)" in cells
    for count in range(33):
        for mask in (0, 1, 0x80000000, 0x12345678, 0xffffffff):
            remaining = mask & ((1 << count)-1)
            order = []
            while remaining:
                order.append((remaining & -remaining).bit_length()-1)
                remaining &= remaining-1
            assert order == [i for i in range(count) if mask & (1 << i)]
    for bit in (1, 128, 1 << 31):
        for pattern in range(256):
            masks = [(0x55aa55aa & ~bit) | (bit if pattern & (1 << k) else 0)
                     for k in range(8)]
            union, common = 0, 0xffffffff
            for m in masks:
                union |= m
                common &= m
            assert bool(union & bit) == (pattern != 0)
            assert bool(common & bit) == (pattern == 255)
    shader = read("shaders/material_preview_frag.frag")
    assert "clusterMask & lightBits" in shader and "lightLoopCount == 32" in shader
    assert shader.index("relevanceBits |=") < shader.index("if (visibility == 0.0) continue")
    comp = read("shaders/rayfusion_rt_shadow.comp")
    assert comp.index("if(opacity==0.0)") < comp.index("rayQueryGetIntersectionBarycentricsEXT")


def handoff():
    import rt_render_presentation_tiers_ipc as tiers

    class Player:
        def __init__(self, broken):
            self.tier = "fast_raster"
            self.shadow = False
            self.full_frames = 0
            self.broken = broken

        def call(self, name, **args):
            ready = self.tier == "hybrid_rayfusion_rt" and not (self.broken and self.full_frames)
            if name == "project.path":
                return "RoadValley.rtp"
            if name == "viewport.set_presentation_tier":
                self.tier = args["tier"]
                return {}
            if name == "viewport.set_rt_shadow":
                self.shadow = args["enabled"]
                return {}
            if name == "viewport.rt_shadow":
                return dict(enabled=self.shadow, ready=ready, rays=int(ready and self.shadow))
            if name == "rayfusion.scene_as":
                return dict(ready=ready, yielded=False, inactive_reason="owned" if not ready else "")
            assert name == "viewport.get_presentation_status"
            direct = self.tier == "full_vulkan_rt"
            self.full_frames += int(direct)
            return dict(requested_tier=self.tier, active_tier=self.tier, hardware_rt=True,
                        ray_query=True, fallback_reason="", rayfusion_scene_as=ready,
                        direct_rt_frames=self.full_frames, direct_rt_presenting=direct)

    with patch.object(tiers.time, "sleep", return_value=None), patch("builtins.print"):
        for broken in (False, True):
            client = Player(broken)
            try:
                tiers.verify_player_handoff(client, timeout=0)
            except AssertionError as error:
                assert broken and "owned" in str(error), error
            else:
                assert not broken
            assert client.tier == "fast_raster" and not client.shadow
    adapter = read("src/Backend/VulkanRealtimeDenoiserAdapter.cpp")
    restore = adapter.split("void VulkanBackendAdapter::reclaimRayFusionSceneAS()", 1)[1]
    assert "defined(RT_PLAYER) && defined(_WIN32)" in restore
    assert restore.index("waitIdle()") < restore.index("releaseTlas") < restore.index(
        "releaseBlas") < restore.index("m_rayFusionSceneASYielded = false")
    release = read("src/Backend/FullRtGeometryRelease.h")
    assert "!blas.externalGeometry" in release and "m_pendingCompactions.clear()" in release
    assert "bumpTlasObjectGeneration()" in release and "purgeUploadedTexture" not in release


def refresh():
    # A grow/shrink cycle requires one capacity increase. Active count always
    # follows the scene, including removal and reappearance of the last slot.
    capacity = drains = 0
    previous = []
    for count in (36224, 36225, 36224, 36225, 36001, 36225):
        next_records = list(range(count))
        next_records[42] = -count
        if count > capacity:
            capacity = count
            drains += 1
            storage = next_records.copy()
        else:
            for i, value in enumerate(next_records):
                if i >= len(previous) or previous[i] != value:
                    storage[i] = value
        assert storage[:count] == next_records
        previous = next_records
    assert drains == 2
    scene = read("src/Viewport/RayFusionSceneAS.cpp")
    assert "wanted <= state->recordedCapacity" in scene
    assert "inputs.resize(written)" in scene
    upload = read("src/Viewport/RayFusionUpload.h")
    assert "65536 / sizeof(T)" in upload and "i < common" in upload
    assert "RayFusionUpload::changed" in read("src/Backend/VulkanBackend.cpp")


def contracts():
    shader = read("shaders/rayfusion_shadow_instances.comp")
    host = read("src/Viewport/RayFusionShadowInstances.h")
    scene = read("src/Viewport/RayFusionSceneAS.cpp")
    assert "RT_HWIND_STATE_VEC4 = 6u" in read("shaders/foliage_wind.glsl")
    assert "state[plant * 6u].xy" in shader and "inst.tail.zw = edit.zw" in shader
    assert "inst.x.xyz - mt[0]" in shader and "row * c - cross(axis, row)" in shader
    assert "rest[edit.y == 0u ? i : edit.y - 1u]" in shader
    assert "changes.resize(written)" in host and "originalPlusOne = i + 1" in host
    assert "ShadowBuild::record(d, cmd, count" in host
    assert "sizeof(Edit) == 16" in host and "mesh.firstInstance + j" in host
    assert "hierarchy[offset] < hierarchy[0]" in host
    assert "hit.indices = lod->indexBuffer.deviceAddress" in host
    assert "lod.scatterLodLevel != 1" in read("src/Viewport/RayFusionShadowGeometry.h")
    assert "ShadowBuild::refreshBounds" in scene and "!state->placementPending" in scene
    assert "kRecordedTlasMaxInstances = 65536" in read("src/Backend/VulkanBackend.cpp")
    for field in ("shadow_source_instances", "shadow_selected_instances",
                  "shadow_excluded_instances", "shadow_fallback_instances", "shadow_receiver_radius",
                  "shadow_receiver_regions",
                  "shadow_receiver_samples",
                  "shadow_overflow_samples",
                  "tlas_patched_instances",
                  "tlas_reused_instances",
                  "scatter_band_triangles_skipped",
                  "scatter_bands_skipped",
                  "scatter_lod1_instances",
                  "scatter_lod2_instances",
                  "tlas_recorded_refreshes", "tlas_sync_rebuilds", "shadow_wind_instances",
                  "shadow_lod1_instances", "shadow_private_bytes", "shadow_triangles_saved"):
        for api in ("RtApi", "RtIpc", "RtPython"):
            assert field in read(f"src/Api/{api}RayFusion.cpp")


def phase8():
    fields = (
        "shadow_group_width",
        "shadow_extra_instances",
        "shadow_grouped_instances",
        "shadow_group_box_pairs",
        "shadow_group_box_overlaps",
        "shadow_blas_bytes",
        "shadow_blas_builds",
        "shadow_blas_failures",
        "shadow_group_publications",
        "shadow_group_pending",
        "shadow_transfer_mode",
        "shadow_plan_reserved_bytes",
    )
    for api in ("RtApi", "RtIpc", "RtPython"):
        binding = read(f"src/Api/{api}RayFusion.cpp")
        assert all(field in binding for field in fields)
    preview = read("src/Viewport/MaterialPreviewRtShadow.cpp")
    assert "shadowLodReference() || !m_rasterPickHasViewProj" in preview
    assert "!shadowLodReference() && m_rasterPickHasViewProj" in preview
    snapshot = dict.fromkeys(fields, 0)
    snapshot.update(shadow_source_instances=10, shadow_selected_instances=12,
                    shadow_excluded_instances=1, shadow_extra_instances=3,
                    shadow_grouped_instances=1, shadow_group_box_pairs=6,
                    shadow_group_box_overlaps=2, shadow_group_width=32,
                    shadow_blas_bytes=64 << 20, shadow_plan_reserved_bytes=32 << 20)
    check = bench.shadow_acceptance
    assert check(snapshot, snapshot)["state"] == "stable"
    assert check(snapshot, snapshot)["box_overlap_fraction"] == 1 / 3
    assert check(snapshot, {})["state"] == "missing_counters"
    for name, value, expected in (
            ("shadow_selected_instances", 9, "invalid"),
            ("shadow_group_pending", 1, "incomplete"),
            ("shadow_blas_builds", 1, "building"),
            ("shadow_blas_failures", 1, "invalid"),
            ("shadow_group_box_overlaps", 7, "invalid"),
            ("shadow_blas_bytes", (64 << 20) + 1, "invalid"),
            ("shadow_plan_reserved_bytes", (32 << 20) + 1, "invalid")):
        assert check(snapshot, {**snapshot, name: value})["state"] == expected
    empty = dict(snapshot, shadow_extra_instances=0, shadow_selected_instances=9,
                 shadow_grouped_instances=0, shadow_group_box_pairs=0, shadow_group_box_overlaps=0)
    assert check(empty, empty)["state"] == "no_groups_exercised"
    events = []

    def call(name, **kwargs):
        events.append((name, kwargs))
        if name == "player.display":
            return {"frame": {"presented_fps": 85.0}}
        return dict(bands=True, diagnostics=False, gpu_timing=False, ready=True, enabled=True)

    with patch.object(bench.time, "sleep"), patch.object(
            bench.time, "monotonic", side_effect=[0, 0, 10, 20, 20]):
        result = bench.presentation_window(call, 0.25, 1)
    assert result["count"] == 2 and result["fps_mean"] == 85 and result["seconds"] == 20
    assert events[2] == ("rayfusion.set_raster_controls",
                         dict(gpu_timing=False, diagnostics=False, bands=True))
    assert all(name not in ("viewport.frame_timings", "perf.list") for name, _ in events)
    print("PASS phase 8 expansion, bounds, budgets, reference and stable-window checks")


def restore():
    for fail in (False, True):
        enabled = False
        counter = 0

        def call(name, **kwargs):
            nonlocal enabled, counter
            if name == "viewport.set_rt_shadow":
                enabled = kwargs["enabled"]
            if name == "rayfusion.raster_controls":
                return dict(gpu_timing=False, diagnostics=False, bands=False)
            if name == "rayfusion.set_raster_controls":
                return kwargs
            if name == "perf.list":
                return [{"name": "rayfusion.tlas.dynamic_patch", "count": counter,
                         "total_ms": counter * 0.125}]
            if name == "rayfusion.scene_as":
                counter += 1
                return {"shadow_wind_instances": int(enabled), "tlas_recorded_refreshes": counter,
                        "shadow_source_instances": 10, "shadow_selected_instances": 9-counter,
                        "shadow_excluded_instances": 1+counter, "shadow_fallback_instances": 1}
            return {"active_tier": "hybrid_rayfusion_rt", "enabled": enabled,
                    "gpu_wind": True, "plants": 1, "active": True, "ready": enabled}

        with TemporaryDirectory() as folder, patch.object(bench, "measure") as measure:
            measure.side_effect = [{}, {}]
            if fail:
                measure.side_effect = TimeoutError
            try:
                report = bench.run(call, Path(folder) / "report.json", 1, 1, 0)
                assert not fail
                selection = report["samples"][0]["shadow_selection"]
                assert selection["delta"]["shadow_selected_instances"] == -1
                assert selection["after"]["shadow_excluded_instances"] == 3
                assert report["samples"][0]["wind_path_active"]
                scopes = report["samples"][0]["cpu_scope_delta"]
                assert scopes["rayfusion.tlas.dynamic_patch"]["mean_ms"] == 0.125
                assert report["samples"][0]["as_delta"]["tlas_recorded_refreshes"] == 1
            except TimeoutError:
                assert fail
            assert not enabled


if __name__ == "__main__":
    phase8()
    shadow_publication()
    shadow_groups()
    pivot()
    volumes()
    receiver_depth()
    local_hulls()
    regional_and_bands()
    split_tables()
    placement_runs()
    scatter_cache()
    shadow_cells()
    shadow_filter()
    recurrent_roster()
    receiver_pixels()
    selection_and_shading()
    handoff()
    refresh()
    contracts()
    restore()
    print("PASS simulated handoff, roster, light masks, scatter runs, shadow cells, receiver filter, split tables, depth, Hi-Z, capacity, light sweeps, receiver pixels, pivot, instance layout, shadow cache wiring, A/B restoration (offline)")
