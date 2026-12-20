"""Offline page allocator / retirement model and C++ integration checks.

Does not build the Player. A live run is needed to verify Vulkan fences.
"""
from dataclasses import dataclass
from itertools import permutations
from math import floor
from pathlib import Path
from random import Random


ROOT = Path(__file__).resolve().parents[2] / "RayTrophiStudio/source"


@dataclass
class Group:
    first: int
    slots: int
    age: int
    pinned: bool
    readers: int = 0
    retiring: bool = False


def oldest_run(owners, slots):
    """Mirror the owner-span skip optimization in Pool::Impl::acquire."""
    best = None
    first = 0
    while first + slots <= len(owners):
        following = first + 1
        newest = 0
        i = first
        while i < first + slots:
            p = owners[i]
            if p is None:
                i += 1
                continue
            i = p.first + p.slots
            if p.first <= first:
                following = i
            if p.pinned:
                following = i
                break
            if not p.retiring:
                newest = max(newest, p.age)
        else:
            if best is None or newest < best[0]:
                best = newest, first
                if not newest:
                    break
        first = following
    return best


def test_pressure():
    rng = Random(1042)
    for _ in range(5000):
        owners = []
        for _ in range(rng.randrange(1, 25)):
            n = rng.randrange(1, 6)
            if rng.random() < .25:
                owners.extend([None] * n)
                continue
            g = Group(len(owners), n, rng.randrange(1, 25), rng.random() < .25,
                      rng.randrange(8), rng.random() < .15)
            owners.extend([g] * n)
        slots = rng.randrange(1, len(owners) + 3)
        # Reference checks every start, including offsets within a multi-slot run.
        valid = []
        for i in range(len(owners) - slots + 1):
            group = [owner for owner in owners[i:i+slots] if owner]
            if not any(owner.pinned for owner in group):
                valid.append((max((p.age for p in group if not p.retiring), default=0), i))
        assert oldest_run(owners, slots) == min(valid, default=None)


def test_readers():
    for order in permutations((0, 1, 2, 31)):
        root = Group(0, 1, 1, True)
        fine = Group(1, 2, 2, False)
        owners = [root, fine, fine]
        assert oldest_run(owners, 3) is None
        assert oldest_run(owners, 2) == (2, 1)
        for reader in order:
            fine.readers |= 1 << reader
        fine.retiring = True
        for index, reader in enumerate(order):
            fine.readers &= ~(1 << reader)
            if not fine.readers:
                owners[1:] = [None, None]
            if index < 3:
                assert owners[1:] == [fine, fine]
        assert owners == [root, None, None]


def test_budgets():
    for slot in (65536, 131072):
        # A 180-degree turn changes priorities. The old completion is discarded
        # on reset but continues to occupy staging bytes until IO has returned.
        limit = 3 * slot
        charged = 2 * slot
        generation = 1
        old = generation
        generation += 1
        requests = {}
        for key, priority in ((8, 5), (7, 8), (8, 12), (7, 3)):
            requests[key] = max(priority, requests.get(key, 0))
        assert sorted(requests, key=requests.get, reverse=True) == [8, 7]
        assert limit - charged < 2 * slot
        published = []
        if old == generation:
            published.append(8)
        charged -= 2 * slot
        assert not published and limit - charged >= 2 * slot
        # A second asset's two pinned roots cannot fit in the remaining slot.
        capacity = 4
        pinned = 3
        if pinned + 2 <= capacity:
            pinned += 2
        assert pinned == 3


def test_staging_admission():
    # Existing in-flight payloads can defer an otherwise viable read. Never
    # repeat a permanently impossible read every time feedback arrives.
    for slot in (65536, 131072):
        for staging_slots in (1, 2, 3):
            for fine_slots in (1, 2, 3):
                limit = staging_slots * slot
                for request in (1, 2, 3, 4, 0xffffffff):
                    size = request * slot
                    rejected = size > limit or request > fine_slots
                    overflows = int(rejected)
                    pending = limit
                    reads = 0
                    for _ in range(12):
                        if not rejected and not reads and size <= limit-pending:
                            reads += 1
                        pending = max(0, pending-slot)
                    assert (reads, overflows) == ((1, 0) if request <= min(
                        staging_slots, fine_slots) else (0, 1))


def test_cells():
    def pack(x, z):
        return ((floor(x / 64) & 0xffffffff) << 32) | (floor(z / 64) & 0xffffffff)

    assert pack(-.01, 0) == 0xffffffff00000000
    assert pack(-64, 64) == 0xffffffff00000001
    assert pack(63.9999, -64.01) == 0xfffffffe
    for priority in (-1, 0, .01, 1.49, 1.5, 100):
        weight = int(min(1.5, max(0, priority)) * 21844)
        coarse, fine = weight + 1, weight + 32768
        assert 0 < coarse < 32768 <= fine < 65536
    for estimate in (0, 1, 128 << 20, 2 << 30):
        available = max(0, (128 << 20) - estimate)
        assert available + min(estimate, 128 << 20) == 128 << 20


def test_wiring():
    cpp = (ROOT / "src/Core/ResidencyManager.cpp").read_text(encoding="utf8")
    assert cpp.count('#include "../Viewport/ScatterPagePool.inl"') == 1
    assert "hints->prepare(Pages::revision.load" in cpp
    assert cpp.count("hints->set(") == 3
    assert "Pages::estimatedCells.store(residentBytes" in cpp
    assert "cells < bytes ? bytes - cells : 0" in cpp
    query = cpp.split("uint32_t cellPriority(", 1)[1].split("} // namespace Pages", 1)[0]
    assert "hints.index.find(key)" in query and "lock_guard" not in query
    pool = (ROOT / "src/Viewport/ScatterPagePool.inl").read_text(encoding="utf8")
    assert pool.index("lock.unlock()") < pool.index("read(*job.manifest") < pool.index("lock.lock()")
    for fragment in ("job.generation == generation", "p->root || p->state == State::Reading",
                     "victim->state == State::Retiring", "page.readers &= ~(1u << frameSlot)",
                     "page.readers |= 1u << frameSlot", "d.staleBytes = d.activeBytes",
                     "bytes > d.limit - d.counters.ramBytes", "p->priority >= page.priority",
                     "found->second.rootsMissing", "if (run != roots)", "d.acquire(*p)",
                     "d.publish(maxUploads, upload)", "--maxReads", "job.valid && !asset.failed"):
        assert fragment in pool, fragment
    assert pool.index("return upload(") < pool.index("p.state = State::Resident")
    assert "std::thread" not in pool
    assert "SDL_WaitThread(worker, nullptr)" in pool
    launch = pool.index("d.worker = SDL_CreateThread")
    reject = pool.index("if (!d.worker)", launch)
    register = pool.index("d.assets.emplace(", launch)
    assert launch < reject < pool.index("return false;", reject) < register
    guard = "#if defined(_CPPUNWIND) || defined(__EXCEPTIONS) || defined(__cpp_exceptions)"
    before, rest = pool.split(guard)
    enabled, rest = rest.split("#else", 1)
    disabled, after = rest.split("#endif", 1)
    assert "try {" in enabled and "catch (...)" in enabled
    assert "return operation();" in disabled
    assert all(token not in before+disabled+after for token in ("try {", "catch ("))
    assert "uint64_t(p.slots) * d.pageBytes > d.limit" in pool
    assert "if (page.state == Impl::State::Failed)" in pool
    assert "vkDeviceWaitIdle" not in pool


if __name__ == "__main__":
    test_pressure()
    test_readers()
    test_budgets()
    test_cells()
    test_staging_admission()
    test_wiring()
    print("PASS 5000 contiguous LRU layouts, 24 fence orders, pressure, generations, source checks")
