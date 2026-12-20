"""Offline v3 wire-format oracle. Pass .rtmlt paths to audit real Player files."""
import math
from pathlib import Path
import struct
import sys


def check(condition):
    if not condition:
        raise ValueError("invalid scatter v3")


def checksum(words):
    h = 2166136261
    for word in words:
        h = ((h ^ word)*16777619) & 0xffffffff
    return h


def bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def audit(raw):
    check(len(raw) >= 40 and len(raw) % 4 == 0)
    words = memoryview(raw).cast("I")
    magic, version, _, _, page, material, n, g, flags, digest = words[:10]
    check(magic == 0x4c4d5452 and version == 3 and page in (65536, 131072))
    check(material < 2**31 and not flags and 0 < g <= n <= 65535)
    cursor = ((10 + 15*n)*4 + page-1)//page * page
    check(cursor+g*page <= len(raw) <= 512*1024**2)
    meta = list(words[:10+10*n+5*g])
    meta[9] = 0
    check(checksum(meta) == digest)
    nodes = list(struct.iter_unpack("<5f3I", raw[40:40+32*n]))
    seen = [0]*g
    stack = []
    roots = set()
    for i, node in enumerate(nodes):
        while stack and stack[-1][6] == i:
            stack.pop()
        check(i < node[6] <= n and 0 < node[5] <= 250000)
        check(all(map(math.isfinite, node[:5])) and min(node[3:5]) >= 0)
        check(len(stack) < 6)
        if stack:
            parent = stack[-1]
            check(node[6] <= parent[6] and node[4] < parent[4])
            check(math.dist(node[:3], parent[:3])+node[3] <= parent[3])
        else:
            roots.add(i)
        if node[6] > i+1:
            stack.append(node)
    offset = 0
    for leaf in (True, False):
        for i, node in enumerate(nodes):
            if (node[6] == i+1) == leaf:
                check(node[7] == offset)
                offset += 3*node[5]
        check(offset <= (750000 if leaf else 4500000))
    for i, node in enumerate(nodes):
        k = 10+8*n+2*i
        group, first = meta[k:k+2]
        check(group < g and first == seen[group])
        check(meta[10+10*n+5*group+1] == int(i in roots))
        seen[group] += node[5]*3
    for j in range(g):
        k = 10+10*n+5*j
        slots, _, verts, indices, crc = meta[k:k+5]
        size = slots*page
        check(0 < size <= 16*1024**2 and cursor+size <= len(raw))
        cap = size//64
        check(0 < verts <= cap and 0 < indices == seen[j] <= cap*7)
        data = words[cursor//4:(cursor+size)//4]
        check(checksum(data) == crc)
        check(all(m == material for m in data[6*cap:6*cap+verts]))
        check(max(data[9*cap:9*cap+indices]) < verts)
        floats = data.cast("B").cast("f")
        for at, width in ((0,3), (3*cap,3), (7*cap,2)):
            check(all(map(math.isfinite,floats[at:at+width*verts])))
        cursor += size
    check(cursor == len(raw))
    return n, g, len(raw)


def fixture(page, bad=""):
    # One parent and two children, one root slot and a two-slot detail group.
    meta = [0x4c4d5452, 3, 111, 222, page, 7, 3, 2, 0, 0]
    meta += [0,0,0,bits(2),bits(.1),1,3,6]
    meta += [0,0,0,bits(1),0,1,2,0]
    meta += [0,0,0,bits(1),0,1,3,3]
    meta += [0,0,1,0,1,3]
    if bad == "crossing":
        meta[16] = 4
    if bad == "offset":
        meta[39] = 0
    if bad == "sphere":
        meta[18] = bits(42)
    raw = bytearray(page)
    for slots in (1,2):
        data = bytearray(page*slots)
        plane = memoryview(data).cast("I")
        cap = len(data)//64
        for i in range(3):
            plane[6*cap+i] = 7
        for i in range(slots*3):
            plane[9*cap+i] = i%3
        if bad == "index":
            plane[9*cap] = 3
        if bad == "nan":
            plane[3*cap] = bits(float("nan"))
        meta.extend([slots, int(slots == 1 and bad != "root"),3,slots*3,checksum(plane)])
        raw.extend(data)
    meta[9] = checksum(meta)
    struct.pack_into("<50I", raw, 0, *meta)
    return raw


def self_test():
    assert sys.byteorder == "little"
    for page in (65536,131072):
        good = fixture(page)
        assert audit(good) == (3,2,4*page)
        altered = good.copy()
        altered[-1] ^= 1
        for raw in [good[:-4], good+bytes(page), altered, good[:20]] + [
                fixture(page,k) for k in ("crossing","offset","sphere","index","nan","root")]:
            try:
                audit(raw)
            except ValueError:
                continue
            raise AssertionError("corrupt package accepted")
    print("PASS v3 metadata, roots, 64/128 KiB, multi-slot, coverage and corruption fixtures")


if __name__ == "__main__":
    self_test()
    for arg in sys.argv[1:]:
        print(arg, audit(Path(arg).read_bytes()))
