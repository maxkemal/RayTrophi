"""Scatter contact math and runtime smoke test. --player requires an isolated RoadValley Player."""
import argparse
import copy
import math
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[2] / "RayTrophiStudio/source/src"


def offline():
    from itertools import product
    rng = random.Random(730)
    # Radial support under non-uniform scale and arbitrary orientation.
    for _ in range(3000):
        x,z = [[rng.uniform(-3,3) for _ in range(3)] for _ in range(2)]
        a,b,d = sum(t*t for t in x), sum(i*j for i,j in zip(x,z)), sum(t*t for t in z)
        r = math.sqrt((a+d+math.hypot(a-d,2*b))/2)
        for angle in range(0,360,15):
            u,v = math.cos(math.radians(angle)), math.sin(math.radians(angle))
            assert math.hypot(*(u*i+v*j for i,j in zip(x,z))) <= r+1e-10
    # Every true capsule overlap must share at least one 4 m cell.
    for _ in range(10000):
        base = [rng.uniform(-200,200) for _ in range(2)]
        tip = [v+rng.uniform(-6,6) for v in base]
        point = [rng.uniform(min(a,b),max(a,b)) for a,b in zip(base,tip)]
        pad = rng.uniform(.05,2)
        for a,b,v in zip(base,tip,point):
            cell = math.floor((v+rng.uniform(-pad,pad))/4)
            assert math.floor((min(a,b)-pad)/4) <= cell <= math.floor((max(a,b)+pad)/4)
    # Check each closed edge twice in opposite directions, including mirrors.
    for sx,sy,sz in product((-1,1),repeat=3):
        edges=set()
        def face(a,b,c):
            if sx*sy*sz < 0:
                b,c=c,b
            for pair in ((a,b),(b,c),(c,a)):
                assert pair not in edges
                edges.add(pair)
        for i in range(12):
            a,b=2*i,2*((i+1)%12)
            face(a,a+1,b)
            face(b,a+1,b+1)
            if 0<i<11:
                face(0,a,b)
                face(1,b+1,a+1)
        assert len(edges)==132 and all((b,a) in edges for a,b in edges)
    contacts=(ROOT/"Core/ScatterContact.inl").read_text(encoding="utf8")
    assert "instance.toMatrix()" in contacts and "JoltMotionType::Static" in contacts
    assert not any(s in contacts for s in ("RasterGpuCull","ScatterLod","scatterCut","wind_settings"))
    builder=(ROOT/"Viewport/ScatterLodBuilder.cpp").read_text(encoding="utf8")
    assert builder.index("!in.foliage && comps.size() != 1") < builder.index("std::sort(order")
    assert "in.foliage" in (ROOT/"Viewport/ScatterLodCache.cpp").read_text(encoding="utf8")
    print("PASS radial bounds, grid coverage, closed mirrored prisms and source separation")


def player():
    from rt_ipc import RtIpc, PLAYER_PIPE_NAME
    ipc=RtIpc(PLAYER_PIPE_NAME)
    q=ipc.call
    assert Path(q("project.path")).name.lower()=="roadvalley.rtp"
    def session(op, **cfg):
        return q("game.session",operation="controller."+op,config=cfg)
    def status():
        return q("game.input_inject",status_only=True)
    original=session("status")["character_controller"]
    assert original["enabled"] and status()["ready"]
    test=copy.deepcopy(original)
    if isinstance(test["colliders"],list):
        test["colliders"]=dict(mode="list",include=test["colliders"])
    rules=[dict(group="ss_hl_fir",kind="solid",radius=.32,height=3.5),
           dict(group="ss_station_grass_lush",kind="touch",radius=.25,height=.5)]
    assert not test["colliders"].get("scatter")
    test["colliders"]["scatter"]=rules
    lod=q("scatter.get_lod",group=rules[0]["group"])["mode"]
    try:
        bad=copy.deepcopy(test)
        bad["colliders"]["scatter"].append(rules[0])
        ok,_=ipc.try_call("game.session",operation="controller.configure",config=bad)
        assert not ok and session("status")["character_controller"]==original
        session("configure",**test)
        actual=session("status")["character_controller"]["colliders"]["scatter"]
        assert len(actual)==len(rules) and all(
            math.isclose(a[k],b[k],rel_tol=1e-5) if k in ("height","radius") else a[k]==b[k]
            for a,b in zip(actual,rules)
            for k in b)
        keys=("scatter_solids","scatter_touch_zones","owned_colliders")
        before=status()
        assert not before["scatter_unresolved"] and all(before[k]>0 for k in keys)
        q("scatter.set_lod",group=rules[0]["group"],mode="off")
        after=status()
        assert all(before[k]==after[k] for k in keys)
        print("PASS controller and LOD switch",{k:before[k] for k in keys})
    finally:
        try:
            q("scatter.set_lod",group=rules[0]["group"],mode=lod)
        finally:
            session("configure",**original)
    assert status()["ready"] and not status()["scatter_solids"] and not status()["scatter_touch_zones"]


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--player",action="store_true")
    offline()
    if parser.parse_args().player:
        player()
