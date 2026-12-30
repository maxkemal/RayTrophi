#!/usr/bin/env python3
'''Post-build K-1A lighting settings acceptance on a disposable Studio scene.
Requires user-open Vulkan RT Studio; does not launch or save any project.
The tested setting is restored; undo records remain in the disposable scene.
'''
import argparse
import time
from rt_ipc import RtIpc

def run(name):
    ipc=RtIpc()
    start=time.perf_counter()
    before=ipc.call("hair.get",name=name)
    assert isinstance(before.get("cinematic_bounces"),int),before
    old=before["cinematic_bounces"]
    stable=("guide_count","child_count","point_count","settings","material","visible")
    try:
        for n in [0,1,4,16]:
            ipc.call("hair.update",name=name,cinematic_bounces=n)
            got=ipc.call("hair.get",name=name)
            assert got["cinematic_bounces"]==n,got
            assert all(got[k]==before[k] for k in stable),(before,got)
        for bad in [-1,17,1.5,True,"4",2**40]:
            ok,_=ipc.try_call("hair.update",name=name,cinematic_bounces=bad)
            assert not ok,("invalid accepted",bad)
        ok,_=ipc.try_call("hair.update",name=name,cinematic_bounces=4,guide_count=2)
        assert not ok,"lighting+geometry was not rejected atomically"
        got=ipc.call("hair.get",name=name)
        assert got["cinematic_bounces"]==16 and all(got[k]==before[k] for k in stable)
    finally:
        ipc.call("hair.update",name=name,cinematic_bounces=old)
    assert ipc.call("hair.get",name=name)["cinematic_bounces"]==old
    print(f"PASS hair lighting 0/1/4/16, invalid/mixed, geometry stable, restored {old} | {time.perf_counter()-start:.2f}s")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--groom",required=True)
    p.add_argument("--disposable-scene",action="store_true",required=True)
    a=p.parse_args();run(a.groom)
