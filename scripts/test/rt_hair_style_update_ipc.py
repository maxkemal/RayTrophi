#!/usr/bin/env python3
"""HIZ-2 live gate: new Studio, paused disposable scene, existing combed groom."""
import argparse,hashlib,struct
from rt_ipc import RtIpc

def run(name,topology):
    ipc=RtIpc()
    def sample():
        d=ipc.call("hair.get",name=name,include_strands=True)
        streams=d.get("strands",[])
        points=[s["points"] for s in streams]
        raw=b"".join(struct.pack("<fff",*p) for strand in points for p in strand)
        roots=b"".join(struct.pack("<fff",*s[0]) for s in points if s)
        return d,hashlib.sha256(raw).hexdigest(),hashlib.sha256(roots).hexdigest()
    before,digest,roots=sample()
    assert before["guide_count"] and before.get("strands")
    def equal_positions(expected=digest):
        got,h,r=sample()
        assert h==expected and r==roots,("guide positions differ",h,expected,r,roots)
        assert got["guide_count"]==before["guide_count"]
        return got
    active=0
    try:
        # Two direct IPC requests, not just history traversal: hide then show.
        for value in (not before["visible"],before["visible"]):
            ipc.call("hair.update",name=name,visible=value);active+=1
            assert equal_positions()["visible"]==value
        while active:
            ipc.call("undo");active-=1;equal_positions()
        for field,val in [("clumpiness",.83 if before["settings"]["clumpiness"]<.8 else .31),
                          ("children_per_guide",1 if before["settings"]["children_per_guide"]!=1 else 2),
                          ("child_radius",.014 if before["settings"]["child_radius"]<.013 else .007)]:
            ipc.call("hair.update",name=name,**{field:val});active=1
            got=equal_positions()
            if field=="visible":assert got["visible"]==val
            else:assert abs(got["settings"][field]-val)<1e-6
            ipc.call("undo");active=0;equal_positions()
            ipc.call("redo");active=1;equal_positions()
            ipc.call("undo");active=0;equal_positions()
        if topology:
            ipc.call("hair.apply_preset",name=name,preset="soft_clumps");active=1
            got,changed,r=sample()
            assert r==roots and got["guide_count"]==before["guide_count"]
            ipc.call("undo");active=0;equal_positions()
            ipc.call("hair.update",name=name,guide_count=max(2,before["settings"]["guide_count"]+1));active=1
            got,changed,_=sample();assert got["guide_count"]!=before["guide_count"]
            ipc.call("undo");active=0;equal_positions()
    finally:
        while active:ipc.call("undo");active-=1
    final=equal_positions()
    assert final["settings"]==before["settings"] and final["visible"]==before["visible"]
    print(f"PASS guide positions SHA256={digest}, hide/show/clump/children/radius and undo/redo unchanged.")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--groom",required=True);p.add_argument("--disposable-scene",required=True,action="store_true")
    p.add_argument("--also-topology",action="store_true")
    a=p.parse_args();run(a.groom,a.also_topology)
