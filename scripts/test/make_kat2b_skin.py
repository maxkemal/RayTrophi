"""HISTORICAL ARCHIVE ONLY — KAS-2 uses muscle_layer.FrozenBulge and check_skin_layer.py. Do not call this alternative as the active skin solver.
Reproduce exactly one KAT-2B outer-skin candidate from frozen KAT-2 output."""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from check_muscle_layer import ml,bv,rm
import muscle_kat2b

ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/"docs/dev/.captures/kat2_layer_review"
NEW=ROOT/"docs/dev/.captures/kat2b_review"

def run(base,source,out):
    start=time.perf_counter(); rig=bv.Recorder(json.loads((rm.ASSETS/"rigs/horse.json").read_text("utf8")))
    body=json.loads((rm.ASSETS/"bodies/horse.json").read_text("utf8"))
    with np.load(base,allow_pickle=False) as z:mesh=dict(points=z["points"].astype(float),faces=z["faces"],weights=z["weights"].astype(float))
    model=ml.CurveMuscleLayer(rig,body,mesh)
    geo=source.with_name("layer_geometry.npz"); digest=hashlib.sha256(geo.read_bytes()).hexdigest()
    with np.load(geo,allow_pickle=False) as z:
        assert np.array_equal(z["triangles"],model.part.tri) and np.array_equal(z["bary"],model.part.bary) and np.array_equal(z["refs"],model.part.refs)
    with np.load(source,allow_pickle=False) as z:a={k:z[k] for k in z.files}
    immutable={k:v.copy() for k,v in a.items() if k.endswith("_base_points") or k.endswith("_triangles")}
    frames=bv.clips(rig,["gallop"])["gallop"]["frames"]
    m=[model.identity,bv.matrices(rig,frames[22])]
    report=muscle_kat2b.apply(model,a,m)
    assert all(np.array_equal(a[k],v) for k,v in immutable.items())
    report.update(physical_core_unchanged=(hashlib.sha256(geo.read_bytes()).hexdigest()==digest),physical_core_triangles=len(model.part.tri),base_and_triangles_unchanged=True,elapsed_s=time.perf_counter()-start)
    out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,**a);out.with_name("profile_measured.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(json.dumps(report,indent=2),flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--base",type=Path,default=OLD/"base_fixed.npz");ap.add_argument("--source",type=Path,default=OLD/"layer_compare.npz");ap.add_argument("--out",type=Path,default=NEW/"layer_compare.npz");args=ap.parse_args();run(args.base,args.source,args.out)
