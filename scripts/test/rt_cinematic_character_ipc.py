"""M-1/M-1B/HIZ-1 single verification: offline baked data and post-build Studio.

    python -B scripts/test/rt_cinematic_character_ipc.py --offline
    python -B scripts/test/rt_cinematic_character_ipc.py --live --confirm-empty-scene

The live test NEVER starts Studio and refuses a nonempty project. Selected
native authoring playback and its pause/preview/game response are checked;
Ozz fallback cannot satisfy that gate. HIZ-1 displayed-frame FPS is measured\nwith capture enabled; timeline advancement is separate. GPU timing
and GPU memory are actual backend counters; CPU sample/source checks are
separately labelled. A missing measurement is a failure, not a zero.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import struct
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "RayTrophiStudio/assets/characters"
CAP = ROOT / "docs/dev/.captures"
DEFAULT = ASSETS / "cinematic/horse.rtanat"
REF = CAP / "onb1b_review"
PARTS = ("skin", "fascia", "muscle", "bone", "eye")
sys.path.insert(0, str(ROOT / "scripts/character"))

# Independent parser; does not import or reuse the writer. All arrays are SoA,
# lane-major in the asset except triangle triples. End-of-file is strict.
CHANNELS = (("joint_indices", 4, "<u4"), ("weights", 4, "<f4"),
            ("p0", 3, "<f4"), ("p1", 3, "<f4"),
            ("n0", 3, "<f4"), ("n1", 3, "<f4"),
            ("uv", 2, "<f4"), ("effort", 4, "<f4"),
            ("flesh", 4, "<f4"), ("abdominal", 12, "<f4"),
            ("color", 3, "<f4"))


class Reader:
    def __init__(self, data):
        self.data = memoryview(data)
        self.at = 0

    def take(self, size):
        assert 0 <= size <= len(self.data) - self.at, "truncated asset"
        value = self.data[self.at:self.at + size]
        self.at += size
        return value

    def unpack(self, fmt):
        return struct.unpack("<" + fmt, self.take(struct.calcsize("<" + fmt)))

    def u32(self):
        return self.unpack("I")[0]

    def name(self):
        n = self.u32()
        assert 0 < n <= 128, "invalid string size"
        return bytes(self.take(n)).decode("utf8", errors="strict")

    def array(self, n, dtype):
        kind = np.dtype(dtype)
        assert 0 <= n <= 100_000_000, "invalid array extent"
        return np.frombuffer(self.take(n * kind.itemsize), dtype=kind)


def read_asset(data):
    r = Reader(data)
    assert bytes(r.take(8)) == b"RTANAT01", "invalid asset magic"
    assert r.u32() == 1, "invalid asset version"
    species = r.name()
    nj, nparts = r.unpack("II")
    assert 1 <= nj <= 4096 and 1 <= nparts <= 64, "invalid asset counts"
    joints = []
    for j in range(nj):
        name = r.name()
        parent, x, y, z = r.unpack("ifff")
        assert parent == -1 if j == 0 else 0 <= parent < j, "invalid parent"
        assert np.isfinite([x, y, z]).all(), "invalid joint rest"
        joints.append((name, parent, (x, y, z)))
    assert len({j[0] for j in joints}) == nj, "duplicate joint names"
    parts = {}
    for _ in range(nparts):
        name = r.name()
        n, nindex, dynamic = r.unpack("III")
        assert name not in parts and n > 0 and nindex > 0 and nindex % 3 == 0
        assert n <= 2_000_000 and nindex <= 12_000_000
        assert dynamic in (0, 1)
        p = {"dynamic": bool(dynamic), "triangles": r.array(nindex, "<u4").reshape(-1, 3)}
        assert p["triangles"].max() < n, "out-of-range triangle index"
        for field, lanes, dtype in CHANNELS:
            if not dynamic and field in ("p1","n1","effort","flesh","abdominal"):
                p[field] = p[field[0]+"0"] if field in ("p1","n1") else np.zeros((n,lanes),np.float32)
            else:
                p[field] = r.array(n * lanes, dtype).reshape(lanes, n).T
            assert np.isfinite(p[field]).all(), "nonfinite attribute " + field
        assert p["joint_indices"].max() < nj, "out-of-range skin joint"
        assert np.min(p["weights"]) >= 0 and np.max(p["weights"]) <= 1
        assert np.max(np.abs(p["weights"].sum(1, dtype=np.float64) - 1)) <= 2e-6
        for field in ("n0", "n1"):
            length = np.linalg.norm(p[field], axis=1)
            # Source normal averaging uses an epsilon in the denominator;
            # tiny KAT2 faces are not perfectly unit, preserve and report.
            assert np.all((length>=.99)&(length<=1.00001)), (name,field)
        assert np.min(p["effort"]) >= 0 and np.max(p["effort"]) <= 1
        assert np.min(p["flesh"][:,3]) >= 0 and np.max(p["flesh"][:,3]) <= 1
        parts[name] = p
    assert r.at == len(r.data), "trailing data"
    return {"species": species, "joints": joints, "parts": parts, "bytes": len(data)}


def rig_contract(asset, species):
    d = json.loads((ASSETS / "rigs" / f"{species}.json").read_text("utf8"))
    wanted = list(d["joints"])
    wanted += [(n.replace("left_","right_",1), parent.replace("left_","right_",1),
                [-xyz[0],xyz[1],xyz[2]]) for n,parent,xyz in wanted if n.startswith("left_")]
    names = [item[0] for item in wanted]
    assert asset["species"] == species and len(wanted) == len(asset["joints"])
    for (name, parent, pos), (en, ep, er) in zip(asset["joints"], wanted):
        assert name == en and parent == (-1 if ep is None else names.index(ep))
        assert np.max(abs(np.asarray(pos)-er)) <= 1e-6
    return d


def effort_region(p):
    def ease(u):
        c=np.clip(u,0,1)
        return c*c*(3-2*c)
    p=np.asarray(p,float)
    hind=ease((-p[:,2]+.05)/.35)
    front=ease((p[:,2]-.05)/.35)*ease((1.15-p[:,2])/.3)
    left=ease(p[:,0]/.16+.5)
    return np.column_stack([front*left,front*(1-left),hind*left,hind*(1-left)])


def dense_weights(part, n):
    w = np.zeros((len(part["p0"]), n), dtype=np.float64)
    np.add.at(w, (np.arange(len(w))[:,None], part["joint_indices"]), part["weights"])
    return w


def gap_mm(a,b):
    a=np.asarray(a, dtype=np.float64)
    b=np.asarray(b, dtype=np.float64)
    assert a.shape == b.shape and a.ndim == 2 and a.shape[1] == 3
    assert np.isfinite(a).all() and np.isfinite(b).all()
    return float(np.linalg.norm(a-b,axis=1).max(initial=0)*1000)


def positions(part, matrices, effort_coefficients, swing_bind_weights,
              abdominal_channels, body_scale=1.0, indices=None,
              dtype=np.float64):
    """Independent reference of the engine contract (all effects bind-local).
    Matrices are row-major skin transforms, not absolute joint transforms.
    The caller supplies actual frame coefficients, never fabricated defaults.
    """
    if indices is None:
        indices = slice(None)
    a = lambda name: np.asarray(part[name][indices], dtype=dtype)
    p0, p1 = a("p0"), a("p1")
    p = p0*dtype(body_scale)
    if part["dynamic"]:
        reg = a("effort")
        e = np.clip(.12 + reg @ np.asarray(effort_coefficients,dtype=dtype),0,1)
        p += (p1-p0)*e[:,None]*dtype(body_scale)
        p += np.einsum("vkc,k->vc", a("abdominal").reshape(-1,4,3),
                       np.asarray(abdominal_channels,dtype=dtype))
        p += (reg @ np.asarray(swing_bind_weights,dtype=dtype))*a("flesh")[:,3,None]
    w = a("weights")
    m = np.asarray(matrices,dtype=dtype)[part["joint_indices"][indices]]
    return np.einsum("vki,vk->vi",np.einsum("vkij,vj->vki",m[:,:,:,:3],p)+m[:,:,:,3],w)


def transport_endpoint(part, matrices, effort, dtype):
    p0=np.asarray(part["p0"],dtype=dtype)
    p1=np.asarray(part["p1"],dtype=dtype)
    p=p0+(p1-p0)*dtype(effort)
    w=np.asarray(part["weights"],dtype=dtype)
    m=np.asarray(matrices,dtype=dtype)[part["joint_indices"]]
    return np.einsum("vki,vk->vi", np.einsum("vkij,vj->vki",m[:,:,:,:3],p)+m[:,:,:,3],w)


def offline(path):
    import body_viewer as bv
    import soft_swing as ss
    import anatomy_mesh as am
    import body_cage as bc
    data=path.read_bytes()
    asset=read_asset(data)
    rig_doc=rig_contract(asset,"horse")
    assert set(asset["parts"]) == set(PARTS)
    assert len(asset["joints"]) == 55
    rig=bv.Recorder(rig_doc)
    body=json.loads((ASSETS/"bodies/horse.json").read_text("utf8"))
    corruptions=(lambda:b"BADMAGIC"+data[8:],lambda:data[:8]+struct.pack("<I",999)+data[12:],
                 lambda:data[:-1],lambda:data+b"x")
    for mutation in corruptions:
        corrupted=mutation()
        try:
            read_asset(corrupted)
        except (AssertionError, ValueError, UnicodeError, struct.error):
            pass
        else:
            raise AssertionError("invalid asset accepted by independent parser")
    with np.load(REF/"kas2_viewer.npz",allow_pickle=False) as z:
        source={k:z[k] for k in z.files}
    with np.load(CAP/"kat2_layer_review/layer_geometry.npz",allow_pickle=False) as z:
        muscle={k:z[k] for k in z.files}
    with np.load(CAP/"kat2_layer_review/base_fixed.npz",allow_pickle=False) as z:
        old_weight=z["weights"]
    expected_skin_weight=ss.tight_joints(rig,source["rest_base_points"].astype(float),
                                         source["rest_weights"],body)
    mw=(old_weight[muscle["refs"]]*muscle["bary"][...,None]).sum(1)
    mw=ss.tight_joints(rig,muscle["rest0"].astype(float),
                       np.vstack([mw,mw])[:len(muscle["rest0"])],body)
    outer=int(muscle["outer_count"])
    mask=(muscle["triangles"]<outer).all(1)
    expected={
        "skin":(source["rest_effort0_points"],source["rest_effort1_points"],
                source["rest_triangles"],expected_skin_weight),
        "fascia":(source["rest_support0_points"],source["rest_support1_points"],
                  source["rest_triangles"],expected_skin_weight),
        "muscle":(muscle["rest0"][:outer],muscle["rest1"][:outer],muscle["triangles"][mask],mw[:outer])}
    # Independently reconstruct current skeletal and eyeball geometry from the
    # same documented anatomy data, rather than comparing writer to itself.
    load_anatomy=lambda n:json.loads((ASSETS/"anatomy"/(n+".json")).read_text("utf8"))
    hind,front=load_anatomy("horse"),load_anatomy("horse_body")
    have={x["id"] for x in front["bones"]}
    bones=am.build(rig,front)+am.build(rig,{**hind,"bones":[x for x in hind["bones"] if x["id"] not in have]})
    bones+=am.build_structure_bones(rig,{**hind,"muscle_structure":{"bone_ids":[],
        "axial_bones":[x for x in hind["muscle_structure"]["axial_bones"] if x["id"] not in have]}})
    points,tri,joints,at=[],[],[],0
    for bone in bones:
        bp=bone["points"];points.append(bp);tri.append(bone["triangles"]+at)
        joints.extend([bone["joint"]]*len(bp));at+=len(bp)
    rigid={"bone":(np.vstack(points),np.vstack(tri),np.asarray(joints))}
    center=np.asarray(body["eye"]["center"]);ep,eq=bc.ball(center,body["eye"]["radius"])
    ep=np.asarray(ep);et=np.asarray([(f[0],f[i],f[i+1]) for f in eq for i in range(1,len(f)-1)])
    q=ep[et];n=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
    if np.sum(n*(q[:,0]-center))<0:et=et[:,::-1]
    rigid["eye"]=(np.vstack([ep,ep*[-1,1,1]]),np.vstack([et,et[:,::-1]+len(ep)]),
                  np.repeat([rig.names.index("left_eye"),rig.names.index("right_eye")],len(ep)))
    # Compare source arrays independently of binary round-trip arithmetic.
    with np.load(REF/"kas2_geometry.npz",allow_pickle=False) as z:
        matrices={k:z[k+"_matrices"] for k in ("rest","walk","gallop","graze")}
    # Confirm archived pose transforms via independent authored motion solve.
    clips=bv.clips(rig,["walk","gallop","graze"])
    pose_reference_frames={"walk":12,"gallop":22,"graze":163}
    for name,k in pose_reference_frames.items():
        assert np.array_equal(matrices[name],bv.matrices(rig,clips[name]["frames"][k])),name
    assert np.array_equal(matrices["rest"],np.broadcast_to(np.eye(3,4),matrices["rest"].shape))
    report={"status":"PASS_OFFLINE_DATA_ONLY", "asset":str(path), "asset_bytes":asset["bytes"],
            "joints":len(asset["joints"]), "parts":{}, "negative_parser_tests":4,
            "source":"ONB1B exact solved endpoints; immutable KAT2 muscle archive",
            "live_gpu_parity":"NOT_RUN", "live_gpu_timing_and_memory":"NOT_RUN",
            "archived_pose_matrices_bit_equal_python":True}
    for name,part in asset["parts"].items():
        assert np.array_equal(part["p0"],part["p1"]) if name in ("bone","eye") else part["dynamic"]
        row={"vertices":len(part["p0"]),"triangles":len(part["triangles"]),
             "dynamic":part["dynamic"], "float32_endpoint_pose_max_mm":{},
             "source_normal_length_max_error":float(max(np.max(abs(np.linalg.norm(part[n],axis=1)-1))
                                                        for n in ("n0","n1")))}
        if name in expected:
            p0,p1,t,w=expected[name]
            ref_index=slice(None)
            if name=="skin":
                # SİN-1B: only the UV seams duplicate vertices. The independent
                # native atlas must map all actual corners back to exact source
                # face order/winding; no topology tolerance or nearest match.
                with np.load(CAP/"sin1/horse_skin_uv_split.npz",allow_pickle=False) as atlas:
                    ref_index=atlas["source_vertices"]
                    assert len(ref_index)==len(part["p0"]) and np.unique(ref_index).size==len(p0)
                    assert ref_index.max()<len(p0)
                    assert np.array_equal(atlas["faces"],part["triangles"])
                    assert np.array_equal(ref_index[part["triangles"]],t),name+" corner lineage"
                    assert np.array_equal(part["uv"].view("<u4"),atlas["uv"].view("<u4"))
                with np.load(CAP/"sin1/textures/horse_bay_vertex_fur.npz",allow_pickle=False) as coat:
                    assert np.array_equal(part["color"].view("<u4"),coat["coat_color"][ref_index].view("<u4"))
                row.update(native_atlas_bit_exact=True,source_face_corners=int(t.size),
                           seam_duplicates=int(len(ref_index)-len(p0)))
            else:
                assert np.array_equal(t,part["triangles"]),name+" triangle lineage"
            error=max(gap_mm(p0[ref_index],part["p0"]),gap_mm(p1[ref_index],part["p1"]))
            assert error <= .0002, (name,error)
            top=np.argsort(-w,axis=1,kind="stable")[:,:4]
            shares=np.take_along_axis(w,top,1)
            shares/=shares.sum(1,keepdims=True)
            target=np.zeros_like(w)
            np.put_along_axis(target,top,shares,1)
            werror=float(np.max(abs(dense_weights(part,len(rig.names))-target[ref_index])))
            assert werror <= 2e-6,(name,werror)
            reference=(source["rest_base_points"].astype(float) if name!="muscle"
                       else p0.astype(float))
            er=effort_region(p0)
            flesh=ss.flesh(reference,t,rigid["bone"][0],w,rig.names)
            flesh[:,3]=np.clip(flesh[:,3],0,1)
            abd=ss.abdominal_basis(reference,w,rig.names,body,
                                    triangles=t if name!="muscle" else None).reshape(-1,12)
            # Evaluate fields on the original welded geometry once. UV seams
            # must inherit those values; recomputing gradients on a split mesh
            # would incorrectly introduce new physical boundaries.
            er,flesh,abd=er[ref_index],flesh[ref_index],abd[ref_index]
            field_error={field:float(np.max(abs(part[field]-value)))
                         for field,value in (("effort",er),("flesh",flesh),("abdominal",abd))}
            # Flesh gradient lanes may have large physical 1/m values, so
            # compare to the float32 representation, not a fixed abs cast error.
            for field,value in (("effort",er),("flesh",flesh),("abdominal",abd)):
                assert np.allclose(part[field],np.asarray(value,np.float32),
                                   atol=2e-6,rtol=2e-6),(name,field)
            row.update(source_endpoint_max_mm=error,source_weight_max=werror,
                       source_dynamic_field_max_abs_error=field_error)
        else:
            rp,rt,rj=rigid[name]
            error=gap_mm(rp,part["p0"])
            assert error<=.0002 and np.array_equal(rt,part["triangles"]),(name,error)
            assert np.array_equal(rj,part["joint_indices"][:,0])
            assert np.all(part["weights"][:,0]==1) and not np.any(part["weights"][:,1:])
            row.update(source_endpoint_max_mm=error,source_rigid_weights=True)
        for pose,m in matrices.items():
            emax=0.
            # Bound peak memory independently of source bone mesh size.
            for start in range(0,len(part["p0"]),32768):
                subset={k:v[start:start+32768] for k,v in part.items()
                        if k in ("p0","p1","joint_indices","weights")}
                for e in ((0,.25,1) if part["dynamic"] else (0,)):
                    emax=max(emax,gap_mm(transport_endpoint(subset,m,e,np.float64),
                                         transport_endpoint(subset,m,e,np.float32)))
            assert emax <= .5,(name,pose,emax)
            row["float32_endpoint_pose_max_mm"][pose]=emax
        report["parts"][name]=row
    return report


def require(value, context):
    if not value:
        raise AssertionError(context)


def stable_settings(result):
    return {k:result[k] for k in ("quality","view","effort_multiplier","swing")}


def negative(ipc, method, match, **params):
    ok,out=ipc.try_call(method,**params)
    require(not ok and any(token in str(out) for token in match),
            f"wrong refusal: {method} {params}: {out}")
    return str(out)


def sample_frame(ipc, actor, asset, label):
    """Read actual scene vertex samples and frame coefficients from a single
    diagnostic snapshot. Never compare one frame's positions to the next
    frame's matrices. No shader readback is invented."""
    out=ipc.call("rig.anatomy.get",character=actor,samples=True)
    m=np.asarray(out["skin_matrices"],dtype=float).reshape(-1,3,4)
    require(len(m)==len(asset["joints"]), "matrix joint count mismatch")
    scale=float(out["body_scale"])
    coeff=np.asarray(out["effort_coefficients"],float).reshape(4)
    swing=np.asarray(out["swing_bind_weights"],float).reshape(4,3)
    abdomen=np.asarray(out["abdominal_channels"],float).reshape(4)
    row={"label":label,"scale":scale,"effort_coefficients":coeff.tolist(),
         "effort_loads":out["effort_loads"],"pose_source":out.get("pose_source","UNDECLARED"),
         "timeline_frame":int(out["timeline_frame"]),
         "cpu_samples_fresh":out.get("cpu_samples_fresh"),
         "gpu_readback":out.get("gpu_readback"),
         "swing_coefficients_m":swing.tolist(),"abdominal_coefficients_m":abdomen.tolist(),
         "parts":{}}
    for obj in out["meshes"]:
        name=obj["part"]
        part=asset["parts"][name]
        indices=np.asarray(obj["sample_indices"],int)
        require(len(indices)>0 and indices.min()>=0 and indices.max()<len(part["p0"]),
                "missing/invalid sample indices "+name)
        expected=positions(part,m,coeff,swing,abdomen,scale,indices=indices)
        # Runtime CPU geometry diagnostic is in world coordinates; its own
        # actor transform is separate from bone skin matrices.
        world=np.asarray(obj["transform"],float).reshape(3,4)
        expected=expected@world[:,:3].T+world[:,3]
        actual=np.asarray(obj["sample_world_positions"],float).reshape(-1,3)
        bind=np.asarray(obj["sample_bind_positions"],float).reshape(-1,3)
        require(gap_mm(bind,part["p0"][indices]*scale)<=.0003,
                "sample index/bind source differs from baked geometry")
        error=gap_mm(actual,expected)
        # Retain FAIL measurements for later gates too. CPU P may be the
        # stale mirror while a GPU-skinned draw is active; that is BLOCKED
        # actual parity, not permission to compare CPU formula to itself.
        # An independently reproduced CPU reference does not prove GPU readback.
        source=obj.get("sample_source",out.get("sample_source","UNDECLARED"))
        row["parts"][name]={"samples":len(indices),"max_mm":error,
                            "pass":error<=.5,"visible":bool(obj["visible"]),"position_source":source}
    require(set(row["parts"])==set(PARTS),"not all five parts sampled")
    # Hidden parts are not re-skinned until shown; only drawn geometry is judged.
    row["pass"]=all(x["pass"] for x in row["parts"].values() if x["visible"])
    if row["cpu_samples_fresh"] is not None:
        row["pass"]=row["pass"] and bool(row["cpu_samples_fresh"])
    return row



def timeline_frame(ipc):
    v=ipc.call("timeline.get_frame")
    return int(v["frame"] if isinstance(v,dict) else v)


def selected_authored(ipc,actor,clip):
    state=ipc.call("rig.get_pose_state",character=actor)
    require(state["clip"]==clip,("authored clip selection lost",state["clip"]))
    require(not state["active"],"authored playback still in pose-edit mode")
    matches=[c for c in state["clips"] if c["name"]==clip]
    require(len(matches)==1 and matches[0]["duration"]/matches[0]["ticks_per_second"]>3,
            "12-stride authored clip absent or shorter than playback probe")
    return state


def cinematic_coefficients(state):
    return {k:state[k] for k in ("effort_loads","effort_coefficients",
            "swing_bind_weights","abdominal_channels")}


def selected_cinematic_playback(ipc,actor,clip,asset,tick):
    """Exercise the selected authored clip directly, not the Ozz fallback.
    Each geometry check is one atomic engine snapshot of palette, effects and
    CPU P, so a stale pre-shape skin frame is not silently accepted.
    """
    call=ipc.call
    get=lambda:call("rig.anatomy.get",character=actor)
    selected_authored(ipc,actor,clip)
    call("timeline.set_frame",frame=0)
    tick()
    rows=[]
    snapshots=[]
    try:
        call("timeline.play")
        until=time.monotonic()+6.0
        while time.monotonic()<until:
            actual=sample_frame(ipc,actor,asset,"walk_selected_authored_playback")
            snapshots.append(actual)
            if actual["pose_source"]=="authored_clip":
                rows.append(actual)
            if len({x["timeline_frame"] for x in rows})>=3:
                loads=np.asarray([x["effort_loads"] for x in rows],float)
                swing=np.asarray([x["swing_coefficients_m"] for x in rows],float)
                abdomen=np.asarray([x["abdominal_coefficients_m"] for x in rows],float)
                if (np.max(np.ptp(loads,axis=0))>1e-3 and
                        np.max(abs(swing))>1e-5 and np.max(abs(abdomen))>1e-5):
                    break
            time.sleep(.08)
    finally:
        call("timeline.pause")
    tick()
    # Keep the actual paused snapshot, then let three independent frame-loop
    # iterations pass without seek or settings changes. The integrator
    # must retain its accumulated (nonzero) response, not reset or advance.
    first=get()
    paused=[{"frame":int(first["timeline_frame"]),"source":first.get("pose_source"),
             **cinematic_coefficients(first)}]
    for _ in range(3):
        time.sleep(.12)
        tick()
        state=get()
        paused.append({"frame":int(state["timeline_frame"]),"source":state.get("pose_source"),
                       **cinematic_coefficients(state)})
    # Enter actual edit/preview at the held frame. A tiny rigid head edit
    # does not move feet; it must not run the soft-body clock or clear it.
    # Cancel the preview, preserving the selected authored clip and keys.
    edit_states=[]
    call("rig.set_mode",mode="pose",character=actor)
    try:
        tick()
        pose=call("rig.get_pose_state",character=actor)
        role=next(r["bone"] for r in call("rig.get_anatomy",character=actor)["roles"]
                  if r["role"]=="head")
        local=np.asarray(pose["local_transforms"][role],float).reshape(4,4)
        a=math.radians(2.0);rot=np.eye(4)
        rot[0,0]=math.cos(a);rot[0,1]=-math.sin(a)
        rot[1,0]=math.sin(a);rot[1,1]=math.cos(a)
        request=(local@rot).reshape(-1).tolist()
        call("rig.preview_pose_locals",character=actor,rig_revision=pose["rig_revision"],
             local_transforms={role:request})
        tick()
        for _ in range(2):
            state=get()
            edit_states.append({"frame":int(state["timeline_frame"]),"source":state.get("pose_source"),
                                "preview":call("rig.get_pose_state",character=actor)["preview"],
                                **cinematic_coefficients(state)})
            time.sleep(.1)
            tick()
    finally:
        try:call("rig.cancel_pose_preview",character=actor)
        finally:call("rig.set_mode",mode="scene")
    tick()
    restored=get()
    fixed=("swing_bind_weights","abdominal_channels")
    edit_unchanged=(bool(edit_states) and
        all(x["frame"]==paused[0]["frame"] and x["source"]=="pose" and x["preview"] and
            all(x[key]==paused[0][key] for key in fixed) for x in edit_states) and
        all(restored[key]==paused[0][key] for key in fixed))
    loads=np.asarray([x["effort_loads"] for x in rows],float) if rows else np.zeros((1,4))
    peak_swing=max((float(np.max(abs(np.asarray(x["swing_coefficients_m"])))) for x in rows),default=0.)
    peak_abd=max((float(np.max(abs(np.asarray(x["abdominal_coefficients_m"])))) for x in rows),default=0.)
    effect_peak=max((float(np.max(x["effort_coefficients"])) for x in rows),default=0.)
    same_pause_frame=None
    if rows and rows[-1]["timeline_frame"]==paused[0]["frame"]:
        last=rows[-1]
        same_pause_frame=(last["effort_loads"]==first["effort_loads"] and
                          last["effort_coefficients"]==first["effort_coefficients"] and
                          last["swing_coefficients_m"]==first["swing_bind_weights"] and
                          last["abdominal_coefficients_m"]==first["abdominal_channels"])
    return {"samples":snapshots, "authored_frames":sorted({x["timeline_frame"] for x in rows}),
            "load_range":float(np.max(np.ptp(loads,axis=0))),
            "effort_peak":effect_peak,"swing_peak_mm":peak_swing*1000,
            "abdomen_peak_mm":peak_abd*1000,"pause_snapshots":paused,
            "pause_swing_peak_mm":float(np.max(abs(np.asarray(first["swing_bind_weights"]))))*1000,
            "pause_abdomen_peak_mm":float(np.max(abs(np.asarray(first["abdominal_channels"]))))*1000,
            "pause_nonzero":(float(np.max(abs(np.asarray(first["swing_bind_weights"]))))>1e-7 and
                             float(np.max(abs(np.asarray(first["abdominal_channels"]))))>1e-7),
            "pause_unchanged":all(p==paused[0] for p in paused[1:]),
            "active_to_pause_same_frame_unchanged":same_pause_frame,
            "pose_edit_snapshots":edit_states,"pose_edit_unchanged":edit_unchanged,
            "all_authored_source":bool(snapshots) and all(
                x["pose_source"]=="authored_clip" for x in snapshots)}


def game_flesh_weights(ipc,actor):
    body=actor+"_Body"
    shapes=ipc.call("mesh.shapes.list",object=body)["shapes"]
    return {x["name"]:float(x["weight"]) for x in shapes
            if x["kind"]=="flesh_swing_runtime" and x["delta_count"]>0}


def secondary_local_delta(ipc,actor):
    """Actual paused joint globals vs selected authored local transforms.
    Only tail roles: no face/eye correction can masquerade as a spring.
    """
    call=ipc.call
    roles={r["role"]:r["bone"] for r in call("rig.get_anatomy",character=actor)["roles"]}
    pose=call("rig.get_pose_state",character=actor)
    bones=call("rig.list_bones",character=actor)
    actual={b["name"]:np.asarray(b["world_transform"],float).reshape(4,4) for b in bones}
    raw={name:np.asarray(v,float).reshape(4,4) for name,v in pose["local_transforms"].items()}
    out={}
    previous="pelvis"
    for role in ("tail.1","tail.2","tail.3","tail.4","tail.tip"):
        if role in roles and previous in roles:
            joint,parent=roles[role],roles[previous]
            if all(k in actual for k in (joint,parent)) and joint in raw:
                local=np.linalg.inv(actual[parent])@actual[joint]
                def rot(m):
                    a=m[:3,:3];return a/np.maximum(1e-15,np.linalg.norm(a,axis=0))
                d=rot(local)@rot(raw[joint]).T
                out[role]=math.degrees(math.acos(float(np.clip((np.trace(d)-1)/2,-1,1))))
            previous=role
    return out



def selected_motion_clip(ipc,actor,motion,name,cycles=None):
    """Same accepted Scene->Pose->select->Scene->Animated ordering."""
    call=ipc.call
    call("rig.set_mode",mode="scene")
    call("rig.set_mode",mode="pose",character=actor)
    extra={} if cycles is None else {"cycles":cycles}
    preview=call("rig.preview_motion",character=actor,motion=motion,**extra)
    call("rig.create_motion_clip",character=actor,name=name,motion=motion,
         rig_revision=preview["rig_revision"],**extra)
    call("rig.select_pose_clip",character=actor,clip=name)
    call("rig.set_mode",mode="scene")
    call("rig.set_pose_view",character=actor,mode="animated")
    return preview


def select_existing_authored(ipc,actor,clip):
    call=ipc.call
    call("rig.set_mode",mode="scene")
    call("rig.set_mode",mode="pose",character=actor)
    call("rig.select_pose_clip",character=actor,clip=clip)
    call("rig.set_mode",mode="scene")
    call("rig.set_pose_view",character=actor,mode="animated")


def selected_gallop_tail(ipc,actor,tick):
    """HIZ-1: walk barely drives the tail (previous live 0.01 deg).
    Gallop is the documented strong excitation. No lowered angle threshold;
    compare actual held scene-mode globals to the authored local pose.
    """
    call=ipc.call
    clip="M1Gallop"
    selected_motion_clip(ipc,actor,"gallop",clip,cycles=12)
    selected_authored(ipc,actor,clip)
    call("timeline.set_frame",frame=0)
    tick()
    rows=[]
    for _ in range(3):
        try:
            call("timeline.play")
            time.sleep(.55)
        finally:
            call("timeline.pause")
        tick()
        state=call("rig.anatomy.get",character=actor)
        rows.append({"frame":int(state["timeline_frame"]),
                     "source":state["pose_source"],
                     "tail_delta_deg":secondary_local_delta(ipc,actor)})
    require(all(r["source"]=="authored_clip" for r in rows) and
            len({r["frame"] for r in rows})>=2,
            ("gallop tail not measured on advancing authored clip",rows))
    peaks={key:max(r["tail_delta_deg"].get(key,0.) for r in rows)
           for key in {key for r in rows for key in r["tail_delta_deg"]}}
    return peaks,rows

def selected_game_playback(ipc,actor,clip,tick):
    """The legacy game mesh uses its own FleshSwing basis; read real current
    authoritative shape weights and actual joint transforms, never just its
    settings. Same 12-stride selected authored path as cinematic."""
    from rt_face_motion_ipc import bone_in_head,angle
    call=ipc.call
    call("rig.anatomy.set",character=actor,quality="game",view="skin")
    call("anim.physical.secondary",character=actor,swing={"enabled":True,"amount":1.0})
    configured=call("anim.physical.secondary",character=actor,enabled=True)
    require(configured["enabled"] and configured["links"]>0,"secondary links unavailable")
    call("rig.face.set",character=actor,enabled=False)
    selected_authored(ipc,actor,clip)
    call("timeline.set_frame",frame=0)
    tick()
    rows=[]
    try:
        call("timeline.play")
        until=time.monotonic()+6.0
        while time.monotonic()<until:
            actual=game_flesh_weights(ipc,actor)
            source=call("rig.anatomy.get",character=actor).get("pose_source")
            rows.append({"frame":timeline_frame(ipc),"source":source,"weights":actual})
            limb=max((abs(v) for k,v in actual.items() if "belly" not in k and "chest" not in k),default=0.)
            belly=max((abs(v) for k,v in actual.items() if "belly" in k or "chest" in k),default=0.)
            if (len({x["frame"] for x in rows})>=3 and rows[-1]["frame"]>=10 and
                    limb>1e-5 and belly>1e-5):
                break
            time.sleep(.08)
    finally:
        call("timeline.pause")
    tick()
    a=game_flesh_weights(ipc,actor)
    paused_frame=timeline_frame(ipc)
    time.sleep(.15)
    tick()
    b=game_flesh_weights(ipc,actor)
    paused_unchanged=a==b and paused_frame==timeline_frame(ipc)
    limb_peak=max((abs(v) for x in rows for k,v in x["weights"].items()
                   if "belly" not in k and "chest" not in k),default=0.)
    belly_peak=max((abs(v) for x in rows for k,v in x["weights"].items()
                    if "belly" in k or "chest" in k),default=0.)
    # Face response at a held authored frame, measured at the actual jaw
    # relative to head (world movement/secondary hierarchy cancel).
    call("rig.face.set",character=actor,enabled=True,expression="calm",jaw=0,
         strength=1,target=None)
    tick()
    closed,_=bone_in_head(ipc,actor)
    call("rig.face.set",character=actor,jaw=30)
    tick()
    opened,_=bone_in_head(ipc,actor)
    jaw_angle=angle(closed["jaw"],opened["jaw"])
    face=call("rig.face.get",character=actor)
    call("rig.face.set",character=actor,enabled=False)
    joint_secondary,gallop_tail=selected_gallop_tail(ipc,actor,tick)
    call("anim.physical.secondary",character=actor,swing={"enabled":False})
    call("anim.physical.secondary",character=actor,enabled=False)
    return {"rows":rows,"limb_shape_peak":limb_peak,"belly_shape_peak":belly_peak,
            "paused_nonzero":max(map(abs,a.values()),default=0.)>1e-5,
            "pause_unchanged":paused_unchanged,"secondary_links":configured["links"],
            "actual_secondary_tail_delta_deg":joint_secondary,
            "secondary_tail_motion":"gallop","gallop_tail_samples":gallop_tail,
            "actual_jaw_delta_deg":float(jaw_angle),"face_response":face,
            "all_authored_source":bool(rows) and all(x["source"]=="authored_clip" for x in rows)}

def scene_inventory(ipc,names):
    return {n:{k:v for k,v in ipc.call("scene.object_info",name=n).items()
               if k in ("triangles","vertices","meshes","visible")}
            for n in names}


def pose_fingerprint(ipc,actor):
    # Exact (not approximate) gait/step/contact invariance before/after quality.
    fields=("motion","definition","size","loops","seconds","frames","speed_world","metrics","pose")
    result={}
    for name,at in (("walk",.21),("gallop",.33),("graze",1.1)):
        r=ipc.call("rig.preview_motion",character=actor,motion=name,pose_seconds=at)
        result[name]={k:r.get(k) for k in fields}  # one-shot actions report no speed_world
    return result


def bones_fingerprint(ipc,actor):
    return [(b["name"],b["world_transform"]) for b in
            ipc.call("rig.list_bones",character=actor)]


def mesh_names(state):
    result={m["part"]:m["name"] for m in state["meshes"]}
    require(set(result)==set(PARTS),f"unexpected cinematic parts: {list(result)}")
    return result


def visibility(ipc,names,expected,active_backend):
    result={}
    for part,name in names.items():
        v=ipc.call("scene.get_visible",name=name)
        want=part in expected
        require(v["visible"]==want,(part,want,v))
        count=v[active_backend+"_instances"]
        visible=v[active_backend+"_visible"]
        require(count>=0 and visible>=0,("backend mask unavailable",part,active_backend,v))
        require((visible>0)==want,(part,want,active_backend,v))
        result[part]=v
    return result



def object_material_snapshot(ipc,names):
    call=ipc.call
    result={}
    for part in ("skin","muscle"):
        obj=names[part]
        materials=call("material.of_object",object_name=obj)
        require(len(materials)==1,(part,"expected one material",materials))
        result[part]={"name":materials[0],**{key:float(call("material.get",object_name=obj,param=key))
                        for key in ("opacity","transmission","roughness")}}
    return result


def require_same_material(a,b,context):
    require(a["name"]==b["name"] and all(abs(a[k]-b[k])<=1e-5 for k in
            ("opacity","transmission","roughness")),(context,a,b))


def xray_material_restore(ipc,actor,names,tick):
    """View-only material clone must not mutate an authored original, even
    when its original opacity/transmission are not the engine defaults."""
    call=ipc.call
    call("rig.anatomy.set",character=actor,view="skin")
    tick()
    defaults=object_material_snapshot(ipc,names)
    changed={"skin":{"opacity":.81,"transmission":.19,"roughness":.48},
             "muscle":{"opacity":.90,"transmission":.10,"roughness":.51}}
    try:
        for part,params in changed.items():
            for key,value in params.items():
                call("material.set",object_name=names[part],param=key,value=value)
        authored=object_material_snapshot(ipc,names)
        for part in changed:
            require_same_material(authored[part],{"name":defaults[part]["name"],**changed[part]},
                                  "authored material changes")
        call("rig.anatomy.set",character=actor,view="xray")
        tick()
        clones=object_material_snapshot(ipc,names)
        for part in authored:
            require(clones[part]["name"]!=authored[part]["name"],
                    ("xray must bind a view-only clone",part,clones[part]))
            expected=.12 if part=="skin" else .40
            require(abs(clones[part]["opacity"]-expected)<=1e-5 and
                    abs(clones[part]["transmission"])<=1e-5,
                    ("xray clone canonical alpha/transmission",part,clones[part]))
            original={"name":authored[part]["name"],**{key:float(call(
                "material.get_param",material_name=authored[part]["name"],param=key))
                for key in ("opacity","transmission","roughness")}}
            require_same_material(original,authored[part],"xray mutated original material")
        call("rig.anatomy.set",character=actor,view="skin")
        tick()
        restored=object_material_snapshot(ipc,names)
        for part in authored:
            require_same_material(restored[part],authored[part],"xray exit failed material restore")
        return {"defaults":defaults,"authored":authored,"clones":clones,"restored":restored}
    finally:
        call("rig.anatomy.set",character=actor,view="skin")
        for part,params in defaults.items():
            for key in ("opacity","transmission","roughness"):
                call("material.set",object_name=names[part],param=key,value=params[key])
        tick()

def gpu_capture(ipc, label, timeout=45):
    """Collect actual Vulkan camera-dispatch GPU timestamps, not CPU frame time.
    Leave resolution/camera/shading settings fixed. Separate capture from
    material/RayFusion host-stage telemetry."""
    ipc.call("render.set_gpu_timing",enabled=True)
    try:
        ipc.call("reset_accumulation")
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            stats=ipc.call("render.gpu_timing_stats")
            if stats.get("error"):
                raise RuntimeError(str(stats["error"]))
            if not stats.get("available",False):
                raise RuntimeError("Vulkan RT GPU timestamps unavailable")
            rows=stats.get("samples",[])
            window=None
            for start in range(max(0,len(rows)-7)):
                candidate=rows[start:start+8]
                if [r["sample_index"] for r in candidate]==list(range(8)):
                    window=candidate
                    break
            if window is not None:
                require(len({(r["width"],r["height"]) for r in window})==1,
                        "resolution changed in GPU sample window")
                ms=[float(r["gpu_ms"]) for r in window]
                require(all(math.isfinite(t) and t>0 for t in ms),"invalid GPU timestamps")
                return {"label":label,"width":window[0]["width"],
                        "height":window[0]["height"],"gpu_dispatch_mean_ms":statistics.mean(ms),
                        "gpu_dispatch_median_ms":statistics.median(ms),"samples":window}
            time.sleep(.1)
        raise RuntimeError("GPU timestamp capture timed out")
    finally:
        ipc.call("render.set_gpu_timing",enabled=False)



HIZ_BOARD_BASELINE_FPS={"game":19.5,"cinematic":5.7,"cinematic_effects_off":12.0}
HIZ_SCOPE_PREFIXES=("loop.","sim.","anim.","accel.", "render.cpu.accum_","render.hair.",
                    "render.stylize.","render.")

def timed_call(ipc,method,**kwargs):
    a=time.perf_counter()
    result=ipc.call(method,**kwargs)
    b=time.perf_counter()
    return (a+b)*.5,result,b-a


def perf_summary(rows):
    """Keep raw section records. Nested scopes are not summed into a fake
    exclusive frame breakdown. A missing timing section is absent, not zero.
    """
    out={}
    for x in rows:
        key=x["name"]
        if key.startswith(HIZ_SCOPE_PREFIXES):
            c=int(x["count"])
            out[key]={"count":c,"mean_ms":float(x["total_ms"])/c if c else None,
                      "total_ms":float(x["total_ms"]),"max_ms":float(x["max_ms"]),
                      "last_ms":float(x["last_ms"])}
    return out


def hiz_run_once(ipc,actor,tick,seconds=4.0):
    """Natural playback with no per-frame IPC and NO samples/readback inside
    the timed window. Measure actual presented frames, not animation clock
    (authored clock may skip frames under load). Capture is synchronous.
    """
    call=ipc.call
    call("timeline.pause")
    call("timeline.set_frame",frame=0)
    tick()
    try:
        call("timeline.play")
        time.sleep(.65)  # outside measurement: initialize caches and effects
        call("perf.reset")
        t0,before,lat0=timed_call(ipc,"viewport.frame_telemetry")
        k0,transport0,_=timed_call(ipc,"timeline.transport")
        require(before["available"] and "frames_submitted" in before,
                "actual presented-frame counter unavailable")
        require(transport0["playing"] and abs(float(transport0["fps"])-24.)<1e-6,
                ("wrong timeline rate/transport",transport0))
        time.sleep(seconds)
        t1,after,lat1=timed_call(ipc,"viewport.frame_telemetry")
        k1,transport1,_=timed_call(ipc,"timeline.transport")
        # Read the steady-state profile BEFORE pause: pause intentionally
        # refreshes CPU geometry and must not contaminate playback counters.
        profile=call("perf.list")
        # Read-only no-samples state captures last actual playback decision;
        # this is after the counted window and before intentional CPU sync.
        runtime=call("rig.anatomy.get",character=actor)
        # Post-window visual sanity only, not a new exposure or timing input.
        image=call("render.probe")
        require(image.get("available") and image["nan_fraction"]==0 and
                image["max_luminance"]>0 and image["black_fraction"]<1,
                ("invalid or missing rendered frame",image))
        require(runtime.get("pose_source")=="authored_clip",
                ("HIZ benchmark did not exercise selected authoring path",runtime.get("pose_source")))
        require(after["available"] and not after.get("device_lost",False),
                "no valid presented-frame view")
        require(transport1["playing"] and abs(float(transport1["fps"])-24.)<1e-6,
                ("clip ended mid-measurement",transport1))
        require((before.get("width"),before.get("height"))==
                (after.get("width"),after.get("height")),
                "benchmark viewport resolution changed")
        elapsed=t1-t0
        # display_frames only counts the ray traced (Rendered) display path.
        shown=int(after["frames_submitted"])-int(before["frames_submitted"])
        require(elapsed>0 and shown>0,"no actual frames presented")
        delta_timeline=int(transport1["frame"])-int(transport0["frame"])
        require(delta_timeline>0,"authored timeline did not advance")
        counters={}
        for key in ("frames_submitted","frames_consumed","stale_presents","slot_waits",
                    "resource_drains","blocking_seeds"):
            if key in before and key in after:
                delta=int(after[key])-int(before[key])
                counters[key]=delta if delta>=0 else None  # backend reset, not zero
        scopes=perf_summary(profile)
        return {"wall_seconds":elapsed,"presented_frames":shown,
                "actual_presented_fps":shown/elapsed,
                "timeline_seconds":k1-k0,"timeline_frames_advanced":delta_timeline,
                "timeline_advances_per_second":delta_timeline/(k1-k0),
                "telemetry_query_latencies_s":[lat0,lat1],
                "capture_enabled":True,"target_timeline_fps":24,
                "viewport_before":before,"viewport_after":after,
                "timeline_before":transport0,"timeline_after":transport1,
                "raster_counter_deltas":counters,"scopes":scopes,
                "runtime_playback_state":{k:runtime.get(k) for k in
                    ("pose_source","timeline_frame","cpu_skin_visible_meshes","cpu_skin_hidden_meshes",
                     "cpu_skin_deferred_meshes","cpu_skin_updated_meshes","effort_coefficients")},
                "captured_frame_probe":image,"profile_raw":profile}
    finally:
        call("timeline.pause")


def hiz_benchmark(ipc,actor,clip,asset,tick):
    """HIZ-1 same empty horse, fixed Material/camera/24fps/capture, three
    cases. The gate is actual presented FPS, the animation target is not FPS.
    """
    call=ipc.call
    was_capture=bool(call("viewport.status")["capture_enabled"])
    initial=call("timeline.transport")
    require(abs(float(initial["fps"])-24)<1e-6,
            ("HIZ-1 comparable probe requires 24 fps timeline",initial["fps"]))
    report={"baseline_board_fps":HIZ_BOARD_BASELINE_FPS.copy(),
            "baseline_conditions":"empty scene, Material, 24fps timeline, capture enabled",
            "baseline_frame_ms_board":130,"baseline_anim_ms_board":22,
            "baseline_rt_update_geometry_ms_board":17,
            "baseline_draw_ms_board":9,"baseline_source":"ANATOMY_WORK_PACKAGES.md HIZ-1",
            "fps_gate":20.0,"cases":{},"sample_policy":"no samples/IPC polling within timed windows"}
    call("viewport.set_shading",mode="material")
    call("viewport.set_presentation_tier",tier="fast_raster")
    call("viewport.capture",enabled=True)
    try:
        select_existing_authored(ipc,actor,clip)
        pose_state=selected_authored(ipc,actor,clip)
        ci=next(c for c in pose_state["clips"] if c["name"]==clip)
        clip_s=float(ci["duration"])/float(ci["ticks_per_second"])
        duration=min(4.0,clip_s-.95)
        # Hold a wide timeline range for 12 native gait cycles, to avoid
        # an unrelated short timeline stopping the benchmark early.
        call("timeline.set_range",start_frame=0,
             end_frame=max(1,int(math.ceil(clip_s*24))))
        require(duration>=2.5,("clip too short for bounded natural FPS measurement",clip_s))
        report["requested_window_s"]=duration
        report["camera"]=call("camera.get")
        status=call("viewport.status")
        require(status["shading"]=="material" and status["capture_enabled"],
                ("wrong benchmark viewport",status))
        report["viewport"]=status
        report["presentation_status"]=call("viewport.get_presentation_status")
        report["clip"]=clip
        report["clip_seconds"]=clip_s
        # No hair in speed comparison; HIZ baseline did not contain a groom.
        require(not call("hair.list"),"unexpected hair in fixed speed fixture")
        # Normal game default had no explicit legacy FleshSwing. Keep common
        # secondary profile enabled, face disabled, and avoid resetting it
        # inside measured windows. Cinematic baseline uses default effort .8.
        call("rig.face.set",character=actor,enabled=False)
        call("anim.physical.secondary",character=actor,swing={"enabled":False})
        for label,patch in (
                ("game",{"quality":"game","view":"skin","effort_multiplier":.8,
                         "swing":{"enabled":True,"amount":1.}}),
                ("cinematic",{"quality":"cinematic","view":"skin","effort_multiplier":.8,
                              "swing":{"enabled":True,"amount":1.}}),
                ("cinematic_effects_off",{"quality":"cinematic","view":"skin",
                                          "effort_multiplier":0.,
                                          "swing":{"enabled":False,"amount":0.}})):
            call("rig.anatomy.set",character=actor,**patch)
            call("anim.physical.secondary",character=actor,enabled=True)
            tick()  # exclude topology/quality switch from playback window
            selected_authored(ipc,actor,clip)
            state=call("rig.anatomy.get",character=actor)
            require(state["quality"]==patch["quality"],"wrong benchmark quality")
            require(call("camera.get")==report["camera"],"benchmark camera changed")
            obj=actor+"_Body" if patch["quality"]=="game" else mesh_names(state)["skin"]
            meshinfo=call("scene.object_info",name=obj)
            mask=call("scene.get_visible",name=obj)
            require(meshinfo["visible"] and mask["viewport_raster_visible"]>0 and
                    meshinfo["vertices"]>0 and meshinfo["triangles"]>0,
                    ("speed fixture horse is not actually visible",obj,meshinfo,mask))
            if patch["quality"]=="cinematic":
                require(meshinfo["vertices"]==len(asset["parts"]["skin"]["p0"]) and
                        meshinfo["triangles"]==len(asset["parts"]["skin"]["triangles"]),
                        ("speed fixture dense mesh changed",meshinfo))
            row={"settings":stable_settings(state),"runs":[],
                 "visible_mesh":meshinfo,"visible_mask":mask}
            for _ in range(2):
                row["runs"].append(hiz_run_once(ipc,actor,tick,duration))
            resolution=(row["runs"][0]["viewport_before"].get("width"),
                        row["runs"][0]["viewport_before"].get("height"))
            if "resolution" not in report:report["resolution"]=list(resolution)
            require(list(resolution)==report["resolution"] and all(
                (r["viewport_before"].get("width"),r["viewport_before"].get("height"))==resolution
                for r in row["runs"]),"benchmark resolution mismatch")
            row["actual_presented_fps"]=sum(r["presented_frames"] for r in row["runs"])/sum(
                r["wall_seconds"] for r in row["runs"])
            row["timeline_advances_per_second"]=sum(r["timeline_frames_advanced"] for r in row["runs"])/sum(
                r["timeline_seconds"] for r in row["runs"])
            row["speedup_vs_board"]=row["actual_presented_fps"]/HIZ_BOARD_BASELINE_FPS[label]
            if patch["quality"]=="cinematic":
                # Explicit CPU readback only AFTER performance counters, not
                # during them. Original independent Python parity unchanged.
                row["post_window_position_sample"]=sample_frame(ipc,actor,asset,
                                                               "HIZ_"+label+"_held")
            report["cases"][label]=row
            print("HIZ",label,round(row["actual_presented_fps"],3),
                  "actual displayed fps; timeline",round(row["timeline_advances_per_second"],3),flush=True)
        report["pass"]=report["cases"]["cinematic"]["actual_presented_fps"]>=report["fps_gate"]
        report["geometry_samples_pass"]=all(v["post_window_position_sample"]["pass"] and
            v["post_window_position_sample"]["cpu_samples_fresh"] is True
            for v in report["cases"].values() if "post_window_position_sample" in v)
        # Repeated static shape uploads or full CPU accumulation clears within
        # a warm stable Material window are a regression, not a speed win.
        report["steady_state_diagnostics"]={}
        for label,row in report["cases"].items():
            diagnostics=[]
            for run in row["runs"]:
                scopes=run["scopes"]
                diagnostics.append({key:scopes.get(key) for key in (
                    "accel.vulkan_shape.prepare","accel.vulkan_shape.static_upload",
                    "accel.vulkan_shape.record","accel.vulkan_shape.fallback","anim.authoring.pose",
                    "anim.authoring.secondary","anim.authoring.cpu_skin",
                    "anim.authoring.cpu_demand","render.cpu.accum_invalidate",
                    "render.cpu.accum_clear","accel.renderer.backend_geometry",
                    "anim.renderer.graph","anim.renderer.state","render.hair.upload",
                    "loop.throttle_sleep","loop.frame","loop.viewport_render",
                    "loop.scene_update","loop.timeline_post_update")})
            report["steady_state_diagnostics"][label]=diagnostics
        cine_runs=report["cases"]["cinematic"]["runs"]
        evidence=[]
        for run in cine_runs:
            scopes=run["scopes"]
            rt=run["runtime_playback_state"]
            record=scopes.get("accel.vulkan_shape.record")
            static=scopes.get("accel.vulkan_shape.static_upload")
            clear=scopes.get("render.cpu.accum_clear")
            fallback=scopes.get("accel.vulkan_shape.fallback")
            demand=scopes.get("anim.authoring.cpu_demand")
            evidence.append({
                "shape_record_calls":None if record is None else record["count"],
                "static_upload_calls":None if static is None else static["count"],
                "cpu_accum_clear_calls":None if clear is None else clear["count"],
                "shape_fallback_calls":None if fallback is None else fallback["count"],
                "cpu_demand_calls":None if demand is None else demand["count"],
                "cpu_skin_visible_meshes":rt.get("cpu_skin_visible_meshes"),
                "cpu_skin_hidden_meshes":rt.get("cpu_skin_hidden_meshes"),
                "cpu_skin_deferred_meshes":rt.get("cpu_skin_deferred_meshes"),
                "cpu_skin_updated_meshes":rt.get("cpu_skin_updated_meshes"),
                "no_observed_repeated_static_upload":static is None or static["count"]==0,
                "no_observed_cpu_accum_clear":clear is None or clear["count"]==0,
                "no_observed_shape_fallback":fallback is None or fallback["count"]==0,
                "no_observed_cpu_demand":demand is None or demand["count"]==0})
        report["optimization_evidence"]=evidence
        report["optimization_evidence_pass"]=all(
            item["shape_record_calls"] is not None and item["shape_record_calls"]>0 and
            item["no_observed_repeated_static_upload"] and item["no_observed_cpu_accum_clear"] and
            item["no_observed_shape_fallback"] and item["no_observed_cpu_demand"] and
            (item["cpu_skin_deferred_meshes"] or 0)>0 and
            item["cpu_skin_deferred_meshes"]==item["cpu_skin_visible_meshes"] and
            (item["cpu_skin_hidden_meshes"] or 0)>0 and
            item["cpu_skin_updated_meshes"]==0 for item in evidence)
        return report
    finally:
        call("timeline.pause")
        call("viewport.capture",enabled=was_capture)
        call("timeline.set_range",start_frame=int(initial["start_frame"]),
             end_frame=int(initial["end_frame"]))
        call("rig.anatomy.set",character=actor,quality="cinematic",view="skin",
             effort_multiplier=.8,swing={"enabled":True,"amount":1.})
        tick()


def hair_root_snapshot(ipc,actor,asset,groom,label,allow_cross=False):
    """Actual guide roots from hair.get vs exact posed skin triangles.
    GPU procedural children's coordinates are not exposed by this IPC.
    Read root points before the explicit CPU sample refresh; paused frame
    stays held. The expected full skin comes from independent baked data
    + that same frame's palette/effects, not from guide geometry.
    """
    from skin_contact import ExactNearest
    call=ipc.call
    start=call("rig.anatomy.get",character=actor)
    h=call("hair.get",name=groom,include_strands=True)
    state=call("rig.anatomy.get",character=actor,samples=True)
    if start["timeline_frame"]!=state["timeline_frame"]:
        if allow_cross:
            return {"label":label,"status":"FRAME_CROSSED","start_frame":start["timeline_frame"],
                    "end_frame":state["timeline_frame"]}
        require(False,"root sample crossed frames")
    skin=next(x for x in state["meshes"] if x["part"]=="skin")
    part=asset["parts"]["skin"]
    m=np.asarray(state["skin_matrices"],float).reshape(-1,3,4)
    coeff=np.asarray(state["effort_coefficients"],float)
    swing=np.asarray(state["swing_bind_weights"],float)
    abdomen=np.asarray(state["abdominal_channels"],float)
    scale=float(state["body_scale"])
    p=positions(part,m,coeff,swing,abdomen,scale)
    xf=np.asarray(skin["transform"],float).reshape(3,4)
    p=p@xf[:,:3].T+xf[:,3]
    root=np.asarray([s["points"][0] for s in h["strands"]],float)
    require(len(root)>0,"no actual guide root samples")
    q=ExactNearest(p,part["triangles"]).query(root)
    gap=np.asarray(q["distance"],float)*1000
    actual=np.asarray(skin["sample_world_positions"],float)
    ids=np.asarray(skin["sample_indices"],int)
    parity=gap_mm(actual,p[ids])
    return {"label":label,"status":"MEASURED_GUIDE_ROOTS","frame":int(state["timeline_frame"]),
            "cpu_samples_fresh":state.get("cpu_samples_fresh"),
            "pose_source":state.get("pose_source"),"guide_count":len(root),
            "guide_roots_m":root.tolist(),"p95_mm":float(np.quantile(gap,.95)),
            "max_mm":float(gap.max()),"over_0p3mm":int(np.sum(gap>.3)),
            "skin_python_sample_max_mm":parity,
            "pass":float(gap.max())<=.3 and parity<=.5 and
                   state.get("cpu_samples_fresh") is True}


def hiz_hair_roots(ipc,actor,asset,tick):
    """Small guide fixture AFTER the timed no-hair comparison. HIZ playback
    may defer CPU P; roots must still follow shape+palette. Test rest and
    actual selected roll after progressing, then remove the disposable groom.
    """
    call=ipc.call
    call("rig.set_mode",mode="scene")
    call("rig.set_pose_view",character=actor,mode="rest")
    tick()
    state=call("rig.anatomy.get",character=actor)
    mesh=next(x["name"] for x in state["meshes"] if x["part"]=="skin")
    groom=call("hair.create",mesh=mesh,name="HIZRootProbe",guide_count=128,
               children_per_guide=4,points_per_strand=4,length=.005,
               length_variation=.6,root_radius=.000045,tip_radius=.000018,
               use_mesh_map=False,use_bspline=True,subdivisions=0,
               use_dynamics=False,frizz=0.,force_influence=0.)["name"]
    out={}
    try:
        tick()
        a=hair_root_snapshot(ipc,actor,asset,groom,"rest")
        out["rest"]=a
        clip="HIZRoll"
        preview=selected_motion_clip(ipc,actor,"roll",clip)
        call("timeline.set_frame",frame=0);tick()
        active=[]
        try:
            call("timeline.play")
            time.sleep(min(.55,max(.25,float(preview["seconds"])*.2)))
            for _ in range(3):
                if not call("timeline.transport")["playing"]:break
                x=hair_root_snapshot(ipc,actor,asset,groom,
                                     "authored_roll_active",allow_cross=True)
                active.append(x)
                if x["status"]=="MEASURED_GUIDE_ROOTS":break
        finally:
            call("timeline.pause")
        out["active_attempts"]=active
        out["active_status"]=("MEASURED_SAME_FRAME" if any(
            x["status"]=="MEASURED_GUIDE_ROOTS" for x in active) else "NOT_OBSERVED_SAME_FRAME")
        tick()
        b=hair_root_snapshot(ipc,actor,asset,groom,"authored_roll_after_play")
        out["roll"]=b
        out["root_movement_max_mm"]=gap_mm(np.asarray(a["guide_roots_m"]),
                                           np.asarray(b["guide_roots_m"]))
        out["pass"]=(a["pass"] and b["pass"] and b["frame"]>0 and
                     b["pose_source"]=="authored_clip" and out["root_movement_max_mm"]>10 and
                     all(x["pass"] for x in active if x["status"]=="MEASURED_GUIDE_ROOTS"))
        out["gpu_child_root_readback"]="NOT_AVAILABLE; K-1A separate real GPU root fixture"
        return out
    finally:
        # This is a disposable empty-test groom only; remove any automatically
        # spawned companion groom as well, restoring no-hair test scene.
        for row in call("hair.list"):
            call("hair.remove",name=row["name"])
        call("rig.set_mode",mode="scene")
        call("rig.set_pose_view",character=actor,mode="rest")
        tick()

def live(path, confirm_empty, report):
    if not confirm_empty:
        raise ValueError("--live requires --confirm-empty-scene (disposable Studio scene)")
    from rt_ipc import RtIpc
    asset=read_asset(path.read_bytes())
    rig_contract(asset,"horse")
    ipc=RtIpc()
    call=ipc.call
    actor="M1CinematicHorse"
    created=False
    original=None
    result=report
    result.update(status="RUNNING_LIVE", package="M-1/M-1B/HIZ-1", pose_parity=[], visibility=[], negative={},
                  gpu={}, samples=[], failure=None)
    def tick():
        call("viewport.render_frames",count=3)
    def get(**kwargs):
        return call("rig.anatomy.get",character=actor,**kwargs)
    def set_(**kwargs):
        return call("rig.anatomy.set",character=actor,**kwargs)
    try:
        require(not call("scene.list_objects") and not call("rig.list_characters"),
                "Refusing a nonempty scene")
        original={"camera":call("camera.get"),"shading":call("viewport.status")["shading"],
                  "tier":call("viewport.get_presentation_status")["requested_tier"]}
        call("timeline.pause")
        made=call("rig.create_body",character=actor,body="horse",height=0.0)
        created=True
        original_names=tuple(x["mesh"] for x in made["meshes"])
        game_info=scene_inventory(ipc,original_names)
        game=get()
        require(game["quality"]=="game" and game["view"]=="skin" and
                abs(game["effort_multiplier"]-.8)<1e-6 and not game["loaded"] and
                game["swing"]=={"enabled":True,"amount":1.0},
                f"default game character changed: {game}")
        result["game_default"]=stable_settings(game)
        result["game_meshes"]=game_info
        fp=pose_fingerprint(ipc,actor)
        for bad in ({"quality":"wrong"}, {"view":"wrong"},
                    {"effort_multiplier":-1.0},{"effort_multiplier":2.1},
                    {"swing":{"amount":-1.0}}, {"swing":{"enabled":"bad"}}):
            result["negative"][json.dumps(bad)]=negative(
                ipc,"rig.anatomy.set",("invalid","cinematic_anatomy_"),
                character=actor,**bad)
            require(stable_settings(get())==stable_settings(game),"partial invalid update")
        # Existing active render backend must be Vulkan RT for real GPU costs.
        # The test does not install or change backend/device settings.
        call("camera.set_position",position=[3.6,1.75,2.65])
        call("camera.set_target",target=[0.0,1.0,0.05])
        call("rig.set_mode",mode="scene")  # pose view is refused while Pose mode is active
        call("rig.set_pose_view",character=actor,mode="rest")
        call("viewport.set_shading",mode="rendered")
        tick()
        result["gpu"]["game_memory"]=call("perf.get_gpu_memory")
        try:
            cost0=gpu_capture(ipc,"game")
            result["gpu"]["game_rt"]=cost0
        except Exception as exc:
            result["gpu"]["game_error"]=str(exc)
        cine=set_(quality="cinematic",view="skin",effort_multiplier=1.0,
                  swing={"enabled":True,"amount":1.0})
        require(cine["loaded"] and cine["quality"]=="cinematic",cine)
        require(cine["asset_bytes"]==asset["bytes"], "live asset bytes differ from tested file")
        names=mesh_names(cine)
        require(pose_fingerprint(ipc,actor)==fp,"gait/contacts changed with cinematic quality")
        result["pose_parity"].append("all three preview_motion requests exact")
        tick()
        result["gpu"]["cinematic_memory"]=call("perf.get_gpu_memory")
        try:
            cost1=gpu_capture(ipc,"cinematic")
            result["gpu"]["cinematic_rt"]=cost1
            if "game_rt" in result["gpu"]:
                cost0=result["gpu"]["game_rt"]
                require((cost0["width"],cost0["height"])==(cost1["width"],cost1["height"]),
                        "different GPU timing resolution")
                result["gpu"]["additional_rt_dispatch_ms"]=cost1["gpu_dispatch_mean_ms"]-cost0["gpu_dispatch_mean_ms"]
        except Exception as exc:
            result["gpu"]["cinematic_error"]=str(exc)
        g0=result["gpu"]["game_memory"];g1=result["gpu"]["cinematic_memory"]
        require(g0["vram_measured"] and g1["vram_measured"],"driver VRAM unavailable")
        result["gpu"]["additional_driver_vram_bytes"]=g1["vram_usage_bytes"]-g0["vram_usage_bytes"]
        result["gpu"]["additional_tracked_device_bytes"]=g1["tracked_device_local_bytes"]-g0["tracked_device_local_bytes"]
        # Verify actual visibility masks for every anatomy view across all
        # three render paths. Missing backend != visible zero; fail explicitly.
        modes={"skin":{"skin","eye"},"muscle":{"muscle","fascia","eye"},
               "bone":{"bone"},"xray":{"skin","muscle","bone","eye"}}
        for renderer,shading,tier,backend in (
                ("material","material","fast_raster","viewport_raster"),
                ("rayfusion","material","hybrid_rayfusion_rt","viewport_raster"),  # RayFusion draws the raster instances; viewport_rt stays 0 for every mesh
                ("vulkan_rt","rendered","full_vulkan_rt","render_rt")):
            status=call("viewport.set_presentation_tier",tier=tier)
            require(renderer=="vulkan_rt" or status["active_tier"]==tier,(  # Studio path traces through shading=rendered; the full tier is Player only
                    "tier unavailable", renderer,status))
            call("viewport.set_shading",mode=shading)
            tick()
            for view,expected in modes.items():
                set_(view=view)
                tick()
                info=visibility(ipc,names,expected,backend)
                material={}
                for part in ("skin","muscle"):
                    op=float(call("material.get",object_name=names[part],param="opacity"))
                    trans=float(call("material.get",object_name=names[part],param="transmission"))
                    want=(.12 if part=="skin" else .40) if view=="xray" else 1.
                    if abs(op-want)>1e-5 or abs(trans)>1e-5:  # report at the end, keep measuring
                        result.setdefault("material_failures",[]).append([renderer,view,part,op,trans])
                    material[part]={"opacity":op,"transmission":trans}
                result["visibility"].append({"renderer":renderer,"view":view,"masks":info,
                                             "material":material})
                if view=="skin":
                    result["samples"].append(sample_frame(ipc,actor,asset,renderer+"_rest_skin"))
            result["gpu"][renderer+"_host_telemetry"]=call("viewport.frame_telemetry")
        set_(view="skin")
        result["xray_material_restore"]=xray_material_restore(ipc,actor,names,tick)
        call("viewport.set_shading",mode="material")
        call("viewport.set_presentation_tier",tier="fast_raster")
        tick()
        result["samples"].append(sample_frame(ipc,actor,asset,"rest"))
        # Exact posed world matrix/foot contact fingerprint and shape response
        # with a real generated gait clip at fixed (paused) frames.
        call("rig.set_mode",mode="pose",character=actor)
        # 12 strides: one stride is under a second and freezes before playback is sampled.
        walk=call("rig.preview_motion",character=actor,motion="walk",cycles=12)
        clip="M1Walk"
        call("rig.create_motion_clip",character=actor,name=clip,motion="walk",cycles=12,
             rig_revision=walk["rig_revision"])
        call("rig.select_pose_clip",character=actor,clip=clip)
        call("rig.set_mode",mode="scene")
        call("rig.set_pose_view",character=actor,mode="animated")
        call("rig.set_mode",mode="pose",character=actor)
        for frame in (6,12,18):
            call("rig.set_pose_frame",frame=frame)
            tick()
            before=bones_fingerprint(ipc,actor)
            set_(effort_multiplier=0.0,swing={"enabled":False,"amount":0.0})
            tick()
            a=sample_frame(ipc,actor,asset,f"walk_frame{frame}_effort0_swing0")
            require(bones_fingerprint(ipc,actor)==before,
                    "effort/swing changed evaluated rig matrices")
            set_(effort_multiplier=2.0,swing={"enabled":True,"amount":2.0})
            tick()
            b=sample_frame(ipc,actor,asset,f"walk_frame{frame}_effort2_swing2")
            require(bones_fingerprint(ipc,actor)==before,
                    "effort/swing changed evaluated rig matrices")
            result["samples"].extend((a,b))
            result["pose_parity"].append(f"walk {frame}: exact bone world matrices")
        require(any(max(s["effort_coefficients"])>0 for s in result["samples"]),
                "no measured load/effort response")
        # Explicit selected clip path: never unselect it or switch to anim.play.
        call("rig.set_mode",mode="scene")
        set_(effort_multiplier=1.0,swing={"enabled":True,"amount":1.0})
        call("rig.set_pose_view",character=actor,mode="animated")
        authored=selected_cinematic_playback(ipc,actor,clip,asset,tick)
        result["selected_cinematic_playback"]=authored
        result["samples"].extend(authored["samples"])
        result["swing_and_abdomen_measured"]=(
            authored["swing_peak_mm"]>.01 and authored["abdomen_peak_mm"]>.01)
        game_authored=selected_game_playback(ipc,actor,clip,tick)
        result["selected_game_playback"]=game_authored
        result["hiz1"]=hiz_benchmark(ipc,actor,clip,asset,tick)
        result["samples"].extend(v["post_window_position_sample"]
            for v in result["hiz1"]["cases"].values() if "post_window_position_sample" in v)
        result["hiz1_hair_roots"]=hiz_hair_roots(ipc,actor,asset,tick)
        set_(quality="cinematic",view="skin")
        call("rig.set_mode",mode="scene")
        call("rig.set_pose_view",character=actor,mode="rest")
        set_(view="xray",effort_multiplier=.67,swing={"enabled":False,"amount":.43})
        persistent=stable_settings(get())
        # RTP only inside a disposable, isolated temporary directory.
        with TemporaryDirectory(prefix="rt_codex_m1_") as folder:
            project=Path(folder)/"cinematic_m1.rtp"
            script=Path(folder)/"m1_binding_probe.py"
            script.write_text(
                "import rt\n"
                f"a=rt.rig.anatomy_get({actor!r})\n"
                "assert a['quality']=='cinematic' and a['view']=='xray'\n"
                f"b=rt.rig.anatomy_set({actor!r},{{'effort_multiplier':0.61}})\n"
                "assert abs(b['effort_multiplier']-.61)<1e-6\n",encoding="utf8")
            call("script.run_file",path=str(script))
            require(abs(get()["effort_multiplier"]-.61)<1e-6,
                    "embedded Python binding didn't update canonical core")
            result["python_binding_canonical"]=True
            set_(effort_multiplier=.67)
            persistent=stable_settings(get())
            call("project.save",path=str(project))
            call("project.open",path=str(project))
            tick()
            reopened=get()
            require(stable_settings(reopened)==persistent and reopened["loaded"],
                    "cinematic state failed RTP roundtrip")
            result["roundtrip"]=stable_settings(reopened)
            reopened_names=mesh_names(reopened)
            reopened_xray=object_material_snapshot(ipc,reopened_names)
            default_materials=result["xray_material_restore"]["defaults"]
            for part in reopened_xray:
                want=.12 if part=="skin" else .40
                require(reopened_xray[part]["name"]!=default_materials[part]["name"] and
                        abs(reopened_xray[part]["opacity"]-want)<=1e-5 and
                        abs(reopened_xray[part]["transmission"])<=1e-5,
                        ("reopened xray material clone",part,reopened_xray[part]))
            set_(view="skin")
            tick()
            reopened_opaque=object_material_snapshot(ipc,reopened_names)
            for part in reopened_opaque:
                require_same_material(reopened_opaque[part],default_materials[part],
                                      "reopened xray->skin material restore")
            result["xray_roundtrip"]={"active_clones":reopened_xray,"restored":reopened_opaque}
            set_(quality="game",view="skin")
            tick()
            require(scene_inventory(ipc,original_names)==game_info,
                    "ordinary game meshes changed after cinematic->game")
            require(pose_fingerprint(ipc,actor)==fp,"ordinary gait changed after roundtrip")
            result["game_restored"]=True
            # Missing cinematic binary should be a specific refusal; no
            # mutation of the installed horse asset or user projects.
            missing="M1MissingAssetWolf"
            call("rig.create_body",character=missing,body="wolf",height=0.0)
            result["negative"]["missing_file"]=negative(
                ipc,"rig.anatomy.set",("cinematic_anatomy_file_missing","cinematic_anatomy_source_not_baked"),
                character=missing,quality="cinematic")
            # A role-preserving rename is legal, so the meshless rig then
            # fails only because it lacks a generated body. Deliberately
            # change one joint's rest translation (not uniform actor height).
            # Validation must catch a true geometric rig mismatch first.
            mismatch="M1MismatchedHorse"
            call("rig.set_mode",mode="scene")
            height=max(j[2][1] for j in asset["joints"])
            call("rig.create",character=mismatch,template_id="horse",height=height)
            call("rig.set_mode",mode="edit",character=mismatch)
            rows=call("rig.list_bones",character=mismatch)
            changed=next(r["name"] for r in rows if r["name"].endswith("_head"))
            call("rig.rename_bone",character=mismatch,bone=changed,name="m1_renamed_head")
            call("rig.set_mode",mode="scene")
            role=next(r["bone"] for r in call("rig.get_anatomy",character=mismatch)["roles"]
                      if r["role"]=="head")
            require(role.endswith("_m1_renamed_head"),"head role lost after valid rename")
            result["negative"]["renamed_role_still_valid_but_body_missing"]=negative(
                ipc,"rig.anatomy.set",("cinematic_anatomy_body_missing",),
                character=mismatch,quality="cinematic")
            call("rig.set_mode",mode="edit",character=mismatch)
            rest=next(r["local_rest_transform"] for r in call("rig.list_bones",character=mismatch)
                      if r["name"]==role)
            altered=list(rest);altered[3]+=.05
            call("rig.set_rest_transform",character=mismatch,bone=role,rest_transform=altered)
            call("rig.set_mode",mode="scene")
            result["negative"]["mismatched_rig"]=negative(
                ipc,"rig.anatomy.set",("cinematic_anatomy_rig_rest_mismatch",),
                character=mismatch,quality="cinematic")
            call("project.new")
            created=False
        require("additional_rt_dispatch_ms" in result["gpu"],
                "GPU RT timestamps not measured; see gpu errors")
        result["gpu_geometry_parity"]="NOT_DIRECTLY_MEASURED: explicit cpu_geometry_on_demand/freshness, no GPU readback"
        result["runtime_cpu_reference_status"]="PASS" if all(s["pass"] for s in result["samples"]) else "FAIL_OR_CPU_GEOMETRY_UNAVAILABLE"
        require(not result.get("material_failures"),("xray material",result.get("material_failures")))
        require(result["swing_and_abdomen_measured"],"no actual live swing/abdomen response")
        require(authored["all_authored_source"] and len(authored["authored_frames"])>=3,
                ("selected authored clip not actually advancing",authored["authored_frames"]))
        require(authored["load_range"]>1e-3 and authored["effort_peak"]>0,
                "authored foot load/effort frozen")
        require(authored["pause_nonzero"] and authored["pause_unchanged"] and
                authored["active_to_pause_same_frame_unchanged"] is not False,
                "paused cinematic swing advanced or reset")
        require(authored["pose_edit_unchanged"],
                "transient held pose edit advanced or reset the soft-body state")
        require(game_authored["all_authored_source"] and
                game_authored["limb_shape_peak"]>1e-5 and game_authored["belly_shape_peak"]>1e-5,
                "game FleshSwing did not update in authored clip")
        require(game_authored["paused_nonzero"] and game_authored["pause_unchanged"],
                "paused game FleshSwing advanced or reset")
        require(game_authored["actual_jaw_delta_deg"]>15,
                "actual game jaw did not respond in authored clip")
        require(max(game_authored["actual_secondary_tail_delta_deg"].values(),default=0)>.05,
                "actual game gallop tail secondary correction absent")
        require(all(s["pass"] for s in result["samples"]),
                "actual CPU world sample exceeds 0.5mm; GPU P may not have been read back")
        require(result["hiz1"]["pass"],
                ("HIZ-1 actual presented FPS <20",
                 result["hiz1"]["cases"]["cinematic"]["actual_presented_fps"]))
        require(result["hiz1"]["geometry_samples_pass"],"HIZ-1 deferred CPU position parity failed")
        require(result["hiz1"]["optimization_evidence_pass"],"HIZ-1 steady-state cache/CPU defer evidence missing or regressed")
        require(result["hiz1_hair_roots"]["pass"],"HIZ-1 actual guide roots not on posed skin")
        result["status"]="PASS_LIVE_HIZ1_CPU_POSITION_BACKEND_MASKS_GPU_COST"
    except Exception as exc:
        result["status"]="FAIL_OR_BLOCKED_LIVE"
        result["failure"]=str(exc)
        raise
    finally:
        if created:
            try:call("project.new")
            except Exception as exc:result["cleanup_error"]=str(exc)
        if original:
            try:
                call("viewport.set_presentation_tier",tier=original["tier"])
                call("viewport.set_shading",mode=original["shading"])
                call("camera.set_position",position=original["camera"]["position"])
                call("camera.set_target",target=original["camera"]["target"])
            except Exception as exc:result["restore_preview_error"]=str(exc)
        ipc.close()
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--offline",action="store_true")
    mode.add_argument("--live",action="store_true")
    parser.add_argument("--confirm-empty-scene",action="store_true")
    parser.add_argument("--asset",type=Path,default=DEFAULT)
    parser.add_argument("--report",type=Path,help="Optional JSON path")
    args=parser.parse_args()
    report={}
    rc=1
    try:
        if args.offline:
            report.update(offline(args.asset))
        else:
            live(args.asset,args.confirm_empty_scene,report)
        rc=0
    except Exception as exc:
        report.setdefault("status","FAIL")
        report.setdefault("failure",str(exc) or type(exc).__name__)
        print(type(exc).__name__+": "+str(exc),file=sys.stderr)
    finally:
        print(json.dumps(report,ensure_ascii=False,indent=2))
        if args.report is not None:
            args.report.parent.mkdir(parents=True,exist_ok=True)
            args.report.write_text(json.dumps(report,ensure_ascii=False,indent=2),"utf8")
    return rc


if __name__=="__main__":
    raise SystemExit(main())
