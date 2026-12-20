"""Check library primitives, planting space and optional post-build Vulkan audit."""
from pathlib import Path
import argparse
import json
import re
import struct

ROOT = Path(__file__).resolve().parents[2] / "RayTrophiStudio"


def audit(lines, group, source, leaf, origin, bark=0):
    rows = {}
    for line in lines:
        if "[ScatterLibraryCheck]" not in line:
            continue
        item = dict(re.findall(r"(\w+)=([\w-]+)", line))
        if (int(item["group"]), int(item["source"])) != (group,source):
            continue
        path = item.pop("path")
        r = {k:int(v) for k,v in item.items()}
        assert r["valid"] and r["faces"] and r["origin"] == origin, line
        key = path,r["part"]
        assert rows.setdefault(key,r) == r, "Use a single project run"
    count = rows["raster",0]["parts"]
    assert count >= 2 and 0 <= leaf < count and len(rows)==count*2
    for part in range(count):
        a,b = rows["raster",part],rows["rt",part]
        assert a["parts"] == b["parts"] == count
        assert all(a[k]==b[k] for k in ("first","hash","faces")), (a,b)
    assert rows["rt",leaf]["nonOpaque"]==1, "Leaf BLAS cannot skip alpha tests"
    assert 0 <= bark < count and bark != leaf
    assert rows["rt",bark]["first"] != rows["rt",leaf]["first"], "Bark/leaf IDs collapsed"
    return count


def offline():
    base=ROOT/"source/src"
    source=(base/"Scene/FoliageAssetLibrary.cpp").read_text(encoding="utf8")
    assert "emitSingleFacadePerMesh = true" in source and "handle->parentMesh" in source
    assert 'pivot.at("mode") == "asset-origin"' in source
    for path in ["Scene/InstanceManager.cpp","UI/scene_ui_scatter.cpp"]:
        assert "if (source.asset_origin) mesh_center" in (base/path).read_text(encoding="utf8")
    assert "if (assetOrigin) s.base" in (base/"Viewport/FoliageWindBake.cpp").read_text(encoding="utf8")
    raster=(base/"Backend/VulkanViewportBackend.cpp").read_text(encoding="utf8")
    assert raster.index("ScatterLibraryRaster.inl") < raster.index(">= worldGroupCount) continue;") < raster.index("ensureScatterLodMeshes(meshKey, group")
    rt=(base/"Backend/VulkanBackend.cpp").read_text(encoding="utf8")
    assert "uploadTriangleMeshIndexed(mesh.get(), meshKey, true)" in rt
    assert "vi.materialIndex = entry.material" in rt
    # Asymmetric crown and buried roots. Both primitive transforms share one pivot.
    points=[(0,0,0),(-1,-2,-2),(7,8,4)]
    lo,hi=zip(*[(min(x),max(x)) for x in zip(*points)])
    bottom=((lo[0]+hi[0])/2,lo[1],(lo[2]+hi[2])/2)
    assert bottom==(3,-2,1) and bottom!=points[0]
    rows=[f"[ScatterLibraryCheck] path={path} group=1 source=0 part={i} parts=2 "
          f"faces=240 first={7+i} hash={50+i} nonOpaque={i} origin=1 valid=1"
          for path in ("raster","rt") for i in range(2)]
    assert audit(rows,1,0,1,True)==2
    for before,after in [("nonOpaque=1","nonOpaque=0"),("first=8","first=7"),
                         ("origin=1","origin=0"),("hash=51","hash=0")]:
        bad=[x.replace(before,after) if ("rt " in x or before=="first=8") else x for x in rows]
        try:
            audit(bad,1,0,1,True)
        except AssertionError:
            continue
        raise AssertionError(before)
    print("PASS assembly wiring and synthetic material, pivot and opacity logs")


def scan():
    paths=list((ROOT/"assets/vegetation").rglob("*.glb"))
    mixed=masked=0
    for path in paths:
        with path.open("rb") as f:
            magic,version,size,n,kind=struct.unpack("<4sIII4s",f.read(20))
            assert magic==b"glTF" and version==2 and kind==b"JSON" and n<=size-20
            doc=json.loads(f.read(n))
        mats={p["material"] for mesh in doc.get("meshes",[]) for p in mesh["primitives"]
              if "material" in p}
        if len(mats)>1:
            mixed+=1
            if any(doc["materials"][m].get("alphaMode")=="MASK" for m in mats):
                masked+=1
                if masked==1:
                    print("Fixture candidate",path.name)
    print("GLB metadata only:",len(paths),"multi-material",mixed,"including MASK",masked)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log",type=Path)
    parser.add_argument("--group",type=int)
    parser.add_argument("--source",type=int,default=0)
    parser.add_argument("--bark-part",type=int,default=0)
    parser.add_argument("--leaf-part",type=int)
    parser.add_argument("--asset-origin",action="store_true")
    args=parser.parse_args()
    offline()
    scan()
    if args.log:
        if args.group is None or args.leaf_part is None:
            parser.error("--log requires --group and --leaf-part")
        with args.log.open(encoding="utf8",errors="replace") as f:
            print("PASS registered primitive count",audit(f,args.group,args.source,args.leaf_part,args.asset_origin,args.bark_part))
