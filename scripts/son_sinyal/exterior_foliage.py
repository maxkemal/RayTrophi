"""Bake local PlantCatalog GLB prototypes into named flat RTP meshes and materials."""
from copy import deepcopy
import json
import struct
import cv2
import numpy as np
from build_scene import Mesh


def prototype(path, shared, blob, index):
    # Limited to these local, single-node, non-animated GLBs.
    raw = path.read_bytes()
    length, = struct.unpack_from("<I", raw, 12)
    doc = json.loads(raw[20:20+length])
    node, = doc["nodes"]
    assert not set(node).intersection({"matrix", "rotation", "skin", "translation"})
    scale = np.asarray(node.get("scale", [1,1,1]))
    data = memoryview(raw)[28+length:]
    mesh = Mesh("ss_ext_plant_"+str(index), (0., -48., 0.))
    mats = shared["materials"]["materials"]
    textures = shared["textures"]

    def attribute(idx, count):
        a = doc["accessors"][idx]
        v = doc["bufferViews"][a["bufferView"]]
        dtype = {5126:"<f4", 5125:"<u4", 5123:"<u2", 5121:"u1"}[a["componentType"]]
        assert "byteStride" not in v and "sparse" not in a
        start = v.get("byteOffset", 0)+a.get("byteOffset", 0)
        return np.frombuffer(data, dtype, a["count"]*count, start).reshape(-1,count)

    def texture(info, channel, slot):
        image = doc["images"][doc["textures"][info["index"]]["source"]]
        v = doc["bufferViews"][image["bufferView"]]
        start = v.get("byteOffset", 0)
        packed = data[start:start+v["byteLength"]]
        pixels = cv2.imdecode(np.frombuffer(packed, "u1"), -1)
        # The raster pass binds at most 32 texture pages. Nonstandard GLB extents
        # otherwise each compete for a different page (RT samples individual views).
        edge = 512 if max(pixels.shape[:2]) > 300 else 256
        if channel == "albedo" and pixels.shape[2] == 4:
            alpha = pixels[:,:,3:4].astype("f")/255.
            premul = cv2.resize(pixels[:,:,:3]*alpha, (edge,edge), interpolation=cv2.INTER_AREA)
            coverage = cv2.resize(alpha, (edge,edge), interpolation=cv2.INTER_AREA)
            rgb = premul/np.maximum(coverage[:,:,None], 1.e-6)
            # Extend leaf colours into transparent texels to avoid bright mip fringes.
            fringe = cv2.dilate(rgb, np.ones((5,5),np.uint8))
            rgb[coverage<.01] = fringe[coverage<.01]
            pixels = np.dstack((rgb, coverage*255)).clip(0,255).astype("uint8")
        else:
            pixels = cv2.resize(pixels, (edge,edge), interpolation=cv2.INTER_AREA)
        if channel == "albedo":
            opaque = pixels[pixels[:,:,3]>100,:3] if pixels.shape[2]==4 else pixels.reshape(-1,3)
            mat["albedo"] = ((opaque.mean(axis=0)[::-1]/255)**2.2).tolist()
        ext = ".png"
        ok, encoded = cv2.imencode(ext, pixels, [cv2.IMWRITE_PNG_COMPRESSION, 2])
        assert ok
        packed = encoded.tobytes()
        name = f"assets/station/verge_{slot}_{channel}{ext}"
        textures.append(dict(id=max(t["id"] for t in textures)+1, mode="embed", usage=channel,
                             original_name=name, format=ext, width=pixels.shape[1],
                             height=pixels.shape[0], offset=len(blob), size=len(packed)))
        blob.extend(packed)
        return dict(texture=name, color=[1.,1.,1.], intensity=1., alpha=1.)

    for prim in doc["meshes"][node["mesh"]]["primitives"]:
        material = doc["materials"][prim["material"]]
        slot = len(mats)
        mat = deepcopy(mats[6])
        mat.update(id=slot, name=f"R07 / {path.stem} / {slot}", albedo=[1.,1.,1.])
        mat["albedoProperty"] = texture(material["pbrMetallicRoughness"]["baseColorTexture"],
                                        "albedo", slot)
        mat["albedoProperty"]["color"] = mat["albedo"]
        if material.get("alphaMode") in ("BLEND", "MASK"):
            mat["alpha_cutout"] = True
            mat["opacityProperty"] = deepcopy(mat["albedoProperty"])
        if "normalTexture" in material:
            mat["normalProperty"] = texture(material["normalTexture"], "normal", slot)
            mat["normalStrength"] = .68
        mat["roughnessProperty"]["intensity"] = .83
        mat["metallicProperty"]["intensity"] = 0.
        mats.append(mat)
        attr = prim["attributes"]
        p = attribute(attr["POSITION"], 3)*scale
        n = attribute(attr["NORMAL"], 3)/scale
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1.e-10)
        uv = attribute(attr["TEXCOORD_0"], 2).copy()
        uv[:,1] = 1-uv[:,1]
        ix = attribute(prim["indices"], 1).ravel().astype(np.int64)
        mesh.indices.extend((ix+len(mesh.positions)).tolist())
        mesh.positions.extend(p.tolist())
        mesh.normals.extend(n.tolist())
        mesh.uv.extend(uv.tolist())
        mesh.material_ids.extend([slot]*len(p))
    shared["materials"]["material_count"] = len(mats)
    return mesh


def vegetation(assets, shared, blob, group):
    meshes = []
    for src in group["sources"]:
        path = assets/src.pop("asset_relative_path")
        mesh = prototype(path, shared, blob, len(meshes))
        src["name"] = mesh.name
        meshes.append(mesh)
    return meshes, [group]
