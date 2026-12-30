"""Species profiles -> indexed rest meshes in rig metres. No renderer dependency."""
import base64
from copy import deepcopy
from itertools import product
import numpy as np


def primitive(row, grid=None):
    values = np.asarray(row, dtype=float)
    if values.ndim != 1 or not 6 <= len(values) <= 8 or not np.isfinite(values).all():
        raise ValueError("Expected an ellipsoid or tapered segment")
    origin = values[:3]
    if len(values) == 8:
        axis = values[4:7] - origin
        length2 = axis @ axis
        if min(values[3], values[7]) <= 0 or length2 < 1e-6:
            raise ValueError("Invalid segment")
        if grid is None:
            radius = max(values[3], values[7])
            return np.minimum(origin, values[4:7])-radius, np.maximum(origin, values[4:7])+radius
        local = [g-o for g, o in zip(grid, origin)]
        t = np.clip(sum(x*d for x, d in zip(local, axis)) / length2, 0, 1)
        return (np.sqrt(sum((x-t*d)**2 for x, d in zip(local, axis)))
                - values[3] - t*(values[7]-values[3]))
    radii = values[3:6]
    if radii.min() <= 0:
        raise ValueError("Invalid ellipsoid")
    a = np.radians(values[6] if len(values) == 7 else 0.)
    c, s = np.cos(a), np.sin(a)
    if grid is None:
        rx, ry, rz = radii
        half = np.array([rx, np.hypot(ry*c, rz*s), np.hypot(ry*s, rz*c)])
        return origin-half, origin+half
    x, y, z = (g-o for g, o in zip(grid, origin))
    return (np.sqrt((x/radii[0])**2 + ((c*y+s*z)/radii[1])**2
                    + ((c*z-s*y)/radii[2])**2) - 1.) * radii.min()


def surface(field, low, step, return_cells=False):
    # Surface nets: one vertex at the mean zero crossing of each active cell.
    inside = field < 0
    shape = np.array(field.shape)-1
    active = np.zeros(shape, bool)
    for corner in product((0, 1), repeat=3):
        view = tuple(slice(i, i+n) for i, n in zip(corner, shape))
        active |= inside[view] != inside[:-1, :-1, :-1]
    cells = np.argwhere(active)
    ids = np.full(shape, -1, dtype=np.int32)
    ids[tuple(cells.T)] = np.arange(len(cells))
    vertices = np.zeros_like(cells, dtype=float)
    counts = np.zeros(len(cells))
    faces = []
    for axis in range(3):
        i, j, k = np.roll(np.eye(3, dtype=int), -axis, axis=0)
        for shift in (0*i, j, k, j+k):
            start = cells + shift
            v = field[tuple(start.T)]
            w = field[tuple((start+i).T)]
            mask = (v < 0) != (w < 0)
            t = v[mask] / (v[mask] - w[mask])
            vertices[mask] += shift + t[:, None] * i
            counts[mask] += 1
        edge = np.argwhere(np.diff(inside, axis=axis))
        quad = np.stack([ids[tuple((edge-d).T)] for d in (0*i, j, j+k, k)], axis=1)
        reverse = ~inside[tuple(edge.T)]
        quad[reverse] = quad[reverse, ::-1]
        faces.extend((quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]))
    out = low + (cells + vertices/counts[:, None])*step, np.vstack(faces)
    return (*out,cells) if return_cells else out


def mesh(spec):
    step = float(spec["step"])
    if not np.isfinite(step) or step <= 0 or not spec["forms"]:
        raise ValueError("Invalid resolution or empty shape")
    bounds = np.array([primitive(row) for row in spec["forms"]])
    low, high = bounds[:, 0].min(0)-4*step, bounds[:, 1].max(0)+4*step
    if np.prod(np.ceil((high-low)/step)) > 4000000:
        raise ValueError("Grid too large")
    grid = np.ogrid[tuple(slice(a, b, step) for a, b in zip(low, high))]
    field = primitive(spec["forms"][0], grid)
    for row in spec["forms"][1:]:
        other = primitive(row, grid)
        width = 2.6 * step
        blend = np.maximum(width-np.abs(field-other), 0)
        field = np.minimum(field, other) - .25 * blend**2 / width
    for row in spec.get("cut", []):
        field = np.maximum(field, -primitive(row, grid))
    if spec.get("smooth"):
        from scipy.ndimage import gaussian_filter
        field = gaussian_filter(field, spec["smooth"])
    return surface(field, low, step)


def build(rig, profile):
    if profile["schema"] != "raytrophi.osteology.v1" or profile["units"] != "mm":
        raise ValueError("Unsupported anatomy profile")
    result = []
    groups = {g["id"] for g in profile["groups"]}
    seen = set()
    for spec in profile["bones"]:
        key = spec["id"]
        if key in seen or spec["group"] not in groups:
            raise ValueError(f"Invalid group or duplicate bone: {key}")
        seen.add(key)
        p, t = mesh(spec)
        if not len(p) or not len(t):
            raise ValueError(f"Empty geometry: {key}")
        for side in profile["sides"]:
            name = profile["roles"][spec["role"]].replace("{side}", side)
            joint = rig.names.index(name)
            flip = side == "right"
            points = rig.rest[name] + p * [-.001 if flip else .001, .001, .001]
            result.append(dict(id=key, name=spec["name"], side=side, joint=joint,
                               group=spec["group"], note=spec.get("note", ""),
                               points=points, triangles=t[:, ::-1] if flip else t))
    return result


def bind_guides(rig, profile, bones):
    # The authored point is a search hint. Store the nearest rest vertex and
    # follow the same rigid transform as the host bone, including mirrored sides.
    guides = deepcopy(profile.get("guides", []))
    lookup = {(b["side"], b["id"]): b for b in bones}
    for guide in guides:
        for key in ("start", "end"):
            host, *hint = guide[key]
            links = {}
            for side in profile["sides"]:
                bone = lookup[side, host]
                rest = rig.rest[rig.names[bone["joint"]]]
                target = rest + np.array(hint) * [-.001 if side == "right" else .001, .001, .001]
                idx = int(np.argmin(np.linalg.norm(bone["points"] - target, axis=1)))
                links[side] = dict(host=host, vertex=idx, joint=bone["joint"],
                                   point=bone["points"][idx].tolist())
            guide[key] = links
    return guides


def package(rig, profile, clips=None):
    def packed(array, dtype):
        return base64.b64encode(np.asarray(array, dtype).tobytes()).decode()

    bones = build(rig, profile)
    muscles = []
    if profile.get("muscles"):
        import anatomy_muscle
        bound = anatomy_muscle.bind_muscles(rig, profile, bones)
        muscles = anatomy_muscle.package_muscles(rig, bound, clips=clips)
    for bone in bones:
        points, triangles = bone.pop("points"), bone.pop("triangles")
        a, b, c = points[triangles].transpose(1, 0, 2)
        face = np.cross(b-a, c-a)
        normals = np.zeros_like(points)
        for col in triangles.T:
            np.add.at(normals, col, face)
        normals /= np.maximum(1e-12, np.linalg.norm(normals, axis=1, keepdims=True))
        bone.update(p=packed(points, "<f4"), n=packed(normals, "<f4"),
                    t=packed(triangles, "<u4"), centre=points.mean(axis=0).tolist(),
                    span=float(np.linalg.norm(np.ptp(points, axis=0))))
    return dict(label=profile["label"], groups=profile["groups"], bones=bones,
                muscles=muscles, sides=profile["sides"], camera=profile["camera"],
                region=profile["region"], landmarks=profile.get("landmarks", []),
                names=rig.names, roles=profile["roles"])


def build_structure_bones(rig, profile):
    """Hip/thigh review skeleton. Midline bones are single, not mirrored twins.
    The established whole-body drawing and skin consumer remain unchanged."""
    region=set(profile["muscle_structure"].get("bone_ids",["coxa","femur","patella","tibia","fibula","calcaneus","talus"]))
    scope={**profile,"bones":[b for b in profile["bones"] if b["id"] in region]}
    bones=build(rig,scope)
    for spec in profile["muscle_structure"]["axial_bones"]:
        points,tri=mesh(spec)
        joint=rig.names.index(spec["joint"])
        bones.append(dict(id=spec["id"],name=spec["name"],side="mid",joint=joint,
                          group="hip",points=rig.rest[spec["joint"]]+.001*points,
                          triangles=tri))
    return bones


def tetra_surface(field, low, step):
    """Topology-safe isosurface on a conforming six-tetrahedron lattice.
    Every crossing of a lattice edge has a single welded index. No ambiguous
    four-face edge of the one-vertex-per-cell surface-net representation.
    """
    field=np.asarray(field,float)
    shape=np.asarray(field.shape);size=field.size
    offsets=np.asarray(list(product((0,1),repeat=3)),int)
    signs=field<0
    active=np.zeros(tuple(shape-1),bool)
    base=signs[:-1,:-1,:-1]
    for o in offsets[1:]:
        active|=signs[tuple(slice(x,x+n-1) for x,n in zip(o,shape))]!=base
    cells=np.argwhere(active)
    if not len(cells):raise ValueError("Empty tetra surface")
    corners=np.ravel_multi_index((cells[:,None,:]+offsets).transpose(2,0,1),shape)
    flat=field.ravel();all_edges=[];orient=[]
    # Freudenthal split is face-compatible for every adjacent cube.
    from itertools import permutations
    for perm in permutations(range(3)):
        a=np.zeros(3,int);ids=[0]
        for ax in perm:
            a[ax]=1;ids.append(int(a@[4,2,1]))
        node=corners[:,ids]
        mask=np.sum((flat[node]<0)*(1<<np.arange(4)),axis=1)
        tet_pos=cells[:,None,:]+offsets[ids]
        for case in range(1,15):
            use=np.flatnonzero(mask==case)
            if not len(use):continue
            ins=[i for i in range(4) if case&(1<<i)]
            out=[i for i in range(4) if not case&(1<<i)]
            if len(ins)==1:
                e=[(ins[0],j) for j in out];tris=[e]
            elif len(out)==1:
                e=[(j,out[0]) for j in ins];tris=[e]
            else:
                a,b=ins;c,d=out
                # Four crossings in their quadrilateral cyclic order.
                e=[(a,c),(a,d),(b,d),(b,c)];tris=[[e[0],e[1],e[2]],[e[0],e[2],e[3]]]
            direction=tet_pos[use][:,out].mean(axis=1)-tet_pos[use][:,ins].mean(axis=1)
            for tri in tris:
                e=np.sort(node[use][:,np.asarray(tri)],axis=-1)
                all_edges.append(e[:,:,0]*size+e[:,:,1]);orient.append(direction)
    edge,inv=np.unique(np.concatenate(all_edges).ravel(),return_inverse=True)
    n0=edge//size;n1=edge%size;d0=flat[n0];d1=flat[n1]
    alpha=d0/(d0-d1)
    p0=np.array(np.unravel_index(n0,shape)).T;p1=np.array(np.unravel_index(n1,shape)).T
    p=np.asarray(low)+step*(p0+alpha[:,None]*(p1-p0))
    t=inv.reshape(-1,3)
    q=p[t];normal=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
    flip=np.einsum("ij,ij->i",normal,np.vstack(orient))<0
    t[flip]=t[flip,::-1]
    return p,t.astype(np.int32)
