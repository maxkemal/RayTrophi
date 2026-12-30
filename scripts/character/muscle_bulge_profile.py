"""KAT-2B: group-specific smooth domes on the existing KAT-2 map.

This is a scalar, skin-facing effort-1 relief only. It never solves a new
volume, changes group areas, creates line grooves, or changes topology.
The map's existing piecewise-linear *signed curve fields* are transported
through the same Catmull-Clark sampling as the skin. Intrinsic distance is
used only to shape the inside of already authored regions, never to assign
a group. An isolated boundary approaches the unchanged skin with zero
height/zero tangent; neighboring domes naturally leave a valley.
"""
import numpy as np
from scipy.sparse import coo_matrix, diags, eye
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
import body_cage as bc

SIGMA_M = .025


def dense_signed_fields(model, rest, faces=None, mirror=None):
    """Existing signed-distance curves, sampled on the same CC skin.
    This is a transported scalar field, NOT a new anatomical map."""
    part = model.part
    p, raw, q, _ = bc.subdivide(model.map.p, part.fields,
                                 model.map.q.tolist())
    if p.shape != rest.shape or np.max(abs(p-rest)) > 2e-6:
        raise ValueError("KAT-2B expects the exact once-CC corrected rest skin")
    if faces is not None and not np.array_equal(np.asarray(q), faces):
        raise ValueError("KAT-2B dense topology differs from the archived skin")
    if mirror is None:
        _, mirror = cKDTree(rest).query(rest*[-1, 1, 1])
    # Symmetric fields before any region decision. Their sign/equality
    # boundaries are still those of the authored clipped region.
    return .5*(raw + raw[mirror])


def surface_graph(points, faces):
    """Physical lengths on the actual dense surface, not ambient XYZ bins."""
    q = np.asarray(faces, int)
    e = np.unique(np.sort(np.stack([q, np.roll(q, -1, axis=1)],
                                   axis=-1).reshape(-1, 2), axis=1), axis=0)
    a, b = e.T
    length = np.maximum(1e-6, np.linalg.norm(points[a]-points[b], axis=1))
    count = np.bincount(e.ravel(), minlength=len(points))
    # On a regular quad grid this is the standard physical 1/h^2 Laplacian.
    # Degree-normalized symmetric weights reduce density dependence on an
    # irregular grid. Diffusion time is in m^2, independent of tessellation.
    w = 4./(length*length*np.sqrt(count[a]*count[b]))
    diag = np.bincount(np.r_[a,b], weights=np.r_[w,w],
                       minlength=len(points))
    return a,b,length,w,diag


def contour_distance(margin, graph):
    """Geodesic distance INSIDE one fixed signed region to its interpolated
    zero contour. Each source edge is seeded at the signed zero crossing,
    rather than at the nearest owned vertex; no flood labels are created."""
    a,b,length,w,diag=graph
    ids=np.flatnonzero(margin>0)
    local=np.full(len(margin), -1, int);local[ids]=np.arange(len(ids))
    if not len(ids):
        return ids, np.empty(0), None, np.empty((0, 2), int)
    ia,ib=local[a],local[b]
    both=(ia>=0)&(ib>=0)
    edge_ab=np.c_[ia[both],ib[both]]
    # The signed contour point within each cut edge is shared by neighboring
    # regions. Distance from positive endpoint is its linear fraction.
    cross=(ia>=0)!=(ib>=0)
    ab=np.c_[a[cross],b[cross]]
    in_a=ia[cross]>=0
    inside_node=np.where(in_a,ab[:,0],ab[:,1])
    outside_node=np.where(in_a,ab[:,1],ab[:,0])
    frac=margin[inside_node]/np.maximum(
         margin[inside_node]-margin[outside_node],1e-15)
    seed_len=length[cross]*np.clip(frac,0.,1.)
    seed=np.full(len(ids),np.inf)
    np.minimum.at(seed,local[inside_node],seed_len)
    source=np.flatnonzero(np.isfinite(seed))
    if not len(source):
        raise ValueError("Region has no exposed signed boundary")
    # One added virtual vertex stores exact initial fractional edge
    # distances; Dijkstra is used only as a distance transform.
    k=len(ids)
    ii=np.r_[edge_ab[:,0],edge_ab[:,1],source,np.full(len(source),k)]
    jj=np.r_[edge_ab[:,1],edge_ab[:,0],np.full(len(source),k),source]
    distval=np.r_[length[both],length[both],np.maximum(seed[source],1e-10),
                  np.maximum(seed[source],1e-10)]
    g=coo_matrix((distval,(ii,jj)),shape=(k+1,k+1)).tocsr()
    d=dijkstra(g,indices=k,directed=False)[:-1]
    if not np.isfinite(d).all():
        raise ValueError("Region contains unsupported boundary-free component")
    # Dirichlet exterior: include weights of edges crossing the outline in
    # the diagonal while interior-only off-diagonals cannot cross it.
    lap=diags(diag[ids])-coo_matrix((np.r_[w[both],w[both]],
        (np.r_[edge_ab[:,0],edge_ab[:,1]],np.r_[edge_ab[:,1],edge_ab[:,0]])),
        shape=(k,k)).tocsr()
    return ids,d,lap,np.c_[inside_node,outside_node]


def path_coordinate(points,path):
    """Arc station on the existing anatomical attachment course.
    Extend the first/last tangent outside its deep endpoint to allow the
    skin-facing footprint to taper at its own actual two extremities."""
    path=np.asarray(path,float)
    if len(path)<2:
        # Fall back to the major axis of this *existing* support if the
        # optional attachment course is missing; not a new area.
        c=points-points.mean(0)
        _,_,v=np.linalg.svd(c,full_matrices=False)
        return c@v[0]
    a=path[:-1];v=np.diff(path,axis=0)
    length=np.linalg.norm(v,axis=1)
    valid=length>1e-7
    if not valid.any():
        return path_coordinate(points,np.zeros((0,3)))
    a=a[valid];v=v[valid];length=length[valid]
    arc=np.r_[0,np.cumsum(length)]
    delta=points[:,None,:]-a[None]
    t=np.einsum("nsi,si->ns",delta,v)/np.square(length)[None]
    tt=np.clip(t,0.,1.)
    nearest=a[None]+tt[:,:,None]*v[None]
    k=np.argmin(np.sum((points[:,None,:]-nearest)**2,axis=2),axis=1)
    j=np.arange(len(points));u=tt[j,k].copy()
    left=(k==0)&(t[j,k]<0);right=(k==len(a)-1)&(t[j,k]>1)
    u[left|right]=t[j[left|right],k[left|right]]
    return arc[k]+u*length[k]


def end_taper(points, patch_left, patch_right):
    """Both attachments use a zero-slope sin^2 taper along actual fibres."""
    out=np.zeros(len(points))
    for side,g in ((1,patch_left),(-1,patch_right)):
        ids=np.flatnonzero(points[:,0]*side>=-1e-9) if side==1 else np.flatnonzero(points[:,0]<-1e-9)
        if not len(ids):continue
        s=path_coordinate(points[ids],g["path"])
        span=float(s.max()-s.min())
        if span<1e-7:
            out[ids]=1.
        else:
            u=np.clip((s-s.min())/span,0.,1.)
            out[ids]=np.sin(np.pi*u)**2
    return out


def dome(d, taper, lap):
    """Unclipped rounded cross-section, heat-smoothed on the surface.
    The second factor explicitly restores a tangent, zero-height rim
    after filtering; the cos/sin cap and fibre envelope have no top
    plateau. Two implicit heat steps approximate a 25 mm Gaussian
    length scale (physical metric), robust on uneven surface sampling."""
    if not len(d) or d.max()<=1e-10:return np.zeros_like(d)
    dmax=float(d.max())
    cross=np.sin(.5*np.pi*np.clip(d/dmax,0,1))**2
    raw=cross*taper
    dt=.5*SIGMA_M**2/2.
    system=(eye(len(d),format="csr")+dt*lap).tocsc()
    filtered=spsolve(system,raw)
    filtered=spsolve(system,filtered)
    # Restore physical C1 zero-boundary behavior. Half-width is intrinsic,
    # but no >25 mm rim scale; a narrow muscle retains a center rather
    # than using an impossible >region width guard.
    rim=max(.001,min(SIGMA_M,.8*dmax))
    guard=np.sin(.5*np.pi*np.minimum(d/rim,1.))**2
    return np.maximum(filtered,0)*guard*taper


def bulge_profile(model, rest, faces, field):
    """Return (height_m, group_report) for EFFORT=1 ONLY.

    Height is the nonnegative muscle component prior to separate fascia,
    bone, skin/clearance and target-look masks. Group reports are JSON-safe
    and measure the real dense field, not the configured number alone.
    No additional negative groove is generated at isolated edges; two
    adjoining raised domes create a natural low interface.
    """
    rest=np.asarray(rest,float);faces=np.asarray(faces,int)
    mirror=np.asarray(field.get("mirror",cKDTree(rest).query(rest*[-1,1,1])[1]),int)
    raw=dense_signed_fields(model,rest,faces,mirror)
    graph=surface_graph(rest,faces)
    part=model.part;n=part.n_groups
    if raw.shape[1]!=n:raise ValueError("KAT-2 field and group IDs differ")
    targets=model.map.spec["appearance_relief"]["kat2b_peak_mm"]
    height=np.zeros(len(rest));group_report={}
    for j in range(n):
        left,right=part.patches[j],part.patches[j+n]
        name=left["id"]
        # Exact existing continuous equality partition on the original
        # field. No geodesic ownership, no new authored silhouette.
        other=np.max(np.delete(raw,j,axis=1),axis=1)
        margin=np.minimum(raw[:,j],.5*(raw[:,j]-other))
        ids,d,lap,cuts=contour_distance(margin,graph)
        target=float(targets[name])
        if not len(ids):
            group_report[name]=dict(target_mm=target,peak_mm=0.,
                positive_vertices=0,missing_support=True)
            continue
        taper=end_taper(rest[ids],left,right)
        profile=dome(d,taper,lap)
        v=np.zeros(len(rest));v[ids]=profile
        v=.5*(v+v[mirror])
        # Explicit hard zero exterior; symmetric source field ensures the
        # mask itself mirrors exactly. Guard already tends to zero tangent.
        v[margin<=0]=0.
        maxv=float(v.max())
        if maxv>1e-12:v*=target*.001/maxv
        height=np.maximum(height,v)
        # Adjacent boundary means the same cut's exterior belongs to a
        # different positive authored field, not a grey/unmapped region.
        adjacent=int(np.count_nonzero(other[cuts[:,1]]>0))
        near=d<.001
        l=rest[:,0]>=-1e-9;r=rest[:,0]<=1e-9
        group_report[name]=dict(target_mm=target,peak_mm=float(v.max()*1000),
            left_peak_mm=float(v[l].max()*1000),right_peak_mm=float(v[r].max()*1000),
            positive_vertices=int(np.count_nonzero(v>0)),
            support_vertices=int(len(ids)),physical_filter_sigma_mm=SIGMA_M*1000,
            max_intrinsic_radius_mm=float(d.max()*1000),
            cut_edges=len(cuts),neighbor_cut_edges=adjacent,
            isolated_cut_edges=int(len(cuts)-adjacent),
            within_1mm_edge_peak_mm=float(v[ids[near]].max()*1000) if near.any() else 0.,
            outside_peak_mm=float(v[margin<=0].max()*1000),
            mirror_error_mm=float(abs(v-v[mirror]).max()*1000),
            end_taper_min=float(taper.min()),end_taper_max=float(taper.max()))
    return height,group_report
