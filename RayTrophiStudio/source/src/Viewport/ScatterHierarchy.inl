// Included inside MeshletBuilder. Separate from v2 anchor chains: an upper
// cut replaces multiple complete lower cuts, never a subset of a child.
namespace {
struct CutNode {
    Index first = 0, count = 0, tris = 0;
    float center[3]{}, radius = 0, error = 0;
    std::vector<Index> children;
};

void enclose(CutNode& n, const float* center, float radius) {
    double d2 = 0;
    for (int k=0; k<3; ++k) {
        const double delta = double(n.center[k])-center[k];
        d2 += delta*delta;
    }
    n.radius = (std::max)(n.radius, std::nextafter(float(std::sqrt(d2)+radius), INFINITY));
}

// Rebuild adjacency on the actual frontier. Only oppositely oriented
// two-owner edges are candidates. Boundary IDs survive QEM compaction.
std::vector<std::vector<Index>> linksFor(const DagOutput& d, const std::vector<Index>& ids,
        const std::vector<CutNode>& nodes, const std::vector<Index>& front) {
    struct Edge { Index owner, other, start, uses; };
    std::unordered_map<std::uint64_t,Edge> edges;
    for (Index i=0; i<front.size(); ++i) {
        const auto& n = nodes[front[i]];
        for (Index j=0; j<n.count; ++j) {
            const auto& m = d.meshlets[n.first+j];
            for (Index t=0; t<3*m.triangleCount; t+=3) for (Index k=0; k<3; ++k) {
                const Index a = ids[cornerId(d,m,t+k)], b = ids[cornerId(d,m,t+(k+1)%3)];
                if (a == b) continue;
                const auto key = (std::uint64_t((std::min)(a,b))<<32) | (std::max)(a,b);
                auto& e = edges.try_emplace(key,Edge{i,UINT32_MAX,a,0}).first->second;
                if (++e.uses == 2 && e.start != a && e.owner != i &&
                    d.meshlets[nodes[front[e.owner]].first].matId == m.matId) e.other=i;
            }
        }
    }
    std::vector<std::vector<Index>> links(front.size());
    for (const auto& pair : edges) {
        const auto& e=pair.second;
        if (e.uses != 2 || e.other == UINT32_MAX) continue;
        links[e.owner].push_back(e.other);
        links[e.other].push_back(e.owner);
    }
    for (auto& row : links) {
        std::sort(row.begin(),row.end());
        row.erase(std::unique(row.begin(),row.end()),row.end());
    }
    return links;
}

// Check the actual compacted surface. Boundary endpoints must retain their
// original oriented edges. A new hole or a non-manifold edge vetoes the cut.
bool cutBoundary(const Layer& layer, const std::vector<Index>* remap,
                 std::vector<std::uint64_t>& border) {
    std::unordered_map<std::uint64_t,int> edges;
    for (std::size_t t=0;t<layer.indices.size();t+=3) {
        for (Index k=0;k<3;++k) {
            const auto a=layer.indices[t+k], b=layer.indices[t+(k+1)%3];
            const auto key=(std::uint64_t((std::min)(a,b))<<32) | (std::max)(a,b);
            int& direction=edges[key];
            const int sign=a<b ? 1 : -1;
            if (a==b || direction==sign || direction==2) return false;
            direction=direction ? 2 : sign;
        }
    }
    for (const auto& edge : edges) {
        if (edge.second==2) continue;
        Index a=Index(edge.first>>32), b=Index(edge.first);
        if (edge.second<0) std::swap(a,b);
        if (remap) {
            if (a>=remap->size() || b>=remap->size()) return false;
            a=(*remap)[a]; b=(*remap)[b];
            if (a==UINT32_MAX || b==UINT32_MAX) return false;
        }
        border.push_back((std::uint64_t(a)<<32)|b);
    }
    std::sort(border.begin(),border.end());
    return true;
}

bool reduceCut(DagOutput& d, std::vector<Index>& ids, const std::vector<CutNode>& nodes,
               Index level, CutNode& parent) {
    std::vector<Index> parts;
    float lo[3]{INFINITY,INFINITY,INFINITY}, hi[3]{-INFINITY,-INFINITY,-INFINITY};
    for (Index child : parent.children) {
        const auto& n = nodes[child];
        parent.error = (std::max)(parent.error,n.error);
        for (int k=0;k<3;++k) {
            lo[k]=(std::min)(lo[k],n.center[k]-n.radius);
            hi[k]=(std::max)(hi[k],n.center[k]+n.radius);
        }
        for (Index j=0;j<n.count;++j) parts.push_back(n.first+j);
    }
    for (int k=0;k<3;++k) parent.center[k]=0.5f*(lo[k]+hi[k]);
    for (Index child : parent.children) enclose(parent,nodes[child].center,nodes[child].radius);
    std::vector<Index> origin, boundary;
    const Layer src = extractRegion(d,ids,parts,&origin);
    const ScatterLodBuilder::Input in{src.positions.data(),src.normals.data(),
        src.uvs.empty()?nullptr:src.uvs.data(),src.matIds.empty()?nullptr:src.matIds.data(),
        src.positions.size()/3,src.indices.data(),src.indices.size()};
    Layer next;
    float residual=0;
    if (!ScatterLodSimplifier::simplify(in,0.5f,next,nullptr,&residual,&boundary) ||
        !std::isfinite(residual) || next.indices.empty() || next.indices.size()>=src.indices.size() ||
        boundary.size()!=next.positions.size()/3) return false;
    std::vector<std::uint64_t> originalBorder, reducedBorder;
    if (!cutBoundary(src,nullptr,originalBorder) || !cutBoundary(next,&boundary,reducedBorder) ||
        originalBorder!=reducedBorder) return false;
    parent.error += (std::max)({residual,0.001f*parent.radius,1e-6f});
    if (!std::isfinite(parent.error) || parent.error>0.1f*parent.radius) return false;
    const Index base=Index(ids.size());
    for (Index v : boundary) ids.push_back(v==UINT32_MAX ? Index(ids.size()) : origin[v]);
    d.positions.insert(d.positions.end(),next.positions.begin(),next.positions.end());
    d.normals.insert(d.normals.end(),next.normals.begin(),next.normals.end());
    d.uvs.insert(d.uvs.end(),next.uvs.begin(),next.uvs.end());
    d.matIds.insert(d.matIds.end(),next.matIds.begin(),next.matIds.end());
    parent.first=Index(d.meshlets.size());
    parent.tris=Index(next.indices.size()/3);
    parent.count=partitionLayer(next.positions.data(),in.matIds?next.matIds.data():nullptr,
        boundary.size(),next.indices.data(),next.indices.size(),base,level,parent.error,1e30f,d);
    for (Index j=0;j<parent.count;++j) {
        const auto& m=d.meshlets[parent.first+j];
        enclose(parent,m.boundCenter,m.boundRadius);
    }
    return parent.count>0;
}
} // namespace

bool buildScatterHierarchy(const ScatterLodBuilder::Input& in, Backend::ScatterCutData& result,
                           bool retainDraw, bool exact, std::string* why) {
    result = {};
    DagOutput d;
    if (in.vertexCount>750000 || (in.indices && in.indexCount>750000))
        return fail(why,"outside_probe_limits");
    if (!buildWithRegions(0,in,d,why)) return false;
    std::vector<Index> ids(in.vertexCount);
    // Sequential index buffers are also used for flat triangle streams.
    std::iota(ids.begin(),ids.end(),0u);
    if (!in.indices || (in.indexCount==in.vertexCount &&
                        std::equal(ids.begin(),ids.end(),in.indices))) ids=canonicalVertices(d);
    std::vector<CutNode> nodes(d.lod0Meshlets);
    std::vector<Index> front;
    for (Index i=0;i<d.lod0Meshlets;++i) {
        const auto& m=d.meshlets[i];
        auto& n=nodes[i];
        n.first=i; n.count=1; n.tris=m.triangleCount; n.radius=m.boundRadius;
        std::copy_n(m.boundCenter,3,n.center);
        front.push_back(i);
    }
    Index rounds=0;
    for (Index level=1;level<kMaxLevels;++level) {
        const auto links=linksFor(d,ids,nodes,front);
        std::vector<bool> visited(front.size());
        std::vector<Index> next;
        const auto before=nodes.size();
        for (Index seed=0;seed<front.size();++seed) {
            if (visited[seed]) continue;
            std::vector<Index> group{seed};
            visited[seed]=true;
            const unsigned limit=level==1 ? 8u : 4u;
            for (std::size_t j=0;j<group.size() && group.size()<limit;++j) {
                for (Index neighbor : links[group[j]]) {
                    if (visited[neighbor]) continue;
                    visited[neighbor]=true;
                    group.push_back(neighbor);
                    if (group.size()==limit) break;
                }
            }
            CutNode parent;
            for (Index j : group) parent.children.push_back(front[j]);
            if (group.size()>=(level==1 ? 4u : 2u) && reduceCut(d,ids,nodes,level,parent)) {
                next.push_back(Index(nodes.size()));
                nodes.push_back(std::move(parent));
            } else next.insert(next.end(),parent.children.begin(),parent.children.end());
        }
        if (nodes.size()==before) break;
        front.swap(next);
        rounds=level;
    }
    if (!rounds) return fail(why,"no_reduction");
    // Eight uints per node. Preorder skip links are forward only. Every
    // source leaf must be reached exactly once before publishing the table.
    std::vector<Index> table, order;
    std::vector<bool> seen(nodes.size());
    std::size_t covered=0;
    auto emit=[&](auto&& self,Index i)->bool {
        if (i>=nodes.size() || seen[i]) return false;
        seen[i]=true;
        const auto& n=nodes[i];
        if (!std::isfinite(n.radius) || !n.count || n.first+n.count>d.meshlets.size()) return false;
        const auto p=table.size();
        if (retainDraw) order.push_back(i);
        table.resize(p+8);
        std::memcpy(table.data()+p,n.center,12);
        std::memcpy(table.data()+p+3,&n.radius,4);
        std::memcpy(table.data()+p+4,&n.error,4);
        table[p+5]=n.tris;
        table[p+7]=n.first;
        if (n.children.empty()) covered+=n.tris;
        Index sum=0;
        for (Index child : n.children) {
            if (child>=i || nodes[child].error>=n.error || !self(self,child)) return false;
            sum+=nodes[child].tris;
        }
        table[p+6]=Index(table.size()/8);
        return n.children.empty() || sum>n.tris;
    };
    for (Index i : front) if (!emit(emit,i)) return fail(why,"invalid_tree");
    if (covered!=d.sourceTriangles || table.size()!=nodes.size()*8)
        return fail(why,"incomplete_tree");
    // Only one known material, no skinning or wind. The renderer also
    // checks live opacity/program state before using this optional buffer.
    const size_t vertices = d.positions.size()/3;
    if (retainDraw && exact) {
        // A node covers a contiguous DFS span of original leaf indices.
        // No vertex remapping: gl_VertexIndex still addresses the wind bake.
        result.geometry.reserve(covered*3);
        for (size_t j=0; j<order.size(); ++j) {
            const auto& n = nodes[order[j]];
            table[j*8+7] = Index(result.geometry.size());
            if (!n.children.empty()) continue;
            const auto& m = d.meshlets[n.first];
            for (Index t=0; t<3u*m.triangleCount; ++t) {
                const Index v = cornerId(d,m,t);
                if (v >= in.vertexCount) { result = {}; return fail(why,"leaf_vertex"); }
                result.geometry.push_back(v);
            }
        }
        if (result.geometry.size() != covered*3) { result = {}; return fail(why,"leaf_count"); }
        result.exact = true;
        result.vertices = Index(in.vertexCount);
    }
    if (retainDraw && !exact && vertices && vertices <= 1000000 &&
        d.normals.size() == vertices*3 && d.uvs.size() == vertices*2 &&
        d.matIds.size() == vertices && d.matIds.front() < 0x80000000u &&
        std::all_of(d.matIds.begin(), d.matIds.end(),
                    [&](Index id) { return id == d.matIds.front(); })) {
        std::vector<Index> data(vertices*9);
        std::memcpy(data.data(), d.positions.data(), vertices*12);
        std::memcpy(data.data()+vertices*3, d.normals.data(), vertices*12);
        std::memcpy(data.data()+vertices*6, d.matIds.data(), vertices*4);
        std::memcpy(data.data()+vertices*7, d.uvs.data(), vertices*8);
        bool complete = true;
        for (bool leaves : {true, false}) {
            for (size_t j=0; j<order.size(); ++j) {
                const auto& n = nodes[order[j]];
                if (n.children.empty() != leaves) continue;
                const size_t first = data.size();
                for (Index k=0; k<n.count; ++k) {
                    const auto& m = d.meshlets[n.first+k];
                    for (Index t=0; t<3u*m.triangleCount; ++t) {
                        const Index vertex = cornerId(d,m,t);
                        if (vertex >= (leaves ? in.vertexCount : vertices)) complete = false;
                        data.push_back(vertex);
                    }
                }
                if (data.size()-first != size_t(n.tris)*3) complete = false;
                table[j*8+7] = Index(first-vertices*9);
            }
            if (leaves && data.size()-vertices*9 != covered*3) complete = false;
        }
        if (complete) {
            result.vertices = Index(vertices);
            result.material = d.matIds.front();
            result.geometry.swap(data);
        }
    }
    result.words.swap(table);
    if (why) *why=std::to_string(rounds+1);
    return true;
}
