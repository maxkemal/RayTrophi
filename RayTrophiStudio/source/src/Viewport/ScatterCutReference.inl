// Included inside RasterGpuCull.cpp's anonymous namespace. The immutable
// preorder table stays valid until setMeshBindings drains the frame ring.
struct CutAudit {
    static constexpr uint32_t batch = 4096;
    static constexpr VkDeviceSize maskBytes = (8000000ull / 32 + batch) * 4;
    static constexpr VkDeviceSize bytes = 2 * maskBytes + batch * 64ull;
    uint32_t slot = UINT32_MAX, mesh = 0, first = 0, count = 0, table = 0;
    static constexpr VkDeviceSize commandBytes = (8192ull+4096ull)*20;
    uint32_t passes = 0;
    VkBufferCopy masks{};
    uint64_t tick = 0;
    size_t nextJob = 0;
};

float cutDot(const float* a, const float* b) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

float cutFloat(uint32_t bits) {
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

// Independent traversal: visit complete child ranges recursively instead of
// carrying a shader cursor across words. Invisible instances retain history.
void checkCut(const CutAudit& audit, const void* snapshot, const uint32_t* state,
              const GlobalsGPU& g, const float* bounds, uint32_t firstInstance, uint32_t total) {
    const uint32_t count = state[audit.table+1];
    const uint32_t* nodes = state + audit.table + 2;
    const uint32_t stride = (count+31)/32;
    const auto* before = static_cast<const uint32_t*>(snapshot);
    const auto* after = before + CutAudit::maskBytes/4;
    const auto* matrices = reinterpret_cast<const float*>(after + CutAudit::maskBytes/4);
    std::vector<uint32_t> expected(stride);
    uint32_t visible = 0, differences = 0;
    std::string detail;
    for (uint32_t k = 0; k < audit.count; ++k) {
        const uint32_t src = firstInstance + audit.first + k;
        const float* sphere = bounds + 4ull*src;
        bool inside = sphere[3] >= 0 && audit.mesh < g.meshCount;
        const float slack = sphere[3] + (std::max)(0.05f, sphere[3]*0.75f);
        for (int j = 0; inside && j < 6; ++j) {
            const float* plane = g.planes + 4*j;
            if (j != 4 && cutDot(plane, sphere) + plane[3] < -slack) inside = false;
        }
        const uint32_t* prior = before + k*stride;
        if (inside) {
            ++visible;
            std::fill(expected.begin(), expected.end(), 0u);
            const float* m = matrices + 16*k;
            float scaleSq = 0;
            for (int i = 0; i < 3; ++i) {
                float sum = 0;
                for (int j = 0; j < 3; ++j)
                    sum += std::abs(cutDot(m+4*i, m+4*j));
                scaleSq = (std::max)(scaleSq, sum);
            }
            const float scale = std::sqrt(scaleSq);
            auto visit = [&](auto&& self, uint32_t begin, uint32_t limit, int depth) -> bool {
                if (depth > 16) return false;
                for (uint32_t i = begin; i < limit;) {
                    const auto* n = nodes + 8*i;
                    const uint32_t end = n[6];
                    if (end <= i || end > limit) return false;
                    const uint32_t bit = 1u << (i%32);
                    bool take = end == i+1;
                    if (!take && g.lodPixelScale > 0 && scale > 0) {
                        float relative[3];
                        for (int j = 0; j < 3; ++j)
                            relative[j] = m[j]*cutFloat(n[0]) + m[j+4]*cutFloat(n[1])
                                + m[j+8]*cutFloat(n[2]) + (m[j+12]-g.cameraPos[j]);
                        const float z = cutDot(g.planes+16, relative) - scale*cutFloat(n[3]);
                        const float threshold = (prior[i/32] & bit) ? 1.f : 0.85f;
                        take = z > 0 && cutFloat(n[4])*scale*g.lodPixelScale <= z*threshold;
                    }
                    if (take) expected[i/32] |= bit;
                    else if (!self(self, i+1, end, depth+1)) return false;
                    i = end;
                }
                return true;
            };
            if (!visit(visit, 0, count, 0)) {
                SCENE_LOG_WARN("[ScatterCutCheck] invalid hierarchy mesh=" + std::to_string(audit.mesh));
                return;
            }
        }
        for (uint32_t w = 0; w < stride; ++w) {
            const uint32_t cpu = inside ? expected[w] : prior[w];
            const uint32_t gpu = after[k*stride+w];
            if (cpu == gpu) continue;
            if (differences++ == 0)
                detail = " src=" + std::to_string(src) + " word=" + std::to_string(w)
                    + " prior=" + std::to_string(prior[w]) + " cpu=" + std::to_string(cpu)
                    + " gpu=" + std::to_string(gpu);
        }
    }
    const std::string message = "[ScatterCutCheck] mesh=" + std::to_string(audit.mesh)
        + " first=" + std::to_string(audit.first) + " instances=" + std::to_string(audit.count)
        + " total=" + std::to_string(total) + " visible=" + std::to_string(visible) + " words=" + std::to_string(stride*audit.count)
        + " mismatched_words=" + std::to_string(differences) + detail;
    if (differences) { SCENE_LOG_WARN(message); }
    else { SCENE_LOG_INFO(message); }
}

// Check the post-cull commands against the selected bits, including zeroed
// slots, overflow recovery and a bijection onto compacted full transforms.
void checkRegionCommands(const CutAudit& a, const void* snapshot, const uint32_t* state,
                         uint32_t full, uint32_t elements, const uint32_t* map, bool indexed) {
    const auto* words = static_cast<const uint32_t*>(snapshot);
    const auto* masks = words + CutAudit::maskBytes/4;
    const auto* commands = words + CutAudit::bytes/4;
    const uint32_t count = state[a.table+1], width = (count+31)/32;
    const uint32_t stride = state[a.table-1];
    const bool paged = (map[0]&1u) != 0;
    const auto* status = map+12+count*4;
    uint32_t instances = 0, fallback = 0, errors = 0, triangles = 0;
    std::vector<bool> seen(a.count);
    struct Run { uint32_t first, length, vertex; };
    std::vector<Run> runs;
    for (uint32_t local=0; local<a.count; ++local) {
        const auto* block = commands + 5*stride*local;
        const auto* backup = commands+5*stride*a.count;
        runs.clear();
        bool missing = false;
        const uint32_t tag = status[local];
        const uint32_t relative = (tag&0x7fffffffu)-1;
        if (tag) {
            ++instances;
            if (relative >= full || relative >= a.count || seen[relative]) ++errors;
            else seen[relative] = true;
            const auto* visible = status+a.count+local*width;
            const auto* selected = masks+local*width;
            for (uint32_t w=0; w<width; ++w)
                if ((visible[w]&~selected[w]) != 0) ++errors;
            for (uint32_t i=0; i<count; ++i) {
                if (!(visible[i/32] & (1u<<(i%32)))) continue;
                const auto* p = map+12+i*4;
                if (p[0]==UINT32_MAX) { missing = true; continue; }
                if (!runs.empty() && runs.back().vertex==p[1] &&
                    runs.back().first+runs.back().length == p[0])
                    runs.back().length += p[2]&0x3fffffffu;
                else runs.push_back({p[0],p[2]&0x3fffffffu,p[1]});
            }
        }
        const bool restore = missing || runs.size()>stride;
        if (restore != ((tag&0x80000000u)!=0)) ++errors;
        if (restore) {
            ++fallback;
            runs.clear();
            if (!paged) runs.push_back({0,elements,0});
        }
        for (uint32_t j=0; j<stride+uint32_t(paged); ++j) {
            const bool last = j==stride;
            const auto* cmd = last ? backup+5*local : block+5*j;
            if (last ? restore : j<runs.size()) {
                const Run run = last ? Run{0,elements,0} : runs[j];
                if (cmd[0]!=run.length || cmd[1]!=1 || cmd[2]!=run.first ||
                    cmd[3]!=(last && !indexed ? relative : run.vertex) ||
                    cmd[4]!=(last && !indexed ? 0u : relative)) ++errors;
                triangles += cmd[0]/3;
            } else if (cmd[0] || cmd[1] || cmd[2] || cmd[3] || cmd[4]) ++errors;
        }
    }
    if (instances!=full || map[6]!=full || triangles!=map[1] || map[2]!=full*(elements/3) ||
        fallback!=map[3]+map[4]) ++errors;
    const auto msg = "[ScatterDrawCheck] mesh=" + std::to_string(a.mesh)
        + " passes=" + std::to_string(a.passes) + " instances=" + std::to_string(instances)
        + " triangles=" + std::to_string(triangles) + " original=" + std::to_string(map[2])
        + " overflow=" + std::to_string(map[3]) + " missing=" + std::to_string(map[4])
        + " culled=" + std::to_string(map[5]) + " paged=" + std::to_string(uint32_t(paged))
        + " errors=" + std::to_string(errors);
    if (errors) { SCENE_LOG_WARN(msg); }
    else { SCENE_LOG_INFO(msg); }
}
