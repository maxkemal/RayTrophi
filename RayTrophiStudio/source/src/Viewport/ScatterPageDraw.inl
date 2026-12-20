// Inside RasterGpuCull::Impl. Slot-local maps live after GlobalsGPU.
// Bindings rebuild only after draining the ring. Never replace a live arena.
    struct Region {
        VulkanRT::BufferHandle geometry{};
        RegionDraw draw{};
        uint32_t table = 0, map = 0, nodes = 0;
        std::shared_ptr<const Streaming::Pages::Manifest> asset;
        std::vector<uint32_t> slots, shadowGroups;
        std::vector<uint8_t> depths;
        bool shadowDemand = false;
        std::array<uint32_t,kSlotCount> passes{}, saved{};
    };
    bool regionShader = false, regionCommands = false, regionActive = false;
    std::vector<Region> regions;
    uint32_t mapBytes = 0;
    uint32_t mapCursor = 0;
    std::unique_ptr<Streaming::Pages::Pool> pool;
    Streaming::Pages::Telemetry telemetry;
    Streaming::Pages::Config settings;
    VulkanRT::BufferHandle arena{};
    uint32_t* arenaMap = nullptr;
    uint32_t arenaVertices = 0, slotVertices = 0;
    uint64_t geometryBytes = 0, geometryLimit = 0;
    uint32_t reportTick = 0;
    uint64_t reservedStaging = 0, reservedGeometry = 0;
    std::array<bool,kSlotCount> submitted{};
    std::array<GlobalsGPU,kSlotCount> previousView{};

    uint32_t* pageMap(uint32_t s) {
        return static_cast<uint32_t*>(globalsMapped[s])+sizeof(GlobalsGPU)/4;
    }

    void clearRegions() {
        for (auto& region : regions)
            if (region.geometry.buffer) device->destroyBuffer(region.geometry);
        regions.clear();
        if (arenaMap) device->unmapBuffer(arena);
        if (arena.buffer) device->destroyBuffer(arena);
        arenaMap = nullptr;
        arena = {};
        arenaVertices = slotVertices = mapCursor = 0;
        if (reservedGeometry || reservedStaging)
            Streaming::Pages::accountArena(reservedStaging,reservedGeometry,false);
        reservedStaging = reservedGeometry = 0;
        geometryBytes = geometryLimit = 0;
        reportTick = 0;
        if (pool) pool->reset(65536,0,0);
        regionActive = false;
        submitted.fill(false);
        previousView = {};
        telemetry = {};
    }

    void beginPages(const std::vector<const ScatterCutData*>& cuts) {
        namespace P = Streaming::Pages;
        settings = P::config();
        P::applied(settings);
        geometryLimit = uint64_t(settings.enabled ? settings.vramMiB : 64u)<<20;
        if (settings.enabled) {
            const auto caps = P::budgetCaps();
            geometryLimit = caps.enabled ? (std::min)(geometryLimit,caps.vramBytes) : 0;
        }
        if (!settings.enabled) return;
        if (!regionCommands) { telemetry.reason = "indirect_or_shader_unavailable"; return; }
        const uint32_t bytes = settings.pageKiB*1024;
        // Reserve roots plus a bounded working set of detail groups.
        // Shared meshes only contribute once. A missing detail group
        // still uses the complete source mesh until its upload retires.
        uint64_t wanted = 0;
        std::vector<uint64_t> keys;
        for (const auto* cut : cuts) {
            if (!cut || !cut->pages || cut->pages->pageBytes != bytes) continue;
            const auto key = cut->pages->key;
            if (std::find(keys.begin(),keys.end(),key) != keys.end()) continue;
            keys.push_back(key);
            uint64_t detail = 0, largest = 0;
            for (const auto& group : cut->pages->groups) {
                if (group.root) wanted += group.slots;
                else {
                    detail += group.slots;
                    largest = (std::max)(largest,uint64_t(group.slots));
                }
            }
            // Keep room for concurrent old and new cuts during camera motion.
            wanted += (std::min)(detail,(std::max)(2*largest,(detail+1)/2));
        }
        if (!wanted) { telemetry.reason = "no_compatible_page_manifest"; return; }
        const auto caps = P::budgetCaps();
        const uint64_t vram = geometryLimit;
        const uint64_t ram = (std::min)(uint64_t(settings.ramMiB)<<20, caps.ramBytes);
        const uint32_t slots = uint32_t((std::min)(wanted,vram/bytes));
        if (!caps.enabled || !slots || ram < bytes) { telemetry.reason = "cell_budget"; return; }
        VulkanRT::BufferCreateInfo info{};
        info.size = uint64_t(slots)*bytes;
        info.usage = VulkanRT::BufferUsage::VERTEX | VulkanRT::BufferUsage::INDEX;
        info.location = VulkanRT::MemoryLocation::CPU_TO_GPU;
        info.category = VulkanRT::VramCategory::Geometry;
        arena = device->createBuffer(info);
        if (arena.buffer) arenaMap = static_cast<uint32_t*>(device->mapBuffer(arena));
        if (!arenaMap) { telemetry.reason = "page_arena_allocation"; return; }
        if (!pool) pool = std::make_unique<P::Pool>();
        reservedStaging = (std::min)(ram,info.size);
        pool->reset(bytes,slots,reservedStaging);
        slotVertices = bytes/64u;
        arenaVertices = slots*slotVertices;
        geometryBytes = arena.size;
        telemetry.generation = pool->stats().generation;
    }

    // Split an independently verified group into matching planar ranges.
    // Host-coherent memory is published by queue submission after all five
    // copies. Pool::lookup protects each referenced run with a reader bit.
    bool uploadPage(uint32_t slot, const std::vector<uint32_t>& src) {
        const size_t cap = src.size()/16u;
        const size_t base = size_t(slot)*slotVertices;
        if (!arenaMap || !cap || cap*16u != src.size() || base+cap > arenaVertices) return false;
        for (auto pair : {std::pair<size_t,size_t>{0,3},{3,3},{6,1},{7,2},{9,7}}) {
            const auto offset = pair.first, width = pair.second;
            std::memcpy(arenaMap+offset*arenaVertices+base*width,
                        src.data()+offset*cap,cap*width*4);
        }
        uploadBytes += src.size()*4;
        return true;
    }

    bool installRegion(uint32_t mesh, const ScatterCutData& cut, uint32_t table,
                       uint64_t& remainingBytes) {
        const auto& b = bindings[mesh];
        const bool paged = bool(cut.pages);
        const uint64_t bytes = cut.geometry.size()*4ull;
        if (!cut.drawable() || (!cut.exact && b.windGroup != kNoSlot) ||
            b.drawSlot >= drawSlotCapacity || b.instanceCount > CutAudit::batch ||
            b.outCapacity < b.instanceCount || uint64_t(b.outBase)+b.instanceCount > outCapacity ||
            b.elementCount != 3ull*b.trianglesPerInstance) return false;
        const uint32_t stride = (std::min)(32u,bandLimit/b.instanceCount);
        const uint32_t count = stride*b.instanceCount;
        const uint32_t extra = paged ? b.instanceCount : 0;
        const uint32_t nodes = uint32_t(cut.words.size()/8);
        const uint64_t end = uint64_t(mapCursor)+12+4*nodes+
            b.instanceCount*(1+2*((nodes+31)/32));
        if (stride < 2 || count+extra > 12288u ||
            (uint64_t(usedCommands)+count+extra)*kCommandStride > cmds.size ||
            end*4 > mapBytes) return false;
        auto& region = regions[mesh];
        if (paged) {
            if (!arenaMap || !pool || cut.pages->nodes.size()!=nodes ||
                !pool->add(cut.pages)) {
                ++telemetry.fallbacks;
                if (telemetry.reason.empty()) telemetry.reason = "root_budget_or_format";
                return false;
            }
            region.asset = cut.pages;
            region.slots.resize(cut.pages->groups.size(),UINT32_MAX);
            ++telemetry.assets;
        } else {
            if (!cut.vertices || bytes > remainingBytes ||
                cut.geometry.size() < (cut.exact ? 0ull : 9ull*cut.vertices)+b.elementCount)
                return false;
            VulkanRT::BufferCreateInfo info{};
            info.size = bytes;
            info.usage = VulkanRT::BufferUsage::VERTEX | VulkanRT::BufferUsage::INDEX;
            info.location = VulkanRT::MemoryLocation::CPU_TO_GPU;
            info.category = VulkanRT::VramCategory::Geometry;
            info.initialData = cut.geometry.data();
            region.geometry = device->createBuffer(info);
            if (!region.geometry.buffer) return false;
            remainingBytes -= bytes;
            geometryBytes += bytes;
        }
        // Root-depth histogram and a bounded prefetch set for shadow casters.
        std::vector<uint32_t> ancestors;
        std::vector<bool> wanted(region.slots.size());
        for (uint32_t i=0;i<nodes;++i) {
            while (!ancestors.empty() && ancestors.back()<=i) ancestors.pop_back();
            region.depths.push_back(uint8_t((std::min)(ancestors.size(),size_t(2))));
            if (paged && ancestors.size()==1) {
                const auto group = cut.pages->nodes[i].group;
                if (!wanted[group]) {
                    region.shadowGroups.push_back(group);
                    wanted[group] = true;
                }
            }
            const uint32_t after = cut.words[i*8+6];
            if (after>i+1) ancestors.push_back(after);
        }
        region.table = table;
        region.map = mapCursor;
        region.nodes = nodes;
        region.draw = {paged ? arena.buffer : region.geometry.buffer,commandOffset(usedCommands),
                       count,paged ? arenaVertices : cut.vertices,cut.material,extra,cut.exact};
        auto* data = static_cast<uint32_t*>(stateMapped);
        data[table-3] = mapCursor;
        data[table-2] = usedCommands;
        data[table-1] = stride;
        mapCursor = uint32_t(end);
        usedCommands += count+extra;
        regionActive = true;
        SCENE_LOG_INFO("[ScatterDraw] prepared mesh=" + std::to_string(mesh)
            + " stride=" + std::to_string(stride) + " commands=" + std::to_string(count)
            + " mode=" + (paged ? "pages" : (cut.exact ? "source" : "resident")));
        return true;
    }

    void commitPages() {
        if (settings.enabled) {
            reservedGeometry = geometryBytes;
            Streaming::Pages::accountArena(reservedStaging,reservedGeometry,true);
        }
        publishPages();
    }

    void publishPages() {
        if (pool && arenaMap) {
            const auto p = pool->stats();
            telemetry.requests = p.requests;
            telemetry.hits = p.hits;
            telemetry.resident = p.residentGroups;
            telemetry.pinned = p.rootSlots;
            telemetry.evictions = p.evictions;
            telemetry.pending = p.pendingGroups;
            telemetry.pendingEvictions = p.pendingEvictions;
            telemetry.failures = p.failures;
            telemetry.readBytes = p.readBytes;
            telemetry.ioLatencyUs = p.readLatencyUs;
            telemetry.poolOverflows = p.overflows;
            telemetry.usedSlots = p.usedSlots;
            telemetry.capacitySlots = p.capacity;
            telemetry.uploadedBytes = p.uploadedBytes;
            telemetry.ramBytes = p.ramBytes;
            telemetry.peakRamBytes = p.peakRamBytes;
            telemetry.reloads = p.reloads;
            if (p.failures) telemetry.reason = "page_io_or_upload";
        }
        telemetry.vramBytes = geometryBytes;
        // The device ledger is process-wide. Sample infrequently; never sum
        // its geometry category a second time with our arena.
        if (settings.enabled && reportTick++%120u==0u) {
            const auto report = device->vramAllocationReport();
            const auto bytes = [&](VulkanRT::VramCategory category) {
                const auto& usage = report.categories[static_cast<size_t>(category)];
                return usage.hostBytes + usage.deviceLocalBytes;
            };
            telemetry.asBytes = bytes(VulkanRT::VramCategory::AccelStruct);
            telemetry.scratchBytes = bytes(VulkanRT::VramCategory::Scratch);
            telemetry.peakTrackedBytes = (std::max)(telemetry.peakTrackedBytes,
                report.deviceLocalBytes + report.hostBytes + telemetry.ramBytes);
        }
        Streaming::Pages::publish(telemetry);
    }

    // Called only after the slot fence and before its bounds are overwritten.
    void retirePages(uint32_t s) {
        if (!submitted[s]) return;
        submitted[s] = false;
        if (arenaMap) pool->retire(s);
        for (const auto& job : cutJobs) {
            auto& r = regions[job.mesh];
            if (!r.table) continue;
            r.saved[s] = 0;
            if (!(r.passes[s]&2u)) continue;
            r.passes[s] = 0;
            const auto* m = pageMap(s)+r.map;
            if (m[1]<=m[2]) r.saved[s] = m[2]-m[1];
            telemetry.triangles += m[1];
            telemetry.original += m[2];
            telemetry.overflows += m[3];
            telemetry.missing += m[4];
            telemetry.fallbacks += m[3]+m[4];
            telemetry.culled += m[5];
            telemetry.level0 += m[8];
            telemetry.level1 += m[9];
            telemetry.level2Plus += m[10];
            if (!r.asset || !m[6]) continue;
            const auto& b = bindings[job.mesh];
            const uint32_t nearLocal = m[7]&65535u;
            uint32_t bias = 0;
            if (nearLocal < b.instanceCount) {
                const auto* xyz = static_cast<const float*>(boundsMapped[s])+4ull*(b.firstInstance+nearLocal);
                bias = Streaming::Pages::cellPriority(xyz[0],xyz[2]);
            }
            // Keep one highest-priority request per group, even across instances.
            std::fill(r.slots.begin(),r.slots.end(),0u);
            for (uint32_t i=0;i<r.nodes;++i) {
                auto& priority = r.slots[r.asset->nodes[i].group];
                priority = (std::max)(priority,m[12+i*4+3]);
            }
            for (uint32_t i=0;i<r.slots.size();++i)
                if (r.slots[i]) pool->request(r.asset->key,i,65536u+bias+r.slots[i]);
        }
        publishPages();
    }

    void preparePages(uint32_t s) {
        if (!regionActive) return;
        if (arenaMap) {
            const auto live = Streaming::Pages::config();
            // Light-volume selection is independent of camera visibility.
            // Low priority can fill free space, never preempt current raster requests.
            for (const auto& job : cutJobs) {
                auto& r = regions[job.mesh];
                if (!r.asset || !r.shadowDemand) continue;
                r.shadowDemand = false;
                for (uint32_t group : r.shadowGroups) {
                    pool->request(r.asset->key,group,1u);
                    ++telemetry.shadowRequests;
                }
            }
            pool->pump(live.reads,live.uploads,[this](uint32_t slot,const auto& src) {
                return uploadPage(slot,src);
            });
        }
        const auto& g = *static_cast<const GlobalsGPU*>(globalsMapped[s]);
        const auto& prev = previousView[s];
        const bool stable = (g.hiZEnabled&1u) && (prev.hiZEnabled&1u) &&
            !std::memcmp(g.planes,prev.planes,sizeof(g.planes)) &&
            !std::memcmp(g.cameraPos,prev.cameraPos,sizeof(g.cameraPos)) &&
            !std::memcmp(g.hiZPrevViewProj,prev.hiZPrevViewProj,sizeof(g.hiZPrevViewProj)) &&
            !std::memcmp(g.hiZParams,prev.hiZParams,sizeof(g.hiZParams));
        previousView[s] = g;
        for (const auto& job : cutJobs) {
            auto& r = regions[job.mesh];
            if (!r.table) continue;
            const auto& b = bindings[job.mesh];
            r.passes[s] = 0;
            auto* m = pageMap(s)+r.map;
            auto* status = m+12+4*r.nodes;
            const uint32_t words = (r.nodes+31)/32;
            auto* history = status+b.instanceCount*(1+words);
            if (!stable) std::fill_n(history,b.instanceCount*words,0u);
            else for (uint32_t j=0;j<b.instanceCount;++j)
                if (!status[j]) std::fill_n(history+j*words,words,0u);
            std::fill_n(status,b.instanceCount,0u);
            std::fill_n(m,12,0u);
            m[0] = (r.asset ? 1u : 0u) | (r.draw.exact ? 2u : 0u) | (stable ? 4u : 0u);
            if (r.asset)
                for (uint32_t i=0;i<r.slots.size();++i)
                    r.slots[i] = pool->lookup(r.asset->key,i,s);
            const auto* nodes = static_cast<const uint32_t*>(stateMapped)+r.table+2;
            for (uint32_t i=0;i<r.nodes;++i) {
                auto* entry = m+12+i*4;
                const auto* n = nodes+8*i;
                entry[0] = n[7]; entry[1] = 0; entry[2] = 3*n[5]; entry[3] = 0;
                if (r.asset) {
                    const auto& node = r.asset->nodes[i];
                    const auto slot = r.slots[node.group];
                    entry[0] = slot==UINT32_MAX ? UINT32_MAX : slot*slotVertices*7+node.firstIndex;
                    entry[1] = slot==UINT32_MAX ? 0u : slot*slotVertices;
                } else if (r.draw.exact) {
                    const uint32_t end = n[6] == r.nodes ? b.elementCount : nodes[n[6]*8+7];
                    entry[2] = end-n[7];
                }
                entry[2] |= uint32_t(r.depths[i])<<30;
            }
        }
        submitted[s] = true;
    }
