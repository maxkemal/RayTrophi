// Hash only stable source streams. Bump this salt when the region builder,
// seam rules or packing contract change. V2 and V3 files never alias.
inline bool buildScatterPages(const ScatterLodBuilder::Input& in, Backend::ScatterCutData& cut,
                              bool retain, bool exact, std::string& detail) {
    using namespace Streaming::Pages;
    const auto cfg = config();
    const bool paged = cfg.enabled && retain && !exact && in.matIds &&
        std::all_of(in.matIds, in.matIds+in.vertexCount,
                    [&](uint32_t m){ return m == in.matIds[0]; });
    const auto key = paged ? (MeshletCache::computeKey(in) ^ 0x5256370000030001ull) : 0ull;
    const auto bytes = cfg.pageKiB*1024u;
    std::shared_ptr<Manifest> pages;
    std::string why;
    if (paged) {
        pages = std::make_shared<Manifest>();
        if (load(key,bytes,*pages,why) && pages->material == in.matIds[0]) {
            uint64_t corners = 0;
            for (size_t i = 0; i < pages->words.size()/8; ++i) {
                const auto* node = pages->words.data()+8*i;
                if (node[6] == i+1) corners += 3ull*node[5];
            }
            if (corners != (in.indices ? in.indexCount : in.vertexCount)) {
                detail = "v3_leaf_coverage";
                return false;
            }
            cut.words = pages->words;
            cut.material = pages->material;
            cut.pages = std::move(pages);
            detail = "v3_hit";
            return true;
        }
        if (why != "v3_miss" && why != "v3_disabled") {
            detail = why.empty() ? "v3_material" : why;
            return false; // Do not replace a damaged file or trust its payload.
        }
    }
    if (!MeshletBuilder::buildScatterHierarchy(in,cut,retain,exact,&detail)) return false;
    if (paged && !cut.geometry.empty() && !cut.exact) {
        if (save(key,bytes,cut,*pages,why)) {
            cut.pages = std::move(pages);
            detail += " v3_saved";
        } else detail += " classic=" + why;
        std::vector<uint32_t>().swap(cut.geometry);
    }
    return true;
}