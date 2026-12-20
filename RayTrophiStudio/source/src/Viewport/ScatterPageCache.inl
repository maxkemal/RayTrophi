// Included once by MeshletCache.cpp. v3 sidecars never replace classic v2 files.
#include "Viewport/ScatterPageCache.h"
#include "Viewport/ScatterCutData.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

namespace Streaming::Pages {
namespace {
namespace fs = std::filesystem;
using Words = std::vector<uint32_t>;
constexpr uint32_t unit = 65536;
constexpr uint32_t maxNodes = 65535;
constexpr uint64_t maxFile = 512ull << 20;
constexpr uint64_t maxGroup = 16ull << 20;
constexpr uint32_t magic = 0x4c4d5452;
constexpr uint32_t version = 3;
constexpr uint32_t headerWords = 10;
constexpr uint32_t groupWords = 5;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

bool reject(std::string& why, const char* code) {
    why = code;
    return false;
}

bool supported(uint32_t bytes) {
    const uint32_t one = 1;
    return (bytes == unit || bytes == 2*unit) &&
           *reinterpret_cast<const unsigned char*>(&one) == 1;
}

std::string location(uint64_t key, uint32_t page) {
    const auto dir = MeshletCache::cacheDirectory();
    if (dir.empty()) return {};
    char name[64];
    std::snprintf(name, sizeof(name), "%016llx.v3.%u.rtmlt",
                  static_cast<unsigned long long>(key), unsigned(page/1024));
    return (fs::path(dir) / name).string();
}

uint32_t checksum(const Words& data) {
    uint32_t value = 2166136261u;
    for (uint32_t word : data) {
        value = (value ^ word) * 16777619u;
    }
    return value;
}

float asFloat(uint32_t bits) {
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

// Classify root/leaf/interior while validating each skip and the exact original
// planar index coverage. Child ranges are implicitly [i+1, end) in preorder.
bool classify(const Manifest& m, Words& kind) {
    if (m.words.empty() || m.words.size()%8 || m.words.size()/8 > maxNodes ||
        m.material >= 0x80000000u) return false;
    const auto count = uint32_t(m.words.size()/8);
    Words parents;
    uint32_t leafIndices = 0;
    uint32_t total = 0;
    for (uint32_t i = 0; i < count; ++i) {
        while (!parents.empty() && m.words[8*parents.back()+6] == i) parents.pop_back();
        const auto* node = m.words.data()+8*i;
        const uint32_t end = node[6];
        if (end <= i || end > count || parents.size() >= MeshletBuilder::kMaxLevels ||
            !node[5] || node[5] > 250000) return false;
        for (unsigned j = 0; j < 5; ++j) {
            if (!std::isfinite(asFloat(node[j]))) return false;
        }
        if (asFloat(node[3]) < 0 || asFloat(node[4]) < 0) return false;
        if (!parents.empty()) {
            const auto* parent = m.words.data()+8*parents.back();
            if (end > parent[6] || asFloat(node[4]) >= asFloat(parent[4])) return false;
            double distance2 = 0;
            for (unsigned k = 0; k < 3; ++k) {
                const double delta = double(asFloat(node[k]))-asFloat(parent[k]);
                distance2 += delta*delta;
            }
            if (std::sqrt(distance2)+asFloat(node[3]) > asFloat(parent[3])) return false;
        }
        const bool leaf = end == i+1;
        kind.push_back(parents.empty() ? 0u : leaf ? 1u : 2u);
        if (node[5]*3 > 4500000u-total) return false;
        total += node[5]*3;
        if (leaf) leafIndices += node[5]*3;
        else parents.push_back(i);
    }
    if (leafIndices > 750000) return false;
    uint32_t nextLeaf = 0;
    uint32_t nextParent = leafIndices;
    for (uint32_t i = 0; i < count; ++i) {
        const auto* node = m.words.data()+8*i;
        const bool leaf = node[6] == i+1;
        auto& next = leaf ? nextLeaf : nextParent;
        if (node[7] != next) return false;
        next += node[5]*3;
        if (!leaf) {
            uint32_t sum = 0;
            for (uint32_t child = i+1; child < node[6]; child = m.words[8*child+6]) {
                sum += m.words[8*child+5];
            }
            if (sum <= node[5]) return false;
        }
    }
    return true;
}

// Reserve a directory entry per possible group. This lets the writer stream
// one group at a time and backfill metadata without buffering the whole file.
uint64_t firstPayload(uint64_t count, uint32_t page) {
    const uint64_t bytes = (headerWords + count*(10+groupWords))*4;
    return ((bytes+page-1)/page)*page;
}

bool validGroup(const Group& group, uint32_t page) {
    const uint64_t bytes = uint64_t(group.slots)*page;
    return bytes && bytes <= maxGroup && group.vertices && group.indices &&
           group.vertices <= bytes/64 && group.indices <= (bytes/unit)*7168 &&
           group.indices%3 == 0 && group.offset%page == 0 && group.offset <= maxFile-bytes;
}

bool validPayload(const Manifest& m, const Group& group, const Words& data) {
    const uint32_t capacity = uint32_t(data.size()/16);
    for (uint32_t i = 0; i < group.vertices; ++i) {
        if (data[6*capacity+i] != m.material) return false;
        for (uint32_t k = 0; k < 3; ++k) {
            if (!std::isfinite(asFloat(data[3*i+k])) ||
                !std::isfinite(asFloat(data[3*capacity+3*i+k]))) return false;
        }
        if (!std::isfinite(asFloat(data[7*capacity+2*i])) ||
            !std::isfinite(asFloat(data[7*capacity+2*i+1]))) return false;
    }
    for (uint32_t i = 0; i < group.indices; ++i) {
        if (data[capacity*9+i] >= group.vertices) return false;
    }
    return true;
}

Words directory(const Manifest& m) {
    Words dir = {magic, version, uint32_t(m.key), uint32_t(m.key>>32), m.pageBytes,
                 m.material, uint32_t(m.nodes.size()), uint32_t(m.groups.size()), 0, 0};
    dir.insert(dir.end(), m.words.begin(), m.words.end());
    for (const auto& n : m.nodes) {
        dir.push_back(n.group);
        dir.push_back(n.firstIndex);
    }
    for (const auto& g : m.groups) {
        dir.insert(dir.end(), {g.slots, uint32_t(g.root), g.vertices, g.indices, g.checksum});
    }
    dir[9] = checksum(dir);
    return dir;
}

bool writeGroup(std::ofstream& file, Manifest& m, const Backend::ScatterCutData& cut,
                const Words& vertices, const Words& indices, bool root) {
    Group group;
    group.root = root;
    group.vertices = uint32_t(vertices.size());
    group.indices = uint32_t(indices.size());
    const uint32_t units = (std::max)((group.vertices+1023)/1024, (group.indices+7167)/7168);
    const uint32_t perSlot = m.pageBytes/unit;
    group.slots = (units+perSlot-1)/perSlot;
    group.offset = uint64_t(file.tellp());
    if (!validGroup(group,m.pageBytes)) return false;

    const uint32_t cap = group.slots*perSlot*1024;
    Words data(cap*16,0);
    for (uint32_t i = 0; i < group.vertices; ++i) {
        const auto src = vertices[i];
        const auto* p = cut.geometry.data();
        std::copy_n(p+3*src,3,data.data()+3*i);
        std::copy_n(p+3*cut.vertices+3*src,3,data.data()+3*cap+3*i);
        data[6*cap+i] = p[6*cut.vertices+src];
        std::copy_n(p+7*cut.vertices+2*src,2,data.data()+7*cap+2*i);
    }
    std::copy(indices.begin(), indices.end(), data.begin()+9*cap);
    if (!validPayload(m,group,data)) return false;
    group.checksum = checksum(data);
    file.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size()*4));
    if (!file) return false;
    m.groups.push_back(group);
    return true;
}

bool pack(std::ofstream& file, Manifest& m, const Backend::ScatterCutData& cut,
          const Words& kind) {
    m.nodes.resize(kind.size());
    file.seekp(std::streamoff(firstPayload(kind.size(),m.pageBytes)));
    if (!file) return false;
    const uint32_t perSlot = m.pageBytes/unit;
    Words remap(cut.vertices,UINT32_MAX), vertices, indices;
    const size_t base = size_t(cut.vertices)*9;
    for (uint32_t type = 0; type < 3; ++type) {
        auto flush = [&]() {
            if (indices.empty()) return true;
            if (!writeGroup(file,m,cut,vertices,indices,type == 0)) return false;
            for (auto v : vertices) remap[v] = UINT32_MAX;
            indices.clear();
            vertices.clear();
            return true;
        };
        for (uint32_t i = 0; i < kind.size(); ++i) {
            if (kind[i] != type) continue;
            const size_t start = base + m.words[8*i+7];
            const uint32_t count = m.words[8*i+5]*3;
            if (start+count > cut.geometry.size()) return false;
            auto append = [&]() {
                for (size_t j = start; j < start+count; ++j) {
                    const uint32_t v = cut.geometry[j];
                    if (v >= cut.vertices) return false;
                    if (remap[v] == UINT32_MAX) {
                        remap[v] = uint32_t(vertices.size());
                        vertices.push_back(v);
                    }
                    indices.push_back(remap[v]);
                }
                return true;
            };
            const auto oldV = vertices.size();
            const auto oldI = indices.size();
            if (!append()) return false;
            if (oldI && (vertices.size() > perSlot*1024 || indices.size() > perSlot*7168)) {
                for (size_t j = oldV; j < vertices.size(); ++j) remap[vertices[j]] = UINT32_MAX;
                vertices.resize(oldV);
                indices.resize(oldI);
                if (!flush() || !append()) return false;
            }
            m.nodes[i] = {uint32_t(m.groups.size()), uint32_t(indices.size()-count)};
        }
        if (!flush()) return false;
    }
    const auto dir = directory(m);
    file.seekp(0);
    file.write(reinterpret_cast<const char*>(dir.data()),std::streamsize(dir.size()*4));
    file.close();
    return bool(file);
}

struct Staging {
    fs::path dir;
    fs::path payload;
    ~Staging() {
        std::error_code ec;
        fs::remove(payload,ec);
        fs::remove(dir,ec);
    }
};

// Player also builds with -fno-exceptions. All filesystem operations below
// use error_code. Catch library exceptions only on targets with unwinding.
template<class Operation>
bool attempt(Operation op, std::string& why) {
#if defined(_CPPUNWIND) || defined(__EXCEPTIONS) || defined(__cpp_exceptions)
    try {
        return op();
    } catch (...) {
        why.clear();
        return false;
    }
#else
    (void)why;
    return op();
#endif
}

bool saveImpl(uint64_t key, uint32_t pageBytes, const Backend::ScatterCutData& cut,
          Manifest& out, std::string& why) {
    why.clear();
    if (!supported(pageBytes) || cut.words.size() > size_t(maxNodes)*8 ||
        !cut.vertices || cut.vertices > 1000000 || cut.geometry.size() > 13500000)
        return reject(why,"v3_limits");
    Manifest m;
    m.key = key;
    m.pageBytes = pageBytes;
    m.material = cut.material;
    m.words = cut.words;
    Words kind;
    if (!classify(m,kind)) return reject(why,"v3_tree");
    m.path = location(key,pageBytes);
    if (m.path.empty()) return reject(why,"v3_disabled");
    const fs::path path(m.path);
    std::error_code ec;
    fs::create_directories(path.parent_path(),ec);
    if (ec) return reject(why,"v3_directory_write");
    // Exclusive staging directory even when two processes produce the same asset.
    const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path temp(m.path+"."+std::to_string(tick)+".tmp");
    if (!fs::create_directory(temp,ec)) return reject(why,"v3_busy");
    Staging cleanup{temp,temp/"payload"};
    const auto& payload = cleanup.payload;
    std::ofstream file(payload,std::ios::binary|std::ios::trunc);
    if (!file || !pack(file,m,cut,kind)) return reject(why,"v3_pack");
    // Never unlink the last valid file on a sharing violation.
    fs::rename(payload,path,ec);
    if (ec) return reject(why,"v3_write");
    out = std::move(m);
    return true;
}

bool loadImpl(uint64_t key, uint32_t pageBytes, Manifest& out, std::string& why) {
    why.clear();
    if (!supported(pageBytes)) return reject(why,"v3_page_size");
    Manifest m;
    m.path = location(key,pageBytes);
    if (m.path.empty()) return reject(why,"v3_disabled");
    std::ifstream file(m.path,std::ios::binary|std::ios::ate);
    if (!file) return reject(why,"v3_miss");
    const uint64_t length = uint64_t(file.tellg());
    if (length > maxFile || length < pageBytes || length%pageBytes)
        return reject(why,"v3_size");
    file.seekg(0);
    Words dir(headerWords);
    file.read(reinterpret_cast<char*>(dir.data()),headerWords*4);
    if (!file || dir[0] != magic || dir[1] != version || dir[2] != uint32_t(key) ||
        dir[3] != uint32_t(key>>32) || dir[4] != pageBytes || dir[8])
        return reject(why,"v3_header");
    const uint32_t count = dir[6], groups = dir[7], expected = dir[9];
    uint64_t offset = firstPayload(count,pageBytes);
    if (!count || count > maxNodes || !groups || groups > count ||
        offset+uint64_t(groups)*pageBytes > length) return reject(why,"v3_counts");
    dir.resize(headerWords+10*count+groupWords*groups);
    file.read(reinterpret_cast<char*>(dir.data()+headerWords),
              std::streamsize((dir.size()-headerWords)*4));
    dir[9] = 0;
    if (!file || checksum(dir) != expected) return reject(why,"v3_directory");
    m.key = key;
    m.pageBytes = pageBytes;
    m.material = dir[5];
    m.words.assign(dir.begin()+headerWords,dir.begin()+headerWords+8*count);
    Words kind;
    if (!classify(m,kind)) return reject(why,"v3_tree");
    for (uint32_t i = 0; i < groups; ++i) {
        const auto* p = dir.data()+headerWords+10*count+groupWords*i;
        Group group{p[0],p[1]!=0,p[2],p[3],p[4],offset};
        if (p[1] > 1 || !validGroup(group,pageBytes)) return reject(why,"v3_group");
        offset += uint64_t(group.slots)*pageBytes;
        m.groups.push_back(group);
    }
    if (offset != length) return reject(why,"v3_payload_size");
    Words used(groups,0);
    for (uint32_t i = 0; i < count; ++i) {
        const auto* p = dir.data()+headerWords+8*count+2*i;
        if (p[0] >= groups || used[p[0]] != p[1] || m.groups[p[0]].root != (kind[i]==0))
            return reject(why,"v3_node");
        used[p[0]] += m.words[8*i+5]*3;
        m.nodes.push_back({p[0],p[1]});
    }
    for (uint32_t i = 0; i < groups; ++i) {
        if (used[i] != m.groups[i].indices) return reject(why,"v3_coverage");
    }
    out = std::move(m);
    return true;
}

bool readImpl(const Manifest& m, uint32_t group, std::vector<uint32_t>& data,
          std::string& why) {
    why.clear();
    if (!supported(m.pageBytes) || group >= m.groups.size() ||
        !validGroup(m.groups[group],m.pageBytes)) return reject(why,"v3_group");
    const auto& g = m.groups[group];
    std::ifstream file(m.path,std::ios::binary);
    if (!file || !file.seekg(std::streamoff(g.offset))) return reject(why,"v3_seek");
    Words payload(size_t(g.slots)*m.pageBytes/4);
    file.read(reinterpret_cast<char*>(payload.data()),std::streamsize(payload.size()*4));
    if (!file || checksum(payload) != g.checksum || !validPayload(m,g,payload))
        return reject(why,"v3_payload");
    data.swap(payload);
    return true;
}
} // namespace

bool save(uint64_t key, uint32_t pageBytes, const Backend::ScatterCutData& cut,
          Manifest& out, std::string& why) {
    return attempt([&] { return saveImpl(key,pageBytes,cut,out,why); },why);
}

bool load(uint64_t key, uint32_t pageBytes, Manifest& out, std::string& why) {
    return attempt([&] { return loadImpl(key,pageBytes,out,why); },why);
}

bool read(const Manifest& m, uint32_t group, std::vector<uint32_t>& data, std::string& why) {
    return attempt([&] { return readImpl(m,group,data,why); },why);
}
} // namespace Streaming::Pages
