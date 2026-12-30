#pragma once
#include <cstdint>
#include <cstring>
#include <vector>
#include <limits>
namespace VulkanRT::ShapeRecords {
inline constexpr size_t MaxWords=32u*1024u*1024u; // portable 128 MiB SSBO
template<class V> inline void put(uint32_t* dst,const V& v) {
    std::memcpy(dst,&v.x,4);std::memcpy(dst+1,&v.y,4);std::memcpy(dst+2,&v.z,4);
}
template<class V,class Shapes,class Index>
bool pack(const V* p,const V* n,size_t size,uint32_t count,const Shapes& shapes,
          Index index,std::vector<uint32_t>& words) {
    if(!p||!n||!count||size==0 || size_t(count)>MaxWords/8 ||
       shapes.size()>std::numeric_limits<uint32_t>::max())return false;
    // First pass counts all authored deltas, including currently zero-weight
    // shapes. Sparse tail order per vertex is original shape then delta order.
    size_t total=size_t(count)*8;
    std::vector<size_t> offsets(size+1,0);
    for(const auto& shape:shapes)for(const auto& d:shape.deltas)if(d.vertex<size){
        if(total>MaxWords-7)return false;
        offsets[d.vertex+1]+=7; total+=7;
    }
    offsets[0]=size_t(count)*8;
    for(size_t i=1;i<=size;i++)offsets[i]+=offsets[i-1];
    words.assign(total,0);
    for(size_t i=0;i<count;i++) {
        const size_t v=index(i);if(v>=size)return false;
        auto* row=words.data()+8*i;
        put(row,p[v]);put(row+3,n[v]);
        row[6]=uint32_t(offsets[v]);row[7]=uint32_t(offsets[v+1]);
    }
    for(size_t k=0;k<shapes.size();++k)for(const auto& d:shapes[k].deltas)if(d.vertex<size){
        auto* row=words.data()+offsets[d.vertex];offsets[d.vertex]+=7;
        row[0]=uint32_t(k);put(row+1,d.position);put(row+4,d.normal);
    }
    return true;
}
}
