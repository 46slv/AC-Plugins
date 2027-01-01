#pragma once
// Host-independent transfer layout helpers. Copy receives opaque byte pointers
// and must complete synchronously on the host's supplied stream. No GPU pointer
// is dereferenced by this code. Logical row zero may be the high physical row.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
namespace ac::stage {
inline bool valid_layout(std::ptrdiff_t stride,size_t width,int rows) {
    if(rows<=0||width==0||width>size_t(std::numeric_limits<std::ptrdiff_t>::max()))return false;
    const auto r=static_cast<std::ptrdiff_t>(width);
    if(stride<r&&stride>-r)return false;
    if(stride==std::numeric_limits<std::ptrdiff_t>::min())return false;
    const auto mag=stride>=0?stride:-stride;
    // Both row origins and last-row byte span must be representable.
    const auto maxoff=std::numeric_limits<std::ptrdiff_t>::max()-r;
    return (rows==1||mag<=maxoff/(rows-1))
        && width<=std::numeric_limits<size_t>::max()/size_t(rows);
}
inline void reverse_rows(unsigned char* data,size_t width,int rows) {
    for(int lo=0,hi=rows-1;lo<hi;++lo,--hi) {
        auto* a=data+size_t(lo)*width;auto* b=data+size_t(hi)*width;
        std::swap_ranges(a,a+width,b);
    }
}
// Download opaque device rows into a tightly packed positive host buffer.
// Both signs of contiguous device stride need only one transfer.
template<class Copy>
bool download_packed(void* host,const void* dev,std::ptrdiff_t ds,size_t width,int rows,Copy copy) {
    if(!host||!dev||!valid_layout(ds,width,rows))return false;
    auto* h=static_cast<unsigned char*>(host);auto* d=static_cast<const unsigned char*>(dev);
    const auto tight=static_cast<std::ptrdiff_t>(width);
    if(ds==tight) return copy(h,d,width*size_t(rows));
    if(ds==-tight) {
        if(!copy(h,d+std::ptrdiff_t(rows-1)*ds,width*size_t(rows)))return false;
        reverse_rows(h,width,rows);return true;
    }
    for(int i=0;i<rows;++i)if(!copy(h+size_t(i)*width,d+std::ptrdiff_t(i)*ds,width))return false;
    return true;
}
// Upload an intersection of the render window and source/destination bounds.
// The supplied host view may be a partial-column ROI and is NEVER modified.
// For reversed packed destination, reuse scratch to mirror row order once;
// padded/mixed/partial-width layouts fall back to the exact row copies.
template<class Copy>
bool upload_rows(void* dev,std::ptrdiff_t ds,const void* host,std::ptrdiff_t hs,size_t width,int rows,
                 std::vector<unsigned char>& reverse_scratch,Copy copy) {
    if(!host||!dev||!valid_layout(ds,width,rows)||!valid_layout(hs,width,rows))return false;
    auto* d=static_cast<unsigned char*>(dev);auto* h=static_cast<const unsigned char*>(host);
    const auto tight=static_cast<std::ptrdiff_t>(width);
    if(rows==1)return copy(d,h,width);
    if(ds==tight&&hs==tight)return copy(d,h,width*size_t(rows));
    if(ds==-tight&&hs==tight) {
        const size_t bytes=width*size_t(rows);
        if(reverse_scratch.size()<bytes)reverse_scratch.resize(bytes);
        auto* tmp=reverse_scratch.data();
        for(int i=0;i<rows;++i)std::memcpy(tmp+size_t(rows-1-i)*width,h+size_t(i)*width,width);
        return copy(d+std::ptrdiff_t(rows-1)*ds,tmp,bytes);
    }
    if(ds==-tight&&hs==-tight)
        return copy(d+std::ptrdiff_t(rows-1)*ds,h+std::ptrdiff_t(rows-1)*hs,width*size_t(rows));
    for(int i=0;i<rows;++i)if(!copy(d+std::ptrdiff_t(i)*ds,h+std::ptrdiff_t(i)*hs,width))return false;
    return true;
}
} // namespace ac::stage
