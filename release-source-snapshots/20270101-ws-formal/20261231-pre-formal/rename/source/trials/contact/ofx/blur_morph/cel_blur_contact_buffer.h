// Contact-mode pixel conversion; does not clamp valid float HDR/signed RGB.
// Legacy OFX conversion remains unchanged.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include "animecomp/image.h"

namespace animecomp::celblur_io {
enum class Depth { U8, U16, F32 };
struct Rect { int x1,y1,x2,y2; };
inline int width(Rect r) { return r.x2-r.x1; }
inline int height(Rect r) { return r.y2-r.y1; }
inline bool contains(Rect a,Rect b) {
    return b.x1>=a.x1 && b.y1>=a.y1 && b.x2<=a.x2 && b.y2<=a.y2;
}
inline int pixel_bytes(Depth d) { return d==Depth::F32?16:d==Depth::U16?8:4; }
inline float finite(float x) { return std::isfinite(x)?x:0.0f; }
inline bool valid_stride(int rb,int w,Depth d) {
    return w>0 && std::abs(int64_t(rb))>=int64_t(w)*pixel_bytes(d);
}
inline RGBA load_pixel(const char* p,Depth d) {
    RGBA out{};
    if(d==Depth::F32) {
        float f[4]; std::memcpy(f,p,sizeof(f));out={finite(f[0]),finite(f[1]),finite(f[2]),finite(f[3])};
    } else if(d==Depth::U16) {
        uint16_t f[4];std::memcpy(f,p,sizeof(f));out={f[0]/65535.f,f[1]/65535.f,f[2]/65535.f,f[3]/65535.f};
    } else {
        const auto* f=reinterpret_cast<const uint8_t*>(p);out={f[0]/255.f,f[1]/255.f,f[2]/255.f,f[3]/255.f};
    }
    return out;
}
inline void store_pixel(char* p,Depth d,RGBA v,bool premul) {
    const float a=clamp01(v.a);
    float r=0,g=0,b=0;
    if(a>0.f) {
        r=finite(v.r);g=finite(v.g);b=finite(v.b);
        if(!premul) { r=finite(r/a);g=finite(g/a);b=finite(b/a); }
    }
    if(d==Depth::F32) {
        const float f[4]={r,g,b,a};std::memcpy(p,f,sizeof(f));
    } else if(d==Depth::U16) {
        auto q=[](float x){return uint16_t(std::lround(clamp01(x)*65535.f));};
        uint16_t f[4]={q(r),q(g),q(b),q(a)};if(!f[3]) f[0]=f[1]=f[2]=0;std::memcpy(p,f,sizeof(f));
    } else {
        auto q=[](float x){return uint8_t(std::lround(clamp01(x)*255.f));};
        uint8_t f[4]={q(r),q(g),q(b),q(a)};if(!f[3]) f[0]=f[1]=f[2]=0;std::memcpy(p,f,sizeof(f));
    }
}
// Float contact core sanitizes/premultiplies its own input; avoid doing
// the same conversion twice. The core output is sanitized premultiplied.
inline bool prepare_raw_float(Rect b,bool premul,ImageRGBA& out) {
    const int w=width(b),h=height(b);
    if(w<=0||h<=0||int64_t(w)*h>2147483647LL) return false;
    out.width=w;out.height=h;out.alpha_mode=premul?AlphaMode::Premultiplied:AlphaMode::Straight;
    out.data.resize(size_t(w)*h*4u);
    return true;
}
inline bool read_float_raw(const char* p,int rb,Rect b,bool premul,ImageRGBA& out) {
    const int w=width(b),h=height(b);
    if(!p||!valid_stride(rb,w,Depth::F32)||!prepare_raw_float(b,premul,out))return false;
    const size_t row=size_t(w)*4u*sizeof(float);
    if(rb>0&&size_t(rb)==row)std::memcpy(out.data.data(),p,row*size_t(h));
    else {
        #pragma omp parallel for schedule(static) if(int64_t(w)*h>=65536)
        for(int y=0;y<h;++y)std::memcpy(out.data.data()+size_t(y)*w*4u,p+std::ptrdiff_t(y)*rb,row);
    }
    return true;
}
inline const float* premul_window_row(const ImageRGBA& out,Rect source,Rect window,int y) {
    return out.data.data()+(size_t(y-source.y1)*out.width+window.x1-source.x1)*4u;
}
inline bool write_float_premul(char* p,int rb,Rect dst,Rect window,Rect source,const ImageRGBA& out) {
    if(!p||!valid_stride(rb,width(dst),Depth::F32)||height(dst)<=0||
       !contains(dst,window)||!contains(source,window)||width(window)<0||height(window)<0||
       out.width!=width(source)||out.height!=height(source)||out.alpha_mode!=AlphaMode::Premultiplied||
       out.data.size()<out.pixel_count()*4u)return false;
    if(width(window)==0||height(window)==0)return true;
    const size_t row=size_t(width(window))*4u*sizeof(float);
    char* target=p+std::ptrdiff_t(window.y1-dst.y1)*rb+std::ptrdiff_t(window.x1-dst.x1)*16;
    if(rb>0&&size_t(rb)==row&&width(window)==out.width) {
        std::memcpy(target,premul_window_row(out,source,window,window.y1),row*size_t(height(window)));
    } else {
        // MSVC 19.29 ICE on OpenMP loop capturing Rect and calling an inline
        // row helper. Compute identical addresses once, then iterate row indices.
        const int rows=height(window);
        const size_t source_stride=size_t(out.width)*4u;
        const float* source_start=premul_window_row(out,source,window,window.y1);
        const int64_t pixels=int64_t(width(window))*rows;
        #pragma omp parallel for schedule(static) if(pixels>=65536)
        for(int j=0;j<rows;++j)
            std::memcpy(target+std::ptrdiff_t(j)*rb,source_start+size_t(j)*source_stride,row);
    }
    return true;
}
inline bool read(const char* p,int rb,Rect b,Depth d,bool premul,ImageRGBA& out) {
    const int w=width(b),h=height(b),step=pixel_bytes(d);
    if(!p||h<=0||!valid_stride(rb,w,d)) return false;
    out.width=w;out.height=h;out.alpha_mode=AlphaMode::Premultiplied;
    out.data.resize(size_t(w)*size_t(h)*4u);
    #pragma omp parallel for schedule(static) if(int64_t(w)*h>=65536)
    for(int y=0;y<h;++y) {
        const char* row=p+std::ptrdiff_t(y)*rb;
        for(int x=0;x<w;++x) {
            RGBA v=to_premultiplied(load_pixel(row+std::ptrdiff_t(x)*step,d),premul?AlphaMode::Premultiplied:AlphaMode::Straight);
            const size_t o=(size_t(y)*w+x)*4u;
            out.data[o]=v.r;out.data[o+1]=v.g;out.data[o+2]=v.b;out.data[o+3]=v.a;
        }
    }
    return true;
}
inline bool write(char* p,int rb,Rect dst,Depth d,bool premul,Rect window,Rect source,const ImageRGBA& out) {
    const int w=width(dst),h=height(dst),step=pixel_bytes(d);
    if(!p||h<=0||!valid_stride(rb,w,d)||!contains(dst,window)||!contains(source,window)||
       width(window)<0||height(window)<0||out.width!=width(source)||out.height!=height(source)||
       out.data.size()<out.pixel_count()*4u) return false;
    #pragma omp parallel for schedule(static) if(int64_t(width(window))*height(window)>=65536)
    for(int y=window.y1;y<window.y2;++y) {
        char* row=p+std::ptrdiff_t(y-dst.y1)*rb;
        for(int x=window.x1;x<window.x2;++x) {
            const size_t o=(size_t(y-source.y1)*out.width+x-source.x1)*4u;
            store_pixel(row+std::ptrdiff_t(x-dst.x1)*step,d,{out.data[o],out.data[o+1],out.data[o+2],out.data[o+3]},premul);
        }
    }
    return true;
}
} // namespace animecomp::celblur_io
