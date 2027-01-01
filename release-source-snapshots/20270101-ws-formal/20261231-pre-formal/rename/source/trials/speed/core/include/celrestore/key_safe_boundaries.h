// Candidate opt-in mode. Keeps the legacy CelRestore path unchanged.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <vector>
#include <memory>
#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#define AC_KEYSAFE_SSE2 1
#endif
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#include "celrestore_core.h"

namespace celrestore::key_safe {

struct Rgb {
    float r, g, b;
    bool operator==(const Rgb& o) const noexcept {
        return r == o.r && g == o.g && b == o.b;
    }
};

inline Rgb Read(const float* p) { return {p[0],p[1],p[2]}; }
inline Rgb Read(const Color& c) { return {c.r,c.g,c.b}; }

inline bool InSdr(Rgb p) {
    return p.r >= 0.0f && p.r <= 1.0f &&
           p.g >= 0.0f && p.g <= 1.0f &&
           p.b >= 0.0f && p.b <= 1.0f;
}
// Old OFX Float PMA->straight->PMA roundtrip for a finite partial-coverage
// barrier pixel. Keep the arithmetic, including sanitize after the divide and
// after the multiply; alpha==0 uses positive zero RGB as the old copy-out did.
inline float PremulRoundtrip(float c,float a) {
    if(a==0.0f)return 0.0f;
    if(a==1.0f)return c;
    float v=c/a; if(!std::isfinite(v))v=0.0f;
    v*=a; return std::isfinite(v)?v:0.0f;
}
inline bool IsInk(Rgb p) { return std::max({p.r,p.g,p.b}) <= 0.075f; }
inline uint32_t FloatBits(float v) {
    if (v == 0.0f) return 0;
    uint32_t u;
    std::memcpy(&u, &v, sizeof u);
    return u;
}
// Hash table with exact keys. Configure once, then look up without allocations
// or pointer-chasing in parallel; quantized palette comes from the caller.
struct LabelTable {
    struct Entry { Rgb rgb{}; int label = -1; };
    std::vector<Entry> slots;
    size_t mask;
    explicit LabelTable(const std::vector<Color>& palette) {
        size_t size = 16;
        while (size < palette.size()*2) size *= 2;
        slots.resize(size);
        mask = size - 1;
        for (int i = 0; i < static_cast<int>(palette.size()); ++i) {
            const Rgb c = Read(palette[i]);
            if (!InSdr(c) || IsInk(c)) continue;
            size_t j = Hash(c) & mask;
            while (slots[j].label >= 0 && !(slots[j].rgb == c)) j = (j+1) & mask;
            if (slots[j].label < 0) slots[j] = {c, i};
        }
    }
    static size_t Hash(Rgb c) {
        uint32_t x = (FloatBits(c.r)*0x85ebca6bU) ^
                     (FloatBits(c.g)*0xc2b2ae35U) ^
                     (FloatBits(c.b)*0x27d4eb2fU);
        return (x ^ (x >> 16))*0x9e3779b1U;
    }
    int Find(Rgb c) const {
        size_t j = Hash(c) & mask;
        while (slots[j].label >= 0) {
            if (slots[j].rgb == c) return slots[j].label;
            j = (j+1) & mask;
        }
        return -1;
    }
};

class BoundaryField {
public:
    // labels: >=0 exact original palette seed, -1 eligible residual,
    // -2 barrier (nonopaque, ink, invalid, HDR).
    BoundaryField(const float* src, int stride, int width, int height,
                  const std::vector<Color>& palette, int widthCap)
        : src_(src), stride_(stride), w_(width), h_(height),
          palette_(palette), widthCap_(std::clamp(widthCap,1,6)),
          table_(palette),
          wordsPerRow_((static_cast<size_t>(width)+63)/64),
          labels_(new int[static_cast<size_t>(width)*height]),
          unknown_(new uint64_t[wordsPerRow_*height]),
          anchors_(new uint64_t[wordsPerRow_*height]) {}
    // Compute exact labels once and remember only unknown positions. Copy
    // original rows here so the second pass touches only candidate pixels.
    // Both maps are fully assigned before Pick; no output is ever an anchor.
    template<bool premulRoundtrip=false>
    void SeedRows(int y0, int y1, float* dst=nullptr, int dstStride=0,
                  bool takeOriginalAlpha=true) {
        for (int y = y0; y < y1; ++y) {
            const float* src = Pixel(0,y);
            float* out = dst ? dst+size_t(y)*dstStride : nullptr;
            if (out && takeOriginalAlpha) std::memcpy(out,src,size_t(w_)*16);
            int* labels = labels_.get()+size_t(y)*w_;
            uint64_t* bits = unknown_.get()+size_t(y)*wordsPerRow_;
            uint64_t* support = anchors_.get()+size_t(y)*wordsPerRow_;
            int label = -2;
#if defined(AC_KEYSAFE_SSE2)
            __m128i prior = _mm_setzero_si128();
#else
            const float* prior = nullptr;
#endif
            for (size_t block=0; block<wordsPerRow_; ++block) {
                uint64_t mask = 0, anchorMask=0;
                const int end = std::min(w_,int((block+1)*64));
                for (int x=int(block*64); x<end; ++x) {
                    const float* p = src+size_t(x)*4;
#if defined(AC_KEYSAFE_SSE2)
                    const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
                    const bool same = x != 0 && _mm_movemask_epi8(_mm_cmpeq_epi32(packed,prior))==0xffff;
                    prior = packed;
#else
                    const bool same = prior && std::memcmp(prior,p,16)==0;
                    prior = p;
#endif
                    if (!same) {
                        const Rgb c=Read(p);
                        label = (p[3]!=1.0f || !InSdr(c) || IsInk(c))
                            ? -2 : table_.Find(c);
                    }
                    labels[x]=label;
                    if (label==-1) mask|=uint64_t(1)<<(x%64);
                    else if(label>=0) anchorMask|=uint64_t(1)<<(x%64);
                    if (out && !takeOriginalAlpha && p[3]==1.0f)
                        std::memcpy(out+size_t(x)*4,p,16);
                    if constexpr (premulRoundtrip) if (out && p[3]!=1.0f) {
                        float* q=out+size_t(x)*4;
                        q[0]=PremulRoundtrip(p[0],p[3]);
                        q[1]=PremulRoundtrip(p[1],p[3]);
                        q[2]=PremulRoundtrip(p[2],p[3]);
                    }
                }
                bits[block]=mask;
                support[block]=anchorMask;
            }
        }
    }
    template<class F> void ForUnknownRows(int y0,int y1,F&& fn) const {
        for(int y=y0;y<y1;++y) {
            const uint64_t* bits=unknown_.get()+size_t(y)*wordsPerRow_;
            for(size_t block=0;block<wordsPerRow_;++block) {
                uint64_t mask=bits[block];
                // In a long unknown strip, most pixels cannot reach any
                // palette endpoint. A necessary-condition bitset test avoids
                // doing four ray traces on those pixels. Small AA seams skip
                // the broader search, where direct ray tracing is cheaper.
                uint64_t adjacent=mask&(mask>>1);
                adjacent&=adjacent>>2;
                if(adjacent&(adjacent>>4)) mask&=NearAnchors(block,y);
                while(mask) {
#if defined(_MSC_VER) && defined(_M_X64)
                    unsigned long bit=0;
                    _BitScanForward64(&bit,mask);
#elif defined(__GNUC__) || defined(__clang__)
                    const unsigned int bit=static_cast<unsigned int>(__builtin_ctzll(mask));
#else
                    unsigned int bit=0; while(!(mask&(uint64_t(1)<<bit)))++bit;
#endif
                    fn(static_cast<int>(block*64+bit),y);
                    mask&=mask-1;
                }
            }
        }
    }
    // Does not propagate labels assigned in this pass. Every endpoint is
    // supported by the original input; corners with conflicting pairs abstain.
    int Pick(int x, int y) const {
        if (At(x,y)!=-1 || SmallFlat(x,y)) return -1;
        int best = -1, pairLo = -1, pairHi = -1;
        const bool interior=x>=widthCap_ && x<w_-widthCap_ &&
                            y>=widthCap_ && y<h_-widthCap_;
        static constexpr int axes[4][2] = {{1,0},{0,1},{1,1},{1,-1}};
        for (auto& axis : axes) {
            const int dx = axis[0], dy = axis[1];
            const Hit a = Trace(x,y,-dx,-dy,interior);
            if (a.label < 0) continue;
            const Hit b = Trace(x,y,dx,dy,interior);
            if (b.label < 0 || a.label==b.label || a.dist+b.dist-1 > widthCap_)
                continue;
            const Rgb c0 = Read(palette_[a.label]), c1 = Read(palette_[b.label]);
            const Rgb v = {c1.r-c0.r,c1.g-c0.g,c1.b-c0.b};
            const float denom = v.r*v.r + v.g*v.g + v.b*v.b;
            if (std::max({std::abs(v.r),std::abs(v.g),std::abs(v.b)}) < 0.045f)
                continue;
            float prev = 0.0f, centerT = 0.0f;
            bool valid = true;
            for (int k = 1-a.dist; k < b.dist; ++k) {
                const Rgb c = Read(Pixel(x+k*dx,y+k*dy));
                const Rgb u = {c.r-c0.r,c.g-c0.g,c.b-c0.b};
                const float t = (u.r*v.r + u.g*v.g + u.b*v.b)/denom;
                const float err = std::max({std::abs(u.r-t*v.r),std::abs(u.g-t*v.g),
                                            std::abs(u.b-t*v.b)});
                if (t < -0.02f || t > 1.02f || t+0.04f < prev || err > 0.008f) {
                    valid = false;
                    break;
                }
                if (k==0) centerT = t;
                prev = t;
            }
            if (!valid) continue;
            const int lo = std::min(a.label,b.label), hi = std::max(a.label,b.label);
            if (best >= 0 && (lo!=pairLo || hi!=pairHi)) return -1;
            pairLo = lo; pairHi = hi;
            best = (centerT < 0.5f-1e-6f) ? a.label
                : (centerT > 0.5f+1e-6f) ? b.label
                : a.dist < b.dist ? a.label : b.dist < a.dist ? b.label : lo;
        }
        return best;
    }

private:
    struct Hit { int label; int dist; };
    const float* src_;
    int stride_, w_, h_;
    const std::vector<Color>& palette_;
    int widthCap_;
    const LabelTable table_;
    size_t wordsPerRow_;
    std::unique_ptr<int[]> labels_;
    std::unique_ptr<uint64_t[]> unknown_, anchors_;

    uint64_t NearAnchors(size_t block,int y) const {
        uint64_t mid=0,left=0,right=0;
        for(int yy=std::max(0,y-widthCap_);yy<=std::min(h_-1,y+widthCap_);++yy) {
            const auto* row=anchors_.get()+size_t(yy)*wordsPerRow_;
            mid|=row[block];
            if(block) left|=row[block-1];
            if(block+1<wordsPerRow_)right|=row[block+1];
        }
        uint64_t near=mid;
        for(int d=1;d<=widthCap_;++d)
            near|=(mid<<d)|(mid>>d)|(left>>(64-d))|(right<<(64-d));
        return near;
    }

    size_t Index(int x, int y) const { return static_cast<size_t>(y)*w_+x; }
    bool Valid(int x,int y) const {
        return static_cast<unsigned>(x) < static_cast<unsigned>(w_) &&
               static_cast<unsigned>(y) < static_cast<unsigned>(h_);
    }
    int At(int x,int y) const { return labels_[Index(x,y)]; }
    const float* Pixel(int x,int y) const {
        return src_+static_cast<size_t>(y)*stride_+static_cast<size_t>(x)*4;
    }
    bool SmallFlat(int x,int y) const {
        const Rgb c = Read(Pixel(x,y));
        for (int dx : {-1,1}) {
            if (!Valid(x+dx,y) || At(x+dx,y) != -1 ||
                !(Read(Pixel(x+dx,y)) == c)) continue;
            for (int dy : {-1,1}) {
                if (!Valid(x,y+dy) || At(x,y+dy)!=-1 ||
                    At(x+dx,y+dy)!=-1) continue;
                if (Read(Pixel(x,y+dy))==c && Read(Pixel(x+dx,y+dy))==c)
                    return true;
            }
        }
        return false;
    }
    Hit Trace(int x,int y,int dx,int dy,bool interior) const {
        // Interior rays stay inside the immutable label field by construction.
        // Address them by signed row/column offsets, preserving the same
        // barriers, traversal order and distances as the checked edge path.
        if(interior) {
            const auto* cur=labels_.get()+Index(x,y);
            const std::ptrdiff_t sy=std::ptrdiff_t(dy)*w_;
            for(int k=1;k<=widthCap_;++k) {
                if(dx && dy && (cur[dx]<-1 || cur[sy]<-1)) break;
                cur+=dx+sy;
                const int v=*cur;
                if(v>=0)return {v,k};
                if(v< -1)break;
            }
            return {-1,0};
        }
        for (int k=1; k <= widthCap_; ++k) {
            if (!Valid(x+dx,y+dy)) break;
            // Do not stride diagonally around ink/alpha at corners.
            if (dx && dy && (At(x+dx,y)<-1 || At(x,y+dy)<-1)) break;
            x += dx; y += dy;
            const int i = At(x,y);
            if (i>=0) return {i,k};
            if (i < -1) break;
        }
        return {-1,0};
    }
};

} // namespace celrestore::key_safe
