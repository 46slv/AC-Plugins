// Copyright 2026 CelRestore contributors. Licensed under the Apache License, Version 2.0.
// Ported into AC Suite (Item 212) verbatim from CelRestore-ofx 27e3a94 except this
// notice header; see NOTICE and LICENSE at the suite root. Item 219 adds opt-in paths.
#include "celrestore/celrestore_core.h"

#include <algorithm>
#include <atomic>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <memory>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(_M_X64) || defined(__SSE2__)
#include <emmintrin.h>
#define CELRESTORE_SSE2 1
#else
#define CELRESTORE_SSE2 0
#endif

namespace celrestore {

// Bitwise integer-only SIMD helpers; no approximate arithmetic, no change
// to the palette or legacy comparison semantics. x64 includes SSE2; other
// architectures retain the original scalar exact-byte behavior.
static inline int EqualBitsRunEnd(const float* row,int keyX,int begin,int end) {
    const float* key=row+(size_t)keyX*4;
    int x=begin;
#if CELRESTORE_SSE2
    const __m128i q=_mm_loadu_si128(reinterpret_cast<const __m128i*>(key));
    // Only enter the 4-pixel path when the first pixel matches. Most random
    // color inputs then fall through quickly without scanning a full block.
    if (x<end && _mm_movemask_epi8(_mm_cmpeq_epi8(q,_mm_loadu_si128(
                            reinterpret_cast<const __m128i*>(row+(size_t)x*4))))==0xffff) {
        for (;x<=end-4;x+=4) {
            const auto* r=reinterpret_cast<const __m128i*>(row+(size_t)x*4);
            const __m128i a=_mm_cmpeq_epi8(q,_mm_loadu_si128(r));
            const __m128i b=_mm_cmpeq_epi8(q,_mm_loadu_si128(r+1));
            const __m128i c=_mm_cmpeq_epi8(q,_mm_loadu_si128(r+2));
            const __m128i d=_mm_cmpeq_epi8(q,_mm_loadu_si128(r+3));
            if (_mm_movemask_epi8(_mm_and_si128(_mm_and_si128(a,b),_mm_and_si128(c,d)))!=0xffff) break;
        }
    }
    while (x<end && _mm_movemask_epi8(_mm_cmpeq_epi8(q,_mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(row+(size_t)x*4))))==0xffff) ++x;
#else
    while (x<end && std::memcmp(key,row+(size_t)x*4,4*sizeof(float))==0) ++x;
#endif
    return x;
}

static inline void FillPixelRun(float* dst,const float* c,size_t length) {
#if CELRESTORE_SSE2
    const __m128i q=_mm_loadu_si128(reinterpret_cast<const __m128i*>(c));
    auto* p=reinterpret_cast<__m128i*>(dst);
    size_t k=0;
    for (;k+4<=length;k+=4) {
        _mm_storeu_si128(p+k,q); _mm_storeu_si128(p+k+1,q);
        _mm_storeu_si128(p+k+2,q); _mm_storeu_si128(p+k+3,q);
    }
    for (;k<length;++k) _mm_storeu_si128(p+k,q);
#else
    for (size_t k=0;k<length;++k) std::memcpy(dst+k*4,c,4*sizeof(float));
#endif
}

static float Clamp01(float v) {
    if (!(v >= 0.0f)) return 0.0f;  // NaN -> 0
    return v > 1.0f ? 1.0f : v;
}
static int q8(float v) {
    int q = (int)std::floor(v * 255.0f + 0.5f);
    return q < 0 ? 0 : (q > 255 ? 255 : q);
}
static int q16(float v) {
    int q = (int)std::floor(v * 65535.0f + 0.5f);
    return q < 0 ? 0 : (q > 65535 ? 65535 : q);
}
static Color WriteColor(const Color& c, BitDepth depth) {
    Color out = c;
    if (depth == BitDepth::U8) {
        out.r = q8(c.r)/255.0f; out.g = q8(c.g)/255.0f; out.b = q8(c.b)/255.0f; out.a = q8(c.a)/255.0f;
    } else if (depth == BitDepth::U16) {
        out.r = q16(c.r)/65535.0f; out.g = q16(c.g)/65535.0f; out.b = q16(c.b)/65535.0f; out.a = q16(c.a)/65535.0f;
    }
    return out;
}

bool IsActive(const Params& params) {
    if (params.colors.empty()) return false;
    if (params.colors.size() == 1) {
        const Color& c = params.colors[0];
        if (c.r == 0.0f && c.g == 0.0f && c.b == 0.0f) return false;
    }
    return true;
}

static inline float LumRGB(float r, float g, float b) {
    return 0.299f*r + 0.587f*g + 0.114f*b;
}

// Minimum luminance contrast between a 1px line core and its opposite
// neighbors. Excludes tiny AA-fringe dips (e.g. 0.992 next to 1.0) from both
// the auto palette and thin-line protection.
static const float kThinLineMinContrast = 0.05f;

// Item 219 thin-line auto palette: only strong 1px line cores are added.
// A core is an opaque pixel that is a strict local luminance extremum against
// both opposite neighbors AND is the most extreme pixel in its 3x3
// neighborhood (no neighbor is darker for a dark line / brighter for a light
// line) with contrast >= 0.2. AA intermediates adjacent to the core are
// therefore excluded. Colors are ranked by frequency (ties: first scan
// position), deduped with tolerance max(0.05, tolerance) against the uniform
// palette and each other, and capped at kMaxThinLineAutoColors.
static const float kThinLineAutoMinContrast = 0.2f;
static const float kThinLineAutoDedupeTol = 0.05f;
static const int kMaxThinLineAutoColors = 8;

static bool ThinLineCoreAutoAt(const float* data, int stride, int x, int y) {
    const float* cp = data + (size_t)y * stride + (size_t)x * 4;
    if (cp[3] != 1.0f) return false;
    float cr = cp[0], cg = cp[1], cb = cp[2];
    float lc = LumRGB(cr, cg, cb);
    // Only strong dark/bright line cores are palette candidates; mid-tone
    // local extrema are AA intermediates of a line against its background.
    if (!(lc < 0.3f || lc > 0.7f)) return false;
    // RGB under zero alpha is not evidence about a line. Ignore hidden
    // samples, whether the caller supplied straight or premultiplied input.
    bool candMin = false, candMax = false;
    auto considerAxis = [&](const float* a, const float* b) {
        if (a[3] < 0.5f || b[3] < 0.5f) return;
        const float la = LumRGB(a[0], a[1], a[2]);
        const float lb = LumRGB(b[0], b[1], b[2]);
        if (lc <= la && lc <= lb && (std::max(la, lb) - lc) >= kThinLineAutoMinContrast) candMin = true;
        if (lc >= la && lc >= lb && (lc - std::min(la, lb)) >= kThinLineAutoMinContrast) candMax = true;
    };
    considerAxis(cp - 4, cp + 4);
    considerAxis(cp - stride, cp + stride);
    if (!candMin && !candMax) return false;
    float minN = lc, maxN = lc;
    for (int dy = -1; dy <= 1; ++dy) {
        const float* row = data + (size_t)(y + dy) * stride + (size_t)x * 4;
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            const float* np = row + (size_t)dx * 4;
            if (np[3] < 0.5f) continue;
            const float ln = LumRGB(np[0], np[1], np[2]);
            minN = std::min(minN, ln);
            maxN = std::max(maxN, ln);
        }
    }
    if (candMin && lc <= minN && (maxN - lc) >= kThinLineAutoMinContrast) return true;
    if (candMax && lc >= maxN && (lc - minN) >= kThinLineAutoMinContrast) return true;
    return false;
}

struct ThinColorKey {
    uint32_t r, g, b;
    bool operator==(const ThinColorKey& o) const { return r == o.r && g == o.g && b == o.b; }
};
struct ThinColorKeyHash {
    size_t operator()(const ThinColorKey& k) const {
        uint64_t h = ((uint64_t)k.r * 0x9e3779b97f4a7c15ull) ^
                     ((uint64_t)k.g * 0xbf58476d1ce4e5b9ull) ^
                     ((uint64_t)k.b * 0x94d049bb133111ebull);
        h ^= h >> 29; h *= 0xbf58476d1ce4e5b9ull; h ^= h >> 32;
        return (size_t)h;
    }
};
struct ThinColorEntry {
    Color c;
    uint32_t count;
    uint32_t first;
};
using ThinColorMap = std::unordered_map<ThinColorKey, ThinColorEntry, ThinColorKeyHash>;

static inline ThinColorKey ThinKeyOf(const float* cp) {
    ThinColorKey k;
    std::memcpy(&k.r, cp + 0, 4);
    std::memcpy(&k.g, cp + 1, 4);
    std::memcpy(&k.b, cp + 2, 4);
    return k;
}

static void RecordThinColor(const float* data,int width,int stride,int x,int y,const float* cp,
                            ThinColorMap& map) {
    constexpr size_t kMaxKeysPerBand=8192;
    if (cp[3] != 1.0f) return;
    const float* lp = cp - 4; const float* rp = cp + 4;
    const float* up = cp - (size_t)stride; const float* dn = cp + (size_t)stride;
    float cr = cp[0], cg = cp[1], cb = cp[2];
    if (lp[0]==cr && lp[1]==cg && lp[2]==cb && rp[0]==cr && rp[1]==cg && rp[2]==cb &&
        up[0]==cr && up[1]==cg && up[2]==cb && dn[0]==cr && dn[1]==cg && dn[2]==cb) return;
    if (!ThinLineCoreAutoAt(data, stride, x, y)) return;
    ThinColorKey key = ThinKeyOf(cp);
    auto it = map.find(key);
    if (it != map.end()) {
        ++it->second.count;
    } else if (map.size() < kMaxKeysPerBand) {
        ThinColorEntry e;
        e.c.r = cr; e.c.g = cg; e.c.b = cb; e.c.a = 1.0f;
        e.count = 1;
        e.first = (uint32_t)((size_t)y * (size_t)width + (size_t)x);
        map.emplace(key, e);
    }
}

static void MergeThinColors(ThinColorMap& merged,const ThinColorMap& band) {
    for (const auto& kv : band) {
        auto it=merged.find(kv.first);
        if (it==merged.end()) merged.emplace(kv.first,kv.second);
        else {
            it->second.count+=kv.second.count;
            it->second.first=std::min(it->second.first,kv.second.first);
        }
    }
}

static void AppendThinColors(const ThinColorMap& merged,std::vector<Color>& out,int cap,float tolerance) {
    const float dedupeTol=std::max(tolerance,kThinLineAutoDedupeTol);
    const int thinCap=std::min(cap,kMaxThinLineAutoColors);
    if (merged.empty()) return;
    std::vector<ThinColorEntry> entries;
    entries.reserve(merged.size());
    for (const auto& kv : merged) entries.push_back(kv.second);
    std::sort(entries.begin(), entries.end(), [](const ThinColorEntry& a, const ThinColorEntry& b) {
        if (a.count != b.count) return a.count > b.count;
        return a.first < b.first;
    });
    int added = 0;
    for (const ThinColorEntry& e : entries) {
        if (added >= thinCap || (int)out.size() >= cap) break;
        bool dup = false;
        for (const Color& o : out) {
            if (std::fabs(e.c.r-o.r) <= dedupeTol && std::fabs(e.c.g-o.g) <= dedupeTol &&
                std::fabs(e.c.b-o.b) <= dedupeTol && std::fabs(e.c.a-o.a) <= dedupeTol) { dup = true; break; }
        }
        if (dup) continue;
        out.push_back(e.c);
        ++added;
    }
}

// Reuse one bounded worker team within a render, not across frames or DLL
// lifetime. Preserve the exact prior per-phase band ranges and ordering.
class FrameTeam {
    std::mutex mutex_;
    std::condition_variable wake_, done_;
    std::vector<std::thread> workers_;
    std::function<void(int)> task_;
    std::exception_ptr error_;
    uint64_t epoch_ = 0;
    int active_ = 0, pending_ = 0;
    bool stop_ = false;
    void worker(int id) {
        uint64_t seen=0;
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            wake_.wait(lock,[&]{return stop_ || epoch_!=seen;});
            if (stop_) return;
            seen=epoch_;
            if (id>=active_) continue;
            lock.unlock();
            std::exception_ptr e;
            try { task_(id); } catch (...) { e=std::current_exception(); }
            lock.lock();
            if (e && !error_) error_=e;
            if (--pending_==0) done_.notify_one();
        }
    }
    void close() {
        {std::lock_guard<std::mutex> lock(mutex_); stop_=true;}
        wake_.notify_all();
        for (auto& t:workers_) if (t.joinable()) t.join();
        workers_.clear();
    }
public:
    explicit FrameTeam(int nt) {
        try {
            workers_.reserve((size_t)std::max(0,nt-1));
            for (int i=0;i<nt-1;++i) workers_.emplace_back([this,i]{worker(i);});
        } catch (...) {
            // A resource-limited host must still compute the original band
            // partitions in order, not fail or change palette band caps.
            close();
        }
    }
    FrameTeam(const FrameTeam&)=delete;
    FrameTeam& operator=(const FrameTeam&)=delete;
    ~FrameTeam() { close(); }
    template<class F> void run(int n,F&& fn) {
        if (n<=1 || (int)workers_.size()<n-1) {
            for (int i=0;i<n;++i) fn(i);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            error_=nullptr;
            task_=[&fn](int i){fn(i);};
            active_=pending_=n-1;
            ++epoch_;
        }
        wake_.notify_all();
        std::exception_ptr callerError;
        try { fn(n-1); } catch (...) { callerError=std::current_exception(); }
        std::unique_lock<std::mutex> lock(mutex_);
        done_.wait(lock,[&]{return pending_==0;});
        task_={};
        if (callerError) std::rethrow_exception(callerError);
        if (error_) std::rethrow_exception(error_);
    }
};
template<class F> static void DispatchBands(int n,FrameTeam* team,F&& fn) {
    if (n<=1) {fn(0);return;}
    if (team) {team->run(n,fn);return;}
    FrameTeam local(n);
    local.run(n,fn);
}

static void ScanThinLineColors(const float* data, int width, int height, int stride,
                               std::vector<Color>& out, int cap, float tolerance, FrameTeam* team) {
    if ((int)out.size() >= cap) return;
    if (!data || width < 3 || height < 3) return;
    auto scanRange = [&](int y0, int y1, ThinColorMap& map) {
        for (int y = y0; y < y1; ++y) {
            const float* row = data + (size_t)y * stride;
            for (int x = 1; x < width - 1; ++x) {
                const float* cp = row + (size_t)x * 4;
                RecordThinColor(data, width, stride, x, y, cp, map);
            }
        }
    };
    ThinColorMap merged;
    const size_t total = (size_t)width * (size_t)height;
    if (total >= 262144 && width > 2 && height > 2) {
        unsigned hc = std::thread::hardware_concurrency();
        int nt = hc ? (int)hc : 1;
        if (nt > 32) nt = 32;
        if (nt > height - 2) nt = height - 2;
        if (nt > 1) {
            std::vector<ThinColorMap> maps(nt);
            const int rows = height - 2;
            const int chunk = (rows + nt - 1) / nt;
            DispatchBands(nt,team,[&](int t) {
                const int y0=1+t*chunk;
                const int y1=t==nt-1?height-1:std::min(height-1,y0+chunk);
                if(y0<y1) scanRange(y0,y1,maps[t]);
            });
            for (const auto& m : maps) MergeThinColors(merged,m);
        } else {
            scanRange(1, height - 1, merged);
        }
    } else {
        scanRange(1, height - 1, merged);
    }
    AppendThinColors(merged,out,cap,tolerance);
}

// Exact-scan source proof used only for full-frame float fast-path. A run's
// representative has all exponent and alpha bits of the run relevant here:
// numeric equality can also merge signed zero, whose exponent is unchanged
// and whose alpha still cannot be 1.0. Identical consecutive rows reuse proof.
struct SourceProof {
    std::atomic<uint32_t> expOr{0}, alphaDiff{0};
    bool complete=false;
    bool requireOpaque=false;
    bool valid() const {
        return complete && expOr.load(std::memory_order_relaxed)!=0x7f800000u &&
               (!requireOpaque || alphaDiff.load(std::memory_order_relaxed)==0);
    }
};
static void ScanAutoColorsImpl(const float* data, int width, int height, int stride,
                    std::vector<Color>& out, int cap, float tolerance,
                    bool includeThinLines, FrameTeam* team, SourceProof* proof=nullptr) {
    if (cap <= 0) return;
    if (!data || width <= 0 || height <= 0) return;
    const float dedupeTol = tolerance > 0.0002f ? tolerance : 0.0002f;  // max(0.0002, tol); NaN->0.0002
    const bool exact = !(tolerance > 0.0f);
    // Large images: parallel exact-equivalent scan. Each row band collects the
    // exact-distinct colors of its uniform pixels in first-occurrence order;
    // a sequential merge then applies the tolerance dedupe + cap in scan order.
    // (An exact-duplicate pixel can never change the added set: if its color was
    // added it is a dup, and if it was skipped for being within tolerance of an
    // added color it stays a dup. So deduping exact colors first is safe.)
    if ((size_t)width * (size_t)height >= 262144 && width > 2 && height > 2) {
        unsigned hc = std::thread::hardware_concurrency();
        int nt = hc ? (int)hc : 1;
        if (nt > 32) nt = 32;
        if (nt > 1 && height - 2 < nt) nt = height - 2;
        if (nt > 1) {
            struct BandHash {
                std::vector<uint64_t> k1, k2;
                std::vector<char> occ;
                size_t used = 0;
                static uint64_t mix(uint64_t x) { x += 0x9e3779b97f4a7c15ull; x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull; x = (x ^ (x >> 27)) * 0x94d049bb133111ebull; return x ^ (x >> 31); }
                void init(size_t pow2) { k1.assign(pow2, 0); k2.assign(pow2, 0); occ.assign(pow2, 0); used = 0; }
                void grow() {
                    std::vector<uint64_t> ok1 = std::move(k1), ok2 = std::move(k2);
                    std::vector<char> oo = std::move(occ);
                    init(oo.size() ? oo.size() * 2 : 1024);
                    for (size_t i = 0; i < oo.size(); ++i) if (oo[i]) insertRaw(ok1[i], ok2[i]);
                }
                void insertRaw(uint64_t a, uint64_t b) {
                    size_t mask = k1.size() - 1;
                    size_t h = (size_t)mix(a * 1000003ull ^ b) & mask;
                    while (occ[h]) h = (h + 1) & mask;
                    occ[h] = 1; k1[h] = a; k2[h] = b; ++used;
                }
                bool seenOrInsert(uint64_t a, uint64_t b) {
                    if (k1.empty()) init(1024);
                    if ((used + 1) * 10 > k1.size() * 7) grow();
                    size_t mask = k1.size() - 1;
                    size_t h = (size_t)mix(a * 1000003ull ^ b) & mask;
                    while (occ[h]) { if (k1[h] == a && k2[h] == b) return true; h = (h + 1) & mask; }
                    occ[h] = 1; k1[h] = a; k2[h] = b; ++used;
                    return false;
                }
            };
            std::vector<std::vector<Color>> bandCands(nt);
            std::vector<ThinColorMap> bandThin(includeThinLines && exact ? nt : 0);
            auto scanBand = [&](int band, int y0, int y1) {
                BandHash hash;
                uint64_t prev1 = 0, prev2 = 0;
                bool prevUniform = false;
                for (int y = y0; y < y1; ++y) {
                    const float* row = data + (size_t)y * stride;
                    for (int x = 1; x < width - 1; ++x) {
                        const float* cp = row + (size_t)x * 4;
                        float cr = cp[0], cg = cp[1], cb = cp[2], ca = cp[3];
                        if (ca != 1.0f) { prevUniform = false; continue; }
                        bool uniform = true;
                        for (int dy = -1; dy <= 1 && uniform; ++dy) {
                            const float* nrow = data + (size_t)(y + dy) * stride + (size_t)x * 4;
                            for (int dx = -1; dx <= 1; ++dx) {
                                if (dx == 0 && dy == 0) continue;
                                const float* np = nrow + (size_t)dx * 4;
                                if (exact) {
                                    if (!(np[0]==cr && np[1]==cg && np[2]==cb && np[3]==ca)) { uniform = false; break; }
                                } else {
                                    if (!(std::fabs(np[0]-cr) <= tolerance && std::fabs(np[1]-cg) <= tolerance &&
                                          std::fabs(np[2]-cb) <= tolerance && std::fabs(np[3]-ca) <= tolerance)) { uniform = false; break; }
                                }
                            }
                        }
                        if (!uniform) { prevUniform = false; continue; }
                        uint64_t b1, b2;
                        std::memcpy(&b1, cp, 8); std::memcpy(&b2, cp + 2, 8);
                        if (prevUniform && b1 == prev1 && b2 == prev2) continue;  // exact dup of previous uniform
                        prev1 = b1; prev2 = b2; prevUniform = true;
                        if (hash.seenOrInsert(b1, b2)) continue;
                        Color cc; cc.r = cr; cc.g = cg; cc.b = cb; cc.a = 1.0f;
                        bandCands[band].push_back(cc);
                    }
                }
            };
            // Exact-tolerance fast path: a pixel is uniform iff the runs of
            // equal color in rows y-1, y, y+1 all cover x with that color.
            // Walk run intersections (O(runs) per row) instead of 8 neighbors/pixel.
            auto scanBandExact = [&](int band, int y0, int y1) {
                struct Run { int s, e; float c[4]; };
                uint32_t bandExp=0, bandAlpha=0;
                auto computeRuns = [&](int yy, std::vector<Run>& rs, const std::vector<Run>* previous) {
                    const float* row = data + (size_t)yy * stride;
                    // Exact byte equality of consecutive rows proves their
                    // run boundaries and representative bit patterns equal.
                    // Preserve scan order and thin-line inspection; reuse
                    // vector capacity instead of allocating each row.
                    if (previous && yy>0 && std::memcmp(row,row-stride,(size_t)width*4*sizeof(float))==0) {
                        rs.assign(previous->begin(),previous->end());
                        return;
                    }
                    rs.clear();
                    int start = 0;
                    for (int x = 1; x < width;) {
                        x=EqualBitsRunEnd(row,start,x,width);
                        if (x>=width) break;
                        const float* a = row + (size_t)start * 4;
                        const float* b = row + (size_t)x * 4;
                        if (!(b[0]==a[0] && b[1]==a[1] && b[2]==a[2] && b[3]==a[3])) {
                            Run r; r.s = start; r.e = x; r.c[0]=a[0]; r.c[1]=a[1]; r.c[2]=a[2]; r.c[3]=a[3]; rs.push_back(r);
                            start = x;
                        }
                        ++x;
                    }
                    { const float* a = row + (size_t)start * 4; Run r; r.s = start; r.e = width; r.c[0]=a[0]; r.c[1]=a[1]; r.c[2]=a[2]; r.c[3]=a[3]; rs.push_back(r); }
                    if (proof) for (const Run& r:rs) {
                        uint32_t b[4]; std::memcpy(b,r.c,sizeof(b));
                        bandExp |= (b[0]|b[1]|b[2]|b[3]) & 0x7f800000u;
                        bandAlpha |= b[3]^0x3f800000u;
                    }
                };
                BandHash hash;
                if (y0 >= y1) return;
                std::vector<Run> rUp,rMid,rDn;
                computeRuns(y0-1,rUp,nullptr);
                computeRuns(y0,rMid,&rUp);
                computeRuns(y0+1,rDn,&rMid);
                auto sameRunColor = [](const Run& a, const Run& b) { return a.c[0]==b.c[0] && a.c[1]==b.c[1] && a.c[2]==b.c[2] && a.c[3]==b.c[3]; };
                for (int y = y0; y < y1; ++y) {
                    size_t pu = 0, pl = 0;
                    for (size_t mi = 0; mi < rMid.size(); ++mi) {
                        const Run& m = rMid[mi];
                        while (pu < rUp.size() && rUp[pu].e <= m.s) ++pu;
                        while (pl < rDn.size() && rDn[pl].e <= m.s) ++pl;
                        if (m.c[3] != 1.0f) continue;
                        int checked = std::max(m.s,1);
                        auto inspectThinUntil = [&](int end) {
                            if (bandThin.empty()) return;
                            const float* row=data+(size_t)y*stride;
                            end=std::min(end,width-1);
                            for (int x=checked; x<end; ++x)
                                RecordThinColor(data,width,stride,x,y,row+(size_t)x*4,bandThin[band]);
                            checked=std::max(checked,end);
                        };
                        int cur = m.s;
                        size_t u = pu, l = pl;
                        while (cur < m.e && u < rUp.size() && l < rDn.size()) {
                            int segEnd = std::min(m.e, std::min(rUp[u].e, rDn[l].e));
                            if (segEnd > cur && sameRunColor(rUp[u], m) && sameRunColor(rDn[l], m)) {
                                int cs = std::max(cur + 1, 1), ce = std::min(segEnd - 1, width - 1);
                                if (cs < ce) {
                                    // A uniform 3x3 interior cannot be a thin-line
                                    // extremum. Visit only the uncovered run spans.
                                    inspectThinUntil(cs);
                                    checked=ce;
                                    uint64_t b1, b2;
                                    std::memcpy(&b1, m.c, 8); std::memcpy(&b2, m.c + 2, 8);
                                    if (!hash.seenOrInsert(b1, b2)) {
                                        Color cc; cc.r=m.c[0]; cc.g=m.c[1]; cc.b=m.c[2]; cc.a=1.0f;
                                        bandCands[band].push_back(cc);
                                    }
                                }
                            }
                            cur = segEnd;
                            if (u < rUp.size() && rUp[u].e <= cur) ++u;
                            if (l < rDn.size() && rDn[l].e <= cur) ++l;
                        }
                        inspectThinUntil(m.e);
                    }
                    if (y + 1 < y1) {
                        rUp.swap(rMid); rMid.swap(rDn);
                        computeRuns(y+2,rDn,&rMid);
                    }
                }
                if (proof) {
                    proof->expOr.fetch_or(bandExp,std::memory_order_relaxed);
                    proof->alphaDiff.fetch_or(bandAlpha,std::memory_order_relaxed);
                }
            };
            auto dispatchBand = [&](int band, int y0, int y1) {
                if (exact) scanBandExact(band, y0, y1); else scanBand(band, y0, y1);
            };
            const int rows = height - 2;  // y in [1, height-1)
            const int chunk = (rows + nt - 1) / nt;
            DispatchBands(nt,team,[&](int t) {
                const int y0=1+t*chunk;
                const int y1=t==nt-1?height-1:std::min(height-1,y0+chunk);
                if(y0<y1) dispatchBand(t,y0,y1);
            });
            if (proof && exact) {
                // Band row runs include y0-1 and y1; across indexed bands
                // their union covers all rows, including both border rows.
                proof->complete=true;
                if (!proof->valid()) return;
            }
            for (int b = 0; b < nt; ++b) {
                for (const Color& c : bandCands[b]) {
                    if ((int)out.size() >= cap) return;
                    bool dup = false;
                    for (const Color& e : out) {
                        if (std::fabs(c.r-e.r) <= dedupeTol && std::fabs(c.g-e.g) <= dedupeTol &&
                            std::fabs(c.b-e.b) <= dedupeTol && std::fabs(c.a-e.a) <= dedupeTol) { dup = true; break; }
                    }
                    if (!dup) out.push_back(c);
                }
            }
            if (!bandThin.empty()) {
                ThinColorMap merged;
                for (const auto& band : bandThin) MergeThinColors(merged,band);
                AppendThinColors(merged,out,cap,tolerance);
            } else if (includeThinLines) {
                ScanThinLineColors(data,width,height,stride,out,cap,tolerance,team);
            }
            return;
        }
    }
    for (int y = 1; y < height - 1 && (int)out.size() < cap; ++y) {
        const float* row = data + (size_t)y * stride;
        for (int x = 1; x < width - 1 && (int)out.size() < cap; ++x) {
            const float* cp = row + (size_t)x * 4;
            float cr = cp[0], cg = cp[1], cb = cp[2], ca = cp[3];
            if (ca != 1.0f) continue;
            // Dedupe first: a duplicate can never be added, uniform or not.
            // This makes flat regions (the common 4K case) O(found) with no neighbor scan.
            bool dup = false;
            for (const Color& e : out) {
                if (std::fabs(cr-e.r) <= dedupeTol && std::fabs(cg-e.g) <= dedupeTol &&
                    std::fabs(cb-e.b) <= dedupeTol && std::fabs(ca-e.a) <= dedupeTol) { dup = true; break; }
            }
            if (dup) continue;
            bool uniform = true;
            for (int dy = -1; dy <= 1 && uniform; ++dy) {
                const float* nrow = data + (size_t)(y + dy) * stride + (size_t)x * 4;
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    const float* np = nrow + (size_t)dx * 4;
                    if (exact) {
                        if (!(np[0]==cr && np[1]==cg && np[2]==cb && np[3]==ca)) { uniform = false; break; }
                    } else {
                        if (!(std::fabs(np[0]-cr) <= tolerance && std::fabs(np[1]-cg) <= tolerance &&
                              std::fabs(np[2]-cb) <= tolerance && std::fabs(np[3]-ca) <= tolerance)) { uniform = false; break; }
                    }
                }
            }
            if (!uniform) continue;
            Color cc; cc.r = cr; cc.g = cg; cc.b = cb; cc.a = 1.0f;
            out.push_back(cc);
        }
    }
    if (includeThinLines) ScanThinLineColors(data, width, height, stride, out, cap, tolerance, team);
}

void ScanAutoColors(const float* data, int width, int height, int stride,
                    std::vector<Color>& out, int cap, float tolerance,
                    bool includeThinLines) {
    ScanAutoColorsImpl(data,width,height,stride,out,cap,tolerance,includeThinLines,nullptr);
}

// ---- helpers (contract §2.5 math, unchanged) ----
static inline float DistSq(const Color& a, const Color& b) {
    float dr=a.r-b.r, dg=a.g-b.g, db=a.b-b.b;
    return dr*dr+dg*dg+db*db;
}
static inline float Dist(const Color& a, const Color& b) { return std::sqrt(DistSq(a,b)) + 0.0001f; }
static inline float Luminance(const Color& c) { return 0.299f*c.r + 0.587f*c.g + 0.114f*c.b; }

static float PairCostImpl(const Color& P, const Color& C1, const Color& C2, float& d1, float& d2) {
    d1 = Dist(P,C1); d2 = Dist(P,C2);
    float dr=C2.r-C1.r, dg=C2.g-C1.g, db=C2.b-C1.b;
    float dd = dr*dr+dg*dg+db*db;
    float tt;
    if (dd == 0.0f) tt = NAN;
    else tt = ((P.g-C1.g)*dg + (P.r-C1.r)*dr + (P.b-C1.b)*db) / dd;
    if (std::isnan(tt)) return NAN;
    if (tt < 1.0f) {
        if (tt > 0.0f) {
            Color A; A.r=Clamp01(P.r-dr*tt); A.g=Clamp01(P.g-dg*tt); A.b=Clamp01(P.b-db*tt);
            float s = 1.0f-tt;
            Color B; B.r=Clamp01((P.r-s*A.r)/tt); B.g=Clamp01((P.g-s*A.g)/tt); B.b=Clamp01((P.b-s*A.b)/tt);
            float sa = std::sqrt(DistSq(A,C1)) + 0.0001f;
            float sb = std::sqrt(DistSq(B,C2));
            return (sb+0.0001f)+sa;
        }
        return d1;
    }
    return d2;
}

// Item 219 blend gate: a pixel is explainable as a blend of C1 and C2 when its
// projection onto the RGB segment lies inside (0.05, 0.95) and the residual
// distance to the segment is <= 0.35 * |C2 - C1| (old suite threshold).
// Returns the legacy PairCost when the gate passes, otherwise a large cost.
static float PairCostGated(const Color& P, const Color& C1, const Color& C2,
                           float& d1, float& d2, bool& pass) {
    pass = false;
    const float dr = C2.r - C1.r, dg = C2.g - C1.g, db = C2.b - C1.b;
    const float dd = dr*dr + dg*dg + db*db;
    if (dd == 0.0f) return 1e9f;
    const float tt = ((P.g - C1.g)*dg + (P.r - C1.r)*dr + (P.b - C1.b)*db) / dd;
    if (!(tt > 0.05f && tt < 0.95f)) return 1e9f;
    const float rr = P.r - (C1.r + dr*tt);
    const float rg = P.g - (C1.g + dg*tt);
    const float rb = P.b - (C1.b + db*tt);
    pass = rr*rr + rg*rg + rb*rb <= (0.35f*0.35f)*dd;
    if (!pass) return 1e9f;
    return PairCostImpl(P, C1, C2, d1, d2);
}

// flag via per-worker stamp array; stampVal is current mark (>0)
struct FlagSet {
    std::vector<int> stamp;
    int cur = 0;
    void init(int n) { stamp.assign(n, 0); cur = 0; }
    void begin() { ++cur; if (cur == 2000000000) { std::fill(stamp.begin(), stamp.end(), 0); cur = 1; } }
    void set(int i) { stamp[i] = cur; }
    bool get(int i) const { return stamp[i] == cur; }
};

// A frame-local, per-band, exact-key memo; never carries state to another
// frame or changes any search tolerance, order, distance or tie-breaking.
// A collision simply recomputes the original search.
struct PixelMemo {
    struct Entry { uint64_t a=0, b=0; int value=0; bool valid=false; };
    static constexpr size_t kSize=2048;
    Entry last;
    std::array<Entry,kSize> table{};
    template<class F> int query(const float* pixel, bool useTable, F&& compute) {
        uint64_t a,b;
        std::memcpy(&a,pixel,8); std::memcpy(&b,pixel+2,8);
        if (last.valid && last.a==a && last.b==b) return last.value;
        if (!useTable) { last={a,b,compute(),true}; return last.value; }
        uint64_t key=a*0x9e3779b97f4a7c15ull ^ b*0xbf58476d1ce4e5b9ull;
        key ^= key >> 29; key*=0x94d049bb133111ebull; key ^= key >> 31;
        Entry& e=table[(size_t)key&(kSize-1)];
        if (!e.valid || e.a!=a || e.b!=b) e={a,b,compute(),true};
        last=e;
        return e.value;
    }
};

template <typename F>
static void RunBands(int H, int W, int threadsReq, FrameTeam* team, F&& fn) {
    int nt = threadsReq;
    if (nt <= 0) {
        unsigned hc = std::thread::hardware_concurrency();
        nt = hc ? (int)hc : 1;
    }
    if (nt > 32) nt = 32;
    if (nt > H) nt = H;
    if (nt < 1) nt = 1;
    // Avoid thread spawn overhead on tiny images (result identical either way).
    if ((long long)W * H < 65536) nt = 1;
    if (nt == 1) { fn(0, H, 0); return; }
    int chunk = (H + nt - 1) / nt;
    DispatchBands(nt,team,[&](int t) {
        int y0=t*chunk, y1=t==nt-1?H:std::min(H,y0+chunk);
        if(y0<y1) fn(y0,y1,t);
    });
}

static bool RenderImpl(const float* src, int srcStride, float* dst, int dstStride,
            int width, int height, const Params& params, BitDepth depth,
            SourceProof* proof) {
    if (!src || !dst) return false;
    if (width <= 0 || height <= 0) return false;
    const int W = width, H = height;
    const size_t N = (size_t)W * H;
    unsigned hc=std::thread::hardware_concurrency();
    const int hw=hc?(int)hc:1;
    int teamN=(N>=65536)?(params.threads>0?params.threads:hw):1;
    if(params.useAutoColors && N>=262144 && W>2 && H>2)
        teamN=std::max(teamN,std::min(hw,H-2));
    FrameTeam team(std::min(32,std::max(1,std::min(H,teamN))));

    float tol = params.autoColorTolerance;
    if (std::isnan(tol)) tol = 0.0f;
    if (tol < 0.0f) tol = 0.0f; else if (tol > 0.1f) tol = 0.1f;

    float alphaThr = params.alphaThreshold;
    if (std::isnan(alphaThr)) alphaThr = 0.5f;
    if (alphaThr < 0.0f) alphaThr = 0.0f; else if (alphaThr > 1.0f) alphaThr = 1.0f;

    std::vector<Color> palette = params.colors;
    for (auto& c : palette) c.a = 1.0f;
    if (params.useAutoColors) {
        std::vector<Color> autos;
        ScanAutoColorsImpl(src, W, H, srcStride, autos, params.maxAutoColors, tol, params.thinLineAutoColors,&team,proof);
        palette.insert(palette.end(), autos.begin(), autos.end());
    }
    // No destination writes, allocation of destination-dependent state, or
    // pixel classification before the proof succeeds.
    if (proof && !proof->valid()) return false;
    bool passthrough = palette.empty() ||
        (palette.size()==1 && palette[0].r==0.0f && palette[0].g==0.0f && palette[0].b==0.0f);
    if (passthrough) {
        RunBands(H, W, params.threads, &team, [&](int y0, int y1, int) {
            for (int y = y0; y < y1; ++y) {
                const float* s = src + (size_t)y*srcStride;
                float* d = dst + (size_t)y*dstStride;
                if (d != s) std::memcpy(d, s, (size_t)W*4*sizeof(float));
                if (!(params.linePreserve && params.hardenAlpha)) continue;
                for (int x = 0; x < W; ++x) {
                    float* v = d + (size_t)x*4;
                    if (v[3] == 0.0f || v[3] < alphaThr) { v[0]=v[1]=v[2]=1.0f; v[3]=0.0f; }
                }
            }
        });
        return true;
    }
    const int n = (int)palette.size();

    // Source access: direct when src!=dst; snapshot copy only on alias.
    std::unique_ptr<float[]> aliasBuf;
    const float* sbase = src;
    int sStride = srcStride;
    if (src == dst) {
        aliasBuf.reset(new float[N*4]);
        for (int y = 0; y < H; ++y)
            std::memcpy(&aliasBuf[(size_t)y*W*4], src + (size_t)y*srcStride, (size_t)W*4*sizeof(float));
        sbase = aliasBuf.get();
        sStride = W*4;
    }
    auto srcPx = [&](int x, int y) -> const float* { return sbase + (size_t)y*sStride + (size_t)x*4; };

    // Precomputed palette written colors + quantized forms + luminances.
    std::vector<Color> palW(n);
    std::vector<std::array<int,4>> palQ(n);
    std::vector<float> palLum(n);
    for (int i = 0; i < n; ++i) {
        palW[i] = WriteColor(palette[i], depth);
        if (depth==BitDepth::U8) palQ[i] = {q8(palette[i].r),q8(palette[i].g),q8(palette[i].b),q8(1.0f)};
        else if (depth==BitDepth::U16) palQ[i] = {q16(palette[i].r),q16(palette[i].g),q16(palette[i].b),q16(1.0f)};
        palLum[i] = Luminance(palette[i]);
    }
    // Unique palette entries (exact RGB equality) mapped to their first index.
    // Distance/Same depend only on the color, so searching uniques and mapping
    // back to the first occurrence preserves found/nearest indices exactly
    // (matters when auto colors duplicate user colors).
    std::vector<int> uniqIdx;
    for (int i = 0; i < n; ++i) {
        bool dup = false;
        for (int j : uniqIdx) if (palette[j].r==palette[i].r && palette[j].g==palette[i].g && palette[j].b==palette[i].b) { dup = true; break; }
        if (!dup) uniqIdx.push_back(i);
    }
    const float sameDsMax = (depth==BitDepth::U8) ? 3.0f*(1.0f/255.0f)*(1.0f/255.0f)
                              : (depth==BitDepth::U16) ? 3.0f*(1.0f/65535.0f)*(1.0f/65535.0f)
                              : 3.1e-8f;  // Same(F32) needs each |diff|<=1e-4 -> ds<=3e-8 (+rounding margin)
    // The ds gate is a necessary condition for Same only when quantization cannot
    // clamp (F32 always; U8/U16 only when source+palette RGB are within [0,1]).
    bool palInRangeAll = true;
    for (int i = 0; i < n; ++i) { const Color& c = palette[i]; if (!(c.r>=0.0f && c.r<=1.0f && c.g>=0.0f && c.g<=1.0f && c.b>=0.0f && c.b<=1.0f)) palInRangeAll = false; }
    const Color transpWhiteW = WriteColor(Color{1,1,1,0}, depth);
    const Color opaqueBlackW = WriteColor(Color{0,0,0,1}, depth);

    // The A classification is immutable after Pass 1. Keep B separate,
    // so Pass 2 workers never read a word another worker updates. Allocate
    // and populate B only if partial-alpha hardening needs Pass 3; for opaque
    // frames this halves the index working set. Both together use the same
    // bytes/pixel as the former packed A|B representation.
    const bool packed = n < 32000;
    thread_local std::vector<uint16_t> tlA16, tlB16;
    thread_local std::vector<int> tlA, tlB;
    uint16_t* a16 = nullptr; uint16_t* b16 = nullptr;
    int* a32 = nullptr; int* b32 = nullptr;
    if (packed) { if (tlA16.size() < N) tlA16.resize(N); a16=tlA16.data(); }
    else { if (tlA.size() < N) tlA.resize(N); a32=tlA.data(); }
    auto getA = [&](size_t pp) -> int { return packed ? (int)a16[pp] - 1 : a32[pp]; };
    auto getB = [&](size_t pp) -> int { return packed ? (int)b16[pp] - 1 : b32[pp]; };
    auto setB = [&](size_t pp, int v) { if (packed) b16[pp] = (uint16_t)(v+1); else b32[pp] = v; };

    // Pass 1 pixel-class counts (drive Pass 2/3 skipping; results identical).
    std::atomic<long long> cntA0{0}, cntPartial{0}, cntOpaqueNonexact{0};
    RunBands(H, W, params.threads, &team, [&](int y0, int y1, int) {
        long long lA0 = 0, lPartial = 0, lOpaque = 0;
        PixelMemo exactMemo;
        for (int y = y0; y < y1; ++y) {
            const float* srow = sbase + (size_t)y*sStride;
            float* drow = dst + (size_t)y*dstStride;
            for (int x = 0; x < W;) {
                const float* sp = srow + (size_t)x*4;
                float* dp = drow + (size_t)x*4;
                size_t pos = (size_t)y*W + x;
                // Same source bytes plus identical frame-local palette imply
                // identical classification. Process flat horizontal runs in
                // bulk (the common opaque cel/compressed-video case).
                const int end=EqualBitsRunEnd(srow,x,x+1,W);
                const size_t length=(size_t)(end-x);
                Color s{sp[0],sp[1],sp[2],sp[3]};
                // nearest (RGB) over palette, first minimum wins
                int found = exactMemo.query(sp,uniqIdx.size()>=8,[&]() {
                    int found = -1;
                    // quantized source for U8/U16 Same()
                    int sq[4] = {0,0,0,0};
                    if (depth==BitDepth::U8) { sq[0]=q8(s.r); sq[1]=q8(s.g); sq[2]=q8(s.b); sq[3]=q8(s.a); }
                    else if (depth==BitDepth::U16) { sq[0]=q16(s.r); sq[1]=q16(s.g); sq[2]=q16(s.b); sq[3]=q16(s.a); }
                    bool useGate = (depth==BitDepth::F32) || (palInRangeAll && s.r>=0.0f && s.r<=1.0f && s.g>=0.0f && s.g<=1.0f && s.b>=0.0f && s.b<=1.0f);
                    for (int ui = 0; ui < (int)uniqIdx.size(); ++ui) {
                        if (found >= 0) break;  // first Same wins; nothing else needed per entry
                        int i = uniqIdx[ui];
                        float ds = DistSq(s, palette[i]);
                        if (found < 0 && (!useGate || ds <= sameDsMax)) {
                            bool same;
                            if (ds == 0.0f) {
                                // RGB identical: Same reduces to the alpha comparison.
                                if (depth==BitDepth::U8 || depth==BitDepth::U16) same = (sq[3]==palQ[i][3]);
                                else same = std::fabs(s.a-palette[i].a)<=0.0001f;
                                if (same) found = i;
                                continue;
                            }
                            if (depth==BitDepth::U8 || depth==BitDepth::U16)
                                same = (sq[0]==palQ[i][0] && sq[1]==palQ[i][1] && sq[2]==palQ[i][2] && sq[3]==palQ[i][3]);
                            else
                                same = std::fabs(s.r-palette[i].r)<=0.0001f && std::fabs(s.g-palette[i].g)<=0.0001f &&
                                       std::fabs(s.b-palette[i].b)<=0.0001f && std::fabs(s.a-palette[i].a)<=0.0001f;
                            if (same) found = i;
                        }
                    }
                    if (found < 0 && params.blendGate && params.useAutoColors && tol > 0.0f && s.a == 1.0f) {
                        // A color merged under the explicit palette tolerance is
                        // a fill, not an edge to resolve again in a later pass.
                        float nearest = 3.0f*tol*tol;
                        for (int i : uniqIdx) {
                            const Color& c=palette[i];
                            if (std::fabs(s.r-c.r)>tol || std::fabs(s.g-c.g)>tol || std::fabs(s.b-c.b)>tol) continue;
                            const float d=DistSq(s,c);
                            if (found < 0 || d < nearest) { nearest=d; found=i; }
                        }
                    }
                    return found;
                });
                if (s.a == 0.0f) {
                    lA0 += (long long)length;
                    std::memcpy(dp,sp,length*4*sizeof(float));
                    found=-1;
                } else {
                    if (found < 0) {
                        if (s.a == 1.0f) lOpaque += (long long)length; else lPartial += (long long)length;
                    }
                    const Color& w = found>=0 ? palW[found] : opaqueBlackW;
                    const float out[4]={w.r,w.g,w.b,w.a};
                    FillPixelRun(dp,out,length);
                }
                if (packed) std::fill_n(a16+pos,length,(uint16_t)(found+1));
                else std::fill_n(a32+pos,length,found);
                x=end;
            }
        }
        cntA0.fetch_add(lA0, std::memory_order_relaxed);
        cntPartial.fetch_add(lPartial, std::memory_order_relaxed);
        cntOpaqueNonexact.fetch_add(lOpaque, std::memory_order_relaxed);
    });

    // RingPick using nearest cache. Returns first index or -1.
    // When gate is true, only pairs that pass the Item 219 blend gate are
    // eligible; -1 means no pair explains the pixel as a 2-color blend.
    auto ringPick = [&](int x, int y, int r, const Color& P, FlagSet& fs,
                        int* candBuf, std::vector<int>& candBig, bool gate, PixelMemo& nearestMemo) -> int {
        fs.begin();
        for (int dy = -r; dy <= r; ++dy) {
            int ny = y+dy; if (ny < 0 || ny >= H) continue;
            size_t rowBase = (size_t)ny*W;
            for (int dx = -r; dx <= r; ++dx) {
                int nx = x+dx; if (nx < 0 || nx >= W) continue;
                size_t npos = rowBase + nx;
                int av = getA(npos);
                if (av >= 0) fs.set(av);
                else {
                    const float* np = srcPx(nx, ny);
                    int k = nearestMemo.query(np,n>=8,[&]() {
                        Color nc{np[0],np[1],np[2],np[3]};
                        int k = 0; float bs = 0; bool fb = true;
                        for (int i = 0; i < n; ++i) { float ds = DistSq(nc, palette[i]); if (fb || bs > ds) { bs = ds; k = i; fb = false; } }
                        return k;
                    });
                    if (k >= 0 && n > 0 && Dist(P, palette[k]) < 1.0f) fs.set(k);
                }
            }
        }
        int* cand = candBuf;
        std::vector<int> tmp;
        int cn = 0;
        if (n > 256) { tmp.reserve(n); }
        for (int i = 0; i < n; ++i) if (fs.get(i)) {
            if (n > 256) tmp.push_back(i); else candBuf[cn++] = i;
        }
        if (n > 256) { cand = tmp.data(); cn = (int)tmp.size(); }
        (void)candBig;
        if (cn == 0) return -1;
        float best = 99999.9f; int first = -1, second = -1;
        if (cn == 1) {
            int i = cand[0];
            for (int j = 0; j < n; ++j) {
                if (j == i) continue;
                float d1, d2;
                float cost;
                if (gate) {
                    bool pass = false;
                    cost = PairCostGated(P, palette[i], palette[j], d1, d2, pass);
                    if (!pass) continue;
                } else {
                    cost = PairCostImpl(P, palette[i], palette[j], d1, d2);
                }
                if (best > cost) { best = cost; if (d2 <= d1) { first=j; second=i; } else { first=i; second=j; } }
            }
        } else {
            for (int k = 0; k < cn; ++k) for (int m = k+1; m < cn; ++m) {
                int i = cand[k], j = cand[m];
                float d1, d2;
                float cost;
                if (gate) {
                    bool pass = false;
                    cost = PairCostGated(P, palette[i], palette[j], d1, d2, pass);
                    if (!pass) continue;
                } else {
                    cost = PairCostImpl(P, palette[i], palette[j], d1, d2);
                }
                if (best > cost) { best = cost; if (d2 <= d1) { first=j; second=i; } else { first=i; second=j; } }
            }
        }
        (void)second;
        return first;
    };

    const bool thin = params.thinLineProtection;
    const bool gate = params.blendGate;
    const bool newThin = params.linePreserve;
    const bool linePreserve = params.linePreserve;
    // The ring can contain an AA shoulder almost identical to the center, even
    // when the actual opposing source pixels identify a clear ink endpoint.
    // Consult that local segment only for visible, non-exact pixels; retain the
    // ring choice if its endpoint already agrees. Never inspect transparent RGB.
    auto localInk = [&](int x, int y, const Color& sc, int picked) -> int {
        if (!(linePreserve && thin && gate)) return picked;
        auto axis = [&](const float* a, const float* b, Color& ink, float& span) {
            if (a[3] < 0.5f || b[3] < 0.5f) return false;
            const Color c0{a[0]*a[3], a[1]*a[3], a[2]*a[3], a[3]};
            const Color c1{b[0]*b[3], b[1]*b[3], b[2]*b[3], b[3]};
            const Color center{sc.r*sc.a, sc.g*sc.a, sc.b*sc.a, sc.a};
            const float r=c1.r-c0.r, g=c1.g-c0.g, v=c1.b-c0.b, al=c1.a-c0.a;
            const float pr=center.r-c0.r, pg=center.g-c0.g, pv=center.b-c0.b, pa=center.a-c0.a;
            const float den=r*r+g*g+v*v+al*al;
            if (den <= 0.0025f) return false;
            const float t=(pr*r+pg*g+pv*v+pa*al)/den;
            if (!(t>0.05f && t<0.95f)) return false;
            const float rr=pr-t*r, rg=pg-t*g, rv=pv-t*v, ra=pa-t*al;
            if (rr*rr+rg*rg+rv*rv+ra*ra > (0.35f*0.35f)*den) return false;
            if (pr*pr+pg*pg+pv*pv+pa*pa <= 0.0025f ||
                (pr-r)*(pr-r)+(pg-g)*(pg-g)+(pv-v)*(pv-v)+(pa-al)*(pa-al) <= 0.0025f) return false;
            const float* n = t <= 0.5f ? a : b;
            ink = {n[0], n[1], n[2], 1.0f};
            span = std::fabs(LumRGB(a[0],a[1],a[2])-LumRGB(b[0],b[1],b[2]));
            return true;
        };
        Color endpoint;
        float contrast = 0.0f;
        bool found = x > 0 && x < W-1 && axis(srcPx(x-1,y), srcPx(x+1,y), endpoint, contrast);
        if (!found) found = y > 0 && y < H-1 && axis(srcPx(x,y-1), srcPx(x,y+1), endpoint, contrast);
        if (!found || contrast < 0.12f) return picked;
        const float sourceY = Luminance(sc), endY = Luminance(endpoint);
        const bool dark = endY < sourceY;
        if (std::fabs(sourceY-endY) < 0.04f) return picked;
        const float cap = std::min(0.018f, 0.08f*contrast);
        if (picked >= 0 && (dark ? palLum[picked] <= endY + cap : palLum[picked] >= endY - cap))
            return picked;
        int best = -1;
        float d = 0.16f;
        for (int k = 0; k < n; ++k) {
            if (dark ? palLum[k] > endY + cap : palLum[k] < endY - cap) continue;
            const float ds = DistSq(endpoint, palette[k]);
            if (ds < d) { d = ds; best = k; }
        }
        return best >= 0 ? best : picked;
    };
    // Pass 2 (skippable when it would be a no-op: no opaque non-exact pixels, and
    // either no partial pixels or Pass 3 will handle partials itself).
    const bool needPass2 = cntOpaqueNonexact.load() > 0 || (cntPartial.load() > 0 && !params.hardenAlpha);
    const bool needPass3 = params.hardenAlpha && (cntA0.load() > 0 || cntPartial.load() > 0);
    if (needPass3) {
        if (packed) {
            if (tlB16.size()<N) tlB16.resize(N);
            b16=tlB16.data();
            std::memcpy(b16,a16,N*sizeof(uint16_t));
        } else {
            if (tlB.size()<N) tlB.resize(N);
            b32=tlB.data();
            std::memcpy(b32,a32,N*sizeof(int));
        }
    }
    // Opaque cel frames typically have very sparse nonexact pixels. Use
    // eight immutable 16-bit A codes to skip exact spans; avoid extra tests
    // for dense unmatched images. B is separate, so reads are race-free.
    const bool useSparseA=packed &&
        (uint64_t)(cntA0.load()+cntPartial.load()+cntOpaqueNonexact.load()) < (uint64_t)N/4u;
    if (needPass2) RunBands(H, W, params.threads, &team, [&](int y0, int y1, int) {
        FlagSet fs; fs.init(n);
        int* candBuf = new int[256];
        std::vector<int> candBig;
        PixelMemo nearestMemo;
        for (int y = y0; y < y1; ++y) {
            const float* srow = sbase + (size_t)y*sStride;
            float* drow = dst + (size_t)y*dstStride;
            // A proven horizontally uniform 5x5 patch translates by one
            // pixel iff the entering column equals the previous last column.
            // This repeats every input of Pass 2 (including immutable A
            // and the local-ink tests). Border/alpha/nonadjacent cases never
            // use the shortcut. No temporal/frame-content cache.
            int previousX = -2, previousPick = -1;
            bool previousFlat = false;
            const bool fullHeight = y>=2 && y<H-2;
            for (int x = 0; x < W; ++x) {
                size_t pos = (size_t)y*W + x;
#if CELRESTORE_SSE2
                if (useSparseA && x<=W-8) {
                    const __m128i a=_mm_loadu_si128(reinterpret_cast<const __m128i*>(a16+pos));
                    if (_mm_movemask_epi8(_mm_cmpeq_epi16(a,_mm_setzero_si128()))==0) {
                        x+=7; continue;
                    }
                }
#endif
                if (getA(pos) >= 0) continue;  // exact: Pass 1 output stands (no source read)
                const float* sp = srow + (size_t)x*4;
                float* dp = drow + (size_t)x*4;
                Color sc{sp[0],sp[1],sp[2],sp[3]};
                if (sc.a == 0.0f) { dp[0]=sp[0]; dp[1]=sp[1]; dp[2]=sp[2]; dp[3]=sp[3]; continue; }
                if (sc.a != 1.0f) { dp[0]=sp[0]; dp[1]=sp[1]; dp[2]=sp[2]; dp[3]=sp[3]; continue; }
                int pick = -1;
                const bool interior = fullHeight && x>=2 && x<W-2;
                bool translated = interior && previousFlat && previousX==x-1;
                if (translated) {
                    for (int dy=-2; dy<=2; ++dy) {
                        const float* r=srcPx(x+1,y+dy);
                        if (std::memcmp(r,r+4,4*sizeof(float))!=0) {translated=false;break;}
                    }
                }
                if (translated) {
                    pick=previousPick;
                } else {
                    bool thinApplied = false;
                    if (thin) {
                        float lp = Luminance(sc);
                        bool localMin = false, localMax = false;
                        if (newThin) {
                            // Item 219: 1px ridge/valley detector. The center must
                            // be an extremum against both opposite opaque neighbors
                            // (<= both with at least one strict, or >= both with at
                            // least one strict); AA ramps and flat regions fail.
                            if (x > 0 && x < W-1) {
                                const float* l = srcPx(x-1,y); const float* rgt = srcPx(x+1,y);
                                if (l[3] == 1.0f && rgt[3] == 1.0f) {
                                    float ll = LumRGB(l[0],l[1],l[2]);
                                    float lr = LumRGB(rgt[0],rgt[1],rgt[2]);
                                    if (lp <= ll && lp <= lr && (std::max(ll, lr) - lp) >= kThinLineMinContrast) localMin = true;
                                    if (lp >= ll && lp >= lr && (lp - std::min(ll, lr)) >= kThinLineMinContrast) localMax = true;
                                }
                            }
                            if (y > 0 && y < H-1) {
                                const float* u = srcPx(x,y-1); const float* d = srcPx(x,y+1);
                                if (u[3] == 1.0f && d[3] == 1.0f) {
                                    float lu = LumRGB(u[0],u[1],u[2]);
                                    float ld = LumRGB(d[0],d[1],d[2]);
                                    if (lp <= lu && lp <= ld && (std::max(lu, ld) - lp) >= kThinLineMinContrast) localMin = true;
                                    if (lp >= lu && lp >= ld && (lp - std::min(lu, ld)) >= kThinLineMinContrast) localMax = true;
                                }
                            }
                            if (localMin || localMax) {
                                int bk = -1; float bd = 0; bool bf = true;
                                for (int i = 0; i < n; ++i) {
                                    float lv = palLum[i];
                                    if (localMin) { if (!(lv <= lp)) continue; }
                                    else { if (!(lv >= lp)) continue; }
                                    float ds = DistSq(sc, palette[i]);
                                    if (bf || ds < bd) { bd = ds; bk = i; bf = false; }
                                }
                                if (bk >= 0 && std::sqrt(bd) <= 0.9f) { pick = bk; thinApplied = true; }
                            }
                        } else {
                            // Legacy (CelRestore 27e3a94) thin-line protection.
                            // A thin line sits on a locally uniform background: the two
                            // opposite neighbors on the extremum axis must be the same
                            // color (both lead thin-line tests have this; a mere AA-ramp
                            // dip between two different levels is not a thin line).
                            if (x > 0 && x < W-1) {
                                const float* l = srcPx(x-1,y); const float* rgt = srcPx(x+1,y);
                                if (l[0]==rgt[0] && l[1]==rgt[1] && l[2]==rgt[2]) {
                                    float ll = 0.299f*l[0]+0.587f*l[1]+0.114f*l[2];
                                    if (lp < ll) localMin = true;
                                    if (lp > ll) localMax = true;
                                }
                            }
                            if (y > 0 && y < H-1) {
                                const float* u = srcPx(x,y-1); const float* d = srcPx(x,y+1);
                                if (u[0]==d[0] && u[1]==d[1] && u[2]==d[2]) {
                                    float lu = 0.299f*u[0]+0.587f*u[1]+0.114f*u[2];
                                    if (lp < lu) localMin = true;
                                    if (lp > lu) localMax = true;
                                }
                            }
                            if (localMin || localMax) {
                                int bk = -1; float bv = 0; bool bf = true;
                                for (int i = 0; i < n; ++i) {
                                    float lv = palLum[i];
                                    if (localMin) {
                                        if (!(lv < lp)) continue;
                                        if (bf || lv < bv) { bv = lv; bk = i; bf = false; }
                                    } else {
                                        if (!(lv > lp)) continue;
                                        if (bf || lv > bv) { bv = lv; bk = i; bf = false; }
                                    }
                                }
                                if (bk >= 0 && Dist(sc, palette[bk]) < 0.9f) { pick = bk; thinApplied = true; }
                            }
                        }
                    }
                    if (!thinApplied) {
                        for (int r = 1; r <= 2; ++r) {
                            pick = ringPick(x, y, r, sc, fs, candBuf, candBig, gate, nearestMemo);
                            if (pick != -1) break;
                        }
                        if (pick == -1 && gate) {
                            // Not explainable as a 2-color blend: snap to the
                            // nearest global palette color when close, else keep
                            // the source pixel.
                            int nk = -1; float nds = 0; bool nf = true;
                            for (int i = 0; i < n; ++i) {
                                float ds = DistSq(sc, palette[i]);
                                if (nf || ds < nds) { nds = ds; nk = i; nf = false; }
                            }
                            if (nk >= 0 && std::sqrt(nds) <= 0.35f) pick = nk;
                        }
                    }
                    pick = localInk(x, y, sc, pick);
                }
                // Only remember sliding windows whose five rows each contain
                // five bit-identical pixels. Equality of source bytes implies
                // equal A classification, even for the tolerance path.
                previousFlat=translated;
                if (!translated && interior &&
                    std::memcmp(sp,sp+4,4*sizeof(float))==0) {
                    previousFlat=true;
                    for (int dy=-2;dy<=2 && previousFlat;++dy) {
                        const float* r=srcPx(x-2,y+dy);
                        for (int dx=1;dx<5;++dx) {
                            if (std::memcmp(r,r+dx*4,4*sizeof(float))!=0) {previousFlat=false;break;}
                        }
                    }
                }
                previousX=x;
                previousPick=pick;
                if (pick != -1) {
                    if (needPass3) setB(pos, pick);
                    const Color& w = palW[pick];
                    dp[0]=w.r; dp[1]=w.g; dp[2]=w.b; dp[3]=w.a;
                } else {
                    dp[0]=sp[0]; dp[1]=sp[1]; dp[2]=sp[2]; dp[3]=sp[3];
                }
            }
        }
        delete[] candBuf;
    });

    // Pass 3
    if (needPass3) {
        RunBands(H, W, params.threads, &team, [&](int y0, int y1, int) {
            FlagSet fs; if (n > 0) fs.init(n);
            for (int y = y0; y < y1; ++y) {
                const float* srow = sbase + (size_t)y*sStride;
                float* drow = dst + (size_t)y*dstStride;
                for (int x = 0; x < W; ++x) {
                    size_t pos = (size_t)y*W + x;
                    if (getB(pos) >= 0) continue;
                    const float* sp = srow + (size_t)x*4;
                    float* dp = drow + (size_t)x*4;
                    Color sc{sp[0],sp[1],sp[2],sp[3]};
                    if (sc.a == 1.0f) continue;
                    if (linePreserve) {
                        if (sc.a == 0.0f || sc.a < alphaThr) {
                            dp[0]=transpWhiteW.r; dp[1]=transpWhiteW.g; dp[2]=transpWhiteW.b; dp[3]=transpWhiteW.a;
                            continue;
                        }
                        int nk = -1; float nds = 0; bool nf = true;
                        for (int i = 0; i < n; ++i) {
                            float ds = DistSq(sc, palette[i]);
                            if (nf || ds < nds) { nds = ds; nk = i; nf = false; }
                        }
                        if (nk < 0 || nds > (0.35f*0.35f)) nk = -1;
                        nk = localInk(x, y, sc, nk);
                        if (nk >= 0) {
                            const Color& w = palW[nk];
                            dp[0]=w.r; dp[1]=w.g; dp[2]=w.b; dp[3]=w.a;
                        } else {
                            dp[0]=sp[0]; dp[1]=sp[1]; dp[2]=sp[2]; dp[3]=sp[3];
                        }
                        continue;
                    }
                    if (sc.a <= alphaThr) {
                        dp[0]=transpWhiteW.r; dp[1]=transpWhiteW.g; dp[2]=transpWhiteW.b; dp[3]=transpWhiteW.a;
                        continue;
                    }
                    fs.begin();
                    bool found = false;
                    for (int r = 1; r <= 4 && !found; ++r) {
                        for (int dy = -r; dy <= r; ++dy) {
                            int ny = y+dy; if (ny < 0 || ny >= H) continue;
                            size_t rb = (size_t)ny*W;
                            for (int dx = -r; dx <= r; ++dx) {
                                int nx = x+dx; if (nx < 0 || nx >= W) continue;
                                int bv = getB(rb+nx);
                                if (bv >= 0) { fs.set(bv); found = true; }
                            }
                        }
                    }
                    if (!found) { dp[0]=sp[0]; dp[1]=sp[1]; dp[2]=sp[2]; dp[3]=sp[3]; continue; }
                    int idx = -1; float bests = 0; bool firstB = true;
                    for (int i = 0; i < n; ++i) if (fs.get(i)) {
                        float s = DistSq(sc, palette[i]);
                        if (firstB || bests > s) { bests = s; idx = i; firstB = false; }
                    }
                    if (idx < 0) { dp[0]=sp[0]; dp[1]=sp[1]; dp[2]=sp[2]; dp[3]=sp[3]; }
                    else {
                        const Color& w = palW[idx];
                        dp[0]=w.r; dp[1]=w.g; dp[2]=w.b; dp[3]=w.a;
                    }
                }
            }
        });
    }
    (void)srcPx;
    return true;
}

void Render(const float* src,int srcStride,float* dst,int dstStride,
            int width,int height,const Params& params,BitDepth depth) {
    (void)RenderImpl(src,srcStride,dst,dstStride,width,height,params,depth,nullptr);
}

bool RenderVerifiedFloat(const float* src,int srcStride,float* dst,int dstStride,
            int width,int height,const Params& params,bool requireOpaque) {
    // The proof is coupled specifically to the exact parallel row-run scan.
    // Return false on any other path; the wrapper retains its original
    // sanitized/copy route. Manual colors must be representable finite floats.
    if (!src || !dst || width<=2 || height<=2 ||
        (size_t)width*(size_t)height<262144 || !params.useAutoColors ||
        params.maxAutoColors<=0 || params.autoColorTolerance!=0.0f ||
        std::thread::hardware_concurrency()<2) return false;
    for(const auto& c:params.colors)
        if (!(std::isfinite(c.r)&&std::isfinite(c.g)&&std::isfinite(c.b))) return false;
    SourceProof proof;
    proof.requireOpaque=requireOpaque;
    return RenderImpl(src,srcStride,dst,dstStride,width,height,params,BitDepth::F32,&proof);
}

}  // namespace celrestore
