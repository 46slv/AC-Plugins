// Copyright 2026 CelRestore contributors. Licensed under the Apache License, Version 2.0.
// Based on the CelRestore core; see NOTICE and LICENSE at the suite root.
// Legacy behavior is unchanged; the AC Key-safe trial is opt-in.
#include "celrestore/celrestore_core.h"
#include "celrestore/key_safe_boundaries.h"

#include <algorithm>
#include <atomic>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace celrestore {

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

void ScanAutoColors(const float* data, int width, int height, int stride,
                    std::vector<Color>& out, int cap, float tolerance) {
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
                auto computeRuns = [&](int yy) {
                    std::vector<Run> rs;
                    const float* row = data + (size_t)yy * stride;
                    int start = 0;
                    uint64_t sa1 = 0, sa2 = 0;
                    { const float* a0 = row + (size_t)start * 4; std::memcpy(&sa1, a0, 8); std::memcpy(&sa2, a0 + 2, 8); }
                    for (int x = 1; x < width; ++x) {
                        const float* a = row + (size_t)start * 4;
                        const float* b = row + (size_t)x * 4;
                        uint64_t sb1, sb2; std::memcpy(&sb1, b, 8); std::memcpy(&sb2, b + 2, 8);
                        bool same = (sb1 == sa1 && sb2 == sa2) || (b[0]==a[0] && b[1]==a[1] && b[2]==a[2] && b[3]==a[3]);
                        if (!same) {
                            Run r; r.s = start; r.e = x; r.c[0]=a[0]; r.c[1]=a[1]; r.c[2]=a[2]; r.c[3]=a[3]; rs.push_back(r);
                            start = x; sa1 = sb1; sa2 = sb2;
                        }
                    }
                    { const float* a = row + (size_t)start * 4; Run r; r.s = start; r.e = width; r.c[0]=a[0]; r.c[1]=a[1]; r.c[2]=a[2]; r.c[3]=a[3]; rs.push_back(r); }
                    return rs;
                };
                BandHash hash;
                if (y0 >= y1) return;
                std::vector<Run> rUp = computeRuns(y0 - 1), rMid = computeRuns(y0), rDn = computeRuns(y0 + 1);
                auto sameRunColor = [](const Run& a, const Run& b) { return a.c[0]==b.c[0] && a.c[1]==b.c[1] && a.c[2]==b.c[2] && a.c[3]==b.c[3]; };
                for (int y = y0; y < y1; ++y) {
                    size_t pu = 0, pl = 0;
                    for (size_t mi = 0; mi < rMid.size(); ++mi) {
                        const Run& m = rMid[mi];
                        while (pu < rUp.size() && rUp[pu].e <= m.s) ++pu;
                        while (pl < rDn.size() && rDn[pl].e <= m.s) ++pl;
                        if (m.c[3] != 1.0f) continue;
                        int cur = m.s;
                        size_t u = pu, l = pl;
                        while (cur < m.e && u < rUp.size() && l < rDn.size()) {
                            int segEnd = std::min(m.e, std::min(rUp[u].e, rDn[l].e));
                            if (segEnd > cur && sameRunColor(rUp[u], m) && sameRunColor(rDn[l], m)) {
                                int cs = std::max(cur + 1, 1), ce = std::min(segEnd - 1, width - 1);
                                if (cs < ce) {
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
                    }
                    if (y + 1 < y1) {
                        rUp = std::move(rMid); rMid = std::move(rDn); rDn = computeRuns(y + 2);
                    }
                }
            };
            auto dispatchBand = [&](int band, int y0, int y1) {
                if (exact) scanBandExact(band, y0, y1); else scanBand(band, y0, y1);
            };
            const int rows = height - 2;  // y in [1, height-1)
            const int chunk = (rows + nt - 1) / nt;
            std::vector<std::thread> th;
            for (int t = 0; t < nt - 1; ++t) {
                int y0 = 1 + t * chunk, y1 = std::min(height - 1, y0 + chunk);
                if (y0 >= y1) break;
                th.emplace_back([&, t, y0, y1]() { dispatchBand(t, y0, y1); });
            }
            { int y0 = 1 + (nt - 1) * chunk; if (y0 < height - 1) dispatchBand(nt - 1, y0, height - 1); }
            for (auto& t : th) t.join();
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

// flag via per-worker stamp array; stampVal is current mark (>0)
struct FlagSet {
    std::vector<int> stamp;
    int cur = 0;
    void init(int n) { stamp.assign(n, 0); cur = 0; }
    void begin() { ++cur; if (cur == 2000000000) { std::fill(stamp.begin(), stamp.end(), 0); cur = 1; } }
    void set(int i) { stamp[i] = cur; }
    bool get(int i) const { return stamp[i] == cur; }
};

template <typename F>
static void RunBands(int H, int W, int threadsReq, F&& fn) {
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
    std::vector<std::thread> th;
    th.reserve(nt - 1);
    for (int t = 0; t < nt - 1; ++t) {
        int y0 = t * chunk, y1 = std::min(H, y0 + chunk);
        if (y0 >= H) break;
        th.emplace_back([&, y0, y1, t]() { fn(y0, y1, t); });
    }
    int ly0 = (nt - 1) * chunk;
    if (ly0 < H) fn(ly0, H, nt - 1);
    for (auto& worker : th) if (worker.joinable()) worker.join();
}

void Render(const float* src, int srcStride, float* dst, int dstStride,
            int width, int height, const Params& params, BitDepth depth) {
    if (!src || !dst) return;
    if (width <= 0 || height <= 0) return;
    const int W = width, H = height;
    const size_t N = (size_t)W * H;

    float tol = params.autoColorTolerance;
    if (std::isnan(tol)) tol = 0.0f;
    if (tol < 0.0f) tol = 0.0f; else if (tol > 0.1f) tol = 0.1f;

    float alphaThr = params.alphaThreshold;
    if (std::isnan(alphaThr)) alphaThr = 0.5f;
    if (alphaThr < 0.0f) alphaThr = 0.0f; else if (alphaThr > 1.0f) alphaThr = 1.0f;

    const bool trace=W>=1900&&std::getenv("AC_AAA_SPEED_PROFILE");
    auto tick=std::chrono::steady_clock::now();
    auto elapsed=[&](){return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-tick).count();};
    std::vector<Color> palette = params.colors;
    for (auto& c : palette) c.a = 1.0f;
    if (params.useAutoColors) {
        std::vector<Color> autos;
        ScanAutoColors(src, W, H, srcStride, autos, params.maxAutoColors, tol);
        palette.insert(palette.end(), autos.begin(), autos.end());
    }
    const double autoMs=elapsed();tick=std::chrono::steady_clock::now();
    bool passthrough = palette.empty() ||
        (palette.size()==1 && palette[0].r==0.0f && palette[0].g==0.0f && palette[0].b==0.0f);
    if (passthrough) {
        RunBands(H, W, params.threads, [&](int y0, int y1, int) {
            for (int y = y0; y < y1; ++y) {
                std::memcpy(dst + (size_t)y*dstStride, src + (size_t)y*srcStride, (size_t)W*4*sizeof(float));
            }
        });
        return;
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
    auto renderKeySafe = [&](bool takeOriginalAlpha) {
        key_safe::BoundaryField field(sbase, sStride, W, H, palW, params.keySafeWidth);
        const double setupMs=elapsed();tick=std::chrono::steady_clock::now();
        const int workers=params.threads>0 ? params.threads :
            std::min(8,static_cast<int>(std::thread::hardware_concurrency()));
        RunBands(H, W, workers, [&](int y0, int y1, int) {
            field.SeedRows(y0,y1,dst,dstStride,takeOriginalAlpha);
        });
        const double seedMs=elapsed();tick=std::chrono::steady_clock::now();
        RunBands(H, W, workers, [&](int y0, int y1, int) {
            field.ForUnknownRows(y0,y1,[&](int x,int y) {
                const int pick=field.Pick(x,y);
                if (pick<0) return;
                auto* d=dst+size_t(y)*dstStride+size_t(x)*4;
                const auto& c=palW[pick];
                d[0]=c.r; d[1]=c.g; d[2]=c.b; d[3]=1.0f;
            });
        });
        if(trace)std::fprintf(stderr,"AAA_CORE auto_ms=%.3f setup_ms=%.3f seed_ms=%.3f apply_ms=%.3f\n",autoMs,setupMs,seedMs,elapsed());
    };
    if (params.keySafeBoundaries) {
        bool opaqueOnly=true;
        if (params.hardenAlpha) {
            // The legacy pass is needed only for non-opaque pixels. On a
            // fully opaque cel, explicit alpha hardening cannot change any
            // output. Avoid calculating legacy opaque RGB merely to erase it.
            for (int y=0;y<H && opaqueOnly;++y) {
                const float* row=sbase+size_t(y)*sStride;
                for(int x=0;x<W;++x) if(row[size_t(x)*4+3]!=1.0f) {
                    opaqueOnly=false;
                    break;
                }
            }
        }
        if(!params.hardenAlpha || opaqueOnly) {
            renderKeySafe(true);
            return;
        }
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

    // Scratch A/B (Pass 1 assigns every entry, so buffers need no clearing).
    // Packed mode (n<32000): one int32/pixel holds (A+1) | (B+1)<<16.
    // Buffers are thread-local and reused across renders (no repeated page faults);
    // a thread's renders are sequential, and distinct threads own distinct buffers.
    const bool packed = n < 32000;
    thread_local std::vector<int> tlAB, tlA, tlB;
    int* ab = nullptr; int* a32 = nullptr; int* b32 = nullptr;
    if (packed) { if (tlAB.size() < N) tlAB.resize(N); ab = tlAB.data(); }
    else { if (tlA.size() < N) tlA.resize(N); if (tlB.size() < N) tlB.resize(N); a32 = tlA.data(); b32 = tlB.data(); }
    auto getA = [&](size_t pp) -> int { return packed ? (int)(ab[pp] & 0xFFFF) - 1 : a32[pp]; };
    auto getB = [&](size_t pp) -> int { return packed ? (int)((ab[pp] >> 16) & 0xFFFF) - 1 : b32[pp]; };
    auto setB = [&](size_t pp, int v) { if (packed) ab[pp] = (ab[pp] & 0xFFFF) | ((v + 1) << 16); else b32[pp] = v; };

    // Pass 1 pixel-class counts (drive Pass 2/3 skipping; results identical).
    std::atomic<long long> cntA0{0}, cntPartial{0}, cntOpaqueNonexact{0};
    RunBands(H, W, params.threads, [&](int y0, int y1, int) {
        long long lA0 = 0, lPartial = 0, lOpaque = 0;
        for (int y = y0; y < y1; ++y) {
            const float* srow = sbase + (size_t)y*sStride;
            float* drow = dst + (size_t)y*dstStride;
            for (int x = 0; x < W; ++x) {
                const float* sp = srow + (size_t)x*4;
                float* dp = drow + (size_t)x*4;
                size_t pos = (size_t)y*W + x;
                Color s{sp[0],sp[1],sp[2],sp[3]};
                // nearest (RGB) over palette, first minimum wins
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
                if (s.a == 0.0f) {
                    ++lA0;
                    dp[0]=sp[0]; dp[1]=sp[1]; dp[2]=sp[2]; dp[3]=sp[3];
                    if (packed) ab[pos] = 0; else { a32[pos] = -1; b32[pos] = -1; }
                    continue;
                }
                if (found >= 0) {
                    const Color& w = palW[found];
                    dp[0]=w.r; dp[1]=w.g; dp[2]=w.b; dp[3]=w.a;
                    if (packed) ab[pos] = (found + 1) | ((found + 1) << 16); else { a32[pos] = found; b32[pos] = found; }
                } else {
                    if (s.a == 1.0f) ++lOpaque; else ++lPartial;
                    dp[0]=opaqueBlackW.r; dp[1]=opaqueBlackW.g; dp[2]=opaqueBlackW.b; dp[3]=opaqueBlackW.a;
                    if (packed) ab[pos] = 0; else { a32[pos] = -1; b32[pos] = -1; }
                }
            }
        }
        cntA0.fetch_add(lA0, std::memory_order_relaxed);
        cntPartial.fetch_add(lPartial, std::memory_order_relaxed);
        cntOpaqueNonexact.fetch_add(lOpaque, std::memory_order_relaxed);
    });

    // RingPick using nearest cache. Returns first index or -1.
    auto ringPick = [&](int x, int y, int r, const Color& P, FlagSet& fs,
                        int* candBuf, std::vector<int>& candBig) -> int {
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
                    Color nc{np[0],np[1],np[2],np[3]};
                    int k = 0; float bs = 0; bool fb = true;
                    for (int i = 0; i < n; ++i) { float ds = DistSq(nc, palette[i]); if (fb || bs > ds) { bs = ds; k = i; fb = false; } }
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
                float cost = PairCostImpl(P, palette[i], palette[j], d1, d2);
                if (best > cost) { best = cost; if (d2 <= d1) { first=j; second=i; } else { first=i; second=j; } }
            }
        } else {
            for (int k = 0; k < cn; ++k) for (int m = k+1; m < cn; ++m) {
                int i = cand[k], j = cand[m];
                float d1, d2;
                float cost = PairCostImpl(P, palette[i], palette[j], d1, d2);
                if (best > cost) { best = cost; if (d2 <= d1) { first=j; second=i; } else { first=i; second=j; } }
            }
        }
        (void)second;
        return first;
    };

    const bool thin = params.thinLineProtection;
    // Pass 2 (skippable when it would be a no-op: no opaque non-exact pixels, and
    // either no partial pixels or Pass 3 will handle partials itself).
    const bool needPass2 = cntOpaqueNonexact.load() > 0 || (cntPartial.load() > 0 && !params.hardenAlpha);
    if (needPass2) RunBands(H, W, params.threads, [&](int y0, int y1, int) {
        FlagSet fs; fs.init(n);
        int* candBuf = new int[256];
        std::vector<int> candBig;
        for (int y = y0; y < y1; ++y) {
            const float* srow = sbase + (size_t)y*sStride;
            float* drow = dst + (size_t)y*dstStride;
            for (int x = 0; x < W; ++x) {
                size_t pos = (size_t)y*W + x;
                if (getA(pos) >= 0) continue;  // exact: Pass 1 output stands (no source read)
                const float* sp = srow + (size_t)x*4;
                float* dp = drow + (size_t)x*4;
                Color sc{sp[0],sp[1],sp[2],sp[3]};
                if (sc.a == 0.0f) { dp[0]=sp[0]; dp[1]=sp[1]; dp[2]=sp[2]; dp[3]=sp[3]; continue; }
                if (sc.a != 1.0f) { dp[0]=sp[0]; dp[1]=sp[1]; dp[2]=sp[2]; dp[3]=sp[3]; continue; }
                int pick = -1;
                bool thinApplied = false;
                if (thin) {
                    float lp = Luminance(sc);
                    bool localMin = false, localMax = false;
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
                if (!thinApplied) {
                    for (int r = 1; r <= 2; ++r) {
                        pick = ringPick(x, y, r, sc, fs, candBuf, candBig);
                        if (pick != -1) break;
                    }
                }
                if (pick != -1) {
                    setB(pos, pick);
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
    if (params.hardenAlpha && (cntA0.load() > 0 || cntPartial.load() > 0)) {
        RunBands(H, W, params.threads, [&](int y0, int y1, int) {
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
    if (params.keySafeBoundaries) renderKeySafe(false);
}

// In a zero-tolerance KeySafe Float frame, every possible palette seed, ray
// endpoint and editable residual has alpha exactly one. Their straight RGB
// equals raw PMA RGB. Nonopaque pixels cannot own or propagate color; preserve
// the old OFX's component roundtrip directly when writing those barriers.
// The old ScanAutoColors and BoundaryField Pick logic remain the authority.
bool RenderKeySafePremulF32(const float* src,int srcStride,float* dst,int dstStride,
                           int W,int H,const Params& params) {
    if(!src||!dst||src==dst||W<=0||H<=0||srcStride<W*4||dstStride<W*4||
       !params.keySafeBoundaries||params.hardenAlpha||params.autoColorTolerance!=0.0f) return false;
    const bool trace=W>=1900&&std::getenv("AC_AAA_SPEED_PROFILE");
    auto tick=std::chrono::steady_clock::now();
    auto elapsed=[&](){return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-tick).count();};
    std::vector<Color> palette=params.colors;
    for(auto&c:palette)c.a=1.0f;
    if(params.useAutoColors){
        std::vector<Color> autos;
        ScanAutoColors(src,W,H,srcStride,autos,params.maxAutoColors,0.f);
        palette.insert(palette.end(),autos.begin(),autos.end());
    }
    const double autoMs=elapsed();tick=std::chrono::steady_clock::now();
    const int workers=params.threads>0?params.threads:std::min(8,static_cast<int>(std::thread::hardware_concurrency()));
    const bool passthrough=palette.empty()||(palette.size()==1&&palette[0].r==0.f&&palette[0].g==0.f&&palette[0].b==0.f);
    if(passthrough){
        RunBands(H,W,workers,[&](int a,int b,int){for(int y=a;y<b;y++){
            const float* p=src+size_t(y)*srcStride;float*q=dst+size_t(y)*dstStride;
            std::memcpy(q,p,size_t(W)*16);
            for(int x=0;x<W;x++,p+=4,q+=4)if(p[3]!=1.f){
                q[0]=key_safe::PremulRoundtrip(p[0],p[3]);q[1]=key_safe::PremulRoundtrip(p[1],p[3]);q[2]=key_safe::PremulRoundtrip(p[2],p[3]);
            }
        }});
        if(trace)std::fprintf(stderr,"AAA_PMA_CORE auto_ms=%.3f setup_ms=0 seed_ms=%.3f apply_ms=0 passthrough=1\n",autoMs,elapsed());
        return true;
    }
    key_safe::BoundaryField field(src,srcStride,W,H,palette,params.keySafeWidth);
    const double setupMs=elapsed();tick=std::chrono::steady_clock::now();
    RunBands(H,W,workers,[&](int a,int b,int){field.SeedRows<true>(a,b,dst,dstStride,true);});
    const double seedMs=elapsed();tick=std::chrono::steady_clock::now();
    RunBands(H,W,workers,[&](int a,int b,int){
        field.ForUnknownRows(a,b,[&](int x,int y){
            const int pick=field.Pick(x,y);if(pick<0)return;
            float* d=dst+size_t(y)*dstStride+size_t(x)*4;
            const auto&c=palette[pick];d[0]=c.r;d[1]=c.g;d[2]=c.b;d[3]=1.f;
        });
    });
    if(trace)std::fprintf(stderr,"AAA_PMA_CORE auto_ms=%.3f setup_ms=%.3f seed_ms=%.3f apply_ms=%.3f passthrough=0\n",autoMs,setupMs,seedMs,elapsed());
    return true;
}

}  // namespace celrestore
