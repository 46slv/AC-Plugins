// AC DistanceGradation core (pure C++17; no OFX/Windows headers).
// Optimized Meijster EDT: clamped uint16 vertical pass, exact integer
// lower-envelope pass, separable O(n) blurs, thread_local scratch reuse,
// OpenMP parallelism (MSVC OpenMP 2.0 compatible) and AVX2 where useful.
#include "distance_gradation_core.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__AVX2__) || defined(_M_AVX2)
#define DG_HAS_AVX2 1
#include <immintrin.h>
#else
#define DG_HAS_AVX2 0
#endif

namespace dg {
namespace {

struct HullBuffers {
    std::vector<int> v;
    std::vector<int64_t> t;
    std::vector<int64_t> gsq;
};

struct Workspace {
    std::vector<float> field;     // main X field on the working grid
    std::vector<float> field2;    // second component (IN_OUT_BOTH)
    std::vector<float> tmp;       // blur scratch (same size as field)
    std::vector<float> expanded;  // halo buffer for INSIDE+padding+blur
    std::vector<float> xfield;    // final cropped W x H field
    std::vector<float> kernel;    // gaussian kernel
    std::vector<uint16_t> g16;    // vertical distances (uint16 path)
    std::vector<int32_t> g32;     // vertical distances (fallback path)
    std::vector<char> strip_one;
    std::vector<char> strip_zero;
    std::vector<HullBuffers> hulls; // per-OpenMP-thread Pass-2 buffers (indexed by thread id)
};

Workspace& ws() {
    // Heap workspace behind a trivially-destructible thread_local pointer:
    // one workspace per calling (host) thread, but no thread_local object
    // with a destructor living in the plugin DLL (whose TLS teardown at
    // FreeLibrary can crash alongside the statically linked OpenMP/CRT
    // runtime). The workspace is intentionally leaked for the thread's
    // lifetime; buffers only grow and are reused across frames.
    thread_local Workspace* w = nullptr;
    if (!w) w = new Workspace();
    return *w;
}

template <typename Vec>
void ensure_size(Vec& v, size_t n) {
    if (v.size() < n) v.resize(n);
}

// floor_div for den > 0, exact integer floor (C++ '/' truncates toward 0).
inline int64_t floor_div_pos(int64_t num, int64_t den) {
    return (num >= 0) ? (num / den) : ((num - den + 1) / den);
}

inline int64_t tcap_for(const Params& p, int threshold) {
    int64_t t = 0;
    if (p.interp_mode == INTERP_CONSTANT) {
        t = std::max<int64_t>(threshold, 0) + 1;
    } else {
        t = std::max<int64_t>(threshold, 1) + 1;
    }
    return t;
}

struct Fields {
    bool has_one = false;  // EDT mask contains a 1
    bool has_zero = false; // EDT mask contains a 0 (or a virtual 0)
};

// ---------------------------------------------------------------------------
// Pass 1 + Pass 2 for one binary EDT, writing the normalized/clamped field
// (per contract 2.5) into out_field (GW*GH floats).
//   alpha_base[idx*stride+off]: source alpha; interior of the working grid is
//   [ox,ox+W) x [oy,oy+H), outside the interior the original mask is 0.
//   inverted: EDT mask is 1-orig.
//   virtual_tb: virtual 0 row above y=0 / below y=GH-1 (padding boundary).
//   virtual_lr: virtual 0 columns at q=-1 / q=GW in Pass 2.
// ---------------------------------------------------------------------------
template <typename T>
Fields compute_edt(const float* alpha_base, int stride, int off,
                   int W, int H, int GW, int GH, int ox, int oy,
                   bool inverted, bool virtual_tb, bool virtual_lr,
                   int threshold, const Params& p, float* out_field,
                   Workspace& w) {
    const int64_t tcap64 = tcap_for(p, threshold);
    const int64_t tcap_capped = std::min<int64_t>(tcap64, (int64_t)std::numeric_limits<T>::max() - 2);
    const int Tcap = (int)tcap_capped;
    const bool is_const = (p.interp_mode == INTERP_CONSTANT);
    const int T_int = std::max(threshold, 1);                    // non-constant clamp
    const int64_t T_sq = (int64_t)T_int * (int64_t)T_int;
    const int64_t thr_sq = (int64_t)threshold * (int64_t)threshold;

    T* g = nullptr;
    if constexpr (sizeof(T) == 2) { ensure_size(w.g16, (size_t)GW * (size_t)GH); g = w.g16.data(); }
    else { ensure_size(w.g32, (size_t)GW * (size_t)GH); g = w.g32.data(); }

    auto mask_at = [&](int x, int y) -> int {
        int ix = x - ox, iy = y - oy;
        int orig = 0;
        if (ix >= 0 && ix < W && iy >= 0 && iy < H) {
            float a = alpha_base[((size_t)iy * (size_t)W + (size_t)ix) * (size_t)stride + (size_t)off];
            orig = (a > 1.5f / 255.0f) ? 1 : 0;
        }
        return inverted ? (1 - orig) : orig;
    };

    // ---- Pass 1: vertical distances, parallel over column strips ----
    const int strip_w = 64;
    const int nstrips = (GW + strip_w - 1) / strip_w;
    ensure_size(w.strip_one, (size_t)nstrips);
    ensure_size(w.strip_zero, (size_t)nstrips);
    char* strip_one = w.strip_one.data();
    char* strip_zero = w.strip_zero.data();

#pragma omp parallel for schedule(static)
    for (int s = 0; s < nstrips; ++s) {
        const int x0 = s * strip_w;
        const int x1 = std::min(GW, x0 + strip_w);
        const int sw = x1 - x0;
        bool h_one = false, h_zero = false;
        uint16_t maskv[64];
        // top-down
        for (int y = 0; y < GH; ++y) {
            for (int i = 0; i < sw; ++i) {
                int m = mask_at(x0 + i, y);
                maskv[i] = (uint16_t)m;
                if (m) h_one = true; else h_zero = true;
            }
            T* grow = g + (size_t)y * (size_t)GW + x0;
            if (y == 0) {
                const int prev = virtual_tb ? 0 : Tcap;
                const int cand = std::min(prev + 1, Tcap);
                for (int i = 0; i < sw; ++i) grow[i] = (T)(maskv[i] ? cand : 0);
            } else {
                const T* prow = g + (size_t)(y - 1) * (size_t)GW + x0;
#if DG_HAS_AVX2
                if (sizeof(T) == 2) {
                    const __m256i one16 = _mm256_set1_epi16(1);
                    const __m256i capv = _mm256_set1_epi16((short)Tcap);
                    int i = 0;
                    for (; i + 16 <= sw; i += 16) {
                        __m256i pv = _mm256_loadu_si256((const __m256i*)(prow + i));
                        __m256i cand = _mm256_min_epu16(_mm256_adds_epu16(pv, one16), capv);
                        __m256i mv = _mm256_loadu_si256((const __m256i*)(maskv + i));
                        __m256i keep = _mm256_cmpeq_epi16(mv, one16); // 0xFFFF where mask==1
                        __m256i res = _mm256_and_si256(cand, keep);
                        _mm256_storeu_si256((__m256i*)(grow + i), res);
                    }
                    for (; i < sw; ++i) {
                        int cand = std::min((int)prow[i] + 1, Tcap);
                        grow[i] = (T)(maskv[i] ? cand : 0);
                    }
                } else
#endif
                {
                    for (int i = 0; i < sw; ++i) {
                        int cand = (int)std::min((int64_t)prow[i] + 1, (int64_t)Tcap);
                        grow[i] = (T)(maskv[i] ? (int)cand : 0);
                    }
                }
            }
        }
        // bottom-up
        for (int y = GH - 1; y >= 0; --y) {
            T* grow = g + (size_t)y * (size_t)GW + x0;
            if (y == GH - 1) {
                const int nxt = virtual_tb ? 0 : Tcap;
                const int cand = std::min(nxt + 1, Tcap);
                for (int i = 0; i < sw; ++i) grow[i] = (T)std::min((int)grow[i], cand);
            } else {
                const T* nrow = g + (size_t)(y + 1) * (size_t)GW + x0;
#if DG_HAS_AVX2
                if (sizeof(T) == 2) {
                    const __m256i one16 = _mm256_set1_epi16(1);
                    const __m256i capv = _mm256_set1_epi16((short)Tcap);
                    int i = 0;
                    for (; i + 16 <= sw; i += 16) {
                        __m256i nv = _mm256_loadu_si256((const __m256i*)(nrow + i));
                        __m256i cand = _mm256_min_epu16(_mm256_adds_epu16(nv, one16), capv);
                        __m256i gv = _mm256_loadu_si256((const __m256i*)(grow + i));
                        __m256i res = _mm256_min_epu16(gv, cand);
                        _mm256_storeu_si256((__m256i*)(grow + i), res);
                    }
                    for (; i < sw; ++i) {
                        int cand = std::min((int)nrow[i] + 1, Tcap);
                        grow[i] = (T)std::min((int)grow[i], cand);
                    }
                } else
#endif
                {
                    for (int i = 0; i < sw; ++i) {
                        int cand = (int)std::min((int64_t)nrow[i] + 1, (int64_t)Tcap);
                        grow[i] = (T)std::min((int)grow[i], cand);
                    }
                }
            }
        }
        strip_one[s] = h_one ? 1 : 0;
        strip_zero[s] = h_zero ? 1 : 0;
    }

    Fields fields;
    if (virtual_tb) fields.has_zero = true; // virtual 0 rows (implies virtual_lr use)
    for (int s = 0; s < nstrips; ++s) {
        if (strip_one[s]) fields.has_one = true;
        if (strip_zero[s]) fields.has_zero = true;
    }

    // ---- Pass 2: exact integer lower envelope, parallel over rows ----
    float raw_max = 0.0f;
    const float T_f = (float)T_int;

    // Per-thread hull buffers live in the (master-thread) workspace, indexed
    // by OpenMP thread id. Avoids thread_local objects inside pool threads,
    // whose destructors can crash when the plugin DLL is unloaded.
    int max_threads = 1;
#if defined(_OPENMP)
    max_threads = std::max(1, omp_get_max_threads());
#endif
    ensure_size(w.hulls, (size_t)max_threads);
    for (int i = 0; i < max_threads; ++i) {
        HullBuffers& hb = w.hulls[(size_t)i];
        if ((int)hb.v.size() < GW + 2) { hb.v.resize(GW + 2); hb.t.resize(GW + 2); hb.gsq.resize(GW + 2); }
    }
    HullBuffers* hulls_ptr = w.hulls.data();

#pragma omp parallel firstprivate(hulls_ptr)
    {
        float thread_max = 0.0f;
        int tid = 0;
#if defined(_OPENMP)
        tid = omp_get_thread_num();
        if (tid < 0 || tid >= max_threads) tid = 0; // defensive; slots sized by max_threads
#endif
        HullBuffers& hb = hulls_ptr[tid];
        int* v = hb.v.data();
        int64_t* t = hb.t.data();
        int64_t* gsq = hb.gsq.data();

#pragma omp for schedule(dynamic, 16)
        for (int y = 0; y < GH; ++y) {
            const T* grow = g + (size_t)y * (size_t)GW;
            float* orow = out_field + (size_t)y * (size_t)GW;

            // row fast paths
            bool all_zero = true, all_ge = true;
            for (int x = 0; x < GW; ++x) {
                int gv = (int)grow[x];
                if (gv != 0) all_zero = false;
                if (gv < Tcap) all_ge = false;
                if (!all_zero && !all_ge) break;
            }
            if (all_zero) {
                for (int x = 0; x < GW; ++x) orow[x] = 0.0f;
                continue;
            }
            if (!virtual_lr && all_ge) {
                const float fill = is_const ? 1.0f : T_f;
                for (int x = 0; x < GW; ++x) orow[x] = fill;
                if (!is_const && T_f > thread_max) thread_max = T_f;
                continue;
            }

            // build envelope over active columns (+ virtual endpoints)
            int k = -1; // index of last hull parabola
            auto add_q = [&](int q, int gq) {
                const int64_t gq2 = (int64_t)gq * (int64_t)gq;
                if (k < 0) {
                    ++k;
                    v[k] = q; t[k] = std::numeric_limits<int64_t>::min() / 4; gsq[k] = gq2;
                    return;
                }
                int64_t t_new;
                for (;;) {
                    int64_t vi = v[k];
                    int64_t num = (int64_t)q * q - vi * vi + gq2 - gsq[k];
                    int64_t den = 2 * ((int64_t)q - vi);
                    int64_t sep = floor_div_pos(num, den);
                    t_new = sep + 1;
                    if (t_new > t[k] || k == 0) break;
                    --k;
                }
                ++k;
                v[k] = q; t[k] = t_new; gsq[k] = gq2;
            };

            if (virtual_lr) add_q(-1, 0);
            for (int x = 0; x < GW; ++x) {
                int gv = (int)grow[x];
                if (gv < Tcap) add_q(x, gv);
            }
            if (virtual_lr) add_q(GW, 0);
            const int count = k + 1;

            int kk = 0;
            float lmax = 0.0f;
            if (is_const) {
                if (threshold < 0) {
                    for (int x = 0; x < GW; ++x) orow[x] = 1.0f;
                } else {
                    for (int x = 0; x < GW; ++x) {
                        while (kk + 1 < count && t[kk + 1] <= x) ++kk;
                        int64_t dx = (int64_t)x - v[kk];
                        int64_t sq = dx * dx + gsq[kk];
                        orow[x] = (sq > thr_sq) ? 1.0f : 0.0f;
                    }
                }
            } else {
                for (int x = 0; x < GW; ++x) {
                    while (kk + 1 < count && t[kk + 1] <= x) ++kk;
                    int64_t dx = (int64_t)x - v[kk];
                    int64_t sq = dx * dx + gsq[kk];
                    float val;
                    if (sq >= T_sq) val = T_f;
                    else if (sq == 0) val = 0.0f;
                    else val = std::sqrt((float)sq);
                    orow[x] = val;
                    if (val > lmax) lmax = val;
                }
                if (lmax > thread_max) thread_max = lmax;
            }
        }
#pragma omp critical
        {
            if (thread_max > raw_max) raw_max = thread_max;
        }
    }

    // Degenerate EDT mask (no zero at all, no virtual boundary): the original
    // implementation yields distance 0 everywhere (INF converts to 0).
    if (!fields.has_zero && !(is_const && threshold < 0)) {
        const size_t n = (size_t)GW * (size_t)GH;
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < (int64_t)n; ++i) out_field[i] = 0.0f;
        return fields;
    }

    // Normalize by raw_max (non-constant): X = d' / raw_max. True division
    // (not multiply-by-inverse) so pixels at raw_max map to exactly 1.0f,
    // matching the reference bit-for-bit (matters for SPHERE near X=1).
    if (!is_const && raw_max > 0.0f) {
        const size_t n = (size_t)GW * (size_t)GH;
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < (int64_t)n; ++i) out_field[i] /= raw_max;
    }
    return fields;
}

Fields compute_edt_dispatch(const float* alpha_base, int stride, int off,
                            int W, int H, int GW, int GH, int ox, int oy,
                            bool inverted, bool virtual_tb, bool virtual_lr,
                            int threshold, const Params& p, float* out_field,
                            Workspace& w) {
    if (tcap_for(p, threshold) < 65535) {
        return compute_edt<uint16_t>(alpha_base, stride, off, W, H, GW, GH, ox, oy,
                                     inverted, virtual_tb, virtual_lr, threshold, p, out_field, w);
    }
    return compute_edt<int32_t>(alpha_base, stride, off, W, H, GW, GH, ox, oy,
                                inverted, virtual_tb, virtual_lr, threshold, p, out_field, w);
}

// ---------------------------------------------------------------------------
// Blurs (separable, replicated border). data is blurred in place using tmp.
// ---------------------------------------------------------------------------
void blur_box(float* data, int W, int H, float* tmp, int bs) {
    const double inv_ksize = 1.0 / (double)(2 * bs + 1);
    // horizontal: O(W) sliding window per row
#pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y) {
        const float* row = data + (size_t)y * (size_t)W;
        float* orow = tmp + (size_t)y * (size_t)W;
        double acc = 0.0;
        for (int k = -bs; k <= bs; ++k) {
            int xx = std::min(std::max(k, 0), W - 1);
            acc += (double)row[xx];
        }
        for (int x = 0; x < W; ++x) {
            orow[x] = (float)(acc * inv_ksize);
            int xa = std::min(x + bs + 1, W - 1);
            int xs = std::min(std::max(x - bs, 0), W - 1);
            acc += (double)row[xa] - (double)row[xs];
        }
    }
    // vertical: row-major over column strips, O(H) sliding per column
    const int strip_w = 256;
    const int nstrips = (W + strip_w - 1) / strip_w;
#pragma omp parallel for schedule(static)
    for (int s = 0; s < nstrips; ++s) {
        const int x0 = s * strip_w;
        const int x1 = std::min(W, x0 + strip_w);
        const int sw = x1 - x0;
        double acc[256];
        for (int i = 0; i < sw; ++i) {
            double a = 0.0;
            for (int k = -bs; k <= bs; ++k) {
                int yy = std::min(std::max(k, 0), H - 1);
                a += (double)tmp[(size_t)yy * (size_t)W + x0 + i];
            }
            acc[i] = a;
        }
        for (int y = 0; y < H; ++y) {
            float* orow = data + (size_t)y * (size_t)W + x0;
            for (int i = 0; i < sw; ++i) orow[i] = (float)(acc[i] * inv_ksize);
            int ya = std::min(y + bs + 1, H - 1);
            int ys = std::min(std::max(y - bs, 0), H - 1);
            const float* ra = tmp + (size_t)ya * (size_t)W + x0;
            const float* rs = tmp + (size_t)ys * (size_t)W + x0;
            for (int i = 0; i < sw; ++i) acc[i] += (double)ra[i] - (double)rs[i];
        }
    }
}

inline float clamp_idx_f(const float* row, int W, int x) {
    return row[std::min(std::max(x, 0), W - 1)];
}

void blur_gauss(float* data, int W, int H, float* tmp, int bs, Workspace& w) {
    const int ksize = 2 * bs + 1;
    const double sigma = 0.3 * ((ksize - 1) * 0.5 - 1.0) + 0.8;
    ensure_size(w.kernel, (size_t)ksize);
    float* ker = w.kernel.data();
    double sumk = 0.0;
    for (int i = 0; i < ksize; ++i) {
        int d = i - bs;
        double v = std::exp(-(double)d * (double)d / (2.0 * sigma * sigma));
        ker[i] = (float)v;
        sumk += v;
    }
    const float inv_sum = (float)(1.0 / sumk);
    for (int i = 0; i < ksize; ++i) ker[i] *= inv_sum;
    const float kc = ker[bs];

    // horizontal
#pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y) {
        const float* row = data + (size_t)y * (size_t)W;
        float* orow = tmp + (size_t)y * (size_t)W;
        const int x_in0 = bs;
        const int x_in1 = W - bs; // exclusive
        // left border
        for (int x = 0; x < std::min(x_in0, W); ++x) {
            float s = 0.0f;
            for (int kk = 0; kk < ksize; ++kk) s += clamp_idx_f(row, W, x + kk - bs) * ker[kk];
            orow[x] = s;
        }
        // interior: symmetric tap pairing
        if (x_in1 > x_in0) {
#if DG_HAS_AVX2
            int x = x_in0;
            const __m256 kc_v = _mm256_set1_ps(kc);
            for (; x + 8 <= x_in1; x += 8) {
                __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(row + x), kc_v);
                for (int d = 1; d <= bs; ++d) {
                    const __m256 kv = _mm256_set1_ps(ker[bs + d]);
                    __m256 pair = _mm256_add_ps(_mm256_loadu_ps(row + x - d), _mm256_loadu_ps(row + x + d));
                    acc = _mm256_add_ps(acc, _mm256_mul_ps(pair, kv));
                }
                _mm256_storeu_ps(orow + x, acc);
            }
            for (; x < x_in1; ++x) {
                float s = row[x] * kc;
                for (int d = 1; d <= bs; ++d) s += (row[x - d] + row[x + d]) * ker[bs + d];
                orow[x] = s;
            }
#else
            for (int x = x_in0; x < x_in1; ++x) {
                float s = row[x] * kc;
                for (int d = 1; d <= bs; ++d) s += (row[x - d] + row[x + d]) * ker[bs + d];
                orow[x] = s;
            }
#endif
        }
        // right border
        for (int x = std::max(x_in1, 0); x < W; ++x) {
            float s = 0.0f;
            for (int kk = 0; kk < ksize; ++kk) s += clamp_idx_f(row, W, x + kk - bs) * ker[kk];
            orow[x] = s;
        }
    }

    // vertical: row-major over row strips
    const int strip_h = 64;
    const int nstrips = (H + strip_h - 1) / strip_h;
#pragma omp parallel for schedule(static)
    for (int s = 0; s < nstrips; ++s) {
        const int y0 = s * strip_h;
        const int y1 = std::min(H, y0 + strip_h);
        for (int y = y0; y < y1; ++y) {
            float* orow = data + (size_t)y * (size_t)W;
            if (y >= bs && y < H - bs) {
#if DG_HAS_AVX2
                int x = 0;
                const __m256 kc_v = _mm256_set1_ps(kc);
                for (; x + 8 <= W; x += 8) {
                    __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(tmp + (size_t)y * (size_t)W + x), kc_v);
                    for (int d = 1; d <= bs; ++d) {
                        const __m256 kv = _mm256_set1_ps(ker[bs + d]);
                        __m256 pair = _mm256_add_ps(_mm256_loadu_ps(tmp + (size_t)(y - d) * (size_t)W + x),
                                                    _mm256_loadu_ps(tmp + (size_t)(y + d) * (size_t)W + x));
                        acc = _mm256_add_ps(acc, _mm256_mul_ps(pair, kv));
                    }
                    _mm256_storeu_ps(orow + x, acc);
                }
                for (; x < W; ++x) {
                    float sv = tmp[(size_t)y * (size_t)W + x] * kc;
                    for (int d = 1; d <= bs; ++d)
                        sv += (tmp[(size_t)(y - d) * (size_t)W + x] + tmp[(size_t)(y + d) * (size_t)W + x]) * ker[bs + d];
                    orow[x] = sv;
                }
#else
                for (int x = 0; x < W; ++x) {
                    float sv = tmp[(size_t)y * (size_t)W + x] * kc;
                    for (int d = 1; d <= bs; ++d)
                        sv += (tmp[(size_t)(y - d) * (size_t)W + x] + tmp[(size_t)(y + d) * (size_t)W + x]) * ker[bs + d];
                    orow[x] = sv;
                }
#endif
            } else {
                // border row (replicated): accumulate row by row
                for (int x = 0; x < W; ++x) orow[x] = 0.0f;
                for (int kk = 0; kk < ksize; ++kk) {
                    int yy = std::min(std::max(y + kk - bs, 0), H - 1);
                    const float* rrow = tmp + (size_t)yy * (size_t)W;
                    const float kv = ker[kk];
                    for (int x = 0; x < W; ++x) orow[x] += rrow[x] * kv;
                }
            }
        }
    }
}

void blur_inplace(float* data, int W, int H, const Params& p, Workspace& w) {
    if (W <= 0 || H <= 0) return;
    const int bs = std::max(1, (int)std::llround((double)p.blur_size));
    ensure_size(w.tmp, (size_t)W * (size_t)H);
    if (p.blur_mode == BLUR_NO_SCALE) blur_box(data, W, H, w.tmp.data(), bs);
    else blur_gauss(data, W, H, w.tmp.data(), bs, w);
}

int padding_for(const Params& p) {
    if (!p.use_padding) return 0;
    int maxt = std::max(p.inside_threshold, p.outside_threshold);
    int bs = (p.blur_mode != BLUR_NONE) ? p.blur_size : 0;
    int pad = maxt + bs + 1;
    if (pad < 0) pad = 0;
    if (pad > 4096) pad = 4096;
    return pad;
}

void crop_center(const float* src, int GW, int W, int H, int ox, int oy, float* dst) {
#pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y) {
        std::memcpy(dst + (size_t)y * (size_t)W,
                    src + (size_t)(y + oy) * (size_t)GW + ox,
                    (size_t)W * sizeof(float));
    }
}

// Computes the cropped field into ws.xfield and returns `degenerate`
// (original padded mask has no 1 or no 0).
bool compute_field_internal(const float* alpha_base, int stride, int off,
                            int W, int H, const Params& p, Workspace& w) {
    ensure_size(w.xfield, (size_t)W * (size_t)H);
    float* out = w.xfield.data();
    const bool blur_active = (p.blur_mode != BLUR_NONE) && (p.blur_size > 0);

    if (p.in_out == IN_OUT_INSIDE) {
        if (p.use_padding) {
            // Virtual zero boundary on the W x H grid (exact, see spec B4).
            ensure_size(w.field, (size_t)W * (size_t)H);
            Fields f = compute_edt_dispatch(alpha_base, stride, off, W, H, W, H, 0, 0,
                                            false, true, true, p.inside_threshold, p, w.field.data(), w);
            const bool degenerate = !(f.has_one && f.has_zero);
            if (blur_active) {
                // Padded pixels are all X=0, so a bs-wide zero halo suffices.
                const int bs = std::max(1, (int)std::llround((double)p.blur_size));
                const int BW = W + 2 * bs, BH = H + 2 * bs;
                ensure_size(w.expanded, (size_t)BW * (size_t)BH);
                float* expd = w.expanded.data();
                std::fill(expd, expd + (size_t)BW * (size_t)BH, 0.0f);
#pragma omp parallel for schedule(static)
                for (int y = 0; y < H; ++y)
                    std::memcpy(expd + (size_t)(y + bs) * (size_t)BW + bs,
                                w.field.data() + (size_t)y * (size_t)W, (size_t)W * sizeof(float));
                blur_inplace(expd, BW, BH, p, w);
                crop_center(expd, BW, W, H, bs, bs, out);
            } else {
                std::memcpy(out, w.field.data(), (size_t)W * (size_t)H * sizeof(float));
            }
            return degenerate;
        }
        ensure_size(w.field, (size_t)W * (size_t)H);
        Fields f = compute_edt_dispatch(alpha_base, stride, off, W, H, W, H, 0, 0,
                                        false, false, false, p.inside_threshold, p, w.field.data(), w);
        const bool degenerate = !(f.has_one && f.has_zero);
        if (blur_active) blur_inplace(w.field.data(), W, H, p, w);
        std::memcpy(out, w.field.data(), (size_t)W * (size_t)H * sizeof(float));
        return degenerate;
    }

    if (p.in_out == IN_OUT_OUTSIDE) {
        const int pad = padding_for(p);
        const int GW = W + 2 * pad, GH = H + 2 * pad;
        ensure_size(w.field, (size_t)GW * (size_t)GH);
        Fields f = compute_edt_dispatch(alpha_base, stride, off, W, H, GW, GH, pad, pad,
                                        true, false, false, p.outside_threshold, p, w.field.data(), w);
        const bool degenerate = !(f.has_one && f.has_zero);
        if (blur_active) blur_inplace(w.field.data(), GW, GH, p, w);
        if (pad == 0) std::memcpy(out, w.field.data(), (size_t)W * (size_t)H * sizeof(float));
        else crop_center(w.field.data(), GW, W, H, pad, pad, out);
        return degenerate;
    }

    // IN_OUT_BOTH: exact padded grid when padding, else W x H.
    const int pad = padding_for(p);
    const int GW = W + 2 * pad, GH = H + 2 * pad;
    ensure_size(w.field, (size_t)GW * (size_t)GH);
    ensure_size(w.field2, (size_t)GW * (size_t)GH);
    Fields fi = compute_edt_dispatch(alpha_base, stride, off, W, H, GW, GH, pad, pad,
                                     false, false, false, p.inside_threshold, p, w.field.data(), w);
    const bool degenerate = !(fi.has_one && fi.has_zero);
    (void)compute_edt_dispatch(alpha_base, stride, off, W, H, GW, GH, pad, pad,
                               true, false, false, p.outside_threshold, p, w.field2.data(), w);
    const size_t n = (size_t)GW * (size_t)GH;
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < (int64_t)n; ++i) {
        float a = w.field[(size_t)i], b = w.field2[(size_t)i];
        w.field[i] = a > b ? a : b;
    }
    if (blur_active) blur_inplace(w.field.data(), GW, GH, p, w);
    if (pad == 0) std::memcpy(out, w.field.data(), (size_t)W * (size_t)H * sizeof(float));
    else crop_center(w.field.data(), GW, W, H, pad, pad, out);
    return degenerate;
}

// ---------------------------------------------------------------------------
// Fused invert + interpolation + compose.
// ---------------------------------------------------------------------------
template <bool UseBg, bool Layer, int InOutMode, int InterpMode>
void compose_rows(const float* src_rgba, float* dst_rgba, const float* X,
                  int W, int H, const Params& p, bool blur_active) {
#pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y) {
        const float* srow = src_rgba + (size_t)y * (size_t)W * 4;
        float* drow = dst_rgba + (size_t)y * (size_t)W * 4;
        const float* xrow = X + (size_t)y * (size_t)W;
        for (int x = 0; x < W; ++x) {
            float xv = xrow[x];
            if (!p.invert) xv = 1.0f - xv;
            if (InterpMode == INTERP_CONSTANT) {
                if (!blur_active) xv = (xv > 0.0f) ? 1.0f : 0.0f;
            } else if (InterpMode == INTERP_SPHERE) {
                double dv = (double)xv;
                double v = std::sqrt(std::max(0.0, 1.0 - (1.0 - dv) * (1.0 - dv)));
                xv = (float)v;
            } else if (InterpMode == INTERP_POWER) {
                if (p.power != 1.0f) {
                    if (xv <= 0.0f) xv = 0.0f;
                    else if (xv < 1.0f) xv = std::pow(xv, p.power);
                }
            }
            const float* sp = srow + (size_t)x * 4;
            float* dp = drow + (size_t)x * 4;
            const float sa = sp[3];
            float d_alpha;
            if (InOutMode == IN_OUT_INSIDE) d_alpha = sa;
            else if (InOutMode == IN_OUT_OUTSIDE) d_alpha = std::min(std::max(1.0f - sa, 0.0f), 1.0f);
            else d_alpha = 1.0f;
            float fg0, fg1, fg2;
            if (Layer) {
                if (sa > 0.0f) {
                    fg0 = std::min(std::max(sp[0] / sa, 0.0f), 1.0f);
                    fg1 = std::min(std::max(sp[1] / sa, 0.0f), 1.0f);
                    fg2 = std::min(std::max(sp[2] / sa, 0.0f), 1.0f);
                } else { fg0 = fg1 = fg2 = 0.0f; }
            } else {
                fg0 = p.grad_color[0]; fg1 = p.grad_color[1]; fg2 = p.grad_color[2];
            }
            if (UseBg) {
                float oa = d_alpha;
                dp[0] = ((1.0f - xv) * p.bg_color[0] + xv * fg0) * oa;
                dp[1] = ((1.0f - xv) * p.bg_color[1] + xv * fg1) * oa;
                dp[2] = ((1.0f - xv) * p.bg_color[2] + xv * fg2) * oa;
                dp[3] = oa;
            } else {
                float oa = d_alpha * xv;
                dp[0] = fg0 * oa; dp[1] = fg1 * oa; dp[2] = fg2 * oa; dp[3] = oa;
            }
        }
    }
}

template <bool UseBg, bool Layer, int InOutMode>
void compose_dispatch_interp(const float* s, float* d, const float* X, int W, int H,
                             const Params& p, bool blur_active) {
    switch (p.interp_mode) {
        case INTERP_CONSTANT: compose_rows<UseBg, Layer, InOutMode, INTERP_CONSTANT>(s, d, X, W, H, p, blur_active); break;
        case INTERP_SPHERE:   compose_rows<UseBg, Layer, InOutMode, INTERP_SPHERE>(s, d, X, W, H, p, blur_active); break;
        case INTERP_POWER:    compose_rows<UseBg, Layer, InOutMode, INTERP_POWER>(s, d, X, W, H, p, blur_active); break;
        default:              compose_rows<UseBg, Layer, InOutMode, INTERP_LINEAR>(s, d, X, W, H, p, blur_active); break;
    }
}

template <bool UseBg, bool Layer>
void compose_dispatch_inout(const float* s, float* d, const float* X, int W, int H,
                            const Params& p, bool blur_active) {
    switch (p.in_out) {
        case IN_OUT_OUTSIDE: compose_dispatch_interp<UseBg, Layer, IN_OUT_OUTSIDE>(s, d, X, W, H, p, blur_active); break;
        case IN_OUT_BOTH:    compose_dispatch_interp<UseBg, Layer, IN_OUT_BOTH>(s, d, X, W, H, p, blur_active); break;
        default:             compose_dispatch_interp<UseBg, Layer, IN_OUT_INSIDE>(s, d, X, W, H, p, blur_active); break;
    }
}

void compose_dispatch(const float* s, float* d, const float* X, int W, int H,
                      const Params& p, bool blur_active) {
    if (p.use_bg_color) {
        if (p.render_mode == RENDER_LAYER) compose_dispatch_inout<true, true>(s, d, X, W, H, p, blur_active);
        else compose_dispatch_inout<true, false>(s, d, X, W, H, p, blur_active);
    } else {
        if (p.render_mode == RENDER_LAYER) compose_dispatch_inout<false, true>(s, d, X, W, H, p, blur_active);
        else compose_dispatch_inout<false, false>(s, d, X, W, H, p, blur_active);
    }
}

} // namespace

void compute_distance_field(const float* alpha, int width, int height,
                            const Params& p, float* out_x) {
    if (width <= 0 || height <= 0 || !alpha || !out_x) return;
    Workspace& w = ws();
    (void)compute_field_internal(alpha, 1, 0, width, height, p, w);
    std::memcpy(out_x, w.xfield.data(), (size_t)width * (size_t)height * sizeof(float));
}

void render(const float* src_rgba, float* dst_rgba, int width, int height,
            const Params& p) {
    if (width <= 0 || height <= 0 || !src_rgba || !dst_rgba) return;
    Workspace& w = ws();
    const bool degenerate = compute_field_internal(src_rgba, 4, 3, width, height, p, w);
    const size_t npix = (size_t)width * (size_t)height;
    if (degenerate) {
        float oa; float orr, og, ob;
        if (p.use_bg_color) {
            oa = 1.0f; orr = p.bg_color[0]; og = p.bg_color[1]; ob = p.bg_color[2];
        } else {
            oa = 0.0f; orr = og = ob = 0.0f;
        }
#pragma omp parallel for schedule(static)
        for (int y = 0; y < height; ++y) {
            float* drow = dst_rgba + (size_t)y * (size_t)width * 4;
            for (int x = 0; x < width; ++x) {
                float* dp = drow + (size_t)x * 4;
                dp[0] = orr; dp[1] = og; dp[2] = ob; dp[3] = oa;
            }
        }
        (void)npix;
        return;
    }
    const bool blur_active = (p.blur_mode != BLUR_NONE) && (p.blur_size > 0);
    compose_dispatch(src_rgba, dst_rgba, w.xfield.data(), width, height, p, blur_active);
}

} // namespace dg
