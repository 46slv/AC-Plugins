#include "ac_smoother_core.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace ac {
namespace {

struct Workspace {
    std::vector<float> bufA; // current P (sanitized, ping-pong)
    std::vector<float> bufB; // next / tmp rgba
    std::vector<float> bufC; // smooth rgba (mode 1 vertical)
    std::vector<float> maskArr;
    std::vector<uint8_t> edges; // bit0 H_EDGE, bit1 V_EDGE
    std::vector<float> wHCur;
    std::vector<float> wHUp;
    std::vector<float> wVCur;
    std::vector<float> wVLeft;
    std::vector<float> f1; // E0 (mode1)
    std::vector<float> f2; // tmp_e
    std::vector<float> f3; // band_e
    std::vector<float> kernel;
};

Workspace& ws() {
    thread_local Workspace* w = nullptr;
    if (!w) w = new Workspace();
    return *w;
}

template <typename T>
void ensure(std::vector<T>& v, size_t n) {
    if (v.size() < n) v.resize(n);
}

inline float sanitize_comp(float v) { return clamp01(finite_or(v)); }

inline float edge_diff_px(const float* a, const float* b, bool alpha_aware) {
    if (a[0] == b[0] && a[1] == b[1] && a[2] == b[2] && a[3] == b[3]) return 0.0f;
    const float da = std::fabs(a[3] - b[3]);
    if (!alpha_aware && (a[3] <= kAlphaEps || b[3] <= kAlphaEps)) return 0.0f;
    const float ma = std::min(a[3], b[3]);
    float color_d = 0.0f;
    if (ma > kAlphaEps) {
        color_d = std::max({std::fabs(a[0] / a[3] - b[0] / b[3]),
                            std::fabs(a[1] / a[3] - b[1] / b[3]),
                            std::fabs(a[2] / a[3] - b[2] / b[3])}) * ma;
    }
    const float pm_d = std::max({std::fabs(a[0] - b[0]), std::fabs(a[1] - b[1]), std::fabs(a[2] - b[2])});
    float m = std::max(color_d, pm_d);
    if (alpha_aware) m = std::max(m, da);
    return m;
}


// True iff edge_diff >= thr, with early exits (flat cel regions dominate).
inline bool edge_ge_px(const float* a, const float* b, bool alpha_aware, float thr) {
    if (a[0] == b[0] && a[1] == b[1] && a[2] == b[2] && a[3] == b[3]) return false;
    if (!alpha_aware && (a[3] <= kAlphaEps || b[3] <= kAlphaEps)) return false;
    const float pm_d = std::max({std::fabs(a[0] - b[0]), std::fabs(a[1] - b[1]), std::fabs(a[2] - b[2])});
    if (pm_d >= thr) return true;
    if (alpha_aware && std::fabs(a[3] - b[3]) >= thr) return true;
    const float ma = std::min(a[3], b[3]);
    if (ma <= kAlphaEps) return false;
    const float need = thr / ma;
    if (std::fabs(a[0] / a[3] - b[0] / b[3]) >= need) return true;
    if (std::fabs(a[1] / a[3] - b[1] / b[3]) >= need) return true;
    if (std::fabs(a[2] / a[3] - b[2] / b[3]) >= need) return true;
    return false;
}

// Height function along a span of length L (pixel intervals [0,L]).
// kind: 0 = linear h0->h1 (straight/Z/L), 1 = U tent (h0 at ends, 0 at center).
inline float height_at(int kind, float h0, float h1, float L, float t) {
    if (kind == 1) {
        const float half = 0.5f * L;
        if (half <= 0.0f) return 0.0f;
        if (t <= half) return h0 * (1.0f - t / half);
        return h1 * ((t - half) / half);
    }
    if (L <= 0.0f) return h0;
    return h0 + (h1 - h0) * (t / L);
}

// Exact integral of positive/negative parts of piecewise-linear h over [a,b].
void integrate_span(int kind, float h0, float h1, float L, float a, float b,
                    float& area_pos, float& area_neg) {
    area_pos = 0.0f; area_neg = 0.0f;
    if (b <= a) return;
    // Critical points: ends, tent center, zero crossings of each linear piece.
    float pts[8];
    int npts = 0;
    auto add_pt = [&](float t) {
        if (t >= a && t <= b) pts[npts++] = t;
    };
    add_pt(a); add_pt(b);
    if (kind == 1) {
        add_pt(0.5f * L);
        // zero at center only (both ends same sign) - already added
    }
    // zero crossings: split linear pieces at breakpoints
    if (kind == 1) {
        const float half = 0.5f * L;
        const float segs[2][3] = {{0.0f, h0, 0.0f}, {half, 0.0f, h1}};
        // piece1: h0 -> 0 over [0,half]; piece2: 0 -> h1 over [half,L]; zero only at half.
        (void)segs;
    } else {
        if (h0 != h1) {
            const float tz = L * h0 / (h0 - h1);
            add_pt(tz);
        }
    }
    // sort (insertion, tiny)
    for (int i = 1; i < npts; ++i) {
        float v = pts[i]; int j = i - 1;
        while (j >= 0 && pts[j] > v) { pts[j + 1] = pts[j]; --j; }
        pts[j + 1] = v;
    }
    for (int i = 0; i + 1 < npts; ++i) {
        const float t0 = pts[i], t1 = pts[i + 1];
        const float dt = t1 - t0;
        if (dt <= 0.0f) continue;
        const float ha = height_at(kind, h0, h1, L, t0);
        const float hb = height_at(kind, h0, h1, L, t1);
        if (ha >= 0.0f && hb >= 0.0f) {
            area_pos += 0.5f * (ha + hb) * dt;
        } else if (ha <= 0.0f && hb <= 0.0f) {
            area_neg += -0.5f * (ha + hb) * dt;
        } else {
            // sign change inside (should not happen after splits); split at midpoint recursively-ish
            const float tm = 0.5f * (t0 + t1);
            float ap1, an1, ap2, an2;
            // use trapezoid on halves with exact sign handling per half endpoint signs
            const float hm = height_at(kind, h0, h1, L, tm);
            auto seg = [&](float x0, float x1, float hx0, float hx1, float& ap, float& an) {
                ap = an = 0.0f;
                const float d = x1 - x0;
                if (hx0 >= 0.0f && hx1 >= 0.0f) ap = 0.5f * (hx0 + hx1) * d;
                else if (hx0 <= 0.0f && hx1 <= 0.0f) an = -0.5f * (hx0 + hx1) * d;
                else {
                    // crossing inside half: zero at fraction
                    const float f = hx0 / (hx0 - hx1);
                    const float xz = x0 + f * d;
                    if (hx0 > 0.0f) { ap = 0.5f * hx0 * (xz - x0); an = -0.5f * hx1 * (x1 - xz); }
                    else { an = -0.5f * hx0 * (xz - x0); ap = 0.5f * hx1 * (x1 - xz); }
                }
            };
            seg(t0, tm, ha, hm, ap1, an1);
            seg(tm, t1, hm, hb, ap2, an2);
            area_pos += ap1 + ap2;
            area_neg += an1 + an2;
        }
    }
}

inline float h_from_code(int c) {
    if (c == 1) return 0.5f;
    if (c == 2) return -0.5f;
    return 0.0f;
}

} // namespace

void render_smoother(const float* src_rgba, float* dst_rgba, int W, int H,
                     const MaskView& mask, const SmootherParams& params) {
    if (!src_rgba || !dst_rgba || W <= 0 || H <= 0) return;
    const size_t N = static_cast<size_t>(W) * static_cast<size_t>(H);
    const float strength = finite_or(params.strength);
    const float thr = std::max(0.0f, finite_or(params.edge_threshold));
    const int search = std::min(64, std::max(1, params.search_range));
    const int iterations = std::min(4, std::max(1, params.iterations));
    const float cp = clamp01(finite_or(params.corner_preserve));
    const float atten = 1.0f - cp;
    const float fl = std::min(0.99f, std::max(0.0f, finite_or(params.mask_floor)));

    Workspace& w = ws();
    ensure(w.bufA, N * 4u);
    ensure(w.bufB, N * 4u);
    ensure(w.maskArr, N);
    ensure(w.edges, N);
    float* bufA = w.bufA.data();
    float* bufB = w.bufB.data();
    float* M = w.maskArr.data();
    uint8_t* edgeArr = w.edges.data();

    // Sanitize into bufA and compute effective mask (once, from original src).
#pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
            const float* p = src_rgba + idx * 4u;
            float* q = bufA + idx * 4u;
            const float a = sanitize_comp(p[3]);
            float r = sanitize_comp(p[0]);
            float g = sanitize_comp(p[1]);
            float b = sanitize_comp(p[2]);
            if (a <= 0.0f) { r = g = b = 0.0f; }
            q[0] = r; q[1] = g; q[2] = b; q[3] = a;

            float rm = sample_mask_view(mask, idx, params.mask_channel, params.invert_mask);
            if (params.protect_dark_lines && a > kAlphaEps) {
                const float sr = clamp01(r / a), sg = clamp01(g / a), sb = clamp01(b / a);
                const float lum = luma_rec709(sr, sg, sb);
                if (lum <= finite_or(params.line_threshold)) rm = 0.0f;
            }
            M[idx] = (rm <= fl) ? 0.0f : (rm - fl) / (1.0f - fl);
        }
    }

    if (strength <= 0.0f) {
        std::copy(bufA, bufA + N * 4u, dst_rgba);
        return;
    }

    float* cur = bufA;
    float* nxt = bufB;

    auto compute_edges = [&](const float* P) {
#pragma omp parallel for schedule(static)
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
                uint8_t e = 0;
                if (M[idx] > 0.0f) {
                    const float* pp = P + idx * 4u;
                    if (y > 0 && M[idx - static_cast<size_t>(W)] > 0.0f &&
                        edge_ge_px(pp, P + (idx - static_cast<size_t>(W)) * 4u, params.alpha_aware, thr))
                        e |= 1;
                    if (x > 0 && M[idx - 1] > 0.0f &&
                        edge_ge_px(pp, P + (idx - 1) * 4u, params.alpha_aware, thr))
                        e |= 2;
                }
                edgeArr[idx] = e;
            }
        }
    };

    auto edge_at = [&](int x, int y) -> uint8_t {
        if (x < 0 || x >= W || y < 0 || y >= H) return 0;
        return edgeArr[static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)];
    };
    auto has_h = [&](int x, int y) -> bool { return (edge_at(x, y) & 1) != 0; };
    auto has_v = [&](int x, int y) -> bool { return (edge_at(x, y) & 2) != 0; };

    if (params.mode == SMOOTH_STAIRCASE_AA) {
        ensure(w.wHCur, N); ensure(w.wHUp, N); ensure(w.wVCur, N); ensure(w.wVLeft, N);
        float* wHC = w.wHCur.data();
        float* wHU = w.wHUp.data();
        float* wVC = w.wVCur.data();
        float* wVL = w.wVLeft.data();

        for (int it = 0; it < iterations; ++it) {
            compute_edges(cur);

            // Pass 2: per-edge-pixel span weights.
#pragma omp parallel for schedule(static)
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
                    wHC[idx] = wHU[idx] = wVC[idx] = wVL[idx] = 0.0f;
                    const uint8_t e = edgeArr[idx];

                    if (e & 1) { // H_EDGE at (x,y)
                        int dl = 0;
                        while (dl < search && x - dl - 1 >= 0 && has_h(x - dl - 1, y)) ++dl;
                        int dr = 0;
                        while (dr < search && x + dr + 1 < W && has_h(x + dr + 1, y)) ++dr;
                        const int lx = x - dl, rx = x + dr;
                        const int L = dl + dr + 1;
                        const bool l_up = has_v(lx, y - 1);
                        const bool l_dn = has_v(lx, y);
                        const bool r_up = (rx + 1 < W) && has_v(rx + 1, y - 1);
                        const bool r_dn = (rx + 1 < W) && has_v(rx + 1, y);
                        const int cL = (l_up ? 1 : 0) | (l_dn ? 2 : 0);
                        const int cR = (r_up ? 1 : 0) | (r_dn ? 2 : 0);
                        const float h0 = h_from_code(cL);
                        const float h1 = h_from_code(cR);
                        const bool crossL = (cL == 1 || cL == 2);
                        const bool crossR = (cR == 1 || cR == 2);
                        const bool is_u = (cL == cR && (cL == 1 || cL == 2));
                        const bool is_l = (crossL != crossR);
                        float ap, an;
                        integrate_span(is_u ? 1 : 0, h0, h1, static_cast<float>(L),
                                       static_cast<float>(dl), static_cast<float>(dl + 1), ap, an);
                        float factor = 1.0f;
                        if (is_u) factor *= atten;
                        const bool l_wall = (l_up && y >= 2 && has_v(lx, y - 2)) ||
                                            (l_dn && y + 1 < H && has_v(lx, y + 1));
                        const bool r_wall = (rx + 1 < W) &&
                                            ((r_up && y >= 2 && has_v(rx + 1, y - 2)) ||
                                             (r_dn && y + 1 < H && has_v(rx + 1, y + 1)));
                        bool attL = false, attR = false;
                        if (dl == 0 && l_wall) attL = true;
                        if (dr == 0 && r_wall) attR = true;
                        if (is_l) {
                            if (crossL && l_wall) attL = true;
                            if (crossR && r_wall) attR = true;
                        }
                        if (attL) factor *= atten;
                        if (attR) factor *= atten;
                        wHC[idx] = ap * factor;
                        wHU[idx] = an * factor;
                    }

                    if (e & 2) { // V_EDGE at (x,y)
                        int du = 0;
                        while (du < search && y - du - 1 >= 0 && has_v(x, y - du - 1)) ++du;
                        int dd = 0;
                        while (dd < search && y + dd + 1 < H && has_v(x, y + dd + 1)) ++dd;
                        const int ty = y - du, by = y + dd;
                        const int L = du + dd + 1;
                        const bool t_lt = has_h(x - 1, ty);
                        const bool t_rt = has_h(x, ty);
                        const bool b_lt = (by + 1 < H) && has_h(x - 1, by + 1);
                        const bool b_rt = (by + 1 < H) && has_h(x, by + 1);
                        const int cT = (t_lt ? 1 : 0) | (t_rt ? 2 : 0);
                        const int cB = (b_lt ? 1 : 0) | (b_rt ? 2 : 0);
                        const float h0 = h_from_code(cT);
                        const float h1 = h_from_code(cB);
                        const bool crossT = (cT == 1 || cT == 2);
                        const bool crossB = (cB == 1 || cB == 2);
                        const bool is_u = (cT == cB && (cT == 1 || cT == 2));
                        const bool is_l = (crossT != crossB);
                        float ap, an;
                        integrate_span(is_u ? 1 : 0, h0, h1, static_cast<float>(L),
                                       static_cast<float>(du), static_cast<float>(du + 1), ap, an);
                        float factor = 1.0f;
                        if (is_u) factor *= atten;
                        const bool t_wall = (t_lt && x >= 2 && has_h(x - 2, ty)) ||
                                            (t_rt && x + 1 < W && has_h(x + 1, ty));
                        const bool b_wall = (by + 1 < H) &&
                                            ((b_lt && x >= 2 && has_h(x - 2, by + 1)) ||
                                             (b_rt && x + 1 < W && has_h(x + 1, by + 1)));
                        bool attT = false, attB = false;
                        if (du == 0 && t_wall) attT = true;
                        if (dd == 0 && b_wall) attB = true;
                        if (is_l) {
                            if (crossT && t_wall) attT = true;
                            if (crossB && b_wall) attB = true;
                        }
                        if (attT) factor *= atten;
                        if (attB) factor *= atten;
                        wVC[idx] = ap * factor;
                        wVL[idx] = an * factor;
                    }
                }
            }

            // Pass 3: mask-weighted convex blend.
#pragma omp parallel for schedule(static)
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
                    float* op = nxt + idx * 4u;
                    const float* pp = cur + idx * 4u;
                    const float selfM = M[idx];
                    float w_up = 0.0f, w_dn = 0.0f, w_lt = 0.0f, w_rt = 0.0f;
                    if (y > 0) w_up = wHC[idx] * strength * std::min(selfM, M[idx - static_cast<size_t>(W)]);
                    if (y + 1 < H) w_dn = wHU[idx + static_cast<size_t>(W)] * strength * std::min(selfM, M[idx + static_cast<size_t>(W)]);
                    if (x > 0) w_lt = wVC[idx] * strength * std::min(selfM, M[idx - 1]);
                    if (x + 1 < W) w_rt = wVL[idx + 1] * strength * std::min(selfM, M[idx + 1]);
                    const float wsum = w_up + w_dn + w_lt + w_rt;
                    if (wsum <= 1e-6f) {
                        op[0] = pp[0]; op[1] = pp[1]; op[2] = pp[2]; op[3] = pp[3];
                        continue;
                    }
                    float s = wsum;
                    if (s > 1.0f) {
                        const float inv = 1.0f / s;
                        w_up *= inv; w_dn *= inv; w_lt *= inv; w_rt *= inv; s = 1.0f;
                    }
                    float acc[4];
                    const float selfw = 1.0f - s;
                    for (int c = 0; c < 4; ++c) acc[c] = selfw * pp[c];
                    if (w_up > 0.0f) { const float* q = cur + (idx - static_cast<size_t>(W)) * 4u; for (int c = 0; c < 4; ++c) acc[c] += w_up * q[c]; }
                    if (w_dn > 0.0f) { const float* q = cur + (idx + static_cast<size_t>(W)) * 4u; for (int c = 0; c < 4; ++c) acc[c] += w_dn * q[c]; }
                    if (w_lt > 0.0f) { const float* q = cur + (idx - 1) * 4u; for (int c = 0; c < 4; ++c) acc[c] += w_lt * q[c]; }
                    if (w_rt > 0.0f) { const float* q = cur + (idx + 1) * 4u; for (int c = 0; c < 4; ++c) acc[c] += w_rt * q[c]; }
                    op[0] = acc[0]; op[1] = acc[1]; op[2] = acc[2]; op[3] = acc[3];
                }
            }
            std::swap(cur, nxt);
        }
    } else { // SMOOTH_BOUNDARY_SOFTEN
        ensure(w.bufC, N * 4u);
        ensure(w.f1, N); ensure(w.f2, N); ensure(w.f3, N);
        float* bufC = w.bufC.data();
        float* E0 = w.f1.data();
        float* tmpE = w.f2.data();
        float* bandE = w.f3.data();

        const float sigma = std::max(0.25f, finite_or(params.soften_radius) * 0.5f);
        int R = static_cast<int>(std::ceil(2.5f * sigma));
        R = std::min(40, std::max(1, R));
        ensure(w.kernel, static_cast<size_t>(R + 1));
        float* kern = w.kernel.data();
        for (int k = 0; k <= R; ++k) kern[k] = std::exp(-static_cast<float>(k * k) / (2.0f * sigma * sigma));

        for (int it = 0; it < iterations; ++it) {
            compute_edges(cur);

            // Pass 1: E0 seed + corner factor computed on the fly in final blend.
#pragma omp parallel for schedule(static)
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
                    float e0 = 0.0f;
                    if (M[idx] > 0.0f) {
                        const float* pp = cur + idx * 4u;
                        auto nb_edge = [&](int nx, int ny) -> bool {
                            if (nx < 0 || nx >= W || ny < 0 || ny >= H) return false;
                            const size_t nidx = static_cast<size_t>(ny) * static_cast<size_t>(W) + static_cast<size_t>(nx);
                            return M[nidx] > 0.0f &&
                                   edge_ge_px(pp, cur + nidx * 4u, params.alpha_aware, thr);
                        };
                        if (nb_edge(x, y - 1) || nb_edge(x, y + 1) || nb_edge(x - 1, y) || nb_edge(x + 1, y))
                            e0 = 1.0f;
                    }
                    E0[idx] = e0;
                }
            }

            // Horizontal barrier-stopped pass: cur -> nxt (tmp rgba), E0 -> tmpE.
#pragma omp parallel for schedule(static)
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
                    float* tp = nxt + idx * 4u;
                    const float* pp = cur + idx * 4u;
                    if (M[idx] <= 0.0f) {
                        tp[0] = pp[0]; tp[1] = pp[1]; tp[2] = pp[2]; tp[3] = pp[3];
                        tmpE[idx] = 0.0f;
                        continue;
                    }
                    float sr = kern[0] * M[idx] * pp[0];
                    float sg = kern[0] * M[idx] * pp[1];
                    float sb = kern[0] * M[idx] * pp[2];
                    float sa = kern[0] * M[idx] * pp[3];
                    float sw = kern[0] * M[idx];
                    float se = kern[0] * E0[idx];
                    float sew = kern[0];
                    for (int dx = 1; dx <= R; ++dx) {
                        const int nx = x + dx;
                        if (nx >= W) break;
                        const size_t nidx = idx + static_cast<size_t>(dx);
                        if (M[nidx] <= 0.0f) break;
                        const float wk = kern[dx] * M[nidx];
                        const float* qp = cur + nidx * 4u;
                        sr += wk * qp[0]; sg += wk * qp[1]; sb += wk * qp[2]; sa += wk * qp[3];
                        sw += wk;
                        se += kern[dx] * E0[nidx];
                        sew += kern[dx];
                    }
                    for (int dx = 1; dx <= R; ++dx) {
                        const int nx = x - dx;
                        if (nx < 0) break;
                        const size_t nidx = idx - static_cast<size_t>(dx);
                        if (M[nidx] <= 0.0f) break;
                        const float wk = kern[dx] * M[nidx];
                        const float* qp = cur + nidx * 4u;
                        sr += wk * qp[0]; sg += wk * qp[1]; sb += wk * qp[2]; sa += wk * qp[3];
                        sw += wk;
                        se += kern[dx] * E0[nidx];
                        sew += kern[dx];
                    }
                    const float inv = (sw > 0.0f) ? (1.0f / sw) : 0.0f;
                    tp[0] = sr * inv; tp[1] = sg * inv; tp[2] = sb * inv; tp[3] = sa * inv;
                    tmpE[idx] = (sew > 0.0f) ? (se / sew) : 0.0f;
                }
            }

            // Vertical barrier-stopped pass: nxt -> bufC (smooth), tmpE -> bandE.
#pragma omp parallel for schedule(static)
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
                    float* sp2 = bufC + idx * 4u;
                    const float* tp = nxt + idx * 4u;
                    if (M[idx] <= 0.0f) {
                        const float* pp = cur + idx * 4u;
                        sp2[0] = pp[0]; sp2[1] = pp[1]; sp2[2] = pp[2]; sp2[3] = pp[3];
                        bandE[idx] = 0.0f;
                        continue;
                    }
                    float sr = kern[0] * M[idx] * tp[0];
                    float sg = kern[0] * M[idx] * tp[1];
                    float sb = kern[0] * M[idx] * tp[2];
                    float sa = kern[0] * M[idx] * tp[3];
                    float sw = kern[0] * M[idx];
                    float se = kern[0] * tmpE[idx];
                    float sew = kern[0];
                    for (int dy = 1; dy <= R; ++dy) {
                        const int ny = y + dy;
                        if (ny >= H) break;
                        const size_t nidx = idx + static_cast<size_t>(dy) * static_cast<size_t>(W);
                        if (M[nidx] <= 0.0f) break;
                        const float wk = kern[dy] * M[nidx];
                        const float* qp = nxt + nidx * 4u;
                        sr += wk * qp[0]; sg += wk * qp[1]; sb += wk * qp[2]; sa += wk * qp[3];
                        sw += wk;
                        se += kern[dy] * tmpE[nidx];
                        sew += kern[dy];
                    }
                    for (int dy = 1; dy <= R; ++dy) {
                        const int ny = y - dy;
                        if (ny < 0) break;
                        const size_t nidx = idx - static_cast<size_t>(dy) * static_cast<size_t>(W);
                        if (M[nidx] <= 0.0f) break;
                        const float wk = kern[dy] * M[nidx];
                        const float* qp = nxt + nidx * 4u;
                        sr += wk * qp[0]; sg += wk * qp[1]; sb += wk * qp[2]; sa += wk * qp[3];
                        sw += wk;
                        se += kern[dy] * tmpE[nidx];
                        sew += kern[dy];
                    }
                    const float inv = (sw > 0.0f) ? (1.0f / sw) : 0.0f;
                    sp2[0] = sr * inv; sp2[1] = sg * inv; sp2[2] = sb * inv; sp2[3] = sa * inv;
                    bandE[idx] = (sew > 0.0f) ? (se / sew) : 0.0f;
                }
            }

            // Final blend with corner factor from edge junctions.
#pragma omp parallel for schedule(static)
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
                    float* op = nxt + idx * 4u; // tmp buffer, consumed by vertical pass; per-pixel own index
                    const float* pp = cur + idx * 4u;
                    if (M[idx] <= 0.0f) {
                        op[0] = pp[0]; op[1] = pp[1]; op[2] = pp[2]; op[3] = pp[3];
                        continue;
                    }
                    bool corner = false;
                    // four junctions of this pixel; both arms must continue one more px.
                    if (has_h(x, y) && has_v(x, y) && has_h(x + 1, y) && has_v(x, y + 1)) corner = true;
                    if (has_h(x, y) && has_v(x + 1, y) && has_h(x - 1, y) && has_v(x + 1, y + 1)) corner = true;
                    if (has_h(x, y + 1) && has_v(x, y) && has_h(x + 1, y + 1) && has_v(x, y - 1)) corner = true;
                    if (has_h(x, y + 1) && has_v(x + 1, y) && has_h(x - 1, y + 1) && has_v(x + 1, y - 1)) corner = true;
                    const float C = corner ? atten : 1.0f;
                    const float B = clamp01(bandE[idx] * 2.5f) * M[idx];
                    const float t = clamp01(strength * B * C);
                    const float* sq = bufC + idx * 4u;
                    const float it = 1.0f - t;
                    op[0] = it * pp[0] + t * sq[0];
                    op[1] = it * pp[1] + t * sq[1];
                    op[2] = it * pp[2] + t * sq[2];
                    op[3] = it * pp[3] + t * sq[3];
                }
            }
            std::swap(cur, nxt);
        }
    }

    std::copy(cur, cur + N * 4u, dst_rgba);
}

} // namespace ac
