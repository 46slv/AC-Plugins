#include "ac_colorkey_core.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <vector>

namespace ac {
namespace {

struct Workspace {
    std::vector<float> san;
    std::vector<float> score;
    std::vector<int16_t> slot;
    std::vector<float> matteA;
    std::vector<float> matteB;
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

inline float score_from_dist(float d, float tol, float soft) {
    if (d <= tol) return 1.0f;
    if (soft <= 1e-6f) return 0.0f;
    if (d >= tol + soft) return 0.0f;
    return 1.0f - (d - tol) / soft;
}

// Separable 1D sliding-window max/min, window [i-R, i+R] clamped to the line.
void sliding_extreme(const float* in, float* out, int W, int H, int R, bool is_max, bool horizontal) {
    if (R <= 0) {
        std::copy(in, in + static_cast<size_t>(W) * static_cast<size_t>(H), out);
        return;
    }
    auto better = [&](float a, float b) { return is_max ? (a >= b) : (a <= b); };
    if (horizontal) {
#pragma omp parallel
        {
            std::deque<int> dq;
#pragma omp for schedule(static)
            for (int y = 0; y < H; ++y) {
                dq.clear();
                const float* row = in + static_cast<size_t>(y) * static_cast<size_t>(W);
                float* orow = out + static_cast<size_t>(y) * static_cast<size_t>(W);
                const int seed = std::min(R, W - 1);
                for (int i = 0; i <= seed; ++i) {
                    while (!dq.empty() && better(row[i], row[dq.back()])) dq.pop_back();
                    dq.push_back(i);
                }
                for (int x = 0; x < W; ++x) {
                    while (!dq.empty() && dq.front() < x - R) dq.pop_front();
                    orow[x] = dq.empty() ? row[x] : row[dq.front()];
                    const int add = x + R + 1;
                    if (add < W) {
                        while (!dq.empty() && better(row[add], row[dq.back()])) dq.pop_back();
                        dq.push_back(add);
                    }
                }
            }
        }
    } else {
#pragma omp parallel
        {
            std::deque<int> dq;
#pragma omp for schedule(static)
            for (int x = 0; x < W; ++x) {
                dq.clear();
                auto at = [&](int yy) -> float { return in[static_cast<size_t>(yy) * static_cast<size_t>(W) + static_cast<size_t>(x)]; };
                const int seed = std::min(R, H - 1);
                for (int i = 0; i <= seed; ++i) {
                    while (!dq.empty() && better(at(i), at(dq.back()))) dq.pop_back();
                    dq.push_back(i);
                }
                for (int y = 0; y < H; ++y) {
                    while (!dq.empty() && dq.front() < y - R) dq.pop_front();
                    out[static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)] =
                        dq.empty() ? at(y) : at(dq.front());
                    const int add = y + R + 1;
                    if (add < H) {
                        while (!dq.empty() && better(at(add), at(dq.back()))) dq.pop_back();
                        dq.push_back(add);
                    }
                }
            }
        }
    }
}

void gaussian_blur_separable(const float* in, float* out, float* tmp, int W, int H,
                             const float* kern, int R) {
    const int ksz = 2 * R + 1;
    float wsum = 0.0f;
    for (int k = 0; k < ksz; ++k) wsum += kern[k];
    const float inv = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
#pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y) {
        const float* row = in + static_cast<size_t>(y) * static_cast<size_t>(W);
        float* trow = tmp + static_cast<size_t>(y) * static_cast<size_t>(W);
        for (int x = 0; x < W; ++x) {
            float acc = 0.0f;
            for (int k = -R; k <= R; ++k) {
                const int xx = std::min(W - 1, std::max(0, x + k));
                acc += kern[k + R] * row[xx];
            }
            trow[x] = acc * inv;
        }
    }
#pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y) {
        float* orow = out + static_cast<size_t>(y) * static_cast<size_t>(W);
        for (int x = 0; x < W; ++x) {
            float acc = 0.0f;
            for (int k = -R; k <= R; ++k) {
                const int yy = std::min(H - 1, std::max(0, y + k));
                acc += kern[k + R] * tmp[static_cast<size_t>(yy) * static_cast<size_t>(W) + static_cast<size_t>(x)];
            }
            orow[x] = acc * inv;
        }
    }
}

} // namespace

void render_colorkey(const float* src_rgba, float* dst_rgba, int W, int H,
                     const MaskView& mask, const ColorKeyParams& params) {
    if (!src_rgba || !dst_rgba || W <= 0 || H <= 0) return;
    const size_t N = static_cast<size_t>(W) * static_cast<size_t>(H);
    Workspace& w = ws();
    ensure(w.score, N);
    ensure(w.slot, N);
    ensure(w.matteA, N);
    ensure(w.matteB, N);
    float* best_score = w.score.data();
    int16_t* best_slot = w.slot.data();
    float* matteA = w.matteA.data();
    float* matteB = w.matteB.data();

    const float tol = std::max(0.0f, finite_or(params.tolerance));
    const float soft = std::max(0.0f, finite_or(params.softness));

    float key_rgb[kMaxKeyColors][3];
    float key_lab[kMaxKeyColors][3];
    bool en[kMaxKeyColors];
    for (int k = 0; k < kMaxKeyColors; ++k) {
        en[k] = params.enabled[k];
        for (int c = 0; c < 3; ++c) key_rgb[k][c] = clamp01(finite_or(params.colors[k][c]));
        if (params.match_mode == MATCH_OKLAB) {
            float L, oa, ob;
            srgb_to_oklab(key_rgb[k][0], key_rgb[k][1], key_rgb[k][2], L, oa, ob);
            key_lab[k][0] = L; key_lab[k][1] = oa; key_lab[k][2] = ob;
        }
    }

#pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y) {
        float cache_sr = -1.0e30f, cache_sg = 0.0f, cache_sb = 0.0f;
        float cache_L = 0.0f, cache_oa = 0.0f, cache_ob = 0.0f;
        for (int x = 0; x < W; ++x) {
            const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
            const float* p = src_rgba + idx * 4u;
            const float a = sanitize_comp(p[3]);
            float r = sanitize_comp(p[0]);
            float g = sanitize_comp(p[1]);
            float b = sanitize_comp(p[2]);
            if (a <= 0.0f) { r = g = b = 0.0f; }

            float bs = 0.0f;
            int16_t bslot = -1;
            if (!(params.ignore_transparent && a <= kAlphaEps)) {
                float sr, sg, sb;
                if (a > kAlphaEps) {
                    sr = clamp01(r / a); sg = clamp01(g / a); sb = clamp01(b / a);
                } else {
                    sr = r; sg = g; sb = b;
                }
                float pL = 0.0f, poa = 0.0f, pob = 0.0f;
                if (params.match_mode == MATCH_OKLAB) {
                    // Cel frames are mostly flat: consecutive pixels repeat the same
                    // straight color, so a last-value cache skips the pow() chain.
                    if (sr == cache_sr && sg == cache_sg && sb == cache_sb) {
                        pL = cache_L; poa = cache_oa; pob = cache_ob;
                    } else {
                        srgb_to_oklab(sr, sg, sb, pL, poa, pob);
                        cache_sr = sr; cache_sg = sg; cache_sb = sb;
                        cache_L = pL; cache_oa = poa; cache_ob = pob;
                    }
                }
                float best_d = 0.0f;
                bool have = false;
                for (int k = 0; k < kMaxKeyColors; ++k) {
                    if (!en[k]) continue;
                    float d;
                    if (params.match_mode == MATCH_RGB_MAX) {
                        d = std::max({std::fabs(sr - key_rgb[k][0]), std::fabs(sg - key_rgb[k][1]), std::fabs(sb - key_rgb[k][2])});
                    } else if (params.match_mode == MATCH_RGB_EUCLIDEAN) {
                        const float dr = sr - key_rgb[k][0], dg = sg - key_rgb[k][1], db = sb - key_rgb[k][2];
                        d = std::sqrt(dr * dr + dg * dg + db * db) * 0.5773502691896258f;
                    } else {
                        const float dL = pL - key_lab[k][0], da = poa - key_lab[k][1], db = pob - key_lab[k][2];
                        d = std::sqrt(dL * dL + da * da + db * db);
                    }
                    const float s = score_from_dist(d, tol, soft);
                    if (s > 0.0f && (!have || d < best_d)) {
                        have = true; best_d = d; bslot = static_cast<int16_t>(k); bs = s;
                    }
                }
            }
            best_score[idx] = bs;
            best_slot[idx] = bslot;
        }
    }

#pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
            float m0;
            if (params.selection_mode == SELECT_FILL) {
                m0 = best_score[idx];
            } else if (best_slot[idx] < 0) {
                m0 = 0.0f;
            } else if (params.selection_mode == SELECT_SEAM) {
                float nb = 0.0f;
                for (int dy = -1; dy <= 1; ++dy) {
                    const int ny = y + dy;
                    if (ny < 0 || ny >= H) continue;
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (dx == 0 && dy == 0) continue;
                        const int nx = x + dx;
                        if (nx < 0 || nx >= W) continue;
                        const size_t nidx = static_cast<size_t>(ny) * static_cast<size_t>(W) + static_cast<size_t>(nx);
                        if (best_slot[nidx] >= 0 && best_slot[nidx] != best_slot[idx])
                            nb = std::max(nb, best_score[nidx]);
                    }
                }
                m0 = std::min(best_score[idx], nb);
            } else {
                float nb = 0.0f;
                for (int dy = -1; dy <= 1; ++dy) {
                    const int ny = y + dy;
                    if (ny < 0 || ny >= H) continue;
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (dx == 0 && dy == 0) continue;
                        const int nx = x + dx;
                        if (nx < 0 || nx >= W) continue;
                        const size_t nidx = static_cast<size_t>(ny) * static_cast<size_t>(W) + static_cast<size_t>(nx);
                        nb = std::max(nb, 1.0f - best_score[nidx]);
                    }
                }
                m0 = std::min(best_score[idx], nb);
            }
            matteA[idx] = m0;
        }
    }

    float* cur = matteA;
    float* nxt = matteB;
    if (params.expand != 0) {
        const int R = std::min(std::abs(params.expand), 16);
        const bool is_max = params.expand > 0;
        sliding_extreme(cur, nxt, W, H, R, is_max, true);
        sliding_extreme(nxt, cur, W, H, R, is_max, false);
    }
    if (params.edge_soften > 0.0f && std::isfinite(params.edge_soften)) {
        const float sigma = params.edge_soften * 0.5f;
        int R = static_cast<int>(std::ceil(2.5f * sigma));
        R = std::min(40, std::max(1, R));
        ensure(w.kernel, static_cast<size_t>(2 * R + 1));
        float* kern = w.kernel.data();
        const float denom = 2.0f * sigma * sigma;
        for (int k = -R; k <= R; ++k) kern[k + R] = std::exp(-static_cast<float>(k * k) / denom);
        gaussian_blur_separable(cur, nxt, best_score, W, H, kern, R);
        std::copy(nxt, nxt + N, cur);
    }

#pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
            const float* pr = src_rgba + idx * 4u;
            float spv[4];
            spv[3] = sanitize_comp(pr[3]);
            spv[0] = sanitize_comp(pr[0]); spv[1] = sanitize_comp(pr[1]); spv[2] = sanitize_comp(pr[2]);
            if (spv[3] <= 0.0f) { spv[0] = spv[1] = spv[2] = 0.0f; }
            const float* sp = spv;
            const float src_a = sp[3];
            float m = cur[idx];
            if (params.invert_matte) {
                if (params.ignore_transparent && !params.include_alpha_in_invert && src_a <= kAlphaEps)
                    m = 0.0f;
                else
                    m = 1.0f - m;
            }
            const float gm = sample_mask_view(mask, idx, params.mask_channel, params.invert_input_mask);
            m = clamp01(m * gm);

            float* dp = dst_rgba + idx * 4u;
            if (params.output_mode == KEY_OUT_MATTE) {
                dp[0] = dp[1] = dp[2] = dp[3] = m;
            } else if (params.output_mode == KEY_OUT_OVERLAY) {
                const float t = 0.55f * m;
                const float it = 1.0f - t;
                dp[0] = sp[0] * it + 1.0f * t;
                dp[1] = sp[1] * it + 0.1f * t;
                dp[2] = sp[2] * it + 0.4f * t;
                dp[3] = std::max(sp[3], t);
            } else {
                if (params.invert_matte && params.include_alpha_in_invert && src_a <= kAlphaEps) {
                    dp[0] = dp[1] = dp[2] = 0.0f;
                    dp[3] = m;
                } else {
                    dp[0] = sp[0] * m; dp[1] = sp[1] * m; dp[2] = sp[2] * m; dp[3] = sp[3] * m;
                }
            }
        }
    }
}

} // namespace ac
