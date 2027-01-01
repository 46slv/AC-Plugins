#include "ac_colorkey_core.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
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
    std::vector<uint8_t> coherence;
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

// Bounded flood of weak selected pixels. Strong palette cores are already KEEP.
// A connected component is removed iff it has no strong core and <= max_area
// selected pixels. For large components stop as soon as max_area+1 is found;
// future chunks touching KEEP are accepted transitively. Every weak pixel is
// visited at most once, and the work queue never grows beyond 65 entries.
// Across selected colors; diagonal connections preserve 1px slanted strokes.
void remove_isolated_near_matches(uint8_t* state, float* score, int16_t* slot,
                                  int W, int H, int max_area) {
    constexpr uint8_t Weak=1, Keep=2, Queued=3, Drop=4;
    const size_t N = size_t(W)*size_t(H);
    // The fast prepass is a scheduling optimization, not a color/matte rule.
    // If there is no weak pixel at all, nothing needs flood discovery. Sample
    // at most ~1024 states to avoid parallel-prepass overhead on sparse cels.
    // A false-positive/negative density estimate changes only which exact
    // proof algorithm runs, never the result. Tiny images use the old flood.
    if(!std::memchr(state,Weak,N))return;
    size_t sampled=0,sampled_weak=0;
    if(N>=4096) {
        const size_t step=std::max<size_t>(1,N/1024);
        for(size_t i=step/2;i<N;i+=step){++sampled;sampled_weak+=state[i]==Weak;}
    }
    if(sampled && sampled_weak*8>=sampled) {
    // A single contiguous selected horizontal run is a subset of a single
    // 8-connected component. If it already has > max_area pixels or touches
    // a proven KEEP, the entire run belongs to a component that cannot be
    // removed. Establish these proofs independently for each row before the
    // general bounded flood. This avoids serial per-pixel flood/division on
    // long weak cel fills; all other components still use the exact old path.
    // memchr jumps over rows/spans of background or exact KEEP and keeps sparse
    // material cheap. Never bridge unselected gaps or modify score/slot here.
    int unresolved = 0;
#pragma omp parallel for schedule(static) reduction(|:unresolved)
    for(int y=0;y<H;++y) {
        uint8_t* row=state+size_t(y)*size_t(W);
        int cursor=0;
        while(cursor<W) {
            auto* begin=static_cast<uint8_t*>(std::memchr(row+cursor,Weak,size_t(W-cursor)));
            if(!begin)break;
            const int lo=int(begin-row);
            // At classification completion states are 0, Weak or Keep only.
            // Therefore the next zero is precisely the end of this selected
            // span; memchr may use the platform vectorized byte search.
            const auto* end=static_cast<const uint8_t*>(std::memchr(begin,0,size_t(W-lo)));
            const int hi=end?int(end-row):W;
            const bool keep=(hi-lo>max_area)||(lo>0&&row[lo-1]==Keep)||
                            (std::memchr(begin,Keep,size_t(hi-lo))!=nullptr);
            if(keep) std::fill(row+lo,row+hi,Keep);
            else unresolved=1;
            cursor=hi;
        }
    }
    if(!unresolved)return;
    }
    std::array<size_t,65> q{};
    for(size_t i=0;i<N;++i) {
        if(state[i]!=Weak) continue;
        size_t head=0, tail=1; q[0]=i; state[i]=Queued;
        bool keep=false;
        while(head<tail&&!keep) {
            const size_t j=q[head++]; const int x=int(j%size_t(W)),y=int(j/size_t(W));
            for(int dy=-1;dy<=1&&!keep;++dy) {
                const int yy=y+dy; if(yy<0||yy>=H) continue;
                for(int dx=-1;dx<=1;++dx) {
                    if(!dx&&!dy) continue;
                    const int xx=x+dx; if(xx<0||xx>=W) continue;
                    const size_t k=size_t(yy)*size_t(W)+size_t(xx);
                    if(state[k]==Keep) {keep=true;break;}
                    if(state[k]!=Weak) continue;
                    state[k]=Queued;q[tail++]=k;
                    if(tail>size_t(max_area)) {keep=true;break;}
                }
            }
        }
        for(size_t k=0;k<tail;++k) {
            const size_t j=q[k];state[j]=keep?Keep:Drop;
            if(!keep) {score[j]=0.f;slot[j]=-1;}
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
    const int isolation_limit=std::clamp(params.isolated_max_area,0,64);
    const float core_tol=std::min(tol,std::max(0.f,finite_or(params.isolated_core_tolerance)));
    uint8_t* coherence=nullptr;
    if(isolation_limit>0) {ensure(w.coherence,N);coherence=w.coherence.data();}

    float key_rgb[kMaxKeyColors][3];
    float key_lab[kMaxKeyColors][3];
    int active[kMaxKeyColors], active_count=0;
    for (int k = 0; k < kMaxKeyColors; ++k) {
        if(params.enabled[k])active[active_count++]=k;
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
            // Cel fills commonly contain long runs of exactly identical RGBA.
            // Pixel color classification is independent of position until the
            // later connectivity/refine pass. Equal bytes therefore imply the
            // same sanitized color, alpha, palette slot and strong-core tag.
            if(x>0&&std::memcmp(p,p-4,4*sizeof(float))==0) {
                best_score[idx]=best_score[idx-1];
                best_slot[idx]=best_slot[idx-1];
                if(coherence)coherence[idx]=coherence[idx-1];
                continue;
            }
            const float a = sanitize_comp(p[3]);
            float r = sanitize_comp(p[0]);
            float g = sanitize_comp(p[1]);
            float b = sanitize_comp(p[2]);
            if (a <= 0.0f) { r = g = b = 0.0f; }

            float bs = 0.0f;
            int16_t bslot = -1;
            bool strong_core = false;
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
                for(int j=0;j<active_count;++j) {
                    const int k=active[j];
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
                strong_core = have && best_d <= core_tol;
            }
            best_score[idx] = bs;
            best_slot[idx] = bslot;
            if(coherence) coherence[idx]=bslot<0?0:(params.preserve_exact_small&&strong_core?2:1);
        }
    }
    // Clean raw selection before deriving Seam/Edge or explicit grow/soften.
    // External mask and invert retain their existing final composition semantics.
    if(coherence) remove_isolated_near_matches(coherence,best_score,best_slot,W,H,isolation_limit);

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
            // In the ordinary keyed-RGBA, noninverted/no-extra-mask case,
            // an exactly zero matte is transparent zero regardless of source
            // RGB/alpha. sanitize_comp clamps signed zero to positive zero.
            // Avoid reading/sanitizing non-selected pixels. Keep legacy paths
            // for overlay/matte/inversion or a connected external mask.
            if(params.output_mode==KEY_OUT_RGBA&&!params.invert_matte&&!mask.data&&cur[idx]==0.f) {
                float* zero=dst_rgba+idx*4u;
                zero[0]=zero[1]=zero[2]=zero[3]=0.f;
                continue;
            }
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
