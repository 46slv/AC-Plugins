#include "animecomp/blur_morph.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

namespace animecomp {
namespace {

float finite_or(float v, float fallback = 0.0f) { return std::isfinite(v) ? v : fallback; }

void parallel_ranges(int n, size_t total, const std::function<void(int, int)>& fn) {
    unsigned hw = std::thread::hardware_concurrency();
    int nthreads = 1;
    if (total >= size_t(262144) && n > 1) {
        nthreads = int(hw ? std::min(hw, 16u) : 4u);
        nthreads = std::min(nthreads, n);
    }
    if (nthreads <= 1) { fn(0, n); return; }
    std::vector<std::thread> pool;
    pool.reserve(size_t(nthreads - 1));
    int chunk = (n + nthreads - 1) / nthreads;
    for (int t = 1; t < nthreads; ++t) {
        int y0 = t * chunk, y1 = std::min(n, y0 + chunk);
        if (y0 < y1) pool.emplace_back([&, y0, y1] { fn(y0, y1); });
    }
    fn(0, std::min(n, chunk));
    for (auto& th : pool) th.join();
}

// Sanitized premultiplied copy of fg (handles aliasing via copy).
ImageRGBA sanitized_premul_copy(const ImageRGBA& fg) {
    ImageRGBA out(fg.width, fg.height, AlphaMode::Premultiplied);
    if (fg.empty()) return out;
    size_t n = fg.pixel_count();
    for (size_t i = 0; i < n; ++i) {
        size_t o = i * 4u;
        RGBA p{fg.data[o], fg.data[o + 1], fg.data[o + 2], fg.data[o + 3]};
        RGBA pm = to_premultiplied(p, fg.alpha_mode);
        pm.r = std::max(0.0f, finite_or(pm.r));
        pm.g = std::max(0.0f, finite_or(pm.g));
        pm.b = std::max(0.0f, finite_or(pm.b));
        if (pm.a <= 0.0f) pm = {0.0f, 0.0f, 0.0f, 0.0f};
        out.data[o] = pm.r; out.data[o + 1] = pm.g; out.data[o + 2] = pm.b; out.data[o + 3] = pm.a;
    }
    return out;
}

// Bilateral iteration (edge_preserve > 0).
void cel_blur_bilateral_iter(const ImageRGBA& cur, ImageRGBA& next, float radius, float edge_preserve, bool protect) {
    const int w = cur.width, h = cur.height;
    const size_t n = cur.pixel_count();
    const float sigma = std::max(0.5f, radius * 0.5f);
    const float sigma_c = std::max(0.02f, (1.0f - clamp01(edge_preserve)) * 0.5f);
    const int kr = int(std::ceil(3.0f * sigma));
    const float inv2sc2 = 1.0f / (2.0f * sigma_c * sigma_c);
    const float inv2s2 = 1.0f / (2.0f * sigma * sigma);
    const bool par = n >= 65536;

    // 1D spatial weights ws[t] = exp(-t^2 * inv2s2), t = -kr..kr, so the
    // 2D spatial weight is ws_y * ws_x instead of a per-tap exp().
    thread_local std::vector<float> ws_scratch;
    ws_scratch.resize(size_t(2 * kr + 1));
    float* ws = ws_scratch.data();
    for (int t = -kr; t <= kr; ++t) ws[t + kr] = std::exp(-float(t * t) * inv2s2);

    // Straight RGB + alpha, reusable thread_local scratch (heap-held so
    // OpenMP workers share the same buffer).
    thread_local std::vector<float>* straight_hp = new std::vector<float>();
    std::vector<float>& straight = *straight_hp;
    straight.assign(n * 4u, 0.0f);
    const float* cur_data = cur.data.data();
    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t o = (size_t(y) * size_t(w) + size_t(x)) * 4u;
            float a = clamp01(cur_data[o + 3]);
            straight[o + 3] = a;
            if (a > 1e-7f) {
                float inv = 1.0f / a;
                straight[o] = std::max(0.0f, finite_or(cur_data[o])) * inv;
                straight[o + 1] = std::max(0.0f, finite_or(cur_data[o + 1])) * inv;
                straight[o + 2] = std::max(0.0f, finite_or(cur_data[o + 2])) * inv;
            }
        }
    }
    float* next_data = next.data.data();
    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t ci = (size_t(y) * size_t(w) + size_t(x)) * 4u;
            float cr = straight[ci], cg = straight[ci + 1], cb = straight[ci + 2];
            double wsum = 0.0, ar = 0.0, ag = 0.0, ab = 0.0;
            for (int dy = -kr; dy <= kr; ++dy) {
                int ny = std::clamp(y + dy, 0, h - 1);
                const float wsy = ws[dy + kr];
                for (int dx = -kr; dx <= kr; ++dx) {
                    int nx = std::clamp(x + dx, 0, w - 1);
                    const size_t ni = (size_t(ny) * size_t(w) + size_t(nx)) * 4u;
                    float dr = straight[ni] - cr, dg = straight[ni + 1] - cg, db = straight[ni + 2] - cb;
                    float dist2 = dr * dr + dg * dg + db * db;
                    float wc = std::exp(-dist2 * inv2sc2);
                    float ws2 = wsy * ws[dx + kr];
                    float wa = protect ? straight[ni + 3] : 1.0f;
                    double weight = double(wc) * double(ws2) * double(wa);
                    wsum += weight;
                    ar += weight * straight[ni];
                    ag += weight * straight[ni + 1];
                    ab += weight * straight[ni + 2];
                }
            }
            float orig_a = straight[ci + 3];
            float sr = 0.0f, sg = 0.0f, sb = 0.0f;
            if (wsum > 0.0) {
                sr = float(ar / wsum); sg = float(ag / wsum); sb = float(ab / wsum);
            }
            next_data[ci] = sr * orig_a;
            next_data[ci + 1] = sg * orig_a;
            next_data[ci + 2] = sb * orig_a;
            next_data[ci + 3] = orig_a;
        }
    }
}

// Monotone-deque sliding extreme (max/min) over one line, replicated border.
// Replicated duplicates do not affect an extremum, so the clipped window suffices.
template <typename Getter, typename Out>
void sliding_extreme_line(Getter&& get, int len, int radius, bool is_max, Out&& out_at, std::vector<int>& dq) {
    dq.assign(size_t(std::max(1, len)), 0);
    int head = 0, tail = 0; // dq[head, tail) valid
    int added = -1;
    for (int x = 0; x < len; ++x) {
        int hi = std::min(len - 1, x + radius);
        while (added < hi) {
            ++added;
            float v = get(added);
            while (tail > head) {
                float bv = get(dq[size_t(tail - 1)]);
                if (is_max ? (bv <= v) : (bv >= v)) --tail; else break;
            }
            dq[size_t(tail++)] = added;
        }
        int lo = std::max(0, x - radius);
        while (head < tail && dq[size_t(head)] < lo) ++head;
        out_at(x) = get(dq[size_t(head)]);
    }
}

void sliding_extreme_1ch(const float* src, float* dst, float* tmp, int w, int h, int radius, bool is_max, bool par) {
    if (radius <= 0) { std::memcpy(dst, src, size_t(w) * size_t(h) * sizeof(float)); return; }
    // Horizontal pass (parallel over rows; dq is per-thread local).
    #pragma omp parallel if(par)
    {
        std::vector<int> dq;
        #pragma omp for schedule(static)
        for (int y = 0; y < h; ++y) {
            const float* srow = src + size_t(y) * size_t(w);
            float* drow = tmp + size_t(y) * size_t(w);
            sliding_extreme_line([&](int i) { return srow[i]; }, w, radius, is_max,
                                 [&](int x) -> float& { return drow[x]; }, dq);
        }
    }
    // Vertical pass (parallel over columns).
    #pragma omp parallel if(par)
    {
        std::vector<int> dq;
        #pragma omp for schedule(static)
        for (int x = 0; x < w; ++x) {
            sliding_extreme_line([&](int i) { return tmp[size_t(i) * size_t(w) + size_t(x)]; }, h, radius, is_max,
                                 [&](int y) -> float& { return dst[size_t(y) * size_t(w) + size_t(x)]; }, dq);
        }
    }
}

} // namespace

void render_cel_blur(const ImageRGBA& fg, ImageRGBA& dst, const CelBlurParams& params) {
    if (params.contact_mode != 2) {
        render_cel_blur_contact(fg, dst, params);
        return;
    }
    const int w = fg.width, h = fg.height;
    dst.width = w; dst.height = h;
    dst.alpha_mode = AlphaMode::Premultiplied;
    const size_t n = (w > 0 && h > 0) ? size_t(w) * size_t(h) : 0;
    if (w <= 0 || h <= 0 || fg.data.size() < n * 4u) {
        dst.data.assign(n * 4u, 0.0f);
        return;
    }
    const bool par = n >= 65536;

    // Reusable thread_local workspaces (cur built before dst is resized,
    // so &dst == &fg is safe; data vectors swap between iterations).
    thread_local ImageRGBA cur_tl;
    thread_local ImageRGBA next_tl;
    cur_tl.width = w; cur_tl.height = h;
    cur_tl.alpha_mode = AlphaMode::Premultiplied;
    cur_tl.data.resize(n * 4u);
    next_tl.width = w; next_tl.height = h;
    next_tl.alpha_mode = AlphaMode::Premultiplied;
    next_tl.data.resize(n * 4u);
    const float* sdata = fg.data.data();
    const bool src_premul = (fg.alpha_mode == AlphaMode::Premultiplied);
    float* cur_data = cur_tl.data.data();
    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = size_t(y) * size_t(w) + size_t(x);
            const size_t o = i * 4u;
            float pa = clamp01(sdata[o + 3]);
            float* cp = cur_data + o;
            if (pa <= 0.0f) {
                cp[0] = cp[1] = cp[2] = cp[3] = 0.0f;
            } else if (src_premul) {
                cp[0] = std::max(0.0f, finite_or(sdata[o]));
                cp[1] = std::max(0.0f, finite_or(sdata[o + 1]));
                cp[2] = std::max(0.0f, finite_or(sdata[o + 2]));
                cp[3] = pa;
            } else {
                cp[0] = std::max(0.0f, finite_or(finite_or(sdata[o]) * pa));
                cp[1] = std::max(0.0f, finite_or(finite_or(sdata[o + 1]) * pa));
                cp[2] = std::max(0.0f, finite_or(finite_or(sdata[o + 2]) * pa));
                cp[3] = pa;
            }
        }
    }

    dst.data.resize(n * 4u);
    float* ddata = dst.data.data();

    const float radius = finite_or(params.radius, 0.0f);
    if (radius <= 0.0f) {
        std::memcpy(ddata, cur_data, n * 4u * sizeof(float));
        return;
    }
    const int iterations = std::clamp(params.iterations, 1, 4);
    const float edge = finite_or(params.edge_preserve, 0.0f);
    const float sigma = std::max(0.5f, radius * 0.5f);

    thread_local std::vector<float>* blurred_hp = new std::vector<float>();
    std::vector<float>& blurred = *blurred_hp;
    blurred.resize(n * 4u);

    for (int it = 0; it < iterations; ++it) {
        if (edge > 0.0f) {
            cel_blur_bilateral_iter(cur_tl, next_tl, radius, edge, params.protect_alpha_boundary);
        } else if (params.protect_alpha_boundary) {
            gaussian_blur_rgba(cur_data, blurred.data(), w, h, sigma);
            float* next_data = next_tl.data.data();
            #pragma omp parallel for schedule(static) if(par)
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    const size_t o = (size_t(y) * size_t(w) + size_t(x)) * 4u;
                    float orig_a = clamp01(cur_data[o + 3]);
                    float ba = blurred[o + 3];
                    float denom = (ba > 1e-6f && std::isfinite(ba)) ? ba : 1.0f;
                    float sr = std::max(0.0f, finite_or(blurred[o])) / denom;
                    float sg = std::max(0.0f, finite_or(blurred[o + 1])) / denom;
                    float sb = std::max(0.0f, finite_or(blurred[o + 2])) / denom;
                    next_data[o] = sr * orig_a;
                    next_data[o + 1] = sg * orig_a;
                    next_data[o + 2] = sb * orig_a;
                    next_data[o + 3] = orig_a;
                }
            }
        } else {
            gaussian_blur_rgba(cur_data, next_tl.data.data(), w, h, sigma);
        }
        cur_tl.data.swap(next_tl.data);
        cur_data = cur_tl.data.data();
    }
    // Outputs are sanitized premul by construction (sanitized input through
    // convex blur/bilateral averages and alpha renormalization).
    std::memcpy(ddata, cur_data, n * 4u * sizeof(float));
}

void render_max_blur(const ImageRGBA& fg, ImageRGBA& dst, const MaxBlurParams& params) {
    const int w = fg.width, h = fg.height;
    dst.width = w; dst.height = h;
    dst.alpha_mode = AlphaMode::Premultiplied;
    const size_t n = (w > 0 && h > 0) ? size_t(w) * size_t(h) : 0;
    if (w <= 0 || h <= 0 || fg.data.size() < n * 4u) {
        dst.data.assign(n * 4u, 0.0f);
        return;
    }
    const bool par = n >= 65536;

    // Sanitized premul copy into reusable thread_local scratch (built
    // before dst is resized, so &dst == &fg is safe).
    thread_local ImageRGBA cur_tl;
    thread_local std::vector<float>* orig_hp = new std::vector<float>();
    thread_local std::vector<float>* buf_hp = new std::vector<float>();
    thread_local std::vector<float>* tmp_hp = new std::vector<float>();
    thread_local std::vector<float>* se_hp = new std::vector<float>();
    std::vector<float>& orig = *orig_hp;
    std::vector<float>& buf = *buf_hp;
    std::vector<float>& tmp = *tmp_hp;
    std::vector<float>& se_tmp = *se_hp;
    cur_tl.width = w; cur_tl.height = h;
    cur_tl.alpha_mode = AlphaMode::Premultiplied;
    cur_tl.data.resize(n * 4u);
    orig.resize(n * 4u);
    buf.resize(n);
    tmp.resize(n);
    se_tmp.resize(n);
    const float* sdata = fg.data.data();
    const bool src_premul = (fg.alpha_mode == AlphaMode::Premultiplied);
    float* cur_data = cur_tl.data.data();
    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = size_t(y) * size_t(w) + size_t(x);
            const size_t o = i * 4u;
            float pa = clamp01(sdata[o + 3]);
            float* cp = cur_data + o;
            if (pa <= 0.0f) {
                cp[0] = cp[1] = cp[2] = cp[3] = 0.0f;
            } else if (src_premul) {
                cp[0] = std::max(0.0f, finite_or(sdata[o]));
                cp[1] = std::max(0.0f, finite_or(sdata[o + 1]));
                cp[2] = std::max(0.0f, finite_or(sdata[o + 2]));
                cp[3] = pa;
            } else {
                cp[0] = std::max(0.0f, finite_or(finite_or(sdata[o]) * pa));
                cp[1] = std::max(0.0f, finite_or(finite_or(sdata[o + 1]) * pa));
                cp[2] = std::max(0.0f, finite_or(finite_or(sdata[o + 2]) * pa));
                cp[3] = pa;
            }
        }
    }
    std::memcpy(orig.data(), cur_data, n * 4u * sizeof(float));

    dst.data.resize(n * 4u);
    float* ddata = dst.data.data();

    const int mode = std::clamp(params.mode, 0, 2);
    const int radius = std::clamp(params.radius, 0, 100);
    const float softness = std::max(0.0f, finite_or(params.softness, 0.0f));
    const int channels = std::clamp(params.channels, 0, 2);

    if (radius <= 0 && (mode != 2 || softness <= 0.0f)) {
        std::memcpy(ddata, cur_data, n * 4u * sizeof(float));
        return;
    }

    const bool is_max = (mode != 1); // 0 Max, 2 MaxBlur -> dilate; 1 Min -> erode
    bool active[4] = {true, true, true, true};
    if (channels == 1) active[3] = false;
    if (channels == 2) active[0] = active[1] = active[2] = false;

    float* buf_p = buf.data();
    float* tmp_p = tmp.data();
    for (int c = 0; c < 4; ++c) {
        if (!active[c]) continue;
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            const float* crow = cur_data + size_t(y) * size_t(w) * 4u + size_t(c);
            float* brow = buf_p + size_t(y) * size_t(w);
            for (int x = 0; x < w; ++x) brow[x] = crow[size_t(x) * 4u];
        }
        float* src_p = buf_p;
        float* dst_p = tmp_p;
        if (radius > 0) {
            sliding_extreme_1ch(src_p, dst_p, se_tmp.data(), w, h, radius, is_max, par);
            float* swp = src_p; src_p = dst_p; dst_p = swp;
        }
        if (mode == 2 && softness > 0.0f) {
            float sigma = std::max(0.5f, softness * 0.5f);
            gaussian_blur_1ch(src_p, dst_p, w, h, sigma);
            float* swp = src_p; src_p = dst_p; dst_p = swp;
        }
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            float* crow = cur_data + size_t(y) * size_t(w) * 4u + size_t(c);
            const float* brow = src_p + size_t(y) * size_t(w);
            for (int x = 0; x < w; ++x) crow[size_t(x) * 4u] = brow[x];
        }
    }

    if (channels == 2) {
        // Alpha-only: remultiply original straight RGB by the new alpha.
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t o = (size_t(y) * size_t(w) + size_t(x)) * 4u;
                float orig_a = clamp01(orig[o + 3]);
                float new_a = clamp01(cur_data[o + 3]);
                float* cp = cur_data + o;
                if (orig_a <= 1e-7f || new_a <= 0.0f) {
                    cp[0] = cp[1] = cp[2] = 0.0f;
                } else {
                    float inv = 1.0f / orig_a;
                    cp[0] = std::max(0.0f, finite_or(orig[o])) * inv * new_a;
                    cp[1] = std::max(0.0f, finite_or(orig[o + 1])) * inv * new_a;
                    cp[2] = std::max(0.0f, finite_or(orig[o + 2])) * inv * new_a;
                }
                cp[3] = new_a;
            }
        }
    } else if (channels == 1) {
        // RGB-only: keep original alpha.
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            float* crow = cur_data + size_t(y) * size_t(w) * 4u + 3u;
            const float* orow = orig.data() + size_t(y) * size_t(w) * 4u + 3u;
            for (int x = 0; x < w; ++x) crow[size_t(x) * 4u] = orow[size_t(x) * 4u];
        }
    }

    // Final copy with inline sanitize (alpha clamp, non-negative finite
    // RGB, fringe zeroing) - identical to the trailing sanitize pass.
    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t o = (size_t(y) * size_t(w) + size_t(x)) * 4u;
            float oa = clamp01(cur_data[o + 3]);
            float* dp = ddata + o;
            if (oa <= 0.0f) {
                dp[0] = dp[1] = dp[2] = dp[3] = 0.0f;
            } else {
                dp[0] = std::max(0.0f, finite_or(cur_data[o]));
                dp[1] = std::max(0.0f, finite_or(cur_data[o + 1]));
                dp[2] = std::max(0.0f, finite_or(cur_data[o + 2]));
                dp[3] = oa;
            }
        }
    }
}


} // namespace animecomp
