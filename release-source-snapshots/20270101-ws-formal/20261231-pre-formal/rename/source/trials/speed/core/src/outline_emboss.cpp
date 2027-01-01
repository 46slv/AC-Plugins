#include "animecomp/outline_emboss.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace animecomp {
namespace {

float finite_or(float v, float fallback = 0.0f) { return std::isfinite(v) ? v : fallback; }

// Sanitized premultiplied copy of fg (handles aliasing via copy by caller pattern).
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

// Bilinear sample of a single-channel buffer with replicated border.
float sample_replicated(const float* src, int w, int h, float x, float y) {
    x = std::clamp(x, 0.0f, float(w - 1));
    y = std::clamp(y, 0.0f, float(h - 1));
    int x0 = int(std::floor(x)), y0 = int(std::floor(y));
    int x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
    float fx = x - float(x0), fy = y - float(y0);
    auto at = [&](int xx, int yy) { return src[size_t(yy) * size_t(w) + size_t(xx)]; };
    float top = at(x0, y0) * (1.0f - fx) + at(x1, y0) * fx;
    float bot = at(x0, y1) * (1.0f - fx) + at(x1, y1) * fx;
    return top * (1.0f - fy) + bot * fy;
}

// Monotone-deque sliding extreme (max/min) over one line, replicated border
// (replicated duplicates do not affect an extremum, so clipped window suffices).
template <typename Getter, typename Out>
void sliding_extreme_line(Getter&& get, int len, int radius, bool is_max, Out&& out_at, std::vector<int>& dq) {
    dq.assign(size_t(std::max(1, len)), 0);
    int head = 0, tail = 0;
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

void render_outline(const ImageRGBA& fg, ImageRGBA& dst, const OutlineParams& params) {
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
    cur_tl.width = w; cur_tl.height = h;
    cur_tl.alpha_mode = AlphaMode::Premultiplied;
    cur_tl.data.resize(n * 4u);
    const float* sdata = fg.data.data();
    const bool src_premul = (fg.alpha_mode == AlphaMode::Premultiplied);
    float* cur_data = cur_tl.data.data();

    thread_local std::vector<float>* a_hp = new std::vector<float>();
    thread_local std::vector<float>* dil_hp = new std::vector<float>();
    thread_local std::vector<float>* ero_hp = new std::vector<float>();
    thread_local std::vector<float>* edge_hp = new std::vector<float>();
    thread_local std::vector<float>* blur_hp = new std::vector<float>();
    thread_local std::vector<float>* tmp_hp = new std::vector<float>();
    std::vector<float>& a = *a_hp;
    std::vector<float>& dilated = *dil_hp;
    std::vector<float>& eroded = *ero_hp;
    std::vector<float>& edge = *edge_hp;
    std::vector<float>& blurred = *blur_hp;
    std::vector<float>& se_tmp = *tmp_hp;
    a.resize(n);
    dilated.resize(n);
    eroded.resize(n);
    edge.resize(n);
    blurred.resize(n);
    se_tmp.resize(n);

    // Sanitized premul copy + alpha extraction in one parallel pass.
    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = size_t(y) * size_t(w) + size_t(x);
            const size_t o = i * 4u;
            float pa = clamp01(sdata[o + 3]);
            a[i] = pa;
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

    const float opacity = finite_or(params.opacity, 0.0f);
    if (params.thickness <= 0 || opacity <= 0.0f) {
        if (params.outline_only) {
            std::fill(dst.data.begin(), dst.data.end(), 0.0f);
        } else {
            std::memcpy(ddata, cur_data, n * 4u * sizeof(float));
        }
        return;
    }

    const int r = std::clamp(params.thickness, 1, 64);
    const int position = std::clamp(params.position, 0, 2);
    const float softness = finite_or(params.softness, 0.0f);

    // Only the extremes the position actually needs are computed.
    if (position != 1) sliding_extreme_1ch(a.data(), dilated.data(), se_tmp.data(), w, h, r, true, par);
    if (position != 0) sliding_extreme_1ch(a.data(), eroded.data(), se_tmp.data(), w, h, r, false, par);

    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = size_t(y) * size_t(w) + size_t(x);
            float e = 0.0f;
            if (position == 0) e = dilated[i] - a[i];
            else if (position == 1) e = a[i] - eroded[i];
            else e = dilated[i] - eroded[i];
            edge[i] = clamp01(e);
        }
    }

    const bool do_soft = softness > 0.0f;
    if (do_soft) {
        float sigma = std::max(0.5f, softness * 0.5f);
        gaussian_blur_1ch(edge.data(), blurred.data(), w, h, sigma);
    }

    const float cr = sanitize_nonneg(finite_or(params.color_r, 0.0f));
    const float cg = sanitize_nonneg(finite_or(params.color_g, 0.0f));
    const float cb = sanitize_nonneg(finite_or(params.color_b, 0.0f));
    const float op01 = clamp01(opacity);

    // Softness masking fused into compose (clamp + inner-position alpha).
    auto mask_at = [&](size_t i) -> float {
        float ev = do_soft ? blurred[i] : edge[i];
        if (do_soft) {
            ev = clamp01(ev);
            if (position == 1) ev *= a[i];
        }
        return clamp01(ev * op01);
    };

    // Outputs are sanitized premul by construction (non-negative finite
    // colours over the sanitized base, clamp01 alpha, fringe-safe), so
    // the trailing sanitize pass is omitted.
    if (params.outline_only) {
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t i = size_t(y) * size_t(w) + size_t(x);
                float* dp = ddata + i * 4u;
                float m = mask_at(i);
                dp[0] = cr * m;
                dp[1] = cg * m;
                dp[2] = cb * m;
                dp[3] = m;
            }
        }
        return;
    }
    if (position == 0) {
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t i = size_t(y) * size_t(w) + size_t(x);
                const size_t o = i * 4u;
                float* dp = ddata + o;
                float ai = a[i];
                float t = mask_at(i) * (1.0f - ai);
                dp[0] = std::max(0.0f, finite_or(cur_data[o]     + cr * t));
                dp[1] = std::max(0.0f, finite_or(cur_data[o + 1] + cg * t));
                dp[2] = std::max(0.0f, finite_or(cur_data[o + 2] + cb * t));
                dp[3] = clamp01(ai + t);
            }
        }
        return;
    }
    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = size_t(y) * size_t(w) + size_t(x);
            const size_t o = i * 4u;
            float* dp = ddata + o;
            float ai = a[i];
            float m = mask_at(i);
            float inv = 1.0f - m;
            dp[0] = std::max(0.0f, finite_or(cr * m + cur_data[o]     * inv));
            dp[1] = std::max(0.0f, finite_or(cg * m + cur_data[o + 1] * inv));
            dp[2] = std::max(0.0f, finite_or(cb * m + cur_data[o + 2] * inv));
            dp[3] = clamp01(m + ai * inv);
        }
    }
}

void render_cell_emboss(const ImageRGBA& fg, ImageRGBA& dst, const CellEmbossParams& params) {
    const int w = fg.width, h = fg.height;
    dst.width = w; dst.height = h;
    dst.alpha_mode = AlphaMode::Premultiplied;
    const size_t n = (w > 0 && h > 0) ? size_t(w) * size_t(h) : 0;
    if (w <= 0 || h <= 0 || fg.data.size() < n * 4u) {
        dst.data.assign(n * 4u, 0.0f);
        return;
    }
    dst.data.resize(n * 4u);
    const bool par = n >= 65536;
    float* ddata = dst.data.data();

    const float distance = finite_or(params.distance, 0.0f);
    const float strength = finite_or(params.strength, 0.0f);

    // Reusable scratch: sanitized premul cur (alias-safe: built from fg
    // before dst is written) plus planar alpha/mask buffers, heap-held
    // behind calling-thread thread_local pointers so OpenMP workers
    // share the same buffers.
    thread_local ImageRGBA cur_tl;
    thread_local std::vector<float>* a_hp = new std::vector<float>();
    thread_local std::vector<float>* hi_hp = new std::vector<float>();
    thread_local std::vector<float>* sh_hp = new std::vector<float>();
    thread_local std::vector<float>* bhi_hp = new std::vector<float>();
    thread_local std::vector<float>* bsh_hp = new std::vector<float>();
    std::vector<float>& a = *a_hp;
    std::vector<float>& hi = *hi_hp;
    std::vector<float>& sh = *sh_hp;
    std::vector<float>& bhi = *bhi_hp;
    std::vector<float>& bsh = *bsh_hp;
    cur_tl.width = w; cur_tl.height = h;
    cur_tl.alpha_mode = AlphaMode::Premultiplied;
    cur_tl.data.resize(n * 4u);
    a.resize(n);
    const float* sdata = fg.data.data();
    const bool src_premul = (fg.alpha_mode == AlphaMode::Premultiplied);
    float* cur_data = cur_tl.data.data();

    // Sanitized premul copy + alpha extraction in one parallel pass.
    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = size_t(y) * size_t(w) + size_t(x);
            const size_t o = i * 4u;
            float pa = clamp01(sdata[o + 3]);
            a[i] = pa;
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

    if (distance <= 0.0f || strength <= 0.0f) {
        std::memcpy(ddata, cur_data, n * 4u * sizeof(float));
        return;
    }

    const float softness = finite_or(params.softness, 0.0f);
    const float angle_deg = finite_or(params.angle_deg, 0.0f);
    const double rad = double(angle_deg) * 3.14159265358979323846 / 180.0;
    const float dx = float(std::cos(rad)) * distance;
    const float dy = float(std::sin(rad)) * distance;

    const float hr = sanitize_nonneg(finite_or(params.hi_r, 0.0f));
    const float hg = sanitize_nonneg(finite_or(params.hi_g, 0.0f));
    const float hb = sanitize_nonneg(finite_or(params.hi_b, 0.0f));
    const float sr = sanitize_nonneg(finite_or(params.sh_r, 0.0f));
    const float sg = sanitize_nonneg(finite_or(params.sh_g, 0.0f));
    const float sb = sanitize_nonneg(finite_or(params.sh_b, 0.0f));
    const float st01 = clamp01(strength);

    if (softness <= 0.0f) {
        // Fused: directional sample + Screen + Multiply, no mask buffers.
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t i = size_t(y) * size_t(w) + size_t(x);
                const size_t o = i * 4u;
                float a_lit = sample_replicated(a.data(), w, h, float(x) - dx, float(y) - dy);
                float a_shd = sample_replicated(a.data(), w, h, float(x) + dx, float(y) + dy);
                float hi_v = clamp01(a[i] * (1.0f - a_lit));
                float sh_v = clamp01(a[i] * (1.0f - a_shd));
                RGBA base{cur_data[o], cur_data[o + 1], cur_data[o + 2], cur_data[o + 3]};
                RGBA out = blend_over_premul(base, hr, hg, hb, hi_v, st01, BlendMode::Screen, true);
                out = blend_over_premul(out, sr, sg, sb, sh_v, st01, BlendMode::Multiply, true);
                float* dp = ddata + o;
                dp[0] = out.r; dp[1] = out.g; dp[2] = out.b; dp[3] = out.a;
            }
        }
        return;
    }

    hi.resize(n);
    sh.resize(n);
    bhi.resize(n);
    bsh.resize(n);
    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = size_t(y) * size_t(w) + size_t(x);
            float a_lit = sample_replicated(a.data(), w, h, float(x) - dx, float(y) - dy);
            float a_shd = sample_replicated(a.data(), w, h, float(x) + dx, float(y) + dy);
            hi[i] = clamp01(a[i] * (1.0f - a_lit));
            sh[i] = clamp01(a[i] * (1.0f - a_shd));
        }
    }

    gaussian_blur_1ch(hi.data(), bhi.data(), w, h, softness);
    gaussian_blur_1ch(sh.data(), bsh.data(), w, h, softness);
    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = size_t(y) * size_t(w) + size_t(x);
            hi[i] = clamp01(bhi[i]) * a[i];
            sh[i] = clamp01(bsh[i]) * a[i];
        }
    }

    // Compose is sanitized by construction (blend_over_premul output), so
    // the trailing sanitize pass is omitted.
    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = size_t(y) * size_t(w) + size_t(x);
            const size_t o = i * 4u;
            RGBA base{cur_data[o], cur_data[o + 1], cur_data[o + 2], cur_data[o + 3]};
            RGBA out = blend_over_premul(base, hr, hg, hb, hi[i], st01, BlendMode::Screen, true);
            out = blend_over_premul(out, sr, sg, sb, sh[i], st01, BlendMode::Multiply, true);
            float* dp = ddata + o;
            dp[0] = out.r; dp[1] = out.g; dp[2] = out.b; dp[3] = out.a;
        }
    }
}

} // namespace animecomp
