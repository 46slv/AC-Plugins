#include "animecomp/rim_fill.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace animecomp {
namespace {

float finite_or(float v, float fallback = 0.0f) { return std::isfinite(v) ? v : fallback; }

// Bilinear sample of a single-channel buffer with replicated border:
// coordinates are clamped to [0, w-1] / [0, h-1] before interpolation, so a
// fully opaque image yields shifted_a == 1.0 everywhere (no false rim).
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

RGBA sanitized_premul_base(const ImageRGBA& img, size_t i) {
    size_t o = i * 4u;
    RGBA p{img.data[o], img.data[o + 1], img.data[o + 2], img.data[o + 3]};
    RGBA pm = to_premultiplied(p, img.alpha_mode);
    pm.r = std::max(0.0f, finite_or(pm.r));
    pm.g = std::max(0.0f, finite_or(pm.g));
    pm.b = std::max(0.0f, finite_or(pm.b));
    if (pm.a <= 0.0f) return {0.0f, 0.0f, 0.0f, 0.0f};
    return pm;
}

} // namespace

void render_rim_fill(const ImageRGBA& fg, ImageRGBA& dst, const RimFillParams& params) {
    const int w = fg.width, h = fg.height;
    dst.width = w; dst.height = h;
    dst.alpha_mode = AlphaMode::Premultiplied;
    const size_t n = (w > 0 && h > 0) ? size_t(w) * size_t(h) : 0;
    if (w <= 0 || h <= 0 || fg.data.size() < n * 4u) {
        dst.data.assign(n * 4u, 0.0f);
        return;
    }
    // Alias-safe source staging in reusable thread_local scratch.
    thread_local ImageRGBA fg_copy;
    const ImageRGBA* src_img = &fg;
    if (&dst == &fg) {
        fg_copy.width = fg.width; fg_copy.height = fg.height;
        fg_copy.alpha_mode = fg.alpha_mode;
        fg_copy.data.resize(fg.data.size());
        if (!fg.data.empty()) std::memcpy(fg_copy.data.data(), fg.data.data(), fg.data.size() * sizeof(float));
        src_img = &fg_copy;
    }
    dst.data.resize(n * 4u);
    const float* sdata = src_img->data.data();
    const bool src_premul = (src_img->alpha_mode == AlphaMode::Premultiplied);
    float* ddata = dst.data.data();
    const bool par = n >= 65536;

    const float distance = finite_or(params.distance, 0.0f);
    const float opacity = finite_or(params.opacity, 0.0f);

    // Sanitized premul base pixel inline (== sanitized_premul_base over src).
    auto base_at = [&](size_t i) -> RGBA {
        const size_t o = i * 4u;
        float pa = clamp01(sdata[o + 3]);
        if (pa <= 0.0f) return {0.0f, 0.0f, 0.0f, 0.0f};
        if (src_premul) {
            return {std::max(0.0f, finite_or(sdata[o])), std::max(0.0f, finite_or(sdata[o + 1])),
                    std::max(0.0f, finite_or(sdata[o + 2])), pa};
        }
        return {std::max(0.0f, finite_or(finite_or(sdata[o]) * pa)),
                std::max(0.0f, finite_or(finite_or(sdata[o + 1]) * pa)),
                std::max(0.0f, finite_or(finite_or(sdata[o + 2]) * pa)), pa};
    };

    if (distance <= 0.0f || opacity <= 0.0f) {
        if (params.rim_only) {
            std::fill(dst.data.begin(), dst.data.end(), 0.0f);
            return;
        }
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t i = size_t(y) * size_t(w) + size_t(x);
                RGBA pm = base_at(i);
                float* dp = ddata + i * 4u;
                dp[0] = pm.r; dp[1] = pm.g; dp[2] = pm.b; dp[3] = pm.a;
            }
        }
        return;
    }

    const float softness = finite_or(params.softness, 0.0f);
    const float angle_deg = finite_or(params.angle_deg, 0.0f);
    const double rad = double(angle_deg) * 3.14159265358979323846 / 180.0;
    const float dx = float(std::cos(rad)) * distance;
    const float dy = float(std::sin(rad)) * distance;

    // Reusable scratch, heap-held behind calling-thread thread_local
    // pointers so OpenMP workers share the same buffers.
    thread_local std::vector<float>* eff_hp = new std::vector<float>();
    thread_local std::vector<float>* raw_hp = new std::vector<float>();
    thread_local std::vector<float>* soft_hp = new std::vector<float>();
    std::vector<float>& eff_a = *eff_hp;
    std::vector<float>& raw_rim = *raw_hp;
    std::vector<float>& soft_rim = *soft_hp;
    eff_a.resize(n);
    raw_rim.resize(n);
    soft_rim.resize(n);
    float* eff_data = eff_a.data();
    float* raw_data = raw_rim.data();

    // Effective alpha (optional white-as-transparent on straight RGB).
    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = size_t(y) * size_t(w) + size_t(x);
            const size_t o = i * 4u;
            float a = clamp01(sdata[o + 3u]);
            float ea = a;
            if (params.treat_white_transparent && a > 0.0f) {
                RGBA p{sdata[o], sdata[o + 1], sdata[o + 2], sdata[o + 3]};
                RGBA st = to_straight(p, src_premul ? AlphaMode::Premultiplied : AlphaMode::Straight);
                if (st.r >= 0.999f && st.g >= 0.999f && st.b >= 0.999f) ea = 0.0f;
            }
            eff_data[i] = ea;
        }
    }

    // Directional edge extraction: raw_rim = eff_a * (1 - eff_a shifted).
    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = size_t(y) * size_t(w) + size_t(x);
            float shifted_a = sample_replicated(eff_data, w, h, float(x) - dx, float(y) - dy);
            raw_data[i] = clamp01(eff_data[i] * (1.0f - shifted_a));
        }
    }

    const bool do_soft = softness > 0.0f;
    if (do_soft) {
        gaussian_blur_1ch(raw_data, soft_rim.data(), w, h, softness);
    }
    const float* mask_src = do_soft ? soft_rim.data() : raw_data;

    const float rim_r = sanitize_nonneg(finite_or(params.rim_r, 0.0f));
    const float rim_g = sanitize_nonneg(finite_or(params.rim_g, 0.0f));
    const float rim_b = sanitize_nonneg(finite_or(params.rim_b, 0.0f));
    const float op01 = clamp01(opacity);

    // Softness masking fused into compose; outputs are sanitized premul
    // by construction, so the trailing sanitize pass is omitted.
    if (params.rim_only) {
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t i = size_t(y) * size_t(w) + size_t(x);
                float* dp = ddata + i * 4u;
                float rim_mask = do_soft ? clamp01(mask_src[i]) * eff_data[i] : mask_src[i];
                float m = clamp01(rim_mask * op01);
                dp[0] = rim_r * m;
                dp[1] = rim_g * m;
                dp[2] = rim_b * m;
                dp[3] = m;
            }
        }
        return;
    }
    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = size_t(y) * size_t(w) + size_t(x);
            float* dp = ddata + i * 4u;
            float rim_mask = do_soft ? clamp01(mask_src[i]) * eff_data[i] : mask_src[i];
            RGBA base = base_at(i);
            RGBA out = blend_over_premul(base, rim_r, rim_g, rim_b, rim_mask, op01,
                                         params.blend_mode, /*preserve_base_alpha=*/true);
            dp[0] = out.r; dp[1] = out.g; dp[2] = out.b; dp[3] = out.a;
        }
    }
}


} // namespace animecomp
