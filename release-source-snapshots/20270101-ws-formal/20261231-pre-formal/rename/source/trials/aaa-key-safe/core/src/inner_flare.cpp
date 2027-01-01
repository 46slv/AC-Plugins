#include "animecomp/inner_flare.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace animecomp {
namespace {

float finite_or(float v, float fallback = 0.0f) { return std::isfinite(v) ? v : fallback; }

// Bilinear sample of a single-channel buffer with replicated border:
// coordinates are clamped to [0, w-1] / [0, h-1] before interpolation, so a
// fully opaque image yields shifted_a == 1.0 everywhere (no false flare).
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

float hyperbolic_curve(float v_in, float hyperbolic) {
    float v = clamp01(v_in);
    if (hyperbolic > 0.0f) {
        v = std::pow(v, 1.0f / (1.0f + hyperbolic * 0.25f));
    } else if (hyperbolic < 0.0f) {
        v = std::pow(v, 1.0f + (-hyperbolic) * 0.25f);
    }
    return clamp01(v);
}

// Shared setup: alias-safe src copy, dst sizing, identity fast-path handling.
struct Setup {
    ImageRGBA copy;
    const ImageRGBA* src = nullptr;
    int w = 0, h = 0;
    size_t n = 0;
    bool empty = false;
};

Setup setup(const ImageRGBA& fg, ImageRGBA& dst) {
    Setup s;
    if (&dst == &fg) { s.copy = fg; s.src = &s.copy; } else { s.src = &fg; }
    s.w = s.src->width;
    s.h = s.src->height;
    dst.width = s.w;
    dst.height = s.h;
    dst.alpha_mode = AlphaMode::Premultiplied;
    s.n = s.src->pixel_count();
    dst.data.assign(s.n * 4u, 0.0f);
    s.empty = (s.w <= 0 || s.h <= 0 || s.src->data.empty());
    return s;
}

bool identity_path(const Setup& s, ImageRGBA& dst, bool flare_only) {
    if (flare_only) return true; // dst already all zero
    for (size_t i = 0; i < s.n; ++i) {
        size_t o = i * 4u;
        RGBA p{s.src->data[o], s.src->data[o + 1], s.src->data[o + 2], s.src->data[o + 3]};
        RGBA pm = to_premultiplied(p, s.src->alpha_mode);
        dst.data[o] = pm.r; dst.data[o + 1] = pm.g; dst.data[o + 2] = pm.b; dst.data[o + 3] = pm.a;
    }
    sanitize_premul_image(dst);
    return true;
}

// flare_mask must already be strictly masked by a (see callers).
void composite(ImageRGBA& dst, const ImageRGBA& src, const std::vector<float>& flare_mask,
               float flare_r, float flare_g, float flare_b, float intensity,
               bool flare_only, BlendMode blend_mode) {
    const float fr = sanitize_nonneg(finite_or(flare_r, 0.0f) * intensity);
    const float fg_c = sanitize_nonneg(finite_or(flare_g, 0.0f) * intensity);
    const float fb = sanitize_nonneg(finite_or(flare_b, 0.0f) * intensity);
    const size_t n = flare_mask.size();
    if (flare_only) {
        for (size_t i = 0; i < n; ++i) {
            size_t o = i * 4u;
            float m = clamp01(flare_mask[i]);
            dst.data[o] = fr * m;
            dst.data[o + 1] = fg_c * m;
            dst.data[o + 2] = fb * m;
            dst.data[o + 3] = m;
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            size_t o = i * 4u;
            RGBA base = sanitized_premul_base(src, i);
            RGBA out = blend_over_premul(base, fr, fg_c, fb, flare_mask[i], 1.0f,
                                         blend_mode, /*preserve_base_alpha=*/true);
            dst.data[o] = out.r; dst.data[o + 1] = out.g; dst.data[o + 2] = out.b; dst.data[o + 3] = out.a;
        }
    }
    sanitize_premul_image(dst);
}

} // namespace

void render_inner_flare(const ImageRGBA& fg, ImageRGBA& dst, const InnerFlareParams& params) {
    const int w = fg.width, h = fg.height;
    dst.width = w; dst.height = h;
    dst.alpha_mode = AlphaMode::Premultiplied;
    const size_t n = (w > 0 && h > 0) ? size_t(w) * size_t(h) : 0;
    if (w <= 0 || h <= 0 || fg.data.size() < n * 4u) {
        dst.data.assign(n * 4u, 0.0f);
        return;
    }
    // Alias-safe source staging in reusable thread_local scratch (the
    // shared Setup helper is left untouched for render_inner_flare_rot).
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

    const float radius = finite_or(params.radius, 0.0f);
    const float intensity = finite_or(params.intensity, 0.0f);

    if (radius <= 0.0f || intensity <= 0.0f) {
        if (params.flare_only) {
            std::fill(dst.data.begin(), dst.data.end(), 0.0f);
            return;
        }
        // Identity: sanitized premul copy (to_premultiplied + hygiene, inlined).
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t o = (size_t(y) * size_t(w) + size_t(x)) * 4u;
                float pa = clamp01(sdata[o + 3]);
                float* dp = ddata + o;
                if (pa <= 0.0f) {
                    dp[0] = dp[1] = dp[2] = dp[3] = 0.0f;
                } else if (src_premul) {
                    dp[0] = std::max(0.0f, finite_or(sdata[o]));
                    dp[1] = std::max(0.0f, finite_or(sdata[o + 1]));
                    dp[2] = std::max(0.0f, finite_or(sdata[o + 2]));
                    dp[3] = pa;
                } else {
                    dp[0] = std::max(0.0f, finite_or(finite_or(sdata[o]) * pa));
                    dp[1] = std::max(0.0f, finite_or(finite_or(sdata[o + 1]) * pa));
                    dp[2] = std::max(0.0f, finite_or(finite_or(sdata[o + 2]) * pa));
                    dp[3] = pa;
                }
            }
        }
        return;
    }

    const float th = clamp01(finite_or(params.threshold, 0.0f));
    const float denom = std::max(1e-4f, 1.0f - th);
    const float hyperbolic = finite_or(params.hyperbolic, 0.0f);

    // Reusable scratch, heap-held behind calling-thread thread_local
    // pointers so OpenMP workers share the same buffers.
    thread_local std::vector<float>* seed_hp = new std::vector<float>();
    thread_local std::vector<float>* blur_hp = new std::vector<float>();
    std::vector<float>& seed = *seed_hp;
    std::vector<float>& blurred = *blur_hp;
    seed.resize(n);
    blurred.resize(n);

    // Seed extraction (alpha recomputed in compose; no alpha buffer kept).
    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = size_t(y) * size_t(w) + size_t(x);
            float a = clamp01(sdata[i * 4u + 3u]);
            seed[i] = clamp01((1.0f - a - th) / denom);
        }
    }

    gaussian_blur_1ch(seed.data(), blurred.data(), w, h, std::max(0.5f, radius * 0.5f));

    const float fr = sanitize_nonneg(finite_or(params.flare_r, 0.0f) * intensity);
    const float fg_c = sanitize_nonneg(finite_or(params.flare_g, 0.0f) * intensity);
    const float fb = sanitize_nonneg(finite_or(params.flare_b, 0.0f) * intensity);

    // Sanitized premul base pixel (== sanitized_premul_base over sdata).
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

    // Compose with the hyperbolic curve + inner alpha mask fused in.
    // blend_over_premul output (and the flare_only products) are already
    // sanitized premul, so the trailing sanitize pass is omitted.
    if (params.flare_only) {
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t i = size_t(y) * size_t(w) + size_t(x);
                float* dp = ddata + i * 4u;
                float fg_a = clamp01(sdata[i * 4u + 3u]);
                float m = clamp01(hyperbolic_curve(blurred[i], hyperbolic) * fg_a);
                dp[0] = fr * m;
                dp[1] = fg_c * m;
                dp[2] = fb * m;
                dp[3] = m;
            }
        }
    } else {
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t i = size_t(y) * size_t(w) + size_t(x);
                float* dp = ddata + i * 4u;
                float fg_a = clamp01(sdata[i * 4u + 3u]);
                float mask = hyperbolic_curve(blurred[i], hyperbolic) * fg_a;
                RGBA base = base_at(i);
                RGBA out = blend_over_premul(base, fr, fg_c, fb, mask, 1.0f,
                                             params.blend_mode, /*preserve_base_alpha=*/true);
                dp[0] = out.r; dp[1] = out.g; dp[2] = out.b; dp[3] = out.a;
            }
        }
    }
}

void render_inner_flare_rot(const ImageRGBA& fg, ImageRGBA& dst, const InnerFlareRotParams& params) {
    const int w = fg.width, h = fg.height;
    dst.width = w; dst.height = h;
    dst.alpha_mode = AlphaMode::Premultiplied;
    const size_t n = (w > 0 && h > 0) ? size_t(w) * size_t(h) : 0;
    if (w <= 0 || h <= 0 || fg.data.size() < n * 4u) {
        dst.data.assign(n * 4u, 0.0f);
        return;
    }
    // Alias-safe source staging in reusable thread_local scratch (the
    // shared Setup helper is left untouched).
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

    const float radius = finite_or(params.radius, 0.0f);
    const float length = finite_or(params.length, 0.0f);
    const float intensity = finite_or(params.intensity, 0.0f);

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

    if ((radius <= 0.0f && length <= 0.0f) || intensity <= 0.0f) {
        if (params.flare_only) {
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

    const float angle_deg = finite_or(params.angle_deg, 0.0f);
    const float th = clamp01(finite_or(params.threshold, 0.0f));
    const float denom = std::max(1e-4f, 1.0f - th);
    const float hyperbolic = finite_or(params.hyperbolic, 0.0f);

    const double rad = double(angle_deg) * 3.14159265358979323846 / 180.0;
    const float dx = float(std::cos(rad)) * length;
    const float dy = float(std::sin(rad)) * length;

    // Reusable scratch, heap-held behind calling-thread thread_local
    // pointers so OpenMP workers share the same buffers.
    thread_local std::vector<float>* alpha_hp = new std::vector<float>();
    thread_local std::vector<float>* seed_hp = new std::vector<float>();
    thread_local std::vector<float>* blur_hp = new std::vector<float>();
    std::vector<float>& alpha = *alpha_hp;
    std::vector<float>& seed = *seed_hp;
    std::vector<float>& blurred = *blur_hp;
    alpha.resize(n);
    seed.resize(n);
    blurred.resize(n);
    const float* alpha_data = alpha.data();
    float* seed_data = seed.data();

    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = size_t(y) * size_t(w) + size_t(x);
            alpha[i] = clamp01(sdata[i * 4u + 3u]);
        }
    }
    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = size_t(y) * size_t(w) + size_t(x);
            float shifted_a = sample_replicated(alpha_data, w, h, float(x) - dx, float(y) - dy);
            seed_data[i] = clamp01((1.0f - shifted_a - th) / denom);
        }
    }

    const float* mask_src = seed_data;
    if (radius > 0.0f) {
        gaussian_blur_1ch(seed_data, blurred.data(), w, h, std::max(0.5f, radius * 0.5f));
        mask_src = blurred.data();
    }

    const float fr = sanitize_nonneg(finite_or(params.flare_r, 0.0f) * intensity);
    const float fg_c = sanitize_nonneg(finite_or(params.flare_g, 0.0f) * intensity);
    const float fb = sanitize_nonneg(finite_or(params.flare_b, 0.0f) * intensity);

    // Hyperbolic curve + strict inner alpha mask fused into compose;
    // blend_over_premul / flare-only products are sanitized premul.
    if (params.flare_only) {
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t i = size_t(y) * size_t(w) + size_t(x);
                float* dp = ddata + i * 4u;
                float m = clamp01(hyperbolic_curve(mask_src[i], hyperbolic) * alpha_data[i]);
                dp[0] = fr * m;
                dp[1] = fg_c * m;
                dp[2] = fb * m;
                dp[3] = m;
            }
        }
    } else {
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t i = size_t(y) * size_t(w) + size_t(x);
                float* dp = ddata + i * 4u;
                float mask = hyperbolic_curve(mask_src[i], hyperbolic) * alpha_data[i];
                RGBA base = base_at(i);
                RGBA out = blend_over_premul(base, fr, fg_c, fb, mask, 1.0f,
                                             params.blend_mode, /*preserve_base_alpha=*/true);
                dp[0] = out.r; dp[1] = out.g; dp[2] = out.b; dp[3] = out.a;
            }
        }
    }
}


} // namespace animecomp
