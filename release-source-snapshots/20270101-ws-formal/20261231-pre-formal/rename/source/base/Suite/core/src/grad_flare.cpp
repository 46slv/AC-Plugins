#include "animecomp/grad_flare.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace animecomp {
namespace {

float finite_or(float v, float fallback = 0.0f) { return std::isfinite(v) ? v : fallback; }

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

// Shared setup: alias-safe src copy, dst sizing.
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

void identity_path(const Setup& s, ImageRGBA& dst, bool flare_only) {
    if (flare_only) return; // dst already all zero
    for (size_t i = 0; i < s.n; ++i) {
        size_t o = i * 4u;
        RGBA p{s.src->data[o], s.src->data[o + 1], s.src->data[o + 2], s.src->data[o + 3]};
        RGBA pm = to_premultiplied(p, s.src->alpha_mode);
        dst.data[o] = pm.r; dst.data[o + 1] = pm.g; dst.data[o + 2] = pm.b; dst.data[o + 3] = pm.a;
    }
    sanitize_premul_image(dst);
}

} // namespace

void render_target_grad(const ImageRGBA& fg, ImageRGBA& dst, const TargetGradParams& params) {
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

    const float opacity = finite_or(params.opacity, 0.0f);
    if (opacity <= 0.0f) {
        // Identity: sanitized premul copy (to_premultiplied + hygiene, inlined).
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

    const float sx = finite_or(params.start_x, 0.0f);
    const float sy = finite_or(params.start_y, 0.0f);
    const float ex = finite_or(params.end_x, 0.0f);
    const float ey = finite_or(params.end_y, 0.0f);
    const float gamma = std::max(0.05f, finite_or(params.gamma, 1.0f));
    const bool do_pow = (gamma != 1.0f);
    const float tol = finite_or(params.color_tolerance, 0.0f);
    const float trgb_r = finite_or(params.target_r, 0.0f);
    const float trgb_g = finite_or(params.target_g, 0.0f);
    const float trgb_b = finite_or(params.target_b, 0.0f);
    const float sr0 = finite_or(params.start_r, 0.0f), sg0 = finite_or(params.start_g, 0.0f), sb0 = finite_or(params.start_b, 0.0f);
    const float er0 = finite_or(params.end_r, 0.0f), eg0 = finite_or(params.end_g, 0.0f), eb0 = finite_or(params.end_b, 0.0f);
    const float inv_w = 1.0f / float(std::max(1, w - 1));
    const float inv_h = 1.0f / float(std::max(1, h - 1));
    const float dx = ex - sx, dy = ey - sy;
    const float len2 = std::max(1e-6f, dx * dx + dy * dy);
    const float radius = std::max(1e-4f, std::hypot(dx, dy));
    const float op01 = clamp01(opacity);
    const bool radial = (params.grad_mode == 1);

    // blend_over_premul output is sanitized premul by construction, so the
    // trailing sanitize pass is omitted.
    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < h; ++y) {
        const float v = float(y) * inv_h;
        for (int x = 0; x < w; ++x) {
            const size_t i = size_t(y) * size_t(w) + size_t(x);
            const size_t o = i * 4u;
            RGBA base = base_at(i);
            float m = 0.0f;
            if (base.a > 0.0f) {
                bool targeted = params.target_all;
                if (!targeted) {
                    RGBA p{sdata[o], sdata[o + 1], sdata[o + 2], sdata[o + 3]};
                    RGBA st = to_straight(p, src_premul ? AlphaMode::Premultiplied : AlphaMode::Straight);
                    float d = std::max({std::abs(st.r - trgb_r), std::abs(st.g - trgb_g), std::abs(st.b - trgb_b)});
                    targeted = (d <= tol);
                }
                if (targeted) m = base.a;
            }
            float t = 0.0f;
            if (m > 0.0f) {
                const float u = float(x) * inv_w;
                if (radial) {
                    t = clamp01(std::hypot(u - sx, v - sy) / radius);
                } else {
                    t = clamp01(((u - sx) * dx + (v - sy) * dy) / len2);
                }
                if (do_pow) {
                    t = std::pow(t, gamma);
                    if (!std::isfinite(t)) t = 0.0f;
                }
            }
            const float gc_r = sr0 + (er0 - sr0) * t;
            const float gc_g = sg0 + (eg0 - sg0) * t;
            const float gc_b = sb0 + (eb0 - sb0) * t;
            RGBA out = blend_over_premul(base, gc_r, gc_g, gc_b, m, op01,
                                         params.blend_mode, /*preserve_base_alpha=*/true);
            float* dp = ddata + o;
            dp[0] = out.r; dp[1] = out.g; dp[2] = out.b; dp[3] = out.a;
        }
    }
}

void render_fs_flare(const ImageRGBA& fg, ImageRGBA& dst, const FsFlareParams& params) {
    // Alias-safe source staging in reusable thread_local scratch (the
    // shared Setup helper is left untouched for render_target_grad).
    thread_local ImageRGBA fg_copy;
    const ImageRGBA* src_img = &fg;
    if (&dst == &fg) {
        fg_copy.width = fg.width; fg_copy.height = fg.height;
        fg_copy.alpha_mode = fg.alpha_mode;
        fg_copy.data.resize(fg.data.size());
        if (!fg.data.empty()) std::memcpy(fg_copy.data.data(), fg.data.data(), fg.data.size() * sizeof(float));
        src_img = &fg_copy;
    }
    const int w = src_img->width;
    const int h = src_img->height;
    dst.width = w;
    dst.height = h;
    dst.alpha_mode = AlphaMode::Premultiplied;
    const size_t n = src_img->pixel_count();
    if (w <= 0 || h <= 0 || src_img->data.size() < n * 4u) {
        dst.data.assign(n * 4u, 0.0f);
        return;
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

    // Reusable scratch, heap-held behind calling-thread thread_local
    // pointers so OpenMP workers share the same buffers.
    thread_local std::vector<float>* alpha_hp = new std::vector<float>();
    thread_local std::vector<float>* hl_hp = new std::vector<float>();
    thread_local std::vector<float>* btmp_hp = new std::vector<float>();
    thread_local std::vector<float>* glow_hp = new std::vector<float>();
    std::vector<float>& alpha = *alpha_hp;
    std::vector<float>& hl = *hl_hp;
    std::vector<float>& b_tmp = *btmp_hp;
    std::vector<float>& glow = *glow_hp;
    alpha.resize(n);
    hl.resize(n);
    b_tmp.resize(n);
    glow.resize(n);

    // Step 1: highlight mask hl[i] = clamp01((luma - th) / denom) * a.
    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = size_t(y) * size_t(w) + size_t(x);
            const size_t o = i * 4u;
            float a = clamp01(sdata[o + 3u]);
            alpha[i] = a;
            RGBA p{sdata[o], sdata[o + 1], sdata[o + 2], sdata[o + 3]};
            RGBA st = to_straight(p, src_premul ? AlphaMode::Premultiplied : AlphaMode::Straight);
            float luma = luma_rec709(st.r, st.g, st.b);
            hl[i] = clamp01((luma - th) / denom) * a;
        }
    }

    // Step 2: glow = 0.5*B(r) + 0.3*B(2r) + 0.2*B(4r), one reused blur buffer.
    const float r = std::max(0.5f, radius * 0.5f);
    auto accumulate = [&](float wt, bool first) {
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            float* grow = &glow[size_t(y) * size_t(w)];
            const float* brow = &b_tmp[size_t(y) * size_t(w)];
            if (first) {
                for (int x = 0; x < w; ++x) grow[x] = wt * brow[x];
            } else {
                for (int x = 0; x < w; ++x) grow[x] += wt * brow[x];
            }
        }
    };
    gaussian_blur_1ch(hl.data(), b_tmp.data(), w, h, r);
    accumulate(0.5f, true);
    gaussian_blur_1ch(hl.data(), b_tmp.data(), w, h, 2.0f * r);
    accumulate(0.3f, false);
    gaussian_blur_1ch(hl.data(), b_tmp.data(), w, h, 4.0f * r);
    accumulate(0.2f, false);
    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < h; ++y) {
        float* grow = &glow[size_t(y) * size_t(w)];
        const float* arow = &alpha[size_t(y) * size_t(w)];
        for (int x = 0; x < w; ++x) {
            float g = grow[x];
            if (params.clip_to_alpha) g *= arow[x];
            grow[x] = sanitize_nonneg(finite_or(g, 0.0f));
        }
    }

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

    // Step 3: compose. Every branch writes sanitized premul (flare_only
    // products of non-negative finite colour by m in [0,1] with m==0
    // zeroing RGB; blend_over_premul output is hygienic by construction),
    // so the trailing sanitize pass is omitted.
    if (params.flare_only) {
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t i = size_t(y) * size_t(w) + size_t(x);
                float* dp = ddata + i * 4u;
                float m = clamp01(glow[i]);
                dp[0] = fr * m;
                dp[1] = fg_c * m;
                dp[2] = fb * m;
                dp[3] = m;
            }
        }
    } else {
        const bool preserve = params.clip_to_alpha;
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t i = size_t(y) * size_t(w) + size_t(x);
                float* dp = ddata + i * 4u;
                RGBA base = base_at(i);
                RGBA out = blend_over_premul(base, fr, fg_c, fb, clamp01(glow[i]), 1.0f,
                                             params.blend_mode, preserve);
                dp[0] = out.r; dp[1] = out.g; dp[2] = out.b; dp[3] = out.a;
            }
        }
    }
}

} // namespace animecomp
