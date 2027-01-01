#include "animecomp/light_wrap.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace animecomp {
namespace {

float finite_or(float v, float fallback = 0.0f) { return std::isfinite(v) ? v : fallback; }

RGBA sanitized_premul_pixel(const float* p) {
    float a = clamp01(p[3]);
    if (a <= 0.0f) return {0.0f, 0.0f, 0.0f, 0.0f};
    return {std::max(0.0f, finite_or(p[0])), std::max(0.0f, finite_or(p[1])),
            std::max(0.0f, finite_or(p[2])), a};
}

} // namespace

void render_light_wrap(const ImageRGBA& fg, const ImageRGBA& bg, ImageRGBA& dst, const LightWrapParams& params) {
    // Work on a stable reusable copy if dst aliases fg.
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

    const float wrap_width = finite_or(params.wrap_width, 0.0f);
    const float intensity = std::max(0.0f, finite_or(params.intensity, 0.0f));

    if (wrap_width <= 0.0f || intensity <= 0.0f) {
        if (params.wrap_only) {
            std::fill(dst.data.begin(), dst.data.end(), 0.0f);
            return;
        }
        // Sanitized premul copy of fg (to_premultiplied + sanitize, inlined).
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t o = (size_t(y) * size_t(w) + size_t(x)) * 4u;
                float pa = clamp01(sdata[o + 3]);
                if (pa <= 0.0f) {
                    ddata[o] = ddata[o + 1] = ddata[o + 2] = ddata[o + 3] = 0.0f;
                } else if (src_premul) {
                    ddata[o] = std::max(0.0f, finite_or(sdata[o]));
                    ddata[o + 1] = std::max(0.0f, finite_or(sdata[o + 1]));
                    ddata[o + 2] = std::max(0.0f, finite_or(sdata[o + 2]));
                    ddata[o + 3] = pa;
                } else {
                    ddata[o] = std::max(0.0f, finite_or(finite_or(sdata[o]) * pa));
                    ddata[o + 1] = std::max(0.0f, finite_or(finite_or(sdata[o + 1]) * pa));
                    ddata[o + 2] = std::max(0.0f, finite_or(finite_or(sdata[o + 2]) * pa));
                    ddata[o + 3] = pa;
                }
            }
        }
        return;
    }

    const bool has_bg = !bg.empty() && !bg.data.empty() && bg.data.size() >= size_t(std::max(0, bg.width)) * size_t(std::max(0, bg.height)) * 4u;
    const float thresh = clamp01(finite_or(params.luma_threshold, 0.0f));
    const float denom = std::max(1e-4f, 1.0f - thresh);

    // Reusable scratch, heap-held behind calling-thread thread_local
    // pointers so OpenMP workers share the same buffers (a plain
    // thread_local vector would give each worker its own empty copy).
    thread_local std::vector<float>* hl_hp = new std::vector<float>();
    thread_local std::vector<float>* diff_hp = new std::vector<float>();
    thread_local std::vector<float>* blur_hp = new std::vector<float>();
    thread_local std::vector<float>* inv_hp = new std::vector<float>();
    thread_local std::vector<float>* binv_hp = new std::vector<float>();
    std::vector<float>& hl_rgba = *hl_hp;
    std::vector<float>& diffused_rgba = *diff_hp;
    std::vector<float>& blurred_rgba = *blur_hp;
    std::vector<float>& inv_alpha = *inv_hp;
    std::vector<float>& blurred_inv = *binv_hp;
    hl_rgba.resize(n * 4u);
    diffused_rgba.resize(n * 4u);
    blurred_rgba.resize(n * 4u);

    // 1) BG highlight extraction into packed RGBA4 (alpha stays 0).
    if (has_bg) {
        const float* bgdata = bg.data.data();
        const int bw = bg.width, bh = bg.height;
        const bool bg_premul_mode = (bg.alpha_mode == AlphaMode::Premultiplied);
        const bool same_size = (bw == w && bh == h);
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t idx = size_t(y) * size_t(w) + size_t(x);
                size_t o;
                if (same_size) {
                    o = idx * 4u;
                } else {
                    int bx = (w > 0) ? int(int64_t(x) * bw / w) : 0;
                    int by = (h > 0) ? int(int64_t(y) * bh / h) : 0;
                    bx = std::clamp(bx, 0, bw - 1);
                    by = std::clamp(by, 0, bh - 1);
                    o = (size_t(by) * size_t(bw) + size_t(bx)) * 4u;
                }
                RGBA p{bgdata[o], bgdata[o + 1], bgdata[o + 2], bgdata[o + 3]};
                RGBA straight = to_straight(p, bg_premul_mode ? AlphaMode::Premultiplied : AlphaMode::Straight);
                float luma = luma_rec709(straight.r, straight.g, straight.b);
                float hl_w = clamp01((luma - thresh) / denom);
                float a_scale = clamp01(p.a);
                float* hp = &hl_rgba[idx * 4u];
                hp[0] = sanitize_nonneg(straight.r) * hl_w * a_scale;
                hp[1] = sanitize_nonneg(straight.g) * hl_w * a_scale;
                hp[2] = sanitize_nonneg(straight.b) * hl_w * a_scale;
                hp[3] = 0.0f;
            }
        }
    } else {
        std::fill(hl_rgba.begin(), hl_rgba.end(), 0.0f);
    }

    // 2) Diffuse: 0.5*B(r) + 0.3*B(2r) + 0.2*B(4r) via direct RGBA blur.
    const float bg_blur = finite_or(params.bg_blur, 0.0f);
    const float* diffused_ptr = hl_rgba.data();
    if (bg_blur > 0.0f && has_bg) {
        const float weights[3] = {0.5f, 0.3f, 0.2f};
        const float radii[3] = {bg_blur, 2.0f * bg_blur, 4.0f * bg_blur};
        for (int t = 0; t < 3; ++t) {
            gaussian_blur_rgba(hl_rgba.data(), blurred_rgba.data(), w, h, radii[t]);
            const float wt = weights[t];
            const size_t total = n * 4u;
            if (t == 0) {
                #pragma omp parallel for schedule(static) if(par)
                for (int y = 0; y < h; ++y) {
                    float* drow = &diffused_rgba[size_t(y) * size_t(w) * 4u];
                    const float* brow = &blurred_rgba[size_t(y) * size_t(w) * 4u];
                    for (size_t j = 0; j < size_t(w) * 4u; ++j) drow[j] = wt * brow[j];
                }
            } else {
                #pragma omp parallel for schedule(static) if(par)
                for (int y = 0; y < h; ++y) {
                    float* drow = &diffused_rgba[size_t(y) * size_t(w) * 4u];
                    const float* brow = &blurred_rgba[size_t(y) * size_t(w) * 4u];
                    for (size_t j = 0; j < size_t(w) * 4u; ++j) drow[j] += wt * brow[j];
                }
            }
            (void)total;
        }
        diffused_ptr = diffused_rgba.data();
    }

    // 3) Inner mask: clamp01(blur(1 - fg_alpha)) * clamp01(fg_alpha) (in compose).
    inv_alpha.resize(n);
    blurred_inv.resize(n);
    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = size_t(y) * size_t(w) + size_t(x);
            float a = clamp01(sdata[i * 4u + 3u]);
            inv_alpha[i] = 1.0f - a;
        }
    }
    float sigma = std::max(0.5f, wrap_width * 0.5f);
    gaussian_blur_1ch(inv_alpha.data(), blurred_inv.data(), w, h, sigma);

    const float tint_r = sanitize_nonneg(finite_or(params.tint_r, 0.0f));
    const float tint_g = sanitize_nonneg(finite_or(params.tint_g, 0.0f));
    const float tint_b = sanitize_nonneg(finite_or(params.tint_b, 0.0f));

    // 4) Compose. Every output pixel is already sanitized premul
    // (blend_over_premul / wrap_only products), so no trailing
    // sanitize_premul_image pass is needed.
    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = size_t(y) * size_t(w) + size_t(x);
            const size_t o = i * 4u;
            float fg_a = clamp01(sdata[o + 3u]);
            float inner = clamp01(blurred_inv[i]) * fg_a;
            float wr = sanitize_nonneg(diffused_ptr[o] * tint_r * intensity);
            float wg = sanitize_nonneg(diffused_ptr[o + 1] * tint_g * intensity);
            float wb = sanitize_nonneg(diffused_ptr[o + 2] * tint_b * intensity);
            if (params.wrap_only) {
                if (inner <= 0.0f) {
                    ddata[o] = ddata[o + 1] = ddata[o + 2] = ddata[o + 3] = 0.0f;
                } else {
                    ddata[o]     = wr * inner;
                    ddata[o + 1] = wg * inner;
                    ddata[o + 2] = wb * inner;
                    ddata[o + 3] = inner;
                }
            } else {
                RGBA base;
                if (src_premul) {
                    base = sanitized_premul_pixel(&sdata[o]);
                } else {
                    RGBA p{sdata[o], sdata[o + 1], sdata[o + 2], sdata[o + 3]};
                    base = to_premultiplied(p, AlphaMode::Straight);
                    base.r = std::max(0.0f, base.r); base.g = std::max(0.0f, base.g); base.b = std::max(0.0f, base.b);
                }
                RGBA out = blend_over_premul(base, wr, wg, wb, inner, 1.0f, params.blend_mode, true);
                ddata[o] = out.r; ddata[o + 1] = out.g; ddata[o + 2] = out.b; ddata[o + 3] = out.a;
            }
        }
    }
}

} // namespace animecomp
