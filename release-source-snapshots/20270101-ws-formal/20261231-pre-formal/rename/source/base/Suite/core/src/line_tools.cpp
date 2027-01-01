#include "animecomp/line_tools.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace animecomp {
namespace {

float finite_or(float v, float fallback = 0.0f) { return std::isfinite(v) ? v : fallback; }

RGBA sanitized_premul_pixel(const ImageRGBA& img, size_t i) {
    size_t o = i * 4u;
    RGBA p{img.data[o], img.data[o + 1], img.data[o + 2], img.data[o + 3]};
    RGBA pm = to_premultiplied(p, img.alpha_mode);
    pm.r = std::max(0.0f, finite_or(pm.r));
    pm.g = std::max(0.0f, finite_or(pm.g));
    pm.b = std::max(0.0f, finite_or(pm.b));
    if (pm.a <= 0.0f) return {0.0f, 0.0f, 0.0f, 0.0f};
    return pm;
}

void setup_dst(const ImageRGBA& src, ImageRGBA& dst, ImageRGBA& copy_storage, const ImageRGBA*& src_img) {
    if (&dst == &src) { copy_storage = src; src_img = &copy_storage; }
    else src_img = &src;
    dst.width = src_img->width;
    dst.height = src_img->height;
    dst.alpha_mode = AlphaMode::Premultiplied;
    dst.data.assign(src_img->pixel_count() * 4u, 0.0f);
}

void morph_pass(const float* in, float* out, int w, int h, bool dilate, bool par) {
    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float best = 0.0f;
            bool first = true;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    int nx = x + dx, ny = y + dy;
                    float v = 0.0f; // out of bounds = 0 (erodes at border, no dilation leak)
                    if (nx >= 0 && nx < w && ny >= 0 && ny < h)
                        v = in[size_t(ny) * size_t(w) + size_t(nx)];
                    if (first) { best = v; first = false; }
                    else best = dilate ? std::max(best, v) : std::min(best, v);
                }
            }
            out[size_t(y) * size_t(w) + size_t(x)] = best;
        }
    }
}

} // namespace

void render_inking_line_blur(const ImageRGBA& fg, ImageRGBA& dst, const InkingLineBlurParams& params) {
    const int w = fg.width, h = fg.height;
    dst.width = w; dst.height = h;
    dst.alpha_mode = AlphaMode::Premultiplied;
    const size_t n = (w > 0 && h > 0) ? size_t(w) * size_t(h) : 0;
    if (w <= 0 || h <= 0 || fg.data.size() < n * 4u) {
        dst.data.assign(n * 4u, 0.0f);
        return;
    }
    // Alias-safe source staging in reusable thread_local scratch (the
    // shared setup_dst helper is left untouched for the line eraser).
    thread_local ImageRGBA copy_storage;
    const ImageRGBA* src_img = &fg;
    if (&dst == &fg) {
        copy_storage.width = fg.width; copy_storage.height = fg.height;
        copy_storage.alpha_mode = fg.alpha_mode;
        copy_storage.data.resize(fg.data.size());
        if (!fg.data.empty()) std::memcpy(copy_storage.data.data(), fg.data.data(), fg.data.size() * sizeof(float));
        src_img = &copy_storage;
    }
    dst.data.resize(n * 4u);
    const float* sdata = src_img->data.data();
    const bool src_premul = (src_img->alpha_mode == AlphaMode::Premultiplied);
    float* ddata = dst.data.data();
    const bool par = n >= 65536;

    const float blur_radius = finite_or(params.blur_radius, 0.0f);
    const int min_max = std::clamp(params.min_max, -10, 10);

    // Sanitized premul pixel inline (== sanitized_premul_pixel over src_img).
    auto sanitized_at = [&](size_t i) -> RGBA {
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
    // Straight alpha as stored by the original fg_a pass (to_straight alpha:
    // 0 when clamped alpha <= 1e-7).
    auto fg_alpha_at = [&](size_t i) -> float {
        float pa = clamp01(sdata[i * 4u + 3u]);
        return pa <= 1e-7f ? 0.0f : pa;
    };

    // 1. Identity fast-path.
    if (blur_radius <= 0.0f && min_max == 0 && params.blend_with_original) {
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t i = size_t(y) * size_t(w) + size_t(x);
                RGBA pm = sanitized_at(i);
                float* dp = ddata + i * 4u;
                dp[0] = pm.r; dp[1] = pm.g; dp[2] = pm.b; dp[3] = pm.a;
            }
        }
        return;
    }

    const float tol = std::max(0.0f, finite_or(params.color_tolerance, 0.0f));
    const float ir = finite_or(params.inking_r, 0.0f);
    const float ig = finite_or(params.inking_g, 0.0f);
    const float ib = finite_or(params.inking_b, 0.0f);

    // Reusable scratch, heap-held behind calling-thread thread_local
    // pointers so OpenMP workers share the same buffers.
    thread_local std::vector<float>* mask_hp = new std::vector<float>();
    thread_local std::vector<float>* tmp1_hp = new std::vector<float>();
    thread_local std::vector<float>* tmp2_hp = new std::vector<float>();
    thread_local std::vector<float>* blurred_hp = new std::vector<float>();
    std::vector<float>& line_mask = *mask_hp;
    std::vector<float>& tmp1 = *tmp1_hp;
    std::vector<float>& tmp2 = *tmp2_hp;
    std::vector<float>& blurred = *blurred_hp;
    line_mask.resize(n);
    tmp1.resize(n);
    tmp2.resize(n);
    blurred.resize(n);

    // 2. Line mask from straight RGB closeness to inking colour.
    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = size_t(y) * size_t(w) + size_t(x);
            const size_t o = i * 4u;
            RGBA p{sdata[o], sdata[o + 1], sdata[o + 2], sdata[o + 3]};
            RGBA st = to_straight(p, src_premul ? AlphaMode::Premultiplied : AlphaMode::Straight);
            float m = 0.0f;
            if (st.a > 0.0f) {
                float d = std::max({std::abs(st.r - ir), std::abs(st.g - ig), std::abs(st.b - ib)});
                if (d <= tol) m = st.a;
            }
            line_mask[i] = m;
        }
    }

    // 3. Morphological dilate/erode (8-neighbour), ping-pong between buffers.
    const float* curvature = line_mask.data();
    int reps = std::abs(min_max);
    if (reps > 0) {
        float* cur = line_mask.data();
        float* nxt = tmp1.data();
        for (int k = 0; k < reps; ++k) {
            morph_pass(cur, nxt, w, h, min_max > 0, par);
            cur = nxt;
            nxt = (nxt == tmp1.data()) ? tmp2.data() : tmp1.data();
        }
        curvature = cur;
    }

    // 4. Gaussian blur.
    if (blur_radius > 0.0f) {
        float sigma = std::max(0.5f, blur_radius * 0.5f);
        gaussian_blur_1ch(curvature, blurred.data(), w, h, sigma);
    } else {
        std::memcpy(blurred.data(), curvature, n * sizeof(float));
    }

    // 5+6/7. Hyperbolic curve fused into compose (exact original exponent
    // math), strict inner mask by fg alpha, composite. Outputs are
    // sanitized premul by construction; no trailing sanitize pass.
    const float hyp = finite_or(params.hyperbolic, 0.0f);
    const float exponent = hyp > 0.0f ? (1.0f / (1.0f + hyp * 0.25f)) : (1.0f + (-hyp) * 0.25f);
    const float lc_r = sanitize_nonneg(finite_or(params.use_custom_color ? params.custom_r : params.inking_r, 0.0f));
    const float lc_g = sanitize_nonneg(finite_or(params.use_custom_color ? params.custom_g : params.inking_g, 0.0f));
    const float lc_b = sanitize_nonneg(finite_or(params.use_custom_color ? params.custom_b : params.inking_b, 0.0f));

    auto mask_at = [&](size_t i) -> float {
        float bv = blurred[i];
        if (hyp != 0.0f) {
            float v = clamp01(bv);
            bv = (v <= 0.0f) ? 0.0f : std::pow(v, exponent);
        }
        return clamp01(bv) * fg_alpha_at(i);
    };

    if (params.blend_with_original) {
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t i = size_t(y) * size_t(w) + size_t(x);
                float* dp = ddata + i * 4u;
                RGBA base = sanitized_at(i);
                RGBA out = blend_over_premul(base, lc_r, lc_g, lc_b, mask_at(i), 1.0f, BlendMode::Normal, true);
                dp[0] = out.r; dp[1] = out.g; dp[2] = out.b; dp[3] = out.a;
            }
        }
    } else {
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t i = size_t(y) * size_t(w) + size_t(x);
                float* dp = ddata + i * 4u;
                float m = mask_at(i);
                dp[0] = lc_r * m;
                dp[1] = lc_g * m;
                dp[2] = lc_b * m;
                dp[3] = m;
            }
        }
    }
}

void render_cell_line_eraser(const ImageRGBA& fg, ImageRGBA& dst, const CellLineEraserParams& params) {
    const int w = fg.width, h = fg.height;
    dst.width = w; dst.height = h;
    dst.alpha_mode = AlphaMode::Premultiplied;
    const size_t n = (w > 0 && h > 0) ? size_t(w) * size_t(h) : 0;
    if (w <= 0 || h <= 0 || fg.data.size() < n * 4u) {
        dst.data.assign(n * 4u, 0.0f);
        return;
    }
    const bool par = n >= 65536;

    // Alias-safe source staging in reusable thread_local scratch (the
    // shared setup_dst helper is left untouched).
    thread_local ImageRGBA copy_storage;
    const ImageRGBA* src_img = &fg;
    if (&dst == &fg) {
        copy_storage.width = fg.width; copy_storage.height = fg.height;
        copy_storage.alpha_mode = fg.alpha_mode;
        copy_storage.data.resize(fg.data.size());
        if (!fg.data.empty()) std::memcpy(copy_storage.data.data(), fg.data.data(), fg.data.size() * sizeof(float));
        src_img = &copy_storage;
    }
    dst.data.resize(n * 4u);
    const float* sdata = src_img->data.data();
    const bool src_premul = (src_img->alpha_mode == AlphaMode::Premultiplied);
    float* ddata = dst.data.data();

    const float tol = std::max(0.0f, finite_or(params.color_tolerance, 0.0f));
    const float tr = finite_or(params.target_r, 0.0f);
    const float tg = finite_or(params.target_g, 0.0f);
    const float tb = finite_or(params.target_b, 0.0f);
    const int max_iterations = std::clamp(params.max_iterations, 1, 64);
    const float fill_r = clamp01(finite_or(params.fill_r, 0.0f));
    const float fill_g = clamp01(finite_or(params.fill_g, 0.0f));
    const float fill_b = clamp01(finite_or(params.fill_b, 0.0f));

    // Sanitized premul pixel inline (== sanitized_premul_pixel over src).
    auto sanitized_at = [&](size_t i) -> RGBA {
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

    // Persistent straight-colour state (sr, sg, sb, orig_a) + marker flags,
    // updated only for filled pixels (synchronous per iteration: fills are
    // computed from the unmodified state, then applied in a second pass).
    thread_local std::vector<float>* straight_hp = new std::vector<float>();
    thread_local std::vector<uint8_t>* marker_hp = new std::vector<uint8_t>();
    thread_local std::vector<size_t>* markers_hp = new std::vector<size_t>();
    thread_local std::vector<size_t>* remain_hp = new std::vector<size_t>();
    std::vector<float>& cur_straight = *straight_hp;
    std::vector<uint8_t>& is_marker = *marker_hp;
    std::vector<size_t>& markers = *markers_hp;
    std::vector<size_t>& remain = *remain_hp;
    cur_straight.resize(n * 4u);
    is_marker.assign(n, uint8_t(0));

    // Initial scan: dst = sanitized premul, straight state, marker flags.
    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = size_t(y) * size_t(w) + size_t(x);
            const size_t o = i * 4u;
            RGBA pm = sanitized_at(i);
            float* dp = ddata + o;
            dp[0] = pm.r; dp[1] = pm.g; dp[2] = pm.b; dp[3] = pm.a;
            RGBA st = to_straight(pm, AlphaMode::Premultiplied);
            float* sp = &cur_straight[i * 4u];
            sp[0] = st.r; sp[1] = st.g; sp[2] = st.b; sp[3] = pm.a;
            if (pm.a > 0.0f) {
                float d = std::max({std::abs(st.r - tr), std::abs(st.g - tg), std::abs(st.b - tb)});
                if (d <= tol) is_marker[i] = 1;
            }
        }
    }
    markers.clear();
    for (size_t i = 0; i < n; ++i) if (is_marker[i]) markers.push_back(i);

    struct Fill { float r, g, b; uint8_t found; };
    thread_local std::vector<Fill>* fills_hp = new std::vector<Fill>();
    std::vector<Fill>& fills = *fills_hp;
    const uint8_t* marker_data = is_marker.data();
    const float* straight_data = cur_straight.data();

    for (int iter = 0; iter < max_iterations && !markers.empty(); ++iter) {
        fills.assign(markers.size(), Fill{0.0f, 0.0f, 0.0f, 0});
        Fill* fills_data = fills.data();
        const size_t* markers_data = markers.data();
        const int mcount = int(markers.size());
        // Darkest-neighbour search over the marker list (state read-only here).
        #pragma omp parallel for schedule(static) if(par)
        for (int mi = 0; mi < mcount; ++mi) {
            const size_t idx = markers_data[mi];
            const int x = int(idx % size_t(w));
            const int y = int(idx / size_t(w));
            bool found = false;
            float best_lum = 0.0f, best_r = 0.0f, best_g = 0.0f, best_b = 0.0f;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    int nx = x + dx, ny = y + dy;
                    if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
                    const size_t ni = size_t(ny) * size_t(w) + size_t(nx);
                    if (marker_data[ni]) continue;
                    const float* sp = straight_data + ni * 4u;
                    float sa = sp[3] <= 1e-7f ? 0.0f : sp[3];
                    if (sa <= 0.0f) continue;
                    float nr = sp[0], ng = sp[1], nb = sp[2];
                    if (params.make_white_transparent && nr >= 0.999f && ng >= 0.999f && nb >= 0.999f) continue;
                    float lum = 0.30f * nr + 0.59f * ng + 0.11f * nb;
                    if (!found || lum < best_lum) {
                        found = true; best_lum = lum; best_r = nr; best_g = ng; best_b = nb;
                    }
                }
            }
            if (found) fills_data[mi] = Fill{best_r, best_g, best_b, 1};
        }
        int found_count = 0;
        for (const Fill& f : fills) if (f.found) ++found_count;
        if (found_count == 0) break;
        // Apply fills: premul dst, straight state, marker flags.
        float* straight_mut = cur_straight.data();
        uint8_t* marker_mut = is_marker.data();
        #pragma omp parallel for schedule(static) if(par)
        for (int mi = 0; mi < mcount; ++mi) {
            const Fill& f = fills_data[mi];
            if (!f.found) continue;
            const size_t idx = markers_data[mi];
            const size_t o = idx * 4u;
            float a = straight_mut[o + 3];
            float sr = std::max(0.0f, finite_or(f.r));
            float sg = std::max(0.0f, finite_or(f.g));
            float sb = std::max(0.0f, finite_or(f.b));
            float* dp = ddata + o;
            dp[0] = sr * a; dp[1] = sg * a; dp[2] = sb * a; dp[3] = a;
            float* sp = straight_mut + o;
            sp[0] = sr; sp[1] = sg; sp[2] = sb;
            marker_mut[idx] = 0;
        }
        remain.clear();
        for (size_t idx : markers) if (is_marker[idx]) remain.push_back(idx);
        markers.swap(remain);
    }

    // Remaining markers.
    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = size_t(y) * size_t(w) + size_t(x);
            if (!is_marker[i]) continue;
            const size_t o = i * 4u;
            float* dp = ddata + o;
            if (params.keep_unfilled) {
                RGBA pm = sanitized_at(i);
                dp[0] = pm.r; dp[1] = pm.g; dp[2] = pm.b; dp[3] = pm.a;
            } else if (params.make_white_transparent) {
                dp[0] = dp[1] = dp[2] = dp[3] = 0.0f;
            } else {
                float a = cur_straight[o + 3];
                dp[0] = fill_r * a; dp[1] = fill_g * a; dp[2] = fill_b * a; dp[3] = a;
            }
        }
    }
    // Every dst pixel is sanitized premul by construction (initial
    // sanitized copy, filled premul, or the remaining-marker rules above).
}


} // namespace animecomp
