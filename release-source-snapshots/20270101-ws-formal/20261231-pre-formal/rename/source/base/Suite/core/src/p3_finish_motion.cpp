#include "animecomp/p3_finish_motion.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace animecomp {
namespace {

constexpr double kPi = 3.14159265358979323846;

float finite_or(float v, float fallback = 0.0f) { return std::isfinite(v) ? v : fallback; }

ImageRGBA sanitized_premul_copy(const ImageRGBA& fg) {
    ImageRGBA out(fg.width, fg.height, AlphaMode::Premultiplied);
    if (fg.empty()) return out;
    const size_t n = fg.pixel_count();
    for (size_t i = 0; i < n; ++i) {
        const size_t o = i * 4u;
        RGBA p{fg.data[o], fg.data[o + 1], fg.data[o + 2], fg.data[o + 3]};
        RGBA pm = to_premultiplied(p, fg.alpha_mode);
        pm.r = std::max(0.0f, finite_or(pm.r));
        pm.g = std::max(0.0f, finite_or(pm.g));
        pm.b = std::max(0.0f, finite_or(pm.b));
        pm.a = clamp01(pm.a);
        if (pm.a <= 0.0f) pm = {0.0f, 0.0f, 0.0f, 0.0f};
        out.data[o] = pm.r; out.data[o + 1] = pm.g; out.data[o + 2] = pm.b; out.data[o + 3] = pm.a;
    }
    return out;
}

void setup_dst(const ImageRGBA& src, ImageRGBA& dst) {
    dst.width = src.width; dst.height = src.height;
    dst.alpha_mode = AlphaMode::Premultiplied;
    dst.data.assign(src.pixel_count() * 4u, 0.0f);
}

inline float clamp_finite(float v) { return std::isfinite(v) ? v : 0.0f; }

// ---- Deterministic hash RNG ----
// hash01 in [0,1) from integer keys. Pure function: same keys -> same bits.
// Cheap 32-bit murmur-style mix (fast at 1080p; still fully deterministic).
inline float hash01(int64_t a, int64_t b, int64_t c, int64_t d) {
    uint32_t h = uint32_t(a) * 2654435761u + 0x9e3779b9u;
    h ^= uint32_t(b) * 2246822519u; h = (h << 13) | (h >> 19); h *= 3266489917u;
    h ^= uint32_t(c) * 668265263u;  h = (h << 17) | (h >> 15); h *= 2246822519u;
    h ^= uint32_t(d) * 374761393u;
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
    return float(h >> 8) * (1.0f / 16777216.0f);
}
inline float hash_sym(int64_t a, int64_t b, int64_t c, int64_t d) { // [-1,1)
    return hash01(a, b, c, d) * 2.0f - 1.0f;
}

float smoothstep01(float t) {
    t = std::clamp(t, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// 2D value noise in [-1,1], cell size = coord units (already scaled by caller).
float value_noise_2d(float x, float y, int64_t seed, int64_t time_key, int64_t channel) {
    float ix_f = std::floor(x), iy_f = std::floor(y);
    int64_t ix = int64_t(ix_f), iy = int64_t(iy_f);
    float fx = x - ix_f, fy = y - iy_f;
    float sx = smoothstep01(fx), sy = smoothstep01(fy);
    float v00 = hash_sym(seed, time_key, ix, iy + channel * 7919);
    float v10 = hash_sym(seed, time_key, ix + 1, iy + channel * 7919);
    float v01 = hash_sym(seed, time_key, ix, iy + 1 + channel * 7919);
    float v11 = hash_sym(seed, time_key, ix + 1, iy + 1 + channel * 7919);
    float top = v00 + (v10 - v00) * sx;
    float bot = v01 + (v11 - v01) * sx;
    return top + (bot - top) * sy;
}

float bilinear_channel(const ImageRGBA& img, int c, float x, float y) {
    if (img.empty()) return 0.0f;
    x = std::clamp(x, 0.0f, float(img.width - 1));
    y = std::clamp(y, 0.0f, float(img.height - 1));
    int x0 = int(std::floor(x)), y0 = int(std::floor(y));
    int x1 = std::min(x0 + 1, img.width - 1), y1 = std::min(y0 + 1, img.height - 1);
    float fx = x - float(x0), fy = y - float(y0);
    auto at = [&](int xx, int yy) { return img.data[(size_t(yy) * size_t(img.width) + size_t(xx)) * 4u + size_t(c)]; };
    float top = at(x0, y0) * (1 - fx) + at(x1, y0) * fx;
    float bot = at(x0, y1) * (1 - fx) + at(x1, y1) * fx;
    return clamp_finite(top * (1 - fy) + bot * fy);
}

RGBA bilinear_premul(const ImageRGBA& img, float x, float y) {
    if (img.empty()) return {0,0,0,0};
    x = std::clamp(x, 0.0f, float(img.width - 1));
    y = std::clamp(y, 0.0f, float(img.height - 1));
    int x0 = int(std::floor(x)), y0 = int(std::floor(y));
    int x1 = std::min(x0 + 1, img.width - 1), y1 = std::min(y0 + 1, img.height - 1);
    float fx = x - float(x0), fy = y - float(y0);
    size_t w = size_t(img.width);
    size_t o00 = (size_t(y0)*w+size_t(x0))*4u, o10 = (size_t(y0)*w+size_t(x1))*4u;
    size_t o01 = (size_t(y1)*w+size_t(x0))*4u, o11 = (size_t(y1)*w+size_t(x1))*4u;
    float w00=(1-fx)*(1-fy), w10=fx*(1-fy), w01=(1-fx)*fy, w11=fx*fy;
    RGBA out;
    float* oc[4] = {&out.r,&out.g,&out.b,&out.a};
    for (int c=0;c<4;++c) *oc[c] = clamp_finite(img.data[o00+c]*w00 + img.data[o10+c]*w10 + img.data[o01+c]*w01 + img.data[o11+c]*w11);
    return out;
}

float wrap_angle(float a) {
    while (a > float(kPi)) a -= float(2.0 * kPi);
    while (a < -float(kPi)) a += float(2.0 * kPi);
    return a;
}

} // namespace

// ================= P3-16 FinishFX =================
void render_finish_fx(const ImageRGBA& fg, ImageRGBA& dst, const FinishFXParams& params) {
    const int w = fg.width, h = fg.height;
    dst.width = w; dst.height = h;
    dst.alpha_mode = AlphaMode::Premultiplied;
    const size_t n = (w > 0 && h > 0) ? size_t(w) * size_t(h) : 0;
    if (w <= 0 || h <= 0 || fg.data.size() < n * 4u) {
        dst.data.assign(n * 4u, 0.0f);
        return;
    }
    const bool par = n >= 65536;
    const int mode = std::clamp(params.fx_mode, 0, 4);
    const float amp = std::isfinite(params.amplitude) ? params.amplitude : 0.0f;
    const float shx = std::isfinite(params.shift_x) ? params.shift_x : 0.0f;
    const float shy = std::isfinite(params.shift_y) ? params.shift_y : 0.0f;
    const float amount = clamp01(std::isfinite(params.amount) ? params.amount : 0.0f);
    const float scale = std::max(1.0f, std::isfinite(params.scale) ? params.scale : 16.0f);
    const int64_t seed = int64_t(params.seed);
    const int64_t frame = int64_t(params.frame);

    if (mode >= 3) {
        // Grain / SimplexNoise: purely per-pixel; sanitize inline from fg
        // (raw copy staged only when dst aliases fg).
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
        float* ddata = dst.data.data();
        const float* sdata = src_img->data.data();
        const bool src_premul = (src_img->alpha_mode == AlphaMode::Premultiplied);
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t o = (size_t(y) * size_t(w) + size_t(x)) * 4u;
                float pa = clamp01(sdata[o + 3]);
                float* dp = ddata + o;
                if (pa <= 0.0f) {
                    dp[0] = dp[1] = dp[2] = dp[3] = 0.0f;
                    continue;
                }
                float pr, pg, pb;
                if (src_premul) {
                    pr = std::max(0.0f, finite_or(sdata[o]));
                    pg = std::max(0.0f, finite_or(sdata[o + 1]));
                    pb = std::max(0.0f, finite_or(sdata[o + 2]));
                } else {
                    pr = std::max(0.0f, finite_or(finite_or(sdata[o]) * pa));
                    pg = std::max(0.0f, finite_or(finite_or(sdata[o + 1]) * pa));
                    pb = std::max(0.0f, finite_or(finite_or(sdata[o + 2]) * pa));
                }
                float nn = (mode == 3)
                    ? hash_sym(seed, frame, x, y)
                    : value_noise_2d(float(x) / scale, float(y) / scale, seed, frame, 3);
                float d = amount * nn;
                dp[0] = clamp01(pr + d);
                dp[1] = clamp01(pg + d);
                dp[2] = clamp01(pb + d);
                dp[3] = pa;
            }
        }
        return;
    }

    // Modes 0,1,2: build sanitized premul cur in parallel first.
    thread_local ImageRGBA cur_tl;
    cur_tl.width = w; cur_tl.height = h;
    cur_tl.alpha_mode = AlphaMode::Premultiplied;
    cur_tl.data.resize(n * 4u);
    const float* sdata = fg.data.data();
    const bool src_premul = (fg.alpha_mode == AlphaMode::Premultiplied);
    float* cur_data = cur_tl.data.data();
    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t o = (size_t(y) * size_t(w) + size_t(x)) * 4u;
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

    struct PxF { float r, g, b, a; };
    auto bilinear_premul_cur = [&](float x, float y) -> PxF {
        x = std::clamp(x, 0.0f, float(w - 1));
        y = std::clamp(y, 0.0f, float(h - 1));
        int x0 = int(std::floor(x)), y0 = int(std::floor(y));
        int x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
        float fx = x - float(x0), fy = y - float(y0);
        const float* p00 = cur_data + (size_t(y0) * size_t(w) + size_t(x0)) * 4u;
        const float* p10 = cur_data + (size_t(y0) * size_t(w) + size_t(x1)) * 4u;
        const float* p01 = cur_data + (size_t(y1) * size_t(w) + size_t(x0)) * 4u;
        const float* p11 = cur_data + (size_t(y1) * size_t(w) + size_t(x1)) * 4u;
        float w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy;
        return {clamp_finite(p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11),
                clamp_finite(p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11),
                clamp_finite(p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11),
                clamp_finite(p00[3] * w00 + p10[3] * w10 + p01[3] * w01 + p11[3] * w11)};
    };
    auto bilinear_ch_cur = [&](int c, float x, float y) -> float {
        x = std::clamp(x, 0.0f, float(w - 1));
        y = std::clamp(y, 0.0f, float(h - 1));
        int x0 = int(std::floor(x)), y0 = int(std::floor(y));
        int x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
        float fx = x - float(x0), fy = y - float(y0);
        auto at = [&](int xx, int yy) { return cur_data[(size_t(yy) * size_t(w) + size_t(xx)) * 4u + size_t(c)]; };
        float top = at(x0, y0) * (1 - fx) + at(x1, y0) * fx;
        float bot = at(x0, y1) * (1 - fx) + at(x1, y1) * fx;
        return clamp_finite(top * (1 - fy) + bot * fy);
    };

    if (mode == 0) { // CameraShake: translation + micro-rotation
        float dx = hash_sym(seed, frame, 101, 1) * amp;
        float dy = hash_sym(seed, frame, 102, 2) * amp;
        float ang_deg = hash_sym(seed, frame, 103, 3) * amp * 0.15f;
        float ang = ang_deg * float(kPi) / 180.0f;
        float ca = std::cos(ang), sa = std::sin(ang);
        float cx = float(w - 1) * 0.5f, cy = float(h - 1) * 0.5f;
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t o = (size_t(y) * size_t(w) + size_t(x)) * 4u;
                float rx = float(x) - cx, ry = float(y) - cy;
                float sx = cx + rx * ca - ry * sa + dx;
                float sy = cy + rx * sa + ry * ca + dy;
                PxF s = bilinear_premul_cur(sx, sy);
                float oa = clamp01(s.a);
                float* dp = ddata + o;
                if (oa <= 0.0f) {
                    dp[0] = dp[1] = dp[2] = 0.0f;
                } else {
                    dp[0] = s.r; dp[1] = s.g; dp[2] = s.b;
                }
                dp[3] = oa;
            }
        }
        return;
    }

    if (mode == 1) { // RGBShifter (G and A read directly at integer coords)
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t o = (size_t(y) * size_t(w) + size_t(x)) * 4u;
                float* dp = ddata + o;
                float oa = clamp01(cur_data[o + 3]);
                if (oa <= 0.0f) {
                    dp[0] = dp[1] = dp[2] = dp[3] = 0.0f;
                    continue;
                }
                dp[0] = bilinear_ch_cur(0, float(x) + shx, float(y) + shy);
                dp[1] = cur_data[o + 1];
                dp[2] = bilinear_ch_cur(2, float(x) - shx, float(y) - shy);
                dp[3] = oa;
            }
        }
        return;
    }

    // mode 2: Chroma (radial chromatic aberration; G and A direct)
    {
        float cx = float(w - 1) * 0.5f, cy = float(h - 1) * 0.5f;
        float maxr = std::max(1.0f, 0.5f * std::sqrt(float(w) * float(w) + float(h) * float(h)));
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t o = (size_t(y) * size_t(w) + size_t(x)) * 4u;
                float* dp = ddata + o;
                float oa = clamp01(cur_data[o + 3]);
                if (oa <= 0.0f) {
                    dp[0] = dp[1] = dp[2] = dp[3] = 0.0f;
                    continue;
                }
                float ddx = float(x) - cx, ddy = float(y) - cy;
                float r = std::sqrt(ddx * ddx + ddy * ddy);
                float fall = r / maxr;
                float ox = 0.0f, oy = 0.0f;
                if (r > 1e-6f) { ox = ddx / r * amp * fall; oy = ddy / r * amp * fall; }
                dp[0] = bilinear_ch_cur(0, float(x) + ox, float(y) + oy);
                dp[1] = cur_data[o + 1];
                dp[2] = bilinear_ch_cur(2, float(x) - ox, float(y) - oy);
                dp[3] = oa;
            }
        }
    }
}

// ================= P3-17 ActionLines =================
void render_action_lines(const ImageRGBA& fg, ImageRGBA& dst, const ActionLinesParams& params) {
    const int w = fg.width, h = fg.height;
    dst.width = w; dst.height = h;
    dst.alpha_mode = AlphaMode::Premultiplied;
    const size_t n = (w > 0 && h > 0) ? size_t(w) * size_t(h) : 0;
    if (w <= 0 || h <= 0 || fg.data.size() < n * 4u) {
        dst.data.assign(n * 4u, 0.0f);
        return;
    }
    // Alias-safe source staging in reusable thread_local scratch (the
    // shared setup_dst helper is left untouched for other renderers).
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

    const int mode = std::clamp(params.line_mode, 0, 3);
    const float cx = clamp01(std::isfinite(params.center_x) ? params.center_x : 0.5f) * float(std::max(0, w - 1));
    const float cy = clamp01(std::isfinite(params.center_y) ? params.center_y : 0.5f) * float(std::max(0, h - 1));
    const float ang = (std::isfinite(params.angle_deg) ? params.angle_deg : 0.0f) * float(kPi) / 180.0f;
    const float ca = std::cos(ang), sa = std::sin(ang);
    const float density = std::clamp(std::isfinite(params.density) ? params.density : 1.0f, 0.1f, 5.0f);
    const float inner = clamp01(std::isfinite(params.inner_radius) ? params.inner_radius : 0.25f);
    const float opacity = clamp01(std::isfinite(params.opacity) ? params.opacity : 0.8f);
    const float lr = std::max(0.0f, finite_or(params.line_r));
    const float lg = std::max(0.0f, finite_or(params.line_g));
    const float lb = std::max(0.0f, finite_or(params.line_b));
    const int64_t seed = int64_t(params.seed);

    const float diag = std::sqrt(float(w) * float(w) + float(h) * float(h));
    const float rmax = std::max(1.0f, 0.5f * diag);
    const float r0_base = inner * rmax;

    // Precompute per-line / per-row deterministic parameters once into
    // reusable thread_local vectors.
    struct LineParam { float angle=0, width=0, r_start=0, r_end=0, inten=0; bool on=false; };
    struct RowParam { float line_y=0, width=0, seg_len=0, seg_start=0, inten=0; bool on=false; };
    thread_local std::vector<LineParam> line_params;
    thread_local std::vector<RowParam> row_params;
    int64_t row_min = 0;
    float speed_spacing = std::max(3.0f, 9.0f / density);
    if (mode == 2) {
        int64_t row_max = int64_t(std::floor(diag / speed_spacing)) + 2;
        row_min = -row_max;
        row_params.assign(size_t(row_max - row_min + 1), RowParam{});
        for (int64_t row = row_min; row <= row_max; ++row) {
            RowParam& rp = row_params[size_t(row - row_min)];
            rp.on = hash01(seed, 5001, row, 7) > 0.25f;
            float row_off = (hash01(seed, 5002, row, 8) - 0.5f) * speed_spacing * 0.6f;
            rp.line_y = float(row) * speed_spacing + speed_spacing * 0.5f + row_off;
            rp.width = 1.0f + 1.2f * hash01(seed, 5003, row, 9);
            rp.seg_len = (0.35f + 0.55f * hash01(seed, 5004, row, 10)) * rmax * 2.0f;
            rp.seg_start = -rmax + hash01(seed, 5005, row, 11) * rmax * 0.8f;
            rp.inten = 0.55f + 0.45f * hash01(seed, 5006, row, 12);
        }
    } else {
        int nlines_pre = (mode == 0) ? int(std::lround(64.0f * density))
                         : (mode == 1) ? int(std::lround(48.0f * density))
                                       : int(std::lround(56.0f * density));
        nlines_pre = std::clamp(nlines_pre, 4, 400);
        float sector_pre = float(2.0 * kPi) / float(nlines_pre);
        line_params.assign(size_t(nlines_pre), LineParam{});
        for (int64_t k = 0; k < nlines_pre; ++k) {
            LineParam& lp = line_params[size_t(k)];
            float h_on, h_wid, h_len, h_off, h_int;
            if (mode == 0) {
                h_on = hash01(seed, 6001, k, 1); h_wid = hash01(seed, 6002, k, 2);
                h_len = hash01(seed, 6003, k, 3); h_off = hash01(seed, 6004, k, 4); h_int = hash01(seed, 6005, k, 5);
                lp.angle = -float(kPi) + (float(k) + 0.5f) * sector_pre + (h_off - 0.5f) * sector_pre * 0.7f;
            } else if (mode == 1) {
                h_on = (k % 2 == 0) ? 0.9f : 0.45f; h_wid = hash01(seed, 7002, k, 2);
                h_len = hash01(seed, 7003, k, 3); h_off = 0.5f; h_int = hash01(seed, 7005, k, 5);
                lp.angle = -float(kPi) + (float(k) + 0.5f) * sector_pre;
            } else {
                h_on = hash01(seed, 8001, k, 1); h_wid = hash01(seed, 8002, k, 2);
                h_len = hash01(seed, 8003, k, 3); h_off = hash01(seed, 8004, k, 4); h_int = hash01(seed, 8005, k, 5);
                lp.angle = -float(kPi) + (float(k) + 0.5f) * sector_pre + (h_off - 0.5f) * sector_pre * 0.8f;
            }
            lp.on = h_on > ((mode == 1) ? 0.05f : 0.28f);
            lp.width = (mode == 1 ? 0.9f : 1.3f) + 1.6f * h_wid;
            lp.inten = (mode == 1) ? (0.7f + 0.3f * h_int) : (0.55f + 0.45f * h_int);
            if (mode == 3) {
                float seg = 18.0f + 55.0f * h_len;
                float avail = std::max(1.0f, rmax * 0.95f - r0_base);
                lp.r_start = r0_base + h_len * avail * 0.8f;
                lp.r_end = std::min(rmax * 1.05f, lp.r_start + seg);
            } else {
                lp.r_start = r0_base * (0.85f + 0.3f * h_off);
                if (mode == 1) lp.r_start = std::min(lp.r_start, r0_base * 0.5f);
                lp.r_end = rmax * (0.65f + 0.40f * h_len);
            }
        }
    }

    // Sanitized premul base pixel inline (== sanitized_premul_copy element).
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

    // Outputs are sanitized premul by construction (sanitized base copy, or
    // over-composite of non-negative line colour with clamp01 alpha).
    if (mode == 2) { // SpeedLines: streaks parallel to angle direction (rx axis)
        const RowParam* rp_data = row_params.data();
        const int64_t rp_count = int64_t(row_params.size());
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t o = (size_t(y) * size_t(w) + size_t(x)) * 4u;
                float dx = float(x) - cx, dy = float(y) - cy;
                float rx = dx * ca + dy * sa;
                float ry = -dx * sa + dy * ca;
                float mask = 0.0f;
                int64_t row = int64_t(std::floor(ry / speed_spacing));
                int64_t ridx = row - row_min;
                if (ridx >= 0 && ridx < rp_count) {
                    const RowParam& rp = rp_data[size_t(ridx)];
                    if (rp.on) {
                        float perp = std::abs(ry - rp.line_y);
                        float along = rx - rp.seg_start;
                        if (perp < rp.width && along > 0.0f && along < rp.seg_len) {
                            float across = 1.0f - perp / rp.width;
                            float taper = std::min(1.0f, std::min(along, rp.seg_len - along) / 18.0f);
                            mask = clamp01(across * std::max(0.0f, taper) * rp.inten);
                        }
                    }
                }
                float la = clamp01(mask * opacity);
                RGBA base = base_at(size_t(y) * size_t(w) + size_t(x));
                float* dp = ddata + o;
                if (la <= 0.0f) {
                    dp[0] = base.r; dp[1] = base.g; dp[2] = base.b; dp[3] = base.a;
                } else {
                    float oa = clamp01(base.a * (1.0f - la) + la);
                    dp[0] = std::max(0.0f, finite_or(base.r * (1.0f - la) + lr * la));
                    dp[1] = std::max(0.0f, finite_or(base.g * (1.0f - la) + lg * la));
                    dp[2] = std::max(0.0f, finite_or(base.b * (1.0f - la) + lb * la));
                    dp[3] = oa;
                }
            }
        }
        return;
    }

    const LineParam* lp_data = line_params.data();
    const int lp_count = int(line_params.size());
    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t o = (size_t(y) * size_t(w) + size_t(x)) * 4u;
            float dx = float(x) - cx, dy = float(y) - cy;
            float rx = dx * ca + dy * sa;
            float ry = -dx * sa + dy * ca;
            float mask = 0.0f;
            float r = std::sqrt(rx * rx + ry * ry);
            float theta = std::atan2(ry, rx);
            int nlines = lp_count;
            float t01 = (theta + float(kPi)) / float(2.0 * kPi);
            int64_t k = int64_t(std::floor(t01 * float(nlines)));
            if (k < 0) k = 0; if (k >= nlines) k = nlines - 1;
            const LineParam& lp = lp_data[size_t(k)];
            if (lp.on) {
                float dtheta = std::abs(wrap_angle(theta - lp.angle));
                float cross = dtheta * std::max(r, 1.0f);
                if (r >= lp.r_start && r <= lp.r_end && cross < lp.width * 2.0f) {
                    float across = 1.0f - cross / (lp.width * 2.0f);
                    float along_fade = std::min(1.0f, std::min(r - lp.r_start, lp.r_end - r) / 8.0f);
                    mask = clamp01(across * std::max(0.0f, along_fade) * lp.inten);
                }
            }
            float la = clamp01(mask * opacity);
            RGBA base = base_at(size_t(y) * size_t(w) + size_t(x));
            float* dp = ddata + o;
            if (la <= 0.0f) {
                dp[0] = base.r; dp[1] = base.g; dp[2] = base.b; dp[3] = base.a;
            } else {
                float oa = clamp01(base.a * (1.0f - la) + la);
                dp[0] = std::max(0.0f, finite_or(base.r * (1.0f - la) + lr * la));
                dp[1] = std::max(0.0f, finite_or(base.g * (1.0f - la) + lg * la));
                dp[2] = std::max(0.0f, finite_or(base.b * (1.0f - la) + lb * la));
                dp[3] = oa;
            }
        }
    }
}

// ================= Item205 AnimeMotion =================
void render_anime_motion(const ImageRGBA& fg, ImageRGBA& dst, const AnimeMotionParams& params) {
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

    const int mode = std::clamp(params.motion_mode, 0, 3);
    const float amp = std::max(0.0f, std::isfinite(params.amplitude) ? params.amplitude : 0.0f);
    const float freq = std::max(0.5f, std::isfinite(params.frequency) ? params.frequency : 12.0f);
    const int hold = std::clamp(params.hold_frames, 1, 24);
    const int frame = std::max(0, params.frame);
    const int64_t q = int64_t(frame / hold); // quantized time bucket
    const int64_t seed = int64_t(params.seed);
    const float cx = clamp01(std::isfinite(params.center_x) ? params.center_x : 0.5f) * float(std::max(0, w - 1));
    const float cy = clamp01(std::isfinite(params.center_y) ? params.center_y : 0.5f) * float(std::max(0, h - 1));
    const float cell = std::max(1.0f, freq); // px per noise cell

    float jit_dx = 0.0f, jit_dy = 0.0f;
    if (mode == 3) {
        jit_dx = hash_sym(seed, q, 9101, 1) * amp;
        jit_dy = hash_sym(seed, q, 9102, 2) * amp;
    }

    // Fused bilinear over the sanitized premul buffer (same weights and
    // clamp_finite as bilinear_premul).
    struct PxF { float r, g, b, a; };
    auto bilinear_cur = [&](float x, float y) -> PxF {
        x = std::clamp(x, 0.0f, float(w - 1));
        y = std::clamp(y, 0.0f, float(h - 1));
        int x0 = int(std::floor(x)), y0 = int(std::floor(y));
        int x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
        float fx = x - float(x0), fy = y - float(y0);
        const float* p00 = cur_data + (size_t(y0) * size_t(w) + size_t(x0)) * 4u;
        const float* p10 = cur_data + (size_t(y0) * size_t(w) + size_t(x1)) * 4u;
        const float* p01 = cur_data + (size_t(y1) * size_t(w) + size_t(x0)) * 4u;
        const float* p11 = cur_data + (size_t(y1) * size_t(w) + size_t(x1)) * 4u;
        float w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy;
        return {clamp_finite(p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11),
                clamp_finite(p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11),
                clamp_finite(p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11),
                clamp_finite(p00[3] * w00 + p10[3] * w10 + p01[3] * w01 + p11[3] * w11)};
    };

    // Every mode writes sanitized premul (bilinear of sanitized premul
    // clamped per channel, alpha clamped), so no trailing sanitize pass.
    if (mode == 0) { // LineBoil
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t i = size_t(y) * size_t(w) + size_t(x);
                const size_t o = i * 4u;
                float n1 = value_noise_2d(float(x) / cell, float(y) / cell, seed, q, 0);
                float n2 = value_noise_2d(float(x) / cell, float(y) / cell, seed, q, 1);
                float weight = 1.0f;
                if (params.line_mask_protect) {
                    float a = cur_data[o + 3];
                    float luma = 0.0f;
                    if (a > 1e-7f) {
                        float inv = 1.0f / a;
                        luma = luma_rec709(cur_data[o] * inv, cur_data[o + 1] * inv, cur_data[o + 2] * inv);
                    }
                    weight = (luma < 0.25f) ? 1.0f : 0.12f;
                    if (a <= 0.0f) weight = 0.0f;
                }
                float dx = amp * n1 * weight;
                float dy = amp * n2 * weight;
                PxF s = bilinear_cur(float(x) + dx, float(y) + dy);
                float* dp = ddata + o;
                dp[0] = s.r; dp[1] = s.g; dp[2] = s.b; dp[3] = clamp01(s.a);
            }
        }
        return;
    }
    if (mode == 1) { // HeatHaze: anisotropic, rising (fixed speed 3px/bucket)
        const float rise = float(q) * 3.0f;
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t i = size_t(y) * size_t(w) + size_t(x);
                const size_t o = i * 4u;
                float n1 = value_noise_2d(float(x) / cell, (float(y) - rise) / (cell * 3.0f), seed, q, 2);
                float n2 = value_noise_2d(float(x) / cell, (float(y) - rise) / (cell * 3.0f), seed, q, 3);
                float dx = amp * n1;
                float dy = amp * 0.35f * n2;
                PxF s = bilinear_cur(float(x) + dx, float(y) + dy);
                float* dp = ddata + o;
                dp[0] = s.r; dp[1] = s.g; dp[2] = s.b; dp[3] = clamp01(s.a);
            }
        }
        return;
    }
    if (mode == 2) { // Shockwave (ring constants hoisted out of the loops)
        const float diag = std::sqrt(float(w) * float(w) + float(h) * float(h));
        const float shock_speed_phase = float(q % 8);
        const float ring_r = (0.12f + 0.05f * shock_speed_phase) * diag * 0.5f + 0.18f * diag * 0.5f;
        const float ring_w = std::max(4.0f, 0.045f * diag);
        const float ring_w2 = ring_w * ring_w;
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t i = size_t(y) * size_t(w) + size_t(x);
                const size_t o = i * 4u;
                float ddx = float(x) - cx, ddy = float(y) - cy;
                float r = std::sqrt(ddx * ddx + ddy * ddy);
                float g = std::exp(-((r - ring_r) * (r - ring_r)) / ring_w2);
                float dx = 0.0f, dy = 0.0f;
                if (r > 1e-6f) { dx = ddx / r * amp * g; dy = ddy / r * amp * g; }
                PxF s = bilinear_cur(float(x) + dx, float(y) + dy);
                float* dp = ddata + o;
                dp[0] = s.r; dp[1] = s.g; dp[2] = s.b; dp[3] = clamp01(s.a);
            }
        }
        return;
    }
    // mode == 3: Jitter (single offset per bucket)
    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = size_t(y) * size_t(w) + size_t(x);
            const size_t o = i * 4u;
            PxF s = bilinear_cur(float(x) + jit_dx, float(y) + jit_dy);
            float* dp = ddata + o;
            dp[0] = s.r; dp[1] = s.g; dp[2] = s.b; dp[3] = clamp01(s.a);
        }
    }
}

} // namespace animecomp
