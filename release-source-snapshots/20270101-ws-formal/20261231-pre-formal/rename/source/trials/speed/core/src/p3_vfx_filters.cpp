#include "animecomp/p3_vfx_filters.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace animecomp {
namespace {

constexpr double kPi = 3.14159265358979323846;

float finite_or(float v, float fb = 0.0f) { return std::isfinite(v) ? v : fb; }
float clamp_finite(float v, float lo, float hi, float fb) {
    return std::isfinite(v) ? std::clamp(v, lo, hi) : fb;
}

ImageRGBA sanitized_premul_copy(const ImageRGBA& fg) {
    ImageRGBA out(fg.width, fg.height, AlphaMode::Premultiplied);
    if (fg.empty()) return out;
    for (size_t i = 0; i < fg.pixel_count(); ++i) {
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

// Deterministic hash RNG (same recipe as p3_finish_motion.cpp): pure function
// of integer keys; identical keys -> identical bits on every platform/run.
inline float hash01(int64_t a, int64_t b, int64_t c, int64_t d) {
    uint32_t h = uint32_t(a) * 2654435761u + 0x9e3779b9u;
    h ^= uint32_t(b) * 2246822519u; h = (h << 13) | (h >> 19); h *= 3266489917u;
    h ^= uint32_t(c) * 668265263u;  h = (h << 17) | (h >> 15); h *= 2246822519u;
    h ^= uint32_t(d) * 374761393u;
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
    return float(h >> 8) * (1.0f / 16777216.0f);
}
inline float hash_sym(int64_t a, int64_t b, int64_t c, int64_t d) { return hash01(a, b, c, d) * 2.0f - 1.0f; }

// Premultiplied pixel -> straight RGB (0 when alpha == 0).
inline void straight_rgb(const float* p, float& r, float& g, float& b, float& a) {
    a = clamp01(finite_or(p[3]));
    if (a <= 1e-7f) { r = g = b = 0.0f; a = 0.0f; return; }
    const float inv = 1.0f / a;
    r = finite_or(p[0]) * inv; g = finite_or(p[1]) * inv; b = finite_or(p[2]) * inv;
}
// Write straight RGB + alpha as premultiplied (clamped, hygiene-safe).
inline void put_premul(float* p, float r, float g, float b, float a) {
    a = clamp01(a);
    if (a <= 0.0f) { p[0] = p[1] = p[2] = p[3] = 0.0f; return; }
    p[0] = clamp01(finite_or(r)) * a;
    p[1] = clamp01(finite_or(g)) * a;
    p[2] = clamp01(finite_or(b)) * a;
    p[3] = a;
}

void stamp_disc(std::vector<float>& mask, int w, int h, float cx, float cy, float sig, float amp) {
    if (!(sig > 0.0f) || amp <= 0.0f) return;
    const int rad = std::max(1, int(std::ceil(sig * 2.5f)));
    const int x0 = std::max(0, int(std::floor(cx)) - rad), x1 = std::min(w - 1, int(std::ceil(cx)) + rad);
    const int y0 = std::max(0, int(std::floor(cy)) - rad), y1 = std::min(h - 1, int(std::ceil(cy)) + rad);
    const float inv = 1.0f / std::max(1e-6f, sig * sig);
    for (int y = y0; y <= y1; ++y) {
        for (int x = x0; x <= x1; ++x) {
            const float dx = float(x) - cx, dy = float(y) - cy;
            const float d2 = (dx * dx + dy * dy) * inv;
            if (d2 > 6.25f) continue;
            const float fall = std::max(0.0f, 1.0f - d2 * 0.16f); // (1-d2/6.25), squared below
            mask[size_t(y) * size_t(w) + size_t(x)] += amp * fall * fall;
        }
    }
}

} // namespace

// ================= P3-18 VFX =================
void render_vfx(const ImageRGBA& fg, ImageRGBA& dst, const VFXParams& params) {
    const int w = fg.width, h = fg.height;
    dst.width = w; dst.height = h;
    dst.alpha_mode = AlphaMode::Premultiplied;
    const size_t n = (w > 0 && h > 0) ? size_t(w) * size_t(h) : 0;
    if (w <= 0 || h <= 0 || fg.data.size() < n * 4u) {
        dst.data.assign(n * 4u, 0.0f);
        return;
    }
    // Alias-safe source staging in reusable thread_local scratch (the
    // shared setup_dst/sanitized_premul_copy helpers are left untouched).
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

    const int mode = std::clamp(params.vfx_mode, 0, 3);
    const float cx = clamp01(clamp_finite(params.center_x, 0.0f, 1.0f, 0.5f)) * float(std::max(0, w - 1));
    const float cy = clamp01(clamp_finite(params.center_y, 0.0f, 1.0f, 0.5f)) * float(std::max(0, h - 1));
    const float radius_n = clamp_finite(params.radius, 0.01f, 1.0f, 0.25f);
    const float density = clamp_finite(params.density, 0.1f, 5.0f, 1.0f);
    const float intensity = clamp_finite(params.intensity, 0.0f, 5.0f, 1.0f);
    const float fxr = clamp01(finite_or(params.fx_r));
    const float fxg = clamp01(finite_or(params.fx_g));
    const float fxb = clamp01(finite_or(params.fx_b));
    const int64_t seed = int64_t(params.seed);
    const float mn = float(std::min(w, h));
    const float radius_px = std::max(2.0f, radius_n * mn);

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

    // Composite one pixel from its mask value (already-sanitized output).
    auto compose_at = [&](size_t i, float mask_v) {
        const size_t o = i * 4u;
        float* dp = ddata + o;
        float la = clamp01(mask_v * intensity);
        RGBA base = base_at(i);
        if (params.fx_only) {
            if (la <= 0.0f) { dp[0] = dp[1] = dp[2] = dp[3] = 0.0f; }
            else { dp[0] = fxr * la; dp[1] = fxg * la; dp[2] = fxb * la; dp[3] = la; }
        } else if (la <= 0.0f) {
            dp[0] = base.r; dp[1] = base.g; dp[2] = base.b; dp[3] = base.a;
        } else {
            float oa = clamp01(base.a * (1.0f - la) + la);
            dp[0] = std::max(0.0f, finite_or(base.r * (1.0f - la) + fxr * la));
            dp[1] = std::max(0.0f, finite_or(base.g * (1.0f - la) + fxg * la));
            dp[2] = std::max(0.0f, finite_or(base.b * (1.0f - la) + fxb * la));
            dp[3] = oa;
        }
    };

    if (mode == 1) { // Star: fused per-pixel star loop + compose (no mask buffer)
        struct StarP { float sx, sy, L, cr, sr, amp; int x0, x1, y0, y1; };
        thread_local std::vector<StarP> stars;
        const int nstars = std::clamp(int(std::lround(4.0 + density * 5.0)), 1, 40);
        stars.assign(size_t(nstars), StarP{});
        const float thick = std::max(1.0f, mn * 0.006f);
        const float thick2 = thick * thick;
        const float r2_denom = std::max(1.0f, thick * thick * 4.0f);
        for (int s = 0; s < nstars; ++s) {
            StarP& sp = stars[size_t(s)];
            const float ha = hash01(seed, 201, s, 1);
            float sx, sy;
            if (s == 0) { sx = cx; sy = cy; }
            else {
                const float ang = ha * float(2.0 * kPi);
                const float rr = std::sqrt(hash01(seed, 202, s, 2)) * radius_px * 0.9f;
                sx = cx + std::cos(ang) * rr; sy = cy + std::sin(ang) * rr;
            }
            const float L = std::max(4.0f, radius_px * (0.25f + 0.45f * hash01(seed, 203, s, 3)));
            const float rot = hash01(seed, 204, s, 4) * float(kPi);
            sp.sx = sx; sp.sy = sy; sp.L = L;
            sp.cr = std::cos(rot); sp.sr = std::sin(rot);
            sp.amp = 0.55f + 0.45f * hash01(seed, 205, s, 5);
            const int rad = int(std::ceil(L)) + 2;
            sp.x0 = std::max(0, int(std::floor(sx)) - rad); sp.x1 = std::min(w - 1, int(std::ceil(sx)) + rad);
            sp.y0 = std::max(0, int(std::floor(sy)) - rad); sp.y1 = std::min(h - 1, int(std::ceil(sy)) + rad);
        }
        const StarP* star_data = stars.data();
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                float mask_v = 0.0f;
                for (int s = 0; s < nstars; ++s) {
                    const StarP& sp = star_data[s];
                    if (x < sp.x0 || x > sp.x1 || y < sp.y0 || y > sp.y1) continue;
                    const float dx = float(x) - sp.sx, dy = float(y) - sp.sy;
                    const float u = dx * sp.cr + dy * sp.sr;
                    const float v = -dx * sp.sr + dy * sp.cr;
                    const float au = std::abs(u), av = std::abs(v);
                    float c = 0.0f;
                    if (au < sp.L) c = std::max(c, (1.0f - au / sp.L) * std::exp(-(v * v) / thick2));
                    if (av < sp.L) c = std::max(c, (1.0f - av / sp.L) * std::exp(-(u * u) / thick2));
                    const float d45 = (au + av) * 0.70710678f;
                    const float w45 = std::abs(u - v) * 0.70710678f;
                    const float w45b = std::abs(u + v) * 0.70710678f;
                    if (d45 < sp.L * 0.7f) {
                        c = std::max(c, 0.55f * (1.0f - d45 / (sp.L * 0.7f)) * std::exp(-(w45 * w45) / thick2));
                        c = std::max(c, 0.55f * (1.0f - d45 / (sp.L * 0.7f)) * std::exp(-(w45b * w45b) / thick2));
                    }
                    const float r2 = dx * dx + dy * dy;
                    c += 0.8f * std::exp(-r2 / r2_denom);
                    if (c > 0.0f) mask_v += sp.amp * c;
                }
                compose_at(size_t(y) * size_t(w) + size_t(x), mask_v);
            }
        }
        return;
    }

    // Modes 0, 2, 3 build the mask buffer first (thread_local, heap-held
    // so OpenMP workers share it).
    thread_local std::vector<float>* mask_hp = new std::vector<float>();
    std::vector<float>& mask = *mask_hp;
    mask.assign(n, 0.0f);

    if (mode == 0) { // Sputtering: deterministic ink splatter particles around centre
        const double area_scale = double(w) * double(h) / (128.0 * 128.0);
        int nn = int(std::lround(320.0 * density * std::max(1.0, area_scale)));
        nn = std::clamp(nn, 16, 120000);
        for (int i = 0; i < nn; ++i) {
            const float ha = hash01(seed, 101, i, 1);
            const float hr = std::sqrt(hash01(seed, 102, i, 2));
            const float ang = ha * float(2.0 * kPi);
            const float rr = hr * radius_px;
            const float px = cx + std::cos(ang) * rr;
            const float py = cy + std::sin(ang) * rr;
            const float sig = (0.8f + 2.6f * hash01(seed, 103, i, 3)) * std::clamp(mn / 256.0f, 0.6f, 1.4f);
            const float amp = 0.35f + 0.65f * hash01(seed, 104, i, 4);
            stamp_disc(mask, w, h, px, py, sig, amp);
        }
    } else if (mode == 2) { // Lightning: jittered polyline arc + branches + glow, seeded
        const float base_ang = hash01(seed, 301, 1, 1) * float(2.0 * kPi);
        const float dirx = std::cos(base_ang), diry = std::sin(base_ang);
        const float perpx = -diry, perpy = dirx;
        const float len = radius_px * 2.0f;
        const int steps = 28;
        std::vector<float> lx(size_t(steps + 1)), ly(size_t(steps + 1));
        for (int i = 0; i <= steps; ++i) {
            const float t = float(i) / float(steps);
            const float jitter = (i == 0 || i == steps) ? 0.0f : hash_sym(seed, 302, i, 2) * radius_px * 0.28f * std::sin(float(kPi) * t);
            lx[size_t(i)] = cx + dirx * (t - 0.5f) * len + perpx * jitter;
            ly[size_t(i)] = cy + diry * (t - 0.5f) * len + perpy * jitter;
        }
        auto draw_polyline = [&](const std::vector<float>& px, const std::vector<float>& py, float amp, float core_sig, float glow_sig) {
            for (size_t i = 1; i < px.size(); ++i) {
                const float ax = px[i - 1], ay = py[i - 1], bx = px[i], by = py[i];
                const float seg = std::hypot(bx - ax, by - ay);
                const int cnt = std::max(1, int(std::ceil(seg * 2.0f)));
                for (int k = 0; k <= cnt; ++k) {
                    const float t = float(k) / float(cnt);
                    const float sx = ax + (bx - ax) * t, sy = ay + (by - ay) * t;
                    stamp_disc(mask, w, h, sx, sy, glow_sig, amp * 0.35f); // glow
                    stamp_disc(mask, w, h, sx, sy, core_sig, amp);         // core
                }
            }
        };
        const float core_sig = std::max(0.7f, mn * 0.004f);
        const float glow_sig = std::max(2.0f, mn * 0.018f);
        draw_polyline(lx, ly, 1.0f, core_sig, glow_sig);
        const int nbranch = std::clamp(int(std::lround(1.0 + density * 1.5)), 1, 10);
        for (int b = 0; b < nbranch; ++b) {
            const int anchor = 4 + int(hash01(seed, 303, b, 3) * float(steps - 8));
            const float ang = base_ang + (hash01(seed, 304, b, 4) - 0.5f) * 2.4f + (hash01(seed, 305, b, 5) > 0.5f ? 0.9f : -0.9f);
            const float blen = radius_px * (0.3f + 0.5f * hash01(seed, 306, b, 6));
            const int bs = 8;
            std::vector<float> bx(size_t(bs + 1)), by(size_t(bs + 1));
            for (int i = 0; i <= bs; ++i) {
                const float t = float(i) / float(bs);
                const float jit = hash_sym(seed, 307 + b, i, 7) * radius_px * 0.08f;
                bx[size_t(i)] = lx[size_t(anchor)] + std::cos(ang) * blen * t - std::sin(ang) * jit;
                by[size_t(i)] = ly[size_t(anchor)] + std::sin(ang) * blen * t + std::cos(ang) * jit;
            }
            draw_polyline(bx, by, 0.75f, core_sig, glow_sig * 0.7f);
        }
    } else { // MuzzleFlash: radial spikes + central flash around centre
        const int nspike = std::clamp(int(std::lround(7.0 + density * 3.0)), 3, 32);
        struct Spike { float ang, len, wid, amp; };
        thread_local std::vector<Spike> spikes;
        spikes.assign(size_t(nspike), Spike{});
        for (int i = 0; i < nspike; ++i) {
            Spike& sp = spikes[size_t(i)];
            sp.ang = float(2.0 * kPi) * float(i) / float(nspike) + hash_sym(seed, 401, i, 1) * 0.35f;
            sp.len = radius_px * (0.45f + 0.55f * hash01(seed, 402, i, 2));
            sp.wid = 0.10f + 0.20f * hash01(seed, 403, i, 3);
            sp.amp = 0.6f + 0.4f * hash01(seed, 404, i, 4);
        }
        const int rad = int(std::ceil(radius_px)) + 2;
        const int x0 = std::max(0, int(std::floor(cx)) - rad), x1 = std::min(w - 1, int(std::ceil(cx)) + rad);
        const int y0 = std::max(0, int(std::floor(cy)) - rad), y1 = std::min(h - 1, int(std::ceil(cy)) + rad);
        const float glow_denom = std::max(1.0f, (radius_px * 0.22f) * (radius_px * 0.22f));
        const Spike* spike_data = spikes.data();
        float* mask_data = mask.data();
        #pragma omp parallel for schedule(static) if(par)
        for (int y = y0; y <= y1; ++y) {
            for (int x = x0; x <= x1; ++x) {
                const float dx = float(x) - cx, dy = float(y) - cy;
                const float r = std::sqrt(dx * dx + dy * dy);
                float c = std::exp(-(r * r) / glow_denom);
                if (r > 1e-4f) {
                    const float ang = std::atan2(dy, dx);
                    float best = 0.0f;
                    for (int i = 0; i < nspike; ++i) {
                        const Spike& sp = spike_data[i];
                        float d = ang - sp.ang;
                        while (d > float(kPi)) d -= float(2.0 * kPi);
                        while (d < -float(kPi)) d += float(2.0 * kPi);
                        const float ad = std::abs(d);
                        if (ad < sp.wid && r < sp.len) {
                            const float across = 1.0f - ad / sp.wid;
                            const float along = 1.0f - r / sp.len;
                            best = std::max(best, across * along * sp.amp);
                        }
                    }
                    c = std::max(c, best);
                }
                if (c > 0.0f) mask_data[size_t(y) * size_t(w) + size_t(x)] += c;
            }
        }
    }

    // Composite mask over base (or fx-only), parallel over rows.
    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = size_t(y) * size_t(w) + size_t(x);
            compose_at(i, mask[i]);
        }
    }
}

// ================= P3-19 Utility Filters =================
void render_utility_filter(const ImageRGBA& fg, ImageRGBA& dst, const UtilityFilterParams& params) {
    const int w = fg.width, h = fg.height;
    const size_t pix = (w > 0 && h > 0) ? size_t(w) * size_t(h) : 0;
    dst.width = w; dst.height = h;
    dst.alpha_mode = AlphaMode::Premultiplied;
    dst.data.resize(pix * 4u);
    if (pix == 0) return;
    if (fg.data.size() < pix * 4u) { // inconsistent input: zero output (legacy setup_dst semantics)
        std::fill(dst.data.begin(), dst.data.end(), 0.0f);
        return;
    }

    // Aliasing guard: if dst aliases fg, stage fg in reusable scratch first.
    thread_local ImageRGBA alias_scratch;
    const ImageRGBA* srcp = &fg;
    if (&dst == &fg) {
        alias_scratch.width = w; alias_scratch.height = h;
        alias_scratch.alpha_mode = fg.alpha_mode;
        alias_scratch.data.resize(pix * 4u);
        std::memcpy(alias_scratch.data.data(), fg.data.data(), pix * 4u * sizeof(float));
        srcp = &alias_scratch;
    }
    const ImageRGBA& src = *srcp;
    const float* sdata = src.data.data();
    const bool src_premul = (src.alpha_mode == AlphaMode::Premultiplied);
    float* ddata = dst.data.data();

    // On-the-fly sanitized premul pixel (== sanitized_premul_copy element):
    // to_premultiplied, then max(0,finite) RGB, zero when clamped a <= 0.
    struct Px { float r, g, b, a; };
    auto sanitize_at = [&](size_t i) -> Px {
        const float* p = sdata + i * 4u;
        float pa = clamp01(p[3]);
        if (pa <= 0.0f) return {0.0f, 0.0f, 0.0f, 0.0f};
        float pr, pg, pb;
        if (src_premul) {
            pr = std::max(0.0f, finite_or(p[0]));
            pg = std::max(0.0f, finite_or(p[1]));
            pb = std::max(0.0f, finite_or(p[2]));
        } else {
            pr = std::max(0.0f, finite_or(finite_or(p[0]) * pa));
            pg = std::max(0.0f, finite_or(finite_or(p[1]) * pa));
            pb = std::max(0.0f, finite_or(finite_or(p[2]) * pa));
        }
        return {pr, pg, pb, pa};
    };
    // Sanitized straight pixel (== straight_rgb over the sanitized pixel):
    // alpha collapses to 0 at or below 1e-7, channels via * (1/a).
    auto straight_at = [&](int x, int y) -> Px {
        const int cx = std::clamp(x, 0, w - 1), cy = std::clamp(y, 0, h - 1);
        Px pm = sanitize_at(size_t(cy) * size_t(w) + size_t(cx));
        if (pm.a <= 1e-7f) return {0.0f, 0.0f, 0.0f, 0.0f};
        const float inv = 1.0f / pm.a;
        return {finite_or(pm.r) * inv, finite_or(pm.g) * inv, finite_or(pm.b) * inv, pm.a};
    };

    const int mode = std::clamp(params.filter_mode, 0, 11);
    const float sxf = clamp_finite(params.seed_x, 0.0f, 1.0f, 0.5f) * float(std::max(0, w - 1));
    const float syf = clamp_finite(params.seed_y, 0.0f, 1.0f, 0.5f) * float(std::max(0, h - 1));
    const int seed_ix = std::clamp(int(std::lround(sxf)), 0, w - 1);
    const int seed_iy = std::clamp(int(std::lround(syf)), 0, h - 1);
    const float tolerance = clamp_finite(params.tolerance, 0.0f, 1.0f, 0.1f);
    const float amount = clamp_finite(params.amount, -10.0f, 10.0f, 1.0f);
    const int block = std::clamp(params.block_size, 1, 128);
    const int levels = std::clamp(params.levels, 2, 64);
    const float fr = clamp01(finite_or(params.fill_r));
    const float fgcol = clamp01(finite_or(params.fill_g));
    const float fb = clamp01(finite_or(params.fill_b));
    const int64_t seed = int64_t(params.seed);
    // Every write below goes through put_premul (or copies an already
    // sanitized premul pixel / mosaic mean), so the legacy trailing
    // sanitize_premul_image pass is a no-op and is omitted.

    if (mode == 0) { // FloodFill: scanline horizontal-span fill, 4-connected region
        Px seed_st = straight_at(seed_ix, seed_iy);
        const float sr = seed_st.r, sg = seed_st.g, sb = seed_st.b;
        const float thr_dist = tolerance * 1.7320508f;
        const float tol2 = thr_dist * thr_dist;
        auto dist_ok = [&](int x, int y) -> bool {
            Px c = straight_at(x, y);
            const float dr = c.r - sr, dg = c.g - sg, db = c.b - sb;
            return dr * dr + dg * dg + db * db <= tol2;
        };
        struct Span { int y, x0, x1; };
        // Heap-held behind a calling-thread thread_local pointer: the
        // buffer itself is shared read-only with OpenMP workers (a plain
        // thread_local vector would give each worker its own empty copy).
        thread_local std::vector<uint8_t>* seen_hp = new std::vector<uint8_t>();
        std::vector<uint8_t>& seen = *seen_hp;
        thread_local std::vector<Span> stack;
        seen.assign(pix, uint8_t(0));
        stack.clear();
        // Seed pixel is always in the region (distance 0 to itself), as in BFS.
        seen[size_t(seed_iy) * size_t(w) + size_t(seed_ix)] = 1;
        stack.push_back({seed_iy, seed_ix, seed_ix});
        while (!stack.empty()) {
            Span sp = stack.back(); stack.pop_back();
            const int y = sp.y;
            int xl = sp.x0, xr = sp.x1;
            while (xl - 1 >= 0 && !seen[size_t(y) * size_t(w) + size_t(xl - 1)] && dist_ok(xl - 1, y)) {
                --xl; seen[size_t(y) * size_t(w) + size_t(xl)] = 1;
            }
            while (xr + 1 < w && !seen[size_t(y) * size_t(w) + size_t(xr + 1)] && dist_ok(xr + 1, y)) {
                ++xr; seen[size_t(y) * size_t(w) + size_t(xr)] = 1;
            }
            for (int ny = y - 1; ny <= y + 1; ny += 2) {
                if (ny < 0 || ny >= h) continue;
                int x = xl;
                while (x <= xr) {
                    if (seen[size_t(ny) * size_t(w) + size_t(x)] || !dist_ok(x, ny)) { ++x; continue; }
                    int rx0 = x;
                    while (x <= xr && !seen[size_t(ny) * size_t(w) + size_t(x)] && dist_ok(x, ny)) {
                        seen[size_t(ny) * size_t(w) + size_t(x)] = 1;
                        ++x;
                    }
                    stack.push_back({ny, rx0, x - 1});
                }
            }
        }
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t i = size_t(y) * size_t(w) + size_t(x);
                const size_t o = i * 4u;
                if (seen[i]) {
                    Px pm = sanitize_at(i);
                    put_premul(&ddata[o], fr, fgcol, fb, pm.a);
                } else {
                    Px pm = sanitize_at(i);
                    ddata[o] = pm.r; ddata[o + 1] = pm.g; ddata[o + 2] = pm.b; ddata[o + 3] = pm.a;
                }
            }
        }
        return;
    }

    if (mode == 5 || mode == 6) { // Mosaic / RandomMosaic (premul block averages)
        struct Rect { int x0, y0, x1, y1; };
        thread_local std::vector<Rect>* cells_hp = new std::vector<Rect>();
        std::vector<Rect>& cells = *cells_hp;
        cells.clear();
        if (mode == 5) {
            for (int y = 0; y < h; y += block)
                for (int x = 0; x < w; x += block)
                    cells.push_back({x, y, std::min(w, x + block), std::min(h, y + block)});
        } else {
            int y = 0;
            int64_t row = 0;
            while (y < h) {
                const int rh = std::clamp(int(1.0f + hash01(seed, 501, row, 1) * float(block) * 1.5f), 1, std::max(1, h - y));
                int x = 0;
                int64_t col = 0;
                while (x < w) {
                    const int cw = std::clamp(int(1.0f + hash01(seed, 502 + row, col, 2) * float(block) * 1.5f), 1, std::max(1, w - x));
                    cells.push_back({x, y, std::min(w, x + cw), std::min(h, y + rh)});
                    x += cw; ++col;
                }
                y += rh; ++row;
            }
        }
        #pragma omp parallel for schedule(dynamic, 32)
        for (int ci = 0; ci < int(cells.size()); ++ci) {
            const Rect& c = cells[ci];
            double sr = 0, sg = 0, sb = 0, sa = 0;
            const int cnt = (c.x1 - c.x0) * (c.y1 - c.y0);
            if (cnt <= 0) continue;
            for (int y = c.y0; y < c.y1; ++y) {
                for (int x = c.x0; x < c.x1; ++x) {
                    Px pm = sanitize_at(size_t(y) * size_t(w) + size_t(x));
                    sr += pm.r; sg += pm.g; sb += pm.b; sa += pm.a;
                }
            }
            const float mr = float(sr / cnt), mg = float(sg / cnt), mb = float(sb / cnt), ma = clamp01(float(sa / cnt));
            for (int y = c.y0; y < c.y1; ++y) {
                for (int x = c.x0; x < c.x1; ++x) {
                    const size_t o = (size_t(y) * size_t(w) + size_t(x)) * 4u;
                    if (ma <= 0.0f) { ddata[o] = ddata[o + 1] = ddata[o + 2] = ddata[o + 3] = 0.0f; }
                    else {
                        ddata[o] = std::max(0.0f, mr); ddata[o + 1] = std::max(0.0f, mg);
                        ddata[o + 2] = std::max(0.0f, mb); ddata[o + 3] = ma;
                    }
                }
            }
        }
        return;
    }

    if (mode == 1) { // Emboss: directional 3x3 on straight channels, neighbors inline
        const float k = amount * 0.25f;
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t o = (size_t(y) * size_t(w) + size_t(x)) * 4u;
                Px c = straight_at(x, y);
                if (c.a <= 0.0f) { ddata[o] = ddata[o + 1] = ddata[o + 2] = ddata[o + 3] = 0.0f; continue; }
                Px nw = straight_at(x - 1, y - 1);
                Px n = straight_at(x, y - 1);
                Px west = straight_at(x - 1, y);
                Px s = straight_at(x, y + 1);
                Px e = straight_at(x + 1, y);
                Px se = straight_at(x + 1, y + 1);
                const float out_r = 0.5f + k * ((se.r + s.r + e.r) - (nw.r + n.r + west.r));
                const float out_g = 0.5f + k * ((se.g + s.g + e.g) - (nw.g + n.g + west.g));
                const float out_b = 0.5f + k * ((se.b + s.b + e.b) - (nw.b + n.b + west.b));
                put_premul(&ddata[o], out_r, out_g, out_b, c.a);
            }
        }
        return;
    }

    if (mode == 10) { // ColorSampler: seed colour over whole image (alpha shape kept)
        Px ss = straight_at(seed_ix, seed_iy);
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t o = (size_t(y) * size_t(w) + size_t(x)) * 4u;
                Px pm = sanitize_at(size_t(y) * size_t(w) + size_t(x));
                put_premul(&ddata[o], ss.r, ss.g, ss.b, pm.a);
            }
        }
        return;
    }

    // Remaining per-pixel straight-space modes, switch hoisted per mode.
    if (mode == 2) { // Gradient: horizontal linear blend toward fillColor
        const float ka = clamp01(amount);
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t o = (size_t(y) * size_t(w) + size_t(x)) * 4u;
                Px c = straight_at(x, y);
                if (c.a <= 0.0f) { ddata[o] = ddata[o + 1] = ddata[o + 2] = ddata[o + 3] = 0.0f; continue; }
                const float t = (w > 1) ? float(x) / float(w - 1) : 0.0f;
                const float k = ka * t;
                put_premul(&ddata[o], c.r + (fr - c.r) * k, c.g + (fgcol - c.g) * k, c.b + (fb - c.b) * k, c.a);
            }
        }
        return;
    }
    if (mode == 3) { // Hyperbolic contrast via tanh curve
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t o = (size_t(y) * size_t(w) + size_t(x)) * 4u;
                Px c = straight_at(x, y);
                if (c.a <= 0.0f) { ddata[o] = ddata[o + 1] = ddata[o + 2] = ddata[o + 3] = 0.0f; continue; }
                auto hyp = [&](float v) { return 0.5f + 0.5f * std::tanh(2.0f * amount * (std::clamp(v, 0.0f, 1.0f) - 0.5f)); };
                put_premul(&ddata[o], hyp(c.r), hyp(c.g), hyp(c.b), c.a);
            }
        }
        return;
    }
    if (mode == 4) { // LogicGray: Rec.709 luma
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t o = (size_t(y) * size_t(w) + size_t(x)) * 4u;
                Px c = straight_at(x, y);
                if (c.a <= 0.0f) { ddata[o] = ddata[o + 1] = ddata[o + 2] = ddata[o + 3] = 0.0f; continue; }
                const float l = luma_rec709(c.r, c.g, c.b);
                put_premul(&ddata[o], l, l, l, c.a);
            }
        }
        return;
    }
    if (mode == 7) { // Mult: straight *= fillColor * amount
        const float m = std::max(0.0f, finite_or(amount));
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t o = (size_t(y) * size_t(w) + size_t(x)) * 4u;
                Px c = straight_at(x, y);
                if (c.a <= 0.0f) { ddata[o] = ddata[o + 1] = ddata[o + 2] = ddata[o + 3] = 0.0f; continue; }
                put_premul(&ddata[o], c.r * fr * m, c.g * fgcol * m, c.b * fb * m, c.a);
            }
        }
        return;
    }
    if (mode == 8) { // Posterization
        const float inv_levels = 1.0f / float(std::max(1, levels - 1));
        const float lv = float(levels - 1);
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t o = (size_t(y) * size_t(w) + size_t(x)) * 4u;
                Px c = straight_at(x, y);
                if (c.a <= 0.0f) { ddata[o] = ddata[o + 1] = ddata[o + 2] = ddata[o + 3] = 0.0f; continue; }
                auto post = [&](float v) { return std::floor(clamp01(v) * lv + 0.5f) * inv_levels; };
                put_premul(&ddata[o], post(c.r), post(c.g), post(c.b), c.a);
            }
        }
        return;
    }
    if (mode == 9) { // Threshold: luma vs tolerance
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t o = (size_t(y) * size_t(w) + size_t(x)) * 4u;
                Px c = straight_at(x, y);
                if (c.a <= 0.0f) { ddata[o] = ddata[o + 1] = ddata[o + 2] = ddata[o + 3] = 0.0f; continue; }
                const float v = (luma_rec709(c.r, c.g, c.b) >= tolerance) ? 1.0f : 0.0f;
                put_premul(&ddata[o], v, v, v, c.a);
            }
        }
        return;
    }
    // mode == 11: ColorSpaceInvert: 1 - straight rgb
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t o = (size_t(y) * size_t(w) + size_t(x)) * 4u;
            Px c = straight_at(x, y);
            if (c.a <= 0.0f) { ddata[o] = ddata[o + 1] = ddata[o + 2] = ddata[o + 3] = 0.0f; continue; }
            put_premul(&ddata[o], 1.0f - clamp01(c.r), 1.0f - clamp01(c.g), 1.0f - clamp01(c.b), c.a);
        }
    }
}

} // namespace animecomp
