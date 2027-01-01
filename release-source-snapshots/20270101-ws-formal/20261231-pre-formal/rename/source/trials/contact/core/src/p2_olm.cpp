#include "animecomp/p2_olm.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

namespace animecomp {
namespace {

float finite_or(float v, float fallback = 0.0f) { return std::isfinite(v) ? v : fallback; }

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
        out.data[o] = pm.r; out.data[o+1] = pm.g; out.data[o+2] = pm.b; out.data[o+3] = pm.a;
    }
    return out;
}

void setup_dst(const ImageRGBA& src, ImageRGBA& dst) {
    dst.width = src.width; dst.height = src.height;
    dst.alpha_mode = AlphaMode::Premultiplied;
    dst.data.assign(src.pixel_count() * 4u, 0.0f);
}

RGBA premul_at(const ImageRGBA& img, int x, int y) {
    x = std::clamp(x, 0, std::max(0, img.width - 1));
    y = std::clamp(y, 0, std::max(0, img.height - 1));
    size_t o = (size_t(y) * size_t(img.width) + size_t(x)) * 4u;
    return {img.data[o], img.data[o+1], img.data[o+2], img.data[o+3]};
}

float edge_metric(const RGBA& a_pm, const RGBA& b_pm, bool alpha_aware) {
    RGBA a = to_straight(a_pm, AlphaMode::Premultiplied);
    RGBA b = to_straight(b_pm, AlphaMode::Premultiplied);
    float la = luma_rec709(finite_or(a.r), finite_or(a.g), finite_or(a.b));
    float lb = luma_rec709(finite_or(b.r), finite_or(b.g), finite_or(b.b));
    float m = std::abs(la - lb);
    // Also catch isoluminant chroma steps moderately: max channel diff scaled.
    float md = std::max({std::abs(finite_or(a.r)-finite_or(b.r)),
                          std::abs(finite_or(a.g)-finite_or(b.g)),
                          std::abs(finite_or(a.b)-finite_or(b.b))});
    m = std::max(m, 0.5f * md);
    if (alpha_aware) m = std::max(m, std::abs(clamp01(a_pm.a) - clamp01(b_pm.a)));
    return finite_or(m, 0.0f);
}

struct PxF { float r, g, b, a; };

// Sanitized premul pixel (== sanitized_premul_copy element) read inline
// from raw ImageRGBA storage, honouring the source alpha mode.
inline PxF sanitize_px(const float* data, bool premul_mode, size_t idx) {
    const float* pp = data + idx * 4u;
    float pa = clamp01(pp[3]);
    if (pa <= 0.0f) return {0.0f, 0.0f, 0.0f, 0.0f};
    if (premul_mode) {
        return {std::max(0.0f, finite_or(pp[0])), std::max(0.0f, finite_or(pp[1])),
                std::max(0.0f, finite_or(pp[2])), pa};
    }
    return {std::max(0.0f, finite_or(finite_or(pp[0]) * pa)),
            std::max(0.0f, finite_or(finite_or(pp[1]) * pa)),
            std::max(0.0f, finite_or(finite_or(pp[2]) * pa)), pa};
}

// Fused 4-channel bilinear over sanitized premul pixels (one neighbor load
// set for all channels; per-channel float ops identical to the former
// per-channel bilinear_channel calls). Coords clamped to image bounds.
inline PxF bilinear_rgba_sanitized(const float* data, bool premul_mode, int iw, int ih,
                                   float x, float y) {
    x = std::clamp(x, 0.0f, float(iw - 1));
    y = std::clamp(y, 0.0f, float(ih - 1));
    int x0 = int(std::floor(x)), y0 = int(std::floor(y));
    int x1 = std::min(x0 + 1, iw - 1), y1 = std::min(y0 + 1, ih - 1);
    float fx = x - float(x0), fy = y - float(y0);
    PxF p00 = sanitize_px(data, premul_mode, size_t(y0) * size_t(iw) + size_t(x0));
    PxF p10 = sanitize_px(data, premul_mode, size_t(y0) * size_t(iw) + size_t(x1));
    PxF p01 = sanitize_px(data, premul_mode, size_t(y1) * size_t(iw) + size_t(x0));
    PxF p11 = sanitize_px(data, premul_mode, size_t(y1) * size_t(iw) + size_t(x1));
    auto mix = [&](float a00, float a10, float a01, float a11) {
        float top = a00 * (1 - fx) + a10 * fx;
        float bot = a01 * (1 - fx) + a11 * fx;
        return top * (1 - fy) + bot * fy;
    };
    return {mix(p00.r, p10.r, p01.r, p11.r), mix(p00.g, p10.g, p01.g, p11.g),
            mix(p00.b, p10.b, p01.b, p11.b), mix(p00.a, p10.a, p01.a, p11.a)};
}

} // namespace

void render_anime_smoother(const ImageRGBA& fg, ImageRGBA& dst, const AnimeSmootherParams& params) {
    const int w = fg.width, h = fg.height;
    dst.width = w; dst.height = h;
    dst.alpha_mode = AlphaMode::Premultiplied;
    const size_t pix = (w > 0 && h > 0) ? size_t(w) * size_t(h) : 0;
    dst.data.resize(pix * 4u);
    if (pix == 0 || fg.data.size() < pix * 4u) return;

    const float strength_raw = finite_or(params.strength, 0.0f);
    const bool fg_premul = (fg.alpha_mode == AlphaMode::Premultiplied);

    // Reusable per-thread scratch, heap-allocated behind raw pointers and
    // never freed at thread exit (trivially destructible holder): zero
    // per-frame malloc/free in steady state, exit-safe under host unload.
    struct Scratch {
        float* cur = nullptr;    // sanitized premul RGBA float[pix*4]
        float* str = nullptr;    // straight RGB + luma float[pix*4]
        uint8_t* hedge = nullptr; // uint8_t[pix]
        uint8_t* vedge = nullptr; // uint8_t[pix]
        size_t cap_pix = 0;
    };
    thread_local Scratch scratch;
    if (scratch.cap_pix < pix) {
        delete[] scratch.cur; delete[] scratch.str;
        delete[] scratch.hedge; delete[] scratch.vedge;
        scratch.cur = new float[pix * 4u];
        scratch.str = new float[pix * 4u];
        scratch.hedge = new uint8_t[pix];
        scratch.vedge = new uint8_t[pix];
        scratch.cap_pix = pix;
    }
    float* cur = scratch.cur;
    float* str = scratch.str;

    // Pass 1: sanitize fg -> cur AND precompute straight RGB + luma once.
    // Exact reproductions: to_premultiplied() then max(0,finite) on RGB,
    // zero when clamped alpha <= 0; straight = to_straight(cur) with
    // non-finite channels mapped to 0 before luma (as in edge_metric).
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        const float* frow = fg.data.data() + size_t(y) * size_t(w) * 4u;
        float* crow = cur + size_t(y) * size_t(w) * 4u;
        float* srow = str + size_t(y) * size_t(w) * 4u;
        for (int x = 0; x < w; ++x) {
            size_t o = size_t(x) * 4u;
            float pa = clamp01(frow[o + 3]);
            float pr = 0.0f, pg = 0.0f, pb = 0.0f;
            if (pa > 0.0f) {
                if (fg_premul) {
                    pr = std::max(0.0f, finite_or(frow[o]));
                    pg = std::max(0.0f, finite_or(frow[o + 1]));
                    pb = std::max(0.0f, finite_or(frow[o + 2]));
                } else {
                    pr = std::max(0.0f, finite_or(frow[o]) * pa);
                    pg = std::max(0.0f, finite_or(frow[o + 1]) * pa);
                    pb = std::max(0.0f, finite_or(frow[o + 2]) * pa);
                }
            } else {
                pa = 0.0f;
            }
            crow[o] = pr; crow[o + 1] = pg; crow[o + 2] = pb; crow[o + 3] = pa;
            float sr = 0.0f, sg = 0.0f, sb = 0.0f;
            if (pa > 1e-7f) {
                float inv = 1.0f / pa;
                sr = finite_or(pr * inv);
                sg = finite_or(pg * inv);
                sb = finite_or(pb * inv);
            }
            srow[o] = sr; srow[o + 1] = sg; srow[o + 2] = sb;
            srow[o + 3] = luma_rec709(sr, sg, sb);
        }
    }

    if (strength_raw <= 0.0f) {
        // cur is already sanitize_premul_image-clean; plain copy into dst.
        std::memcpy(dst.data.data(), cur, pix * 4u * sizeof(float));
        return;
    }
    const float strength = clamp01(strength_raw);
    float thr = finite_or(params.edge_threshold, 0.08f);
    if (!std::isfinite(thr)) thr = 0.08f;
    thr = std::clamp(thr, 0.0f, 1.0f);
    const int search = std::clamp(params.search_length, 1, 64);
    const bool alpha_aware = params.alpha_aware;
    uint8_t* hedge = scratch.hedge;
    uint8_t* vedge = scratch.vedge;
    const float inv_strength = 1.0f - strength;

    // Pass 2: edge flags once per adjacent pair, from precomputed straight
    // RGB/luma and cur alpha. Metric identical to edge_metric().
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        size_t row = size_t(y) * size_t(w);
        for (int x = 0; x < w; ++x) {
            size_t i = row + size_t(x);
            size_t so = i * 4u;
            if (x + 1 < w) {
                float m = std::abs(str[so + 3] - str[so + 4 + 3]);
                float md = std::max({std::abs(str[so] - str[so + 4]),
                                      std::abs(str[so + 1] - str[so + 4 + 1]),
                                      std::abs(str[so + 2] - str[so + 4 + 2])});
                m = std::max(m, 0.5f * md);
                if (alpha_aware) m = std::max(m, std::abs(clamp01(cur[so + 3]) - clamp01(cur[so + 4 + 3])));
                hedge[i] = (finite_or(m, 0.0f) >= thr) ? uint8_t(1) : uint8_t(0);
            } else {
                hedge[i] = 0;
            }
            if (y + 1 < h) {
                size_t so2 = so + size_t(w) * 4u;
                float m = std::abs(str[so + 3] - str[so2 + 3]);
                float md = std::max({std::abs(str[so] - str[so2]),
                                      std::abs(str[so + 1] - str[so2 + 1]),
                                      std::abs(str[so + 2] - str[so2 + 2])});
                m = std::max(m, 0.5f * md);
                if (alpha_aware) m = std::max(m, std::abs(clamp01(cur[so + 3]) - clamp01(cur[so2 + 3])));
                vedge[i] = (finite_or(m, 0.0f) >= thr) ? uint8_t(1) : uint8_t(0);
            } else {
                vedge[i] = 0;
            }
        }
    }

    auto edge_between = [&](int ax, int ay, int bx, int by) -> bool {
        if (ay == by) { // horizontal neighbour pair
            int ex = std::min(ax, bx);
            return hedge[size_t(ay) * size_t(w) + size_t(ex)] != 0;
        }
        int ey = std::min(ay, by); // vertical neighbour pair
        return vedge[size_t(ey) * size_t(w) + size_t(ax)] != 0;
    };

    // Pass 3: flat pixels copy cur straight through; edge pixels walk the
    // precomputed edge flags perpendicular to each active direction.
    #pragma omp parallel for schedule(dynamic, 16)
    for (int y = 0; y < h; ++y) {
        size_t row = size_t(y) * size_t(w);
        for (int x = 0; x < w; ++x) {
            size_t i = row + size_t(x);
            size_t o = i * 4u;
            bool eR = (x + 1 < w) && hedge[i];
            bool eL = (x > 0) && hedge[i - 1];
            bool eD = (y + 1 < h) && vedge[i];
            bool eU = (y > 0) && vedge[i - size_t(w)];
            if (!(eR | eL | eD | eU)) {
                dst.data[o] = cur[o]; dst.data[o + 1] = cur[o + 1];
                dst.data[o + 2] = cur[o + 2]; dst.data[o + 3] = cur[o + 3];
                continue;
            }
            const int dirs[4][2] = {{1,0},{-1,0},{0,1},{0,-1}};
            const bool active[4] = {eR, eL, eD, eU};
            double acc_r = cur[o], acc_g = cur[o + 1], acc_b = cur[o + 2], acc_a = cur[o + 3];
            double wsum = 1.0;
            for (int di = 0; di < 4; ++di) {
                if (!active[di]) continue;
                int dx = dirs[di][0], dy = dirs[di][1];
                int nx = x + dx, ny = y + dy;
                size_t qo = (size_t(ny) * size_t(w) + size_t(nx)) * 4u;
                int px = -dy, py = dx; // perpendicular
                int run = 1;
                for (int s = 1; s <= search; ++s) {
                    int ax = x + px * s, ay = y + py * s;
                    int bx = nx + px * s, by = ny + py * s;
                    if (ax < 0 || ax >= w || ay < 0 || ay >= h || bx < 0 || bx >= w || by < 0 || by >= h) break;
                    if (edge_between(ax, ay, bx, by)) ++run; else break;
                }
                for (int s = 1; s <= search; ++s) {
                    int ax = x - px * s, ay = y - py * s;
                    int bx = nx - px * s, by = ny - py * s;
                    if (ax < 0 || ax >= w || ay < 0 || ay >= h || bx < 0 || bx >= w || by < 0 || by >= h) break;
                    if (edge_between(ax, ay, bx, by)) ++run; else break;
                }
                double frac = double(std::min(run, search + 1) - 1) / double(std::max(1, search));
                double wi = 0.60 - 0.45 * frac;
                if (wi < 0.15) wi = 0.15;
                acc_r += wi * double(cur[qo]); acc_g += wi * double(cur[qo + 1]);
                acc_b += wi * double(cur[qo + 2]); acc_a += wi * double(cur[qo + 3]);
                wsum += wi;
            }
            float br = cur[o] * inv_strength + float(acc_r / wsum) * strength;
            float bg = cur[o + 1] * inv_strength + float(acc_g / wsum) * strength;
            float bb = cur[o + 2] * inv_strength + float(acc_b / wsum) * strength;
            float ba = cur[o + 3] * inv_strength + float(acc_a / wsum) * strength;
            // Inline sanitize_premul_image for this pixel.
            float oa = clamp01(ba);
            float orr = std::max(0.0f, finite_or(br));
            float og = std::max(0.0f, finite_or(bg));
            float ob = std::max(0.0f, finite_or(bb));
            if (oa <= 0.0f) { orr = og = ob = 0.0f; }
            dst.data[o] = orr; dst.data[o + 1] = og; dst.data[o + 2] = ob; dst.data[o + 3] = oa;
        }
    }
}

void render_uv_map(const ImageRGBA& tex, const ImageRGBA& uv, ImageRGBA& dst, const UVMapParams& params) {
    const int w = tex.width, h = tex.height;
    const size_t pix = (w > 0 && h > 0) ? size_t(w) * size_t(h) : 0;
    dst.width = w; dst.height = h;
    dst.alpha_mode = AlphaMode::Premultiplied;
    if (pix == 0 || tex.data.size() < pix * 4u) {
        dst.data.assign(pix * 4u, 0.0f);
        return;
    }

    // Copy only when aliasing would corrupt a source read.
    thread_local ImageRGBA alias_tex;
    thread_local ImageRGBA alias_uv;
    const ImageRGBA* tex_src = &tex;
    const ImageRGBA* uv_src = &uv;
    auto stage = [](const ImageRGBA& from, ImageRGBA& to) {
        to.width = from.width; to.height = from.height;
        to.alpha_mode = from.alpha_mode;
        to.data.resize(from.data.size());
        if (!from.data.empty()) std::memcpy(to.data.data(), from.data.data(), from.data.size() * sizeof(float));
    };
    if (&dst == &tex) { stage(tex, alias_tex); tex_src = &alias_tex; }
    const bool uv_present = !uv.empty() && uv.data.size() >= size_t(std::max(0, uv.width)) * size_t(std::max(0, uv.height)) * 4u;
    if (uv_present && &dst == &uv) { stage(uv, alias_uv); uv_src = &alias_uv; }

    dst.data.resize(pix * 4u);
    const float* tex_data = tex_src->data.data();
    const bool tex_premul = (tex_src->alpha_mode == AlphaMode::Premultiplied);
    float* ddata = dst.data.data();
    const bool par = pix >= 65536;

    if (!uv_present) { // passthrough: sanitized tex premul
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t i = size_t(y) * size_t(w) + size_t(x);
                PxF pm = sanitize_px(tex_data, tex_premul, i);
                float* dp = ddata + i * 4u;
                dp[0] = pm.r; dp[1] = pm.g; dp[2] = pm.b; dp[3] = pm.a;
            }
        }
        return;
    }

    const float* uv_data = uv_src->data.data();
    const bool uv_premul = (uv_src->alpha_mode == AlphaMode::Premultiplied);
    const int uw = uv_src->width, uh = uv_src->height;
    const bool uv_same_size = (uw == w && uh == h);

    float u_off = finite_or(params.u_offset, 0.0f);
    float v_off = finite_or(params.v_offset, 0.0f);
    float u_scale = finite_or(params.u_scale, 1.0f);
    float v_scale = finite_or(params.v_scale, 1.0f);
    if (u_scale == 0.0f) u_scale = 1.0f;
    if (v_scale == 0.0f) v_scale = 1.0f;
    const bool flip_v = params.flip_v;
    const int wrap = std::clamp(params.wrap_mode, 0, 2);

    // Straight UV derived from premul uv samples: u = pmr/mask, v = pmg/mask
    // (approximate for varying alpha, matching the contract). Every output
    // pixel below is written already sanitized (fringe-zeroed), so the
    // trailing sanitize pass is omitted.
    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = size_t(y) * size_t(w) + size_t(x);
            float* dp = ddata + i * 4u;
            float pmr, pmg, mask;
            if (uv_same_size) {
                PxF puv = sanitize_px(uv_data, uv_premul, i);
                pmr = puv.r; pmg = puv.g; mask = clamp01(puv.a);
            } else {
                float ux = uw <= 1 ? 0.0f : float(x) * float(uw - 1) / float(std::max(1, w - 1));
                float uy = uh <= 1 ? 0.0f : float(y) * float(uh - 1) / float(std::max(1, h - 1));
                PxF puv = bilinear_rgba_sanitized(uv_data, uv_premul, uw, uh, ux, uy);
                pmr = puv.r; pmg = puv.g; mask = clamp01(puv.a);
            }
            if (mask <= 0.0f) {
                dp[0] = dp[1] = dp[2] = dp[3] = 0.0f;
                continue;
            }
            float u = pmr / mask;
            float v = pmg / mask;
            if (!std::isfinite(u)) u = 0.0f;
            if (!std::isfinite(v)) v = 0.0f;
            u = u * u_scale + u_off;
            v = v * v_scale + v_off;
            if (flip_v) v = 1.0f - v;

            bool transparent = false;
            if (wrap == 0) {
                u = std::clamp(u, 0.0f, 1.0f);
                v = std::clamp(v, 0.0f, 1.0f);
            } else if (wrap == 1) {
                u = u - std::floor(u);
                v = v - std::floor(v);
                if (u >= 1.0f) u = 0.0f;
                if (v >= 1.0f) v = 0.0f;
                if (u < 0.0f) u = 0.0f;
                if (v < 0.0f) v = 0.0f;
            } else {
                if (u < 0.0f || u > 1.0f || v < 0.0f || v > 1.0f) transparent = true;
            }
            if (transparent) {
                dp[0] = dp[1] = dp[2] = dp[3] = 0.0f;
                continue;
            }
            float sx = u * float(w - 1);
            float sy = v * float(h - 1);
            PxF st = bilinear_rgba_sanitized(tex_data, tex_premul, w, h, sx, sy);
            float oa = clamp01(st.a) * mask;
            float orr = std::max(0.0f, finite_or(st.r)) * mask;
            float og = std::max(0.0f, finite_or(st.g)) * mask;
            float ob = std::max(0.0f, finite_or(st.b)) * mask;
            if (oa <= 0.0f) { orr = og = ob = 0.0f; }
            dp[0] = orr; dp[1] = og; dp[2] = ob; dp[3] = oa;
        }
    }
}

} // namespace animecomp
