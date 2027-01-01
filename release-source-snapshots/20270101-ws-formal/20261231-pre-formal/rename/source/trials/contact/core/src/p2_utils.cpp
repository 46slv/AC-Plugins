#include "animecomp/p2_utils.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace animecomp {
namespace {

float finite_or(float v, float fallback = 0.0f) { return std::isfinite(v) ? v : fallback; }
float clamp01v(float v) { return clamp01(finite_or(v)); }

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

void setup_dst(const ImageRGBA& src, ImageRGBA& dst) {
    dst.width = src.width; dst.height = src.height;
    dst.alpha_mode = AlphaMode::Premultiplied;
    dst.data.assign(src.pixel_count() * 4u, 0.0f);
}

RGBA premul_at(const ImageRGBA& img, int x, int y) {
    x = std::clamp(x, 0, std::max(0, img.width - 1));
    y = std::clamp(y, 0, std::max(0, img.height - 1));
    size_t o = (size_t(y) * size_t(img.width) + size_t(x)) * 4u;
    return {img.data[o], img.data[o + 1], img.data[o + 2], img.data[o + 3]};
}

RGBA premul_raw_at(const ImageRGBA& img, int x, int y) {
    // No border clamp semantics needed by callers that check bounds first.
    size_t o = (size_t(y) * size_t(img.width) + size_t(x)) * 4u;
    return {img.data[o], img.data[o + 1], img.data[o + 2], img.data[o + 3]};
}

RGBA straight_of(const RGBA& pm) { return to_straight(pm, AlphaMode::Premultiplied); }

float color_dist(float r, float g, float b, float tr, float tg, float tb) {
    double dr = double(r) - double(tr), dg = double(g) - double(tg), db = double(b) - double(tb);
    return float(std::sqrt(dr * dr + dg * dg + db * db));
}

bool matches(const RGBA& pm, float tr, float tg, float tb, float tol) {
    if (clamp01v(pm.a) <= 0.0f) return false;
    RGBA s = straight_of(pm);
    return color_dist(finite_or(s.r), finite_or(s.g), finite_or(s.b), tr, tg, tb) <= tol;
}

void put_premul(ImageRGBA& dst, size_t o, float sr, float sg, float sb, float a) {
    a = clamp01v(a);
    if (a <= 0.0f) { dst.data[o] = dst.data[o+1] = dst.data[o+2] = dst.data[o+3] = 0.0f; return; }
    dst.data[o] = clamp01v(sr) * a;
    dst.data[o + 1] = clamp01v(sg) * a;
    dst.data[o + 2] = clamp01v(sb) * a;
    dst.data[o + 3] = a;
}

float sane_tolerance(float v) {
    float t = finite_or(v, 0.08f);
    return std::clamp(t, 0.0f, 1.7320508f);
}

} // namespace

void render_color_tools(const ImageRGBA& fg, ImageRGBA& dst, const ColorToolsParams& params) {
    const int w = fg.width, h = fg.height;
    dst.width = w; dst.height = h;
    dst.alpha_mode = AlphaMode::Premultiplied;
    const size_t n = (w > 0 && h > 0) ? size_t(w) * size_t(h) : 0;
    if (w <= 0 || h <= 0 || fg.data.size() < n * 4u) {
        dst.data.assign(n * 4u, 0.0f);
        return;
    }
    const bool par = n >= 65536;
    const int mode = std::clamp(params.tool_mode, 0, 4);
    const float tr = clamp01v(params.target_r), tg = clamp01v(params.target_g), tb = clamp01v(params.target_b);
    const float sr2 = clamp01v(params.sec_r), sg2 = clamp01v(params.sec_g), sb2 = clamp01v(params.sec_b);
    const float rr = clamp01v(params.rep_r), rg = clamp01v(params.rep_g), rb = clamp01v(params.rep_b);
    const float tol = sane_tolerance(params.tolerance);
    const double tol2 = double(tol) * double(tol);

    // Squared-distance match (no sqrt): identical decision to
    // color_dist(...) <= tol up to float rounding at the boundary.
    auto matches_sq = [&](const RGBA& pm, float cr, float cg, float cb) -> bool {
        if (clamp01v(pm.a) <= 0.0f) return false;
        RGBA s = straight_of(pm);
        double dr = double(finite_or(s.r)) - double(cr);
        double dg = double(finite_or(s.g)) - double(cg);
        double db = double(finite_or(s.b)) - double(cb);
        return (dr * dr + dg * dg + db * db) <= tol2;
    };

    if (mode == 4) {
        // Build sanitized premul cur in parallel into thread_local scratch.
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

        float radius = finite_or(params.blur_radius, 4.0f);
        radius = std::clamp(radius, 0.0f, 64.0f);
        thread_local std::vector<float>* blurred_hp = new std::vector<float>();
        std::vector<float>& blurred = *blurred_hp;
        blurred.resize(n * 4u);
        if (radius > 0.0f) gaussian_blur_rgba(cur_data, blurred.data(), w, h, radius);
        else std::memcpy(blurred.data(), cur_data, n * 4u * sizeof(float));

        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t o = (size_t(y) * size_t(w) + size_t(x)) * 4u;
                RGBA p{cur_data[o], cur_data[o + 1], cur_data[o + 2], cur_data[o + 3]};
                float* dp = ddata + o;
                if (matches_sq(p, tr, tg, tb)) {
                    float oa = clamp01(blurred[o + 3]);
                    if (oa <= 0.0f) {
                        dp[0] = dp[1] = dp[2] = dp[3] = 0.0f;
                    } else {
                        dp[0] = std::max(0.0f, finite_or(blurred[o]));
                        dp[1] = std::max(0.0f, finite_or(blurred[o + 1]));
                        dp[2] = std::max(0.0f, finite_or(blurred[o + 2]));
                        dp[3] = oa;
                    }
                } else {
                    dp[0] = p.r; dp[1] = p.g; dp[2] = p.b; dp[3] = p.a;
                }
            }
        }
        return;
    }

    if (mode == 2 || mode == 3) {
        // Neighbor reads: build sanitized premul cur in parallel first.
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
        auto cur_at = [&](int x, int y) -> RGBA {
            const size_t o = (size_t(y) * size_t(w) + size_t(x)) * 4u;
            return {cur_data[o], cur_data[o + 1], cur_data[o + 2], cur_data[o + 3]};
        };

        if (mode == 2) { // EdgeLine
            const int dirs[4][2] = {{1,0},{-1,0},{0,1},{0,-1}};
            #pragma omp parallel for schedule(static) if(par)
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    const size_t o = (size_t(y) * size_t(w) + size_t(x)) * 4u;
                    float* dp = ddata + o;
                    RGBA p = cur_at(x, y);
                    bool m = matches_sq(p, tr, tg, tb);
                    bool is_sec = matches_sq(p, sr2, sg2, sb2);
                    bool edge = false;
                    for (auto& d : dirs) {
                        int nx = x + d[0], ny = y + d[1];
                        if (nx < 0 || nx >= w || ny < 0 || ny >= h) {
                            if (m) edge = true; // image border counts as transparent boundary
                            continue;
                        }
                        RGBA q = cur_at(nx, ny);
                        bool q_target = matches_sq(q, tr, tg, tb);
                        bool q_sec = matches_sq(q, sr2, sg2, sb2);
                        bool q_transp = clamp01v(q.a) <= 0.0f;
                        if (m && (q_sec || q_transp)) edge = true;
                        if (is_sec && q_target) edge = true;
                    }
                    if (edge && p.a > 0.0f) put_premul(dst, o, rr, rg, rb, p.a);
                    else { dp[0] = p.r; dp[1] = p.g; dp[2] = p.b; dp[3] = p.a; }
                }
            }
            return;
        }

        // mode == 3: MainLineRepaint
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t o = (size_t(y) * size_t(w) + size_t(x)) * 4u;
                float* dp = ddata + o;
                RGBA p = cur_at(x, y);
                bool m = matches_sq(p, tr, tg, tb);
                if (!m) {
                    dp[0] = p.r; dp[1] = p.g; dp[2] = p.b; dp[3] = p.a;
                    continue;
                }
                bool found = false; float best_luma = 1e30f; RGBA best{0,0,0,0};
                double sum_r = 0, sum_g = 0, sum_b = 0; int cnt = 0;
                for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    int nx = x + dx, ny = y + dy;
                    if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
                    RGBA q = cur_at(nx, ny);
                    if (clamp01v(q.a) <= 0.0f) continue;
                    if (matches_sq(q, tr, tg, tb)) continue;
                    RGBA qs = straight_of(q);
                    float lum = luma_rec709(finite_or(qs.r), finite_or(qs.g), finite_or(qs.b));
                    sum_r += qs.r; sum_g += qs.g; sum_b += qs.b; ++cnt;
                    if (lum < best_luma) { best_luma = lum; best = qs; found = true; }
                }
                if (found) put_premul(dst, o, best.r, best.g, best.b, p.a);
                else if (cnt > 0) put_premul(dst, o, float(sum_r / cnt), float(sum_g / cnt), float(sum_b / cnt), p.a);
                else { dp[0] = p.r; dp[1] = p.g; dp[2] = p.b; dp[3] = p.a; }
            }
        }
        return;
    }

    // Modes 0 & 1: purely per-pixel; sanitize inline from fg. Stage a raw
    // copy only when dst aliases fg.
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
    auto load_pm = [&](size_t i) -> RGBA {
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

    if (mode == 0) { // SelectColor
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t i = size_t(y) * size_t(w) + size_t(x);
                float* dp = ddata + i * 4u;
                RGBA p = load_pm(i);
                bool m = matches_sq(p, tr, tg, tb);
                bool keep = params.invert ? !m : m;
                if (keep && p.a > 0.0f) { dp[0] = p.r; dp[1] = p.g; dp[2] = p.b; dp[3] = p.a; }
                else { dp[0] = dp[1] = dp[2] = dp[3] = 0.0f; }
            }
        }
        return;
    }
    // mode == 1: ColorSwitch
    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = size_t(y) * size_t(w) + size_t(x);
            const size_t o = i * 4u;
            float* dp = ddata + o;
            RGBA p = load_pm(i);
            if (matches_sq(p, tr, tg, tb)) put_premul(dst, o, rr, rg, rb, p.a);
            else { dp[0] = p.r; dp[1] = p.g; dp[2] = p.b; dp[3] = p.a; }
        }
    }
}

void render_line_alpha_tools(const ImageRGBA& fg, ImageRGBA& dst, const LineAlphaToolsParams& params) {
    const int w = fg.width, h = fg.height;
    dst.width = w; dst.height = h;
    dst.alpha_mode = AlphaMode::Premultiplied;
    const size_t n = (w > 0 && h > 0) ? size_t(w) * size_t(h) : 0;
    if (w <= 0 || h <= 0 || fg.data.size() < n * 4u) {
        dst.data.assign(n * 4u, 0.0f);
        return;
    }
    // Stage a copy only when dst aliases fg (workers then read a stable src).
    thread_local ImageRGBA cur_tl;
    const ImageRGBA* src_img = &fg;
    if (&dst == &fg) {
        cur_tl.width = fg.width; cur_tl.height = fg.height;
        cur_tl.alpha_mode = fg.alpha_mode;
        cur_tl.data.resize(fg.data.size());
        if (!fg.data.empty()) std::memcpy(cur_tl.data.data(), fg.data.data(), fg.data.size() * sizeof(float));
        src_img = &cur_tl;
    }
    dst.data.resize(n * 4u);
    const float* sdata = src_img->data.data();
    const bool src_premul = (src_img->alpha_mode == AlphaMode::Premultiplied);
    float* ddata = dst.data.data();
    const bool par = n >= 65536;

    const int mode = std::clamp(params.tool_mode, 0, 4);
    float thr = std::clamp(finite_or(params.threshold, 0.5f), 0.0f, 1.0f);
    float gamma = finite_or(params.gamma, 1.0f);
    if (!std::isfinite(gamma) || gamma <= 0.0f) gamma = 1.0f;
    gamma = std::clamp(gamma, 0.1f, 5.0f);
    const float fr = clamp01v(params.fill_r), fg2 = clamp01v(params.fill_g), fb = clamp01v(params.fill_b);

    // Inline sanitized premul pixel + straight RGB (== sanitized_premul_copy
    // element fed through straight_of), read directly from src.
    struct Px { float pr, pg, pb, pa, sr, sg, sb; };
    auto load_px = [&](size_t i) -> Px {
        const size_t o = i * 4u;
        float pa = clamp01(sdata[o + 3]);
        float pr = 0.0f, pg = 0.0f, pb = 0.0f;
        if (pa > 0.0f) {
            if (src_premul) {
                pr = std::max(0.0f, finite_or(sdata[o]));
                pg = std::max(0.0f, finite_or(sdata[o + 1]));
                pb = std::max(0.0f, finite_or(sdata[o + 2]));
            } else {
                pr = std::max(0.0f, finite_or(finite_or(sdata[o]) * pa));
                pg = std::max(0.0f, finite_or(finite_or(sdata[o + 1]) * pa));
                pb = std::max(0.0f, finite_or(finite_or(sdata[o + 2]) * pa));
            }
        }
        float sr = 0.0f, sg = 0.0f, sb = 0.0f;
        if (pa > 1e-7f) {
            float inv = 1.0f / pa;
            sr = finite_or(pr) * inv;
            sg = finite_or(pg) * inv;
            sb = finite_or(pb) * inv;
        }
        return {pr, pg, pb, pa, sr, sg, sb};
    };

    if (mode == 2) {
        // Zhang-Suen thinning on the dark-line mask (luma <= threshold, a>0).
        thread_local std::vector<uint8_t>* mask_hp = new std::vector<uint8_t>();
        thread_local std::vector<uint8_t>* remove_hp = new std::vector<uint8_t>();
        std::vector<uint8_t>& mask = *mask_hp;
        std::vector<uint8_t>& remove = *remove_hp;
        mask.resize(n);
        remove.resize(n);
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t i = size_t(y) * size_t(w) + size_t(x);
                Px px = load_px(i);
                uint8_t m = 0;
                if (px.pa > 0.0f) {
                    float lum = luma_rec709(px.sr, px.sg, px.sb);
                    if (lum <= thr) m = 1;
                }
                mask[i] = m;
            }
        }
        auto at = [&](int x, int y) -> int {
            if (x < 0 || x >= w || y < 0 || y >= h) return 0;
            return mask[size_t(y) * size_t(w) + size_t(x)] ? 1 : 0;
        };
        int iters = std::clamp(params.iterations, 1, 16);
        for (int it = 0; it < iters; ++it) {
            for (int sub = 0; sub < 2; ++sub) {
                int any = 0;
                #pragma omp parallel for schedule(static) reduction(|:any) if(par)
                for (int y = 0; y < h; ++y) {
                    for (int x = 0; x < w; ++x) {
                        const size_t i = size_t(y) * size_t(w) + size_t(x);
                        uint8_t rem = 0;
                        if (at(x, y)) {
                            int p2 = at(x, y - 1), p3 = at(x + 1, y - 1), p4 = at(x + 1, y), p5 = at(x + 1, y + 1);
                            int p6 = at(x, y + 1), p7 = at(x - 1, y + 1), p8 = at(x - 1, y), p9 = at(x - 1, y - 1);
                            int B = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
                            if (B >= 2 && B <= 6) {
                                int seq[8] = {p2, p3, p4, p5, p6, p7, p8, p9};
                                int A = 0;
                                for (int k = 0; k < 8; ++k) if (seq[k] == 0 && seq[(k + 1) % 8] == 1) ++A;
                                if (A == 1) {
                                    bool ok = true;
                                    if (sub == 0) {
                                        if (p2 * p4 * p6 != 0) ok = false;
                                        if (p4 * p6 * p8 != 0) ok = false;
                                    } else {
                                        if (p2 * p4 * p8 != 0) ok = false;
                                        if (p2 * p6 * p8 != 0) ok = false;
                                    }
                                    if (ok) rem = 1;
                                }
                            }
                        }
                        remove[i] = rem;
                        if (rem) any = 1;
                    }
                }
                if (!any) break;
                #pragma omp parallel for schedule(static) if(par)
                for (int y = 0; y < h; ++y) {
                    uint8_t* mrow = &mask[size_t(y) * size_t(w)];
                    const uint8_t* rrow = &remove[size_t(y) * size_t(w)];
                    for (int x = 0; x < w; ++x) if (rrow[x]) mrow[x] = 0;
                }
            }
        }
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t i = size_t(y) * size_t(w) + size_t(x);
                float* dp = ddata + i * 4u;
                if (mask[i]) {
                    Px px = load_px(i);
                    dp[0] = px.pr; dp[1] = px.pg; dp[2] = px.pb; dp[3] = px.pa;
                } else {
                    dp[0] = dp[1] = dp[2] = dp[3] = 0.0f;
                }
            }
        }
        return;
    }

    // Modes 0,1,3,4: switch hoisted outside the pixel loops. Every branch
    // writes sanitized premul (put_premul output or the sanitized pixel),
    // so the trailing sanitize pass is omitted.
    if (mode == 0) { // LineExtraction
        const float denom = std::max(1e-4f, thr);
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t i = size_t(y) * size_t(w) + size_t(x);
                const size_t o = i * 4u;
                Px px = load_px(i);
                float lum = luma_rec709(px.sr, px.sg, px.sb);
                float na = clamp01v((thr - lum) / denom) * px.pa;
                if (params.use_fill_color) put_premul(dst, o, fr, fg2, fb, na);
                else put_premul(dst, o, px.sr, px.sg, px.sb, na);
            }
        }
        return;
    }
    if (mode == 1) { // WhiteKeying_LineMatte
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t i = size_t(y) * size_t(w) + size_t(x);
                const size_t o = i * 4u;
                Px px = load_px(i);
                float mn = std::min({px.sr, px.sg, px.sb});
                float a_raw = clamp01v(1.0f - mn);
                float a_adj;
                if (thr > 1e-4f) a_adj = clamp01v((a_raw - (1.0f - thr)) / thr);
                else a_adj = a_raw;
                a_adj = clamp01v(float(std::pow(double(a_adj), double(gamma))));
                float na = a_adj * px.pa;
                if (na <= 0.0f || a_raw <= 1e-7f) {
                    put_premul(dst, o, 0, 0, 0, 0);
                } else {
                    float denom2 = std::max(a_raw, 1e-4f);
                    float dr = clamp01v((px.sr - (1.0f - a_raw)) / denom2);
                    float dg = clamp01v((px.sg - (1.0f - a_raw)) / denom2);
                    float db = clamp01v((px.sb - (1.0f - a_raw)) / denom2);
                    put_premul(dst, o, dr, dg, db, na);
                }
            }
        }
        return;
    }
    if (mode == 3) { // AlphaFill
        #pragma omp parallel for schedule(static) if(par)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t i = size_t(y) * size_t(w) + size_t(x);
                const size_t o = i * 4u;
                Px px = load_px(i);
                if (px.pa < thr) {
                    put_premul(dst, o, fr, fg2, fb, 1.0f);
                } else {
                    float* dp = ddata + o;
                    dp[0] = px.pr; dp[1] = px.pg; dp[2] = px.pb; dp[3] = px.pa;
                }
            }
        }
        return;
    }
    // mode == 4: PremultiplyColor
    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = size_t(y) * size_t(w) + size_t(x);
            const size_t o = i * 4u;
            Px px = load_px(i);
            float* dp = ddata + o;
            if (px.pa <= 0.0f) {
                put_premul(dst, o, 0, 0, 0, 0);
            } else if (!params.use_fill_color) {
                dp[0] = px.pr; dp[1] = px.pg; dp[2] = px.pb; dp[3] = px.pa;
            } else {
                float denom2 = std::max(px.pa, 1e-4f);
                float dr = clamp01v((px.sr - fr * (1.0f - px.pa)) / denom2);
                float dg = clamp01v((px.sg - fg2 * (1.0f - px.pa)) / denom2);
                float db = clamp01v((px.sb - fb * (1.0f - px.pa)) / denom2);
                put_premul(dst, o, dr, dg, db, px.pa);
            }
        }
    }
}

} // namespace animecomp
