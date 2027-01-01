#include "animecomp/filters.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace animecomp {
namespace {

float finite_or(float v, float fallback = 0.0f) { return std::isfinite(v) ? v : fallback; }

std::vector<float> gaussian_kernel(float sigma) {
    float s = finite_or(sigma, 0.0f);
    if (s <= 0.0f) return {};
    int radius = static_cast<int>(std::ceil(3.0f * s));
    if (radius < 1) radius = 1;
    std::vector<float> k(static_cast<size_t>(2 * radius + 1));
    double sum = 0.0;
    for (int i = -radius; i <= radius; ++i) {
        double v = std::exp(-(double(i) * double(i)) / (2.0 * double(s) * double(s)));
        k[static_cast<size_t>(i + radius)] = static_cast<float>(v);
        sum += v;
    }
    if (sum > 0) for (float& v : k) v = static_cast<float>(double(v) / sum);
    return k;
}

int kernel_radius(const std::vector<float>& k) { return k.empty() ? 0 : int(k.size()) / 2; }

// Exact separable Gaussian pass (same kernel, replicated border). Interior
// pixels skip clamping; accumulation is float (kernel sums to 1, values are
// image-range, error << 1e-5 tolerance of callers). The vertical pass
// accumulates row-major (unit-stride over x per tap) so the inner loop
// vectorizes; tap order (i = -r..r) and therefore float rounding match
// the original column-strided version exactly.
void blur_pass_1ch(const float* src, float* dst, int w, int h, const std::vector<float>& kernel,
                   bool horizontal) {
    int r = kernel_radius(kernel);
    const float* k = kernel.data();
    if (r <= 0) { std::memcpy(dst, src, size_t(w) * size_t(h) * sizeof(float)); return; }
    const bool par = size_t(w) * size_t(h) >= 65536;
    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < h; ++y) {
        float* drow = dst + size_t(y) * size_t(w);
        if (horizontal) {
            const float* srow = src + size_t(y) * size_t(w);
            int x_lo = std::min(r, w), x_hi = std::max(0, w - r);
            for (int x = 0; x < x_lo; ++x) {
                float acc = 0.0f;
                for (int i = -r; i <= r; ++i) acc += srow[std::clamp(x + i, 0, w - 1)] * k[i + r];
                drow[x] = acc;
            }
            for (int x = x_lo; x < x_hi; ++x) {
                const float* pp = srow + (x - r);
                float acc = 0.0f;
                for (int i = 0; i <= 2 * r; ++i) acc += pp[i] * k[i];
                drow[x] = acc;
            }
            for (int x = x_hi; x < w; ++x) {
                float acc = 0.0f;
                for (int i = -r; i <= r; ++i) acc += srow[std::clamp(x + i, 0, w - 1)] * k[i + r];
                drow[x] = acc;
            }
        } else {
            const float* s0 = src + size_t(std::clamp(y - r, 0, h - 1)) * size_t(w);
            const float k0 = k[0];
            for (int x = 0; x < w; ++x) drow[x] = s0[x] * k0;
            for (int i = -r + 1; i <= r; ++i) {
                const float ki = k[i + r];
                const float* si = src + size_t(std::clamp(y + i, 0, h - 1)) * size_t(w);
                for (int x = 0; x < w; ++x) drow[x] += si[x] * ki;
            }
        }
    }
}

float bilinear_1ch(const float* src, int w, int h, float x, float y) {
    x = std::clamp(x, 0.0f, float(w - 1));
    y = std::clamp(y, 0.0f, float(h - 1));
    int x0 = int(std::floor(x)), y0 = int(std::floor(y));
    int x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
    float fx = x - float(x0), fy = y - float(y0);
    auto at = [&](int xx, int yy) { return src[static_cast<size_t>(yy) * static_cast<size_t>(w) + static_cast<size_t>(xx)]; };
    float top = at(x0, y0) * (1 - fx) + at(x1, y0) * fx;
    float bot = at(x0, y1) * (1 - fx) + at(x1, y1) * fx;
    return top * (1 - fy) + bot * fy;
}

} // namespace

void gaussian_blur_1ch(const float* src, float* dst, int width, int height, float sigma) {
    if (!src || !dst || width <= 0 || height <= 0) return;
    if (!std::isfinite(sigma) || sigma <= 0.0f) {
        std::memcpy(dst, src, size_t(width) * size_t(height) * sizeof(float));
        return;
    }
    auto kernel = gaussian_kernel(sigma);
    thread_local std::vector<float> tmp;
    tmp.resize(size_t(width) * size_t(height));
    blur_pass_1ch(src, tmp.data(), width, height, kernel, true);
    blur_pass_1ch(tmp.data(), dst, width, height, kernel, false);
}

void gaussian_blur_rgba(const float* src, float* dst, int width, int height, float sigma) {
    if (!src || !dst || width <= 0 || height <= 0) return;
    const size_t npix = size_t(width) * size_t(height);
    if (!std::isfinite(sigma) || sigma <= 0.0f) {
        std::memcpy(dst, src, npix * 4u * sizeof(float));
        return;
    }
    // Direct interleaved RGBA blur: identical kernel, tap order and
    // replicated-border clamping as four gaussian_blur_1ch passes, but no
    // deinterleave/reinterleave or per-channel allocations.
    auto kernel = gaussian_kernel(sigma);
    const int r = kernel_radius(kernel);
    const float* k = kernel.data();
    const size_t W4 = size_t(width) * 4u;
    thread_local std::vector<float> tmp;
    tmp.resize(npix * 4u);
    float* t = tmp.data();
    const bool par = npix >= 65536;
    // Horizontal pass (src -> tmp), 4-float pixels.
    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < height; ++y) {
        const float* srow = src + size_t(y) * W4;
        float* drow = t + size_t(y) * W4;
        int x_lo = std::min(r, width), x_hi = std::max(0, width - r);
        for (int x = 0; x < x_lo; ++x) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int i = -r; i <= r; ++i) {
                const float* pp = srow + size_t(std::clamp(x + i, 0, width - 1)) * 4u;
                const float ki = k[i + r];
                a0 += pp[0] * ki; a1 += pp[1] * ki; a2 += pp[2] * ki; a3 += pp[3] * ki;
            }
            float* dp = drow + size_t(x) * 4u;
            dp[0] = a0; dp[1] = a1; dp[2] = a2; dp[3] = a3;
        }
        for (int x = x_lo; x < x_hi; ++x) {
            const float* pp = srow + size_t(x - r) * 4u;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int i = 0; i <= 2 * r; ++i) {
                const float* q = pp + size_t(i) * 4u;
                const float ki = k[i];
                a0 += q[0] * ki; a1 += q[1] * ki; a2 += q[2] * ki; a3 += q[3] * ki;
            }
            float* dp = drow + size_t(x) * 4u;
            dp[0] = a0; dp[1] = a1; dp[2] = a2; dp[3] = a3;
        }
        for (int x = x_hi; x < width; ++x) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int i = -r; i <= r; ++i) {
                const float* pp = srow + size_t(std::clamp(x + i, 0, width - 1)) * 4u;
                const float ki = k[i + r];
                a0 += pp[0] * ki; a1 += pp[1] * ki; a2 += pp[2] * ki; a3 += pp[3] * ki;
            }
            float* dp = drow + size_t(x) * 4u;
            dp[0] = a0; dp[1] = a1; dp[2] = a2; dp[3] = a3;
        }
    }
    // Vertical pass (tmp -> dst), row-major accumulation over width*4 floats.
    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < height; ++y) {
        float* drow = dst + size_t(y) * W4;
        const float* s0 = t + size_t(std::clamp(y - r, 0, height - 1)) * W4;
        const float k0 = k[0];
        for (size_t j = 0; j < W4; ++j) drow[j] = s0[j] * k0;
        for (int i = -r + 1; i <= r; ++i) {
            const float ki = k[i + r];
            const float* si = t + size_t(std::clamp(y + i, 0, height - 1)) * W4;
            for (size_t j = 0; j < W4; ++j) drow[j] += si[j] * ki;
        }
    }
}

void box_blur_1ch(const float* src, float* dst, int width, int height, int radius) {
    if (!src || !dst || width <= 0 || height <= 0) return;
    if (radius <= 0) {
        std::memcpy(dst, src, size_t(width) * size_t(height) * sizeof(float));
        return;
    }
    // O(W*H) sliding-window form of the exact clamped box sum (double
    // running sum, same win divisor and float cast as the naive loop).
    const size_t npix = size_t(width) * size_t(height);
    const double win = double(2 * radius + 1);
    thread_local std::vector<float> tmp;
    tmp.resize(npix);
    float* t = tmp.data();
    const bool par = npix >= 65536;
    // Horizontal pass (src -> tmp), one sliding sum per row.
    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < height; ++y) {
        const float* srow = src + size_t(y) * size_t(width);
        float* drow = t + size_t(y) * size_t(width);
        double acc = 0.0;
        for (int i = -radius; i <= radius; ++i) acc += double(srow[std::clamp(i, 0, width - 1)]);
        for (int x = 0; x < width; ++x) {
            drow[x] = float(acc / win);
            if (x + 1 < width) {
                acc += double(srow[std::min(x + radius + 1, width - 1)]) -
                       double(srow[std::max(x - radius, 0)]);
            }
        }
    }
    // Vertical pass (tmp -> dst) in column strips: contiguous reads/writes
    // with a per-strip double running sum sliding down the rows.
    const int SW = 64;
    const int nstrips = (width + SW - 1) / SW;
    #pragma omp parallel for schedule(static) if(par)
    for (int s = 0; s < nstrips; ++s) {
        const int x0 = s * SW;
        const int x1 = std::min(width, x0 + SW);
        const int sw = x1 - x0;
        double acc[64] = {};
        for (int i = -radius; i <= radius; ++i) {
            const float* srow = t + size_t(std::clamp(i, 0, height - 1)) * size_t(width);
            for (int j = 0; j < sw; ++j) acc[j] += double(srow[x0 + j]);
        }
        for (int y = 0; y < height; ++y) {
            float* drow = dst + size_t(y) * size_t(width);
            for (int j = 0; j < sw; ++j) drow[x0 + j] = float(acc[j] / win);
            if (y + 1 < height) {
                const float* sadd = t + size_t(std::min(y + radius + 1, height - 1)) * size_t(width);
                const float* ssub = t + size_t(std::max(y - radius, 0)) * size_t(width);
                for (int j = 0; j < sw; ++j) acc[j] += double(sadd[x0 + j]) - double(ssub[x0 + j]);
            }
        }
    }
}

void directional_blur_1ch(const float* src, float* dst, int width, int height, float radius, float angle_deg) {
    if (!src || !dst || width <= 0 || height <= 0) return;
    if (!std::isfinite(radius) || radius <= 0.0f) {
        std::memcpy(dst, src, size_t(width) * size_t(height) * sizeof(float));
        return;
    }
    double rad = double(finite_or(angle_deg, 0.0f)) * 3.14159265358979323846 / 180.0;
    float dx = float(std::cos(rad)), dy = float(std::sin(rad)); // 0=+X, 90=+Y (down)
    int steps = int(std::ceil(2.0 * double(radius))) + 1;
    if (steps < 1) steps = 1;
    const bool par = size_t(width) * size_t(height) >= 65536;
    #pragma omp parallel for schedule(static) if(par)
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            double acc = 0;
            for (int i = 0; i < steps; ++i) {
                float t = steps == 1 ? 0.0f : (-radius + 2.0f * radius * float(i) / float(steps - 1));
                acc += bilinear_1ch(src, width, height, float(x) + dx * t, float(y) + dy * t);
            }
            dst[static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)] = float(acc / steps);
        }
    }
}

RGBA blend_over_premul(const RGBA& base_premul, float fx_r, float fx_g, float fx_b, float fx_mask,
                       float opacity, BlendMode mode, bool preserve_base_alpha) {
    float a_base = clamp01(base_premul.a);
    // Unpremultiply base to straight RGB.
    float sr = 0, sg = 0, sb = 0;
    if (a_base > 1e-7f) {
        float inv = 1.0f / a_base;
        sr = finite_or(base_premul.r) * inv;
        sg = finite_or(base_premul.g) * inv;
        sb = finite_or(base_premul.b) * inv;
    }
    // Straight fx colour, sanitised (negative -> 0, NaN/Inf -> 0).
    float fr = std::max(0.0f, finite_or(fx_r));
    float fg = std::max(0.0f, finite_or(fx_g));
    float fb = std::max(0.0f, finite_or(fx_b));
    float t = clamp01(fx_mask) * clamp01(opacity);

    auto blend_ch = [&](float s, float f) -> float {
        float b = s;
        switch (mode) {
            case BlendMode::Normal: b = f; break;
            case BlendMode::Screen: b = 1.0f - (1.0f - s) * (1.0f - f); break;
            case BlendMode::Add: b = s + f; break;
            case BlendMode::Multiply: b = s * f; break;
            case BlendMode::Lighten: b = std::max(s, f); break;
        }
        return s * (1.0f - t) + b * t;
    };

    float out_a = preserve_base_alpha ? a_base : clamp01(a_base + (1.0f - a_base) * t);
    if (out_a <= 0.0f) return {0.0f, 0.0f, 0.0f, 0.0f};
    float mr = blend_ch(sr, fr), mg = blend_ch(sg, fg), mb = blend_ch(sb, fb);
    RGBA out;
    out.r = std::max(0.0f, finite_or(mr)) * out_a;
    out.g = std::max(0.0f, finite_or(mg)) * out_a;
    out.b = std::max(0.0f, finite_or(mb)) * out_a;
    out.a = out_a;
    return out;
}

void sanitize_premul_image(ImageRGBA& img) {
    if (img.data.empty()) return;
    const int64_t npix = int64_t(img.data.size() / 4u);
    float* d = img.data.data();
    #pragma omp parallel for schedule(static) if(npix >= 65536)
    for (int64_t pi = 0; pi < npix; ++pi) {
        const size_t i = size_t(pi) * 4u;
        float a = clamp01(d[i + 3]);
        d[i + 3] = a;
        d[i + 0] = std::max(0.0f, finite_or(d[i + 0]));
        d[i + 1] = std::max(0.0f, finite_or(d[i + 1]));
        d[i + 2] = std::max(0.0f, finite_or(d[i + 2]));
        if (a <= 0.0f) {
            d[i + 0] = d[i + 1] = d[i + 2] = 0.0f;
        }
    }
}

} // namespace animecomp
