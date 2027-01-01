#pragma once
// Shared helpers for AC Suite OpenFX plugins: depth conversion, premul handling.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "ofxImageEffect.h"
#include "animecomp/image.h"

namespace animecomp {
namespace ofx {

inline float sanitize(float v) { return std::isfinite(v) ? v : 0.0f; }
inline float clamp01f(float v) {
    if (!std::isfinite(v)) return 0.0f;
    return std::clamp(v, 0.0f, 1.0f);
}

// Read one channel sample from a typed pixel pointer.
inline float read_sample(const float* p, int c) { return sanitize(p[c]); }
inline float read_sample(const unsigned short* p, int c) { return float(p[c]) / 65535.0f; }
inline float read_sample(const unsigned char* p, int c) { return float(p[c]) / 255.0f; }

inline float write_sample(float v) { return sanitize(v); }
inline unsigned short write_sample_us(float v) {
    float c = clamp01f(v);
    return static_cast<unsigned short>(std::lround(c * 65535.0f));
}
inline unsigned char write_sample_uc(float v) {
    float c = clamp01f(v);
    return static_cast<unsigned char>(std::lround(c * 255.0f));
}

// Straight -> premultiplied (in place semantics via out params).
inline void straight_to_premul(float r, float g, float b, float a, float& orr, float& og, float& ob, float& oa) {
    oa = clamp01f(a);
    if (oa <= 0.0f) { orr = og = ob = oa = 0.0f; return; }
    orr = sanitize(r) * oa; og = sanitize(g) * oa; ob = sanitize(b) * oa;
}
inline void premul_to_straight(float r, float g, float b, float a, float& orr, float& og, float& ob, float& oa) {
    oa = clamp01f(a);
    if (oa <= 1e-7f) { orr = og = ob = oa = 0.0f; return; }
    float inv = 1.0f / oa;
    orr = sanitize(r) * inv; og = sanitize(g) * inv; ob = sanitize(b) * inv;
}

// Parallel, reusable-workspace variant of the per-plugin read helper:
// rows are independent, so they fan out over OpenMP threads. Reuses
// out.data capacity (resize, no realloc in steady state). Sampling,
// depth conversion and premultiplication match the serial helpers above.
inline void read_image_as_premul_into(OFX::Image* img, animecomp::ImageRGBA& out, int target_w, int target_h) {
    out.width = std::max(0, target_w);
    out.height = std::max(0, target_h);
    out.alpha_mode = animecomp::AlphaMode::Premultiplied;
    out.data.resize(size_t(out.width) * size_t(out.height) * 4u);
    if (!img || target_w <= 0 || target_h <= 0) {
        std::fill(out.data.begin(), out.data.end(), 0.0f);
        return;
    }
    OfxRectI b = img->getBounds();
    int sw = std::max(0, b.x2 - b.x1);
    int sh = std::max(0, b.y2 - b.y1);
    const char* base = sw > 0 && sh > 0 ? static_cast<const char*>(img->getPixelData()) : nullptr;
    if (!base) {
        std::fill(out.data.begin(), out.data.end(), 0.0f);
        return;
    }
    int row_bytes = img->getRowBytes();
    OFX::BitDepthEnum depth = img->getPixelDepth();
    bool premul = (img->getPreMultiplication() != OFX::eImageUnPreMultiplied);
    int bpp = (depth == OFX::eBitDepthFloat) ? 4 : (depth == OFX::eBitDepthUByte ? 1 : 2);
    int comps = img->getPixelComponentCount() > 0 ? img->getPixelComponentCount() : 4;
    int step = comps * bpp;
    float* dst_data = out.data.data();
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < target_h; ++y) {
        int sy = sh == target_h ? y : std::clamp(int(int64_t(y) * sh / std::max(1, target_h)), 0, sh - 1);
        const char* srow = base + size_t(sy) * size_t(row_bytes);
        for (int x = 0; x < target_w; ++x) {
            int sx = sw == target_w ? x : std::clamp(int(int64_t(x) * sw / std::max(1, target_w)), 0, sw - 1);
            const char* sp = srow + size_t(sx) * size_t(step);
            float r = 0, g = 0, bl = 0, a = 0;
            if (depth == OFX::eBitDepthFloat) {
                const float* p = reinterpret_cast<const float*>(sp);
                r = read_sample(p, 0); g = read_sample(p, 1); bl = read_sample(p, 2); a = comps > 3 ? read_sample(p, 3) : 1.0f;
            } else if (depth == OFX::eBitDepthUByte) {
                const unsigned char* p = reinterpret_cast<const unsigned char*>(sp);
                r = read_sample(p, 0); g = read_sample(p, 1); bl = read_sample(p, 2); a = comps > 3 ? read_sample(p, 3) : 1.0f;
            } else {
                const unsigned short* p = reinterpret_cast<const unsigned short*>(sp);
                r = read_sample(p, 0); g = read_sample(p, 1); bl = read_sample(p, 2); a = comps > 3 ? read_sample(p, 3) : 1.0f;
            }
            float pr, pg, pb, pa;
            if (premul) { pa = clamp01f(a); if (pa <= 0.0f) { pr = pg = pb = 0.0f; } else { pr = sanitize(r); pg = sanitize(g); pb = sanitize(bl); } }
            else straight_to_premul(r, g, bl, a, pr, pg, pb, pa);
            size_t o = (size_t(y) * size_t(target_w) + size_t(x)) * 4u;
            dst_data[o] = pr; dst_data[o+1] = pg; dst_data[o+2] = pb; dst_data[o+3] = pa;
        }
    }
}

// Parallel variant of the per-plugin write helper: respects the destination
// image bounds, rowBytes, premultiplication and depth (including the
// alpha==0 fringe zeroing for byte/short), matching the serial semantics.
inline void write_image_ofx_fast(OFX::Image* img, const animecomp::ImageRGBA& premul_img, int tw, int th) {
    if (!img || tw <= 0 || th <= 0) return;
    if (premul_img.data.size() < size_t(tw) * size_t(th) * 4u) return;
    OfxRectI b = img->getBounds();
    int dw = std::max(0, b.x2 - b.x1);
    int dh = std::max(0, b.y2 - b.y1);
    if (dw <= 0 || dh <= 0) return;
    char* base = static_cast<char*>(img->getPixelData());
    if (!base) return;
    int row_bytes = img->getRowBytes();
    OFX::BitDepthEnum depth = img->getPixelDepth();
    bool dst_premul = (img->getPreMultiplication() != OFX::eImageUnPreMultiplied);
    int bpp = (depth == OFX::eBitDepthFloat) ? 4 : (depth == OFX::eBitDepthUByte ? 1 : 2);
    int comps = img->getPixelComponentCount() > 0 ? img->getPixelComponentCount() : 4;
    int step = comps * bpp;
    const float* src_data = premul_img.data.data();
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < dh; ++y) {
        int sy = std::clamp(y, 0, th - 1);
        char* drow = base + size_t(y) * size_t(row_bytes);
        for (int x = 0; x < dw; ++x) {
            int sx = std::clamp(x, 0, tw - 1);
            char* dp = drow + size_t(x) * size_t(step);
            size_t o = (size_t(sy) * size_t(tw) + size_t(sx)) * 4u;
            float r = src_data[o], g = src_data[o+1], bl = src_data[o+2], a = src_data[o+3];
            float orr, og, ob, oa;
            if (dst_premul) { oa = clamp01f(a); if (oa <= 0.0f) { orr = og = ob = 0.0f; } else { orr = std::min(sanitize(r), oa); og = std::min(sanitize(g), oa); ob = std::min(sanitize(bl), oa); } }
            else { premul_to_straight(r, g, bl, a, orr, og, ob, oa); orr = clamp01f(orr); og = clamp01f(og); ob = clamp01f(ob); }
            if (depth == OFX::eBitDepthFloat) {
                float* p = reinterpret_cast<float*>(dp);
                p[0] = orr; if (comps > 1) p[1] = og; if (comps > 2) p[2] = ob; if (comps > 3) p[3] = oa;
            } else if (depth == OFX::eBitDepthUByte) {
                unsigned char* p = reinterpret_cast<unsigned char*>(dp);
                p[0] = write_sample_uc(orr); if (comps > 1) p[1] = write_sample_uc(og); if (comps > 2) p[2] = write_sample_uc(ob); if (comps > 3) p[3] = write_sample_uc(oa);
                if (comps > 3 && p[3] == 0) { p[0] = p[1] = p[2] = 0; }
            } else {
                unsigned short* p = reinterpret_cast<unsigned short*>(dp);
                p[0] = write_sample_us(orr); if (comps > 1) p[1] = write_sample_us(og); if (comps > 2) p[2] = write_sample_us(ob); if (comps > 3) p[3] = write_sample_us(oa);
                if (comps > 3 && p[3] == 0) { p[0] = p[1] = p[2] = 0; }
            }
        }
    }
}

} // namespace ofx
} // namespace animecomp
