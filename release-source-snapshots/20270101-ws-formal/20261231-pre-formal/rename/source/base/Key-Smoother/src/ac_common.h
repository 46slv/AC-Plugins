#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace ac {

static constexpr float kAlphaEps = 1.5f / 255.0f;

enum MaskChannel : int {
    MASK_CH_ALPHA = 0,
    MASK_CH_LUMA = 1,
    MASK_CH_RED = 2
};

inline float finite_or(float v, float fallback = 0.0f) {
    return std::isfinite(v) ? v : fallback;
}

inline float clamp01(float v) {
    if (!std::isfinite(v) || v <= 0.0f) return 0.0f;
    return (v >= 1.0f) ? 1.0f : v;
}

inline float luma_rec709(float r, float g, float b) {
    return 0.2126f * r + 0.7152f * g + 0.0722f * b;
}

inline float srgb_to_linear(float c) {
    c = clamp01(c);
    return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

// Bjorn Ottosson OKLab conversion from sRGB [0,1].
inline void srgb_to_oklab(float r, float g, float b, float& L, float& oa, float& ob) {
    const float lr = srgb_to_linear(r);
    const float lg = srgb_to_linear(g);
    const float lb = srgb_to_linear(b);

    const float l = 0.4122214708f * lr + 0.5363325363f * lg + 0.0514459929f * lb;
    const float m = 0.2119034982f * lr + 0.6806995451f * lg + 0.1073969566f * lb;
    const float s = 0.0883024619f * lr + 0.2817188376f * lg + 0.6299787005f * lb;

    const float l_ = std::cbrtf(l > 0.0f ? l : 0.0f);
    const float m_ = std::cbrtf(m > 0.0f ? m : 0.0f);
    const float s_ = std::cbrtf(s > 0.0f ? s : 0.0f);

    L  = 0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_;
    oa = 1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_;
    ob = 0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_;
}

// Optional mask image view aligned to src dimensions (W x H).
// If data == nullptr, mask is disconnected (effective raw mask = 1.0 everywhere).
// If comps == 1, data holds W*H single-channel float values.
// If comps == 4, data holds W*H premultiplied float RGBA values.
struct MaskView {
    const float* data = nullptr;
    int comps = 0;
};

inline float sample_mask_view(const MaskView& mv, size_t idx, MaskChannel ch, bool invert_mask) {
    if (!mv.data || (mv.comps != 1 && mv.comps != 4)) return 1.0f;
    float v = 0.0f;
    if (mv.comps == 1) {
        v = clamp01(mv.data[idx]);
    } else {
        const float* p = mv.data + idx * 4u;
        if (ch == MASK_CH_ALPHA) {
            v = clamp01(p[3]);
        } else if (ch == MASK_CH_LUMA) {
            v = clamp01(luma_rec709(finite_or(p[0]), finite_or(p[1]), finite_or(p[2])));
        } else {
            v = clamp01(p[0]);
        }
    }
    return invert_mask ? (1.0f - v) : v;
}

} // namespace ac
