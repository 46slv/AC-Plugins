#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace animecomp {

enum class AlphaMode : int {
    Premultiplied = 0,
    Straight = 1,
};

struct RGBA {
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
    float a = 0.0f;
};

struct ImageRGBA {
    int width = 0;
    int height = 0;
    AlphaMode alpha_mode = AlphaMode::Premultiplied;
    std::vector<float> data; // width * height * 4, R,G,B,A row-major

    ImageRGBA() = default;
    ImageRGBA(int w, int h, AlphaMode mode = AlphaMode::Premultiplied)
        : width(w), height(h), alpha_mode(mode),
          data(static_cast<size_t>(std::max(0, w)) * static_cast<size_t>(std::max(0, h)) * 4u, 0.0f) {}

    bool empty() const { return width <= 0 || height <= 0 || data.empty(); }
    size_t pixel_count() const {
        return static_cast<size_t>(std::max(0, width)) * static_cast<size_t>(std::max(0, height));
    }

    RGBA get(int x, int y) const {
        const int cx = std::clamp(x, 0, width - 1);
        const int cy = std::clamp(y, 0, height - 1);
        const size_t idx = (static_cast<size_t>(cy) * static_cast<size_t>(width) + static_cast<size_t>(cx)) * 4u;
        return {data[idx], data[idx + 1], data[idx + 2], data[idx + 3]};
    }

    void set(int x, int y, const RGBA& c) {
        if (x < 0 || x >= width || y < 0 || y >= height) return;
        const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) * 4u;
        data[idx] = c.r;
        data[idx + 1] = c.g;
        data[idx + 2] = c.b;
        data[idx + 3] = c.a;
    }
};

inline float clamp01(float v) {
    if (!std::isfinite(v)) return 0.0f;
    return std::clamp(v, 0.0f, 1.0f);
}

inline float sanitize_nonneg(float v) {
    if (!std::isfinite(v)) return 0.0f;
    return v < 0.0f ? 0.0f : v;
}

inline RGBA to_premultiplied(const RGBA& p, AlphaMode mode) {
    const float a = clamp01(p.a);
    if (a <= 0.0f) return {0.0f, 0.0f, 0.0f, 0.0f};
    if (mode == AlphaMode::Premultiplied) {
        return {std::isfinite(p.r) ? p.r : 0.0f,
                std::isfinite(p.g) ? p.g : 0.0f,
                std::isfinite(p.b) ? p.b : 0.0f,
                a};
    }
    return {(std::isfinite(p.r) ? p.r : 0.0f) * a,
            (std::isfinite(p.g) ? p.g : 0.0f) * a,
            (std::isfinite(p.b) ? p.b : 0.0f) * a,
            a};
}

inline RGBA to_straight(const RGBA& p, AlphaMode mode) {
    const float a = clamp01(p.a);
    if (a <= 1e-7f) return {0.0f, 0.0f, 0.0f, 0.0f};
    if (mode == AlphaMode::Straight) {
        return {std::isfinite(p.r) ? p.r : 0.0f,
                std::isfinite(p.g) ? p.g : 0.0f,
                std::isfinite(p.b) ? p.b : 0.0f,
                a};
    }
    const float inv = 1.0f / a;
    return {(std::isfinite(p.r) ? p.r : 0.0f) * inv,
            (std::isfinite(p.g) ? p.g : 0.0f) * inv,
            (std::isfinite(p.b) ? p.b : 0.0f) * inv,
            a};
}

inline float luma_rec709(float r, float g, float b) {
    return 0.2126f * r + 0.7152f * g + 0.0722f * b;
}

} // namespace animecomp
