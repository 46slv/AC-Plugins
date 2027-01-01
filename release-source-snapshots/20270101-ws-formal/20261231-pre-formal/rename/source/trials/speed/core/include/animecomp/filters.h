#pragma once

#include "animecomp/image.h"

#include <vector>

namespace animecomp {

enum class BlendMode : int {
    Normal = 0,
    Screen = 1,
    Add = 2,
    Multiply = 3,
    Lighten = 4,
};

// Separable Gaussian blur on a single-channel float buffer (replicated border).
// sigma <= 0 copies src to dst unchanged.
void gaussian_blur_1ch(const float* src, float* dst, int width, int height, float sigma);

// Separable Gaussian blur on an RGBA float buffer (4 interleaved channels, replicated border).
// sigma <= 0 copies src to dst unchanged.
void gaussian_blur_rgba(const float* src, float* dst, int width, int height, float sigma);

// Separable Box blur on a single-channel float buffer (radius <= 0 copies src to dst).
void box_blur_1ch(const float* src, float* dst, int width, int height, int radius);

// Directional blur along angle_deg (0 = +X right, 90 = +Y down) with given radius in pixels.
void directional_blur_1ch(const float* src, float* dst, int width, int height, float radius, float angle_deg);

// Premultiplied-safe blend of effect color (straight RGB + effect mask/alpha in [0,1])
// onto a premultiplied base pixel. Output is premultiplied RGBA with alpha in [0,1]
// and guaranteed zero RGB when output alpha == 0.
RGBA blend_over_premul(const RGBA& base_premul,
                       float fx_r, float fx_g, float fx_b,
                       float fx_mask,
                       float opacity,
                       BlendMode mode,
                       bool preserve_base_alpha = true);

// Enforce premultiplied alpha hygiene: finite values, alpha in [0,1], RGB=0 when alpha<=0.
void sanitize_premul_image(ImageRGBA& img);

} // namespace animecomp
