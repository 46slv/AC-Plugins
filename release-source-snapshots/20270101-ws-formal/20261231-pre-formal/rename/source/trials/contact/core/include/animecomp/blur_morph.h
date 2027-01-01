#pragma once

#include "animecomp/filters.h"
#include "animecomp/image.h"

namespace animecomp {

struct CelBlurParams {
    float radius = 4.0f;
    bool protect_alpha_boundary = true;
    float edge_preserve = 0.0f;
    int iterations = 1;
    // Contact-only mode is the animation workflow; legacy remains explicitly selectable.
    int contact_mode = 0; // 0=Auto contact, 1=Selected pair, 2=Legacy
    float color_tolerance = 0.015f;
    bool protect_dark_lines = true;
    float line_threshold = 0.08f;
    float color_a_r=0.8f, color_a_g=0.6f, color_a_b=0.4f;
    float color_b_r=0.4f, color_b_g=0.3f, color_b_b=0.2f;
};

struct MaxBlurParams {
    int mode = 2;     // 0=Max, 1=Min, 2=MaxBlur
    int radius = 4;
    float softness = 2.0f;
    int channels = 0; // 0=RGBA, 1=RGB, 2=Alpha
};

void render_cel_blur_contact(const ImageRGBA& fg, ImageRGBA& dst, const CelBlurParams& params);
// Host-address-space only. Source/destination must be nonoverlapping Float
// RGBA buffers with full-frame signed row bytes; output is premultiplied.
bool render_cel_blur_contact_float_host(const void* src, int src_row_bytes, AlphaMode src_mode,
                                       void* dst, int dst_row_bytes, int width, int height,
                                       const CelBlurParams& params);
void render_cel_blur(const ImageRGBA& fg, ImageRGBA& dst, const CelBlurParams& params);
void render_max_blur(const ImageRGBA& fg, ImageRGBA& dst, const MaxBlurParams& params);

} // namespace animecomp
