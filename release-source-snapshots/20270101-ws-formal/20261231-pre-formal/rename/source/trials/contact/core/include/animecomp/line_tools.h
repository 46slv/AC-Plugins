#pragma once

#include "animecomp/filters.h"
#include "animecomp/image.h"

namespace animecomp {

struct InkingLineBlurParams {
    float inking_r = 0.0f;
    float inking_g = 0.0f;
    float inking_b = 0.0f;
    float color_tolerance = 0.08f;
    int min_max = 0;
    float blur_radius = 4.0f;
    float hyperbolic = 0.0f;
    bool use_custom_color = false;
    float custom_r = 0.2f;
    float custom_g = 0.2f;
    float custom_b = 0.2f;
    bool blend_with_original = true;
};

struct CellLineEraserParams {
    float target_r = 1.0f;
    float target_g = 0.0f;
    float target_b = 0.0f;
    float color_tolerance = 0.08f;
    int max_iterations = 16;
    bool keep_unfilled = false;
    float fill_r = 1.0f;
    float fill_g = 1.0f;
    float fill_b = 1.0f;
    bool make_white_transparent = false;
};

void render_inking_line_blur(const ImageRGBA& fg, ImageRGBA& dst, const InkingLineBlurParams& params);
void render_cell_line_eraser(const ImageRGBA& fg, ImageRGBA& dst, const CellLineEraserParams& params);

} // namespace animecomp
