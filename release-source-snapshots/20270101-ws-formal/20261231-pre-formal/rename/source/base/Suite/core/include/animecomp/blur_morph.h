#pragma once

#include "animecomp/filters.h"
#include "animecomp/image.h"

namespace animecomp {

struct CelBlurParams {
    float radius = 4.0f;
    bool protect_alpha_boundary = true;
    float edge_preserve = 0.0f;
    int iterations = 1;
};

struct MaxBlurParams {
    int mode = 2;     // 0=Max, 1=Min, 2=MaxBlur
    int radius = 4;
    float softness = 2.0f;
    int channels = 0; // 0=RGBA, 1=RGB, 2=Alpha
};

void render_cel_blur(const ImageRGBA& fg, ImageRGBA& dst, const CelBlurParams& params);
void render_max_blur(const ImageRGBA& fg, ImageRGBA& dst, const MaxBlurParams& params);

} // namespace animecomp
