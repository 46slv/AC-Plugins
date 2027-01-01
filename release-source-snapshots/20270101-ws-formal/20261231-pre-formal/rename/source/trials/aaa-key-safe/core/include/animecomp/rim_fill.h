#pragma once

#include "animecomp/filters.h"
#include "animecomp/image.h"

namespace animecomp {

struct RimFillParams {
    float angle_deg = 45.0f;
    float distance = 6.0f;
    float softness = 1.5f;
    float rim_r = 1.0f;
    float rim_g = 0.95f;
    float rim_b = 0.85f;
    float opacity = 1.0f;
    BlendMode blend_mode = BlendMode::Screen;
    bool rim_only = false;
    bool treat_white_transparent = false;
};

void render_rim_fill(const ImageRGBA& fg, ImageRGBA& dst, const RimFillParams& params);

} // namespace animecomp
