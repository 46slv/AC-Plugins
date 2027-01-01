#pragma once

#include "animecomp/filters.h"
#include "animecomp/image.h"

namespace animecomp {

struct OutlineParams {
    int thickness = 2;
    int position = 0; // 0=Outer, 1=Inner, 2=Center
    float softness = 0.0f;
    float color_r = 0.0f, color_g = 0.0f, color_b = 0.0f;
    float opacity = 1.0f;
    bool outline_only = false;
};

struct CellEmbossParams {
    float angle_deg = 45.0f;
    float distance = 4.0f;
    float softness = 1.0f;
    float strength = 0.7f;
    float hi_r = 1.0f, hi_g = 1.0f, hi_b = 1.0f;
    float sh_r = 0.1f, sh_g = 0.1f, sh_b = 0.2f;
};

void render_outline(const ImageRGBA& fg, ImageRGBA& dst, const OutlineParams& params);
void render_cell_emboss(const ImageRGBA& fg, ImageRGBA& dst, const CellEmbossParams& params);

} // namespace animecomp
