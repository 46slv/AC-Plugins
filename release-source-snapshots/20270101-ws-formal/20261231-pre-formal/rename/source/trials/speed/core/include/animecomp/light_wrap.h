#pragma once

#include "animecomp/filters.h"
#include "animecomp/image.h"

namespace animecomp {

struct LightWrapParams {
    float wrap_width = 12.0f;
    float intensity = 0.75f;
    float luma_threshold = 0.2f;
    float bg_blur = 6.0f;
    float tint_r = 1.0f;
    float tint_g = 1.0f;
    float tint_b = 1.0f;
    BlendMode blend_mode = BlendMode::Screen;
    bool wrap_only = false;
};

// Renders Light Wrap into dst (Premultiplied RGBA, same dimensions as fg).
// bg may be empty (treated as all-zero transparent black).
void render_light_wrap(const ImageRGBA& fg, const ImageRGBA& bg, ImageRGBA& dst, const LightWrapParams& params);

} // namespace animecomp
