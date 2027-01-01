#pragma once

#include "animecomp/filters.h"
#include "animecomp/image.h"

namespace animecomp {

struct InnerFlareParams {
    float radius = 16.0f;
    float intensity = 1.0f;
    float flare_r = 1.0f;
    float flare_g = 0.9f;
    float flare_b = 0.7f;
    float threshold = 0.0f;
    float hyperbolic = 0.0f;
    BlendMode blend_mode = BlendMode::Screen;
    bool flare_only = false;
};

struct InnerFlareRotParams {
    float radius = 16.0f;
    float angle_deg = 45.0f;
    float length = 12.0f;
    float intensity = 1.0f;
    float flare_r = 1.0f;
    float flare_g = 0.9f;
    float flare_b = 0.7f;
    float threshold = 0.0f;
    float hyperbolic = 0.0f;
    BlendMode blend_mode = BlendMode::Screen;
    bool flare_only = false;
};

void render_inner_flare(const ImageRGBA& fg, ImageRGBA& dst, const InnerFlareParams& params);
void render_inner_flare_rot(const ImageRGBA& fg, ImageRGBA& dst, const InnerFlareRotParams& params);

} // namespace animecomp
