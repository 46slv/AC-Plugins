#pragma once

#include "animecomp/filters.h"
#include "animecomp/image.h"

namespace animecomp {

struct TargetGradParams {
    int grad_mode = 0; // 0=Linear, 1=Radial
    float start_x = 0.0f;
    float start_y = 0.0f;
    float end_x = 1.0f;
    float end_y = 1.0f;
    float start_r = 1.0f, start_g = 0.8f, start_b = 0.2f;
    float end_r = 0.1f, end_g = 0.2f, end_b = 0.8f;
    float gamma = 1.0f;
    bool target_all = true;
    float target_r = 1.0f, target_g = 1.0f, target_b = 1.0f;
    float color_tolerance = 0.08f;
    float opacity = 1.0f;
    BlendMode blend_mode = BlendMode::Normal;
};

struct FsFlareParams {
    float radius = 16.0f;
    float intensity = 1.0f;
    float threshold = 0.5f;
    float flare_r = 1.0f, flare_g = 0.95f, flare_b = 0.85f;
    BlendMode blend_mode = BlendMode::Screen;
    bool clip_to_alpha = false;
    bool flare_only = false;
};

void render_target_grad(const ImageRGBA& fg, ImageRGBA& dst, const TargetGradParams& params);
void render_fs_flare(const ImageRGBA& fg, ImageRGBA& dst, const FsFlareParams& params);

} // namespace animecomp
