#pragma once

#include "animecomp/filters.h"
#include "animecomp/image.h"

namespace animecomp {

struct VFXParams {
    int vfx_mode = 0; // 0=Sputtering, 1=Star, 2=Lightning, 3=MuzzleFlash
    float center_x = 0.5f;
    float center_y = 0.5f;
    float radius = 0.25f;
    float density = 1.0f;
    float intensity = 1.0f;
    float fx_r = 1.0f, fx_g = 0.9f, fx_b = 0.6f;
    int seed = 1;
    bool fx_only = false;
};

struct UtilityFilterParams {
    int filter_mode = 0; // 0=FloodFill, 1=Emboss, 2=Gradient, 3=Hyperbolic, 4=LogicGray, 5=Mosaic, 6=RandomMosaic, 7=Mult, 8=Posterization, 9=Threshold, 10=ColorSampler, 11=ColorSpaceInvert
    float seed_x = 0.5f;
    float seed_y = 0.5f;
    float tolerance = 0.1f;
    float amount = 1.0f;
    int block_size = 8;
    int levels = 6;
    float fill_r = 1.0f, fill_g = 0.0f, fill_b = 0.0f;
    int seed = 1;
};

void render_vfx(const ImageRGBA& fg, ImageRGBA& dst, const VFXParams& params);
void render_utility_filter(const ImageRGBA& fg, ImageRGBA& dst, const UtilityFilterParams& params);

} // namespace animecomp
