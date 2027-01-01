#pragma once

#include "animecomp/filters.h"
#include "animecomp/image.h"

namespace animecomp {

struct FinishFXParams {
    int fx_mode = 0; // 0=CameraShake, 1=RGBShifter, 2=Chroma, 3=Grain, 4=SimplexNoise
    float amplitude = 4.0f;
    float shift_x = 3.0f;
    float shift_y = 0.0f;
    float amount = 0.15f;
    float scale = 16.0f;
    int seed = 1;
    int frame = 0;
};

struct ActionLinesParams {
    int line_mode = 0; // 0=BurstLines, 1=RadialLines, 2=SpeedLines, 3=TouchLines
    float center_x = 0.5f;
    float center_y = 0.5f;
    float angle_deg = 0.0f;
    float density = 1.0f;
    float inner_radius = 0.25f;
    float line_r = 1.0f, line_g = 1.0f, line_b = 1.0f;
    float opacity = 0.8f;
    int seed = 1;
};

struct AnimeMotionParams {
    int motion_mode = 0; // 0=LineBoil(A1), 1=HeatHaze(A2a), 2=Shockwave(A2b), 3=Jitter(A3)
    float amplitude = 2.0f;
    float frequency = 12.0f;
    int hold_frames = 3;
    int frame = 0;
    int seed = 1;
    bool line_mask_protect = false;
    float center_x = 0.5f;
    float center_y = 0.5f;
};

void render_finish_fx(const ImageRGBA& fg, ImageRGBA& dst, const FinishFXParams& params);
void render_action_lines(const ImageRGBA& fg, ImageRGBA& dst, const ActionLinesParams& params);
void render_anime_motion(const ImageRGBA& fg, ImageRGBA& dst, const AnimeMotionParams& params);

} // namespace animecomp
