#pragma once

#include "animecomp/filters.h"
#include "animecomp/image.h"

namespace animecomp {

struct AnimeSmootherParams {
    float strength = 0.8f;
    float edge_threshold = 0.08f;
    int search_length = 8;
    bool alpha_aware = true;
};

struct UVMapParams {
    float u_offset = 0.0f;
    float v_offset = 0.0f;
    float u_scale = 1.0f;
    float v_scale = 1.0f;
    bool flip_v = false;
    int wrap_mode = 0; // 0=Clamp, 1=Repeat, 2=Transparent
};

void render_anime_smoother(const ImageRGBA& fg, ImageRGBA& dst, const AnimeSmootherParams& params);
void render_uv_map(const ImageRGBA& tex, const ImageRGBA& uv, ImageRGBA& dst, const UVMapParams& params);

} // namespace animecomp
