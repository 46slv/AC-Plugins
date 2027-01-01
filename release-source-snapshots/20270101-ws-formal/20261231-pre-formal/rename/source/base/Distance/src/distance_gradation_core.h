// AC DistanceGradation core API (Layer-2 contract; do not change signatures).
#pragma once

namespace dg {

enum InOut { IN_OUT_INSIDE = 0, IN_OUT_OUTSIDE = 1, IN_OUT_BOTH = 2 };
enum RenderMode { RENDER_RGB = 0, RENDER_LAYER = 1 };
enum InterpMode { INTERP_CONSTANT = 0, INTERP_LINEAR = 1, INTERP_SPHERE = 2, INTERP_POWER = 3 };
enum BlurMode { BLUR_NONE = 0, BLUR_NO_SCALE = 1, BLUR_SCALE = 2 };

struct Params {
    bool invert = false;
    InOut in_out = IN_OUT_INSIDE;
    int inside_threshold = 128;   // pixels, 0..1000
    int outside_threshold = 128;  // pixels, 0..1000
    RenderMode render_mode = RENDER_RGB;
    bool use_bg_color = false;
    float grad_color[3] = {1.0f, 0.0f, 0.0f};
    float bg_color[3] = {0.0f, 0.0f, 0.0f};
    InterpMode interp_mode = INTERP_LINEAR;
    float power = 1.0f;           // 0.01..5.0
    BlurMode blur_mode = BLUR_NONE;
    int blur_size = 0;            // pixels, 0..4096
    bool use_padding = false;
};

// alpha: width*height floats in [0,1]. out_x: width*height floats.
// Computes the normalized distance field X after threshold/normalize/blur,
// before invert/interpolation.
void compute_distance_field(const float* alpha, int width, int height,
                            const Params& p, float* out_x);

// src_rgba / dst_rgba: width*height*4 floats, premultiplied RGBA in [0,1].
void render(const float* src_rgba, float* dst_rgba, int width, int height,
            const Params& p);

}  // namespace dg
