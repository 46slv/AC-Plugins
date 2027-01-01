#pragma once

#include "ac_common.h"

namespace ac {

enum SmootherMode : int {
    SMOOTH_STAIRCASE_AA = 0,
    SMOOTH_BOUNDARY_SOFTEN = 1
};

struct SmootherParams {
    SmootherMode mode = SMOOTH_STAIRCASE_AA;
    float strength = 1.0f;
    float edge_threshold = 0.05f;
    int search_range = 16;
    float soften_radius = 2.0f;
    int iterations = 1;
    float corner_preserve = 0.75f;
    bool alpha_aware = true;
    MaskChannel mask_channel = MASK_CH_ALPHA;
    bool invert_mask = false;
    float mask_floor = 0.05f;
    bool protect_dark_lines = false;
    float line_threshold = 0.12f;
};

// Render AC Smoother on premultiplied float RGBA src -> dst (W x H).
// mask is optional (mask.data == nullptr means unconnected -> 1.0 everywhere).
void render_smoother(const float* src_rgba, float* dst_rgba, int W, int H,
                     const MaskView& mask, const SmootherParams& params);

} // namespace ac
