#pragma once

#include "ac_common.h"

namespace ac {

static constexpr int kMaxKeyColors = 8;

enum MatchMode : int {
    MATCH_RGB_MAX = 0,
    MATCH_RGB_EUCLIDEAN = 1,
    MATCH_OKLAB = 2
};

enum SelectionMode : int {
    SELECT_FILL = 0,
    SELECT_SEAM = 1,
    SELECT_EDGE = 2
};

enum KeyOutputMode : int {
    KEY_OUT_RGBA = 0,
    KEY_OUT_MATTE = 1,
    KEY_OUT_OVERLAY = 2
};

struct ColorKeyParams {
    bool enabled[kMaxKeyColors] = {true, false, false, false, false, false, false, false};
    float colors[kMaxKeyColors][3] = {
        {0.0f, 0.0f, 0.0f},
        {1.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f},
        {0.0f, 0.0f, 1.0f},
        {1.0f, 1.0f, 0.0f},
        {0.0f, 1.0f, 1.0f},
        {1.0f, 0.0f, 1.0f},
        {1.0f, 1.0f, 1.0f}
    };
    MatchMode match_mode = MATCH_RGB_MAX;
    float tolerance = 0.02f;
    float softness = 0.0f;
    SelectionMode selection_mode = SELECT_FILL;
    bool ignore_transparent = true;
    bool include_alpha_in_invert = false;
    int expand = 0;
    float edge_soften = 0.0f;
    // Optional full-frame, 8-connected cleanup of tiny near-match regions.
    // 0 is byte-for-byte legacy matching; exact selected small fills survive by default.
    int isolated_max_area = 0;
    float isolated_core_tolerance = 0.001f;
    bool preserve_exact_small = true;
    bool invert_matte = false;
    KeyOutputMode output_mode = KEY_OUT_RGBA;
    MaskChannel mask_channel = MASK_CH_ALPHA;
    bool invert_input_mask = false;
};

// Render AC ColorKey on premultiplied float RGBA src -> dst (W x H).
// mask is optional (mask.data == nullptr means unconnected -> 1.0 everywhere).
void render_colorkey(const float* src_rgba, float* dst_rgba, int W, int H,
                     const MaskView& mask, const ColorKeyParams& params);

} // namespace ac
