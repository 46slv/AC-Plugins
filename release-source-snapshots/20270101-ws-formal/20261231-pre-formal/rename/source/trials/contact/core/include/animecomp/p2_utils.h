#pragma once

#include "animecomp/filters.h"
#include "animecomp/image.h"

namespace animecomp {

struct ColorToolsParams {
    int tool_mode = 0; // 0=SelectColor, 1=ColorSwitch, 2=EdgeLine, 3=MainLineRepaint, 4=SelectiveColorBlur
    float target_r = 0.0f, target_g = 0.0f, target_b = 0.0f;
    float sec_r = 1.0f, sec_g = 1.0f, sec_b = 1.0f;
    float rep_r = 1.0f, rep_g = 0.0f, rep_b = 0.0f;
    float tolerance = 0.08f;
    float blur_radius = 4.0f;
    bool invert = false;
};

struct LineAlphaToolsParams {
    int tool_mode = 0; // 0=LineExtraction, 1=WhiteKeying_LineMatte, 2=Thin, 3=AlphaFill, 4=PremultiplyColor
    float threshold = 0.5f;
    float gamma = 1.0f;
    int iterations = 1;
    float fill_r = 0.0f, fill_g = 0.0f, fill_b = 0.0f;
    bool use_fill_color = false;
};

void render_color_tools(const ImageRGBA& fg, ImageRGBA& dst, const ColorToolsParams& params);
void render_line_alpha_tools(const ImageRGBA& fg, ImageRGBA& dst, const LineAlphaToolsParams& params);

} // namespace animecomp
