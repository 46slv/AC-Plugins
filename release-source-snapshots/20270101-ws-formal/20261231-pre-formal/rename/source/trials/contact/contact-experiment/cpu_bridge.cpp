#include "animecomp/blur_morph.h"
#include <cstring>
#include <exception>
extern "C" int celblur_cpu(const float* data, float* output, int w, int h,
                           float radius, float edge, int protect, int iterations,
                           int mode, float tolerance, int protect_dark, float line_threshold,
                           const float* colors, int straight) {
    try {
        animecomp::ImageRGBA src(w,h,straight ? animecomp::AlphaMode::Straight : animecomp::AlphaMode::Premultiplied);
        std::memcpy(src.data.data(),data,src.data.size()*sizeof(float));
        animecomp::ImageRGBA dst;
        animecomp::CelBlurParams p;
        p.radius=radius; p.edge_preserve=edge; p.protect_alpha_boundary=protect!=0; p.iterations=iterations;
#ifdef CONTACT_CANDIDATE
        p.contact_mode=mode; p.color_tolerance=tolerance; p.protect_dark_lines=protect_dark!=0; p.line_threshold=line_threshold;
        p.color_a_r=colors[0]; p.color_a_g=colors[1]; p.color_a_b=colors[2];
        p.color_b_r=colors[3]; p.color_b_g=colors[4]; p.color_b_b=colors[5];
#else
        (void)mode; (void)tolerance; (void)protect_dark; (void)line_threshold; (void)colors;
#endif
        animecomp::render_cel_blur(src,dst,p);
        std::memcpy(output,dst.data.data(),dst.data.size()*sizeof(float));
        return 0;
    } catch (...) { return 1; }
}
