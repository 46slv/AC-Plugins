// Contract tests for AC DistanceGradation core (Layer-2 owned; do not modify).
// Build: target contract_tests -> build/Release/contract_tests.exe
#include "distance_gradation_core.h"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace dg;

static int g_total = 0;
static int g_fail = 0;

static void check_near(float actual, float expected, float tol, const char* what, int idx) {
    ++g_total;
    if (!(std::fabs(actual - expected) <= tol)) {
        ++g_fail;
        std::printf("FAIL %s[%d]: actual=%.7f expected=%.7f tol=%.7f\n", what, idx, actual, expected, tol);
    }
}

static void check_field(const std::vector<float>& alpha, int w, int h, const Params& p,
                        const std::vector<float>& expected, const char* what) {
    std::vector<float> x(static_cast<size_t>(w) * h, -999.0f);
    compute_distance_field(alpha.data(), w, h, p, x.data());
    for (size_t i = 0; i < expected.size(); ++i)
        check_near(x[i], expected[i], 1e-5f, what, static_cast<int>(i));
}

// Premultiplied input with straight RGB = rgb (alpha 0/1 mask).
static std::vector<float> make_input(const std::vector<float>& alpha,
                                     const std::vector<float>& rgb) {
    std::vector<float> src(alpha.size() * 4, 0.0f);
    for (size_t i = 0; i < alpha.size(); ++i) {
        const float a = alpha[i];
        src[i * 4 + 0] = rgb[i * 3 + 0] * a;
        src[i * 4 + 1] = rgb[i * 3 + 1] * a;
        src[i * 4 + 2] = rgb[i * 3 + 2] * a;
        src[i * 4 + 3] = a;
    }
    return src;
}

static std::vector<float> zero_rgb(size_t pixels) {
    return std::vector<float>(pixels * 3, 0.0f);
}

static std::vector<float> render_alpha(const std::vector<float>& alpha, int w, int h,
                                       const Params& p) {
    const std::vector<float> rgb = zero_rgb(alpha.size());
    const std::vector<float> src = make_input(alpha, rgb);
    std::vector<float> dst(alpha.size() * 4, -999.0f);
    render(src.data(), dst.data(), w, h, p);
    return dst;
}

static void check_alpha(const std::vector<float>& alpha, int w, int h, const Params& p,
                        const std::vector<float>& expected_a, const char* what) {
    const std::vector<float> dst = render_alpha(alpha, w, h, p);
    for (size_t i = 0; i < expected_a.size(); ++i)
        check_near(dst[i * 4 + 3], expected_a[i], 1e-5f, what, static_cast<int>(i));
}

static void check_rgba_pixel(const std::vector<float>& dst, int idx,
                             float r, float g, float b, float a, const char* what) {
    check_near(dst[idx * 4 + 0], r, 1e-5f, what, idx * 4 + 0);
    check_near(dst[idx * 4 + 1], g, 1e-5f, what, idx * 4 + 1);
    check_near(dst[idx * 4 + 2], b, 1e-5f, what, idx * 4 + 2);
    check_near(dst[idx * 4 + 3], a, 1e-5f, what, idx * 4 + 3);
}

int main() {
    const std::vector<float> m7 = {0, 0, 1, 1, 1, 0, 0};

    // 1. Field: inside linear, default params.
    {
        Params p;
        check_field(m7, 7, 1, p, {0, 0, 0.5f, 1, 0.5f, 0, 0}, "field_inside_linear");
    }

    // 2. Render inside linear, RGB, no bg, grad=(1,0,0).
    {
        Params p;
        check_alpha(m7, 7, 1, p, {0, 0, 0.5f, 0, 0.5f, 0, 0}, "render_inside_linear");
        const std::vector<float> dst = render_alpha(m7, 7, 1, p);
        check_rgba_pixel(dst, 2, 0.5f, 0.0f, 0.0f, 0.5f, "render_inside_linear_px2");
        check_rgba_pixel(dst, 3, 0.0f, 0.0f, 0.0f, 0.0f, "render_inside_linear_px3");
    }

    // 3. Invert=true keeps X (near boundary transparent, far opaque).
    {
        Params p;
        p.invert = true;
        check_alpha(m7, 7, 1, p, {0, 0, 0.5f, 1, 0.5f, 0, 0}, "render_invert");
    }

    // 4. Outside linear.
    {
        Params p;
        p.in_out = IN_OUT_OUTSIDE;
        check_alpha(m7, 7, 1, p, {0, 0.5f, 0, 0, 0, 0.5f, 0}, "render_outside");
    }

    // 5. Both linear.
    {
        Params p;
        p.in_out = IN_OUT_BOTH;
        check_alpha(m7, 7, 1, p, {0, 0.5f, 0.5f, 0, 0.5f, 0.5f, 0}, "render_both");
    }

    // 6. Threshold truncation (9x1, threshold=2).
    {
        Params p;
        p.inside_threshold = 2;
        const std::vector<float> m9 = {0, 0, 1, 1, 1, 1, 1, 0, 0};
        check_alpha(m9, 9, 1, p, {0, 0, 0.5f, 0, 0, 0, 0.5f, 0, 0}, "threshold_truncation");
    }

    // 7. Constant interpolation (threshold=1).
    {
        Params p;
        p.inside_threshold = 1;
        p.interp_mode = INTERP_CONSTANT;
        check_alpha(m7, 7, 1, p, {0, 0, 1, 0, 1, 0, 0}, "constant_interp");
    }

    // 8. Sphere interpolation.
    {
        Params p;
        p.interp_mode = INTERP_SPHERE;
        check_alpha(m7, 7, 1, p, {0, 0, 0.8660254f, 0, 0.8660254f, 0, 0}, "sphere_interp");
    }

    // 9. Power interpolation (power=2).
    {
        Params p;
        p.interp_mode = INTERP_POWER;
        p.power = 2.0f;
        check_alpha(m7, 7, 1, p, {0, 0, 0.25f, 0, 0.25f, 0, 0}, "power_interp");
    }

    // 10. Power=1 equals linear.
    {
        Params p;
        p.interp_mode = INTERP_POWER;
        p.power = 1.0f;
        check_alpha(m7, 7, 1, p, {0, 0, 0.5f, 0, 0.5f, 0, 0}, "power_one_equals_linear");
    }

    // 11. Use Background Color (RGB mode).
    {
        Params p;
        p.use_bg_color = true;
        p.grad_color[0] = 1.0f; p.grad_color[1] = 0.0f; p.grad_color[2] = 0.0f;
        p.bg_color[0] = 0.0f; p.bg_color[1] = 0.0f; p.bg_color[2] = 1.0f;
        const std::vector<float> dst = render_alpha(m7, 7, 1, p);
        check_rgba_pixel(dst, 2, 0.5f, 0.0f, 0.5f, 1.0f, "use_bg_rgb_px2");
        check_rgba_pixel(dst, 3, 0.0f, 0.0f, 1.0f, 1.0f, "use_bg_rgb_px3");
        check_rgba_pixel(dst, 0, 0.0f, 0.0f, 0.0f, 0.0f, "use_bg_rgb_px0");
    }

    // 12. Layer mode, no bg.
    {
        Params p;
        p.render_mode = RENDER_LAYER;
        std::vector<float> rgb(7 * 3, 0.0f);
        for (int i = 2; i <= 4; ++i) {
            rgb[i * 3 + 0] = 0.2f; rgb[i * 3 + 1] = 0.4f; rgb[i * 3 + 2] = 0.6f;
        }
        const std::vector<float> src = make_input(m7, rgb);
        std::vector<float> dst(7 * 4, -999.0f);
        render(src.data(), dst.data(), 7, 1, p);
        check_rgba_pixel(dst, 2, 0.1f, 0.2f, 0.3f, 0.5f, "layer_no_bg_px2");
        check_rgba_pixel(dst, 3, 0.0f, 0.0f, 0.0f, 0.0f, "layer_no_bg_px3");
    }

    // 13. Layer mode with bg.
    {
        Params p;
        p.render_mode = RENDER_LAYER;
        p.use_bg_color = true;
        p.bg_color[0] = 0.0f; p.bg_color[1] = 0.0f; p.bg_color[2] = 1.0f;
        std::vector<float> rgb(7 * 3, 0.0f);
        for (int i = 2; i <= 4; ++i) {
            rgb[i * 3 + 0] = 0.2f; rgb[i * 3 + 1] = 0.4f; rgb[i * 3 + 2] = 0.6f;
        }
        const std::vector<float> src = make_input(m7, rgb);
        std::vector<float> dst(7 * 4, -999.0f);
        render(src.data(), dst.data(), 7, 1, p);
        check_rgba_pixel(dst, 2, 0.1f, 0.2f, 0.8f, 1.0f, "layer_with_bg_px2");
        check_rgba_pixel(dst, 3, 0.0f, 0.0f, 1.0f, 1.0f, "layer_with_bg_px3");
    }

    // 14. Blur No Scale (box, ksize=3).
    {
        Params p;
        p.blur_mode = BLUR_NO_SCALE;
        p.blur_size = 1;
        const std::vector<float> m5 = {0, 1, 1, 1, 0};
        check_alpha(m5, 5, 1, p, {0, 0.5f, 0.3333333f, 0.5f, 0}, "blur_box");
    }

    // 15. Blur (Gaussian, ksize=3, sigma=0.8).
    {
        Params p;
        p.blur_mode = BLUR_SCALE;
        p.blur_size = 1;
        const std::vector<float> m5 = {0, 1, 1, 1, 0};
        check_alpha(m5, 5, 1, p, {0, 0.5f, 0.23899425f, 0.5f, 0}, "blur_gauss");
    }

    // 16. Blur size 0 = no blur.
    {
        Params p;
        p.blur_mode = BLUR_SCALE;
        p.blur_size = 0;
        const std::vector<float> m5 = {0, 1, 1, 1, 0};
        check_alpha(m5, 5, 1, p, {0, 0.5f, 0, 0.5f, 0}, "blur_size_zero");
    }

    // 17. Use Padding: 3x3 all-inside mask gets transparent border on all sides.
    // All-around padding puts 0s above/below/left/right: border pixels are at
    // distance 1 from the padded 0s, the center at distance 2. raw_max=2, so
    // X={0.5 border, 1 center}; invert=false -> X2={0.5 border, 0 center}.
    {
        Params p;
        p.use_padding = true;
        const std::vector<float> m9 = {1, 1, 1, 1, 1, 1, 1, 1, 1};
        check_alpha(m9, 3, 3, p,
                    {0.5f, 0.5f, 0.5f,
                     0.5f, 0.0f, 0.5f,
                     0.5f, 0.5f, 0.5f}, "padding");
    }

    // 18. Degenerate mask (all outside).
    {
        Params p;
        const std::vector<float> m3 = {0, 0, 0};
        check_alpha(m3, 3, 1, p, {0, 0, 0}, "degenerate_no_bg");
        p.use_bg_color = true;
        p.bg_color[0] = 0.0f; p.bg_color[1] = 0.0f; p.bg_color[2] = 1.0f;
        const std::vector<float> dst = render_alpha(m3, 3, 1, p);
        for (int i = 0; i < 3; ++i)
            check_rgba_pixel(dst, i, 0.0f, 0.0f, 1.0f, 1.0f, "degenerate_bg");
    }

    // 19. Both with different thresholds.
    {
        Params p;
        p.in_out = IN_OUT_BOTH;
        p.inside_threshold = 1;
        p.outside_threshold = 2;
        check_alpha(m7, 7, 1, p, {0, 0.5f, 0, 0, 0, 0.5f, 0}, "both_diff_thresholds");
    }

    // 20. Constant + blur.
    {
        Params p;
        p.interp_mode = INTERP_CONSTANT;
        p.inside_threshold = 1;
        p.blur_mode = BLUR_NO_SCALE;
        p.blur_size = 1;
        const std::vector<float> m5 = {0, 1, 1, 1, 0};
        check_alpha(m5, 5, 1, p, {0, 0.6666667f, 0.6666667f, 0.6666667f, 0}, "constant_blur");
    }

    // 21. Euclidean 2D distance (cross mask in 5x5).
    {
        Params p;
        std::vector<float> alpha(25, 0.0f);
        alpha[2 * 5 + 2] = 1.0f;
        alpha[2 * 5 + 1] = 1.0f;
        alpha[2 * 5 + 3] = 1.0f;
        alpha[1 * 5 + 2] = 1.0f;
        alpha[3 * 5 + 2] = 1.0f;
        const std::vector<float> dst = render_alpha(alpha, 5, 5, p);
        check_near(dst[(2 * 5 + 1) * 4 + 3], 0.2928932f, 1e-5f, "euclidean_2d_arm", 0);
        check_near(dst[(2 * 5 + 2) * 4 + 3], 0.0f, 1e-5f, "euclidean_2d_center", 0);
        check_near(dst[(0 * 5 + 0) * 4 + 3], 0.0f, 1e-5f, "euclidean_2d_corner", 0);
    }

    // 22. Outside with bg.
    {
        Params p;
        p.in_out = IN_OUT_OUTSIDE;
        p.use_bg_color = true;
        p.grad_color[0] = 1.0f; p.grad_color[1] = 0.0f; p.grad_color[2] = 0.0f;
        p.bg_color[0] = 0.0f; p.bg_color[1] = 0.0f; p.bg_color[2] = 1.0f;
        const std::vector<float> dst = render_alpha(m7, 7, 1, p);
        check_rgba_pixel(dst, 0, 0.0f, 0.0f, 1.0f, 1.0f, "outside_with_bg_px0");
        check_rgba_pixel(dst, 1, 0.5f, 0.0f, 0.5f, 1.0f, "outside_with_bg_px1");
        check_rgba_pixel(dst, 2, 0.0f, 0.0f, 0.0f, 0.0f, "outside_with_bg_px2");
    }

    // 23. Both with bg.
    {
        Params p;
        p.in_out = IN_OUT_BOTH;
        p.use_bg_color = true;
        p.grad_color[0] = 1.0f; p.grad_color[1] = 0.0f; p.grad_color[2] = 0.0f;
        p.bg_color[0] = 0.0f; p.bg_color[1] = 0.0f; p.bg_color[2] = 1.0f;
        const std::vector<float> dst = render_alpha(m7, 7, 1, p);
        check_rgba_pixel(dst, 0, 0.0f, 0.0f, 1.0f, 1.0f, "both_with_bg_px0");
        check_rgba_pixel(dst, 1, 0.5f, 0.0f, 0.5f, 1.0f, "both_with_bg_px1");
        check_rgba_pixel(dst, 3, 0.0f, 0.0f, 1.0f, 1.0f, "both_with_bg_px3");
    }

    // 24. Invert + Sphere.
    {
        Params p;
        p.invert = true;
        p.interp_mode = INTERP_SPHERE;
        check_alpha(m7, 7, 1, p, {0, 0, 0.8660254f, 1, 0.8660254f, 0, 0}, "invert_sphere");
    }

    // 25. Threshold 0 (non-constant clamps to 1).
    {
        Params p;
        p.inside_threshold = 0;
        check_alpha(m7, 7, 1, p, {0, 0, 0, 0, 0, 0, 0}, "threshold_zero_linear");
    }

    // 26. Both field (compute_distance_field).
    {
        Params p;
        p.in_out = IN_OUT_BOTH;
        check_field(m7, 7, 1, p, {1, 0.5f, 0.5f, 1, 0.5f, 0.5f, 1}, "both_field");
    }

    // 27. RGB no bg with non-default grad color.
    {
        Params p;
        p.grad_color[0] = 0.2f; p.grad_color[1] = 0.4f; p.grad_color[2] = 0.6f;
        const std::vector<float> dst = render_alpha(m7, 7, 1, p);
        check_rgba_pixel(dst, 2, 0.1f, 0.2f, 0.3f, 0.5f, "rgb_grad_color_px2");
    }

    if (g_fail == 0) {
        std::printf("ALL CONTRACT TESTS PASSED (%d/%d)\n", g_total, g_total);
        return 0;
    }
    std::printf("CONTRACT TESTS FAILED: %d failures out of %d checks\n", g_fail, g_total);
    return 1;
}
