// Independent Layer-2 contract tests for AC ColorKey and AC Smoother.
// Do NOT weaken or modify from Layer-3 worker.
#include "ac_colorkey_core.h"
#include "ac_smoother_core.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* label) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::printf("  [FAIL] %s\n", label);
    }
}

void check_near(float actual, float expected, float tol, const char* label) {
    ++g_checks;
    if (!std::isfinite(actual) || std::fabs(actual - expected) > tol) {
        ++g_fails;
        std::printf("  [FAIL] %s: actual=%.6f expected=%.6f (tol=%.6f)\n", label, actual, expected, tol);
    }
}

void set_px(std::vector<float>& img, int W, int x, int y, float r, float g, float b, float a) {
    size_t o = (static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 4u;
    img[o + 0] = r;
    img[o + 1] = g;
    img[o + 2] = b;
    img[o + 3] = a;
}

const float* get_px(const std::vector<float>& img, int W, int x, int y) {
    return &img[(static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 4u];
}

void check_premul_invariants(const std::vector<float>& img, int W, int H, const char* tag) {
    bool ok = true;
    for (int i = 0; i < W * H; ++i) {
        float r = img[i * 4 + 0], g = img[i * 4 + 1], b = img[i * 4 + 2], a = img[i * 4 + 3];
        if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b) || !std::isfinite(a)) { ok = false; break; }
        if (a < -1e-5f || a > 1.0001f) { ok = false; break; }
        if (r < -1e-5f || g < -1e-5f || b < -1e-5f) { ok = false; break; }
        if (r > a + 1e-4f || g > a + 1e-4f || b > a + 1e-4f) { ok = false; break; }
    }
    check(ok, tag);
}

// ---------------------------------------------------------------------------
// AC ColorKey Contract Tests
// ---------------------------------------------------------------------------

void test_colorkey_strict_and_multi_color() {
    std::printf("--- ColorKey: strict single & 5-color fill ---\n");
    const int W = 8, H = 4;
    std::vector<float> src(W * H * 4, 0.0f);
    // 5 distinct cel colors + 1 non-selected color + 1 near-miss color + 1 transparent
    const float cols[8][4] = {
        {0.95f, 0.80f, 0.70f, 1.0f}, // 0: skin base
        {0.82f, 0.62f, 0.54f, 1.0f}, // 1: skin shadow 1
        {0.66f, 0.44f, 0.40f, 1.0f}, // 2: skin shadow 2
        {1.00f, 0.92f, 0.84f, 1.0f}, // 3: skin highlight
        {0.20f, 0.35f, 0.80f, 1.0f}, // 4: hair blue
        {0.05f, 0.05f, 0.05f, 1.0f}, // 5: black ink line (not selected)
        {0.95f, 0.80f, 0.75f, 1.0f}, // 6: near-miss (+0.05 on B)
        {0.00f, 0.00f, 0.00f, 0.0f}, // 7: transparent BG
    };
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            set_px(src, W, x, y, cols[x][0], cols[x][1], cols[x][2], cols[x][3]);

    ac::ColorKeyParams p;
    p.match_mode = ac::MATCH_RGB_MAX;
    p.tolerance = 0.02f;
    p.softness = 0.0f;
    p.output_mode = ac::KEY_OUT_MATTE;
    for (int k = 0; k < 5; ++k) {
        p.enabled[k] = true;
        p.colors[k][0] = cols[k][0];
        p.colors[k][1] = cols[k][1];
        p.colors[k][2] = cols[k][2];
    }
    std::vector<float> dst(W * H * 4, 0.0f);
    ac::render_colorkey(src.data(), dst.data(), W, H, ac::MaskView{}, p);

    for (int k = 0; k < 5; ++k) {
        const float* px = get_px(dst, W, k, 1);
        check_near(px[0], 1.0f, 1e-4f, "5-color fill matched R=1");
        check_near(px[3], 1.0f, 1e-4f, "5-color fill matched A=1");
    }
    check_near(get_px(dst, W, 5, 1)[3], 0.0f, 1e-4f, "black line excluded");
    check_near(get_px(dst, W, 6, 1)[3], 0.0f, 1e-4f, "near-miss (+0.05 > tol 0.02) excluded");
    check_near(get_px(dst, W, 7, 1)[3], 0.0f, 1e-4f, "transparent excluded");

    // Softness linear ramp check on near-miss pixel (d = 0.05, tol = 0.02, soft = 0.06 -> 1 - 0.03/0.06 = 0.5)
    p.softness = 0.06f;
    ac::render_colorkey(src.data(), dst.data(), W, H, ac::MaskView{}, p);
    check_near(get_px(dst, W, 6, 1)[3], 0.5f, 1e-4f, "softness linear ramp exact 0.5");
}

void test_colorkey_three_color_seam_and_edge() {
    std::printf("--- ColorKey: 3-color T-junction Seam & Edge ---\n");
    // 16x16 image:
    // Top half (y < 8): Color A (skin)
    // Bottom-left (y >= 8, x < 8): Color B (shadow1)
    // Bottom-right (y >= 8, x >= 8): Color C (shadow2)
    // Outer 2px border: Black Line D (not enabled)
    const int W = 16, H = 16;
    std::vector<float> src(W * H * 4, 0.0f);
    const float A[3] = {0.95f, 0.80f, 0.70f};
    const float B[3] = {0.75f, 0.55f, 0.45f};
    const float C[3] = {0.55f, 0.35f, 0.30f};
    const float D[3] = {0.05f, 0.05f, 0.05f};
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const float* c = D;
            if (x >= 2 && x < 14 && y >= 2 && y < 14) {
                if (y < 8) c = A;
                else if (x < 8) c = B;
                else c = C;
            }
            set_px(src, W, x, y, c[0], c[1], c[2], 1.0f);
        }
    }

    ac::ColorKeyParams p;
    p.enabled[0] = true; p.colors[0][0] = A[0]; p.colors[0][1] = A[1]; p.colors[0][2] = A[2];
    p.enabled[1] = true; p.colors[1][0] = B[0]; p.colors[1][1] = B[1]; p.colors[1][2] = B[2];
    p.enabled[2] = true; p.colors[2][0] = C[0]; p.colors[2][1] = C[1]; p.colors[2][2] = C[2];
    p.tolerance = 0.02f;
    p.selection_mode = ac::SELECT_SEAM;
    p.output_mode = ac::KEY_OUT_MATTE;

    std::vector<float> dst(W * H * 4, 0.0f);
    ac::render_colorkey(src.data(), dst.data(), W, H, ac::MaskView{}, p);

    // A-B seam at (5,7) and (5,8)
    check_near(get_px(dst, W, 5, 7)[3], 1.0f, 1e-4f, "seam A-B top side");
    check_near(get_px(dst, W, 5, 8)[3], 1.0f, 1e-4f, "seam A-B bottom side");
    // A-C seam at (11,7) and (11,8)
    check_near(get_px(dst, W, 11, 7)[3], 1.0f, 1e-4f, "seam A-C top side");
    check_near(get_px(dst, W, 11, 8)[3], 1.0f, 1e-4f, "seam A-C bottom side");
    // B-C seam at (7,11) and (8,11)
    check_near(get_px(dst, W, 7, 11)[3], 1.0f, 1e-4f, "seam B-C left side");
    check_near(get_px(dst, W, 8, 11)[3], 1.0f, 1e-4f, "seam B-C right side");
    // 3-color T-junction pixels (7,7), (8,7), (7,8), (8,8)
    check_near(get_px(dst, W, 7, 7)[3], 1.0f, 1e-4f, "3-color junction (7,7)");
    check_near(get_px(dst, W, 8, 8)[3], 1.0f, 1e-4f, "3-color junction (8,8)");
    // Flat interiors far from seams must be 0
    check_near(get_px(dst, W, 5, 4)[3], 0.0f, 1e-4f, "A interior = 0");
    check_near(get_px(dst, W, 4, 11)[3], 0.0f, 1e-4f, "B interior = 0");
    check_near(get_px(dst, W, 11, 11)[3], 0.0f, 1e-4f, "C interior = 0");
    // Border between A and unselected Black Line D must NOT trigger Seam (D is unselected)
    check_near(get_px(dst, W, 5, 2)[3], 0.0f, 1e-4f, "A vs unselected D not seam");
    check_near(get_px(dst, W, 0, 0)[3], 0.0f, 1e-4f, "unselected D = 0");

    // Outer Edge mode: A/B/C touching unselected D must be 1, internal A-B seam must be 0!
    p.selection_mode = ac::SELECT_EDGE;
    ac::render_colorkey(src.data(), dst.data(), W, H, ac::MaskView{}, p);
    check_near(get_px(dst, W, 5, 2)[3], 1.0f, 1e-4f, "edge A vs unselected D = 1");
    check_near(get_px(dst, W, 5, 7)[3], 0.0f, 1e-4f, "edge internal A-B = 0");
    check_near(get_px(dst, W, 1, 1)[3], 0.0f, 1e-4f, "edge unselected D = 0");
}

void test_colorkey_invert_transparent_metrics_refine_output_mask() {
    std::printf("--- ColorKey: transparent invert, metrics, refine, outputs, mask ---\n");
    const int W = 12, H = 12;
    std::vector<float> src(W * H * 4, 0.0f);
    // Transparent outer border (x<2 || x>=10 || y<2 || y>=10)
    // Black line at x==5
    // Skin fill elsewhere inside [2..9]
    for (int y = 2; y < 10; ++y) {
        for (int x = 2; x < 10; ++x) {
            if (x == 5) set_px(src, W, x, y, 0.02f, 0.02f, 0.02f, 1.0f);
            else set_px(src, W, x, y, 0.95f, 0.80f, 0.70f, 1.0f);
        }
    }

    // Key black line + invert with include_alpha_in_invert=false (default):
    // Opaque fills -> 1, black line -> 0, transparent BG -> stays 0!
    ac::ColorKeyParams p;
    p.enabled[0] = true;
    p.colors[0][0] = 0.02f; p.colors[0][1] = 0.02f; p.colors[0][2] = 0.02f;
    p.tolerance = 0.03f;
    p.ignore_transparent = true;
    p.include_alpha_in_invert = false;
    p.invert_matte = true;
    p.output_mode = ac::KEY_OUT_MATTE;

    std::vector<float> dst(W * H * 4, 0.0f);
    ac::render_colorkey(src.data(), dst.data(), W, H, ac::MaskView{}, p);
    check_near(get_px(dst, W, 0, 0)[3], 0.0f, 1e-4f, "transparent BG stays 0 on invert (default)");
    check_near(get_px(dst, W, 5, 5)[3], 0.0f, 1e-4f, "keyed black line becomes 0 on invert");
    check_near(get_px(dst, W, 3, 5)[3], 1.0f, 1e-4f, "opaque skin fill becomes 1 on invert");
    check_near(get_px(dst, W, 7, 5)[3], 1.0f, 1e-4f, "opaque skin fill right becomes 1 on invert");

    // With include_alpha_in_invert=true: transparent BG becomes 1
    p.include_alpha_in_invert = true;
    ac::render_colorkey(src.data(), dst.data(), W, H, ac::MaskView{}, p);
    check_near(get_px(dst, W, 0, 0)[3], 1.0f, 1e-4f, "transparent BG becomes 1 when include_alpha_in_invert=true");

    // Expand +1 on black line (no invert): x=4,5,6 become 1; x=3 stays 0
    p.invert_matte = false;
    p.expand = 1;
    ac::render_colorkey(src.data(), dst.data(), W, H, ac::MaskView{}, p);
    check_near(get_px(dst, W, 4, 5)[3], 1.0f, 1e-4f, "expand +1 dilates to x=4");
    check_near(get_px(dst, W, 6, 5)[3], 1.0f, 1e-4f, "expand +1 dilates to x=6");
    check_near(get_px(dst, W, 3, 5)[3], 0.0f, 1e-4f, "expand +1 does not reach x=3");

    // Edge Soften creates smooth gradient in (0,1)
    p.expand = 0;
    p.edge_soften = 2.0f;
    ac::render_colorkey(src.data(), dst.data(), W, H, ac::MaskView{}, p);
    float s4 = get_px(dst, W, 4, 5)[3];
    check(s4 > 0.05f && s4 < 0.95f, "edgeSoften creates fractional matte at neighbor");

    // OKLab & RGB Euclidean sanity: exact match=1, distant=0
    p.edge_soften = 0.0f;
    p.match_mode = ac::MATCH_OKLAB;
    ac::render_colorkey(src.data(), dst.data(), W, H, ac::MaskView{}, p);
    check_near(get_px(dst, W, 5, 5)[3], 1.0f, 1e-4f, "OKLab exact match=1");
    check_near(get_px(dst, W, 3, 5)[3], 0.0f, 1e-4f, "OKLab non-match=0");

    p.match_mode = ac::MATCH_RGB_EUCLIDEAN;
    ac::render_colorkey(src.data(), dst.data(), W, H, ac::MaskView{}, p);
    check_near(get_px(dst, W, 5, 5)[3], 1.0f, 1e-4f, "RGB Euclidean exact match=1");
    check_near(get_px(dst, W, 3, 5)[3], 0.0f, 1e-4f, "RGB Euclidean non-match=0");

    // Output modes: Keyed RGBA & Overlay Preview
    p.match_mode = ac::MATCH_RGB_MAX;
    p.output_mode = ac::KEY_OUT_RGBA;
    ac::render_colorkey(src.data(), dst.data(), W, H, ac::MaskView{}, p);
    check_near(get_px(dst, W, 5, 5)[0], 0.02f, 1e-4f, "Keyed RGBA keeps matched pixel RGB");
    check_near(get_px(dst, W, 5, 5)[3], 1.0f, 1e-4f, "Keyed RGBA keeps matched pixel A=1");
    check_near(get_px(dst, W, 3, 5)[3], 0.0f, 1e-4f, "Keyed RGBA zeroes unmatched pixel");
    check_premul_invariants(dst, W, H, "Keyed RGBA premul invariants");

    p.output_mode = ac::KEY_OUT_OVERLAY;
    ac::render_colorkey(src.data(), dst.data(), W, H, ac::MaskView{}, p);
    check(get_px(dst, W, 5, 5)[0] > 0.5f, "Overlay Preview tints matched pixel magenta/red");
    check_near(get_px(dst, W, 3, 5)[0], 0.95f, 1e-4f, "Overlay Preview leaves unmatched pixel intact");

    // Garbage Mask (1-ch Alpha: top half = 1, bottom half = 0)
    std::vector<float> gmask(W * H, 0.0f);
    for (int y = 0; y < 6; ++y)
        for (int x = 0; x < W; ++x)
            gmask[y * W + x] = 1.0f;
    p.output_mode = ac::KEY_OUT_MATTE;
    ac::render_colorkey(src.data(), dst.data(), W, H, ac::MaskView{gmask.data(), 1}, p);
    check_near(get_px(dst, W, 5, 4)[3], 1.0f, 1e-4f, "garbage mask=1 allows key");
    check_near(get_px(dst, W, 5, 8)[3], 0.0f, 1e-4f, "garbage mask=0 suppresses key");

    p.invert_input_mask = true;
    ac::render_colorkey(src.data(), dst.data(), W, H, ac::MaskView{gmask.data(), 1}, p);
    check_near(get_px(dst, W, 5, 4)[3], 0.0f, 1e-4f, "inverted garbage mask suppresses top");
    check_near(get_px(dst, W, 5, 8)[3], 1.0f, 1e-4f, "inverted garbage mask allows bottom");
}

// ---------------------------------------------------------------------------
// AC Smoother Contract Tests
// ---------------------------------------------------------------------------

void test_smoother_passthrough_flat_straight_and_diagonal() {
    std::printf("--- Smoother: passthrough, straight edge, 2-color diagonal staircase ---\n");
    const int W = 32, H = 32;
    std::vector<float> src(W * H * 4, 0.0f);
    const float A[3] = {0.95f, 0.80f, 0.70f};
    const float B[3] = {0.20f, 0.40f, 0.85f};
    // 1:3 shallow diagonal: y < 10 + x/3 -> A, else B
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const float* c = (y < 10 + x / 3) ? A : B;
            set_px(src, W, x, y, c[0], c[1], c[2], 1.0f);
        }
    }

    // Strength = 0 exact passthrough
    ac::SmootherParams p;
    p.strength = 0.0f;
    std::vector<float> dst(W * H * 4, 0.0f);
    ac::render_smoother(src.data(), dst.data(), W, H, ac::MaskView{}, p);
    float maxd = 0.0f;
    for (size_t i = 0; i < src.size(); ++i) maxd = std::max(maxd, std::fabs(dst[i] - src[i]));
    check(maxd < 1e-6f, "strength=0 bit-exact passthrough");

    // Staircase AA active on diagonal
    p.strength = 1.0f;
    p.mode = ac::SMOOTH_STAIRCASE_AA;
    p.edge_threshold = 0.05f;
    p.search_range = 16;
    p.corner_preserve = 0.75f;
    ac::render_smoother(src.data(), dst.data(), W, H, ac::MaskView{}, p);
    check_premul_invariants(dst, W, H, "Staircase AA premul invariants");

    // Flat interiors must be 100% untouched
    check_near(get_px(dst, W, 4, 2)[0], A[0], 1e-6f, "flat interior A untouched");
    check_near(get_px(dst, W, 25, 28)[0], B[0], 1e-6f, "flat interior B untouched");

    // Staircase step pixels along the 1:3 diagonal MUST be blended to intermediate values!
    int blended_count = 0;
    for (int x = 6; x < 24; ++x) {
        int y_step = 10 + x / 3;
        for (int dy = -1; dy <= 1; ++dy) {
            float r = get_px(dst, W, x, y_step + dy)[0];
            if (r > B[0] + 0.02f && r < A[0] - 0.02f) ++blended_count;
        }
    }
    check(blended_count >= 10, "1:3 diagonal staircase produces smooth intermediate AA pixels");

    // Pure straight horizontal edge (no steps at all): MUST stay 100% untouched!
    std::vector<float> hsrc(W * H * 4, 0.0f);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            set_px(hsrc, W, x, y, (y < 16) ? A[0] : B[0], (y < 16) ? A[1] : B[1], (y < 16) ? A[2] : B[2], 1.0f);
    ac::render_smoother(hsrc.data(), dst.data(), W, H, ac::MaskView{}, p);
    float hmax = 0.0f;
    for (size_t i = 0; i < hsrc.size(); ++i) hmax = std::max(hmax, std::fabs(dst[i] - hsrc[i]));
    check(hmax < 1e-6f, "pure straight horizontal edge untouched (0 blur)");
}

void test_smoother_three_color_and_corner_preservation() {
    std::printf("--- Smoother: 3-color diagonal junctions & 90-deg corner preservation ---\n");
    const int W = 40, H = 40;
    std::vector<float> src(W * H * 4, 0.0f);
    const float A[3] = {0.95f, 0.80f, 0.70f}; // skin
    const float B[3] = {0.72f, 0.52f, 0.44f}; // shadow1
    const float C[3] = {0.42f, 0.28f, 0.55f}; // shadow2 (purple shadow)
    // Three regions meeting along 3 diagonal boundaries (Y-junction near center (20,20)):
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const float* c = A;
            if (y >= 20 + (x - 20) / 2 && x < 20 + (y - 20) / 2) c = B;
            else if (y >= 20 - (x - 20) / 2 && x >= 20 + (y - 20) / 2) c = C;
            set_px(src, W, x, y, c[0], c[1], c[2], 1.0f);
        }
    }

    ac::SmootherParams p;
    p.mode = ac::SMOOTH_STAIRCASE_AA;
    p.strength = 1.0f;
    p.edge_threshold = 0.05f;
    p.search_range = 16;
    p.corner_preserve = 0.75f;
    std::vector<float> dst(W * H * 4, 0.0f);
    ac::render_smoother(src.data(), dst.data(), W, H, ac::MaskView{}, p);

    // Check that ALL THREE pairwise boundaries (A-B, A-C, B-C) got smoothed!
    int ab_blend = 0, ac_blend = 0, bc_blend = 0;
    for (int y = 4; y < H - 4; ++y) {
        for (int x = 4; x < W - 4; ++x) {
            const float* s = get_px(src, W, x, y);
            const float* d = get_px(dst, W, x, y);
            float diff = std::max({std::fabs(d[0]-s[0]), std::fabs(d[1]-s[1]), std::fabs(d[2]-s[2])});
            if (diff > 0.01f) {
                if (x < 16 && y < 22) ++ab_blend;
                else if (x > 24 && y < 22) ++ac_blend;
                else if (y > 24) ++bc_blend;
            }
        }
    }
    check(ab_blend >= 4, "3-color Y-junction: A-B diagonal smoothed");
    check(ac_blend >= 4, "3-color Y-junction: A-C diagonal smoothed");
    check(bc_blend >= 4, "3-color Y-junction: B-C diagonal smoothed");

    // 90-degree sharp rectangle corner preservation test
    std::vector<float> rect(W * H * 4, 0.0f);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            bool in = (x >= 10 && x < 30 && y >= 10 && y < 30);
            const float* c = in ? A : B;
            set_px(rect, W, x, y, c[0], c[1], c[2], 1.0f);
        }
    p.corner_preserve = 1.0f;
    ac::render_smoother(rect.data(), dst.data(), W, H, ac::MaskView{}, p);
    float corner_diff = std::fabs(get_px(dst, W, 10, 10)[0] - A[0]) +
                        std::fabs(get_px(dst, W, 29, 10)[0] - A[0]) +
                        std::fabs(get_px(dst, W, 10, 29)[0] - A[0]) +
                        std::fabs(get_px(dst, W, 29, 29)[0] - A[0]);
    check(corner_diff < 1e-5f, "90-degree sharp corners 100% preserved when corner_preserve=1.0");
}

void test_smoother_zero_line_bleed_and_invert_mask_workflow() {
    std::printf("--- Smoother: zero bleed from masked-out ink line & ColorKey->Smoother Invert Mask ---\n");
    // 32x32 cel:
    // Diagonal black ink line of thickness 2px separating Skin (left) and Blue Hair (right),
    // PLUS an internal diagonal seam between Skin Base and Skin Shadow inside the left region!
    const int W = 32, H = 32;
    std::vector<float> src(W * H * 4, 0.0f);
    const float SKIN[3] = {0.95f, 0.80f, 0.70f};
    const float SHAD[3] = {0.75f, 0.55f, 0.45f};
    const float HAIR[3] = {0.15f, 0.30f, 0.85f};
    const float LINE[3] = {0.02f, 0.02f, 0.02f};

    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            int line_x = 18 + y / 4; // diagonal ink line
            if (x == line_x || x == line_x + 1) {
                set_px(src, W, x, y, LINE[0], LINE[1], LINE[2], 1.0f);
            } else if (x > line_x + 1) {
                set_px(src, W, x, y, HAIR[0], HAIR[1], HAIR[2], 1.0f);
            } else {
                // Inside skin region: diagonal seam between SKIN and SHAD
                const float* c = (y < 8 + x / 2) ? SKIN : SHAD;
                set_px(src, W, x, y, c[0], c[1], c[2], 1.0f);
            }
        }
    }

    // Step 1: Key the black ink line with AC ColorKey (Matte Only)
    ac::ColorKeyParams kp;
    kp.enabled[0] = true;
    kp.colors[0][0] = LINE[0]; kp.colors[0][1] = LINE[1]; kp.colors[0][2] = LINE[2];
    kp.tolerance = 0.03f;
    kp.output_mode = ac::KEY_OUT_MATTE;
    std::vector<float> line_matte(W * H * 4, 0.0f);
    ac::render_colorkey(src.data(), line_matte.data(), W, H, ac::MaskView{}, kp);

    // Step 2a: Run AC Smoother Staircase AA with invert_mask=true (lines=0, all fills=1)
    ac::SmootherParams sp;
    sp.mode = ac::SMOOTH_STAIRCASE_AA;
    sp.strength = 1.0f;
    sp.edge_threshold = 0.05f;
    sp.search_range = 16;
    sp.invert_mask = true;
    sp.mask_channel = ac::MASK_CH_ALPHA;

    std::vector<float> out_aa(W * H * 4, 0.0f);
    ac::render_smoother(src.data(), out_aa.data(), W, H, ac::MaskView{line_matte.data(), 4}, sp);

    // Verify:
    // 1. ALL black line pixels are 100% untouched
    bool line_exact = true;
    // 2. NO pixel in Hair region got darkened by black line or contaminated by Skin
    bool hair_pure = true;
    for (int y = 0; y < H; ++y) {
        int line_x = 18 + y / 4;
        for (int x = 0; x < W; ++x) {
            const float* d = get_px(out_aa, W, x, y);
            if (x == line_x || x == line_x + 1) {
                if (std::fabs(d[0] - LINE[0]) > 1e-6f || std::fabs(d[1] - LINE[1]) > 1e-6f) line_exact = false;
            } else if (x > line_x + 1) {
                if (std::fabs(d[0] - HAIR[0]) > 1e-5f || std::fabs(d[2] - HAIR[2]) > 1e-5f) hair_pure = false;
            }
        }
    }
    check(line_exact, "Staircase AA + Invert Mask: black ink line 100% untouched");
    check(hair_pure, "Staircase AA + Invert Mask: zero line bleed into adjacent Hair");

    // 3. Internal Skin<->Shadow diagonal seam WAS smoothed!
    int seam_smoothed = 0;
    for (int x = 3; x < 14; ++x) {
        int ys = 8 + x / 2;
        for (int dy = -1; dy <= 1; ++dy) {
            float r = get_px(out_aa, W, x, ys + dy)[0];
            if (r > SHAD[0] + 0.01f && r < SKIN[0] - 0.01f) ++seam_smoothed;
        }
    }
    check(seam_smoothed >= 6, "Staircase AA + Invert Mask: internal Skin/Shadow seam smoothly anti-aliased");

    // Step 2b: Boundary Soften with HUGE soften_radius=8.0 across the 2px black ink line!
    // Must smooth Skin/Shadow seam while having ZERO black bleed AND ZERO Hair<->Skin cross-line bleed!
    sp.mode = ac::SMOOTH_BOUNDARY_SOFTEN;
    sp.soften_radius = 8.0f;
    std::vector<float> out_soft(W * H * 4, 0.0f);
    ac::render_smoother(src.data(), out_soft.data(), W, H, ac::MaskView{line_matte.data(), 4}, sp);
    check_premul_invariants(out_soft, W, H, "Boundary Soften premul invariants");

    bool soft_line_exact = true;
    bool soft_hair_pure = true;
    bool soft_skin_no_blue_or_black = true;
    for (int y = 0; y < H; ++y) {
        int line_x = 18 + y / 4;
        for (int x = 0; x < W; ++x) {
            const float* d = get_px(out_soft, W, x, y);
            if (x == line_x || x == line_x + 1) {
                if (std::fabs(d[0] - LINE[0]) > 1e-6f) soft_line_exact = false;
            } else if (x > line_x + 1) {
                // Hair side has NO internal color edge -> must remain 100% pure Hair!
                if (std::fabs(d[0] - HAIR[0]) > 1e-4f || std::fabs(d[2] - HAIR[2]) > 1e-4f) soft_hair_pure = false;
            } else {
                // Skin/Shadow side: red must NEVER drop below SHAD[0] (would mean black or blue bled in!),
                // blue must NEVER rise above SKIN[2] (would mean blue hair crossed the 2px ink line!)
                if (d[0] < SHAD[0] - 1e-4f || d[2] > SKIN[2] + 1e-4f) soft_skin_no_blue_or_black = false;
            }
        }
    }
    check(soft_line_exact, "Boundary Soften (r=8): black ink line 100% untouched");
    check(soft_hair_pure, "Boundary Soften (r=8): zero bleed across 2px line into Hair");
    check(soft_skin_no_blue_or_black, "Boundary Soften (r=8): zero black or Blue Hair bleed into Skin");

    int soft_seam_count = 0;
    for (int x = 3; x < 14; ++x) {
        int ys = 8 + x / 2;
        float r = get_px(out_soft, W, x, ys)[0];
        if (r > SHAD[0] + 0.01f && r < SKIN[0] - 0.01f) ++soft_seam_count;
    }
    check(soft_seam_count >= 6, "Boundary Soften (r=8): internal Skin/Shadow seam smoothly softened");

    // Step 2c: Standalone Protect Dark Lines (no external mask connected)
    ac::SmootherParams sp_dl;
    sp_dl.mode = ac::SMOOTH_STAIRCASE_AA;
    sp_dl.protect_dark_lines = true;
    sp_dl.line_threshold = 0.12f;
    std::vector<float> out_dl(W * H * 4, 0.0f);
    ac::render_smoother(src.data(), out_dl.data(), W, H, ac::MaskView{}, sp_dl);
    bool dl_line_exact = true;
    for (int y = 0; y < H; ++y) {
        int line_x = 18 + y / 4;
        if (std::fabs(get_px(out_dl, W, line_x, y)[0] - LINE[0]) > 1e-6f) dl_line_exact = false;
    }
    check(dl_line_exact, "Protect Dark Lines (no mask): black ink line 100% untouched");
}

void test_smoother_alpha_aware_and_nan_safety() {
    std::printf("--- Smoother: alphaAware & NaN/Inf safety ---\n");
    const int W = 24, H = 24;
    std::vector<float> src(W * H * 4, 0.0f);
    // Diagonal silhouette of opaque red against transparent BG
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            if (y < 6 + x / 2) set_px(src, W, x, y, 0.9f, 0.2f, 0.2f, 1.0f);
            else set_px(src, W, x, y, 0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    ac::SmootherParams p;
    p.mode = ac::SMOOTH_STAIRCASE_AA;
    p.alpha_aware = true;
    std::vector<float> dst(W * H * 4, 0.0f);
    ac::render_smoother(src.data(), dst.data(), W, H, ac::MaskView{}, p);
    int frac_alpha = 0;
    for (int i = 0; i < W * H; ++i) {
        float a = dst[i * 4 + 3];
        if (a > 0.02f && a < 0.98f) ++frac_alpha;
    }
    check(frac_alpha >= 6, "alphaAware=true smooths diagonal alpha silhouette");
    check_premul_invariants(dst, W, H, "alphaAware=true premul invariants");

    p.alpha_aware = false;
    ac::render_smoother(src.data(), dst.data(), W, H, ac::MaskView{}, p);
    int frac_alpha_off = 0;
    for (int i = 0; i < W * H; ++i) {
        float a = dst[i * 4 + 3];
        if (a > 0.02f && a < 0.98f) ++frac_alpha_off;
    }
    check(frac_alpha_off == 0, "alphaAware=false keeps binary alpha silhouette crisp");

    // NaN / Inf resilience on both plugins
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    set_px(src, W, 2, 2, qnan, inf, -5.0f, qnan);
    set_px(src, W, 3, 2, 2.0f, -1.0f, 0.5f, 1.5f);
    ac::ColorKeyParams kp;
    ac::render_colorkey(src.data(), dst.data(), W, H, ac::MaskView{}, kp);
    check_premul_invariants(dst, W, H, "ColorKey NaN/Inf sanitized output");
    p.alpha_aware = true;
    p.iterations = 2;
    ac::render_smoother(src.data(), dst.data(), W, H, ac::MaskView{}, p);
    check_premul_invariants(dst, W, H, "Smoother 2-iter NaN/Inf sanitized output");
}

} // namespace

int main() {
    std::printf("=== AC ColorKey & AC Smoother Contract Tests ===\n");
    test_colorkey_strict_and_multi_color();
    test_colorkey_three_color_seam_and_edge();
    test_colorkey_invert_transparent_metrics_refine_output_mask();
    test_smoother_passthrough_flat_straight_and_diagonal();
    test_smoother_three_color_and_corner_preservation();
    test_smoother_zero_line_bleed_and_invert_mask_workflow();
    test_smoother_alpha_aware_and_nan_safety();

    std::printf("\nChecks: %d, Failures: %d\n", g_checks, g_fails);
    if (g_fails == 0) {
        std::printf("ALL AC CONTRACT TESTS PASSED\n");
        return 0;
    }
    std::printf("AC CONTRACT TESTS FAILED\n");
    return 1;
}
