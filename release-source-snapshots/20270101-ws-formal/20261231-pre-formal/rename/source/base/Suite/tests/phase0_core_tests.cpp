// Layer-2 owned independent unit tests for animecomp_core (Phase 0 v2).
// Workers MUST NOT modify this file.
#include "animecomp/filters.h"
#include "animecomp/image.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

using namespace animecomp;

static int g_passed = 0;
static int g_failed = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (cond) {                                                            \
            ++g_passed;                                                        \
        } else {                                                               \
            ++g_failed;                                                        \
            std::fprintf(stderr, "[FAIL] %s (line %d)\n", (msg), __LINE__);    \
        }                                                                      \
    } while (0)

static bool nearf(float a, float b, float eps = 1e-4f) {
    return std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= eps;
}

static void test_premul_straight_roundtrip() {
    RGBA s{0.8f, 0.4f, 0.2f, 0.5f};
    RGBA pm = to_premultiplied(s, AlphaMode::Straight);
    CHECK(nearf(pm.r, 0.4f) && nearf(pm.g, 0.2f) && nearf(pm.b, 0.1f) && nearf(pm.a, 0.5f),
          "to_premultiplied scales RGB by alpha");
    RGBA back = to_straight(pm, AlphaMode::Premultiplied);
    CHECK(nearf(back.r, 0.8f) && nearf(back.g, 0.4f) && nearf(back.b, 0.2f) && nearf(back.a, 0.5f),
          "to_straight recovers original RGB");

    RGBA zero{0.9f, 0.9f, 0.9f, 0.0f};
    RGBA pm0 = to_premultiplied(zero, AlphaMode::Straight);
    CHECK(pm0.r == 0.0f && pm0.g == 0.0f && pm0.b == 0.0f && pm0.a == 0.0f,
          "zero alpha yields zero RGB in premultiplied");
}

static void test_gaussian_blur_1ch_energy_and_symmetry() {
    const int W = 33, H = 33;
    std::vector<float> src(W * H, 0.0f);
    src[16 * W + 16] = 1.0f;
    std::vector<float> dst(W * H, 0.0f);

    gaussian_blur_1ch(src.data(), dst.data(), W, H, 2.0f);

    double sum = 0.0;
    for (float v : dst) {
        CHECK(std::isfinite(v) && v >= -1e-6f, "gaussian_blur_1ch finite and non-negative");
        sum += v;
    }
    CHECK(std::fabs(sum - 1.0) < 1e-3, "gaussian_blur_1ch preserves total energy for interior impulse");
    CHECK(nearf(dst[16 * W + 15], dst[16 * W + 17], 1e-5f), "gaussian_blur_1ch horizontal symmetry");
    CHECK(nearf(dst[15 * W + 16], dst[17 * W + 16], 1e-5f), "gaussian_blur_1ch vertical symmetry");
    CHECK(dst[16 * W + 16] > dst[16 * W + 15] && dst[16 * W + 15] > dst[16 * W + 13],
          "gaussian_blur_1ch monotonic falloff from center");

    std::vector<float> id(W * H, -1.0f);
    gaussian_blur_1ch(src.data(), id.data(), W, H, 0.0f);
    CHECK(id == src, "gaussian_blur_1ch sigma=0 is identity");

    std::vector<float> ones(W * H, 0.75f);
    std::vector<float> ones_out(W * H, 0.0f);
    gaussian_blur_1ch(ones.data(), ones_out.data(), W, H, 3.5f);
    bool all_const = true;
    for (float v : ones_out) {
        if (!nearf(v, 0.75f, 1e-4f)) { all_const = false; break; }
    }
    CHECK(all_const, "gaussian_blur_1ch preserves constant field (replicated border)");
}

static void test_box_and_directional_blur() {
    const int W = 25, H = 25;
    std::vector<float> ones(W * H, 0.5f);
    std::vector<float> out(W * H, 0.0f);
    box_blur_1ch(ones.data(), out.data(), W, H, 3);
    bool ok = true;
    for (float v : out) {
        if (!nearf(v, 0.5f, 1e-4f)) { ok = false; break; }
    }
    CHECK(ok, "box_blur_1ch preserves constant field");

    std::vector<float> imp(W * H, 0.0f);
    imp[12 * W + 12] = 1.0f;
    directional_blur_1ch(imp.data(), out.data(), W, H, 4.0f, 0.0f);
    CHECK(out[12 * W + 14] > 0.0f && nearf(out[10 * W + 12], 0.0f, 1e-5f),
          "directional_blur_1ch angle=0 spreads horizontally without vertical bleed");
}

static void test_blend_and_sanitize() {
    // 1. Transparent base with preserve_base_alpha=true must produce zero RGB (no fringe!)
    RGBA transparent{0.0f, 0.0f, 0.0f, 0.0f};
    RGBA r_add = blend_over_premul(transparent, 1.0f, 0.8f, 0.5f, 1.0f, 1.0f, BlendMode::Add, true);
    CHECK(r_add.r == 0.0f && r_add.g == 0.0f && r_add.b == 0.0f && r_add.a == 0.0f,
          "blend_over_premul does not leak color onto alpha==0 when preserve_base_alpha=true");

    // 2. Opaque Screen
    RGBA opaque{0.2f, 0.2f, 0.2f, 1.0f};
    RGBA r_scr = blend_over_premul(opaque, 1.0f, 1.0f, 1.0f, 0.5f, 1.0f, BlendMode::Screen, true);
    CHECK(nearf(r_scr.r, 0.6f, 1e-3f) && nearf(r_scr.a, 1.0f, 1e-5f),
          "blend_over_premul Screen formula on opaque pixel");

    // 3. Semi-transparent premultiplied base (straight RGB = 0.4, alpha = 0.5 -> premul RGB = 0.2)
    // Normal blend with straight fx RGB = 1.0 at mask=1.0, opacity=1.0, preserve_base_alpha=true
    // -> straight result = 1.0, premultiplied result = 1.0 * 0.5 = 0.5 (NOT 1.0!)
    RGBA semi{0.2f, 0.2f, 0.2f, 0.5f};
    RGBA r_semi_norm = blend_over_premul(semi, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, BlendMode::Normal, true);
    CHECK(nearf(r_semi_norm.r, 0.5f, 1e-3f) && nearf(r_semi_norm.a, 0.5f, 1e-5f),
          "blend_over_premul Normal respects premultiplied alpha=0.5 (premul RGB=0.5)");

    // Semi-transparent Add: straight = 0.4 + 0.4 = 0.8 -> premul = 0.8 * 0.5 = 0.4
    RGBA r_semi_add = blend_over_premul(semi, 0.4f, 0.4f, 0.4f, 1.0f, 1.0f, BlendMode::Add, true);
    CHECK(nearf(r_semi_add.r, 0.4f, 1e-3f) && nearf(r_semi_add.a, 0.5f, 1e-5f),
          "blend_over_premul Add respects premultiplied alpha=0.5 (premul RGB=0.4)");

    // 4. Sanitize NaN / Inf / out-of-range alpha / alpha==0 fringe
    ImageRGBA img(2, 1, AlphaMode::Premultiplied);
    img.set(0, 0, {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), 0.5f, 1.5f});
    img.set(1, 0, {0.9f, 0.8f, 0.7f, 0.0f});
    sanitize_premul_image(img);
    RGBA p0 = img.get(0, 0);
    RGBA p1 = img.get(1, 0);
    CHECK(std::isfinite(p0.r) && std::isfinite(p0.g) && nearf(p0.a, 1.0f),
          "sanitize_premul_image cleans NaN/Inf and clamps alpha");
    CHECK(p1.r == 0.0f && p1.g == 0.0f && p1.b == 0.0f && p1.a == 0.0f,
          "sanitize_premul_image zeroes RGB where alpha == 0");
}

int main() {
    test_premul_straight_roundtrip();
    test_gaussian_blur_1ch_energy_and_symmetry();
    test_box_and_directional_blur();
    test_blend_and_sanitize();

    if (g_failed == 0) {
        std::printf("ALL PHASE0 CORE TESTS PASSED (%d/%d)\n", g_passed, g_passed);
        return 0;
    }
    std::fprintf(stderr, "PHASE0 CORE TESTS FAILED (%d passed, %d failed)\n", g_passed, g_failed);
    return 1;
}
