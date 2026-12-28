// CelRestore core contract tests (project-owned; do not modify).
// Build target: celrestore_contract_tests -> build/Release/celrestore_contract_tests.exe
#include "celrestore/celrestore_core.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace celrestore;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, ...)                                 \
    do {                                                 \
        if (cond) {                                      \
            ++g_pass;                                    \
        } else {                                         \
            ++g_fail;                                    \
            std::printf("FAIL line %d: ", __LINE__);     \
            std::printf(__VA_ARGS__);                    \
            std::printf("\n");                           \
        }                                                \
    } while (0)

struct Img {
    int w = 0, h = 0;
    std::vector<float> d;
    Img() = default;
    Img(int W, int H, float r = 0.0f, float g = 0.0f, float b = 0.0f, float a = 1.0f)
        : w(W), h(H), d((size_t)W * H * 4) {
        for (int i = 0; i < W * H; ++i) {
            d[(size_t)i * 4 + 0] = r;
            d[(size_t)i * 4 + 1] = g;
            d[(size_t)i * 4 + 2] = b;
            d[(size_t)i * 4 + 3] = a;
        }
    }
    float* px(int x, int y) { return &d[((size_t)y * w + x) * 4]; }
    const float* px(int x, int y) const { return &d[((size_t)y * w + x) * 4]; }
    void set(int x, int y, float r, float g, float b, float a = 1.0f) {
        float* p = px(x, y);
        p[0] = r; p[1] = g; p[2] = b; p[3] = a;
    }
};

static Img render(const Img& in, const Params& p, BitDepth depth) {
    Img out(in.w, in.h);
    Render(in.d.data(), in.w * 4, out.d.data(), in.w * 4, in.w, in.h, p, depth);
    return out;
}

static bool near(float a, float b, float eps = 1e-5f) { return std::fabs(a - b) <= eps; }

static void expectPixel(const Img& out, int x, int y, float r, float g, float b, float a,
                        const char* label, float eps = 1e-5f) {
    const float* p = out.px(x, y);
    const bool ok = near(p[0], r, eps) && near(p[1], g, eps) && near(p[2], b, eps) && near(p[3], a, eps);
    CHECK(ok, "%s at (%d,%d): got (%.6f,%.6f,%.6f,%.6f) expected (%.6f,%.6f,%.6f,%.6f)",
          label, x, y, p[0], p[1], p[2], p[3], r, g, b, a);
}

static bool sameImage(const Img& a, const Img& b) {
    if (a.w != b.w || a.h != b.h || a.d.size() != b.d.size()) return false;
    for (size_t i = 0; i < a.d.size(); ++i)
        if (a.d[i] != b.d[i]) return false;
    return true;
}

static Params palette(std::vector<Color> cols, bool autoColors = false) {
    Params p;
    p.colors = std::move(cols);
    p.useAutoColors = autoColors;
    return p;
}

static Color rgb(float r, float g, float b) {
    Color c; c.r = r; c.g = g; c.b = b; c.a = 1.0f; return c;
}

// ---------------------------------------------------------------------------

static void testPassThrough() {
    Img in(4, 4, 0.2f, 0.4f, 0.6f, 1.0f);
    in.set(0, 0, 0.5f, 0.5f, 0.5f, 1.0f);
    in.set(1, 1, 0.1f, 0.2f, 0.3f, 0.25f);
    in.set(2, 2, 0.0f, 0.0f, 0.0f, 0.0f);
    in.set(3, 3, 0.9f, 0.8f, 0.7f, 0.75f);

    Params empty;
    Img out = render(in, empty, BitDepth::F32);
    CHECK(sameImage(in, out), "empty palette must pass through bit-exactly (F32)");

    Params black = palette({rgb(0.0f, 0.0f, 0.0f)});
    Img out2 = render(in, black, BitDepth::F32);
    CHECK(sameImage(in, out2), "single black palette must pass through bit-exactly (F32)");

    Params blackAlpha = palette({Color{0.0f, 0.0f, 0.0f, 0.5f}});
    Img out3 = render(in, blackAlpha, BitDepth::F32);
    CHECK(sameImage(in, out3), "single black palette with alpha!=1 must pass through (alpha forced 1)");

    // U8 pass-through: byte-quantized input must be copied exactly.
    Img in8(3, 3);
    for (int y = 0; y < 3; ++y)
        for (int x = 0; x < 3; ++x)
            in8.set(x, y, float((x * 37 + y * 53) % 256) / 255.0f,
                    float((x * 17 + y * 29) % 256) / 255.0f,
                    float((x * 7 + y * 11) % 256) / 255.0f,
                    float((x * 3 + y * 5) % 256) / 255.0f);
    Img out8 = render(in8, empty, BitDepth::U8);
    CHECK(sameImage(in8, out8), "empty palette must pass through bit-exactly (U8)");
}

static void testIsActive() {
    Params p;
    CHECK(!IsActive(p), "empty palette is inactive");
    p.colors = {rgb(0, 0, 0)};
    CHECK(!IsActive(p), "single black palette is inactive");
    p.colors = {Color{0, 0, 0, 0.5f}};
    CHECK(!IsActive(p), "single black palette with alpha!=1 is inactive");
    p.colors = {rgb(0, 0, 0), rgb(0, 0, 0)};
    CHECK(IsActive(p), "two black entries are active");
    p.colors = {rgb(1, 1, 1)};
    CHECK(IsActive(p), "single non-black palette is active");
    p.colors = {rgb(0, 0, 0), rgb(1, 1, 1)};
    CHECK(IsActive(p), "black+white palette is active");
}

static void testExactMatchAndSnap() {
    // 7x7: cols 0-2 black, col3=0.25, col4=0.5, col5=0.75, col6 white.
    Img in(7, 7);
    for (int y = 0; y < 7; ++y) {
        for (int x = 0; x < 7; ++x) {
            if (x <= 2) in.set(x, y, 0.0f, 0.0f, 0.0f, 1.0f);
            else if (x == 3) in.set(x, y, 0.25f, 0.25f, 0.25f, 1.0f);
            else if (x == 4) in.set(x, y, 0.5f, 0.5f, 0.5f, 1.0f);
            else if (x == 5) in.set(x, y, 0.75f, 0.75f, 0.75f, 1.0f);
            else in.set(x, y, 1.0f, 1.0f, 1.0f, 1.0f);
        }
    }
    Params p = palette({rgb(0, 0, 0), rgb(1, 1, 1)});
    Img out = render(in, p, BitDepth::F32);
    for (int y = 0; y < 7; ++y) {
        for (int x = 0; x <= 3; ++x) expectPixel(out, x, y, 0, 0, 0, 1, "black column");
        for (int x = 4; x <= 6; ++x) expectPixel(out, x, y, 1, 1, 1, 1, "white column");
    }
}

static void testPairFitThreeColors() {
    // 7x7: cols 0-1 black, col2=0.5 red, col3=0.25 red, col4=red, cols5-6 white.
    Img in(7, 7);
    for (int y = 0; y < 7; ++y) {
        for (int x = 0; x < 7; ++x) {
            if (x <= 1) in.set(x, y, 0, 0, 0, 1);
            else if (x == 2) in.set(x, y, 0.5f, 0, 0, 1);
            else if (x == 3) in.set(x, y, 0.25f, 0, 0, 1);
            else if (x == 4) in.set(x, y, 1, 0, 0, 1);
            else in.set(x, y, 1, 1, 1, 1);
        }
    }
    Params p = palette({rgb(0, 0, 0), rgb(1, 0, 0), rgb(1, 1, 1)});
    Img out = render(in, p, BitDepth::F32);
    for (int y = 0; y < 7; ++y) {
        for (int x = 0; x <= 1; ++x) expectPixel(out, x, y, 0, 0, 0, 1, "black");
        expectPixel(out, 2, y, 1, 0, 0, 1, "0.5 red -> red");
        expectPixel(out, 3, y, 0, 0, 0, 1, "0.25 red -> black");
        expectPixel(out, 4, y, 1, 0, 0, 1, "red exact");
        for (int x = 5; x <= 6; ++x) expectPixel(out, x, y, 1, 1, 1, 1, "white");
    }
}

static void testRingRadius2() {
    // 7x7 all P=(0.5,0.8,0.8), except (3,3) black. Palette {black, red}.
    Img in(7, 7, 0.5f, 0.8f, 0.8f, 1.0f);
    in.set(3, 3, 0, 0, 0, 1);
    Params p = palette({rgb(0, 0, 0), rgb(1, 0, 0)});
    Img out = render(in, p, BitDepth::F32);
    expectPixel(out, 3, 3, 0, 0, 0, 1, "black exact");
    expectPixel(out, 3, 1, 1, 0, 0, 1, "radius-2 pick -> red");
    expectPixel(out, 3, 5, 1, 0, 0, 1, "radius-2 pick -> red (below)");
    expectPixel(out, 3, 0, 0.5f, 0.8f, 0.8f, 1.0f, "radius-3 -> keep original");
    expectPixel(out, 3, 6, 0.5f, 0.8f, 0.8f, 1.0f, "radius-3 -> keep original (below)");
    expectPixel(out, 0, 0, 0.5f, 0.8f, 0.8f, 1.0f, "far -> keep original");
}

static void testNoPickKeepsOriginal() {
    Img in(9, 9, 0.5f, 0.8f, 0.8f, 1.0f);
    Params p = palette({rgb(0, 0, 0), rgb(1, 0, 0)});
    Img out = render(in, p, BitDepth::F32);
    CHECK(sameImage(in, out), "no matched neighbors and no palette color within 1.0 -> keep original");
}

static void testPartialAlpha() {
    Img in(13, 13, 0.0f, 0.0f, 0.0f, 0.0f);
    // opaque black block (2..4, 2..4)
    for (int y = 2; y <= 4; ++y)
        for (int x = 2; x <= 4; ++x) in.set(x, y, 0, 0, 0, 1);
    // opaque white block (8..10, 2..4)
    for (int y = 2; y <= 4; ++y)
        for (int x = 8; x <= 10; ++x) in.set(x, y, 1, 1, 1, 1);
    in.set(5, 3, 0, 0, 0, 0.6f);          // near black block -> black
    in.set(6, 3, 1, 1, 1, 0.6f);          // radius 2 to white block -> white
    in.set(5, 8, 0, 0, 0, 0.4f);          // a<=0.5 -> transparent white
    in.set(6, 8, 0, 0, 0, 0.5f);          // a<=0.5 -> transparent white
    in.set(12, 12, 0.5f, 0.8f, 0.8f, 0.6f); // far from any B>=0 -> keep original
    in.set(0, 0, 0.2f, 0.3f, 0.4f, 0.0f); // a==0 -> transparent white

    Params p = palette({rgb(0, 0, 0), rgb(1, 1, 1)});
    Img out = render(in, p, BitDepth::F32);
    expectPixel(out, 3, 3, 0, 0, 0, 1, "opaque black block");
    expectPixel(out, 9, 3, 1, 1, 1, 1, "opaque white block");
    expectPixel(out, 5, 3, 0, 0, 0, 1, "a=0.6 near black -> black");
    expectPixel(out, 6, 3, 1, 1, 1, 1, "a=0.6 radius2 to white -> white");
    expectPixel(out, 5, 8, 1, 1, 1, 0, "a=0.4 -> transparent white");
    expectPixel(out, 6, 8, 1, 1, 1, 0, "a=0.5 -> transparent white");
    expectPixel(out, 12, 12, 0.5f, 0.8f, 0.8f, 0.6f, "a=0.6 far -> keep original");
    expectPixel(out, 0, 0, 1, 1, 1, 0, "a=0 -> transparent white");
}

static void testAutoColors() {
    // 9x9: cols 0-3 black, col4 grey 0.5, cols 5-8 white.
    Img in(9, 9);
    for (int y = 0; y < 9; ++y) {
        for (int x = 0; x < 9; ++x) {
            if (x <= 3) in.set(x, y, 0, 0, 0, 1);
            else if (x == 4) in.set(x, y, 0.5f, 0.5f, 0.5f, 1);
            else in.set(x, y, 1, 1, 1, 1);
        }
    }
    std::vector<Color> found;
    ScanAutoColors(in.d.data(), in.w, in.h, in.w * 4, found, 9999);
    CHECK(found.size() == 2, "auto scan should find 2 colors, got %zu", found.size());
    if (found.size() == 2) {
        CHECK(near(found[0].r, 0) && near(found[0].g, 0) && near(found[0].b, 0), "auto[0] black");
        CHECK(near(found[1].r, 1) && near(found[1].g, 1) && near(found[1].b, 1), "auto[1] white");
    }
    std::vector<Color> capped;
    ScanAutoColors(in.d.data(), in.w, in.h, in.w * 4, capped, 1);
    CHECK(capped.size() == 1 && near(capped[0].r, 0), "auto scan cap=1 -> black only");

    Params p;
    p.useAutoColors = true;
    Img out = render(in, p, BitDepth::F32);
    for (int y = 0; y < 9; ++y) {
        for (int x = 0; x <= 3; ++x) expectPixel(out, x, y, 0, 0, 0, 1, "auto black");
        for (int x = 4; x <= 8; ++x) expectPixel(out, x, y, 1, 1, 1, 1, "auto grey->white");
    }

    // Checkerboard: no uniform 3x3 -> no auto colors.
    Img chk(8, 8);
    for (int y = 0; y < 8; ++y)
        for (int x = 0; x < 8; ++x) {
            float v = ((x + y) & 1) ? 1.0f : 0.0f;
            chk.set(x, y, v, v, v, 1);
        }
    std::vector<Color> none;
    ScanAutoColors(chk.d.data(), chk.w, chk.h, chk.w * 4, none, 9999);
    CHECK(none.empty(), "checkerboard must yield no auto colors, got %zu", none.size());

    // Partial alpha pixels are skipped by auto scan.
    Img semi(8, 8, 0, 0, 0, 0.5f);
    std::vector<Color> semiOut;
    ScanAutoColors(semi.d.data(), semi.w, semi.h, semi.w * 4, semiOut, 9999);
    CHECK(semiOut.empty(), "partial alpha must yield no auto colors, got %zu", semiOut.size());

    // Dedupe: two separate black regions + white region -> black once, white once.
    Img ded(12, 12, 1, 1, 1, 1);
    for (int y = 1; y <= 3; ++y) {
        for (int x = 1; x <= 3; ++x) ded.set(x, y, 0, 0, 0, 1);
        for (int x = 8; x <= 10; ++x) ded.set(x, y, 0, 0, 0, 1);
    }
    std::vector<Color> dedOut;
    ScanAutoColors(ded.d.data(), ded.w, ded.h, ded.w * 4, dedOut, 9999);
    CHECK(dedOut.size() == 2, "dedupe should yield 2 colors (black, white), got %zu", dedOut.size());
}

static void testBitDepths() {
    // U8: 5x5 cols 0-1 byte0, col2 byte128, cols3-4 byte255; palette {0,1}.
    Img in8(5, 5);
    for (int y = 0; y < 5; ++y)
        for (int x = 0; x < 5; ++x) {
            float v = (x <= 1) ? 0.0f : (x == 2 ? 128.0f / 255.0f : 1.0f);
            in8.set(x, y, v, v, v, 1);
        }
    Params p8 = palette({rgb(0, 0, 0), rgb(1, 1, 1)});
    Img out8 = render(in8, p8, BitDepth::U8);
    for (int y = 0; y < 5; ++y) {
        for (int x = 0; x <= 1; ++x) expectPixel(out8, x, y, 0, 0, 0, 1, "U8 black");
        expectPixel(out8, 2, y, 1, 1, 1, 1, "U8 128 -> white");
        for (int x = 3; x <= 4; ++x) expectPixel(out8, x, y, 1, 1, 1, 1, "U8 white");
    }

    // U8 exact match with palette 128/255 and palette 0.5 (round-half-up).
    Img in8b(3, 3, 128.0f / 255.0f, 128.0f / 255.0f, 128.0f / 255.0f, 1.0f);
    Params p8b = palette({rgb(128.0f / 255.0f, 128.0f / 255.0f, 128.0f / 255.0f)});
    Img out8b = render(in8b, p8b, BitDepth::U8);
    expectPixel(out8b, 1, 1, 128.0f / 255.0f, 128.0f / 255.0f, 128.0f / 255.0f, 1.0f, "U8 exact 128");
    Params p8c = palette({rgb(0.5f, 0.5f, 0.5f)});
    Img out8c = render(in8b, p8c, BitDepth::U8);
    expectPixel(out8c, 1, 1, 128.0f / 255.0f, 128.0f / 255.0f, 128.0f / 255.0f, 1.0f, "U8 palette 0.5 -> 128");

    // U16: 5x5 cols 0-1 0.0, col2 0.25, cols3-4 0.5; palette {0.0, 0.5}.
    Img in16(5, 5);
    for (int y = 0; y < 5; ++y)
        for (int x = 0; x < 5; ++x) {
            float v = (x <= 1) ? 0.0f : (x == 2 ? 0.25f : 0.5f);
            in16.set(x, y, v, v, v, 1);
        }
    Params p16 = palette({rgb(0, 0, 0), rgb(0.5f, 0.5f, 0.5f)});
    Img out16 = render(in16, p16, BitDepth::U16);
    for (int y = 0; y < 5; ++y) {
        for (int x = 0; x <= 1; ++x) expectPixel(out16, x, y, 0, 0, 0, 1, "U16 black");
        expectPixel(out16, 2, y, 0.5f, 0.5f, 0.5f, 1, "U16 0.25 -> 0.5");
        for (int x = 3; x <= 4; ++x) expectPixel(out16, x, y, 0.5f, 0.5f, 0.5f, 1, "U16 0.5 exact");
    }

    // F32 tolerance: 0.50005 matches 0.5; 0.5002 snaps to 0.5 via ring.
    Img inF(5, 5);
    for (int y = 0; y < 5; ++y)
        for (int x = 0; x < 5; ++x) {
            float v = (x <= 1) ? 0.5f : (x == 2 ? 0.50005f : 1.0f);
            inF.set(x, y, v, v, v, 1);
        }
    Params pF = palette({rgb(0.5f, 0.5f, 0.5f), rgb(1, 1, 1)});
    Img outF = render(inF, pF, BitDepth::F32);
    expectPixel(outF, 2, 2, 0.5f, 0.5f, 0.5f, 1, "F32 tolerance exact match");

    Img inF2(5, 5);
    for (int y = 0; y < 5; ++y)
        for (int x = 0; x < 5; ++x) {
            float v = (x <= 1) ? 0.5f : (x == 2 ? 0.5002f : 1.0f);
            inF2.set(x, y, v, v, v, 1);
        }
    Img outF2 = render(inF2, pF, BitDepth::F32);
    expectPixel(outF2, 2, 2, 0.5f, 0.5f, 0.5f, 1, "F32 0.5002 snaps to 0.5");
}

static void testPaletteAlphaAndDuplicates() {
    // Palette alpha forced to 1.
    Img in(5, 5, 0.5f, 0.5f, 0.5f, 1.0f);
    in.set(0, 0, 0.5f, 0.5f, 0.5f, 0.2f);
    Params p = palette({Color{0.5f, 0.5f, 0.5f, 0.2f}});
    Img out = render(in, p, BitDepth::F32);
    expectPixel(out, 1, 1, 0.5f, 0.5f, 0.5f, 1.0f, "palette alpha forced to 1");
    expectPixel(out, 0, 0, 1, 1, 1, 0, "a=0.2 -> transparent white");

    // Duplicate palette colors: {black, black, white}.
    Img in7(7, 7);
    for (int y = 0; y < 7; ++y)
        for (int x = 0; x < 7; ++x) {
            if (x <= 2) in7.set(x, y, 0, 0, 0, 1);
            else if (x == 3) in7.set(x, y, 0.25f, 0.25f, 0.25f, 1);
            else if (x == 4) in7.set(x, y, 0.5f, 0.5f, 0.5f, 1);
            else if (x == 5) in7.set(x, y, 0.75f, 0.75f, 0.75f, 1);
            else in7.set(x, y, 1, 1, 1, 1);
        }
    Params pd = palette({rgb(0, 0, 0), rgb(0, 0, 0), rgb(1, 1, 1)});
    Img outd = render(in7, pd, BitDepth::F32);
    for (int y = 0; y < 7; ++y) {
        expectPixel(outd, 1, y, 0, 0, 0, 1, "dup black");
        expectPixel(outd, 3, y, 0, 0, 0, 1, "dup 0.25 -> black");
        expectPixel(outd, 4, y, 1, 1, 1, 1, "dup 0.5 -> white");
        expectPixel(outd, 5, y, 1, 1, 1, 1, "dup 0.75 -> white");
        expectPixel(outd, 6, y, 1, 1, 1, 1, "dup white");
    }

    // Two identical black palette entries only: grey must stay grey (no partner).
    Img inG(5, 5, 0.5f, 0.5f, 0.5f, 1.0f);
    inG.set(0, 0, 0, 0, 0, 1);
    Params pdup = palette({rgb(0, 0, 0), rgb(0, 0, 0)});
    Img outG = render(inG, pdup, BitDepth::F32);
    expectPixel(outG, 0, 0, 0, 0, 0, 1, "dup black exact");
    expectPixel(outG, 2, 2, 0.5f, 0.5f, 0.5f, 1.0f, "dup-only grey stays grey");
}

static void testStrideAndAlias() {
    Img in(7, 7);
    for (int y = 0; y < 7; ++y)
        for (int x = 0; x < 7; ++x) {
            if (x <= 2) in.set(x, y, 0, 0, 0, 1);
            else if (x == 3) in.set(x, y, 0.25f, 0.25f, 0.25f, 1);
            else if (x == 4) in.set(x, y, 0.5f, 0.5f, 0.5f, 1);
            else if (x == 5) in.set(x, y, 0.75f, 0.75f, 0.75f, 1);
            else in.set(x, y, 1, 1, 1, 1);
        }
    Params p = palette({rgb(0, 0, 0), rgb(1, 1, 1)});
    Img ref = render(in, p, BitDepth::F32);

    const int srcStride = in.w * 4 + 3;
    const int dstStride = in.w * 4 + 5;
    std::vector<float> src((size_t)srcStride * in.h, 77.0f);
    for (int y = 0; y < in.h; ++y)
        std::memcpy(&src[(size_t)y * srcStride], in.px(0, y), sizeof(float) * in.w * 4);
    std::vector<float> dst((size_t)dstStride * in.h, 123.0f);
    Render(src.data(), srcStride, dst.data(), dstStride, in.w, in.h, p, BitDepth::F32);
    for (int y = 0; y < in.h; ++y) {
        for (int x = 0; x < in.w; ++x) {
            const float* got = &dst[(size_t)y * dstStride + x * 4];
            const float* exp = ref.px(x, y);
            CHECK(near(got[0], exp[0]) && near(got[1], exp[1]) && near(got[2], exp[2]) && near(got[3], exp[3]),
                  "stride render mismatch at (%d,%d)", x, y);
        }
        for (int k = in.w * 4; k < dstStride; ++k)
            CHECK(dst[(size_t)y * dstStride + k] == 123.0f, "dst padding overwritten at row %d", y);
    }

    // Aliasing src == dst.
    Img alias = in;
    Render(alias.d.data(), alias.w * 4, alias.d.data(), alias.w * 4, alias.w, alias.h, p, BitDepth::F32);
    CHECK(sameImage(alias, ref), "in-place render (src==dst) must match out-of-place render");
}

static void testU8Alpha() {
    Img in(13, 13, 0.0f, 0.0f, 0.0f, 0.0f);
    for (int y = 2; y <= 4; ++y)
        for (int x = 2; x <= 4; ++x) in.set(x, y, 0, 0, 0, 1);
    for (int y = 2; y <= 4; ++y)
        for (int x = 8; x <= 10; ++x) in.set(x, y, 1, 1, 1, 1);
    in.set(5, 3, 0, 0, 0, 153.0f / 255.0f); // a=0.6 near black
    in.set(5, 8, 0, 0, 0, 102.0f / 255.0f); // a=0.4
    in.set(0, 0, 0.2f, 0.3f, 0.4f, 0.0f);   // a=0
    Params p = palette({rgb(0, 0, 0), rgb(1, 1, 1)});
    Img out = render(in, p, BitDepth::U8);
    expectPixel(out, 5, 3, 0, 0, 0, 1, "U8 a=0.6 near black -> black");
    expectPixel(out, 5, 8, 1, 1, 1, 0, "U8 a=0.4 -> transparent white");
    expectPixel(out, 0, 0, 1, 1, 1, 0, "U8 a=0 -> transparent white");
    expectPixel(out, 3, 3, 0, 0, 0, 1, "U8 opaque black");
    expectPixel(out, 9, 3, 1, 1, 1, 1, "U8 opaque white");
}

static void testDegenerate() {
    Params p = palette({rgb(0, 0, 0), rgb(1, 1, 1)});
    Img in(3, 3, 0.5f, 0.5f, 0.5f, 1.0f);
    Img out(3, 3);
    Render(in.d.data(), 12, out.d.data(), 12, 0, 3, p, BitDepth::F32);
    Render(in.d.data(), 12, out.d.data(), 12, 3, 0, p, BitDepth::F32);
    Render(nullptr, 12, out.d.data(), 12, 3, 3, p, BitDepth::F32);
    Render(in.d.data(), 12, nullptr, 12, 3, 3, p, BitDepth::F32);
    CHECK(true, "degenerate inputs must not crash");
}

// ---------------------------------------------------------------------------
// v2 tests

static void testAlphaThresholdAndHarden() {
    Img in(13, 13, 0.0f, 0.0f, 0.0f, 0.0f);
    for (int y = 2; y <= 4; ++y)
        for (int x = 2; x <= 4; ++x) in.set(x, y, 0, 0, 0, 1);
    for (int y = 2; y <= 4; ++y)
        for (int x = 8; x <= 10; ++x) in.set(x, y, 1, 1, 1, 1);
    in.set(5, 3, 0, 0, 0, 0.6f);
    in.set(6, 3, 1, 1, 1, 0.6f);
    in.set(5, 8, 0, 0, 0, 0.4f);
    in.set(6, 8, 1, 1, 1, 0.4f);
    in.set(12, 12, 0.5f, 0.8f, 0.8f, 0.6f);
    in.set(0, 0, 0.2f, 0.3f, 0.4f, 0.0f);
    Params p = palette({rgb(0, 0, 0), rgb(1, 1, 1)});

    // Default threshold 0.5 (existing behavior).
    Img def = render(in, p, BitDepth::F32);
    expectPixel(def, 5, 3, 0, 0, 0, 1, "default a=0.6 near black -> black");
    expectPixel(def, 5, 8, 1, 1, 1, 0, "default a=0.4 -> transparent white");
    expectPixel(def, 12, 12, 0.5f, 0.8f, 0.8f, 0.6f, "default far partial alpha restored");

    // alphaThreshold=0.3: a=0.4 now snaps to palette.
    p.alphaThreshold = 0.3f;
    Img t3 = render(in, p, BitDepth::F32);
    expectPixel(t3, 5, 3, 0, 0, 0, 1, "thr0.3 a=0.6 -> black");
    expectPixel(t3, 5, 8, 0, 0, 0, 1, "thr0.3 a=0.4 near black -> black");
    expectPixel(t3, 6, 8, 1, 1, 1, 1, "thr0.3 a=0.4 near white -> white");
    expectPixel(t3, 12, 12, 0.5f, 0.8f, 0.8f, 0.6f, "thr0.3 far partial alpha restored");
    expectPixel(t3, 0, 0, 1, 1, 1, 0, "thr0.3 a=0 -> transparent white");

    // alphaThreshold=0.7: a=0.6 now becomes transparent white.
    p.alphaThreshold = 0.7f;
    Img t7 = render(in, p, BitDepth::F32);
    expectPixel(t7, 5, 3, 1, 1, 1, 0, "thr0.7 a=0.6 -> transparent white");
    expectPixel(t7, 5, 8, 1, 1, 1, 0, "thr0.7 a=0.4 -> transparent white");
    expectPixel(t7, 12, 12, 1, 1, 1, 0, "thr0.7 far a=0.6 -> transparent white");

    // Clamping: -1 -> 0, 2 -> 1.
    p.alphaThreshold = -1.0f;
    Img tneg = render(in, p, BitDepth::F32);
    expectPixel(tneg, 5, 8, 0, 0, 0, 1, "thr clamp -1 -> 0: a=0.4 snaps");
    p.alphaThreshold = 2.0f;
    Img tbig = render(in, p, BitDepth::F32);
    expectPixel(tbig, 5, 3, 1, 1, 1, 0, "thr clamp 2 -> 1: a=0.6 transparent white");

    // hardenAlpha=false: Pass 3 skipped, partial alpha and a==0 keep source.
    p.alphaThreshold = 0.5f;
    p.hardenAlpha = false;
    Img nh = render(in, p, BitDepth::F32);
    expectPixel(nh, 5, 3, 0, 0, 0, 0.6f, "hardenAlpha=false keeps a=0.6 black");
    expectPixel(nh, 5, 8, 0, 0, 0, 0.4f, "hardenAlpha=false keeps a=0.4 black");
    expectPixel(nh, 6, 8, 1, 1, 1, 0.4f, "hardenAlpha=false keeps a=0.4 white");
    expectPixel(nh, 12, 12, 0.5f, 0.8f, 0.8f, 0.6f, "hardenAlpha=false keeps far partial");
    expectPixel(nh, 0, 0, 0.2f, 0.3f, 0.4f, 0.0f, "hardenAlpha=false keeps a==0 source");
    expectPixel(nh, 3, 3, 0, 0, 0, 1, "hardenAlpha=false opaque black unchanged");
    expectPixel(nh, 9, 3, 1, 1, 1, 1, "hardenAlpha=false opaque white unchanged");
}

static void testAutoColorTolerance() {
    const int W = 16, H = 16;
    Img in(W, H);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            in.set(x, y, 0.1f * ((x * 7 + y * 13) % 5), 0.1f * ((x * 3 + y * 5) % 7),
                   0.1f * ((x * 11 + y * 2) % 3), 1.0f);
    // Region A: noisy 3x3 around (3,3), center (0.2,0.2,0.2), neighbors +-0.004.
    for (int y = 2; y <= 4; ++y)
        for (int x = 2; x <= 4; ++x) {
            if (x == 3 && y == 3) in.set(x, y, 0.2f, 0.2f, 0.2f, 1.0f);
            else in.set(x, y, ((x + y) % 2) ? 0.204f : 0.196f, 0.2f, 0.2f, 1.0f);
        }
    // Region B: exact 3x3 at (6..8, 6..8) = 0.5.
    for (int y = 6; y <= 8; ++y)
        for (int x = 6; x <= 8; ++x) in.set(x, y, 0.5f, 0.5f, 0.5f, 1.0f);
    // Region C: exact 3x3 at (10..12, 10..12) = 0.505.
    for (int y = 10; y <= 12; ++y)
        for (int x = 10; x <= 12; ++x) in.set(x, y, 0.505f, 0.505f, 0.505f, 1.0f);

    std::vector<Color> out0;
    ScanAutoColors(in.d.data(), W, H, W * 4, out0, 9999, 0.0f);
    CHECK(out0.size() == 2, "auto tol 0: expected 2 colors, got %zu", out0.size());
    if (out0.size() == 2) {
        CHECK(near(out0[0].r, 0.5f) && near(out0[0].g, 0.5f) && near(out0[0].b, 0.5f), "auto tol 0 color0 = 0.5");
        CHECK(near(out0[1].r, 0.505f) && near(out0[1].g, 0.505f) && near(out0[1].b, 0.505f), "auto tol 0 color1 = 0.505");
    }
    std::vector<Color> out1;
    ScanAutoColors(in.d.data(), W, H, W * 4, out1, 9999, 0.01f);
    CHECK(out1.size() == 2, "auto tol 0.01: expected 2 colors, got %zu", out1.size());
    if (out1.size() == 2) {
        CHECK(near(out1[0].r, 0.2f) && near(out1[0].g, 0.2f) && near(out1[0].b, 0.2f), "auto tol 0.01 color0 = 0.2");
        CHECK(near(out1[1].r, 0.5f) && near(out1[1].g, 0.5f) && near(out1[1].b, 0.5f), "auto tol 0.01 color1 = 0.5");
    }
    std::vector<Color> out2;
    ScanAutoColors(in.d.data(), W, H, W * 4, out2, 9999, 0.001f);
    CHECK(out2.size() == 2, "auto tol 0.001: expected 2 colors, got %zu", out2.size());
}

static void testThinLineProtection() {
    const int W = 9, H = 9;
    Img dark(W, H, 1.0f, 1.0f, 1.0f, 1.0f);
    for (int y = 1; y <= 7; ++y) dark.set(4, y, 0.5f, 0.5f, 0.5f, 1.0f);
    Params p = palette({rgb(0, 0, 0), rgb(1, 1, 1)});
    Img off = render(dark, p, BitDepth::F32);
    expectPixel(off, 4, 4, 1, 1, 1, 1, "thinLineProtection=false: gray 1px line snaps to white");
    p.thinLineProtection = true;
    Img on = render(dark, p, BitDepth::F32);
    expectPixel(on, 4, 4, 0, 0, 0, 1, "thinLineProtection=true: gray 1px line preserved as black");
    expectPixel(on, 4, 1, 0, 0, 0, 1, "thinLineProtection=true: line endpoint black");
    expectPixel(on, 4, 7, 0, 0, 0, 1, "thinLineProtection=true: line endpoint black");
    expectPixel(on, 3, 4, 1, 1, 1, 1, "thinLineProtection=true: background white unchanged");
    expectPixel(on, 0, 0, 1, 1, 1, 1, "thinLineProtection=true: corner white unchanged");

    // Light 1px line on black background -> white.
    Img light(W, H, 0.0f, 0.0f, 0.0f, 1.0f);
    for (int y = 1; y <= 7; ++y) light.set(4, y, 0.5f, 0.5f, 0.5f, 1.0f);
    Img lon = render(light, p, BitDepth::F32);
    expectPixel(lon, 4, 4, 1, 1, 1, 1, "thinLineProtection=true: light 1px line preserved as white");
    expectPixel(lon, 3, 4, 0, 0, 0, 1, "thinLineProtection=true: dark background black unchanged");
}

static void testThreadsDeterministic() {
    const int W = 64, H = 64;
    Img in(W, H, 1.0f, 1.0f, 1.0f, 1.0f);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float dx = float(x) - 31.5f, dy = float(y) - 31.5f;
            float r = std::sqrt(dx * dx + dy * dy);
            if (r > 20.0f && r < 26.0f) {
                float t = (r - 20.0f) / 6.0f;
                in.set(x, y, 1.0f - t, 1.0f - t, 1.0f - t, 1.0f);
            } else if (x >= 8 && x <= 20 && y >= 8 && y <= 20) {
                in.set(x, y, 1.0f, 0.0f, 0.0f, 1.0f);
            } else if (x >= 44 && x <= 56 && y >= 44 && y <= 56) {
                in.set(x, y, 0.0f, 0.0f, 1.0f, 0.5f);
            } else if (x == 32 && y >= 4 && y <= 59) {
                in.set(x, y, 0.5f, 0.5f, 0.5f, 1.0f);
            }
        }
    }
    Params p = palette({rgb(0, 0, 0), rgb(1, 1, 1), rgb(1, 0, 0), rgb(0, 0, 1)});
    p.useAutoColors = true;
    p.alphaThreshold = 0.3f;
    p.thinLineProtection = true;
    p.threads = 1;
    Img ref = render(in, p, BitDepth::F32);
    for (int t : {2, 4, 8, 0}) {
        p.threads = t;
        Img out = render(in, p, BitDepth::F32);
        CHECK(sameImage(ref, out), "threads=%d must match single-thread bit-exactly", t);
    }
}

static void testAutoColorParallel() {
    // 512x512 = 262144 pixels exercises the parallel auto-color scan path.
    const int W = 512, H = 512;
    Img in(W, H);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            in.set(x, y, 0.1f * ((x * 7 + y * 13) % 5), 0.1f * ((x * 3 + y * 5) % 7),
                   0.1f * ((x * 11 + y * 2) % 3), 1.0f);
    // A: exact 0.5 at (10..12,10..12)
    for (int y = 10; y <= 12; ++y)
        for (int x = 10; x <= 12; ++x) in.set(x, y, 0.5f, 0.5f, 0.5f, 1.0f);
    // B: exact 0.505 at (100..102,100..102)
    for (int y = 100; y <= 102; ++y)
        for (int x = 100; x <= 102; ++x) in.set(x, y, 0.505f, 0.505f, 0.505f, 1.0f);
    // C: noisy 0.2 at (200..202,200..202), center (201,201)
    for (int y = 200; y <= 202; ++y)
        for (int x = 200; x <= 202; ++x) {
            if (x == 201 && y == 201) in.set(x, y, 0.2f, 0.2f, 0.2f, 1.0f);
            else in.set(x, y, ((x + y) % 2) ? 0.204f : 0.196f, 0.2f, 0.2f, 1.0f);
        }
    // D: exact 0.7 at (400..402,400..402)
    for (int y = 400; y <= 402; ++y)
        for (int x = 400; x <= 402; ++x) in.set(x, y, 0.7f, 0.7f, 0.7f, 1.0f);

    std::vector<Color> out0;
    ScanAutoColors(in.d.data(), W, H, W * 4, out0, 9999, 0.0f);
    CHECK(out0.size() == 3, "parallel auto tol 0: expected 3 colors, got %zu", out0.size());
    if (out0.size() == 3) {
        CHECK(near(out0[0].r, 0.5f) && near(out0[1].r, 0.505f) && near(out0[2].r, 0.7f),
              "parallel auto tol 0 order/values: %.4f %.4f %.4f", out0[0].r, out0[1].r, out0[2].r);
    }
    std::vector<Color> out1;
    ScanAutoColors(in.d.data(), W, H, W * 4, out1, 9999, 0.01f);
    CHECK(out1.size() == 3, "parallel auto tol 0.01: expected 3 colors, got %zu", out1.size());
    if (out1.size() == 3) {
        CHECK(near(out1[0].r, 0.5f) && near(out1[1].r, 0.2f) && near(out1[2].r, 0.7f),
              "parallel auto tol 0.01 order/values: %.4f %.4f %.4f", out1[0].r, out1[1].r, out1[2].r);
    }
    std::vector<Color> out2;
    ScanAutoColors(in.d.data(), W, H, W * 4, out2, 2, 0.0f);
    CHECK(out2.size() == 2, "parallel auto cap=2: expected 2 colors, got %zu", out2.size());
    if (out2.size() == 2) {
        CHECK(near(out2[0].r, 0.5f) && near(out2[1].r, 0.505f), "parallel auto cap=2 values");
    }
}

static void testAutoColorParallelStripes() {
    // 512x512 = 262144 pixels exercises the parallel exact auto-color scan.
    // 1px AA stripes and a 1px line must NOT be treated as uniform 3x3 regions.
    const int W = 512, H = 512;
    Img in(W, H, 1.0f, 1.0f, 1.0f, 1.0f);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < 200; ++x) in.set(x, y, 0.0f, 0.0f, 0.0f, 1.0f);
        in.set(200, y, 0.25f, 0.25f, 0.25f, 1.0f);
        in.set(201, y, 0.5f, 0.5f, 0.5f, 1.0f);
        in.set(202, y, 0.75f, 0.75f, 0.75f, 1.0f);
    }
    for (int y = 100; y <= 400; ++y) in.set(400, y, 0.5f, 0.5f, 0.5f, 1.0f);

    std::vector<Color> out0;
    ScanAutoColors(in.d.data(), W, H, W * 4, out0, 9999, 0.0f);
    CHECK(out0.size() == 2, "parallel stripes tol 0: expected 2 colors (black, white), got %zu", out0.size());
    if (out0.size() == 2) {
        CHECK(near(out0[0].r, 0.0f) && near(out0[0].g, 0.0f) && near(out0[0].b, 0.0f), "stripes auto[0] black");
        CHECK(near(out0[1].r, 1.0f) && near(out0[1].g, 1.0f) && near(out0[1].b, 1.0f), "stripes auto[1] white");
    }
    std::vector<Color> out1;
    ScanAutoColors(in.d.data(), W, H, W * 4, out1, 9999, 0.01f);
    CHECK(out1.size() == 2, "parallel stripes tol 0.01: expected 2 colors, got %zu", out1.size());
    std::vector<Color> out2;
    ScanAutoColors(in.d.data(), W, H, W * 4, out2, 1, 0.0f);
    CHECK(out2.size() == 1 && near(out2[0].r, 0.0f), "parallel stripes cap=1 -> black only");

    Params p;
    p.useAutoColors = true;
    p.thinLineProtection = true;
    Img out = render(in, p, BitDepth::F32);
    // AA stripes snap to black or white (no intermediate gray).
    for (int x = 200; x <= 202; ++x) {
        float v = out.d[(size_t(100) * W + x) * 4];
        CHECK(near(v, 0.0f) || near(v, 1.0f), "AA stripe col %d snapped to black/white, got %.4f", x, v);
    }
    // 1px gray line on white is preserved as black by thin-line protection.
    expectPixel(out, 400, 250, 0, 0, 0, 1, "1px line preserved as black");
    expectPixel(out, 399, 250, 1, 1, 1, 1, "background white unchanged");
}

int main() {
    testPassThrough();
    testIsActive();
    testExactMatchAndSnap();
    testPairFitThreeColors();
    testRingRadius2();
    testNoPickKeepsOriginal();
    testPartialAlpha();
    testAutoColors();
    testBitDepths();
    testPaletteAlphaAndDuplicates();
    testStrideAndAlias();
    testU8Alpha();
    testDegenerate();
    testAlphaThresholdAndHarden();
    testAutoColorTolerance();
    testThinLineProtection();
    testThreadsDeterministic();
    testAutoColorParallel();
    testAutoColorParallelStripes();
    std::printf("%d checks passed, %d failed\n", g_pass, g_fail);
    if (g_fail == 0) {
        std::printf("ALL CELRESTORE CONTRACT TESTS PASSED\n");
        return 0;
    }
    return 1;
}
