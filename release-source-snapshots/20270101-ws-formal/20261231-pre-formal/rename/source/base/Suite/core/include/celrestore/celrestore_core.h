// Copyright 2026 CelRestore contributors. Licensed under the Apache License, Version 2.0.
// Ported into AC Suite (Item 212) verbatim from CelRestore-ofx 27e3a94 except this
// notice header; see NOTICE and LICENSE at the suite root. Item 219 adds opt-in paths.
// CelRestore core API (Layer-2 owned; do not modify).
// Host-independent C++17 implementation of the OLM Anti Anti Alias pipeline:
// remove anti-aliasing and posterize to a palette.
// Item 209 (v2): partial-alpha controls, auto-color tolerance, thin-line
// protection and deterministic multithreading.
#pragma once

#include <vector>

namespace celrestore {

struct Color {
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
    float a = 1.0f;
};

enum class BitDepth {
    U8 = 8,
    U16 = 16,
    F32 = 32
};

struct Params {
    // User palette. Alpha is forced to 1.0 by Render().
    std::vector<Color> colors;
    // Append auto-detected colors (uniform 3x3 opaque regions) to the palette.
    // Core default stays false for backward compatibility; the OFX plugin
    // defaults this parameter to true (zero-config).
    bool useAutoColors = false;
    // Upper bound for auto-detected colors.
    int maxAutoColors = 9999;
    // Pass 3 partial-alpha threshold (0..1, clamped). Used when hardenAlpha is true:
    //   a <= alphaThreshold -> transparent white (1,1,1,0)
    //   alphaThreshold < a < 1 -> nearest palette color from the B ring
// The Suite opt-in linePreserve path below has separate threshold/routing rules.
    float alphaThreshold = 0.5f;
    // When false, Pass 3 is skipped: partial-alpha and a==0 pixels keep source.
    bool hardenAlpha = true;
    // Auto-color scan tolerance (0..0.1, clamped). 0 = exact OLM behavior.
    // Uniformity and dedupe use max(0.0002, tolerance) per channel.
    float autoColorTolerance = 0.0f;
    // Pass 2 thin-line protection: strict local-extremum opaque pixels snap to
    // the extreme palette color when within distance 0.9 (RGB Euclidean).
    // Core default false; the OFX plugin defaults this parameter to true.
    bool thinLineProtection = false;
    // Item 219 line-preservation controls. Core defaults keep the legacy
    // CelRestore 27e3a94 behavior; AC AntiAntiAlias defaults these to true.
    // blendGate: Pass 2 only snaps an opaque non-exact pixel to a ring palette
    // pair when the pixel is explainable as a blend of the two colors
    // (projection in (0.05, 0.95), residual <= 0.35*|C1-C2|). Otherwise the
    // pixel snaps to the nearest global palette color within 0.35, or keeps
    // the source pixel when no palette color is close.
    bool blendGate = false;
    // thinLineAutoColors: auto palette scan also appends colors of 1px line
    // cores (strict local luminance extrema) after the uniform 3x3 colors.
    bool thinLineAutoColors = false;
    // linePreserve: Pass 3 uses `a < alphaThreshold` (a == alphaThreshold is
    // kept), snaps partial-alpha pixels to the nearest global palette color
    // within 0.35 (else keeps source), and thinLineProtection uses the
    // redesigned ridge/valley detector plus locally supported ink endpoints.
    // Without palette colors, new hardening still rejects alpha below the threshold.
    bool linePreserve = false;
    // Worker threads for Render. 0 = auto (hardware_concurrency), 1 = single.
    // Results must be bit-identical for any thread count.
    int threads = 0;
};

// True when the user palette is non-empty and is not exactly a single black color.
// (Auto colors are not considered here; Render() checks the full palette after scanning.)
bool IsActive(const Params& params);

// Auto color scan: appends the color of every opaque pixel (a == 1.0) whose 3x3
// neighborhood is uniform within `tolerance` (all 8 neighbors within tolerance of
// the center, per channel) in scan order (top-to-bottom, left-to-right),
// deduplicated with tolerance max(0.0002, tolerance) per channel, until
// out.size() reaches cap. `data` is RGBA float, row-major, `stride` in floats.
// tolerance <= 0 means exact equality (OLM behavior).
// When includeThinLines is true, colors of opaque 1px line cores (pixels that
// are a strict local luminance extremum against both opposite neighbors in
// the horizontal or vertical direction) are appended after the uniform colors,
// with the same dedupe/cap rules. AA ramp intermediates are not extrema and
// are therefore not added.
void ScanAutoColors(const float* data, int width, int height, int stride,
                    std::vector<Color>& out, int cap, float tolerance = 0.0f,
                    bool includeThinLines = false);

// Applies the Anti Anti Alias pipeline.
// src/dst are RGBA float buffers in straight (unpremultiplied) space, row-major,
// top-to-bottom. srcStride/dstStride are in floats (>= width*4). src and dst may alias.
// `depth` selects the quantization/matching rules (U8, U16, F32).
void Render(const float* src, int srcStride, float* dst, int dstStride,
            int width, int height, const Params& params, BitDepth depth);

// Float-only exact-auto scan fast path. Proves the same conservative
// exponent-OR finite condition as the OFX wrapper and, if requireOpaque,
// every source alpha bit-exactly equals 1.0. Manual palette must be finite.
// Returns false without changing destination if no complete proof is
// available. Caller must provide full source rectangle and valid strides.
bool RenderVerifiedFloat(const float* src, int srcStride, float* dst, int dstStride,
                         int width, int height, const Params& params,
                         bool requireOpaque);

}  // namespace celrestore
