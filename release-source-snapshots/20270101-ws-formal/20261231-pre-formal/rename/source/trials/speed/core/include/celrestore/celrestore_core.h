// Copyright 2026 CelRestore contributors. Licensed under the Apache License, Version 2.0.
// Ported into AC Suite verbatim from the CelRestore core except this
// notice header; see NOTICE and LICENSE at the suite root. No algorithm changes.
// CelRestore core API with an opt-in AC Key-safe trial.
// Host-independent C++17 implementation of the OLM Anti Anti Alias pipeline:
// remove anti-aliasing and posterize to a palette.
// The CelRestore release (v2): partial-alpha controls, auto-color tolerance, thin-line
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
    // Worker threads for Render. 0 = auto (hardware_concurrency), 1 = single.
    // Results must be bit-identical for any thread count.
    int threads = 0;
    // AC trial: use opposing exact local palette anchors for opaque seam
    // pixels instead of the global-nearest legacy pass. Other RGB is preserved.
    bool keySafeBoundaries = false;
    int keySafeWidth = 3;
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
void ScanAutoColors(const float* data, int width, int height, int stride,
                    std::vector<Color>& out, int cap, float tolerance = 0.0f);

// Applies the Anti Anti Alias pipeline.
// src/dst are RGBA float buffers in straight (unpremultiplied) space, row-major,
// top-to-bottom. srcStride/dstStride are in floats (>= width*4). src and dst may alias.
// `depth` selects the quantization/matching rules (U8, U16, F32).
void Render(const float* src, int srcStride, float* dst, int dstStride,
            int width, int height, const Params& params, BitDepth depth);

// Exact restricted Float premultiplied->premultiplied path. Caller proves all
// raw RGBA finite, alpha in [0,1], no overlapping buffers, positive strides;
// KeySafe only, HardenAlpha off, zero auto tolerance. Other inputs use Render().
bool RenderKeySafePremulF32(const float* src,int srcStride,float* dst,int dstStride,
                           int width,int height,const Params& params);
}  // namespace celrestore
