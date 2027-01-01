#pragma once
// Shared GPU blur/filter library for AC Suite OFX plugins, built on the
// dynamic runtime in ofx_cuda_runtime.h. All buffers are device pointers
// (packed w*h floats, or w*h float4 for the RGBA variants); the caller
// owns the context/stream and must hold scratch.mutex (a recursive_mutex)
// across calls that share scratch buffers, mirroring the runtime's
// ScratchSlot contract. Module compilation is cached once per
// (ctx, "ofx_cuda_filters_v1"); Gaussian kernels are generated on-device
// (zero host->device copies, zero stream synchronizations).
#include <cstddef>

#include "ofx_cuda_runtime.h"

namespace animecomp {
namespace ofx {
namespace cuda {

// Separable Gaussian blur, 1 channel. sigma <= 0 or non-finite becomes a
// weighted copy/accumulate. accum_mode 0: dst = weight*blur(src);
// 1: dst += weight*blur(src). tmp_buf_idx/kern_buf_idx select ScratchSlot
// buffers for the horizontal intermediate and the generated kernel.
bool gaussian_blur_1ch(void* ctx, int dev, void* stream, const void* d_src, void* d_dst,
                       int w, int h, float sigma, ScratchSlot& slot,
                       int tmp_buf_idx, int kern_buf_idx,
                       float weight = 1.0f, int accum_mode = 0);

// Same, for packed RGBA float4 pixels (alpha channel blurred like the rest,
// matching core::gaussian_blur_rgba).
bool gaussian_blur_rgba(void* ctx, int dev, void* stream, const void* d_src, void* d_dst,
                        int w, int h, float sigma, ScratchSlot& slot,
                        int tmp_buf_idx, int kern_buf_idx,
                        float weight = 1.0f, int accum_mode = 0);

// Box blur radius>=0, 1 channel: exact clamped-window mean divided by
// (2*radius+1), computed with an O(1)-per-pixel double sliding sum.
bool box_blur_1ch(void* ctx, int dev, void* stream, const void* d_src, void* d_dst,
                  int w, int h, int radius, ScratchSlot& slot, int tmp_buf_idx);

// Directional blur along angle_deg (0 = +X, 90 = +Y down), matching
// core::directional_blur_1ch bilinear sampling. radius <= 0 copies.
bool directional_blur_1ch(void* ctx, int dev, void* stream, const void* d_src, void* d_dst,
                          int w, int h, float radius, float angle_deg);

} // namespace cuda
} // namespace ofx
} // namespace animecomp
