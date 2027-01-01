// Shared GPU filters (see ofx_cuda_filters.h). Separable Gaussian with
// replicated borders and float accumulation in the same tap order as
// core/src/filters.cpp; the Gaussian kernel itself is generated on-device
// by cf_make_gauss_kernel (double weights/sum, normalized float output),
// so steady-state rendering performs zero host->device copies and zero
// stream synchronizations.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include "ofx_cuda_filters.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace animecomp {
namespace ofx {
namespace cuda {
namespace {

const char* kKey = "ofx_cuda_filters_v1";

const char* kSource = R"CUDA(
extern "C" {

__device__ __forceinline__ float cf_finite(float v) { return isfinite(v) ? v : 0.0f; }

// Generate a normalized Gaussian kernel on-device: weights are computed in
// double (exp(-i^2 / (2 sigma^2))), summed with a shared-memory reduction,
// and written back as float(w / sum). len = 2*r+1, arbitrary r >= 1 via a
// strided loop over 256 threads. Two passes recompute exp() (cheap) so no
// large shared array is needed.
__global__ void cf_make_gauss_kernel(float* __restrict__ d_k, int len, int r, float sigma) {
    __shared__ double sdata[256];
    __shared__ double total;
    int tid = (int)threadIdx.x;
    double s2 = 2.0 * (double)sigma * (double)sigma;
    double partial = 0.0;
    for (int idx = tid; idx < len; idx += 256) {
        double i = (double)(idx - r);
        partial += exp(-(i * i) / s2);
    }
    sdata[tid] = partial;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) sdata[tid] += sdata[tid + stride];
        __syncthreads();
    }
    if (tid == 0) total = sdata[0];
    __syncthreads();
    double sum = total;
    for (int idx = tid; idx < len; idx += 256) {
        double i = (double)(idx - r);
        double wgt = exp(-(i * i) / s2);
        d_k[idx] = (sum > 0.0) ? float(wgt / sum) : 0.0f;
    }
}

__global__ void cf_copy_scale_f1(const float* __restrict__ src, float* __restrict__ dst,
                                 int n, float weight, int accum) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = weight * src[idx];
    dst[idx] = accum ? dst[idx] + v : v;
}

__global__ void cf_copy_scale_f4(const float4* __restrict__ src, float4* __restrict__ dst,
                                 int n, float weight, int accum) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float4 s = src[idx];
    float4 v = make_float4(weight * s.x, weight * s.y, weight * s.z, weight * s.w);
    if (accum) {
        float4 d = dst[idx];
        dst[idx] = make_float4(d.x + v.x, d.y + v.y, d.z + v.z, d.w + v.w);
    } else {
        dst[idx] = v;
    }
}

__global__ void cf_gauss_h_f1(const float* __restrict__ src, float* __restrict__ dst,
                              const float* __restrict__ kern, int w, int h, int r) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    const float* srow = src + (size_t)y * w;
    float acc = 0.0f;
    for (int i = -r; i <= r; ++i) {
        int cx = x + i;
        cx = cx < 0 ? 0 : (cx >= w ? w - 1 : cx);
        acc += srow[cx] * kern[i + r];
    }
    dst[(size_t)y * w + x] = acc;
}

__global__ void cf_gauss_v_f1(const float* __restrict__ src, float* __restrict__ dst,
                              const float* __restrict__ kern, int w, int h, int r,
                              float weight, int accum) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    float acc = 0.0f;
    for (int i = -r; i <= r; ++i) {
        int cy = y + i;
        cy = cy < 0 ? 0 : (cy >= h ? h - 1 : cy);
        acc += src[(size_t)cy * w + x] * kern[i + r];
    }
    float v = weight * acc;
    size_t idx = (size_t)y * w + x;
    dst[idx] = accum ? dst[idx] + v : v;
}

__global__ void cf_gauss_h_f4(const float4* __restrict__ src, float4* __restrict__ dst,
                              const float* __restrict__ kern, int w, int h, int r) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    const float4* srow = src + (size_t)y * w;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int i = -r; i <= r; ++i) {
        int cx = x + i;
        cx = cx < 0 ? 0 : (cx >= w ? w - 1 : cx);
        float4 p = srow[cx];
        float ki = kern[i + r];
        a0 += p.x * ki; a1 += p.y * ki; a2 += p.z * ki; a3 += p.w * ki;
    }
    dst[(size_t)y * w + x] = make_float4(a0, a1, a2, a3);
}

__global__ void cf_gauss_v_f4(const float4* __restrict__ src, float4* __restrict__ dst,
                              const float* __restrict__ kern, int w, int h, int r,
                              float weight, int accum) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int i = -r; i <= r; ++i) {
        int cy = y + i;
        cy = cy < 0 ? 0 : (cy >= h ? h - 1 : cy);
        float4 p = src[(size_t)cy * w + x];
        float ki = kern[i + r];
        a0 += p.x * ki; a1 += p.y * ki; a2 += p.z * ki; a3 += p.w * ki;
    }
    size_t idx = (size_t)y * w + x;
    if (accum) {
        float4 d = dst[idx];
        dst[idx] = make_float4(d.x + weight * a0, d.y + weight * a1,
                               d.z + weight * a2, d.w + weight * a3);
    } else {
        dst[idx] = make_float4(weight * a0, weight * a1, weight * a2, weight * a3);
    }
}

// Box blur: one thread per row (horizontal) / per column (vertical) with a
// double sliding sum over the clamped window, matching core arithmetic.
__global__ void cf_box_h_f1(const float* __restrict__ src, float* __restrict__ dst,
                            int w, int h, int radius, double win) {
    int y = blockIdx.y;
    if (y >= h) return;
    const float* srow = src + (size_t)y * w;
    float* drow = dst + (size_t)y * w;
    double acc = 0.0;
    for (int i = -radius; i <= radius; ++i) {
        int cx = i < 0 ? 0 : (i >= w ? w - 1 : i);
        acc += (double)srow[cx];
    }
    for (int x = 0; x < w; ++x) {
        drow[x] = float(acc / win);
        if (x + 1 < w) {
            int ca = x + radius + 1; ca = ca >= w ? w - 1 : ca;
            int cs = x - radius; cs = cs < 0 ? 0 : cs;
            acc += (double)srow[ca] - (double)srow[cs];
        }
    }
}

__global__ void cf_box_v_f1(const float* __restrict__ src, float* __restrict__ dst,
                            int w, int h, int radius, double win) {
    int x = blockIdx.x;
    if (x >= w) return;
    double acc = 0.0;
    for (int i = -radius; i <= radius; ++i) {
        int cy = i < 0 ? 0 : (i >= h ? h - 1 : i);
        acc += (double)src[(size_t)cy * w + x];
    }
    for (int y = 0; y < h; ++y) {
        dst[(size_t)y * w + x] = float(acc / win);
        if (y + 1 < h) {
            int ca = y + radius + 1; ca = ca >= h ? h - 1 : ca;
            int cs = y - radius; cs = cs < 0 ? 0 : cs;
            acc += (double)src[(size_t)ca * w + x] - (double)src[(size_t)cs * w + x];
        }
    }
}

__device__ __forceinline__ float cf_bilinear(const float* __restrict__ src, int w, int h, float x, float y) {
    x = x < 0.0f ? 0.0f : (x > float(w - 1) ? float(w - 1) : x);
    y = y < 0.0f ? 0.0f : (y > float(h - 1) ? float(h - 1) : y);
    int x0 = int(floorf(x)), y0 = int(floorf(y));
    int x1 = x0 + 1 < w ? x0 + 1 : w - 1;
    int y1 = y0 + 1 < h ? y0 + 1 : h - 1;
    float fx = x - float(x0), fy = y - float(y0);
    float tl = src[(size_t)y0 * w + x0], tr = src[(size_t)y0 * w + x1];
    float bl = src[(size_t)y1 * w + x0], br = src[(size_t)y1 * w + x1];
    float top = tl * (1.0f - fx) + tr * fx;
    float bot = bl * (1.0f - fx) + br * fx;
    return top * (1.0f - fy) + bot * fy;
}

__global__ void cf_dir_blur_f1(const float* __restrict__ src, float* __restrict__ dst,
                               int w, int h, int steps, float dx, float dy, float radius) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    double acc = 0.0;
    for (int i = 0; i < steps; ++i) {
        float t = steps == 1 ? 0.0f : (-radius + 2.0f * radius * float(i) / float(steps - 1));
        acc += (double)cf_bilinear(src, w, h, float(x) + dx * t, float(y) + dy * t);
    }
    dst[(size_t)y * w + x] = float(acc / (double)steps);
}

} // extern "C"
)CUDA";

enum KIdx { K_MAKE = 0, K_COPY_F1, K_COPY_F4, K_GH_F1, K_GV_F1, K_GH_F4, K_GV_F4, K_BOX_H, K_BOX_V, K_DIR, K_COUNT };
const char* kNames[K_COUNT] = {"cf_make_gauss_kernel", "cf_copy_scale_f1", "cf_copy_scale_f4",
                               "cf_gauss_h_f1", "cf_gauss_v_f1", "cf_gauss_h_f4", "cf_gauss_v_f4",
                               "cf_box_h_f1", "cf_box_v_f1", "cf_dir_blur_f1"};

CompiledModule* module_for(void* ctx, int dev) {
    return get_or_compile(ctx, dev, kKey, kSource, std::vector<const char*>(kNames, kNames + K_COUNT));
}

// Kernel radius exactly as core::gaussian_kernel (float ceil of 3*sigma).
bool gauss_radius(float sigma, int& r, int& len) {
    if (!std::isfinite(sigma) || sigma <= 0.0f) return false;
    float rd = std::ceil(3.0f * sigma); // float math, exactly as core::gaussian_kernel
    if (!(rd >= 1.0f) || rd > 100000.0f) return false;
    r = int(rd);
    if (r < 1) r = 1;
    len = 2 * r + 1;
    return true;
}

bool launch_2d(void* fn, int w, int h, void* stream, void** args) {
    unsigned gx = unsigned((w + 15) / 16), gy = unsigned((h + 15) / 16);
    return launch(fn, gx, gy, 1, 16, 16, 1, stream, args);
}

bool copy_scale_f1(CompiledModule* mod, void* stream, const void* src, void* dst,
                   size_t n, float weight, int accum) {
    const float* s = (const float*)src;
    float* d = (float*)dst;
    int ni = (int)n;
    if (size_t(ni) != n) return false;
    unsigned gx = unsigned((ni + 255) / 256);
    void* a[] = {(void*)&s, &d, &ni, &weight, &accum};
    return launch(mod->funcs[K_COPY_F1], gx, 1, 1, 256, 1, 1, stream, a);
}

bool copy_scale_f4(CompiledModule* mod, void* stream, const void* src, void* dst,
                   size_t n, float weight, int accum) {
    const void* s = src;
    void* d = dst;
    int ni = (int)n;
    if (size_t(ni) != n) return false;
    unsigned gx = unsigned((ni + 255) / 256);
    void* a[] = {(void*)&s, &d, &ni, &weight, &accum};
    return launch(mod->funcs[K_COPY_F4], gx, 1, 1, 256, 1, 1, stream, a);
}

} // namespace

bool gaussian_blur_1ch(void* ctx, int dev, void* stream, const void* d_src, void* d_dst,
                       int w, int h, float sigma, ScratchSlot& slot,
                       int tmp_buf_idx, int kern_buf_idx, float weight, int accum_mode) {
    if (!ctx || dev < 0 || !d_src || !d_dst || w <= 0 || h <= 0) return false;
    CompiledModule* mod = module_for(ctx, dev);
    if (!mod || !mod->ok) return false;
    const size_t n = size_t(w) * size_t(h);
    int r = 0, len = 0;
    if (!gauss_radius(sigma, r, len)) {
        return copy_scale_f1(mod, stream, d_src, d_dst, n, weight, accum_mode ? 1 : 0);
    }
    void* d_tmp = ensure_bytes(slot, stream, tmp_buf_idx, n * sizeof(float));
    void* d_kern = ensure_bytes(slot, stream, kern_buf_idx, size_t(len) * sizeof(float));
    if (!d_tmp || !d_kern) return false;
    {
        void* a[] = {&d_kern, &len, &r, &sigma};
        if (!launch(mod->funcs[K_MAKE], 1, 1, 1, 256, 1, 1, stream, a)) return false;
    }
    {
        void* a[] = {(void*)&d_src, &d_tmp, &d_kern, &w, &h, &r};
        if (!launch_2d(mod->funcs[K_GH_F1], w, h, stream, a)) return false;
    }
    {
        float wt = weight;
        int acc = accum_mode ? 1 : 0;
        void* a[] = {&d_tmp, (void*)&d_dst, &d_kern, &w, &h, &r, &wt, &acc};
        if (!launch_2d(mod->funcs[K_GV_F1], w, h, stream, a)) return false;
    }
    return true;
}

bool gaussian_blur_rgba(void* ctx, int dev, void* stream, const void* d_src, void* d_dst,
                        int w, int h, float sigma, ScratchSlot& slot,
                        int tmp_buf_idx, int kern_buf_idx, float weight, int accum_mode) {
    if (!ctx || dev < 0 || !d_src || !d_dst || w <= 0 || h <= 0) return false;
    CompiledModule* mod = module_for(ctx, dev);
    if (!mod || !mod->ok) return false;
    const size_t n = size_t(w) * size_t(h);
    int r = 0, len = 0;
    if (!gauss_radius(sigma, r, len)) {
        return copy_scale_f4(mod, stream, d_src, d_dst, n, weight, accum_mode ? 1 : 0);
    }
    void* d_tmp = ensure_bytes(slot, stream, tmp_buf_idx, n * 4u * sizeof(float));
    void* d_kern = ensure_bytes(slot, stream, kern_buf_idx, size_t(len) * sizeof(float));
    if (!d_tmp || !d_kern) return false;
    {
        void* a[] = {&d_kern, &len, &r, &sigma};
        if (!launch(mod->funcs[K_MAKE], 1, 1, 1, 256, 1, 1, stream, a)) return false;
    }
    {
        void* a[] = {(void*)&d_src, &d_tmp, &d_kern, &w, &h, &r};
        if (!launch_2d(mod->funcs[K_GH_F4], w, h, stream, a)) return false;
    }
    {
        float wt = weight;
        int acc = accum_mode ? 1 : 0;
        void* a[] = {&d_tmp, (void*)&d_dst, &d_kern, &w, &h, &r, &wt, &acc};
        if (!launch_2d(mod->funcs[K_GV_F4], w, h, stream, a)) return false;
    }
    return true;
}

bool box_blur_1ch(void* ctx, int dev, void* stream, const void* d_src, void* d_dst,
                  int w, int h, int radius, ScratchSlot& slot, int tmp_buf_idx) {
    if (!ctx || dev < 0 || !d_src || !d_dst || w <= 0 || h <= 0) return false;
    CompiledModule* mod = module_for(ctx, dev);
    if (!mod || !mod->ok) return false;
    const size_t n = size_t(w) * size_t(h);
    if (radius <= 0) {
        return copy_scale_f1(mod, stream, d_src, d_dst, n, 1.0f, 0);
    }
    void* d_tmp = ensure_bytes(slot, stream, tmp_buf_idx, n * sizeof(float));
    if (!d_tmp) return false;
    double win = double(2 * radius + 1);
    {
        void* a[] = {(void*)&d_src, &d_tmp, &w, &h, &radius, &win};
        if (!launch(mod->funcs[K_BOX_H], 1, unsigned(h), 1, 1, 1, 1, stream, a)) return false;
    }
    {
        void* a[] = {&d_tmp, (void*)&d_dst, &w, &h, &radius, &win};
        if (!launch(mod->funcs[K_BOX_V], unsigned(w), 1, 1, 1, 1, 1, stream, a)) return false;
    }
    return true;
}

bool directional_blur_1ch(void* ctx, int dev, void* stream, const void* d_src, void* d_dst,
                          int w, int h, float radius, float angle_deg) {
    if (!ctx || dev < 0 || !d_src || !d_dst || w <= 0 || h <= 0) return false;
    CompiledModule* mod = module_for(ctx, dev);
    if (!mod || !mod->ok) return false;
    const size_t n = size_t(w) * size_t(h);
    if (!std::isfinite(radius) || radius <= 0.0f) {
        return copy_scale_f1(mod, stream, d_src, d_dst, n, 1.0f, 0);
    }
    double rad = double(std::isfinite(angle_deg) ? angle_deg : 0.0f) * 3.14159265358979323846 / 180.0;
    float dx = float(std::cos(rad)), dy = float(std::sin(rad));
    int steps = int(std::ceil(2.0 * double(radius))) + 1;
    if (steps < 1) steps = 1;
    void* a[] = {(void*)&d_src, (void*)&d_dst, &w, &h, &steps, &dx, &dy, &radius};
    return launch_2d(mod->funcs[K_DIR], w, h, stream, a);
}

} // namespace cuda
} // namespace ofx
} // namespace animecomp
