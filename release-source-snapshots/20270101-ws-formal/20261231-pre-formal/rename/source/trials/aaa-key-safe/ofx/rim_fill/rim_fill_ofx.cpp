// AC RimFill - OFX 1.4 plugin (P0-3). See docs/contracts/rim-fill.md.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "ofxCore.h"
#include "ofxGPURender.h"
#include "ofxsImageEffect.h"
#include "ofxsMultiThread.h"
#include "ofxsParam.h"

#include "ofx_plugin_base.h"
#include "ofx_cuda_runtime.h"
#include "ofx_cuda_filters.h"
#include "animecomp/rim_fill.h"

using namespace animecomp::ofx;

namespace {

const char* kPluginId = "com.46slv.ac.rimfill";
const char* kPluginLabel = "AC RimFill";
const char* kPluginGroup = "AC";
const char* kCudaKey = "rimfill_v1";

// Kernels mirror render_rim_fill after the OFX premul read: effective
// alpha (optional white-as-transparent), directional shifted-alpha rim,
// shared-library softness blur, exact compose.
const char* kCudaSource = R"CUDA(
extern "C" {

__device__ __forceinline__ float rf_finite(float v) { return isfinite(v) ? v : 0.0f; }
__device__ __forceinline__ float rf_clamp01(float v) {
    v = rf_finite(v);
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}
__device__ __forceinline__ float rf_max0fin(float v) { v = rf_finite(v); return v > 0.0f ? v : 0.0f; }

__device__ __forceinline__ float4 rf_read_raw(const char* bytes, int rb, int x, int y) {
    return *(reinterpret_cast<const float4*>(bytes + (long long)y * rb) + x);
}

// OFX premul read pixel (may carry negative RGB; sanitized by the core step).
__device__ __forceinline__ float4 rf_read_premul(float4 s, int unpremul) {
    float pa = rf_clamp01(s.w);
    if (pa <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (unpremul) {
        return make_float4(rf_finite(s.x) * pa, rf_finite(s.y) * pa, rf_finite(s.z) * pa, pa);
    }
    return make_float4(rf_finite(s.x), rf_finite(s.y), rf_finite(s.z), pa);
}

// Core sanitized premul pixel.
__device__ __forceinline__ float4 rf_base_pixel(float4 pm) {
    float a = rf_clamp01(pm.w);
    if (a <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return make_float4(rf_max0fin(pm.x), rf_max0fin(pm.y), rf_max0fin(pm.z), a);
}

// write_image_ofx float conversion (premul -> stored pixel).
__device__ __forceinline__ float4 rf_write_convert(float4 p, int dst_premul) {
    float oa = rf_clamp01(p.w);
    float orr, og, ob;
    if (dst_premul) {
        if (oa <= 0.0f) { orr = og = ob = 0.0f; }
        else {
            orr = fminf(rf_finite(p.x), oa);
            og = fminf(rf_finite(p.y), oa);
            ob = fminf(rf_finite(p.z), oa);
        }
    } else {
        if (oa <= 1e-7f) { orr = og = ob = 0.0f; oa = 0.0f; }
        else {
            float inv = 1.0f / oa;
            orr = rf_clamp01(rf_finite(p.x) * inv);
            og = rf_clamp01(rf_finite(p.y) * inv);
            ob = rf_clamp01(rf_finite(p.z) * inv);
        }
    }
    return make_float4(orr, og, ob, oa);
}

__device__ __forceinline__ int rf_sample_coord(int i, int src_n, int dst_n) {
    int s = (src_n == dst_n) ? i : int((long long)i * src_n / (dst_n > 0 ? dst_n : 1));
    return s < 0 ? 0 : (s >= src_n ? src_n - 1 : s);
}

// blend_over_premul with preserved alpha.
__device__ __forceinline__ float4 rf_blend(float4 base, float fx_r, float fx_g, float fx_b,
                                           float fx_mask, float opacity, int mode) {
    float a_base = rf_clamp01(base.w);
    float sr = 0.0f, sg = 0.0f, sb = 0.0f;
    if (a_base > 1e-7f) {
        float inv = 1.0f / a_base;
        sr = rf_finite(base.x) * inv; sg = rf_finite(base.y) * inv; sb = rf_finite(base.z) * inv;
    }
    float fr = rf_max0fin(fx_r), fg = rf_max0fin(fx_g), fb = rf_max0fin(fx_b);
    float t = rf_clamp01(fx_mask) * rf_clamp01(opacity);
    float out_a = a_base;
    if (out_a <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float mr, mg, mb;
    {
        float b = (mode == 0) ? fr : (mode == 2) ? (sr + fr) : (1.0f - (1.0f - sr) * (1.0f - fr));
        if (mode == 3) b = sr * fr; else if (mode == 4) b = fmaxf(sr, fr);
        mr = sr * (1.0f - t) + b * t;
    }
    {
        float b = (mode == 0) ? fg : (mode == 2) ? (sg + fg) : (1.0f - (1.0f - sg) * (1.0f - fg));
        if (mode == 3) b = sg * fg; else if (mode == 4) b = fmaxf(sg, fg);
        mg = sg * (1.0f - t) + b * t;
    }
    {
        float b = (mode == 0) ? fb : (mode == 2) ? (sb + fb) : (1.0f - (1.0f - sb) * (1.0f - fb));
        if (mode == 3) b = sb * fb; else if (mode == 4) b = fmaxf(sb, fb);
        mb = sb * (1.0f - t) + b * t;
    }
    return make_float4(rf_max0fin(mr) * out_a, rf_max0fin(mg) * out_a, rf_max0fin(mb) * out_a, out_a);
}

// Replicated-bilinear sample of a single-channel device plane.
__device__ __forceinline__ float rf_sample_plane(const float* plane, int tw, int th_img, float fx, float fy) {
    fx = fminf(fmaxf(fx, 0.0f), float(tw - 1));
    fy = fminf(fmaxf(fy, 0.0f), float(th_img - 1));
    int x0 = int(floorf(fx)), y0 = int(floorf(fy));
    int x1 = x0 + 1 < tw ? x0 + 1 : tw - 1;
    int y1 = y0 + 1 < th_img ? y0 + 1 : th_img - 1;
    float tx = fx - float(x0), ty = fy - float(y0);
    float top = plane[(size_t)y0 * tw + x0] * (1.0f - tx) + plane[(size_t)y0 * tw + x1] * tx;
    float bot = plane[(size_t)y1 * tw + x0] * (1.0f - tx) + plane[(size_t)y1 * tw + x1] * tx;
    return top * (1.0f - ty) + bot * ty;
}

// Replicated-bilinear sample of src alpha over the virtual target grid.
__device__ __forceinline__ float rf_sample_alpha(const char* bytes, int rb, int sw, int sh,
                                                 int tw, int th_img, float fx, float fy) {
    fx = fminf(fmaxf(fx, 0.0f), float(tw - 1));
    fy = fminf(fmaxf(fy, 0.0f), float(th_img - 1));
    int x0 = int(floorf(fx)), y0 = int(floorf(fy));
    int x1 = x0 + 1 < tw ? x0 + 1 : tw - 1;
    int y1 = y0 + 1 < th_img ? y0 + 1 : th_img - 1;
    float tx = fx - float(x0), ty = fy - float(y0);
    auto alpha_at = [&](int gx, int gy) -> float {
        int sx = rf_sample_coord(gx, sw, tw);
        int sy = rf_sample_coord(gy, sh, th_img);
        return rf_clamp01(rf_read_raw(bytes, rb, sx, sy).w);
    };
    float top = alpha_at(x0, y0) * (1.0f - tx) + alpha_at(x1, y0) * tx;
    float bot = alpha_at(x0, y1) * (1.0f - tx) + alpha_at(x1, y1) * tx;
    return top * (1.0f - ty) + bot * ty;
}

__global__ void rf_passthrough_or_zero(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                                       char* __restrict__ dst_bytes, int dst_rb, int dst_premul,
                                       int tw, int th_img, int rim_only) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_rb) + x;
    if (rim_only) { *dp = make_float4(0.0f, 0.0f, 0.0f, 0.0f); return; }
    int sx = rf_sample_coord(x, sw, tw);
    int sy = rf_sample_coord(y, sh, th_img);
    float4 pm = rf_base_pixel(rf_read_premul(rf_read_raw(src_bytes, src_rb, sx, sy), src_unpremul));
    *dp = rf_write_convert(pm, dst_premul);
}

// softness <= 0 && !treat_white_transparent: zero-scratch fused render.
__global__ void rf_direct_render(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                                 char* __restrict__ dst_bytes, int dst_rb, int dst_premul,
                                 int tw, int th_img, float dx, float dy, float op01,
                                 float rim_r, float rim_g, float rim_b, int blend_mode, int rim_only) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    int sx = rf_sample_coord(x, sw, tw);
    int sy = rf_sample_coord(y, sh, th_img);
    float4 sraw = rf_read_raw(src_bytes, src_rb, sx, sy);
    float a = rf_clamp01(sraw.w);
    float shifted_a = rf_sample_alpha(src_bytes, src_rb, sw, sh, tw, th_img, float(x) - dx, float(y) - dy);
    float rim_mask = rf_clamp01(a * (1.0f - shifted_a));
    float4 outp;
    if (rim_only) {
        float m = rf_clamp01(rim_mask * op01);
        outp = make_float4(rim_r * m, rim_g * m, rim_b * m, m);
    } else {
        float4 base = rf_base_pixel(rf_read_premul(sraw, src_unpremul));
        outp = rf_blend(base, rim_r, rim_g, rim_b, rim_mask, op01, blend_mode);
    }
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_rb) + x;
    *dp = rf_write_convert(outp, dst_premul);
}

__global__ void rf_extract_eff_a(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                                 float* __restrict__ d_eff_a, int tw, int th_img, int treat_white) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    int sx = rf_sample_coord(x, sw, tw);
    int sy = rf_sample_coord(y, sh, th_img);
    float4 sraw = rf_read_raw(src_bytes, src_rb, sx, sy);
    float4 pm = rf_read_premul(sraw, src_unpremul);
    float a = rf_clamp01(sraw.w);
    float ea = a;
    if (treat_white && a > 0.0f) {
        float pa = rf_clamp01(pm.w);
        float sr = 0.0f, sg = 0.0f, sb = 0.0f;
        if (pa > 1e-7f) {
            float inv = 1.0f / pa;
            sr = rf_finite(pm.x) * inv;
            sg = rf_finite(pm.y) * inv;
            sb = rf_finite(pm.z) * inv;
        }
        if (sr >= 0.999f && sg >= 0.999f && sb >= 0.999f) ea = 0.0f;
    }
    d_eff_a[(size_t)y * tw + x] = ea;
}

__global__ void rf_extract_raw_rim(const float* __restrict__ d_eff_a, float* __restrict__ d_raw_rim,
                                   int tw, int th_img, float dx, float dy) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    size_t idx = (size_t)y * tw + x;
    float shifted_a = rf_sample_plane(d_eff_a, tw, th_img, float(x) - dx, float(y) - dy);
    d_raw_rim[idx] = rf_clamp01(d_eff_a[idx] * (1.0f - shifted_a));
}

__global__ void rf_compose_write(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                                 const float* __restrict__ d_eff_a, const float* __restrict__ d_final,
                                 char* __restrict__ dst_bytes, int dst_rb, int dst_premul,
                                 int tw, int th_img, float op01,
                                 float rim_r, float rim_g, float rim_b, int blend_mode, int rim_only, int do_soft) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    size_t idx = (size_t)y * tw + x;
    float rim_mask = do_soft ? (rf_clamp01(d_final[idx]) * d_eff_a[idx]) : d_final[idx];
    float4 outp;
    if (rim_only) {
        float m = rf_clamp01(rim_mask * op01);
        outp = make_float4(rim_r * m, rim_g * m, rim_b * m, m);
    } else {
        int sx = rf_sample_coord(x, sw, tw);
        int sy = rf_sample_coord(y, sh, th_img);
        float4 base = rf_base_pixel(rf_read_premul(rf_read_raw(src_bytes, src_rb, sx, sy), src_unpremul));
        outp = rf_blend(base, rim_r, rim_g, rim_b, rim_mask, op01, blend_mode);
    }
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_rb) + x;
    *dp = rf_write_convert(outp, dst_premul);
}

} // extern "C"
)CUDA";

enum CudaKernelIdx { K_PASS = 0, K_DIRECT, K_EXTRACT_EFF, K_EXTRACT_RAW, K_COMPOSE, K_COUNT };

// Host-side normalization identical to render_rim_fill.
struct NormParams {
    float distance = 0.0f;
    float opacity = 0.0f;
    float op01 = 0.0f;
    float softness = 0.0f;
    float dx = 0.0f, dy = 0.0f;
    float rim_r = 0.0f, rim_g = 0.0f, rim_b = 0.0f;
    int blend_mode = 1; // BlendMode::Screen
    bool rim_only = false;
    bool treat_white = false;
};

NormParams normalize_params(const animecomp::RimFillParams& p) {
    auto finite_or = [](float v, float fb) { return std::isfinite(v) ? v : fb; };
    NormParams n;
    n.distance = finite_or(p.distance, 0.0f);
    n.opacity = finite_or(p.opacity, 0.0f);
    n.op01 = animecomp::clamp01(n.opacity);
    n.softness = finite_or(p.softness, 0.0f);
    float angle_deg = finite_or(p.angle_deg, 0.0f);
    const double rad = double(angle_deg) * 3.14159265358979323846 / 180.0;
    n.dx = float(std::cos(rad)) * n.distance;
    n.dy = float(std::sin(rad)) * n.distance;
    n.rim_r = animecomp::sanitize_nonneg(finite_or(p.rim_r, 0.0f));
    n.rim_g = animecomp::sanitize_nonneg(finite_or(p.rim_g, 0.0f));
    n.rim_b = animecomp::sanitize_nonneg(finite_or(p.rim_b, 0.0f));
    n.blend_mode = int(p.blend_mode);
    n.rim_only = p.rim_only;
    n.treat_white = p.treat_white_transparent;
    return n;
}

// Try the native CUDA path. False on any failure.
bool try_cuda_render(void* stream, OFX::Image* src, OFX::Image* dst,
                     int tw, int th_img, const NormParams& np) {
    namespace cu = animecomp::ofx::cuda;
    if (!cu::is_available()) return false;
    void* ctx = nullptr;
    int dev = -1;
    if (!cu::get_current_ctx_and_dev(ctx, dev)) return false;
    static const char* kNames[K_COUNT] = {"rf_passthrough_or_zero", "rf_direct_render", "rf_extract_eff_a",
                                          "rf_extract_raw_rim", "rf_compose_write"};
    cu::CompiledModule* mod = cu::get_or_compile(ctx, dev, kCudaKey, kCudaSource,
                                                 std::vector<const char*>(kNames, kNames + K_COUNT));
    if (!mod || !mod->ok) return false;
    cu::ScratchSlot* slot = cu::get_scratch_slot(ctx, stream, kCudaKey);
    if (!slot) return false;
    std::lock_guard<std::recursive_mutex> lock(slot->mutex);

    const char* src_bytes = static_cast<const char*>(src->getPixelData());
    char* dst_bytes = static_cast<char*>(dst->getPixelData());
    if (!src_bytes || !dst_bytes) return false;
    OfxRectI sb = src->getBounds();
    int sw = std::max(0, sb.x2 - sb.x1), sh = std::max(0, sb.y2 - sb.y1);
    if (sw <= 0 || sh <= 0) return false;
    int src_rb = src->getRowBytes(), dst_rb = dst->getRowBytes();
    if (src_rb == 0 || dst_rb == 0) return false;
    int src_unpremul = (src->getPreMultiplication() == OFX::eImageUnPreMultiplied) ? 1 : 0;
    int dst_premul = (dst->getPreMultiplication() != OFX::eImageUnPreMultiplied) ? 1 : 0;
    const unsigned gx = unsigned((tw + 15) / 16), gy = unsigned((th_img + 15) / 16);

    if (np.distance <= 0.0f || np.opacity <= 0.0f) {
        int ro = np.rim_only ? 1 : 0;
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul,
                     (void*)&dst_bytes, &dst_rb, &dst_premul, &tw, &th_img, &ro};
        return cu::launch(mod->funcs[K_PASS], gx, gy, 1, 16, 16, 1, stream, a);
    }

    if (np.softness <= 0.0f && !np.treat_white) {
        float dx = np.dx, dy = np.dy, op01 = np.op01;
        float rim_r = np.rim_r, rim_g = np.rim_g, rim_b = np.rim_b;
        int bm = np.blend_mode, ro = np.rim_only ? 1 : 0;
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul,
                     (void*)&dst_bytes, &dst_rb, &dst_premul, &tw, &th_img,
                     &dx, &dy, &op01, &rim_r, &rim_g, &rim_b, &bm, &ro};
        return cu::launch(mod->funcs[K_DIRECT], gx, gy, 1, 16, 16, 1, stream, a);
    }

    const size_t n = size_t(tw) * size_t(th_img);
    void* d_eff_a = cu::ensure_bytes(*slot, stream, 0, n * sizeof(float));
    void* d_raw_rim = cu::ensure_bytes(*slot, stream, 1, n * sizeof(float));
    void* d_soft_rim = cu::ensure_bytes(*slot, stream, 2, n * sizeof(float));
    void* d_tmp = cu::ensure_bytes(*slot, stream, 3, n * sizeof(float));
    if (!d_eff_a || !d_raw_rim || !d_soft_rim || !d_tmp) return false;
    (void)d_tmp;

    {
        int treat_white = np.treat_white ? 1 : 0;
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul,
                     &d_eff_a, &tw, &th_img, (void*)&treat_white};
        if (!cu::launch(mod->funcs[K_EXTRACT_EFF], gx, gy, 1, 16, 16, 1, stream, a)) return false;
    }
    {
        float dx = np.dx, dy = np.dy;
        void* a[] = {&d_eff_a, &d_raw_rim, &tw, &th_img, &dx, &dy};
        if (!cu::launch(mod->funcs[K_EXTRACT_RAW], gx, gy, 1, 16, 16, 1, stream, a)) return false;
    }

    void* d_final = d_raw_rim;
    const int do_soft = np.softness > 0.0f ? 1 : 0;
    if (do_soft) {
        if (!cu::gaussian_blur_1ch(ctx, dev, stream, d_raw_rim, d_soft_rim, tw, th_img, np.softness, *slot, 3, 4, 1.0f, 0)) return false;
        d_final = d_soft_rim;
    }

    {
        float op01 = np.op01, rim_r = np.rim_r, rim_g = np.rim_g, rim_b = np.rim_b;
        int bm = np.blend_mode, ro = np.rim_only ? 1 : 0;
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul,
                     &d_eff_a, &d_final, (void*)&dst_bytes, &dst_rb, &dst_premul,
                     &tw, &th_img, &op01, &rim_r, &rim_g, &rim_b, &bm, &ro, (void*)&do_soft};
        if (!cu::launch(mod->funcs[K_COMPOSE], gx, gy, 1, 16, 16, 1, stream, a)) return false;
    }
    return true;
}

// Read one float OFX image from a staged host buffer into a premul
// ImageRGBA at target size (proportional clamped sampling).
void staged_read(const char* host, int rb, int sw, int sh, bool premul_src,
                 animecomp::ImageRGBA& out, int tw, int th_img) {
    out.width = tw; out.height = th_img;
    out.alpha_mode = animecomp::AlphaMode::Premultiplied;
    out.data.resize(size_t(tw) * size_t(th_img) * 4u);
    for (int y = 0; y < th_img; ++y) {
        int sy = sh == th_img ? y : std::clamp(int(int64_t(y) * sh / std::max(1, th_img)), 0, sh - 1);
        const float* srow = reinterpret_cast<const float*>(host + size_t(sy) * size_t(rb));
        for (int x = 0; x < tw; ++x) {
            int sx = sw == tw ? x : std::clamp(int(int64_t(x) * sw / std::max(1, tw)), 0, sw - 1);
            const float* p = srow + size_t(sx) * 4u;
            float pr, pg, pb, pa;
            if (premul_src) {
                pa = clamp01f(read_sample(p, 3));
                if (pa <= 0.0f) { pr = pg = pb = 0.0f; }
                else { pr = read_sample(p, 0); pg = read_sample(p, 1); pb = read_sample(p, 2); }
            } else {
                straight_to_premul(read_sample(p, 0), read_sample(p, 1), read_sample(p, 2), read_sample(p, 3), pr, pg, pb, pa);
            }
            size_t o = (size_t(y) * size_t(tw) + size_t(x)) * 4u;
            out.data[o] = pr; out.data[o + 1] = pg; out.data[o + 2] = pb; out.data[o + 3] = pa;
        }
    }
}

// Staged CPU fallback for GPU-resident images when CUDA fails.
bool cpu_fallback_from_device(void* stream, OFX::Image* src, OFX::Image* dst,
                              int tw, int th_img, const animecomp::RimFillParams& params) {
    namespace cu = animecomp::ofx::cuda;
    if (!cu::is_available()) return false;
    const char* src_dev = static_cast<const char*>(src->getPixelData());
    char* dst_dev = static_cast<char*>(dst->getPixelData());
    if (!src_dev || !dst_dev) return false;
    OfxRectI sb = src->getBounds();
    int sw = std::max(0, sb.x2 - sb.x1), sh = std::max(0, sb.y2 - sb.y1);
    int src_rb = src->getRowBytes(), dst_rb = dst->getRowBytes();
    if (sw <= 0 || sh <= 0 || src_rb <= 0 || dst_rb <= 0) return false;

    const size_t src_need = size_t(src_rb) * size_t(sh - 1) + size_t(sw) * 16u;
    std::vector<char> src_host(src_need);
    if (!cu::memcpy_dtoh_sync(src_host.data(), src_dev, src_need, stream)) return false;
    animecomp::ImageRGBA fg;
    bool src_premul = (src->getPreMultiplication() != OFX::eImageUnPreMultiplied);
    staged_read(src_host.data(), src_rb, sw, sh, src_premul, fg, tw, th_img);

    animecomp::ImageRGBA out;
    animecomp::render_rim_fill(fg, out, params);

    const size_t dst_need = size_t(dst_rb) * size_t(th_img - 1) + size_t(tw) * 16u;
    std::vector<char> dst_host(dst_need, 0);
    bool dst_premul = (dst->getPreMultiplication() != OFX::eImageUnPreMultiplied);
    for (int y = 0; y < th_img; ++y) {
        float* drow = reinterpret_cast<float*>(dst_host.data() + size_t(y) * size_t(dst_rb));
        for (int x = 0; x < tw; ++x) {
            size_t o = (size_t(y) * size_t(tw) + size_t(x)) * 4u;
            float r = out.data[o], g = out.data[o + 1], b = out.data[o + 2], a = out.data[o + 3];
            float orr, og, ob, oa;
            if (dst_premul) {
                oa = clamp01f(a);
                if (oa <= 0.0f) { orr = og = ob = 0.0f; }
                else { orr = std::min(sanitize(r), oa); og = std::min(sanitize(g), oa); ob = std::min(sanitize(b), oa); }
            } else {
                premul_to_straight(r, g, b, a, orr, og, ob, oa);
                orr = clamp01f(orr); og = clamp01f(og); ob = clamp01f(ob);
            }
            float* p = drow + size_t(x) * 4u;
            p[0] = orr; p[1] = og; p[2] = ob; p[3] = oa;
        }
    }
    return cu::memcpy_htod_sync(dst_dev, dst_host.data(), dst_need, stream);
}

class RimFillEffect : public OFX::ImageEffect {
public:
    explicit RimFillEffect(OfxImageEffectHandle handle) : OFX::ImageEffect(handle) {
        m_angle = fetchDoubleParam("angle");
        m_distance = fetchDoubleParam("distance");
        m_softness = fetchDoubleParam("softness");
        m_rimColor = fetchRGBParam("rimColor");
        m_opacity = fetchDoubleParam("opacity");
        m_blendMode = fetchChoiceParam("blendMode");
        m_rimOnly = fetchBooleanParam("rimOnly");
        m_treatWhite = fetchBooleanParam("treatWhiteTransparent");
    }

    void render(const OFX::RenderArguments& args) override {
        OFX::Clip* srcClip = fetchClip(kOfxImageEffectSimpleSourceClipName);
        OFX::Clip* dstClip = fetchClip(kOfxImageEffectOutputClipName);
        if (!srcClip || !dstClip) return;
        double time = args.time;

        OFX::Image* src = srcClip->fetchImage(time);
        OFX::Image* dst = dstClip->fetchImage(time);
        if (!src || !dst) { delete src; delete dst; return; }
        OfxRectI db = dst->getBounds();
        int tw = std::max(0, db.x2 - db.x1);
        int th_img = std::max(0, db.y2 - db.y1);
        if (tw <= 0 || th_img <= 0) { delete src; delete dst; return; }

        animecomp::RimFillParams params;
        double v = 0.0;
        if (m_angle) { m_angle->getValueAtTime(time, v); params.angle_deg = float(v); }
        if (m_distance) { m_distance->getValueAtTime(time, v); params.distance = float(v); }
        if (m_softness) { m_softness->getValueAtTime(time, v); params.softness = float(v); }
        if (m_opacity) { m_opacity->getValueAtTime(time, v); params.opacity = float(v); }
        if (m_rimColor) {
            double rr = 1.0, rg = 0.95, rb = 0.85;
            m_rimColor->getValueAtTime(time, rr, rg, rb);
            params.rim_r = float(rr); params.rim_g = float(rg); params.rim_b = float(rb);
        }
        int blend_idx = 0;
        if (m_blendMode) m_blendMode->getValueAtTime(time, blend_idx);
        // OFX choice order: Screen(0), Add(1), Normal(2) — mapped faithfully.
        if (blend_idx == 1) params.blend_mode = animecomp::BlendMode::Add;
        else if (blend_idx == 2) params.blend_mode = animecomp::BlendMode::Normal;
        else params.blend_mode = animecomp::BlendMode::Screen;
        bool ro = false;
        if (m_rimOnly) m_rimOnly->getValueAtTime(time, ro);
        params.rim_only = ro;
        bool twt = false;
        if (m_treatWhite) m_treatWhite->getValueAtTime(time, twt);
        params.treat_white_transparent = twt;

        const bool float_rgba = (src->getPixelDepth() == OFX::eBitDepthFloat &&
                                 dst->getPixelDepth() == OFX::eBitDepthFloat &&
                                 src->getPixelComponentCount() == 4 &&
                                 dst->getPixelComponentCount() == 4);
        if (args.isEnabledCudaRender && float_rgba) {
            NormParams np = normalize_params(params);
            if (!try_cuda_render(args.pCudaStream, src, dst, tw, th_img, np)) {
                (void)cpu_fallback_from_device(args.pCudaStream, src, dst, tw, th_img, params);
            }
            delete src; delete dst;
            return;
        }

        // CPU path with reusable per-thread workspaces.
        thread_local animecomp::ImageRGBA fg;
        thread_local animecomp::ImageRGBA out;
        read_image_as_premul_into(src, fg, tw, th_img);
        animecomp::render_rim_fill(fg, out, params);
        write_image_ofx_fast(dst, out, tw, th_img);
        delete src; delete dst;
    }

private:
    OFX::DoubleParam* m_angle = nullptr;
    OFX::DoubleParam* m_distance = nullptr;
    OFX::DoubleParam* m_softness = nullptr;
    OFX::RGBParam* m_rimColor = nullptr;
    OFX::DoubleParam* m_opacity = nullptr;
    OFX::ChoiceParam* m_blendMode = nullptr;
    OFX::BooleanParam* m_rimOnly = nullptr;
    OFX::BooleanParam* m_treatWhite = nullptr;
};

class RimFillFactory : public OFX::PluginFactoryHelper<RimFillFactory> {
public:
    RimFillFactory() : OFX::PluginFactoryHelper<RimFillFactory>(kPluginId, 1, 0) {}
    void describe(OFX::ImageEffectDescriptor& desc) override {
        desc.setLabel(kPluginLabel);
        desc.setPluginGrouping(kPluginGroup);
        desc.setPluginDescription("AC RimFill: directional backlight rim on foreground edges.");
        desc.addSupportedContext(OFX::eContextGeneral);
        desc.addSupportedContext(OFX::eContextFilter);
        desc.addSupportedBitDepth(OFX::eBitDepthFloat);
        desc.addSupportedBitDepth(OFX::eBitDepthUByte);
        desc.addSupportedBitDepth(OFX::eBitDepthUShort);
        desc.setSupportsTiles(false);
        desc.setSupportsMultiResolution(true);
        desc.setRenderThreadSafety(OFX::eRenderFullySafe);
        desc.setSupportsMultipleClipDepths(true);
        desc.setSupportsMultipleClipPARs(false);
        if (animecomp::ofx::cuda::is_available()) {
            desc.getPropertySet().propSetString(kOfxImageEffectPropCudaRenderSupported, "true");
            desc.getPropertySet().propSetString(kOfxImageEffectPropCudaStreamSupported, "true");
        }
    }
    void describeInContext(OFX::ImageEffectDescriptor& desc, OFX::ContextEnum) override {
        OFX::ClipDescriptor* srcClip = desc.defineClip(kOfxImageEffectSimpleSourceClipName);
        srcClip->addSupportedComponent(OFX::ePixelComponentRGBA);
        srcClip->setTemporalClipAccess(false);
        srcClip->setOptional(false);

        OFX::ClipDescriptor* dstClip = desc.defineClip(kOfxImageEffectOutputClipName);
        dstClip->addSupportedComponent(OFX::ePixelComponentRGBA);
        dstClip->setOptional(false);

        auto defineDouble = [&](const char* name, const char* label, double def, double lo, double hi) {
            OFX::DoubleParamDescriptor* p = desc.defineDoubleParam(name);
            p->setLabel(label);
            p->setScriptName(name);
            p->setDefault(def);
            p->setRange(lo, hi);
            p->setDisplayRange(lo, hi);
            p->setDoubleType(OFX::eDoubleTypeScale);
            p->setEnabled(true);
        };
        defineDouble("angle", "Angle (deg)", 45.0, -360.0, 360.0);
        defineDouble("distance", "Distance (px)", 6.0, 0.0, 200.0);
        defineDouble("softness", "Softness", 1.5, 0.0, 100.0);
        defineDouble("opacity", "Opacity", 1.0, 0.0, 1.0);

        OFX::RGBParamDescriptor* rim = desc.defineRGBParam("rimColor");
        rim->setLabel("Rim Color");
        rim->setScriptName("rimColor");
        rim->setDefault(1.0, 0.95, 0.85);
        rim->setRange(0.0, 0.0, 0.0, 1.0, 1.0, 1.0);
        rim->setEnabled(true);

        OFX::ChoiceParamDescriptor* blend = desc.defineChoiceParam("blendMode");
        blend->setLabel("Blend Mode");
        blend->setScriptName("blendMode");
        blend->appendOption("Screen");
        blend->appendOption("Add");
        blend->appendOption("Normal");
        blend->setDefault(0);
        blend->setEnabled(true);

        OFX::BooleanParamDescriptor* ro = desc.defineBooleanParam("rimOnly");
        ro->setLabel("Rim Only");
        ro->setScriptName("rimOnly");
        ro->setDefault(false);
        ro->setEnabled(true);

        OFX::BooleanParamDescriptor* twt = desc.defineBooleanParam("treatWhiteTransparent");
        twt->setLabel("Treat White as Transparent");
        twt->setScriptName("treatWhiteTransparent");
        twt->setDefault(false);
        twt->setEnabled(true);
    }
    OFX::ImageEffect* createInstance(OfxImageEffectHandle handle, OFX::ContextEnum) override {
        return new RimFillEffect(handle);
    }
};

} // namespace

OFX::PluginFactory* OFX_plugin_factory = new RimFillFactory();

namespace OFX {
namespace Plugin {
void getPluginIDs(OFX::PluginFactoryArray& ids) { ids.push_back(OFX_plugin_factory); }
} // namespace Plugin
} // namespace OFX
