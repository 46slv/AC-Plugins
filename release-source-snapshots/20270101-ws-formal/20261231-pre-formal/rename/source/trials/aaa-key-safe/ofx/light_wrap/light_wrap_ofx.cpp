// AC Light Wrap - OFX 1.4 plugin (P0-2). See docs/contracts/light-wrap.md.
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
#include "animecomp/light_wrap.h"

using namespace animecomp::ofx;

namespace {

const char* kPluginId = "com.46slv.ac.lightwrap";
const char* kPluginLabel = "AC Light Wrap";
const char* kPluginGroup = "AC";
const char* kBGClipName = "BG";
const char* kCudaKey = "lightwrap_v1";

// Device kernels mirror render_light_wrap (core/src/light_wrap.cpp) after
// the OFX premul read: sanitize src -> premul fg_a/base, BG highlight
// extraction on straight BG, exact blend_over_premul compose, and
// write_image_ofx_fast float output conversion.
const char* kCudaSource = R"CUDA(
extern "C" {

__device__ __forceinline__ float lw_finite(float v) { return isfinite(v) ? v : 0.0f; }
__device__ __forceinline__ float lw_clamp01(float v) {
    v = lw_finite(v);
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}
__device__ __forceinline__ float lw_max0fin(float v) { v = lw_finite(v); return v > 0.0f ? v : 0.0f; }
__device__ __forceinline__ float lw_sanitize_nonneg(float v) {
    if (!isfinite(v)) return 0.0f;
    return v < 0.0f ? 0.0f : v;
}

// OFX read (premul float) -> premul ImageRGBA pixel: premul images keep
// finite RGB (alpha<=0 zeroes), unpremul images straight_to_premul.
__device__ __forceinline__ float4 lw_read_premul(float4 s, int src_unpremul) {
    float pa = lw_clamp01(s.w);
    if (pa <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (src_unpremul) {
        return make_float4(lw_finite(s.x) * pa, lw_finite(s.y) * pa, lw_finite(s.z) * pa, pa);
    }
    return make_float4(lw_finite(s.x), lw_finite(s.y), lw_finite(s.z), pa);
}

// Core sanitized premul base pixel from the OFX-read premul pixel.
__device__ __forceinline__ float4 lw_base_pixel(float4 pm_read) {
    float a = lw_clamp01(pm_read.w);
    if (a <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return make_float4(lw_max0fin(pm_read.x), lw_max0fin(pm_read.y), lw_max0fin(pm_read.z), a);
}

// to_straight (premul) over the OFX-read premul pixel.
__device__ __forceinline__ float4 lw_to_straight_premul(float4 pm) {
    float a = lw_clamp01(pm.w);
    if (a <= 1e-7f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float inv = 1.0f / a;
    return make_float4(lw_finite(pm.x) * inv, lw_finite(pm.y) * inv, lw_finite(pm.z) * inv, a);
}

// write_image_ofx float conversion (premul -> stored pixel).
__device__ __forceinline__ float4 lw_write_convert(float4 p, int dst_premul) {
    float oa = lw_clamp01(p.w);
    float orr, og, ob;
    if (dst_premul) {
        if (oa <= 0.0f) { orr = og = ob = 0.0f; }
        else {
            orr = fminf(lw_finite(p.x), oa);
            og = fminf(lw_finite(p.y), oa);
            ob = fminf(lw_finite(p.z), oa);
        }
    } else {
        if (oa <= 1e-7f) { orr = og = ob = 0.0f; oa = 0.0f; }
        else {
            float inv = 1.0f / oa;
            orr = lw_clamp01(lw_finite(p.x) * inv);
            og = lw_clamp01(lw_finite(p.y) * inv);
            ob = lw_clamp01(lw_finite(p.z) * inv);
        }
    }
    return make_float4(orr, og, ob, oa);
}

__device__ __forceinline__ int lw_sample_coord(int i, int src_n, int dst_n) {
    int s = (src_n == dst_n) ? i : int((long long)i * src_n / (dst_n > 0 ? dst_n : 1));
    return s < 0 ? 0 : (s >= src_n ? src_n - 1 : s);
}

__device__ __forceinline__ float4 lw_load_raw(const char* bytes, int rb, int x, int y) {
    return *(reinterpret_cast<const float4*>(bytes + (long long)y * rb) + x);
}

// Fast path (wrap_width<=0 || intensity<=0): sanitized premul copy, or
// all-zero when wrap_only.
__global__ void lw_passthrough(const char* __restrict__ src_bytes, int src_rb, int sw, int sh,
                               char* __restrict__ dst_bytes, int dst_rb,
                               int tw, int th, int src_unpremul, int dst_premul, int wrap_only) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th) return;
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_rb) + x;
    if (wrap_only) { *dp = make_float4(0.0f, 0.0f, 0.0f, 0.0f); return; }
    int sx = lw_sample_coord(x, sw, tw);
    int sy = lw_sample_coord(y, sh, th);
    float4 pm = lw_base_pixel(lw_read_premul(lw_load_raw(src_bytes, src_rb, sx, sy), src_unpremul));
    *dp = lw_write_convert(pm, dst_premul);
}

// Step 1: BG highlight -> d_hl float4 (alpha 0), inv-alpha -> d_inva.
__global__ void lw_extract(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                           const char* __restrict__ bg_bytes, int bg_rb, int bw, int bh, int bg_unpremul, int has_bg,
                           float4* __restrict__ d_hl, float* __restrict__ d_inva,
                           int tw, int th, float thresh, float denom) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th) return;
    size_t idx = (size_t)y * tw + x;
    int sx = lw_sample_coord(x, sw, tw);
    int sy = lw_sample_coord(y, sh, th);
    float4 sraw = lw_load_raw(src_bytes, src_rb, sx, sy);
    float fg_a = lw_clamp01(sraw.w);
    d_inva[idx] = 1.0f - fg_a;
    float4 hl = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (has_bg) {
        int bx = lw_sample_coord(x, bw, tw);
        int by = lw_sample_coord(y, bh, th);
        float4 bpred = lw_read_premul(lw_load_raw(bg_bytes, bg_rb, bx, by), bg_unpremul);
        float4 straight = lw_to_straight_premul(bpred);
        float luma = 0.2126f * straight.x + 0.7152f * straight.y + 0.0722f * straight.z;
        float hl_w = lw_clamp01((luma - thresh) / denom);
        float a_scale = lw_clamp01(bpred.w);
        hl = make_float4(lw_sanitize_nonneg(straight.x) * hl_w * a_scale,
                         lw_sanitize_nonneg(straight.y) * hl_w * a_scale,
                         lw_sanitize_nonneg(straight.z) * hl_w * a_scale,
                         0.0f);
    }
    d_hl[idx] = hl;
}

// blend_over_premul (preserve alpha, opacity 1) for one pixel.
__device__ __forceinline__ float4 lw_blend(float4 base, float fx_r, float fx_g, float fx_b,
                                           float fx_mask, int mode) {
    float a_base = lw_clamp01(base.w);
    float sr = 0.0f, sg = 0.0f, sb = 0.0f;
    if (a_base > 1e-7f) {
        float inv = 1.0f / a_base;
        sr = lw_finite(base.x) * inv; sg = lw_finite(base.y) * inv; sb = lw_finite(base.z) * inv;
    }
    float fr = lw_max0fin(fx_r), fg = lw_max0fin(fx_g), fb = lw_max0fin(fx_b);
    float t = lw_clamp01(fx_mask);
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
    return make_float4(lw_max0fin(mr) * out_a, lw_max0fin(mg) * out_a, lw_max0fin(mb) * out_a, out_a);
}

// Step 4: compose + write dst.
__global__ void lw_compose(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                           const float4* __restrict__ diffused, const float* __restrict__ blurred_inv,
                           char* __restrict__ dst_bytes, int dst_rb, int dst_premul,
                           int tw, int th, float tint_r, float tint_g, float tint_b,
                           float intensity, int blend_mode, int wrap_only) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th) return;
    size_t idx = (size_t)y * tw + x;
    int sx = lw_sample_coord(x, sw, tw);
    int sy = lw_sample_coord(y, sh, th);
    float4 sraw = lw_load_raw(src_bytes, src_rb, sx, sy);
    float fg_a = lw_clamp01(sraw.w);
    float inner = lw_clamp01(blurred_inv[idx]) * fg_a;
    float4 d = diffused[idx];
    float wr = lw_sanitize_nonneg(d.x * tint_r * intensity);
    float wg = lw_sanitize_nonneg(d.y * tint_g * intensity);
    float wb = lw_sanitize_nonneg(d.z * tint_b * intensity);
    float4 outp;
    if (wrap_only) {
        outp = (inner <= 0.0f) ? make_float4(0.0f, 0.0f, 0.0f, 0.0f)
                               : make_float4(wr * inner, wg * inner, wb * inner, inner);
    } else {
        float4 base = lw_base_pixel(lw_read_premul(sraw, src_unpremul));
        outp = lw_blend(base, wr, wg, wb, inner, blend_mode);
    }
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_rb) + x;
    *dp = lw_write_convert(outp, dst_premul);
}

} // extern "C"
)CUDA";

enum CudaKernelIdx { K_PASSTHROUGH = 0, K_EXTRACT, K_COMPOSE, K_COUNT };

// Host-side normalization identical to render_light_wrap.
struct NormParams {
    float wrap_width = 0.0f;
    float intensity = 0.0f;
    float thresh = 0.0f;
    float denom = 1.0f;
    float bg_blur = 0.0f;
    float tint_r = 0.0f, tint_g = 0.0f, tint_b = 0.0f;
    int blend_mode = 1; // BlendMode::Screen
    bool wrap_only = false;
};

NormParams normalize_params(const animecomp::LightWrapParams& p) {
    NormParams n;
    n.wrap_width = std::isfinite(p.wrap_width) ? p.wrap_width : 0.0f;
    n.intensity = std::max(0.0f, std::isfinite(p.intensity) ? p.intensity : 0.0f);
    n.thresh = animecomp::clamp01(std::isfinite(p.luma_threshold) ? p.luma_threshold : 0.0f);
    n.denom = std::max(1e-4f, 1.0f - n.thresh);
    n.bg_blur = std::isfinite(p.bg_blur) ? p.bg_blur : 0.0f;
    n.tint_r = animecomp::sanitize_nonneg(std::isfinite(p.tint_r) ? p.tint_r : 0.0f);
    n.tint_g = animecomp::sanitize_nonneg(std::isfinite(p.tint_g) ? p.tint_g : 0.0f);
    n.tint_b = animecomp::sanitize_nonneg(std::isfinite(p.tint_b) ? p.tint_b : 0.0f);
    n.blend_mode = int(p.blend_mode);
    n.wrap_only = p.wrap_only;
    return n;
}

// Try the native CUDA path. Returns false on any failure; the caller then
// stages through host memory (device pointers are never read on CPU).
bool try_cuda_render(void* stream, OFX::Image* src, OFX::Image* bgimg, OFX::Image* dst,
                     int tw, int th, const NormParams& np) {
    namespace cu = animecomp::ofx::cuda;
    if (!cu::is_available()) return false;
    void* ctx = nullptr;
    int dev = -1;
    if (!cu::get_current_ctx_and_dev(ctx, dev)) return false;
    static const char* kNames[K_COUNT] = {"lw_passthrough", "lw_extract", "lw_compose"};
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
    int src_rb = src->getRowBytes();
    int dst_rb = dst->getRowBytes();
    if (src_rb == 0 || dst_rb == 0) return false;
    int src_unpremul = (src->getPreMultiplication() == OFX::eImageUnPreMultiplied) ? 1 : 0;
    int dst_premul = (dst->getPreMultiplication() != OFX::eImageUnPreMultiplied) ? 1 : 0;
    const unsigned gx = unsigned((tw + 15) / 16), gy = unsigned((th + 15) / 16);

    if (np.wrap_width <= 0.0f || np.intensity <= 0.0f) {
        int wo = np.wrap_only ? 1 : 0;
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, (void*)&dst_bytes, &dst_rb,
                     &tw, &th, &src_unpremul, &dst_premul, &wo};
        return cu::launch(mod->funcs[K_PASSTHROUGH], gx, gy, 1, 16, 16, 1, stream, a);
    }

    const size_t npix = size_t(tw) * size_t(th);
    void* d_hl = cu::ensure_bytes(*slot, stream, 0, npix * 4u * sizeof(float));
    void* d_diffused = cu::ensure_bytes(*slot, stream, 1, npix * 4u * sizeof(float));
    void* d_inva = cu::ensure_bytes(*slot, stream, 2, npix * sizeof(float));
    void* d_blur_inva = cu::ensure_bytes(*slot, stream, 3, npix * sizeof(float));
    void* d_tmp = cu::ensure_bytes(*slot, stream, 4, npix * 4u * sizeof(float));
    if (!d_hl || !d_diffused || !d_inva || !d_blur_inva || !d_tmp) return false;

    const char* bg_bytes = nullptr;
    int bg_rb = 0, bw = 0, bh = 0, bg_unpremul = 0, has_bg = 0;
    if (bgimg) {
        bg_bytes = static_cast<const char*>(bgimg->getPixelData());
        if (!bg_bytes) return false;
        OfxRectI bb = bgimg->getBounds();
        bw = std::max(0, bb.x2 - bb.x1); bh = std::max(0, bb.y2 - bb.y1);
        bg_rb = bgimg->getRowBytes();
        if (bw <= 0 || bh <= 0 || bg_rb == 0) return false;
        bg_unpremul = (bgimg->getPreMultiplication() == OFX::eImageUnPreMultiplied) ? 1 : 0;
        has_bg = 1;
    }

    {
        float thresh = np.thresh, denom = np.denom;
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul,
                     (void*)&bg_bytes, &bg_rb, &bw, &bh, &bg_unpremul, &has_bg,
                     &d_hl, &d_inva, &tw, &th, &thresh, &denom};
        if (!cu::launch(mod->funcs[K_EXTRACT], gx, gy, 1, 16, 16, 1, stream, a)) return false;
    }

    void* diffused_ptr = d_hl;
    if (np.bg_blur > 0.0f && has_bg) {
        if (!cu::gaussian_blur_rgba(ctx, dev, stream, d_hl, d_diffused, tw, th,
                                    np.bg_blur, *slot, 4, 5, 0.5f, 0)) return false;
        if (!cu::gaussian_blur_rgba(ctx, dev, stream, d_hl, d_diffused, tw, th,
                                    2.0f * np.bg_blur, *slot, 4, 5, 0.3f, 1)) return false;
        if (!cu::gaussian_blur_rgba(ctx, dev, stream, d_hl, d_diffused, tw, th,
                                    4.0f * np.bg_blur, *slot, 4, 5, 0.2f, 1)) return false;
        diffused_ptr = d_diffused;
    }

    {
        float sigma = std::max(0.5f, np.wrap_width * 0.5f);
        if (!cu::gaussian_blur_1ch(ctx, dev, stream, d_inva, d_blur_inva, tw, th,
                                   sigma, *slot, 4, 5, 1.0f, 0)) return false;
    }

    {
        void* diffused_arg = diffused_ptr;
        float tr = np.tint_r, tg = np.tint_g, tb = np.tint_b, inten = np.intensity;
        int bm = np.blend_mode, wo = np.wrap_only ? 1 : 0;
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul,
                     &diffused_arg, &d_blur_inva, (void*)&dst_bytes, &dst_rb, &dst_premul,
                     &tw, &th, &tr, &tg, &tb, &inten, &bm, &wo};
        if (!cu::launch(mod->funcs[K_COMPOSE], gx, gy, 1, 16, 16, 1, stream, a)) return false;
    }
    return true;
}

// Read one float OFX image from a staged host buffer into a premul
// ImageRGBA at target size (proportional clamped sampling, matching
// read_image_as_premul_into for float RGBA).
void staged_read(const char* host, int rb, int sw, int sh, bool premul_src,
                 animecomp::ImageRGBA& out, int tw, int th) {
    out.width = tw; out.height = th;
    out.alpha_mode = animecomp::AlphaMode::Premultiplied;
    out.data.resize(size_t(tw) * size_t(th) * 4u);
    for (int y = 0; y < th; ++y) {
        int sy = sh == th ? y : std::clamp(int(int64_t(y) * sh / std::max(1, th)), 0, sh - 1);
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

// CPU fallback when images live on the GPU but CUDA rendering failed (or
// a clip is not float RGBA): stage src/bg to host, run the CPU core,
// stage dst back. Device pointers are never dereferenced on the CPU.
bool cpu_fallback_from_device(void* stream, OFX::Image* src, OFX::Image* bgimg, OFX::Image* dst,
                              int tw, int th, const animecomp::LightWrapParams& params) {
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

    animecomp::ImageRGBA fg, bg;
    bool src_premul = (src->getPreMultiplication() != OFX::eImageUnPreMultiplied);
    staged_read(src_host.data(), src_rb, sw, sh, src_premul, fg, tw, th);

    if (bgimg) {
        const char* bg_dev = static_cast<const char*>(bgimg->getPixelData());
        OfxRectI bb = bgimg->getBounds();
        int bw = std::max(0, bb.x2 - bb.x1), bh = std::max(0, bb.y2 - bb.y1);
        int bg_rb = bgimg->getRowBytes();
        if (!bg_dev || bw <= 0 || bh <= 0 || bg_rb <= 0) return false;
        const size_t bg_need = size_t(bg_rb) * size_t(bh - 1) + size_t(bw) * 16u;
        std::vector<char> bg_host(bg_need);
        if (!cu::memcpy_dtoh_sync(bg_host.data(), bg_dev, bg_need, stream)) return false;
        bool bg_premul = (bgimg->getPreMultiplication() != OFX::eImageUnPreMultiplied);
        staged_read(bg_host.data(), bg_rb, bw, bh, bg_premul, bg, tw, th);
    }

    animecomp::ImageRGBA out;
    animecomp::render_light_wrap(fg, bg, out, params);

    const size_t dst_need = size_t(dst_rb) * size_t(th - 1) + size_t(tw) * 16u;
    std::vector<char> dst_host(dst_need, 0);
    bool dst_premul = (dst->getPreMultiplication() != OFX::eImageUnPreMultiplied);
    for (int y = 0; y < th; ++y) {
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

class LightWrapEffect : public OFX::ImageEffect {
public:
    explicit LightWrapEffect(OfxImageEffectHandle handle) : OFX::ImageEffect(handle) {
        m_wrapWidth = fetchDoubleParam("wrapWidth");
        m_intensity = fetchDoubleParam("intensity");
        m_lumaThreshold = fetchDoubleParam("lumaThreshold");
        m_bgBlur = fetchDoubleParam("bgBlur");
        m_tintColor = fetchRGBParam("tintColor");
        m_blendMode = fetchChoiceParam("blendMode");
        m_wrapOnly = fetchBooleanParam("wrapOnly");
    }

    void render(const OFX::RenderArguments& args) override {
        OFX::Clip* srcClip = fetchClip(kOfxImageEffectSimpleSourceClipName);
        OFX::Clip* bgClip = fetchClip(kBGClipName);
        OFX::Clip* dstClip = fetchClip(kOfxImageEffectOutputClipName);
        if (!srcClip || !dstClip) return;
        double time = args.time;

        OFX::Image* src = srcClip->fetchImage(time);
        OFX::Image* dst = dstClip->fetchImage(time);
        if (!src || !dst) { delete src; delete dst; return; }

        OfxRectI db = dst->getBounds();
        int tw = std::max(0, db.x2 - db.x1);
        int th = std::max(0, db.y2 - db.y1);
        if (tw <= 0 || th <= 0) { delete src; delete dst; return; }

        animecomp::LightWrapParams params;
        double v = 0.0;
        if (m_wrapWidth) { m_wrapWidth->getValueAtTime(time, v); params.wrap_width = float(v); }
        if (m_intensity) { m_intensity->getValueAtTime(time, v); params.intensity = float(v); }
        if (m_lumaThreshold) { m_lumaThreshold->getValueAtTime(time, v); params.luma_threshold = float(v); }
        if (m_bgBlur) { m_bgBlur->getValueAtTime(time, v); params.bg_blur = float(v); }
        if (m_tintColor) {
            double tr = 1, tg = 1, tb = 1;
            m_tintColor->getValueAtTime(time, tr, tg, tb);
            params.tint_r = float(tr); params.tint_g = float(tg); params.tint_b = float(tb);
        }
        int blend_idx = 0;
        if (m_blendMode) m_blendMode->getValueAtTime(time, blend_idx);
        // OFX choice order: Screen(0), Add(1), Normal(2).
        if (blend_idx == 1) params.blend_mode = animecomp::BlendMode::Add;
        else if (blend_idx == 2) params.blend_mode = animecomp::BlendMode::Normal;
        else params.blend_mode = animecomp::BlendMode::Screen;
        bool wo = false;
        if (m_wrapOnly) m_wrapOnly->getValueAtTime(time, wo);
        params.wrap_only = wo;

        // Optional BG clip: fetch just like the CPU path, freed on all exits.
        OFX::Image* bgimg = nullptr;
        if (bgClip) {
            try { bgimg = bgClip->fetchImage(time); } catch (...) { bgimg = nullptr; }
        }

        const bool float_rgba = (src->getPixelDepth() == OFX::eBitDepthFloat &&
                                 dst->getPixelDepth() == OFX::eBitDepthFloat &&
                                 src->getPixelComponentCount() == 4 &&
                                 dst->getPixelComponentCount() == 4);
        const bool bg_float_rgba = !bgimg ||
            (bgimg->getPixelDepth() == OFX::eBitDepthFloat && bgimg->getPixelComponentCount() == 4);
        if (args.isEnabledCudaRender && float_rgba && bg_float_rgba) {
            NormParams np = normalize_params(params);
            if (!try_cuda_render(args.pCudaStream, src, bgimg, dst, tw, th, np)) {
                (void)cpu_fallback_from_device(args.pCudaStream, src, bgimg, dst, tw, th, params);
            }
            delete bgimg;
            delete src; delete dst;
            return;
        }

        // CPU path with reusable per-thread workspaces.
        thread_local animecomp::ImageRGBA fg;
        thread_local animecomp::ImageRGBA bg;
        thread_local animecomp::ImageRGBA out;
        read_image_as_premul_into(src, fg, tw, th);
        bg.width = 0; bg.height = 0; bg.data.clear();
        if (bgimg) {
            read_image_as_premul_into(bgimg, bg, tw, th);
        }
        animecomp::render_light_wrap(fg, bg, out, params);
        write_image_ofx_fast(dst, out, tw, th);
        delete bgimg;
        delete src; delete dst;
    }

private:
    OFX::DoubleParam* m_wrapWidth = nullptr;
    OFX::DoubleParam* m_intensity = nullptr;
    OFX::DoubleParam* m_lumaThreshold = nullptr;
    OFX::DoubleParam* m_bgBlur = nullptr;
    OFX::RGBParam* m_tintColor = nullptr;
    OFX::ChoiceParam* m_blendMode = nullptr;
    OFX::BooleanParam* m_wrapOnly = nullptr;
};

class LightWrapFactory : public OFX::PluginFactoryHelper<LightWrapFactory> {
public:
    LightWrapFactory() : OFX::PluginFactoryHelper<LightWrapFactory>(kPluginId, 1, 0) {}
    void describe(OFX::ImageEffectDescriptor& desc) override {
        desc.setLabel(kPluginLabel);
        desc.setPluginGrouping(kPluginGroup);
        desc.setPluginDescription("AC Light Wrap: wraps bright background light inside foreground edges.");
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

        OFX::ClipDescriptor* bgClip = desc.defineClip(kBGClipName);
        bgClip->addSupportedComponent(OFX::ePixelComponentRGBA);
        bgClip->setTemporalClipAccess(false);
        bgClip->setOptional(true);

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
        defineDouble("wrapWidth", "Wrap Width (px)", 12.0, 0.0, 200.0);
        defineDouble("intensity", "Intensity", 0.75, 0.0, 5.0);
        defineDouble("lumaThreshold", "Luma Threshold", 0.2, 0.0, 1.0);
        defineDouble("bgBlur", "BG Blur (px)", 6.0, 0.0, 100.0);

        OFX::RGBParamDescriptor* tint = desc.defineRGBParam("tintColor");
        tint->setLabel("Tint Color");
        tint->setScriptName("tintColor");
        tint->setDefault(1.0, 1.0, 1.0);
        tint->setRange(0.0, 0.0, 0.0, 1.0, 1.0, 1.0);
        tint->setEnabled(true);

        OFX::ChoiceParamDescriptor* blend = desc.defineChoiceParam("blendMode");
        blend->setLabel("Blend Mode");
        blend->setScriptName("blendMode");
        blend->appendOption("Screen");
        blend->appendOption("Add");
        blend->appendOption("Normal");
        blend->setDefault(0);
        blend->setEnabled(true);

        OFX::BooleanParamDescriptor* wo = desc.defineBooleanParam("wrapOnly");
        wo->setLabel("Wrap Only");
        wo->setScriptName("wrapOnly");
        wo->setDefault(false);
        wo->setEnabled(true);
    }
    OFX::ImageEffect* createInstance(OfxImageEffectHandle handle, OFX::ContextEnum) override {
        return new LightWrapEffect(handle);
    }
};

} // namespace

OFX::PluginFactory* OFX_plugin_factory = new LightWrapFactory();

namespace OFX {
namespace Plugin {
void getPluginIDs(OFX::PluginFactoryArray& ids) { ids.push_back(OFX_plugin_factory); }
} // namespace Plugin
} // namespace OFX
