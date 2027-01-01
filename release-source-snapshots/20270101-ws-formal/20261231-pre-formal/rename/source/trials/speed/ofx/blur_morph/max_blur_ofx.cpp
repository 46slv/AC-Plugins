// AC MaxBlur - OFX 1.4 plugin (P1-10). See docs/contracts/p1-blur-morph.md.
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
#include "animecomp/blur_morph.h"

using namespace animecomp::ofx;

namespace {

const char* kPluginId = "com.46slv.ac.maxblur";
const char* kPluginLabel = "AC MaxBlur";
const char* kPluginGroup = "AC";
const char* kCudaKey = "maxblur_v1";

// Kernels mirror render_max_blur after the OFX premul read: sanitized
// premul working buffers, separable sliding extremes over clipped
// windows (exact extrema), shared-library softness blur, channel-mode
// reconstruction, exact write clamping.
const char* kCudaSource = R"CUDA(
extern "C" {

__device__ __forceinline__ float mb_finite(float v) { return isfinite(v) ? v : 0.0f; }
__device__ __forceinline__ float mb_clamp01(float v) {
    v = mb_finite(v);
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}
__device__ __forceinline__ float mb_max0fin(float v) { v = mb_finite(v); return v > 0.0f ? v : 0.0f; }

__device__ __forceinline__ int mb_sample_coord(int i, int src_n, int dst_n) {
    int s = (src_n == dst_n) ? i : int((long long)i * src_n / (dst_n > 0 ? dst_n : 1));
    return s < 0 ? 0 : (s >= src_n ? src_n - 1 : s);
}

__device__ __forceinline__ float4 mb_read_raw(const char* bytes, int rb, int x, int y) {
    return *(reinterpret_cast<const float4*>(bytes + (long long)y * rb) + x);
}

// OFX premul read pixel (may carry negative RGB; sanitized by the core step).
__device__ __forceinline__ float4 mb_read_premul(float4 s, int unpremul) {
    float pa = mb_clamp01(s.w);
    if (pa <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (unpremul) {
        return make_float4(mb_finite(s.x) * pa, mb_finite(s.y) * pa, mb_finite(s.z) * pa, pa);
    }
    return make_float4(mb_finite(s.x), mb_finite(s.y), mb_finite(s.z), pa);
}

// Core sanitized premul pixel.
__device__ __forceinline__ float4 mb_sanitize(float4 pm_read) {
    float a = mb_clamp01(pm_read.w);
    if (a <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return make_float4(mb_max0fin(pm_read.x), mb_max0fin(pm_read.y), mb_max0fin(pm_read.z), a);
}

// write_image_ofx float conversion (premul -> stored pixel).
__device__ __forceinline__ float4 mb_write_convert(float4 p, int dst_premul) {
    float oa = mb_clamp01(p.w);
    float orr, og, ob;
    if (dst_premul) {
        if (oa <= 0.0f) { orr = og = ob = 0.0f; }
        else {
            orr = fminf(mb_finite(p.x), oa);
            og = fminf(mb_finite(p.y), oa);
            ob = fminf(mb_finite(p.z), oa);
        }
    } else {
        if (oa <= 1e-7f) { orr = og = ob = 0.0f; oa = 0.0f; }
        else {
            float inv = 1.0f / oa;
            orr = mb_clamp01(mb_finite(p.x) * inv);
            og = mb_clamp01(mb_finite(p.y) * inv);
            ob = mb_clamp01(mb_finite(p.z) * inv);
        }
    }
    return make_float4(orr, og, ob, oa);
}

__global__ void mb_passthrough(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                               char* __restrict__ dst_bytes, int dst_rb, int dst_premul,
                               int tw, int th_img) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    int sx = mb_sample_coord(x, sw, tw);
    int sy = mb_sample_coord(y, sh, th_img);
    float4 pm = mb_sanitize(mb_read_premul(mb_read_raw(src_bytes, src_rb, sx, sy), src_unpremul));
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_rb) + x;
    *dp = mb_write_convert(pm, dst_premul);
}

__global__ void mb_load_sanitized(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                                  float4* __restrict__ d_orig, int tw, int th_img) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    int sx = mb_sample_coord(x, sw, tw);
    int sy = mb_sample_coord(y, sh, th_img);
    d_orig[(size_t)y * tw + x] = mb_sanitize(mb_read_premul(mb_read_raw(src_bytes, src_rb, sx, sy), src_unpremul));
}

__global__ void mb_extract_alpha(const float4* __restrict__ d_orig, float* __restrict__ d_a, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    d_a[idx] = d_orig[idx].w;
}

__device__ __forceinline__ float mb_extreme(float a, float b, int is_max) {
    return is_max ? fmaxf(a, b) : fminf(a, b);
}

__global__ void mb_extreme_h_f4(const float4* __restrict__ d_in, float4* __restrict__ d_out,
                                int tw, int th_img, int r, int is_max) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    const float4* row = d_in + (size_t)y * tw;
    int lo = x - r < 0 ? 0 : x - r;
    int hi = x + r >= tw ? tw - 1 : x + r;
    float4 best = row[lo];
    for (int i = lo + 1; i <= hi; ++i) {
        float4 v = row[i];
        best = make_float4(mb_extreme(best.x, v.x, is_max), mb_extreme(best.y, v.y, is_max),
                           mb_extreme(best.z, v.z, is_max), mb_extreme(best.w, v.w, is_max));
    }
    d_out[(size_t)y * tw + x] = best;
}

__global__ void mb_extreme_v_f4(const float4* __restrict__ d_in, float4* __restrict__ d_out,
                                int tw, int th_img, int r, int is_max) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    int lo = y - r < 0 ? 0 : y - r;
    int hi = y + r >= th_img ? th_img - 1 : y + r;
    float4 best = d_in[(size_t)lo * tw + x];
    for (int i = lo + 1; i <= hi; ++i) {
        float4 v = d_in[(size_t)i * tw + x];
        best = make_float4(mb_extreme(best.x, v.x, is_max), mb_extreme(best.y, v.y, is_max),
                           mb_extreme(best.z, v.z, is_max), mb_extreme(best.w, v.w, is_max));
    }
    d_out[(size_t)y * tw + x] = best;
}

__global__ void mb_extreme_h_f1(const float* __restrict__ d_in, float* __restrict__ d_out,
                                int tw, int th_img, int r, int is_max) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    const float* row = d_in + (size_t)y * tw;
    int lo = x - r < 0 ? 0 : x - r;
    int hi = x + r >= tw ? tw - 1 : x + r;
    float best = row[lo];
    for (int i = lo + 1; i <= hi; ++i) best = mb_extreme(best, row[i], is_max);
    d_out[(size_t)y * tw + x] = best;
}

__global__ void mb_extreme_v_f1(const float* __restrict__ d_in, float* __restrict__ d_out,
                                int tw, int th_img, int r, int is_max) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    int lo = y - r < 0 ? 0 : y - r;
    int hi = y + r >= th_img ? th_img - 1 : y + r;
    float best = d_in[(size_t)lo * tw + x];
    for (int i = lo + 1; i <= hi; ++i) best = mb_extreme(best, d_in[(size_t)i * tw + x], is_max);
    d_out[(size_t)y * tw + x] = best;
}

__global__ void mb_store_alpha_only(const float4* __restrict__ d_orig, const float* __restrict__ d_cur,
                                    char* __restrict__ dst_bytes, int dst_rb, int dst_premul,
                                    int tw, int th_img) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    size_t idx = (size_t)y * tw + x;
    float4 o = d_orig[idx];
    float orig_a = mb_clamp01(o.w);
    float new_a = mb_clamp01(d_cur[idx]);
    float4 outp;
    if (orig_a <= 1e-7f || new_a <= 0.0f) {
        outp = make_float4(0.0f, 0.0f, 0.0f, new_a);
    } else {
        float inv = 1.0f / orig_a;
        outp = make_float4(mb_max0fin(mb_max0fin(o.x) * inv * new_a),
                           mb_max0fin(mb_max0fin(o.y) * inv * new_a),
                           mb_max0fin(mb_max0fin(o.z) * inv * new_a), new_a);
    }
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_rb) + x;
    *dp = mb_write_convert(outp, dst_premul);
}

__global__ void mb_store_rgba(const float4* __restrict__ d_cur, const float4* __restrict__ d_orig,
                              char* __restrict__ dst_bytes, int dst_rb, int dst_premul,
                              int tw, int th_img, int channels) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    size_t idx = (size_t)y * tw + x;
    float4 v = d_cur[idx];
    if (channels == 1) v.w = d_orig[idx].w;
    float oa = mb_clamp01(v.w);
    float4 outp;
    if (oa <= 0.0f) {
        outp = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
        outp = make_float4(mb_max0fin(v.x), mb_max0fin(v.y), mb_max0fin(v.z), oa);
    }
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_rb) + x;
    *dp = mb_write_convert(outp, dst_premul);
}

} // extern "C"
)CUDA";

enum CudaKernelIdx { K_PASS = 0, K_LOAD, K_EXTRACT_A, K_EXTREME_H_F4, K_EXTREME_V_F4,
                     K_EXTREME_H_F1, K_EXTREME_V_F1, K_STORE_ALPHA, K_STORE_RGBA, K_COUNT };

// Host-side normalization identical to render_max_blur.
struct NormParams {
    int mode = 2;
    int radius = 0;
    float softness = 0.0f;
    int channels = 0;
    bool is_max = true;
};

NormParams normalize_params(const animecomp::MaxBlurParams& p) {
    NormParams n;
    n.mode = std::clamp(p.mode, 0, 2);
    n.radius = std::clamp(p.radius, 0, 100);
    n.softness = std::max(0.0f, std::isfinite(p.softness) ? p.softness : 0.0f);
    n.channels = std::clamp(p.channels, 0, 2);
    n.is_max = (n.mode != 1);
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
    static const char* kNames[K_COUNT] = {"mb_passthrough", "mb_load_sanitized", "mb_extract_alpha",
                                          "mb_extreme_h_f4", "mb_extreme_v_f4", "mb_extreme_h_f1",
                                          "mb_extreme_v_f1", "mb_store_alpha_only", "mb_store_rgba"};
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
    const size_t n = size_t(tw) * size_t(th_img);

    if (np.radius <= 0 && (np.mode != 2 || np.softness <= 0.0f)) {
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul,
                     (void*)&dst_bytes, &dst_rb, &dst_premul, &tw, &th_img};
        return cu::launch(mod->funcs[K_PASS], gx, gy, 1, 16, 16, 1, stream, a);
    }

    void* d_orig = cu::ensure_bytes(*slot, stream, 0, n * 4u * sizeof(float));
    void* d_a = cu::ensure_bytes(*slot, stream, 1, n * 4u * sizeof(float));
    void* d_b = cu::ensure_bytes(*slot, stream, 2, n * 4u * sizeof(float));
    void* d_tmp = cu::ensure_bytes(*slot, stream, 3, n * 4u * sizeof(float));
    if (!d_orig || !d_a || !d_b || !d_tmp) return false;
    (void)d_tmp;

    {
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul, &d_orig, &tw, &th_img};
        if (!cu::launch(mod->funcs[K_LOAD], gx, gy, 1, 16, 16, 1, stream, a)) return false;
    }

    int ni = int(n);
    if (size_t(ni) != n) return false;
    const unsigned flat_gx = unsigned((ni + 255) / 256);
    const int is_max = np.is_max ? 1 : 0;
    const float sigma = std::max(0.5f, np.softness * 0.5f);

    if (np.channels == 2) {
        // Alpha only, single channel plane in d_a/d_b.
        {
            void* a[] = {&d_orig, &d_a, &ni};
            if (!cu::launch(mod->funcs[K_EXTRACT_A], flat_gx, 1, 1, 256, 1, 1, stream, a)) return false;
        }
        void* d_cur = d_a;
        if (np.radius > 0) {
            int r = np.radius;
            {
                void* a[] = {&d_cur, &d_b, &tw, &th_img, (void*)&r, (void*)&is_max};
                if (!cu::launch(mod->funcs[K_EXTREME_H_F1], gx, gy, 1, 16, 16, 1, stream, a)) return false;
            }
            {
                void* a[] = {&d_b, &d_a, &tw, &th_img, (void*)&r, (void*)&is_max};
                if (!cu::launch(mod->funcs[K_EXTREME_V_F1], gx, gy, 1, 16, 16, 1, stream, a)) return false;
            }
            d_cur = d_a;
        }
        if (np.mode == 2 && np.softness > 0.0f) {
            if (!cu::gaussian_blur_1ch(ctx, dev, stream, d_cur, d_b, tw, th_img, sigma, *slot, 3, 4, 1.0f, 0)) return false;
            d_cur = d_b;
        }
        void* a[] = {&d_orig, &d_cur, (void*)&dst_bytes, &dst_rb, &dst_premul, &tw, &th_img};
        return cu::launch(mod->funcs[K_STORE_ALPHA], gx, gy, 1, 16, 16, 1, stream, a);
    }

    // Channels 0 (RGBA) / 1 (RGB): packed float4 extremes.
    void* d_cur = d_orig;
    if (np.radius > 0) {
        int r = np.radius;
        {
            void* a[] = {&d_cur, &d_a, &tw, &th_img, (void*)&r, (void*)&is_max};
            if (!cu::launch(mod->funcs[K_EXTREME_H_F4], gx, gy, 1, 16, 16, 1, stream, a)) return false;
        }
        {
            void* a[] = {&d_a, &d_b, &tw, &th_img, (void*)&r, (void*)&is_max};
            if (!cu::launch(mod->funcs[K_EXTREME_V_F4], gx, gy, 1, 16, 16, 1, stream, a)) return false;
        }
        d_cur = d_b;
    }
    if (np.mode == 2 && np.softness > 0.0f) {
        void* d_out = (d_cur == d_b) ? d_a : d_b;
        if (!cu::gaussian_blur_rgba(ctx, dev, stream, d_cur, d_out, tw, th_img, sigma, *slot, 3, 4, 1.0f, 0)) return false;
        d_cur = d_out;
    }
    {
        int channels = np.channels;
        void* a[] = {&d_cur, &d_orig, (void*)&dst_bytes, &dst_rb, &dst_premul, &tw, &th_img, (void*)&channels};
        return cu::launch(mod->funcs[K_STORE_RGBA], gx, gy, 1, 16, 16, 1, stream, a);
    }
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
                              int tw, int th_img, const animecomp::MaxBlurParams& params) {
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
    animecomp::render_max_blur(fg, out, params);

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

class MaxBlurEffect : public OFX::ImageEffect {
public:
    explicit MaxBlurEffect(OfxImageEffectHandle handle) : OFX::ImageEffect(handle) {
        m_mode = fetchChoiceParam("mode");
        m_radius = fetchIntParam("radius");
        m_softness = fetchDoubleParam("softness");
        m_channels = fetchChoiceParam("channels");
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

        animecomp::MaxBlurParams params;
        double v = 0.0;
        int iv = 2;
        if (m_mode) m_mode->getValueAtTime(time, iv); params.mode = iv;
        iv = 4;
        if (m_radius) m_radius->getValueAtTime(time, iv); params.radius = iv;
        if (m_softness) { m_softness->getValueAtTime(time, v); params.softness = float(v); }
        iv = 0;
        if (m_channels) m_channels->getValueAtTime(time, iv); params.channels = iv;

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
        animecomp::render_max_blur(fg, out, params);
        write_image_ofx_fast(dst, out, tw, th_img);
        delete src; delete dst;
    }

private:
    OFX::ChoiceParam* m_mode = nullptr;
    OFX::IntParam* m_radius = nullptr;
    OFX::DoubleParam* m_softness = nullptr;
    OFX::ChoiceParam* m_channels = nullptr;
};

class MaxBlurFactory : public OFX::PluginFactoryHelper<MaxBlurFactory> {
public:
    MaxBlurFactory() : OFX::PluginFactoryHelper<MaxBlurFactory>(kPluginId, 1, 0) {}
    void describe(OFX::ImageEffectDescriptor& desc) override {
        desc.setLabel(kPluginLabel);
        desc.setPluginGrouping(kPluginGroup);
        desc.setPluginDescription("AC MaxBlur: Max/Min dilation-erosion with optional softness blur (MinMax).");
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

        OFX::ChoiceParamDescriptor* mode = desc.defineChoiceParam("mode");
        mode->setLabel("Mode"); mode->setScriptName("mode");
        mode->appendOption("Max"); mode->appendOption("Min"); mode->appendOption("MaxBlur");
        mode->setDefault(2); mode->setEnabled(true);
        OFX::IntParamDescriptor* rad = desc.defineIntParam("radius");
        rad->setLabel("Radius"); rad->setScriptName("radius"); rad->setDefault(4);
        rad->setRange(0, 100); rad->setDisplayRange(0, 100); rad->setEnabled(true);
        OFX::DoubleParamDescriptor* soft = desc.defineDoubleParam("softness");
        soft->setLabel("Softness"); soft->setScriptName("softness"); soft->setDefault(2.0);
        soft->setRange(0.0, 100.0); soft->setDisplayRange(0.0, 100.0);
        soft->setDoubleType(OFX::eDoubleTypeScale); soft->setEnabled(true);
        OFX::ChoiceParamDescriptor* ch = desc.defineChoiceParam("channels");
        ch->setLabel("Channels"); ch->setScriptName("channels");
        ch->appendOption("RGBA"); ch->appendOption("RGB"); ch->appendOption("Alpha");
        ch->setDefault(0); ch->setEnabled(true);

    }
    OFX::ImageEffect* createInstance(OfxImageEffectHandle handle, OFX::ContextEnum) override {
        return new MaxBlurEffect(handle);
    }
};

} // namespace

OFX::PluginFactory* OFX_plugin_factory = new MaxBlurFactory();

namespace OFX {
namespace Plugin {
void getPluginIDs(OFX::PluginFactoryArray& ids) { ids.push_back(OFX_plugin_factory); }
} // namespace Plugin
} // namespace OFX
