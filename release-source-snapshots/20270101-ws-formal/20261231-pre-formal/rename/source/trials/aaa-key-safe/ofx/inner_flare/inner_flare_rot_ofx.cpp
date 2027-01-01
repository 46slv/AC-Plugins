// AC InnerFlareRot - OFX 1.4 plugin (P0-4). See docs/contracts/inner-flare.md.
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
#include "animecomp/inner_flare.h"

using namespace animecomp::ofx;

namespace {

const char* kPluginId = "com.46slv.ac.innerflarerot";
const char* kPluginLabel = "AC InnerFlareRot";
const char* kPluginGroup = "AC";
const char* kCudaKey = "innerflarerot_v1";

// Kernels mirror render_inner_flare_rot after the OFX premul read:
// directional shifted-alpha seed, shared-library blur, hyperbolic curve
// fused into compose.
const char* kCudaSource = R"CUDA(
extern "C" {

__device__ __forceinline__ float ifr_finite(float v) { return isfinite(v) ? v : 0.0f; }
__device__ __forceinline__ float ifr_clamp01(float v) {
    v = ifr_finite(v);
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}
__device__ __forceinline__ float ifr_max0fin(float v) { v = ifr_finite(v); return v > 0.0f ? v : 0.0f; }

__device__ __forceinline__ float4 ifr_read_raw(const char* bytes, int rb, int x, int y) {
    return *(reinterpret_cast<const float4*>(bytes + (long long)y * rb) + x);
}

// OFX premul read pixel (may carry negative RGB; sanitized by the core step).
__device__ __forceinline__ float4 ifr_read_premul(float4 s, int unpremul) {
    float pa = ifr_clamp01(s.w);
    if (pa <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (unpremul) {
        return make_float4(ifr_finite(s.x) * pa, ifr_finite(s.y) * pa, ifr_finite(s.z) * pa, pa);
    }
    return make_float4(ifr_finite(s.x), ifr_finite(s.y), ifr_finite(s.z), pa);
}

// Core sanitized premul pixel.
__device__ __forceinline__ float4 ifr_base_pixel(float4 pm) {
    float a = ifr_clamp01(pm.w);
    if (a <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return make_float4(ifr_max0fin(pm.x), ifr_max0fin(pm.y), ifr_max0fin(pm.z), a);
}

// write_image_ofx float conversion (premul -> stored pixel).
__device__ __forceinline__ float4 ifr_write_convert(float4 p, int dst_premul) {
    float oa = ifr_clamp01(p.w);
    float orr, og, ob;
    if (dst_premul) {
        if (oa <= 0.0f) { orr = og = ob = 0.0f; }
        else {
            orr = fminf(ifr_finite(p.x), oa);
            og = fminf(ifr_finite(p.y), oa);
            ob = fminf(ifr_finite(p.z), oa);
        }
    } else {
        if (oa <= 1e-7f) { orr = og = ob = 0.0f; oa = 0.0f; }
        else {
            float inv = 1.0f / oa;
            orr = ifr_clamp01(ifr_finite(p.x) * inv);
            og = ifr_clamp01(ifr_finite(p.y) * inv);
            ob = ifr_clamp01(ifr_finite(p.z) * inv);
        }
    }
    return make_float4(orr, og, ob, oa);
}

__device__ __forceinline__ int ifr_sample_coord(int i, int src_n, int dst_n) {
    int s = (src_n == dst_n) ? i : int((long long)i * src_n / (dst_n > 0 ? dst_n : 1));
    return s < 0 ? 0 : (s >= src_n ? src_n - 1 : s);
}

__device__ __forceinline__ float ifr_hyperbolic(float v_in, float hyperbolic) {
    float v = ifr_clamp01(v_in);
    if (hyperbolic > 0.0f) {
        v = powf(v, 1.0f / (1.0f + hyperbolic * 0.25f));
    } else if (hyperbolic < 0.0f) {
        v = powf(v, 1.0f + (-hyperbolic) * 0.25f);
    }
    return ifr_clamp01(v);
}

// blend_over_premul with preserved alpha and opacity 1.
__device__ __forceinline__ float4 ifr_blend(float4 base, float fx_r, float fx_g, float fx_b,
                                            float fx_mask, int mode) {
    float a_base = ifr_clamp01(base.w);
    float sr = 0.0f, sg = 0.0f, sb = 0.0f;
    if (a_base > 1e-7f) {
        float inv = 1.0f / a_base;
        sr = ifr_finite(base.x) * inv; sg = ifr_finite(base.y) * inv; sb = ifr_finite(base.z) * inv;
    }
    float fr = ifr_max0fin(fx_r), fg = ifr_max0fin(fx_g), fb = ifr_max0fin(fx_b);
    float t = ifr_clamp01(fx_mask);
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
    return make_float4(ifr_max0fin(mr) * out_a, ifr_max0fin(mg) * out_a, ifr_max0fin(mb) * out_a, out_a);
}

// Alpha at a virtual target-grid pixel (proportional device sample).
__device__ __forceinline__ float ifr_alpha_at(const char* bytes, int rb, int sw, int sh,
                                              int tw, int th_img, int x, int y) {
    int sx = ifr_sample_coord(x, sw, tw);
    int sy = ifr_sample_coord(y, sh, th_img);
    return ifr_clamp01(ifr_read_raw(bytes, rb, sx, sy).w);
}

// sample_replicated over the virtual alpha grid (clamped float coords).
__device__ __forceinline__ float ifr_sample_alpha(const char* bytes, int rb, int sw, int sh,
                                                  int tw, int th_img, float fx, float fy) {
    fx = fminf(fmaxf(fx, 0.0f), float(tw - 1));
    fy = fminf(fmaxf(fy, 0.0f), float(th_img - 1));
    int x0 = int(floorf(fx)), y0 = int(floorf(fy));
    int x1 = x0 + 1 < tw ? x0 + 1 : tw - 1;
    int y1 = y0 + 1 < th_img ? y0 + 1 : th_img - 1;
    float tx = fx - float(x0), ty = fy - float(y0);
    float top = ifr_alpha_at(bytes, rb, sw, sh, tw, th_img, x0, y0) * (1.0f - tx) +
                ifr_alpha_at(bytes, rb, sw, sh, tw, th_img, x1, y0) * tx;
    float bot = ifr_alpha_at(bytes, rb, sw, sh, tw, th_img, x0, y1) * (1.0f - tx) +
                ifr_alpha_at(bytes, rb, sw, sh, tw, th_img, x1, y1) * tx;
    return top * (1.0f - ty) + bot * ty;
}

__global__ void ifr_passthrough_or_zero(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                                        char* __restrict__ dst_bytes, int dst_rb, int dst_premul,
                                        int tw, int th_img, int flare_only) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_rb) + x;
    if (flare_only) { *dp = make_float4(0.0f, 0.0f, 0.0f, 0.0f); return; }
    int sx = ifr_sample_coord(x, sw, tw);
    int sy = ifr_sample_coord(y, sh, th_img);
    float4 pm = ifr_base_pixel(ifr_read_premul(ifr_read_raw(src_bytes, src_rb, sx, sy), src_unpremul));
    *dp = ifr_write_convert(pm, dst_premul);
}

// radius <= 0 direct render (zero scratch): shifted seed fused into compose.
__global__ void ifr_direct_render(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                                  char* __restrict__ dst_bytes, int dst_rb, int dst_premul,
                                  int tw, int th_img, float dx, float dy, float thr, float denom,
                                  float hyperbolic, float fr, float fg, float fb,
                                  int blend_mode, int flare_only) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    int sx = ifr_sample_coord(x, sw, tw);
    int sy = ifr_sample_coord(y, sh, th_img);
    float4 sraw = ifr_read_raw(src_bytes, src_rb, sx, sy);
    float fg_a = ifr_clamp01(sraw.w);
    float shifted_a = ifr_sample_alpha(src_bytes, src_rb, sw, sh, tw, th_img, float(x) - dx, float(y) - dy);
    float seed = ifr_clamp01((1.0f - shifted_a - thr) / denom);
    float mask = ifr_hyperbolic(seed, hyperbolic) * fg_a;
    float4 outp;
    if (flare_only) {
        float m = ifr_clamp01(mask);
        outp = make_float4(fr * m, fg * m, fb * m, m);
    } else {
        float4 base = ifr_base_pixel(ifr_read_premul(sraw, src_unpremul));
        outp = ifr_blend(base, fr, fg, fb, mask, blend_mode);
    }
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_rb) + x;
    *dp = ifr_write_convert(outp, dst_premul);
}

__global__ void ifr_extract_seed(const char* __restrict__ src_bytes, int src_rb, int sw, int sh,
                                 float* __restrict__ d_seed, int tw, int th_img,
                                 float dx, float dy, float thr, float denom) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    float shifted_a = ifr_sample_alpha(src_bytes, src_rb, sw, sh, tw, th_img, float(x) - dx, float(y) - dy);
    d_seed[(size_t)y * tw + x] = ifr_clamp01((1.0f - shifted_a - thr) / denom);
}

__global__ void ifr_compose_write(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                                  const float* __restrict__ d_blurred,
                                  char* __restrict__ dst_bytes, int dst_rb, int dst_premul,
                                  int tw, int th_img, float hyperbolic,
                                  float fr, float fg, float fb, int blend_mode, int flare_only) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    size_t idx = (size_t)y * tw + x;
    int sx = ifr_sample_coord(x, sw, tw);
    int sy = ifr_sample_coord(y, sh, th_img);
    float4 sraw = ifr_read_raw(src_bytes, src_rb, sx, sy);
    float fg_a = ifr_clamp01(sraw.w);
    float mask = ifr_hyperbolic(d_blurred[idx], hyperbolic) * fg_a;
    float4 outp;
    if (flare_only) {
        float m = ifr_clamp01(mask);
        outp = make_float4(fr * m, fg * m, fb * m, m);
    } else {
        float4 base = ifr_base_pixel(ifr_read_premul(sraw, src_unpremul));
        outp = ifr_blend(base, fr, fg, fb, mask, blend_mode);
    }
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_rb) + x;
    *dp = ifr_write_convert(outp, dst_premul);
}

} // extern "C"
)CUDA";

enum CudaKernelIdx { K_PASS = 0, K_DIRECT, K_EXTRACT, K_COMPOSE, K_COUNT };

// Host-side normalization identical to render_inner_flare_rot.
struct NormParams {
    float radius = 0.0f;
    float length = 0.0f;
    float intensity = 0.0f;
    float dx = 0.0f, dy = 0.0f;
    float thr = 0.0f, denom = 1.0f;
    float hyperbolic = 0.0f;
    float fr = 0.0f, fg = 0.0f, fb = 0.0f;
    int blend_mode = 1; // BlendMode::Screen
    bool flare_only = false;
};

NormParams normalize_params(const animecomp::InnerFlareRotParams& p) {
    auto finite_or = [](float v, float fb) { return std::isfinite(v) ? v : fb; };
    NormParams n;
    n.radius = finite_or(p.radius, 0.0f);
    n.length = finite_or(p.length, 0.0f);
    n.intensity = finite_or(p.intensity, 0.0f);
    float angle_deg = finite_or(p.angle_deg, 0.0f);
    const double rad = double(angle_deg) * 3.14159265358979323846 / 180.0;
    n.dx = float(std::cos(rad)) * n.length;
    n.dy = float(std::sin(rad)) * n.length;
    n.thr = animecomp::clamp01(finite_or(p.threshold, 0.0f));
    n.denom = std::max(1e-4f, 1.0f - n.thr);
    n.hyperbolic = finite_or(p.hyperbolic, 0.0f);
    n.fr = animecomp::sanitize_nonneg(finite_or(p.flare_r, 0.0f) * n.intensity);
    n.fg = animecomp::sanitize_nonneg(finite_or(p.flare_g, 0.0f) * n.intensity);
    n.fb = animecomp::sanitize_nonneg(finite_or(p.flare_b, 0.0f) * n.intensity);
    n.blend_mode = int(p.blend_mode);
    n.flare_only = p.flare_only;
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
    static const char* kNames[K_COUNT] = {"ifr_passthrough_or_zero", "ifr_direct_render", "ifr_extract_seed", "ifr_compose_write"};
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

    if ((np.radius <= 0.0f && np.length <= 0.0f) || np.intensity <= 0.0f) {
        int fo = np.flare_only ? 1 : 0;
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul,
                     (void*)&dst_bytes, &dst_rb, &dst_premul, &tw, &th_img, &fo};
        return cu::launch(mod->funcs[K_PASS], gx, gy, 1, 16, 16, 1, stream, a);
    }

    if (np.radius <= 0.0f) {
        float dx = np.dx, dy = np.dy, thr = np.thr, denom = np.denom, hyp = np.hyperbolic;
        float fr = np.fr, fg = np.fg, fb = np.fb;
        int bm = np.blend_mode, fo = np.flare_only ? 1 : 0;
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul,
                     (void*)&dst_bytes, &dst_rb, &dst_premul, &tw, &th_img,
                     &dx, &dy, &thr, &denom, &hyp, &fr, &fg, &fb, &bm, &fo};
        return cu::launch(mod->funcs[K_DIRECT], gx, gy, 1, 16, 16, 1, stream, a);
    }

    const size_t n = size_t(tw) * size_t(th_img);
    void* d_seed = cu::ensure_bytes(*slot, stream, 0, n * sizeof(float));
    void* d_blurred = cu::ensure_bytes(*slot, stream, 1, n * sizeof(float));
    void* d_tmp = cu::ensure_bytes(*slot, stream, 2, n * sizeof(float));
    if (!d_seed || !d_blurred || !d_tmp) return false;
    (void)d_tmp;

    {
        float dx = np.dx, dy = np.dy, thr = np.thr, denom = np.denom;
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &d_seed, &tw, &th_img, &dx, &dy, &thr, &denom};
        if (!cu::launch(mod->funcs[K_EXTRACT], gx, gy, 1, 16, 16, 1, stream, a)) return false;
    }
    {
        float sigma = std::max(0.5f, np.radius * 0.5f);
        if (!cu::gaussian_blur_1ch(ctx, dev, stream, d_seed, d_blurred, tw, th_img, sigma, *slot, 2, 3, 1.0f, 0)) return false;
    }
    {
        float hyp = np.hyperbolic, fr = np.fr, fg = np.fg, fb = np.fb;
        int bm = np.blend_mode, fo = np.flare_only ? 1 : 0;
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul,
                     &d_blurred, (void*)&dst_bytes, &dst_rb, &dst_premul,
                     &tw, &th_img, &hyp, &fr, &fg, &fb, &bm, &fo};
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
                              int tw, int th_img, const animecomp::InnerFlareRotParams& params) {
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
    animecomp::render_inner_flare_rot(fg, out, params);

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

class InnerFlareRotEffect : public OFX::ImageEffect {
public:
    explicit InnerFlareRotEffect(OfxImageEffectHandle handle) : OFX::ImageEffect(handle) {
        m_radius = fetchDoubleParam("radius");
        m_intensity = fetchDoubleParam("intensity");
        m_flareColor = fetchRGBParam("flareColor");
        m_threshold = fetchDoubleParam("threshold");
        m_hyperbolic = fetchDoubleParam("hyperbolic");
        m_blendMode = fetchChoiceParam("blendMode");
        m_flareOnly = fetchBooleanParam("flareOnly");
        m_angle = fetchDoubleParam("angle");
        m_length = fetchDoubleParam("length");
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

        animecomp::InnerFlareRotParams params;
        double v = 0.0;
        if (m_angle) { m_angle->getValueAtTime(time, v); params.angle_deg = float(v); }
        if (m_length) { m_length->getValueAtTime(time, v); params.length = float(v); }
        if (m_radius) { m_radius->getValueAtTime(time, v); params.radius = float(v); }
        if (m_intensity) { m_intensity->getValueAtTime(time, v); params.intensity = float(v); }
        if (m_threshold) { m_threshold->getValueAtTime(time, v); params.threshold = float(v); }
        if (m_hyperbolic) { m_hyperbolic->getValueAtTime(time, v); params.hyperbolic = float(v); }
        if (m_flareColor) {
            double rr = 1.0, rg = 0.9, rb = 0.7;
            m_flareColor->getValueAtTime(time, rr, rg, rb);
            params.flare_r = float(rr); params.flare_g = float(rg); params.flare_b = float(rb);
        }
        int blend_idx = 0;
        if (m_blendMode) m_blendMode->getValueAtTime(time, blend_idx);
        // OFX choice order: Screen(0), Add(1), Normal(2) — mapped faithfully.
        if (blend_idx == 1) params.blend_mode = animecomp::BlendMode::Add;
        else if (blend_idx == 2) params.blend_mode = animecomp::BlendMode::Normal;
        else params.blend_mode = animecomp::BlendMode::Screen;
        bool fo = false;
        if (m_flareOnly) m_flareOnly->getValueAtTime(time, fo);
        params.flare_only = fo;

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
        animecomp::render_inner_flare_rot(fg, out, params);
        write_image_ofx_fast(dst, out, tw, th_img);
        delete src; delete dst;
    }

private:
    OFX::DoubleParam* m_radius = nullptr;
    OFX::DoubleParam* m_intensity = nullptr;
    OFX::RGBParam* m_flareColor = nullptr;
    OFX::DoubleParam* m_threshold = nullptr;
    OFX::DoubleParam* m_hyperbolic = nullptr;
    OFX::ChoiceParam* m_blendMode = nullptr;
    OFX::BooleanParam* m_flareOnly = nullptr;
    OFX::DoubleParam* m_angle = nullptr;
    OFX::DoubleParam* m_length = nullptr;
};

class InnerFlareRotFactory : public OFX::PluginFactoryHelper<InnerFlareRotFactory> {
public:
    InnerFlareRotFactory() : OFX::PluginFactoryHelper<InnerFlareRotFactory>(kPluginId, 1, 0) {}
    void describe(OFX::ImageEffectDescriptor& desc) override {
        desc.setLabel(kPluginLabel);
        desc.setPluginGrouping(kPluginGroup);
        desc.setPluginDescription("AC InnerFlareRot: directional inner-edge flare on foreground alpha.");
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
        defineDouble("radius", "Radius", 16.0, 0.0, 300.0);
        defineDouble("intensity", "Intensity", 1.0, 0.0, 5.0);
        defineDouble("threshold", "Threshold", 0.0, 0.0, 0.99);
        defineDouble("hyperbolic", "Hyperbolic", 0.0, -10.0, 50.0);
        defineDouble("angle", "Angle (deg)", 45.0, -360.0, 360.0);
        defineDouble("length", "Length (px)", 12.0, 0.0, 300.0);

        OFX::RGBParamDescriptor* rim = desc.defineRGBParam("flareColor");
        rim->setLabel("Flare Color");
        rim->setScriptName("flareColor");
        rim->setDefault(1.0, 0.9, 0.7);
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

        OFX::BooleanParamDescriptor* ro = desc.defineBooleanParam("flareOnly");
        ro->setLabel("Flare Only");
        ro->setScriptName("flareOnly");
        ro->setDefault(false);
        ro->setEnabled(true);
    }
    OFX::ImageEffect* createInstance(OfxImageEffectHandle handle, OFX::ContextEnum) override {
        return new InnerFlareRotEffect(handle);
    }
};

} // namespace

OFX::PluginFactory* OFX_plugin_factory = new InnerFlareRotFactory();

namespace OFX {
namespace Plugin {
void getPluginIDs(OFX::PluginFactoryArray& ids) { ids.push_back(OFX_plugin_factory); }
} // namespace Plugin
} // namespace OFX
