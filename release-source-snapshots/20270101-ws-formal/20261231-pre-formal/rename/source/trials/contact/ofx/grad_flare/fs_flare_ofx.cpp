// AC FsFlare - OFX 1.4 plugin (P1-8). See docs/contracts/p1-grad-flare.md.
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
#include "animecomp/grad_flare.h"

using namespace animecomp::ofx;

namespace {

const char* kPluginId = "com.46slv.ac.fsflare";
const char* kPluginLabel = "AC FsFlare";
const char* kPluginGroup = "AC";
const char* kCudaKey = "fsflare_v1";

// Kernels mirror render_fs_flare after the OFX premul read: highlight mask
// from straight luma, glow accumulated by the shared Gaussian library,
// then exact flare_only / blend_over_premul compose with clip handling.
const char* kCudaSource = R"CUDA(
extern "C" {

__device__ __forceinline__ float fsf_finite(float v) { return isfinite(v) ? v : 0.0f; }
__device__ __forceinline__ float fsf_clamp01(float v) {
    v = fsf_finite(v);
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}
__device__ __forceinline__ float fsf_max0fin(float v) { v = fsf_finite(v); return v > 0.0f ? v : 0.0f; }
__device__ __forceinline__ float fsf_sanitize_nonneg(float v) {
    if (!isfinite(v)) return 0.0f;
    return v < 0.0f ? 0.0f : v;
}

__device__ __forceinline__ float4 fsf_read_raw(const char* bytes, int rb, int x, int y) {
    return *(reinterpret_cast<const float4*>(bytes + (long long)y * rb) + x);
}

// OFX premul read pixel (may carry negative RGB; sanitized later where the
// core sanitizes).
__device__ __forceinline__ float4 fsf_read_premul(float4 s, int unpremul) {
    float pa = fsf_clamp01(s.w);
    if (pa <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (unpremul) {
        return make_float4(fsf_finite(s.x) * pa, fsf_finite(s.y) * pa, fsf_finite(s.z) * pa, pa);
    }
    return make_float4(fsf_finite(s.x), fsf_finite(s.y), fsf_finite(s.z), pa);
}

// Core sanitized premul base pixel from the OFX-read premul pixel.
__device__ __forceinline__ float4 fsf_base_pixel(float4 pm) {
    float a = fsf_clamp01(pm.w);
    if (a <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return make_float4(fsf_max0fin(pm.x), fsf_max0fin(pm.y), fsf_max0fin(pm.z), a);
}

// write_image_ofx float conversion (premul -> stored pixel).
__device__ __forceinline__ float4 fsf_write_convert(float4 p, int dst_premul) {
    float oa = fsf_clamp01(p.w);
    float orr, og, ob;
    if (dst_premul) {
        if (oa <= 0.0f) { orr = og = ob = 0.0f; }
        else {
            orr = fminf(fsf_finite(p.x), oa);
            og = fminf(fsf_finite(p.y), oa);
            ob = fminf(fsf_finite(p.z), oa);
        }
    } else {
        if (oa <= 1e-7f) { orr = og = ob = 0.0f; oa = 0.0f; }
        else {
            float inv = 1.0f / oa;
            orr = fsf_clamp01(fsf_finite(p.x) * inv);
            og = fsf_clamp01(fsf_finite(p.y) * inv);
            ob = fsf_clamp01(fsf_finite(p.z) * inv);
        }
    }
    return make_float4(orr, og, ob, oa);
}

__device__ __forceinline__ int fsf_sample_coord(int i, int src_n, int dst_n) {
    int s = (src_n == dst_n) ? i : int((long long)i * src_n / (dst_n > 0 ? dst_n : 1));
    return s < 0 ? 0 : (s >= src_n ? src_n - 1 : s);
}

__global__ void fsf_passthrough_or_zero(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                                        char* __restrict__ dst_bytes, int dst_rb, int dst_premul,
                                        int tw, int th, int flare_only) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th) return;
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_rb) + x;
    if (flare_only) { *dp = make_float4(0.0f, 0.0f, 0.0f, 0.0f); return; }
    int sx = fsf_sample_coord(x, sw, tw);
    int sy = fsf_sample_coord(y, sh, th);
    float4 pm = fsf_base_pixel(fsf_read_premul(fsf_read_raw(src_bytes, src_rb, sx, sy), src_unpremul));
    *dp = fsf_write_convert(pm, dst_premul);
}

__global__ void fsf_extract_hl(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                               float* __restrict__ d_hl, int tw, int th, float thr, float denom) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th) return;
    int sx = fsf_sample_coord(x, sw, tw);
    int sy = fsf_sample_coord(y, sh, th);
    float4 s = fsf_read_raw(src_bytes, src_rb, sx, sy);
    float a = fsf_clamp01(s.w);
    float4 pm = fsf_read_premul(s, src_unpremul);
    float sr = 0.0f, sg = 0.0f, sb = 0.0f;
    float pa = fsf_clamp01(pm.w);
    if (pa > 1e-7f) {
        float inv = 1.0f / pa;
        sr = fsf_finite(pm.x) * inv; sg = fsf_finite(pm.y) * inv; sb = fsf_finite(pm.z) * inv;
    }
    float luma = 0.2126f * sr + 0.7152f * sg + 0.0722f * sb;
    d_hl[(size_t)y * tw + x] = fsf_clamp01((luma - thr) / denom) * a;
}

__device__ __forceinline__ float4 fsf_blend(float4 base, float fx_r, float fx_g, float fx_b,
                                            float fx_mask, int mode, int preserve) {
    float a_base = fsf_clamp01(base.w);
    float sr = 0.0f, sg = 0.0f, sb = 0.0f;
    if (a_base > 1e-7f) {
        float inv = 1.0f / a_base;
        sr = fsf_finite(base.x) * inv; sg = fsf_finite(base.y) * inv; sb = fsf_finite(base.z) * inv;
    }
    float fr = fsf_max0fin(fx_r), fg = fsf_max0fin(fx_g), fb = fsf_max0fin(fx_b);
    float t = fsf_clamp01(fx_mask);
    float out_a = preserve ? a_base : fsf_clamp01(a_base + (1.0f - a_base) * t);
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
    return make_float4(fsf_max0fin(mr) * out_a, fsf_max0fin(mg) * out_a, fsf_max0fin(mb) * out_a, out_a);
}

__global__ void fsf_compose_write(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                                  const float* __restrict__ d_glow,
                                  char* __restrict__ dst_bytes, int dst_rb, int dst_premul,
                                  int tw, int th, float fr, float fg, float fb,
                                  int blend_mode, int clip_to_alpha, int flare_only) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th) return;
    size_t idx = (size_t)y * tw + x;
    int sx = fsf_sample_coord(x, sw, tw);
    int sy = fsf_sample_coord(y, sh, th);
    float4 sraw = fsf_read_raw(src_bytes, src_rb, sx, sy);
    float fg_a = fsf_clamp01(sraw.w);
    float g = d_glow[idx];
    if (clip_to_alpha) g *= fg_a;
    g = fsf_sanitize_nonneg(fsf_finite(g));
    float4 outp;
    if (flare_only) {
        float m = fsf_clamp01(g);
        outp = make_float4(fr * m, fg * m, fb * m, m);
    } else {
        float4 base = fsf_base_pixel(fsf_read_premul(sraw, src_unpremul));
        outp = fsf_blend(base, fr, fg, fb, fsf_clamp01(g), blend_mode, clip_to_alpha);
    }
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_rb) + x;
    *dp = fsf_write_convert(outp, dst_premul);
}

} // extern "C"
)CUDA";

enum CudaKernelIdx { K_PASS = 0, K_EXTRACT, K_COMPOSE, K_COUNT };

// Host-side normalization identical to render_fs_flare.
struct NormParams {
    float radius = 0.0f;
    float intensity = 0.0f;
    float th = 0.0f;
    float denom = 1.0f;
    float fr = 0.0f, fg = 0.0f, fb = 0.0f;
    int blend_mode = 1; // BlendMode::Screen
    bool clip_to_alpha = false;
    bool flare_only = false;
};

NormParams normalize_params(const animecomp::FsFlareParams& p) {
    auto finite_or = [](float v, float fb) { return std::isfinite(v) ? v : fb; };
    NormParams n;
    n.radius = finite_or(p.radius, 0.0f);
    n.intensity = finite_or(p.intensity, 0.0f);
    n.th = animecomp::clamp01(finite_or(p.threshold, 0.0f));
    n.denom = std::max(1e-4f, 1.0f - n.th);
    n.fr = animecomp::sanitize_nonneg(finite_or(p.flare_r, 0.0f) * n.intensity);
    n.fg = animecomp::sanitize_nonneg(finite_or(p.flare_g, 0.0f) * n.intensity);
    n.fb = animecomp::sanitize_nonneg(finite_or(p.flare_b, 0.0f) * n.intensity);
    n.blend_mode = int(p.blend_mode);
    n.clip_to_alpha = p.clip_to_alpha;
    n.flare_only = p.flare_only;
    return n;
}

// Try the native CUDA path. False on any failure.
bool try_cuda_render(void* stream, OFX::Image* src, OFX::Image* dst,
                     int tw, int th, const NormParams& np) {
    namespace cu = animecomp::ofx::cuda;
    if (!cu::is_available()) return false;
    void* ctx = nullptr;
    int dev = -1;
    if (!cu::get_current_ctx_and_dev(ctx, dev)) return false;
    static const char* kNames[K_COUNT] = {"fsf_passthrough_or_zero", "fsf_extract_hl", "fsf_compose_write"};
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
    const unsigned gx = unsigned((tw + 15) / 16), gy = unsigned((th + 15) / 16);

    if (np.radius <= 0.0f || np.intensity <= 0.0f) {
        int fo = np.flare_only ? 1 : 0;
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul,
                     (void*)&dst_bytes, &dst_rb, &dst_premul, &tw, &th, &fo};
        return cu::launch(mod->funcs[K_PASS], gx, gy, 1, 16, 16, 1, stream, a);
    }

    const size_t n = size_t(tw) * size_t(th);
    void* d_hl = cu::ensure_bytes(*slot, stream, 0, n * sizeof(float));
    void* d_glow = cu::ensure_bytes(*slot, stream, 1, n * sizeof(float));
    void* d_tmp = cu::ensure_bytes(*slot, stream, 2, n * sizeof(float));
    if (!d_hl || !d_glow || !d_tmp) return false;

    {
        float thr = np.th, denom = np.denom;
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul,
                     &d_hl, &tw, &th, &thr, &denom};
        if (!cu::launch(mod->funcs[K_EXTRACT], gx, gy, 1, 16, 16, 1, stream, a)) return false;
    }

    const float r = std::max(0.5f, np.radius * 0.5f);
    if (!cu::gaussian_blur_1ch(ctx, dev, stream, d_hl, d_glow, tw, th, r, *slot, 2, 3, 0.5f, 0)) return false;
    if (!cu::gaussian_blur_1ch(ctx, dev, stream, d_hl, d_glow, tw, th, 2.0f * r, *slot, 2, 3, 0.3f, 1)) return false;
    if (!cu::gaussian_blur_1ch(ctx, dev, stream, d_hl, d_glow, tw, th, 4.0f * r, *slot, 2, 3, 0.2f, 1)) return false;

    {
        float fr = np.fr, fg = np.fg, fb = np.fb;
        int bm = np.blend_mode, clip = np.clip_to_alpha ? 1 : 0, fo = np.flare_only ? 1 : 0;
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul,
                     &d_glow, (void*)&dst_bytes, &dst_rb, &dst_premul,
                     &tw, &th, &fr, &fg, &fb, &bm, &clip, &fo};
        if (!cu::launch(mod->funcs[K_COMPOSE], gx, gy, 1, 16, 16, 1, stream, a)) return false;
    }
    return true;
}

// Read one float OFX image from a staged host buffer into a premul
// ImageRGBA at target size (proportional clamped sampling).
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

// Staged CPU fallback for GPU-resident images when CUDA fails.
bool cpu_fallback_from_device(void* stream, OFX::Image* src, OFX::Image* dst,
                              int tw, int th, const animecomp::FsFlareParams& params) {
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
    staged_read(src_host.data(), src_rb, sw, sh, src_premul, fg, tw, th);

    animecomp::ImageRGBA out;
    animecomp::render_fs_flare(fg, out, params);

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

class FsFlareEffect : public OFX::ImageEffect {
public:
    explicit FsFlareEffect(OfxImageEffectHandle handle) : OFX::ImageEffect(handle) {
        m_radius = fetchDoubleParam("radius");
        m_intensity = fetchDoubleParam("intensity");
        m_threshold = fetchDoubleParam("threshold");
        m_flareColor = fetchRGBParam("flareColor");
        m_blendMode = fetchChoiceParam("blendMode");
        m_clipToAlpha = fetchBooleanParam("clipToAlpha");
        m_flareOnly = fetchBooleanParam("flareOnly");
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
        int th = std::max(0, db.y2 - db.y1);
        if (tw <= 0 || th <= 0) { delete src; delete dst; return; }

        animecomp::FsFlareParams params;
        double v = 0.0; bool bv = false;
        if (m_radius) { m_radius->getValueAtTime(time, v); params.radius = float(v); }
        if (m_intensity) { m_intensity->getValueAtTime(time, v); params.intensity = float(v); }
        if (m_threshold) { m_threshold->getValueAtTime(time, v); params.threshold = float(v); }
        if (m_flareColor) { double r=1.0,g=0.95,b=0.85; m_flareColor->getValueAtTime(time, r, g, b); params.flare_r=float(r); params.flare_g=float(g); params.flare_b=float(b); }
        int blend_idx = 0;
        if (m_blendMode) m_blendMode->getValueAtTime(time, blend_idx);
        // OFX choice order: Screen(0), Add(1), Normal(2) — mapped faithfully.
        if (blend_idx == 1) params.blend_mode = animecomp::BlendMode::Add;
        else if (blend_idx == 2) params.blend_mode = animecomp::BlendMode::Normal;
        else params.blend_mode = animecomp::BlendMode::Screen;
        if (m_clipToAlpha) { m_clipToAlpha->getValueAtTime(time, bv); params.clip_to_alpha = bv; }
        if (m_flareOnly) { m_flareOnly->getValueAtTime(time, bv); params.flare_only = bv; }

        const bool float_rgba = (src->getPixelDepth() == OFX::eBitDepthFloat &&
                                 dst->getPixelDepth() == OFX::eBitDepthFloat &&
                                 src->getPixelComponentCount() == 4 &&
                                 dst->getPixelComponentCount() == 4);
        if (args.isEnabledCudaRender && float_rgba) {
            NormParams np = normalize_params(params);
            if (!try_cuda_render(args.pCudaStream, src, dst, tw, th, np)) {
                (void)cpu_fallback_from_device(args.pCudaStream, src, dst, tw, th, params);
            }
            delete src; delete dst;
            return;
        }

        // CPU path with reusable per-thread workspaces.
        thread_local animecomp::ImageRGBA fg;
        thread_local animecomp::ImageRGBA out;
        read_image_as_premul_into(src, fg, tw, th);
        animecomp::render_fs_flare(fg, out, params);
        write_image_ofx_fast(dst, out, tw, th);
        delete src; delete dst;
    }

private:
    OFX::DoubleParam* m_radius = nullptr;
    OFX::DoubleParam* m_intensity = nullptr;
    OFX::DoubleParam* m_threshold = nullptr;
    OFX::RGBParam* m_flareColor = nullptr;
    OFX::ChoiceParam* m_blendMode = nullptr;
    OFX::BooleanParam* m_clipToAlpha = nullptr;
    OFX::BooleanParam* m_flareOnly = nullptr;
};

class FsFlareFactory : public OFX::PluginFactoryHelper<FsFlareFactory> {
public:
    FsFlareFactory() : OFX::PluginFactoryHelper<FsFlareFactory>(kPluginId, 1, 0) {}
    void describe(OFX::ImageEffectDescriptor& desc) override {
        desc.setLabel(kPluginLabel);
        desc.setPluginGrouping(kPluginGroup);
        desc.setPluginDescription("AC FsFlare: anime translucent glow bloomed from a luma-thresholded mask.");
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
            p->setLabel(label); p->setScriptName(name); p->setDefault(def);
            p->setRange(lo, hi); p->setDisplayRange(lo, hi);
            p->setDoubleType(OFX::eDoubleTypeScale); p->setEnabled(true);
        };

        defineDouble("radius", "Radius", 16.0, 0.0, 200.0);
        defineDouble("intensity", "Intensity", 1.0, 0.0, 5.0);
        defineDouble("threshold", "Threshold", 0.5, 0.0, 1.0);

        OFX::RGBParamDescriptor* fc = desc.defineRGBParam("flareColor");
        fc->setLabel("Flare Color"); fc->setScriptName("flareColor");
        fc->setDefault(1.0, 0.95, 0.85);
        fc->setRange(0.0, 0.0, 0.0, 1.0, 1.0, 1.0); fc->setEnabled(true);

        OFX::ChoiceParamDescriptor* blend = desc.defineChoiceParam("blendMode");
        blend->setLabel("Blend Mode"); blend->setScriptName("blendMode");
        blend->appendOption("Screen"); blend->appendOption("Add"); blend->appendOption("Normal");
        blend->setDefault(0); blend->setEnabled(true);

        OFX::BooleanParamDescriptor* ct = desc.defineBooleanParam("clipToAlpha");
        ct->setLabel("Clip To Alpha"); ct->setScriptName("clipToAlpha"); ct->setDefault(false); ct->setEnabled(true);

        OFX::BooleanParamDescriptor* fo = desc.defineBooleanParam("flareOnly");
        fo->setLabel("Flare Only"); fo->setScriptName("flareOnly"); fo->setDefault(false); fo->setEnabled(true);
    }
    OFX::ImageEffect* createInstance(OfxImageEffectHandle handle, OFX::ContextEnum) override {
        return new FsFlareEffect(handle);
    }
};

} // namespace

OFX::PluginFactory* OFX_plugin_factory = new FsFlareFactory();

namespace OFX {
namespace Plugin {
void getPluginIDs(OFX::PluginFactoryArray& ids) { ids.push_back(OFX_plugin_factory); }
} // namespace Plugin
} // namespace OFX
