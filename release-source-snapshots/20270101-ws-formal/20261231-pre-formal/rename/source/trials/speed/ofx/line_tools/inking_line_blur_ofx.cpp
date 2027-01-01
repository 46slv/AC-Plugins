// AC InkingLineBlur - OFX 1.4 plugin (P1-5). See docs/contracts/p1-line-tools.md.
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
#include "animecomp/line_tools.h"

using namespace animecomp::ofx;

namespace {

const char* kPluginId = "com.46slv.ac.inkinglineblur";
const char* kPluginLabel = "AC InkingLineBlur";
const char* kPluginGroup = "AC";
const char* kCudaKey = "inkinglineblur_v1";

// Kernels mirror render_inking_line_blur after the OFX premul read.
const char* kCudaSource = R"CUDA(
extern "C" {

__device__ __forceinline__ float ilb_finite(float v) { return isfinite(v) ? v : 0.0f; }
__device__ __forceinline__ float ilb_clamp01(float v) {
    v = ilb_finite(v);
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}
__device__ __forceinline__ float ilb_max0fin(float v) { v = ilb_finite(v); return v > 0.0f ? v : 0.0f; }

__device__ __forceinline__ int ilb_sample_coord(int i, int src_n, int dst_n) {
    int s = (src_n == dst_n) ? i : int((long long)i * src_n / (dst_n > 0 ? dst_n : 1));
    return s < 0 ? 0 : (s >= src_n ? src_n - 1 : s);
}

__device__ __forceinline__ float4 ilb_read_raw(const char* bytes, int rb, int x, int y) {
    return *(reinterpret_cast<const float4*>(bytes + (long long)y * rb) + x);
}

// OFX premul read pixel (may carry negative RGB; sanitized by the core step).
__device__ __forceinline__ float4 ilb_read_premul(float4 s, int unpremul) {
    float pa = ilb_clamp01(s.w);
    if (pa <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (unpremul) {
        return make_float4(ilb_finite(s.x) * pa, ilb_finite(s.y) * pa, ilb_finite(s.z) * pa, pa);
    }
    return make_float4(ilb_finite(s.x), ilb_finite(s.y), ilb_finite(s.z), pa);
}

// Core sanitized premul pixel.
__device__ __forceinline__ float4 ilb_sanitize(float4 pm_read) {
    float a = ilb_clamp01(pm_read.w);
    if (a <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return make_float4(ilb_max0fin(pm_read.x), ilb_max0fin(pm_read.y), ilb_max0fin(pm_read.z), a);
}

// write_image_ofx float conversion (premul -> stored pixel).
__device__ __forceinline__ float4 ilb_write_convert(float4 p, int dst_premul) {
    float oa = ilb_clamp01(p.w);
    float orr, og, ob;
    if (dst_premul) {
        if (oa <= 0.0f) { orr = og = ob = 0.0f; }
        else {
            orr = fminf(ilb_finite(p.x), oa);
            og = fminf(ilb_finite(p.y), oa);
            ob = fminf(ilb_finite(p.z), oa);
        }
    } else {
        if (oa <= 1e-7f) { orr = og = ob = 0.0f; oa = 0.0f; }
        else {
            float inv = 1.0f / oa;
            orr = ilb_clamp01(ilb_finite(p.x) * inv);
            og = ilb_clamp01(ilb_finite(p.y) * inv);
            ob = ilb_clamp01(ilb_finite(p.z) * inv);
        }
    }
    return make_float4(orr, og, ob, oa);
}

// blend_over_premul Normal with preserved alpha and opacity 1.
__device__ __forceinline__ float4 ilb_blend_normal(float4 base, float fx_r, float fx_g, float fx_b, float fx_mask) {
    float a_base = ilb_clamp01(base.w);
    float sr = 0.0f, sg = 0.0f, sb = 0.0f;
    if (a_base > 1e-7f) {
        float inv = 1.0f / a_base;
        sr = ilb_finite(base.x) * inv; sg = ilb_finite(base.y) * inv; sb = ilb_finite(base.z) * inv;
    }
    float fr = ilb_max0fin(fx_r), fg = ilb_max0fin(fx_g), fb = ilb_max0fin(fx_b);
    float t = ilb_clamp01(fx_mask);
    float out_a = a_base;
    if (out_a <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float mr = sr * (1.0f - t) + fr * t;
    float mg = sg * (1.0f - t) + fg * t;
    float mb = sb * (1.0f - t) + fb * t;
    return make_float4(ilb_max0fin(mr) * out_a, ilb_max0fin(mg) * out_a, ilb_max0fin(mb) * out_a, out_a);
}

__global__ void ilb_passthrough(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                                char* __restrict__ dst_bytes, int dst_rb, int dst_premul,
                                int tw, int th_img) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    int sx = ilb_sample_coord(x, sw, tw);
    int sy = ilb_sample_coord(y, sh, th_img);
    float4 pm = ilb_sanitize(ilb_read_premul(ilb_read_raw(src_bytes, src_rb, sx, sy), src_unpremul));
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_rb) + x;
    *dp = ilb_write_convert(pm, dst_premul);
}

__global__ void ilb_extract_mask(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                                 float* __restrict__ d_mask, int tw, int th_img,
                                 float ir, float ig, float ib, float tol) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    int sx = ilb_sample_coord(x, sw, tw);
    int sy = ilb_sample_coord(y, sh, th_img);
    float4 pm = ilb_read_premul(ilb_read_raw(src_bytes, src_rb, sx, sy), src_unpremul);
    float pa = ilb_clamp01(pm.w);
    float sta = (pa <= 1e-7f) ? 0.0f : pa;
    float m = 0.0f;
    if (sta > 0.0f) {
        float inv = 1.0f / pa;
        float sr = ilb_finite(pm.x) * inv;
        float sg = ilb_finite(pm.y) * inv;
        float sb = ilb_finite(pm.z) * inv;
        float d = fmaxf(fabsf(sr - ir), fmaxf(fabsf(sg - ig), fabsf(sb - ib)));
        if (d <= tol) m = sta;
    }
    d_mask[(size_t)y * tw + x] = m;
}

__global__ void ilb_morph_pass(const float* __restrict__ d_in, float* __restrict__ d_out,
                               int tw, int th_img, int dilate) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    float best = 0.0f;
    bool first = true;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int nx = x + dx, ny = y + dy;
            float v = 0.0f;
            if (nx >= 0 && nx < tw && ny >= 0 && ny < th_img)
                v = d_in[(size_t)ny * tw + nx];
            if (first) { best = v; first = false; }
            else best = dilate ? fmaxf(best, v) : fminf(best, v);
        }
    }
    d_out[(size_t)y * tw + x] = best;
}

__global__ void ilb_compose_write(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                                  const float* __restrict__ d_final,
                                  char* __restrict__ dst_bytes, int dst_rb, int dst_premul,
                                  int tw, int th_img, float hyp, float exponent,
                                  float lc_r, float lc_g, float lc_b, int blend_with_original) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    size_t idx = (size_t)y * tw + x;
    int sx = ilb_sample_coord(x, sw, tw);
    int sy = ilb_sample_coord(y, sh, th_img);
    float4 sraw = ilb_read_raw(src_bytes, src_rb, sx, sy);
    float pa = ilb_clamp01(sraw.w);
    float fg_a = (pa <= 1e-7f) ? 0.0f : pa;
    float bv = d_final[idx];
    if (hyp != 0.0f) {
        float v = ilb_clamp01(bv);
        bv = (v <= 0.0f) ? 0.0f : powf(v, exponent);
    }
    float m = ilb_clamp01(bv) * fg_a;
    float4 outp;
    if (blend_with_original) {
        float4 base = ilb_sanitize(ilb_read_premul(sraw, src_unpremul));
        outp = ilb_blend_normal(base, lc_r, lc_g, lc_b, m);
    } else {
        outp = make_float4(lc_r * m, lc_g * m, lc_b * m, m);
    }
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_rb) + x;
    *dp = ilb_write_convert(outp, dst_premul);
}

} // extern "C"
)CUDA";

enum CudaKernelIdx { K_PASS = 0, K_EXTRACT, K_MORPH, K_COMPOSE, K_COUNT };

// Host-side normalization identical to render_inking_line_blur.
struct NormParams {
    float blur_radius = 0.0f;
    int min_max = 0;
    float tol = 0.0f;
    float ir = 0.0f, ig = 0.0f, ib = 0.0f;
    float hyp = 0.0f;
    float exponent = 0.0f;
    float lc_r = 0.0f, lc_g = 0.0f, lc_b = 0.0f;
    bool blend_with_original = true;
};

NormParams normalize_params(const animecomp::InkingLineBlurParams& p) {
    auto finite_or = [](float v, float fb) { return std::isfinite(v) ? v : fb; };
    NormParams n;
    n.blur_radius = finite_or(p.blur_radius, 0.0f);
    n.min_max = std::clamp(p.min_max, -10, 10);
    n.tol = std::max(0.0f, finite_or(p.color_tolerance, 0.0f));
    n.ir = finite_or(p.inking_r, 0.0f);
    n.ig = finite_or(p.inking_g, 0.0f);
    n.ib = finite_or(p.inking_b, 0.0f);
    n.hyp = finite_or(p.hyperbolic, 0.0f);
    n.exponent = n.hyp > 0.0f ? (1.0f / (1.0f + n.hyp * 0.25f)) : (1.0f + (-n.hyp) * 0.25f);
    n.lc_r = animecomp::sanitize_nonneg(finite_or(p.use_custom_color ? p.custom_r : p.inking_r, 0.0f));
    n.lc_g = animecomp::sanitize_nonneg(finite_or(p.use_custom_color ? p.custom_g : p.inking_g, 0.0f));
    n.lc_b = animecomp::sanitize_nonneg(finite_or(p.use_custom_color ? p.custom_b : p.inking_b, 0.0f));
    n.blend_with_original = p.blend_with_original;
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
    static const char* kNames[K_COUNT] = {"ilb_passthrough", "ilb_extract_mask", "ilb_morph_pass", "ilb_compose_write"};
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

    if (np.blur_radius <= 0.0f && np.min_max == 0 && np.blend_with_original) {
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul,
                     (void*)&dst_bytes, &dst_rb, &dst_premul, &tw, &th_img};
        return cu::launch(mod->funcs[K_PASS], gx, gy, 1, 16, 16, 1, stream, a);
    }

    const size_t n = size_t(tw) * size_t(th_img);
    void* d_mask_a = cu::ensure_bytes(*slot, stream, 0, n * sizeof(float));
    void* d_mask_b = cu::ensure_bytes(*slot, stream, 1, n * sizeof(float));
    void* d_blurred = cu::ensure_bytes(*slot, stream, 2, n * sizeof(float));
    void* d_tmp = cu::ensure_bytes(*slot, stream, 3, n * sizeof(float));
    if (!d_mask_a || !d_mask_b || !d_blurred || !d_tmp) return false;
    (void)d_tmp;

    {
        float ir = np.ir, ig = np.ig, ib = np.ib, tol = np.tol;
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul,
                     &d_mask_a, &tw, &th_img, &ir, &ig, &ib, &tol};
        if (!cu::launch(mod->funcs[K_EXTRACT], gx, gy, 1, 16, 16, 1, stream, a)) return false;
    }

    void* d_cur = d_mask_a;
    void* d_nxt = d_mask_b;
    const int reps = std::abs(np.min_max);
    const int dilate = np.min_max > 0 ? 1 : 0;
    for (int k = 0; k < reps; ++k) {
        void* a[] = {&d_cur, &d_nxt, &tw, &th_img, (void*)&dilate};
        if (!cu::launch(mod->funcs[K_MORPH], gx, gy, 1, 16, 16, 1, stream, a)) return false;
        void* tmp = d_cur; d_cur = d_nxt; d_nxt = tmp;
    }

    void* d_final = d_cur;
    if (np.blur_radius > 0.0f) {
        float sigma = std::max(0.5f, np.blur_radius * 0.5f);
        if (!cu::gaussian_blur_1ch(ctx, dev, stream, d_cur, d_blurred, tw, th_img, sigma, *slot, 3, 4, 1.0f, 0)) return false;
        d_final = d_blurred;
    }

    {
        float hyp = np.hyp, exponent = np.exponent;
        float lc_r = np.lc_r, lc_g = np.lc_g, lc_b = np.lc_b;
        int blend = np.blend_with_original ? 1 : 0;
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul,
                     &d_final, (void*)&dst_bytes, &dst_rb, &dst_premul,
                     &tw, &th_img, &hyp, &exponent, &lc_r, &lc_g, &lc_b, &blend};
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
                              int tw, int th_img, const animecomp::InkingLineBlurParams& params) {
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
    animecomp::render_inking_line_blur(fg, out, params);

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

class InkingLineBlurEffect : public OFX::ImageEffect {
public:
    explicit InkingLineBlurEffect(OfxImageEffectHandle handle) : OFX::ImageEffect(handle) {
        m_inkingColor = fetchRGBParam("inkingColor");
        m_colorTolerance = fetchDoubleParam("colorTolerance");
        m_minMax = fetchIntParam("minMax");
        m_blurRadius = fetchDoubleParam("blurRadius");
        m_hyperbolic = fetchDoubleParam("hyperbolic");
        m_useCustomColor = fetchBooleanParam("useCustomColor");
        m_customColor = fetchRGBParam("customColor");
        m_blendWithOriginal = fetchBooleanParam("blendWithOriginal");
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

        animecomp::InkingLineBlurParams params;
        double v = 0.0;
        if (m_inkingColor) { double rr=0.0, rg=0.0, rb=0.0; m_inkingColor->getValueAtTime(time, rr, rg, rb); params.inking_r=float(rr); params.inking_g=float(rg); params.inking_b=float(rb); }
        if (m_colorTolerance) { m_colorTolerance->getValueAtTime(time, v); params.color_tolerance = float(v); }
        int iv = 0;
        if (m_minMax) m_minMax->getValueAtTime(time, iv); params.min_max = iv;
        if (m_blurRadius) { m_blurRadius->getValueAtTime(time, v); params.blur_radius = float(v); }
        if (m_hyperbolic) { m_hyperbolic->getValueAtTime(time, v); params.hyperbolic = float(v); }
        bool bv = false;
        if (m_useCustomColor) m_useCustomColor->getValueAtTime(time, bv); params.use_custom_color = bv;
        if (m_customColor) { double rr=0.2, rg=0.2, rb=0.2; m_customColor->getValueAtTime(time, rr, rg, rb); params.custom_r=float(rr); params.custom_g=float(rg); params.custom_b=float(rb); }
        bv = true;
        if (m_blendWithOriginal) m_blendWithOriginal->getValueAtTime(time, bv); params.blend_with_original = bv;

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
        animecomp::render_inking_line_blur(fg, out, params);
        write_image_ofx_fast(dst, out, tw, th_img);
        delete src; delete dst;
    }

private:
    OFX::RGBParam* m_inkingColor = nullptr;
    OFX::DoubleParam* m_colorTolerance = nullptr;
    OFX::IntParam* m_minMax = nullptr;
    OFX::DoubleParam* m_blurRadius = nullptr;
    OFX::DoubleParam* m_hyperbolic = nullptr;
    OFX::BooleanParam* m_useCustomColor = nullptr;
    OFX::RGBParam* m_customColor = nullptr;
    OFX::BooleanParam* m_blendWithOriginal = nullptr;
};

class InkingLineBlurFactory : public OFX::PluginFactoryHelper<InkingLineBlurFactory> {
public:
    InkingLineBlurFactory() : OFX::PluginFactoryHelper<InkingLineBlurFactory>(kPluginId, 1, 0) {}
    void describe(OFX::ImageEffectDescriptor& desc) override {
        desc.setLabel(kPluginLabel);
        desc.setPluginGrouping(kPluginGroup);
        desc.setPluginDescription("AC InkingLineBlur: softens detected ink lines by blurred line mask.");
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
        auto defineRGB = [&](const char* name, const char* label, double r, double g, double b) {
            OFX::RGBParamDescriptor* p = desc.defineRGBParam(name);
            p->setLabel(label); p->setScriptName(name); p->setDefault(r, g, b);
            p->setRange(0.0, 0.0, 0.0, 1.0, 1.0, 1.0); p->setEnabled(true);
        };
        auto defineBool = [&](const char* name, const char* label, bool def) {
            OFX::BooleanParamDescriptor* p = desc.defineBooleanParam(name);
            p->setLabel(label); p->setScriptName(name); p->setDefault(def); p->setEnabled(true);
        };

        defineRGB("inkingColor", "Inking Color", 0.0, 0.0, 0.0);
        defineDouble("colorTolerance", "Color Tolerance", 0.08, 0.0, 1.0);
        OFX::IntParamDescriptor* mm = desc.defineIntParam("minMax");
        mm->setLabel("Min/Max"); mm->setScriptName("minMax"); mm->setDefault(0);
        mm->setRange(-10, 10); mm->setDisplayRange(-10, 10); mm->setEnabled(true);
        defineDouble("blurRadius", "Blur Radius", 4.0, 0.0, 100.0);
        defineDouble("hyperbolic", "Hyperbolic", 0.0, -10.0, 10.0);
        defineBool("useCustomColor", "Use Custom Color", false);
        defineRGB("customColor", "Custom Color", 0.2, 0.2, 0.2);
        defineBool("blendWithOriginal", "Blend With Original", true);
    }
    OFX::ImageEffect* createInstance(OfxImageEffectHandle handle, OFX::ContextEnum) override {
        return new InkingLineBlurEffect(handle);
    }
};

} // namespace

OFX::PluginFactory* OFX_plugin_factory = new InkingLineBlurFactory();

namespace OFX {
namespace Plugin {
void getPluginIDs(OFX::PluginFactoryArray& ids) { ids.push_back(OFX_plugin_factory); }
} // namespace Plugin
} // namespace OFX
