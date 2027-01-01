// AC Outline - OFX 1.4 plugin (P1-11). See docs/contracts/p1-outline-emboss.md.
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
#include "animecomp/outline_emboss.h"

using namespace animecomp::ofx;

namespace {

const char* kPluginId = "com.46slv.ac.outline";
const char* kPluginLabel = "AC Outline";
const char* kPluginGroup = "AC";
const char* kCudaKey = "outline_v1";

// Kernels mirror render_outline after the OFX premul read: alpha plane,
// separable sliding extremes (clipped windows, exact extrema), fused
// vertical pass + edge, shared-library softness blur, exact compose.
const char* kCudaSource = R"CUDA(
extern "C" {

__device__ __forceinline__ float ol_finite(float v) { return isfinite(v) ? v : 0.0f; }
__device__ __forceinline__ float ol_clamp01(float v) {
    v = ol_finite(v);
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}
__device__ __forceinline__ float ol_max0fin(float v) { v = ol_finite(v); return v > 0.0f ? v : 0.0f; }

__device__ __forceinline__ int ol_sample_coord(int i, int src_n, int dst_n) {
    int s = (src_n == dst_n) ? i : int((long long)i * src_n / (dst_n > 0 ? dst_n : 1));
    return s < 0 ? 0 : (s >= src_n ? src_n - 1 : s);
}

__device__ __forceinline__ float4 ol_read_raw(const char* bytes, int rb, int x, int y) {
    return *(reinterpret_cast<const float4*>(bytes + (long long)y * rb) + x);
}

// OFX premul read pixel (may carry negative RGB; sanitized by the core step).
__device__ __forceinline__ float4 ol_read_premul(float4 s, int unpremul) {
    float pa = ol_clamp01(s.w);
    if (pa <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (unpremul) {
        return make_float4(ol_finite(s.x) * pa, ol_finite(s.y) * pa, ol_finite(s.z) * pa, pa);
    }
    return make_float4(ol_finite(s.x), ol_finite(s.y), ol_finite(s.z), pa);
}

// Core sanitized premul pixel.
__device__ __forceinline__ float4 ol_sanitize(float4 pm_read) {
    float a = ol_clamp01(pm_read.w);
    if (a <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return make_float4(ol_max0fin(pm_read.x), ol_max0fin(pm_read.y), ol_max0fin(pm_read.z), a);
}

// write_image_ofx float conversion (premul -> stored pixel).
__device__ __forceinline__ float4 ol_write_convert(float4 p, int dst_premul) {
    float oa = ol_clamp01(p.w);
    float orr, og, ob;
    if (dst_premul) {
        if (oa <= 0.0f) { orr = og = ob = 0.0f; }
        else {
            orr = fminf(ol_finite(p.x), oa);
            og = fminf(ol_finite(p.y), oa);
            ob = fminf(ol_finite(p.z), oa);
        }
    } else {
        if (oa <= 1e-7f) { orr = og = ob = 0.0f; oa = 0.0f; }
        else {
            float inv = 1.0f / oa;
            orr = ol_clamp01(ol_finite(p.x) * inv);
            og = ol_clamp01(ol_finite(p.y) * inv);
            ob = ol_clamp01(ol_finite(p.z) * inv);
        }
    }
    return make_float4(orr, og, ob, oa);
}

__global__ void ol_passthrough_or_zero(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                                       char* __restrict__ dst_bytes, int dst_rb, int dst_premul,
                                       int tw, int th_img, int outline_only) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_rb) + x;
    if (outline_only) { *dp = make_float4(0.0f, 0.0f, 0.0f, 0.0f); return; }
    int sx = ol_sample_coord(x, sw, tw);
    int sy = ol_sample_coord(y, sh, th_img);
    float4 pm = ol_sanitize(ol_read_premul(ol_read_raw(src_bytes, src_rb, sx, sy), src_unpremul));
    *dp = ol_write_convert(pm, dst_premul);
}

__global__ void ol_extract_alpha(const char* __restrict__ src_bytes, int src_rb, int sw, int sh,
                                 float* __restrict__ d_a, int tw, int th_img) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    int sx = ol_sample_coord(x, sw, tw);
    int sy = ol_sample_coord(y, sh, th_img);
    d_a[(size_t)y * tw + x] = ol_clamp01(ol_read_raw(src_bytes, src_rb, sx, sy).w);
}

// Horizontal sliding extreme over the clipped window [x-r, x+r].
__global__ void ol_extreme_h(const float* __restrict__ d_a, float* __restrict__ d_tmp_max,
                             float* __restrict__ d_tmp_min, int tw, int th_img, int r, int position) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    const float* row = d_a + (size_t)y * tw;
    int lo = x - r < 0 ? 0 : x - r;
    int hi = x + r >= tw ? tw - 1 : x + r;
    size_t idx = (size_t)y * tw + x;
    if (position != 1) {
        float best = row[lo];
        for (int i = lo + 1; i <= hi; ++i) best = fmaxf(best, row[i]);
        d_tmp_max[idx] = best;
    }
    if (position != 0) {
        float best = row[lo];
        for (int i = lo + 1; i <= hi; ++i) best = fminf(best, row[i]);
        d_tmp_min[idx] = best;
    }
}

// Vertical sliding extreme fused with edge computation.
__global__ void ol_extreme_v_edge(const float* __restrict__ d_a, const float* __restrict__ d_tmp_max,
                                  const float* __restrict__ d_tmp_min, float* __restrict__ d_edge,
                                  int tw, int th_img, int r, int position) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    int lo = y - r < 0 ? 0 : y - r;
    int hi = y + r >= th_img ? th_img - 1 : y + r;
    size_t idx = (size_t)y * tw + x;
    float dil = 0.0f, ero = 0.0f;
    if (position != 1) {
        float best = d_tmp_max[(size_t)lo * tw + x];
        for (int i = lo + 1; i <= hi; ++i) best = fmaxf(best, d_tmp_max[(size_t)i * tw + x]);
        dil = best;
    }
    if (position != 0) {
        float best = d_tmp_min[(size_t)lo * tw + x];
        for (int i = lo + 1; i <= hi; ++i) best = fminf(best, d_tmp_min[(size_t)i * tw + x]);
        ero = best;
    }
    float a = d_a[idx];
    float e = (position == 0) ? (dil - a) : (position == 1) ? (a - ero) : (dil - ero);
    d_edge[idx] = ol_clamp01(e);
}

__global__ void ol_compose_write(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                                 const float* __restrict__ d_a, const float* __restrict__ d_edge_in,
                                 char* __restrict__ dst_bytes, int dst_rb, int dst_premul,
                                 int tw, int th_img, float op01, float cr, float cg, float cb,
                                 int position, int outline_only, int do_soft) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    size_t idx = (size_t)y * tw + x;
    float ai = d_a[idx];
    float ev = d_edge_in[idx];
    if (do_soft) {
        ev = ol_clamp01(ev);
        if (position == 1) ev *= ai;
    }
    float m = ol_clamp01(ev * op01);
    float4 outp;
    if (outline_only) {
        outp = make_float4(cr * m, cg * m, cb * m, m);
    } else {
        int sx = ol_sample_coord(x, sw, tw);
        int sy = ol_sample_coord(y, sh, th_img);
        float4 base = ol_sanitize(ol_read_premul(ol_read_raw(src_bytes, src_rb, sx, sy), src_unpremul));
        if (position == 0) {
            float t = m * (1.0f - ai);
            outp = make_float4(ol_max0fin(base.x + cr * t),
                               ol_max0fin(base.y + cg * t),
                               ol_max0fin(base.z + cb * t),
                               ol_clamp01(ai + t));
        } else {
            float inv = 1.0f - m;
            outp = make_float4(ol_max0fin(cr * m + base.x * inv),
                               ol_max0fin(cg * m + base.y * inv),
                               ol_max0fin(cb * m + base.z * inv),
                               ol_clamp01(m + ai * inv));
        }
    }
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_rb) + x;
    *dp = ol_write_convert(outp, dst_premul);
}

} // extern "C"
)CUDA";

enum CudaKernelIdx { K_PASS = 0, K_ALPHA, K_EXTREME_H, K_EXTREME_V_EDGE, K_COMPOSE, K_COUNT };

// Host-side normalization identical to render_outline.
struct NormParams {
    int thickness = 0;
    float opacity = 0.0f;
    float op01 = 0.0f;
    int position = 0;
    float softness = 0.0f;
    int r = 1;
    float cr = 0.0f, cg = 0.0f, cb = 0.0f;
    bool outline_only = false;
};

NormParams normalize_params(const animecomp::OutlineParams& p) {
    auto finite_or = [](float v, float fb) { return std::isfinite(v) ? v : fb; };
    NormParams n;
    n.thickness = p.thickness;
    n.opacity = finite_or(p.opacity, 0.0f);
    n.op01 = animecomp::clamp01(n.opacity);
    n.position = std::clamp(p.position, 0, 2);
    n.softness = finite_or(p.softness, 0.0f);
    n.r = std::clamp(p.thickness, 1, 64);
    n.cr = animecomp::sanitize_nonneg(finite_or(p.color_r, 0.0f));
    n.cg = animecomp::sanitize_nonneg(finite_or(p.color_g, 0.0f));
    n.cb = animecomp::sanitize_nonneg(finite_or(p.color_b, 0.0f));
    n.outline_only = p.outline_only;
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
    static const char* kNames[K_COUNT] = {"ol_passthrough_or_zero", "ol_extract_alpha", "ol_extreme_h",
                                          "ol_extreme_v_edge", "ol_compose_write"};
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

    if (np.thickness <= 0 || np.opacity <= 0.0f) {
        int oo = np.outline_only ? 1 : 0;
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul,
                     (void*)&dst_bytes, &dst_rb, &dst_premul, &tw, &th_img, &oo};
        return cu::launch(mod->funcs[K_PASS], gx, gy, 1, 16, 16, 1, stream, a);
    }

    const size_t n = size_t(tw) * size_t(th_img);
    void* d_a = cu::ensure_bytes(*slot, stream, 0, n * sizeof(float));
    void* d_tmp_max = (np.position != 1) ? cu::ensure_bytes(*slot, stream, 1, n * sizeof(float)) : nullptr;
    void* d_tmp_min = (np.position != 0) ? cu::ensure_bytes(*slot, stream, 2, n * sizeof(float)) : nullptr;
    void* d_edge = cu::ensure_bytes(*slot, stream, 3, n * sizeof(float));
    void* d_blurred = nullptr;
    if (np.softness > 0.0f) {
        d_blurred = cu::ensure_bytes(*slot, stream, 4, n * sizeof(float));
    }
    if (!d_a || !d_edge) return false;
    if (np.position != 1 && !d_tmp_max) return false;
    if (np.position != 0 && !d_tmp_min) return false;
    if (np.softness > 0.0f && !d_blurred) return false;

    {
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &d_a, &tw, &th_img};
        if (!cu::launch(mod->funcs[K_ALPHA], gx, gy, 1, 16, 16, 1, stream, a)) return false;
    }
    {
        int r = np.r, position = np.position;
        void* a[] = {&d_a, &d_tmp_max, &d_tmp_min, &tw, &th_img, &r, &position};
        if (!cu::launch(mod->funcs[K_EXTREME_H], gx, gy, 1, 16, 16, 1, stream, a)) return false;
    }
    {
        int r = np.r, position = np.position;
        void* a[] = {&d_a, &d_tmp_max, &d_tmp_min, &d_edge, &tw, &th_img, &r, &position};
        if (!cu::launch(mod->funcs[K_EXTREME_V_EDGE], gx, gy, 1, 16, 16, 1, stream, a)) return false;
    }

    void* d_final = d_edge;
    if (np.softness > 0.0f) {
        float sigma = std::max(0.5f, np.softness * 0.5f);
        if (!cu::gaussian_blur_1ch(ctx, dev, stream, d_edge, d_blurred, tw, th_img, sigma, *slot, 5, 6, 1.0f, 0)) return false;
        d_final = d_blurred;
    }

    {
        float op01 = np.op01, cr = np.cr, cg = np.cg, cb = np.cb;
        int position = np.position, oo = np.outline_only ? 1 : 0;
        int do_soft = np.softness > 0.0f ? 1 : 0;
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul,
                     &d_a, &d_final, (void*)&dst_bytes, &dst_rb, &dst_premul,
                     &tw, &th_img, &op01, &cr, &cg, &cb, &position, &oo, &do_soft};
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
                              int tw, int th_img, const animecomp::OutlineParams& params) {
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
    animecomp::render_outline(fg, out, params);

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

class OutlineEffect : public OFX::ImageEffect {
public:
    explicit OutlineEffect(OfxImageEffectHandle handle) : OFX::ImageEffect(handle) {
        m_thickness = fetchIntParam("thickness");
        m_position = fetchChoiceParam("position");
        m_softness = fetchDoubleParam("softness");
        m_color = fetchRGBParam("outlineColor");
        m_opacity = fetchDoubleParam("opacity");
        m_outlineOnly = fetchBooleanParam("outlineOnly");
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

        animecomp::OutlineParams params;
        double v = 0.0;
        int iv = 2;
        if (m_thickness) m_thickness->getValueAtTime(time, iv); params.thickness = iv;
        iv = 0;
        if (m_position) m_position->getValueAtTime(time, iv); params.position = iv;
        if (m_softness) { m_softness->getValueAtTime(time, v); params.softness = float(v); }
        if (m_opacity) { m_opacity->getValueAtTime(time, v); params.opacity = float(v); }
        if (m_color) {
            double rr = 0.0, rg = 0.0, rb = 0.0;
            m_color->getValueAtTime(time, rr, rg, rb);
            params.color_r = float(rr); params.color_g = float(rg); params.color_b = float(rb);
        }
        bool oo = false;
        if (m_outlineOnly) m_outlineOnly->getValueAtTime(time, oo);
        params.outline_only = oo;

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
        animecomp::render_outline(fg, out, params);
        write_image_ofx_fast(dst, out, tw, th_img);
        delete src; delete dst;
    }

private:
    OFX::IntParam* m_thickness = nullptr;
    OFX::ChoiceParam* m_position = nullptr;
    OFX::DoubleParam* m_softness = nullptr;
    OFX::RGBParam* m_color = nullptr;
    OFX::DoubleParam* m_opacity = nullptr;
    OFX::BooleanParam* m_outlineOnly = nullptr;
};

class OutlineFactory : public OFX::PluginFactoryHelper<OutlineFactory> {
public:
    OutlineFactory() : OFX::PluginFactoryHelper<OutlineFactory>(kPluginId, 1, 0) {}
    void describe(OFX::ImageEffectDescriptor& desc) override {
        desc.setLabel(kPluginLabel);
        desc.setPluginGrouping(kPluginGroup);
        desc.setPluginDescription("AC Outline: alpha dilation/erosion outline (Outer/Inner/Center).");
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

        OFX::IntParamDescriptor* thick = desc.defineIntParam("thickness");
        thick->setLabel("Thickness"); thick->setScriptName("thickness"); thick->setDefault(2);
        thick->setRange(0, 64); thick->setDisplayRange(0, 64); thick->setEnabled(true);
        OFX::ChoiceParamDescriptor* pos = desc.defineChoiceParam("position");
        pos->setLabel("Position"); pos->setScriptName("position");
        pos->appendOption("Outer"); pos->appendOption("Inner"); pos->appendOption("Center");
        pos->setDefault(0); pos->setEnabled(true);
        OFX::DoubleParamDescriptor* soft = desc.defineDoubleParam("softness");
        soft->setLabel("Softness"); soft->setScriptName("softness"); soft->setDefault(0.0);
        soft->setRange(0.0, 32.0); soft->setDisplayRange(0.0, 32.0);
        soft->setDoubleType(OFX::eDoubleTypeScale); soft->setEnabled(true);
        OFX::RGBParamDescriptor* col = desc.defineRGBParam("outlineColor");
        col->setLabel("Outline Color"); col->setScriptName("outlineColor");
        col->setDefault(0.0, 0.0, 0.0);
        col->setRange(0.0, 0.0, 0.0, 1.0, 1.0, 1.0); col->setEnabled(true);
        OFX::DoubleParamDescriptor* op = desc.defineDoubleParam("opacity");
        op->setLabel("Opacity"); op->setScriptName("opacity"); op->setDefault(1.0);
        op->setRange(0.0, 1.0); op->setDisplayRange(0.0, 1.0);
        op->setDoubleType(OFX::eDoubleTypeScale); op->setEnabled(true);
        OFX::BooleanParamDescriptor* oo = desc.defineBooleanParam("outlineOnly");
        oo->setLabel("Outline Only"); oo->setScriptName("outlineOnly");
        oo->setDefault(false); oo->setEnabled(true);
    }
    OFX::ImageEffect* createInstance(OfxImageEffectHandle handle, OFX::ContextEnum) override {
        return new OutlineEffect(handle);
    }
};

} // namespace

OFX::PluginFactory* OFX_plugin_factory = new OutlineFactory();

namespace OFX {
namespace Plugin {
void getPluginIDs(OFX::PluginFactoryArray& ids) { ids.push_back(OFX_plugin_factory); }
} // namespace Plugin
} // namespace OFX
