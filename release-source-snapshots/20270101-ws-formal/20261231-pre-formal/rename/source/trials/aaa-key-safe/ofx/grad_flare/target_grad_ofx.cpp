// AC TargetGrad - OFX 1.4 plugin (P1-7). See docs/contracts/p1-grad-flare.md.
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
#include "animecomp/grad_flare.h"

using namespace animecomp::ofx;

namespace {

const char* kPluginId = "com.46slv.ac.targetgrad";
const char* kPluginLabel = "AC TargetGrad";
const char* kPluginGroup = "AC";
const char* kCudaKey = "targetgrad_v1";

// Single kernel mirroring render_target_grad after the OFX premul read
// (zero scratch): sanitized base, one straight computation when targeted,
// linear/radial gradient with optional pow, exact blend + write clamping.
const char* kCudaSource = R"CUDA(
extern "C" {

__device__ __forceinline__ float tg_finite(float v) { return isfinite(v) ? v : 0.0f; }
__device__ __forceinline__ float tg_clamp01(float v) {
    v = tg_finite(v);
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}
__device__ __forceinline__ float tg_max0fin(float v) { v = tg_finite(v); return v > 0.0f ? v : 0.0f; }

__device__ __forceinline__ float4 tg_read_raw(const char* bytes, int rb, int x, int y) {
    return *(reinterpret_cast<const float4*>(bytes + (long long)y * rb) + x);
}

// OFX premul read pixel (may carry negative RGB; sanitized by the core step).
__device__ __forceinline__ float4 tg_read_premul(float4 s, int unpremul) {
    float pa = tg_clamp01(s.w);
    if (pa <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (unpremul) {
        return make_float4(tg_finite(s.x) * pa, tg_finite(s.y) * pa, tg_finite(s.z) * pa, pa);
    }
    return make_float4(tg_finite(s.x), tg_finite(s.y), tg_finite(s.z), pa);
}

// Core sanitized premul base pixel.
__device__ __forceinline__ float4 tg_base_pixel(float4 pm) {
    float a = tg_clamp01(pm.w);
    if (a <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return make_float4(tg_max0fin(pm.x), tg_max0fin(pm.y), tg_max0fin(pm.z), a);
}

// write_image_ofx float conversion (premul -> stored pixel).
__device__ __forceinline__ float4 tg_write_convert(float4 p, int dst_premul) {
    float oa = tg_clamp01(p.w);
    float orr, og, ob;
    if (dst_premul) {
        if (oa <= 0.0f) { orr = og = ob = 0.0f; }
        else {
            orr = fminf(tg_finite(p.x), oa);
            og = fminf(tg_finite(p.y), oa);
            ob = fminf(tg_finite(p.z), oa);
        }
    } else {
        if (oa <= 1e-7f) { orr = og = ob = 0.0f; oa = 0.0f; }
        else {
            float inv = 1.0f / oa;
            orr = tg_clamp01(tg_finite(p.x) * inv);
            og = tg_clamp01(tg_finite(p.y) * inv);
            ob = tg_clamp01(tg_finite(p.z) * inv);
        }
    }
    return make_float4(orr, og, ob, oa);
}

__device__ __forceinline__ int tg_sample_coord(int i, int src_n, int dst_n) {
    int s = (src_n == dst_n) ? i : int((long long)i * src_n / (dst_n > 0 ? dst_n : 1));
    return s < 0 ? 0 : (s >= src_n ? src_n - 1 : s);
}

// blend_over_premul with preserved alpha.
__device__ __forceinline__ float4 tg_blend(float4 base, float fx_r, float fx_g, float fx_b,
                                           float fx_mask, float opacity, int mode) {
    float a_base = tg_clamp01(base.w);
    float sr = 0.0f, sg = 0.0f, sb = 0.0f;
    if (a_base > 1e-7f) {
        float inv = 1.0f / a_base;
        sr = tg_finite(base.x) * inv; sg = tg_finite(base.y) * inv; sb = tg_finite(base.z) * inv;
    }
    float fr = tg_max0fin(fx_r), fg = tg_max0fin(fx_g), fb = tg_max0fin(fx_b);
    float t = tg_clamp01(fx_mask) * tg_clamp01(opacity);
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
    return make_float4(tg_max0fin(mr) * out_a, tg_max0fin(mg) * out_a, tg_max0fin(mb) * out_a, out_a);
}

__global__ void tg_render_kernel(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                                 char* __restrict__ dst_bytes, int dst_rb, int dst_premul,
                                 int tw, int th_img, int grad_mode, int target_all,
                                 float opacity_raw, float op01, float gamma, float tol,
                                 float sx, float sy, float dx, float dy, float len2, float radius,
                                 float inv_w, float inv_h,
                                 float tr, float tg, float tb,
                                 float sr0, float sg0, float sb0, float er0, float eg0, float eb0,
                                 int blend_mode) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_rb) + x;
    int psx = tg_sample_coord(x, sw, tw);
    int psy = tg_sample_coord(y, sh, th_img);
    float4 sraw = tg_read_raw(src_bytes, src_rb, psx, psy);
    float4 pm_read = tg_read_premul(sraw, src_unpremul);
    float4 base = tg_base_pixel(pm_read);
    if (opacity_raw <= 0.0f) {
        *dp = tg_write_convert(base, dst_premul);
        return;
    }
    float m = 0.0f;
    if (base.w > 0.0f) {
        bool targeted = (target_all != 0);
        if (!targeted) {
            float pa = tg_clamp01(pm_read.w);
            float str_r = 0.0f, str_g = 0.0f, str_b = 0.0f;
            if (pa > 1e-7f) {
                float inv = 1.0f / pa;
                str_r = tg_finite(pm_read.x) * inv;
                str_g = tg_finite(pm_read.y) * inv;
                str_b = tg_finite(pm_read.z) * inv;
            }
            float d = fmaxf(fabsf(str_r - tr), fmaxf(fabsf(str_g - tg), fabsf(str_b - tb)));
            targeted = (d <= tol);
        }
        if (targeted) m = base.w;
    }
    float t = 0.0f;
    if (m > 0.0f) {
        float u = float(x) * inv_w;
        float v = float(y) * inv_h;
        if (grad_mode == 1) {
            t = tg_clamp01(hypotf(u - sx, v - sy) / radius);
        } else {
            t = tg_clamp01(((u - sx) * dx + (v - sy) * dy) / len2);
        }
        if (gamma != 1.0f) {
            t = powf(t, gamma);
            if (!isfinite(t)) t = 0.0f;
        }
    }
    float gc_r = sr0 + (er0 - sr0) * t;
    float gc_g = sg0 + (eg0 - sg0) * t;
    float gc_b = sb0 + (eb0 - sb0) * t;
    float4 outp = tg_blend(base, gc_r, gc_g, gc_b, m, op01, blend_mode);
    *dp = tg_write_convert(outp, dst_premul);
}

} // extern "C"
)CUDA";

// Host-side normalization identical to render_target_grad.
struct NormParams {
    float opacity_raw = 0.0f;
    float op01 = 0.0f;
    float gamma = 1.0f;
    float tol = 0.0f;
    float sx = 0.0f, sy = 0.0f, dx = 0.0f, dy = 0.0f, len2 = 1.0f, radius = 1.0f;
    float inv_w = 1.0f, inv_h = 1.0f;
    float tr = 0.0f, tg = 0.0f, tb = 0.0f;
    float sr0 = 0.0f, sg0 = 0.0f, sb0 = 0.0f, er0 = 0.0f, eg0 = 0.0f, eb0 = 0.0f;
    int grad_mode = 0;
    bool target_all = true;
    int blend_mode = 0;
};

NormParams normalize_params(const animecomp::TargetGradParams& p, int tw, int th_img) {
    auto finite_or = [](float v, float fb) { return std::isfinite(v) ? v : fb; };
    NormParams n;
    n.opacity_raw = finite_or(p.opacity, 0.0f);
    n.op01 = animecomp::clamp01(n.opacity_raw);
    float sx = finite_or(p.start_x, 0.0f);
    float sy = finite_or(p.start_y, 0.0f);
    float ex = finite_or(p.end_x, 0.0f);
    float ey = finite_or(p.end_y, 0.0f);
    n.sx = sx; n.sy = sy;
    n.gamma = std::max(0.05f, finite_or(p.gamma, 1.0f));
    n.tol = finite_or(p.color_tolerance, 0.0f);
    n.tr = finite_or(p.target_r, 0.0f); n.tg = finite_or(p.target_g, 0.0f); n.tb = finite_or(p.target_b, 0.0f);
    n.sr0 = finite_or(p.start_r, 0.0f); n.sg0 = finite_or(p.start_g, 0.0f); n.sb0 = finite_or(p.start_b, 0.0f);
    n.er0 = finite_or(p.end_r, 0.0f); n.eg0 = finite_or(p.end_g, 0.0f); n.eb0 = finite_or(p.end_b, 0.0f);
    n.inv_w = 1.0f / float(std::max(1, tw - 1));
    n.inv_h = 1.0f / float(std::max(1, th_img - 1));
    n.dx = ex - sx; n.dy = ey - sy;
    n.len2 = std::max(1e-6f, n.dx * n.dx + n.dy * n.dy);
    n.radius = std::max(1e-4f, std::hypot(n.dx, n.dy));
    n.grad_mode = p.grad_mode;
    n.target_all = p.target_all;
    n.blend_mode = int(p.blend_mode);
    return n;
}

// Try the single-kernel CUDA path (zero scratch). False on any failure.
bool try_cuda_render(void* stream, OFX::Image* src, OFX::Image* dst,
                     int tw, int th_img, const NormParams& np) {
    namespace cu = animecomp::ofx::cuda;
    if (!cu::is_available()) return false;
    void* ctx = nullptr;
    int dev = -1;
    if (!cu::get_current_ctx_and_dev(ctx, dev)) return false;
    static const char* kNames[] = {"tg_render_kernel"};
    cu::CompiledModule* mod = cu::get_or_compile(ctx, dev, kCudaKey, kCudaSource,
                                                 std::vector<const char*>(kNames, kNames + 1));
    if (!mod || !mod->ok) return false;

    const char* src_bytes = static_cast<const char*>(src->getPixelData());
    char* dst_bytes = static_cast<char*>(dst->getPixelData());
    if (!src_bytes || !dst_bytes) return false;
    OfxRectI sb = src->getBounds();
    int sw = std::max(0, sb.x2 - sb.x1), sh = std::max(0, sb.y2 - sb.y1);
    if (sw <= 0 || sh <= 0) return false;
    int src_rb = src->getRowBytes(), dst_rb = dst->getRowBytes();
    if (src_rb == 0 || dst_rb == 0) return false;
    int src_unpremul = (src->getPreMultiplication() != OFX::eImageUnPreMultiplied) ? 1 : 0;
    int dst_premul = (dst->getPreMultiplication() != OFX::eImageUnPreMultiplied) ? 1 : 0;

    float opacity_raw = np.opacity_raw, op01 = np.op01, gamma = np.gamma, tol = np.tol;
    float sx = np.sx, sy = np.sy, dx = np.dx, dy = np.dy, len2 = np.len2, radius = np.radius;
    float inv_w = np.inv_w, inv_h = np.inv_h;
    float tr = np.tr, tg = np.tg, tb = np.tb;
    float sr0 = np.sr0, sg0 = np.sg0, sb0 = np.sb0, er0 = np.er0, eg0 = np.eg0, eb0 = np.eb0;
    int grad_mode = np.grad_mode, target_all = np.target_all ? 1 : 0, blend_mode = np.blend_mode;
    unsigned gx = unsigned((tw + 15) / 16), gy = unsigned((th_img + 15) / 16);
    void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul,
                 (void*)&dst_bytes, &dst_rb, &dst_premul, &tw, &th_img, &grad_mode, &target_all,
                 &opacity_raw, &op01, &gamma, &tol,
                 &sx, &sy, &dx, &dy, &len2, &radius, &inv_w, &inv_h,
                 &tr, &tg, &tb, &sr0, &sg0, &sb0, &er0, &eg0, &eb0, &blend_mode};
    return cu::launch(mod->funcs[0], gx, gy, 1, 16, 16, 1, stream, a);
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
                              int tw, int th_img, const animecomp::TargetGradParams& params) {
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
    animecomp::render_target_grad(fg, out, params);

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

class TargetGradEffect : public OFX::ImageEffect {
public:
    explicit TargetGradEffect(OfxImageEffectHandle handle) : OFX::ImageEffect(handle) {
        m_gradMode = fetchChoiceParam("gradMode");
        m_startX = fetchDoubleParam("startX");
        m_startY = fetchDoubleParam("startY");
        m_endX = fetchDoubleParam("endX");
        m_endY = fetchDoubleParam("endY");
        m_startColor = fetchRGBParam("startColor");
        m_endColor = fetchRGBParam("endColor");
        m_gamma = fetchDoubleParam("gamma");
        m_targetAll = fetchBooleanParam("targetAll");
        m_targetColor = fetchRGBParam("targetColor");
        m_colorTolerance = fetchDoubleParam("colorTolerance");
        m_opacity = fetchDoubleParam("opacity");
        m_blendMode = fetchChoiceParam("blendMode");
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

        animecomp::TargetGradParams params;
        double v = 0.0; int iv = 0; bool bv = false;
        if (m_gradMode) { m_gradMode->getValueAtTime(time, iv); params.grad_mode = iv; }
        if (m_startX) { m_startX->getValueAtTime(time, v); params.start_x = float(v); }
        if (m_startY) { m_startY->getValueAtTime(time, v); params.start_y = float(v); }
        if (m_endX) { m_endX->getValueAtTime(time, v); params.end_x = float(v); }
        if (m_endY) { m_endY->getValueAtTime(time, v); params.end_y = float(v); }
        if (m_startColor) { double r=1.0,g=0.8,b=0.2; m_startColor->getValueAtTime(time, r, g, b); params.start_r=float(r); params.start_g=float(g); params.start_b=float(b); }
        if (m_endColor) { double r=0.1,g=0.2,b=0.8; m_endColor->getValueAtTime(time, r, g, b); params.end_r=float(r); params.end_g=float(g); params.end_b=float(b); }
        if (m_gamma) { m_gamma->getValueAtTime(time, v); params.gamma = float(v); }
        if (m_targetAll) { m_targetAll->getValueAtTime(time, bv); params.target_all = bv; }
        if (m_targetColor) { double r=1.0,g=1.0,b=1.0; m_targetColor->getValueAtTime(time, r, g, b); params.target_r=float(r); params.target_g=float(g); params.target_b=float(b); }
        if (m_colorTolerance) { m_colorTolerance->getValueAtTime(time, v); params.color_tolerance = float(v); }
        if (m_opacity) { m_opacity->getValueAtTime(time, v); params.opacity = float(v); }
        int blend_idx = 0;
        if (m_blendMode) m_blendMode->getValueAtTime(time, blend_idx);
        params.blend_mode = static_cast<animecomp::BlendMode>(blend_idx); // Normal=0, Screen=1, Add=2, Multiply=3

        const bool float_rgba = (src->getPixelDepth() == OFX::eBitDepthFloat &&
                                 dst->getPixelDepth() == OFX::eBitDepthFloat &&
                                 src->getPixelComponentCount() == 4 &&
                                 dst->getPixelComponentCount() == 4);
        if (args.isEnabledCudaRender && float_rgba) {
            NormParams np = normalize_params(params, tw, th_img);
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
        animecomp::render_target_grad(fg, out, params);
        write_image_ofx_fast(dst, out, tw, th_img);
        delete src; delete dst;
    }

private:
    OFX::ChoiceParam* m_gradMode = nullptr;
    OFX::DoubleParam* m_startX = nullptr;
    OFX::DoubleParam* m_startY = nullptr;
    OFX::DoubleParam* m_endX = nullptr;
    OFX::DoubleParam* m_endY = nullptr;
    OFX::RGBParam* m_startColor = nullptr;
    OFX::RGBParam* m_endColor = nullptr;
    OFX::DoubleParam* m_gamma = nullptr;
    OFX::BooleanParam* m_targetAll = nullptr;
    OFX::RGBParam* m_targetColor = nullptr;
    OFX::DoubleParam* m_colorTolerance = nullptr;
    OFX::DoubleParam* m_opacity = nullptr;
    OFX::ChoiceParam* m_blendMode = nullptr;
};

class TargetGradFactory : public OFX::PluginFactoryHelper<TargetGradFactory> {
public:
    TargetGradFactory() : OFX::PluginFactoryHelper<TargetGradFactory>(kPluginId, 1, 0) {}
    void describe(OFX::ImageEffectDescriptor& desc) override {
        desc.setLabel(kPluginLabel);
        desc.setPluginGrouping(kPluginGroup);
        desc.setPluginDescription("AC TargetGrad: Linear/Radial gradient on targeted (by color) foreground pixels.");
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

        OFX::ChoiceParamDescriptor* gm = desc.defineChoiceParam("gradMode");
        gm->setLabel("Grad Mode"); gm->setScriptName("gradMode");
        gm->appendOption("Linear"); gm->appendOption("Radial"); gm->setDefault(0); gm->setEnabled(true);

        defineDouble("startX", "Start X", 0.0, 0.0, 1.0);
        defineDouble("startY", "Start Y", 0.0, 0.0, 1.0);
        defineDouble("endX", "End X", 1.0, 0.0, 1.0);
        defineDouble("endY", "End Y", 1.0, 0.0, 1.0);
        defineRGB("startColor", "Start Color", 1.0, 0.8, 0.2);
        defineRGB("endColor", "End Color", 0.1, 0.2, 0.8);
        defineDouble("gamma", "Gamma", 1.0, 0.1, 5.0);
        defineBool("targetAll", "Target All", true);
        defineRGB("targetColor", "Target Color", 1.0, 1.0, 1.0);
        defineDouble("colorTolerance", "Color Tolerance", 0.08, 0.0, 1.0);
        defineDouble("opacity", "Opacity", 1.0, 0.0, 1.0);

        OFX::ChoiceParamDescriptor* blend = desc.defineChoiceParam("blendMode");
        blend->setLabel("Blend Mode"); blend->setScriptName("blendMode");
        blend->appendOption("Normal"); blend->appendOption("Screen"); blend->appendOption("Add"); blend->appendOption("Multiply");
        blend->setDefault(0); blend->setEnabled(true);
    }
    OFX::ImageEffect* createInstance(OfxImageEffectHandle handle, OFX::ContextEnum) override {
        return new TargetGradEffect(handle);
    }
};

} // namespace

OFX::PluginFactory* OFX_plugin_factory = new TargetGradFactory();

namespace OFX {
namespace Plugin {
void getPluginIDs(OFX::PluginFactoryArray& ids) { ids.push_back(OFX_plugin_factory); }
} // namespace Plugin
} // namespace OFX
