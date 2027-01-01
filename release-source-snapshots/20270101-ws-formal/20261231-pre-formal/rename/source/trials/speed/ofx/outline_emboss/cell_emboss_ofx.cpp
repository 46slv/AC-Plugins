// AC CellEmboss - OFX 1.4 plugin. See docs/contracts/p1-outline-emboss.md.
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

const char* kPluginId = "com.46slv.ac.cellemboss";
const char* kPluginLabel = "AC CellEmboss";
const char* kPluginGroup = "AC";
const char* kCudaKey = "cellemboss_v1";

// Kernels mirror render_cell_emboss after the OFX premul read: sanitized
// premul base, replicated-bilinear alpha sampling at +/- (dx, dy), Screen
// then Multiply blend_over_premul with preserved alpha.
const char* kCudaSource = R"CUDA(
extern "C" {

__device__ __forceinline__ float ce_finite(float v) { return isfinite(v) ? v : 0.0f; }
__device__ __forceinline__ float ce_clamp01(float v) {
    v = ce_finite(v);
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}
__device__ __forceinline__ float ce_max0fin(float v) { v = ce_finite(v); return v > 0.0f ? v : 0.0f; }

__device__ __forceinline__ int ce_sample_coord(int i, int src_n, int dst_n) {
    int s = (src_n == dst_n) ? i : int((long long)i * src_n / (dst_n > 0 ? dst_n : 1));
    return s < 0 ? 0 : (s >= src_n ? src_n - 1 : s);
}

__device__ __forceinline__ float4 ce_read_raw(const char* bytes, int rb, int x, int y) {
    return *(reinterpret_cast<const float4*>(bytes + (long long)y * rb) + x);
}

// OFX premul read pixel (may carry negative RGB; sanitized by base step).
__device__ __forceinline__ float4 ce_read_premul(float4 s, int unpremul) {
    float pa = ce_clamp01(s.w);
    if (pa <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (unpremul) {
        return make_float4(ce_finite(s.x) * pa, ce_finite(s.y) * pa, ce_finite(s.z) * pa, pa);
    }
    return make_float4(ce_finite(s.x), ce_finite(s.y), ce_finite(s.z), pa);
}

// Core sanitized premul pixel from the OFX-read premul pixel.
__device__ __forceinline__ float4 ce_base_pixel(float4 pm) {
    float a = ce_clamp01(pm.w);
    if (a <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return make_float4(ce_max0fin(pm.x), ce_max0fin(pm.y), ce_max0fin(pm.z), a);
}

// write_image_ofx float conversion (premul -> stored pixel).
__device__ __forceinline__ float4 ce_write_convert(float4 p, int dst_premul) {
    float oa = ce_clamp01(p.w);
    float orr, og, ob;
    if (dst_premul) {
        if (oa <= 0.0f) { orr = og = ob = 0.0f; }
        else {
            orr = fminf(ce_finite(p.x), oa);
            og = fminf(ce_finite(p.y), oa);
            ob = fminf(ce_finite(p.z), oa);
        }
    } else {
        if (oa <= 1e-7f) { orr = og = ob = 0.0f; oa = 0.0f; }
        else {
            float inv = 1.0f / oa;
            orr = ce_clamp01(ce_finite(p.x) * inv);
            og = ce_clamp01(ce_finite(p.y) * inv);
            ob = ce_clamp01(ce_finite(p.z) * inv);
        }
    }
    return make_float4(orr, og, ob, oa);
}

// blend_over_premul with preserved alpha (opacity applied inside via t).
__device__ __forceinline__ float4 ce_blend(float4 base, float fx_r, float fx_g, float fx_b,
                                           float fx_mask, float opacity, int mode) {
    float a_base = ce_clamp01(base.w);
    float sr = 0.0f, sg = 0.0f, sb = 0.0f;
    if (a_base > 1e-7f) {
        float inv = 1.0f / a_base;
        sr = ce_finite(base.x) * inv; sg = ce_finite(base.y) * inv; sb = ce_finite(base.z) * inv;
    }
    float fr = ce_max0fin(fx_r), fg = ce_max0fin(fx_g), fb = ce_max0fin(fx_b);
    float t = ce_clamp01(fx_mask) * ce_clamp01(opacity);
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
    return make_float4(ce_max0fin(mr) * out_a, ce_max0fin(mg) * out_a, ce_max0fin(mb) * out_a, out_a);
}

// Replicated-bilinear sample of the (virtual target-grid) src alpha plane.
__device__ __forceinline__ float ce_alpha_at(const char* bytes, int rb, int sw, int sh,
                                             int tw, int th_img, int x, int y) {
    int sx = ce_sample_coord(x, sw, tw);
    int sy = ce_sample_coord(y, sh, th_img);
    return ce_clamp01(ce_read_raw(bytes, rb, sx, sy).w);
}

__device__ __forceinline__ float ce_sample_alpha(const char* bytes, int rb, int sw, int sh,
                                                 int tw, int th_img, float fx, float fy) {
    fx = fminf(fmaxf(fx, 0.0f), float(tw - 1));
    fy = fminf(fmaxf(fy, 0.0f), float(th_img - 1));
    int x0 = int(floorf(fx)), y0 = int(floorf(fy));
    int x1 = x0 + 1 < tw ? x0 + 1 : tw - 1;
    int y1 = y0 + 1 < th_img ? y0 + 1 : th_img - 1;
    float tx = fx - float(x0), ty = fy - float(y0);
    float top = ce_alpha_at(bytes, rb, sw, sh, tw, th_img, x0, y0) * (1.0f - tx) +
                ce_alpha_at(bytes, rb, sw, sh, tw, th_img, x1, y0) * tx;
    float bot = ce_alpha_at(bytes, rb, sw, sh, tw, th_img, x0, y1) * (1.0f - tx) +
                ce_alpha_at(bytes, rb, sw, sh, tw, th_img, x1, y1) * tx;
    return top * (1.0f - ty) + bot * ty;
}

__global__ void ce_passthrough(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                               char* __restrict__ dst_bytes, int dst_rb, int dst_premul,
                               int tw, int th_img) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    int sx = ce_sample_coord(x, sw, tw);
    int sy = ce_sample_coord(y, sh, th_img);
    float4 pm = ce_base_pixel(ce_read_premul(ce_read_raw(src_bytes, src_rb, sx, sy), src_unpremul));
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_rb) + x;
    *dp = ce_write_convert(pm, dst_premul);
}

__global__ void ce_direct_render(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                                 char* __restrict__ dst_bytes, int dst_rb, int dst_premul,
                                 int tw, int th_img, float dx, float dy, float st01,
                                 float hr, float hg, float hb, float sr, float sg, float sb) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    int sx = ce_sample_coord(x, sw, tw);
    int sy = ce_sample_coord(y, sh, th_img);
    float4 sraw = ce_read_raw(src_bytes, src_rb, sx, sy);
    float a = ce_clamp01(sraw.w);
    float a_lit = ce_sample_alpha(src_bytes, src_rb, sw, sh, tw, th_img, float(x) - dx, float(y) - dy);
    float a_shd = ce_sample_alpha(src_bytes, src_rb, sw, sh, tw, th_img, float(x) + dx, float(y) + dy);
    float hi_v = ce_clamp01(a * (1.0f - a_lit));
    float sh_v = ce_clamp01(a * (1.0f - a_shd));
    float4 base = ce_base_pixel(ce_read_premul(sraw, src_unpremul));
    float4 outp = ce_blend(base, hr, hg, hb, hi_v, st01, 1);
    outp = ce_blend(outp, sr, sg, sb, sh_v, st01, 3);
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_rb) + x;
    *dp = ce_write_convert(outp, dst_premul);
}

__global__ void ce_extract_hi_sh(const char* __restrict__ src_bytes, int src_rb, int sw, int sh,
                                 float* __restrict__ d_hi, float* __restrict__ d_sh,
                                 int tw, int th_img, float dx, float dy) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    float a = ce_alpha_at(src_bytes, src_rb, sw, sh, tw, th_img, x, y);
    float a_lit = ce_sample_alpha(src_bytes, src_rb, sw, sh, tw, th_img, float(x) - dx, float(y) - dy);
    float a_shd = ce_sample_alpha(src_bytes, src_rb, sw, sh, tw, th_img, float(x) + dx, float(y) + dy);
    size_t idx = (size_t)y * tw + x;
    d_hi[idx] = ce_clamp01(a * (1.0f - a_lit));
    d_sh[idx] = ce_clamp01(a * (1.0f - a_shd));
}

__global__ void ce_compose_write(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                                 const float* __restrict__ d_bhi, const float* __restrict__ d_bsh,
                                 char* __restrict__ dst_bytes, int dst_rb, int dst_premul,
                                 int tw, int th_img, float st01,
                                 float hr, float hg, float hb, float sr, float sg, float sb) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    size_t idx = (size_t)y * tw + x;
    int sx = ce_sample_coord(x, sw, tw);
    int sy = ce_sample_coord(y, sh, th_img);
    float4 sraw = ce_read_raw(src_bytes, src_rb, sx, sy);
    float fg_a = ce_clamp01(sraw.w);
    float hi_v = ce_clamp01(d_bhi[idx]) * fg_a;
    float sh_v = ce_clamp01(d_bsh[idx]) * fg_a;
    float4 base = ce_base_pixel(ce_read_premul(sraw, src_unpremul));
    float4 outp = ce_blend(base, hr, hg, hb, hi_v, st01, 1);
    outp = ce_blend(outp, sr, sg, sb, sh_v, st01, 3);
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_rb) + x;
    *dp = ce_write_convert(outp, dst_premul);
}

} // extern "C"
)CUDA";

enum CudaKernelIdx { K_PASS = 0, K_DIRECT, K_EXTRACT, K_COMPOSE, K_COUNT };

// Host-side normalization identical to render_cell_emboss.
struct NormParams {
    float distance = 0.0f;
    float strength = 0.0f;
    float softness = 0.0f;
    float dx = 0.0f, dy = 0.0f;
    float st01 = 0.0f;
    float hr = 0.0f, hg = 0.0f, hb = 0.0f, sr = 0.0f, sg = 0.0f, sb = 0.0f;
};

NormParams normalize_params(const animecomp::CellEmbossParams& p) {
    auto finite_or = [](float v, float fb) { return std::isfinite(v) ? v : fb; };
    NormParams n;
    n.distance = finite_or(p.distance, 0.0f);
    n.strength = finite_or(p.strength, 0.0f);
    n.softness = finite_or(p.softness, 0.0f);
    float angle_deg = finite_or(p.angle_deg, 0.0f);
    double rad = double(angle_deg) * 3.14159265358979323846 / 180.0;
    n.dx = float(std::cos(rad)) * n.distance;
    n.dy = float(std::sin(rad)) * n.distance;
    n.st01 = animecomp::clamp01(n.strength);
    n.hr = animecomp::sanitize_nonneg(finite_or(p.hi_r, 0.0f));
    n.hg = animecomp::sanitize_nonneg(finite_or(p.hi_g, 0.0f));
    n.hb = animecomp::sanitize_nonneg(finite_or(p.hi_b, 0.0f));
    n.sr = animecomp::sanitize_nonneg(finite_or(p.sh_r, 0.0f));
    n.sg = animecomp::sanitize_nonneg(finite_or(p.sh_g, 0.0f));
    n.sb = animecomp::sanitize_nonneg(finite_or(p.sh_b, 0.0f));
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
    static const char* kNames[K_COUNT] = {"ce_passthrough", "ce_direct_render", "ce_extract_hi_sh", "ce_compose_write"};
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

    if (np.distance <= 0.0f || np.strength <= 0.0f) {
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul,
                     (void*)&dst_bytes, &dst_rb, &dst_premul, &tw, &th_img};
        return cu::launch(mod->funcs[K_PASS], gx, gy, 1, 16, 16, 1, stream, a);
    }

    if (np.softness <= 0.0f) {
        float dx = np.dx, dy = np.dy, st01 = np.st01;
        float hr = np.hr, hg = np.hg, hb = np.hb, sr = np.sr, sg = np.sg, sb = np.sb;
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul,
                     (void*)&dst_bytes, &dst_rb, &dst_premul, &tw, &th_img,
                     &dx, &dy, &st01, &hr, &hg, &hb, &sr, &sg, &sb};
        return cu::launch(mod->funcs[K_DIRECT], gx, gy, 1, 16, 16, 1, stream, a);
    }

    const size_t n = size_t(tw) * size_t(th_img);
    void* d_hi = cu::ensure_bytes(*slot, stream, 0, n * sizeof(float));
    void* d_sh = cu::ensure_bytes(*slot, stream, 1, n * sizeof(float));
    void* d_bhi = cu::ensure_bytes(*slot, stream, 2, n * sizeof(float));
    void* d_bsh = cu::ensure_bytes(*slot, stream, 3, n * sizeof(float));
    void* d_tmp = cu::ensure_bytes(*slot, stream, 4, n * sizeof(float));
    if (!d_hi || !d_sh || !d_bhi || !d_bsh || !d_tmp) return false;
    (void)d_tmp;

    {
        float dx = np.dx, dy = np.dy;
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &d_hi, &d_sh, &tw, &th_img, &dx, &dy};
        if (!cu::launch(mod->funcs[K_EXTRACT], gx, gy, 1, 16, 16, 1, stream, a)) return false;
    }
    if (!cu::gaussian_blur_1ch(ctx, dev, stream, d_hi, d_bhi, tw, th_img, np.softness, *slot, 4, 5, 1.0f, 0)) return false;
    if (!cu::gaussian_blur_1ch(ctx, dev, stream, d_sh, d_bsh, tw, th_img, np.softness, *slot, 4, 5, 1.0f, 0)) return false;

    {
        float st01 = np.st01;
        float hr = np.hr, hg = np.hg, hb = np.hb, sr = np.sr, sg = np.sg, sb = np.sb;
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul,
                     &d_bhi, &d_bsh, (void*)&dst_bytes, &dst_rb, &dst_premul,
                     &tw, &th_img, &st01, &hr, &hg, &hb, &sr, &sg, &sb};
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
                              int tw, int th_img, const animecomp::CellEmbossParams& params) {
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
    animecomp::render_cell_emboss(fg, out, params);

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

class CellEmbossEffect : public OFX::ImageEffect {
public:
    explicit CellEmbossEffect(OfxImageEffectHandle handle) : OFX::ImageEffect(handle) {
        m_angle = fetchDoubleParam("angle");
        m_distance = fetchDoubleParam("distance");
        m_softness = fetchDoubleParam("softness");
        m_strength = fetchDoubleParam("strength");
        m_highlight = fetchRGBParam("highlightColor");
        m_shadow = fetchRGBParam("shadowColor");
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

        animecomp::CellEmbossParams params;
        double v = 0.0;
        if (m_angle) { m_angle->getValueAtTime(time, v); params.angle_deg = float(v); }
        if (m_distance) { m_distance->getValueAtTime(time, v); params.distance = float(v); }
        if (m_softness) { m_softness->getValueAtTime(time, v); params.softness = float(v); }
        if (m_strength) { m_strength->getValueAtTime(time, v); params.strength = float(v); }
        if (m_highlight) {
            double rr = 1.0, rg = 1.0, rb = 1.0;
            m_highlight->getValueAtTime(time, rr, rg, rb);
            params.hi_r = float(rr); params.hi_g = float(rg); params.hi_b = float(rb);
        }
        if (m_shadow) {
            double rr = 0.1, rg = 0.1, rb = 0.2;
            m_shadow->getValueAtTime(time, rr, rg, rb);
            params.sh_r = float(rr); params.sh_g = float(rg); params.sh_b = float(rb);
        }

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
        animecomp::render_cell_emboss(fg, out, params);
        write_image_ofx_fast(dst, out, tw, th_img);
        delete src; delete dst;
    }

private:
    OFX::DoubleParam* m_angle = nullptr;
    OFX::DoubleParam* m_distance = nullptr;
    OFX::DoubleParam* m_softness = nullptr;
    OFX::DoubleParam* m_strength = nullptr;
    OFX::RGBParam* m_highlight = nullptr;
    OFX::RGBParam* m_shadow = nullptr;
};

class CellEmbossFactory : public OFX::PluginFactoryHelper<CellEmbossFactory> {
public:
    CellEmbossFactory() : OFX::PluginFactoryHelper<CellEmbossFactory>(kPluginId, 1, 0) {}
    void describe(OFX::ImageEffectDescriptor& desc) override {
        desc.setLabel(kPluginLabel);
        desc.setPluginGrouping(kPluginGroup);
        desc.setPluginDescription("AC CellEmboss: directional lit/shadow edge emboss for cel shading.");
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
        defineDouble("angle", "Angle (deg)", 45.0, -360.0, 360.0);
        defineDouble("distance", "Distance (px)", 4.0, 0.0, 64.0);
        defineDouble("softness", "Softness", 1.0, 0.0, 32.0);
        defineDouble("strength", "Strength", 0.7, 0.0, 2.0);

        OFX::RGBParamDescriptor* hi = desc.defineRGBParam("highlightColor");
        hi->setLabel("Highlight Color"); hi->setScriptName("highlightColor");
        hi->setDefault(1.0, 1.0, 1.0);
        hi->setRange(0.0, 0.0, 0.0, 1.0, 1.0, 1.0); hi->setEnabled(true);
        OFX::RGBParamDescriptor* sh = desc.defineRGBParam("shadowColor");
        sh->setLabel("Shadow Color"); sh->setScriptName("shadowColor");
        sh->setDefault(0.1, 0.1, 0.2);
        sh->setRange(0.0, 0.0, 0.0, 1.0, 1.0, 1.0); sh->setEnabled(true);
    }
    OFX::ImageEffect* createInstance(OfxImageEffectHandle handle, OFX::ContextEnum) override {
        return new CellEmbossEffect(handle);
    }
};

} // namespace

OFX::PluginFactory* OFX_plugin_factory = new CellEmbossFactory();

namespace OFX {
namespace Plugin {
void getPluginIDs(OFX::PluginFactoryArray& ids) { ids.push_back(OFX_plugin_factory); }
} // namespace Plugin
} // namespace OFX
