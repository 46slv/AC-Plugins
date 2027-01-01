// AC CellLineEraser - OFX 1.4 plugin (P1-6). See docs/contracts/p1-line-tools.md.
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
#include "animecomp/line_tools.h"

using namespace animecomp::ofx;

namespace {

const char* kPluginId = "com.46slv.ac.celllineeraser";
const char* kPluginLabel = "AC CellLineEraser";
const char* kPluginGroup = "AC";
const char* kCudaKey = "celllineeraser_v1";

// Kernels mirror render_cell_line_eraser: persistent straight state
// (sr, sg, sb, orig_a), ping-pong change flags for zero-sync iteration
// exit, synchronous darkest-neighbour fills.
const char* kCudaSource = R"CUDA(
extern "C" {

__device__ __forceinline__ float cle_finite(float v) { return isfinite(v) ? v : 0.0f; }
__device__ __forceinline__ float cle_clamp01(float v) {
    v = cle_finite(v);
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}
__device__ __forceinline__ float cle_max0fin(float v) { v = cle_finite(v); return v > 0.0f ? v : 0.0f; }

__device__ __forceinline__ int cle_sample_coord(int i, int src_n, int dst_n) {
    int s = (src_n == dst_n) ? i : int((long long)i * src_n / (dst_n > 0 ? dst_n : 1));
    return s < 0 ? 0 : (s >= src_n ? src_n - 1 : s);
}

__device__ __forceinline__ float4 cle_read_raw(const char* bytes, int rb, int x, int y) {
    return *(reinterpret_cast<const float4*>(bytes + (long long)y * rb) + x);
}

// OFX premul read pixel (may carry negative RGB; sanitized by the core step).
__device__ __forceinline__ float4 cle_read_premul(float4 s, int unpremul) {
    float pa = cle_clamp01(s.w);
    if (pa <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (unpremul) {
        return make_float4(cle_finite(s.x) * pa, cle_finite(s.y) * pa, cle_finite(s.z) * pa, pa);
    }
    return make_float4(cle_finite(s.x), cle_finite(s.y), cle_finite(s.z), pa);
}

// Core sanitized premul pixel.
__device__ __forceinline__ float4 cle_sanitize(float4 pm_read) {
    float a = cle_clamp01(pm_read.w);
    if (a <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return make_float4(cle_max0fin(pm_read.x), cle_max0fin(pm_read.y), cle_max0fin(pm_read.z), a);
}

// write_image_ofx float conversion (premul -> stored pixel).
__device__ __forceinline__ float4 cle_write_convert(float4 p, int dst_premul) {
    float oa = cle_clamp01(p.w);
    float orr, og, ob;
    if (dst_premul) {
        if (oa <= 0.0f) { orr = og = ob = 0.0f; }
        else {
            orr = fminf(cle_finite(p.x), oa);
            og = fminf(cle_finite(p.y), oa);
            ob = fminf(cle_finite(p.z), oa);
        }
    } else {
        if (oa <= 1e-7f) { orr = og = ob = 0.0f; oa = 0.0f; }
        else {
            float inv = 1.0f / oa;
            orr = cle_clamp01(cle_finite(p.x) * inv);
            og = cle_clamp01(cle_finite(p.y) * inv);
            ob = cle_clamp01(cle_finite(p.z) * inv);
        }
    }
    return make_float4(orr, og, ob, oa);
}

__global__ void cle_init(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                         float4* __restrict__ d_straight, unsigned char* __restrict__ d_marker,
                         int tw, int th_img, float tr, float tg, float tb, float tol) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    int sx = cle_sample_coord(x, sw, tw);
    int sy = cle_sample_coord(y, sh, th_img);
    float4 pm = cle_sanitize(cle_read_premul(cle_read_raw(src_bytes, src_rb, sx, sy), src_unpremul));
    float sr = 0.0f, sg = 0.0f, sb = 0.0f;
    float pa = cle_clamp01(pm.w);
    if (pa > 1e-7f) {
        float inv = 1.0f / pa;
        sr = cle_finite(pm.x) * inv;
        sg = cle_finite(pm.y) * inv;
        sb = cle_finite(pm.z) * inv;
    }
    size_t idx = (size_t)y * tw + x;
    d_straight[idx] = make_float4(sr, sg, sb, pm.w);
    unsigned char m = 0;
    if (pm.w > 0.0f) {
        float d = fmaxf(fabsf(sr - tr), fmaxf(fabsf(sg - tg), fabsf(sb - tb)));
        if (d <= tol) m = 1;
    }
    d_marker[idx] = m;
}

__global__ void cle_find_fills(const float4* __restrict__ d_straight, const unsigned char* __restrict__ d_marker,
                               float4* __restrict__ d_fill, const unsigned int* __restrict__ d_flags,
                               unsigned int* __restrict__ d_flags_out,
                               int tw, int th_img, int prev_slot, int cur_slot, int make_white) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    size_t idx = (size_t)y * tw + x;
    if (d_flags[prev_slot] == 0) return;
    if (!d_marker[idx]) { d_fill[idx].w = 0.0f; return; }
    bool found = false;
    float best_lum = 0.0f, best_r = 0.0f, best_g = 0.0f, best_b = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int nx = x + dx, ny = y + dy;
            if (nx < 0 || nx >= tw || ny < 0 || ny >= th_img) continue;
            size_t ni = (size_t)ny * tw + nx;
            if (d_marker[ni]) continue;
            float4 sp = d_straight[ni];
            float sa = (sp.w <= 1e-7f) ? 0.0f : sp.w;
            if (sa <= 0.0f) continue;
            float nr = sp.x, ng = sp.y, nb = sp.z;
            if (make_white && nr >= 0.999f && ng >= 0.999f && nb >= 0.999f) continue;
            float lum = 0.30f * nr + 0.59f * ng + 0.11f * nb;
            if (!found || lum < best_lum) {
                found = true; best_lum = lum; best_r = nr; best_g = ng; best_b = nb;
            }
        }
    }
    if (found) {
        d_fill[idx] = make_float4(best_r, best_g, best_b, 1.0f);
        atomicOr(&d_flags_out[cur_slot], 1u);
    } else {
        d_fill[idx].w = 0.0f;
    }
}

__global__ void cle_apply_fills(float4* __restrict__ d_straight, unsigned char* __restrict__ d_marker,
                                const float4* __restrict__ d_fill, const unsigned int* __restrict__ d_flags,
                                int cur_slot, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    if (d_flags[cur_slot] == 0) return;
    float4 f = d_fill[idx];
    if (f.w > 0.5f) {
        float4& sp = d_straight[idx];
        sp.x = cle_max0fin(f.x);
        sp.y = cle_max0fin(f.y);
        sp.z = cle_max0fin(f.z);
        d_marker[idx] = 0;
    }
}

__global__ void cle_store_dst(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                              const float4* __restrict__ d_straight, const unsigned char* __restrict__ d_marker,
                              char* __restrict__ dst_bytes, int dst_rb, int dst_premul,
                              int tw, int th_img, int keep_unfilled, int make_white,
                              float fill_r, float fill_g, float fill_b) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    size_t idx = (size_t)y * tw + x;
    float4 sp = d_straight[idx];
    float4 outp;
    if (!d_marker[idx]) {
        float a = sp.w;
        outp = make_float4(sp.x * a, sp.y * a, sp.z * a, a);
    } else if (keep_unfilled) {
        int sx = cle_sample_coord(x, sw, tw);
        int sy = cle_sample_coord(y, sh, th_img);
        outp = cle_sanitize(cle_read_premul(cle_read_raw(src_bytes, src_rb, sx, sy), src_unpremul));
    } else if (make_white) {
        outp = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
        float a = sp.w;
        outp = make_float4(fill_r * a, fill_g * a, fill_b * a, a);
    }
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_rb) + x;
    *dp = cle_write_convert(outp, dst_premul);
}

} // extern "C"
)CUDA";

enum CudaKernelIdx { K_INIT = 0, K_FIND, K_APPLY, K_STORE, K_COUNT };

// Host-side normalization identical to render_cell_line_eraser.
struct NormParams {
    float tol = 0.0f;
    float tr = 0.0f, tg = 0.0f, tb = 0.0f;
    int max_iterations = 1;
    bool keep_unfilled = false;
    float fill_r = 0.0f, fill_g = 0.0f, fill_b = 0.0f;
    bool make_white = false;
};

NormParams normalize_params(const animecomp::CellLineEraserParams& p) {
    auto finite_or = [](float v, float fb) { return std::isfinite(v) ? v : fb; };
    NormParams n;
    n.tol = std::max(0.0f, finite_or(p.color_tolerance, 0.0f));
    n.tr = finite_or(p.target_r, 0.0f);
    n.tg = finite_or(p.target_g, 0.0f);
    n.tb = finite_or(p.target_b, 0.0f);
    n.max_iterations = std::clamp(p.max_iterations, 1, 64);
    n.keep_unfilled = p.keep_unfilled;
    n.fill_r = animecomp::clamp01(finite_or(p.fill_r, 0.0f));
    n.fill_g = animecomp::clamp01(finite_or(p.fill_g, 0.0f));
    n.fill_b = animecomp::clamp01(finite_or(p.fill_b, 0.0f));
    n.make_white = p.make_white_transparent;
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
    static const char* kNames[K_COUNT] = {"cle_init", "cle_find_fills", "cle_apply_fills", "cle_store_dst"};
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

    void* d_straight = cu::ensure_bytes(*slot, stream, 0, n * 4u * sizeof(float));
    void* d_marker = cu::ensure_bytes(*slot, stream, 1, n);
    void* d_fill = cu::ensure_bytes(*slot, stream, 2, n * 4u * sizeof(float));
    void* d_flags = cu::ensure_bytes(*slot, stream, 3, 2 * sizeof(unsigned int));
    if (!d_straight || !d_marker || !d_fill || !d_flags) return false;

    if (!cu::memset_d32_async(d_flags, 1, 2, stream)) return false;
    {
        float tr = np.tr, tg = np.tg, tb = np.tb, tol = np.tol;
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul,
                     &d_straight, &d_marker, &tw, &th_img, &tr, &tg, &tb, &tol};
        if (!cu::launch(mod->funcs[K_INIT], gx, gy, 1, 16, 16, 1, stream, a)) return false;
    }

    int ni = int(n);
    if (size_t(ni) != n) return false;
    const unsigned flat_gx = unsigned((ni + 255) / 256);
    for (int it = 0; it < np.max_iterations; ++it) {
        int prev_slot = it & 1;
        int cur_slot = 1 - prev_slot;
        if (!cu::memset_d32_async((char*)d_flags + cur_slot * 4, 0, 1, stream)) return false;
        {
            int make_white = np.make_white ? 1 : 0;
            void* a[] = {&d_straight, &d_marker, &d_fill, &d_flags, &d_flags,
                         &tw, &th_img, &prev_slot, &cur_slot, &make_white};
            if (!cu::launch(mod->funcs[K_FIND], gx, gy, 1, 16, 16, 1, stream, a)) return false;
        }
        {
            void* a[] = {&d_straight, &d_marker, &d_fill, &d_flags, &cur_slot, &ni};
            if (!cu::launch(mod->funcs[K_APPLY], flat_gx, 1, 1, 256, 1, 1, stream, a)) return false;
        }
    }

    {
        int keep = np.keep_unfilled ? 1 : 0, mw = np.make_white ? 1 : 0;
        float fr = np.fill_r, fg = np.fill_g, fb = np.fill_b;
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul,
                     &d_straight, &d_marker, (void*)&dst_bytes, &dst_rb, &dst_premul,
                     &tw, &th_img, &keep, &mw, &fr, &fg, &fb};
        if (!cu::launch(mod->funcs[K_STORE], gx, gy, 1, 16, 16, 1, stream, a)) return false;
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
                              int tw, int th_img, const animecomp::CellLineEraserParams& params) {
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
    animecomp::render_cell_line_eraser(fg, out, params);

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

class CellLineEraserEffect : public OFX::ImageEffect {
public:
    explicit CellLineEraserEffect(OfxImageEffectHandle handle) : OFX::ImageEffect(handle) {
        m_targetColor = fetchRGBParam("targetColor");
        m_colorTolerance = fetchDoubleParam("colorTolerance");
        m_maxIterations = fetchIntParam("maxIterations");
        m_keepUnfilled = fetchBooleanParam("keepUnfilled");
        m_fillColor = fetchRGBParam("fillColor");
        m_makeWhiteTransparent = fetchBooleanParam("makeWhiteTransparent");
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

        animecomp::CellLineEraserParams params;
        double v = 0.0;
        if (m_targetColor) { double rr=1.0, rg=0.0, rb=0.0; m_targetColor->getValueAtTime(time, rr, rg, rb); params.target_r=float(rr); params.target_g=float(rg); params.target_b=float(rb); }
        if (m_colorTolerance) { m_colorTolerance->getValueAtTime(time, v); params.color_tolerance = float(v); }
        int iv = 16;
        if (m_maxIterations) m_maxIterations->getValueAtTime(time, iv); params.max_iterations = iv;
        bool bv = false;
        if (m_keepUnfilled) m_keepUnfilled->getValueAtTime(time, bv); params.keep_unfilled = bv;
        if (m_fillColor) { double rr=1.0, rg=1.0, rb=1.0; m_fillColor->getValueAtTime(time, rr, rg, rb); params.fill_r=float(rr); params.fill_g=float(rg); params.fill_b=float(rb); }
        bv = false;
        if (m_makeWhiteTransparent) m_makeWhiteTransparent->getValueAtTime(time, bv); params.make_white_transparent = bv;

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
        animecomp::render_cell_line_eraser(fg, out, params);
        write_image_ofx_fast(dst, out, tw, th_img);
        delete src; delete dst;
    }

private:
    OFX::RGBParam* m_targetColor = nullptr;
    OFX::DoubleParam* m_colorTolerance = nullptr;
    OFX::IntParam* m_maxIterations = nullptr;
    OFX::BooleanParam* m_keepUnfilled = nullptr;
    OFX::RGBParam* m_fillColor = nullptr;
    OFX::BooleanParam* m_makeWhiteTransparent = nullptr;
};

class CellLineEraserFactory : public OFX::PluginFactoryHelper<CellLineEraserFactory> {
public:
    CellLineEraserFactory() : OFX::PluginFactoryHelper<CellLineEraserFactory>(kPluginId, 1, 0) {}
    void describe(OFX::ImageEffectDescriptor& desc) override {
        desc.setLabel(kPluginLabel); desc.setPluginGrouping(kPluginGroup);
        desc.setPluginDescription("AC CellLineEraser: fills trace-colour line pixels from darkest neighbour.");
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

        defineRGB("targetColor", "Target Color", 1.0, 0.0, 0.0);
        defineDouble("colorTolerance", "Color Tolerance", 0.08, 0.0, 1.0);
        OFX::IntParamDescriptor* mi = desc.defineIntParam("maxIterations");
        mi->setLabel("Max Iterations"); mi->setScriptName("maxIterations"); mi->setDefault(16);
        mi->setRange(1, 64); mi->setDisplayRange(1, 64); mi->setEnabled(true);
        defineBool("keepUnfilled", "Keep Unfilled", false);
        defineRGB("fillColor", "Fill Color", 1.0, 1.0, 1.0);
        defineBool("makeWhiteTransparent", "Make White Transparent", false);
    }
    OFX::ImageEffect* createInstance(OfxImageEffectHandle handle, OFX::ContextEnum) override {
        return new CellLineEraserEffect(handle);
    }
};

} // namespace

OFX::PluginFactory* OFX_plugin_factory = new CellLineEraserFactory();

namespace OFX {
namespace Plugin {
void getPluginIDs(OFX::PluginFactoryArray& ids) { ids.push_back(OFX_plugin_factory); }
} // namespace Plugin
} // namespace OFX
