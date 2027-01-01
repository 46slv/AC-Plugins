// AC LineAlphaTools - OFX 1.4 plugin. See docs/contracts/p2-utils.md.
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
#include "animecomp/p2_utils.h"

using namespace animecomp::ofx;

namespace {

const char* kPluginId = "com.46slv.ac.linealphatools";
const char* kPluginLabel = "AC LineAlphaTools";
const char* kPluginGroup = "AC";
const char* kCudaKey = "linealphatools_v1";

// Kernels mirror render_line_alpha_tools after the OFX premul read:
// sanitized premul pixel + straight RGB computed inline per pixel.
const char* kCudaSource = R"CUDA(
extern "C" {

__device__ __forceinline__ float lat_finite(float v) { return isfinite(v) ? v : 0.0f; }
__device__ __forceinline__ float lat_clamp01(float v) {
    v = lat_finite(v);
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}
__device__ __forceinline__ float lat_max0fin(float v) { v = lat_finite(v); return v > 0.0f ? v : 0.0f; }

__device__ __forceinline__ int lat_sample_coord(int i, int src_n, int dst_n) {
    int s = (src_n == dst_n) ? i : int((long long)i * src_n / (dst_n > 0 ? dst_n : 1));
    return s < 0 ? 0 : (s >= src_n ? src_n - 1 : s);
}

__device__ __forceinline__ float4 lat_read_raw(const char* bytes, int rb, int x, int y) {
    return *(reinterpret_cast<const float4*>(bytes + (long long)y * rb) + x);
}

// OFX premul read pixel (may carry negative RGB; sanitized by the core step).
__device__ __forceinline__ float4 lat_read_premul(float4 s, int unpremul) {
    float pa = lat_clamp01(s.w);
    if (pa <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (unpremul) {
        return make_float4(lat_finite(s.x) * pa, lat_finite(s.y) * pa, lat_finite(s.z) * pa, pa);
    }
    return make_float4(lat_finite(s.x), lat_finite(s.y), lat_finite(s.z), pa);
}

// Core sanitized premul pixel.
__device__ __forceinline__ float4 lat_sanitize(float4 pm_read) {
    float a = lat_clamp01(pm_read.w);
    if (a <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return make_float4(lat_max0fin(pm_read.x), lat_max0fin(pm_read.y), lat_max0fin(pm_read.z), a);
}

// straight_of(sanitized premul), finite-mapped channels.
__device__ __forceinline__ float3 lat_straight_finite(float4 pm) {
    float sr = 0.0f, sg = 0.0f, sb = 0.0f;
    float pa = lat_clamp01(pm.w);
    if (pa > 1e-7f) {
        float inv = 1.0f / pa;
        sr = lat_finite(lat_finite(pm.x) * inv);
        sg = lat_finite(lat_finite(pm.y) * inv);
        sb = lat_finite(lat_finite(pm.z) * inv);
    }
    return make_float3(sr, sg, sb);
}

// put_premul core math.
__device__ __forceinline__ float4 lat_put(float r, float g, float b, float a) {
    a = lat_clamp01(a);
    if (a <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return make_float4(lat_clamp01(r) * a, lat_clamp01(g) * a, lat_clamp01(b) * a, a);
}

// write_image_ofx float conversion (premul -> stored pixel).
__device__ __forceinline__ float4 lat_write_convert(float4 p, int dst_premul) {
    float oa = lat_clamp01(p.w);
    float orr, og, ob;
    if (dst_premul) {
        if (oa <= 0.0f) { orr = og = ob = 0.0f; }
        else {
            orr = fminf(lat_finite(p.x), oa);
            og = fminf(lat_finite(p.y), oa);
            ob = fminf(lat_finite(p.z), oa);
        }
    } else {
        if (oa <= 1e-7f) { orr = og = ob = 0.0f; oa = 0.0f; }
        else {
            float inv = 1.0f / oa;
            orr = lat_clamp01(lat_finite(p.x) * inv);
            og = lat_clamp01(lat_finite(p.y) * inv);
            ob = lat_clamp01(lat_finite(p.z) * inv);
        }
    }
    return make_float4(orr, og, ob, oa);
}

// Modes 0,1,3,4 pixel kernel (zero scratch).
__global__ void lat_pixel_modes(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                                char* __restrict__ dst_bytes, int dst_rb, int dst_premul,
                                int tw, int th_img, int mode, float thr, float gamma,
                                float fr, float fg, float fb, int use_fill) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    int sx = lat_sample_coord(x, sw, tw);
    int sy = lat_sample_coord(y, sh, th_img);
    float4 pm = lat_sanitize(lat_read_premul(lat_read_raw(src_bytes, src_rb, sx, sy), src_unpremul));
    float a = lat_clamp01(pm.w);
    float3 st = lat_straight_finite(pm);
    float sr = st.x, sg = st.y, sb = st.z;
    float4 outp;
    if (mode == 0) {
        float lum = 0.2126f * sr + 0.7152f * sg + 0.0722f * sb;
        float na = lat_clamp01((thr - lum) / fmaxf(1e-4f, thr)) * a;
        outp = use_fill ? lat_put(fr, fg, fb, na) : lat_put(sr, sg, sb, na);
    } else if (mode == 1) {
        float mn = fminf(sr, fminf(sg, sb));
        float a_raw = lat_clamp01(1.0f - mn);
        float a_adj = (thr > 1e-4f) ? lat_clamp01((a_raw - (1.0f - thr)) / thr) : a_raw;
        a_adj = lat_clamp01(powf(a_adj, gamma));
        float na = a_adj * a;
        if (na <= 0.0f || a_raw <= 1e-7f) {
            outp = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        } else {
            float denom2 = fmaxf(a_raw, 1e-4f);
            float dr = lat_clamp01((sr - (1.0f - a_raw)) / denom2);
            float dg = lat_clamp01((sg - (1.0f - a_raw)) / denom2);
            float db = lat_clamp01((sb - (1.0f - a_raw)) / denom2);
            outp = lat_put(dr, dg, db, na);
        }
    } else if (mode == 3) {
        outp = (a < thr) ? lat_put(fr, fg, fb, 1.0f) : pm;
    } else { // mode 4 PremultiplyColor
        if (a <= 0.0f) {
            outp = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        } else if (!use_fill) {
            outp = pm;
        } else {
            float denom2 = fmaxf(a, 1e-4f);
            float dr = lat_clamp01((sr - fr * (1.0f - a)) / denom2);
            float dg = lat_clamp01((sg - fg * (1.0f - a)) / denom2);
            float db = lat_clamp01((sb - fb * (1.0f - a)) / denom2);
            outp = lat_put(dr, dg, db, a);
        }
    }
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_rb) + x;
    *dp = lat_write_convert(outp, dst_premul);
}

__global__ void lat_thin_init(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                              unsigned char* __restrict__ d_mask, int tw, int th_img, float thr) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    int sx = lat_sample_coord(x, sw, tw);
    int sy = lat_sample_coord(y, sh, th_img);
    float4 pm = lat_sanitize(lat_read_premul(lat_read_raw(src_bytes, src_rb, sx, sy), src_unpremul));
    unsigned char m = 0;
    if (pm.w > 0.0f) {
        float3 st = lat_straight_finite(pm);
        float lum = 0.2126f * st.x + 0.7152f * st.y + 0.0722f * st.z;
        if (lum <= thr) m = 1;
    }
    d_mask[(size_t)y * tw + x] = m;
}

__device__ __forceinline__ int lat_at(const unsigned char* mask, int w, int h, int x, int y) {
    if (x < 0 || x >= w || y < 0 || y >= h) return 0;
    return mask[(size_t)y * w + x] ? 1 : 0;
}

// One Zhang-Suen sub-iteration: in -> out ping-pong. With check_prev, a
// zero *d_changed flag copies in->out unchanged (CPU break semantics).
__global__ void lat_thin_sub(const unsigned char* __restrict__ d_in, unsigned char* __restrict__ d_out,
                             unsigned int* __restrict__ d_changed,
                             int tw, int th_img, int sub, int check_prev) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    size_t idx = (size_t)y * tw + x;
    unsigned char m = d_in[idx];
    if (check_prev && *d_changed == 0) { d_out[idx] = m; return; }
    unsigned char rem = 0;
    if (m) {
        int p2 = lat_at(d_in, tw, th_img, x, y - 1), p3 = lat_at(d_in, tw, th_img, x + 1, y - 1);
        int p4 = lat_at(d_in, tw, th_img, x + 1, y), p5 = lat_at(d_in, tw, th_img, x + 1, y + 1);
        int p6 = lat_at(d_in, tw, th_img, x, y + 1), p7 = lat_at(d_in, tw, th_img, x - 1, y + 1);
        int p8 = lat_at(d_in, tw, th_img, x - 1, y), p9 = lat_at(d_in, tw, th_img, x - 1, y - 1);
        int B = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
        if (B >= 2 && B <= 6) {
            int seq[8] = {p2, p3, p4, p5, p6, p7, p8, p9};
            int A = 0;
            for (int k = 0; k < 8; ++k) if (seq[k] == 0 && seq[(k + 1) % 8] == 1) ++A;
            if (A == 1) {
                bool ok = true;
                if (sub == 0) {
                    if (p2 * p4 * p6 != 0) ok = false;
                    if (p4 * p6 * p8 != 0) ok = false;
                } else {
                    if (p2 * p4 * p8 != 0) ok = false;
                    if (p2 * p6 * p8 != 0) ok = false;
                }
                if (ok) rem = 1;
            }
        }
    }
    if (rem) {
        d_out[idx] = 0;
        atomicOr(d_changed, 1u);
    } else {
        d_out[idx] = m;
    }
}

__global__ void lat_thin_write(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                               const unsigned char* __restrict__ d_mask,
                               char* __restrict__ dst_bytes, int dst_rb, int dst_premul,
                               int tw, int th_img) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    size_t idx = (size_t)y * tw + x;
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_rb) + x;
    if (!d_mask[idx]) { *dp = make_float4(0.0f, 0.0f, 0.0f, 0.0f); return; }
    int sx = lat_sample_coord(x, sw, tw);
    int sy = lat_sample_coord(y, sh, th_img);
    float4 pm = lat_sanitize(lat_read_premul(lat_read_raw(src_bytes, src_rb, sx, sy), src_unpremul));
    *dp = lat_write_convert(pm, dst_premul);
}

} // extern "C"
)CUDA";

enum CudaKernelIdx { K_PIXEL = 0, K_THIN_INIT, K_THIN_SUB, K_THIN_WRITE, K_COUNT };

// Host-side normalization identical to render_line_alpha_tools.
struct NormParams {
    int mode = 0;
    float thr = 0.5f;
    float gamma = 1.0f;
    int iters = 1;
    float fr = 0.0f, fg = 0.0f, fb = 0.0f;
    bool use_fill = false;
};

NormParams normalize_params(const animecomp::LineAlphaToolsParams& p) {
    auto finite_or = [](float v, float fb) { return std::isfinite(v) ? v : fb; };
    auto clamp01v = [](float v) { return animecomp::clamp01(std::isfinite(v) ? v : 0.0f); };
    NormParams n;
    n.mode = std::clamp(p.tool_mode, 0, 4);
    n.thr = std::clamp(finite_or(p.threshold, 0.5f), 0.0f, 1.0f);
    n.gamma = finite_or(p.gamma, 1.0f);
    if (!std::isfinite(n.gamma) || n.gamma <= 0.0f) n.gamma = 1.0f;
    n.gamma = std::clamp(n.gamma, 0.1f, 5.0f);
    n.iters = std::clamp(p.iterations, 1, 16);
    n.fr = clamp01v(p.fill_r); n.fg = clamp01v(p.fill_g); n.fb = clamp01v(p.fill_b);
    n.use_fill = p.use_fill_color;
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
    static const char* kNames[K_COUNT] = {"lat_pixel_modes", "lat_thin_init", "lat_thin_sub", "lat_thin_write"};
    cu::CompiledModule* mod = cu::get_or_compile(ctx, dev, kCudaKey, kCudaSource,
                                                 std::vector<const char*>(kNames, kNames + K_COUNT));
    if (!mod || !mod->ok) return false;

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

    if (np.mode != 2) {
        // Pixel-parallel modes: zero scratch.
        float thr = np.thr, gamma = np.gamma, fr = np.fr, fg = np.fg, fb = np.fb;
        int mode_i = np.mode, use_fill = np.use_fill ? 1 : 0;
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul,
                     (void*)&dst_bytes, &dst_rb, &dst_premul, &tw, &th_img,
                     &mode_i, &thr, &gamma, &fr, &fg, &fb, &use_fill};
        return cu::launch(mod->funcs[K_PIXEL], gx, gy, 1, 16, 16, 1, stream, a);
    }

    // Zhang-Suen thinning with ping-pong masks and a device change flag.
    cu::ScratchSlot* slot = cu::get_scratch_slot(ctx, stream, kCudaKey);
    if (!slot) return false;
    std::lock_guard<std::recursive_mutex> lock(slot->mutex);
    const size_t n = size_t(tw) * size_t(th_img);
    void* d_mask_a = cu::ensure_bytes(*slot, stream, 0, n);
    void* d_mask_b = cu::ensure_bytes(*slot, stream, 1, n);
    void* d_changed = cu::ensure_bytes(*slot, stream, 2, sizeof(unsigned int));
    if (!d_mask_a || !d_mask_b || !d_changed) return false;

    {
        float thr = np.thr;
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul,
                     &d_mask_a, &tw, &th_img, &thr};
        if (!cu::launch(mod->funcs[K_THIN_INIT], gx, gy, 1, 16, 16, 1, stream, a)) return false;
    }
    for (int it = 0; it < np.iters; ++it) {
        if (!cu::memset_d32_async(d_changed, 0, 1, stream)) return false;
        {
            int sub = 0, check_prev = 0;
            void* a[] = {&d_mask_a, &d_mask_b, &d_changed, &tw, &th_img, &sub, &check_prev};
            if (!cu::launch(mod->funcs[K_THIN_SUB], gx, gy, 1, 16, 16, 1, stream, a)) return false;
        }
        {
            int sub = 1, check_prev = 1;
            void* a[] = {&d_mask_b, &d_mask_a, &d_changed, &tw, &th_img, &sub, &check_prev};
            if (!cu::launch(mod->funcs[K_THIN_SUB], gx, gy, 1, 16, 16, 1, stream, a)) return false;
        }
    }
    {
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul,
                     &d_mask_a, (void*)&dst_bytes, &dst_rb, &dst_premul, &tw, &th_img};
        if (!cu::launch(mod->funcs[K_THIN_WRITE], gx, gy, 1, 16, 16, 1, stream, a)) return false;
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
                              int tw, int th_img, const animecomp::LineAlphaToolsParams& params) {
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
    animecomp::render_line_alpha_tools(fg, out, params);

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

class Effect : public OFX::ImageEffect {
public:
    explicit Effect(OfxImageEffectHandle handle) : OFX::ImageEffect(handle) {
        m_mode = fetchChoiceParam("toolMode");
        m_thr = fetchDoubleParam("threshold"); m_gamma = fetchDoubleParam("gamma");
        m_iters = fetchIntParam("iterations"); m_fill = fetchRGBParam("fillColor"); m_useFill = fetchBooleanParam("useFillColor");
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
        int tw = std::max(0, db.x2 - db.x1); int th_img = std::max(0, db.y2 - db.y1);
        if (tw <= 0 || th_img <= 0) { delete src; delete dst; return; }
        animecomp::LineAlphaToolsParams params;
        double v = 0; int iv = 0; bool bv = false; double cr=0,cg=0,cb=0;
        if (m_mode) { m_mode->getValueAtTime(time, iv); params.tool_mode = iv; }
        if (m_thr) { m_thr->getValueAtTime(time, v); params.threshold = float(v); }
        if (m_gamma) { m_gamma->getValueAtTime(time, v); params.gamma = float(v); }
        if (m_iters) { m_iters->getValueAtTime(time, iv); params.iterations = iv; }
        if (m_fill) { m_fill->getValueAtTime(time, cr, cg, cb); params.fill_r=float(cr); params.fill_g=float(cg); params.fill_b=float(cb); }
        if (m_useFill) { m_useFill->getValueAtTime(time, bv); params.use_fill_color = bv; }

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
        animecomp::render_line_alpha_tools(fg, out, params);
        write_image_ofx_fast(dst, out, tw, th_img);
        delete src; delete dst;
    }
private:
    OFX::ChoiceParam* m_mode = nullptr;
    OFX::DoubleParam* m_thr = nullptr; OFX::DoubleParam* m_gamma = nullptr;
    OFX::IntParam* m_iters = nullptr; OFX::RGBParam* m_fill = nullptr; OFX::BooleanParam* m_useFill = nullptr;
};

class Factory : public OFX::PluginFactoryHelper<Factory> {
public:
    Factory() : OFX::PluginFactoryHelper<Factory>(kPluginId, 1, 0) {}
    void describe(OFX::ImageEffectDescriptor& desc) override {
        desc.setLabel(kPluginLabel); desc.setPluginGrouping(kPluginGroup);
        desc.setPluginDescription("AC LineAlphaTools: line extraction, white keying, thinning, alpha fill and premultiply colour.");
        desc.addSupportedContext(OFX::eContextGeneral); desc.addSupportedContext(OFX::eContextFilter);
        desc.addSupportedBitDepth(OFX::eBitDepthFloat);
        desc.addSupportedBitDepth(OFX::eBitDepthUByte);
        desc.addSupportedBitDepth(OFX::eBitDepthUShort);
        desc.setSupportsTiles(false); desc.setSupportsMultiResolution(true);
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
        srcClip->addSupportedComponent(OFX::ePixelComponentRGBA); srcClip->setTemporalClipAccess(false); srcClip->setOptional(false);
        OFX::ClipDescriptor* dstClip = desc.defineClip(kOfxImageEffectOutputClipName);
        dstClip->addSupportedComponent(OFX::ePixelComponentRGBA); dstClip->setOptional(false);

        {
            OFX::ChoiceParamDescriptor* tm = desc.defineChoiceParam("toolMode"); tm->setLabel("Tool Mode"); tm->setScriptName("toolMode");
            tm->appendOption("LineExtraction"); tm->appendOption("WhiteKeying_LineMatte"); tm->appendOption("Thin"); tm->appendOption("AlphaFill"); tm->appendOption("PremultiplyColor");
            tm->setDefault(0); tm->setEnabled(true);
        }
        auto defineDouble = [&](const char* n, const char* lbl, double def, double lo, double hi) {
            OFX::DoubleParamDescriptor* p = desc.defineDoubleParam(n); p->setLabel(lbl); p->setScriptName(n); p->setDefault(def); p->setRange(lo, hi); p->setDisplayRange(lo, hi); p->setDoubleType(OFX::eDoubleTypeScale); p->setEnabled(true);
        };
        defineDouble("threshold", "Threshold", 0.5, 0.0, 1.0);
        defineDouble("gamma", "Gamma", 1.0, 0.1, 5.0);
        OFX::IntParamDescriptor* it = desc.defineIntParam("iterations"); it->setLabel("Iterations"); it->setScriptName("iterations"); it->setDefault(1); it->setRange(1, 16); it->setDisplayRange(1, 16); it->setEnabled(true);
        OFX::RGBParamDescriptor* fc = desc.defineRGBParam("fillColor"); fc->setLabel("Fill Color"); fc->setScriptName("fillColor"); fc->setDefault(0.0, 0.0, 0.0); fc->setEnabled(true);
        OFX::BooleanParamDescriptor* uf = desc.defineBooleanParam("useFillColor"); uf->setLabel("Use Fill Color"); uf->setScriptName("useFillColor"); uf->setDefault(false); uf->setEnabled(true);

    }
    OFX::ImageEffect* createInstance(OfxImageEffectHandle handle, OFX::ContextEnum) override { return new Effect(handle); }
};

} // namespace

OFX::PluginFactory* OFX_plugin_factory = new Factory();

namespace OFX {
namespace Plugin {
void getPluginIDs(OFX::PluginFactoryArray& ids) { ids.push_back(OFX_plugin_factory); }
} // namespace Plugin
} // namespace OFX
