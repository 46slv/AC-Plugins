// AC CelBlur - OFX 1.4 plugin (P1-9). See docs/contracts/p1-blur-morph.md.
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

const char* kPluginId = "com.46slv.ac.celblur";
const char* kPluginLabel = "AC CelBlur";
const char* kPluginGroup = "AC";
const char* kCudaKey = "celblur_v1";

// Kernels mirror render_cel_blur after the OFX premul read: sanitized
// premul working buffers, FP32 bilateral or shared-library Gaussian blur,
// alpha-boundary renormalization, exact write clamping.
const char* kCudaSource = R"CUDA(
extern "C" {

__device__ __forceinline__ float cb_finite(float v) { return isfinite(v) ? v : 0.0f; }
__device__ __forceinline__ float cb_clamp01(float v) {
    v = cb_finite(v);
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}
__device__ __forceinline__ float cb_max0fin(float v) { v = cb_finite(v); return v > 0.0f ? v : 0.0f; }

__device__ __forceinline__ int cb_sample_coord(int i, int src_n, int dst_n) {
    int s = (src_n == dst_n) ? i : int((long long)i * src_n / (dst_n > 0 ? dst_n : 1));
    return s < 0 ? 0 : (s >= src_n ? src_n - 1 : s);
}

__device__ __forceinline__ float4 cb_read_raw(const char* bytes, int rb, int x, int y) {
    return *(reinterpret_cast<const float4*>(bytes + (long long)y * rb) + x);
}

// OFX premul read pixel (may carry negative RGB; sanitized by the core step).
__device__ __forceinline__ float4 cb_read_premul(float4 s, int unpremul) {
    float pa = cb_clamp01(s.w);
    if (pa <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (unpremul) {
        return make_float4(cb_finite(s.x) * pa, cb_finite(s.y) * pa, cb_finite(s.z) * pa, pa);
    }
    return make_float4(cb_finite(s.x), cb_finite(s.y), cb_finite(s.z), pa);
}

// Core sanitized premul pixel.
__device__ __forceinline__ float4 cb_sanitize(float4 pm_read) {
    float a = cb_clamp01(pm_read.w);
    if (a <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return make_float4(cb_max0fin(pm_read.x), cb_max0fin(pm_read.y), cb_max0fin(pm_read.z), a);
}

// write_image_ofx float conversion (premul -> stored pixel).
__device__ __forceinline__ float4 cb_write_convert(float4 p, int dst_premul) {
    float oa = cb_clamp01(p.w);
    float orr, og, ob;
    if (dst_premul) {
        if (oa <= 0.0f) { orr = og = ob = 0.0f; }
        else {
            orr = fminf(cb_finite(p.x), oa);
            og = fminf(cb_finite(p.y), oa);
            ob = fminf(cb_finite(p.z), oa);
        }
    } else {
        if (oa <= 1e-7f) { orr = og = ob = 0.0f; oa = 0.0f; }
        else {
            float inv = 1.0f / oa;
            orr = cb_clamp01(cb_finite(p.x) * inv);
            og = cb_clamp01(cb_finite(p.y) * inv);
            ob = cb_clamp01(cb_finite(p.z) * inv);
        }
    }
    return make_float4(orr, og, ob, oa);
}

__global__ void cb_passthrough(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                               char* __restrict__ dst_bytes, int dst_rb, int dst_premul,
                               int tw, int th_img) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    int sx = cb_sample_coord(x, sw, tw);
    int sy = cb_sample_coord(y, sh, th_img);
    float4 pm = cb_sanitize(cb_read_premul(cb_read_raw(src_bytes, src_rb, sx, sy), src_unpremul));
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_rb) + x;
    *dp = cb_write_convert(pm, dst_premul);
}

__global__ void cb_load_sanitized(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                                  float4* __restrict__ d_cur, int tw, int th_img) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    int sx = cb_sample_coord(x, sw, tw);
    int sy = cb_sample_coord(y, sh, th_img);
    d_cur[(size_t)y * tw + x] = cb_sanitize(cb_read_premul(cb_read_raw(src_bytes, src_rb, sx, sy), src_unpremul));
}

__global__ void cb_to_straight(const float4* __restrict__ d_cur, float4* __restrict__ d_aux, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float4 c = d_cur[idx];
    float a = cb_clamp01(c.w);
    float sr = 0.0f, sg = 0.0f, sb = 0.0f;
    if (a > 1e-7f) {
        float inv = 1.0f / a;
        sr = cb_max0fin(c.x) * inv;
        sg = cb_max0fin(c.y) * inv;
        sb = cb_max0fin(c.z) * inv;
    }
    d_aux[idx] = make_float4(sr, sg, sb, a);
}

// FP32 bilateral iteration over straight RGBA (never FP64 on GeForce).
__global__ void cb_bilateral_iter(const float4* __restrict__ d_aux, float4* __restrict__ d_next,
                                  int tw, int th_img, int kr, float inv2sc2, float inv2s2, int protect) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    size_t ci = (size_t)y * tw + x;
    float4 cen = d_aux[ci];
    float wsum = 0.0f, ar = 0.0f, ag = 0.0f, ab = 0.0f;
    for (int dy = -kr; dy <= kr; ++dy) {
        int ny = y + dy;
        ny = ny < 0 ? 0 : (ny >= th_img ? th_img - 1 : ny);
        for (int dx = -kr; dx <= kr; ++dx) {
            int nx = x + dx;
            nx = nx < 0 ? 0 : (nx >= tw ? tw - 1 : nx);
            float4 np = d_aux[(size_t)ny * tw + nx];
            float dr = np.x - cen.x, dg = np.y - cen.y, db = np.z - cen.z;
            float dist2 = dr * dr + dg * dg + db * db;
            float wc = expf(-dist2 * inv2sc2);
            float ws = expf(-float(dx * dx + dy * dy) * inv2s2);
            float wa = protect ? np.w : 1.0f;
            float weight = wc * ws * wa;
            wsum += weight;
            ar += weight * np.x;
            ag += weight * np.y;
            ab += weight * np.z;
        }
    }
    float orig_a = cen.w;
    float sr = 0.0f, sg = 0.0f, sb = 0.0f;
    if (wsum > 0.0f) { sr = ar / wsum; sg = ag / wsum; sb = ab / wsum; }
    d_next[ci] = make_float4(sr * orig_a, sg * orig_a, sb * orig_a, orig_a);
}

__global__ void cb_protect_alpha_norm(const float4* __restrict__ d_cur, float4* __restrict__ d_next, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float orig_a = cb_clamp01(d_cur[idx].w);
    float4 bl = d_next[idx];
    float ba = bl.w;
    float denom = (ba > 1e-6f && isfinite(ba)) ? ba : 1.0f;
    float sr = cb_max0fin(bl.x) / denom;
    float sg = cb_max0fin(bl.y) / denom;
    float sb = cb_max0fin(bl.z) / denom;
    d_next[idx] = make_float4(sr * orig_a, sg * orig_a, sb * orig_a, orig_a);
}

__global__ void cb_store_dst(const float4* __restrict__ d_cur,
                             char* __restrict__ dst_bytes, int dst_rb, int dst_premul,
                             int tw, int th_img) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    float4 pm = d_cur[(size_t)y * tw + x];
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_rb) + x;
    *dp = cb_write_convert(pm, dst_premul);
}

} // extern "C"
)CUDA";

enum CudaKernelIdx { K_PASS = 0, K_LOAD, K_TO_STRAIGHT, K_BILATERAL, K_PROTECT, K_STORE, K_COUNT };

// Host-side normalization identical to render_cel_blur.
struct NormParams {
    float radius = 0.0f;
    float edge = 0.0f;
    float sigma = 0.5f;
    int iterations = 1;
    bool protect = true;
    int kr = 0;
    float inv2sc2 = 0.0f;
    float inv2s2 = 0.0f;
};

NormParams normalize_params(const animecomp::CelBlurParams& p) {
    auto finite_or = [](float v, float fb) { return std::isfinite(v) ? v : fb; };
    NormParams n;
    n.radius = finite_or(p.radius, 0.0f);
    n.edge = finite_or(p.edge_preserve, 0.0f);
    n.iterations = std::clamp(p.iterations, 1, 4);
    n.protect = p.protect_alpha_boundary;
    n.sigma = std::max(0.5f, n.radius * 0.5f);
    if (n.edge > 0.0f) {
        float sigma_c = std::max(0.02f, (1.0f - animecomp::clamp01(n.edge)) * 0.5f);
        n.kr = int(std::ceil(3.0f * n.sigma));
        n.inv2sc2 = 1.0f / (2.0f * sigma_c * sigma_c);
        n.inv2s2 = 1.0f / (2.0f * n.sigma * n.sigma);
    }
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
    static const char* kNames[K_COUNT] = {"cb_passthrough", "cb_load_sanitized", "cb_to_straight",
                                          "cb_bilateral_iter", "cb_protect_alpha_norm", "cb_store_dst"};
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

    if (np.radius <= 0.0f) {
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul,
                     (void*)&dst_bytes, &dst_rb, &dst_premul, &tw, &th_img};
        return cu::launch(mod->funcs[K_PASS], gx, gy, 1, 16, 16, 1, stream, a);
    }

    void* d_cur = cu::ensure_bytes(*slot, stream, 0, n * 4u * sizeof(float));
    void* d_next = cu::ensure_bytes(*slot, stream, 1, n * 4u * sizeof(float));
    void* d_aux = cu::ensure_bytes(*slot, stream, 2, n * 4u * sizeof(float));
    if (!d_cur || !d_next || !d_aux) return false;

    {
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul, &d_cur, &tw, &th_img};
        if (!cu::launch(mod->funcs[K_LOAD], gx, gy, 1, 16, 16, 1, stream, a)) return false;
    }

    int ni = int(n);
    if (size_t(ni) != n) return false;
    const unsigned flat_gx = unsigned((ni + 255) / 256);
    for (int it = 0; it < np.iterations; ++it) {
        if (np.edge > 0.0f) {
            {
                void* a[] = {&d_cur, &d_aux, &ni};
                if (!cu::launch(mod->funcs[K_TO_STRAIGHT], flat_gx, 1, 1, 256, 1, 1, stream, a)) return false;
            }
            {
                int kr = np.kr, protect = np.protect ? 1 : 0;
                float inv2sc2 = np.inv2sc2, inv2s2 = np.inv2s2;
                void* a[] = {&d_aux, &d_next, &tw, &th_img, &kr, &inv2sc2, &inv2s2, &protect};
                if (!cu::launch(mod->funcs[K_BILATERAL], gx, gy, 1, 16, 16, 1, stream, a)) return false;
            }
        } else if (np.protect) {
            if (!cu::gaussian_blur_rgba(ctx, dev, stream, d_cur, d_next, tw, th_img, np.sigma, *slot, 2, 3, 1.0f, 0)) return false;
            void* a[] = {&d_cur, &d_next, &ni};
            if (!cu::launch(mod->funcs[K_PROTECT], flat_gx, 1, 1, 256, 1, 1, stream, a)) return false;
        } else {
            if (!cu::gaussian_blur_rgba(ctx, dev, stream, d_cur, d_next, tw, th_img, np.sigma, *slot, 2, 3, 1.0f, 0)) return false;
        }
        void* tmp = d_cur; d_cur = d_next; d_next = tmp;
    }

    {
        void* a[] = {&d_cur, (void*)&dst_bytes, &dst_rb, &dst_premul, &tw, &th_img};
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
                              int tw, int th_img, const animecomp::CelBlurParams& params) {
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
    animecomp::render_cel_blur(fg, out, params);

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

class CelBlurEffect : public OFX::ImageEffect {
public:
    explicit CelBlurEffect(OfxImageEffectHandle handle) : OFX::ImageEffect(handle) {
        m_radius = fetchDoubleParam("radius");
        m_protect = fetchBooleanParam("protectAlphaBoundary");
        m_edge = fetchDoubleParam("edgePreserve");
        m_iters = fetchIntParam("iterations");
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

        animecomp::CelBlurParams params;
        double v = 0.0;
        if (m_radius) { m_radius->getValueAtTime(time, v); params.radius = float(v); }
        bool bv = true;
        if (m_protect) m_protect->getValueAtTime(time, bv); params.protect_alpha_boundary = bv;
        if (m_edge) { m_edge->getValueAtTime(time, v); params.edge_preserve = float(v); }
        int iv = 1;
        if (m_iters) m_iters->getValueAtTime(time, iv); params.iterations = iv;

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
        animecomp::render_cel_blur(fg, out, params);
        write_image_ofx_fast(dst, out, tw, th_img);
        delete src; delete dst;
    }

private:
    OFX::DoubleParam* m_radius = nullptr;
    OFX::BooleanParam* m_protect = nullptr;
    OFX::DoubleParam* m_edge = nullptr;
    OFX::IntParam* m_iters = nullptr;
};

class CelBlurFactory : public OFX::PluginFactoryHelper<CelBlurFactory> {
public:
    CelBlurFactory() : OFX::PluginFactoryHelper<CelBlurFactory>(kPluginId, 1, 0) {}
    void describe(OFX::ImageEffectDescriptor& desc) override {
        desc.setLabel(kPluginLabel);
        desc.setPluginGrouping(kPluginGroup);
        desc.setPluginDescription("AC CelBlur: OLM-style alpha/color-edge protected blur for cels.");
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
        defineDouble("radius", "Radius", 4.0, 0.0, 100.0);
        OFX::BooleanParamDescriptor* prot = desc.defineBooleanParam("protectAlphaBoundary");
        prot->setLabel("Protect Alpha Boundary"); prot->setScriptName("protectAlphaBoundary");
        prot->setDefault(true); prot->setEnabled(true);
        defineDouble("edgePreserve", "Edge Preserve", 0.0, 0.0, 1.0);
        OFX::IntParamDescriptor* iters = desc.defineIntParam("iterations");
        iters->setLabel("Iterations"); iters->setScriptName("iterations"); iters->setDefault(1);
        iters->setRange(1, 4); iters->setDisplayRange(1, 4); iters->setEnabled(true);

    }
    OFX::ImageEffect* createInstance(OfxImageEffectHandle handle, OFX::ContextEnum) override {
        return new CelBlurEffect(handle);
    }
};

} // namespace

OFX::PluginFactory* OFX_plugin_factory = new CelBlurFactory();

namespace OFX {
namespace Plugin {
void getPluginIDs(OFX::PluginFactoryArray& ids) { ids.push_back(OFX_plugin_factory); }
} // namespace Plugin
} // namespace OFX
