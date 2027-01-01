// AC UVMap - OFX 1.4 plugin. See docs/contracts/p2-olm-core.md.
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
#include "animecomp/p2_olm.h"

using namespace animecomp::ofx;

namespace {

const char* kPluginId = "com.46slv.ac.uvmap";
const char* kPluginLabel = "AC UVMap";
const char* kPluginGroup = "AC";
const char* kBGClipName = "BG";
const char* kCudaKey = "uvmap_v1";

// Single kernel mirroring render_uv_map after the OFX premul reads:
// clip pixels are proportionally resampled to the tw x th target, then
// inline-sanitized; UV is read directly at (x, y) (the resampled uv image
// has target size), tex is bilinearly fetched over the target grid.
const char* kCudaSource = R"CUDA(
extern "C" {

__device__ __forceinline__ float uv_finite(float v) { return isfinite(v) ? v : 0.0f; }
__device__ __forceinline__ float uv_clamp01(float v) {
    v = uv_finite(v);
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}
__device__ __forceinline__ float uv_max0fin(float v) { v = uv_finite(v); return v > 0.0f ? v : 0.0f; }

__device__ __forceinline__ float4 uv_read_raw(const char* bytes, int rb, int x, int y) {
    return *(reinterpret_cast<const float4*>(bytes + (long long)y * rb) + x);
}

// OFX premul read + core sanitized premul pixel for one device pixel.
__device__ __forceinline__ float4 uv_sanitize_read(float4 s, int unpremul) {
    float pa = uv_clamp01(s.w);
    if (pa <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (unpremul) {
        return make_float4(uv_max0fin(uv_finite(s.x) * pa),
                           uv_max0fin(uv_finite(s.y) * pa),
                           uv_max0fin(uv_finite(s.z) * pa), pa);
    }
    return make_float4(uv_max0fin(s.x), uv_max0fin(s.y), uv_max0fin(s.z), pa);
}

__device__ __forceinline__ int uv_sample_coord(int i, int src_n, int dst_n) {
    int s = (src_n == dst_n) ? i : int((long long)i * src_n / (dst_n > 0 ? dst_n : 1));
    return s < 0 ? 0 : (s >= src_n ? src_n - 1 : s);
}

// Virtual target-space pixel: proportional resample of the device clip.
__device__ __forceinline__ float4 uv_tex_at(const char* bytes, int rb, int sw, int sh, int unpremul,
                                            int tw, int th, int x, int y) {
    int sx = uv_sample_coord(x, sw, tw);
    int sy = uv_sample_coord(y, sh, th);
    return uv_sanitize_read(uv_read_raw(bytes, rb, sx, sy), unpremul);
}

// write_image_ofx float conversion (premul -> stored pixel).
__device__ __forceinline__ float4 uv_write_convert(float4 p, int dst_premul) {
    float oa = uv_clamp01(p.w);
    float orr, og, ob;
    if (dst_premul) {
        if (oa <= 0.0f) { orr = og = ob = 0.0f; }
        else {
            orr = fminf(uv_finite(p.x), oa);
            og = fminf(uv_finite(p.y), oa);
            ob = fminf(uv_finite(p.z), oa);
        }
    } else {
        if (oa <= 1e-7f) { orr = og = ob = 0.0f; oa = 0.0f; }
        else {
            float inv = 1.0f / oa;
            orr = uv_clamp01(uv_finite(p.x) * inv);
            og = uv_clamp01(uv_finite(p.y) * inv);
            ob = uv_clamp01(uv_finite(p.z) * inv);
        }
    }
    return make_float4(orr, og, ob, oa);
}

__global__ void uvmap_render_kernel(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                                    const char* __restrict__ bg_bytes, int bg_rb, int bw, int bh, int bg_unpremul, int has_bg,
                                    char* __restrict__ dst_bytes, int dst_rb, int dst_premul,
                                    int tw, int th,
                                    float u_off, float v_off, float u_scale, float v_scale,
                                    int flip_v, int wrap) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th) return;
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_rb) + x;

    if (!has_bg) {
        float4 pm = uv_tex_at(src_bytes, src_rb, sw, sh, src_unpremul, tw, th, x, y);
        *dp = uv_write_convert(pm, dst_premul);
        return;
    }

    float4 puv = uv_tex_at(bg_bytes, bg_rb, bw, bh, bg_unpremul, tw, th, x, y);
    float mask = uv_clamp01(puv.w);
    if (mask <= 0.0f) { *dp = make_float4(0.0f, 0.0f, 0.0f, 0.0f); return; }

    float u = puv.x / mask;
    float v = puv.y / mask;
    if (!isfinite(u)) u = 0.0f;
    if (!isfinite(v)) v = 0.0f;
    u = u * u_scale + u_off;
    v = v * v_scale + v_off;
    if (flip_v) v = 1.0f - v;

    bool transparent = false;
    if (wrap == 0) {
        u = fminf(fmaxf(u, 0.0f), 1.0f);
        v = fminf(fmaxf(v, 0.0f), 1.0f);
    } else if (wrap == 1) {
        u = u - floorf(u);
        v = v - floorf(v);
        if (u >= 1.0f) u = 0.0f;
        if (v >= 1.0f) v = 0.0f;
        if (u < 0.0f) u = 0.0f;
        if (v < 0.0f) v = 0.0f;
    } else {
        if (u < 0.0f || u > 1.0f || v < 0.0f || v > 1.0f) transparent = true;
    }
    if (transparent) { *dp = make_float4(0.0f, 0.0f, 0.0f, 0.0f); return; }

    float sx = u * float(tw - 1);
    float sy = v * float(th - 1);
    // Fused bilinear over the virtual target-space tex grid (clamped coords).
    sx = fminf(fmaxf(sx, 0.0f), float(tw - 1));
    sy = fminf(fmaxf(sy, 0.0f), float(th - 1));
    int x0 = int(floorf(sx)), y0 = int(floorf(sy));
    int x1 = x0 + 1 < tw ? x0 + 1 : tw - 1;
    int y1 = y0 + 1 < th ? y0 + 1 : th - 1;
    float fx = sx - float(x0), fy = sy - float(y0);
    float4 p00 = uv_tex_at(src_bytes, src_rb, sw, sh, src_unpremul, tw, th, x0, y0);
    float4 p10 = uv_tex_at(src_bytes, src_rb, sw, sh, src_unpremul, tw, th, x1, y0);
    float4 p01 = uv_tex_at(src_bytes, src_rb, sw, sh, src_unpremul, tw, th, x0, y1);
    float4 p11 = uv_tex_at(src_bytes, src_rb, sw, sh, src_unpremul, tw, th, x1, y1);
    float sr = (p00.x * (1.0f - fx) + p10.x * fx) * (1.0f - fy) + (p01.x * (1.0f - fx) + p11.x * fx) * fy;
    float sg = (p00.y * (1.0f - fx) + p10.y * fx) * (1.0f - fy) + (p01.y * (1.0f - fx) + p11.y * fx) * fy;
    float sb = (p00.z * (1.0f - fx) + p10.z * fx) * (1.0f - fy) + (p01.z * (1.0f - fx) + p11.z * fx) * fy;
    float sa = (p00.w * (1.0f - fx) + p10.w * fx) * (1.0f - fy) + (p01.w * (1.0f - fx) + p11.w * fx) * fy;

    float oa = uv_clamp01(sa) * mask;
    float orr = uv_max0fin(sr) * mask;
    float og = uv_max0fin(sg) * mask;
    float ob = uv_max0fin(sb) * mask;
    if (oa <= 0.0f) { orr = og = ob = 0.0f; }
    *dp = uv_write_convert(make_float4(orr, og, ob, oa), dst_premul);
}

} // extern "C"
)CUDA";

// Host normalization identical to render_uv_map.
struct NormParams {
    float u_off = 0.0f, v_off = 0.0f, u_scale = 1.0f, v_scale = 1.0f;
    bool flip_v = false;
    int wrap = 0;
};

NormParams normalize_params(const animecomp::UVMapParams& p) {
    auto finite_or = [](float v, float fb) { return std::isfinite(v) ? v : fb; };
    NormParams n;
    n.u_off = finite_or(p.u_offset, 0.0f);
    n.v_off = finite_or(p.v_offset, 0.0f);
    n.u_scale = finite_or(p.u_scale, 1.0f);
    n.v_scale = finite_or(p.v_scale, 1.0f);
    if (n.u_scale == 0.0f) n.u_scale = 1.0f;
    if (n.v_scale == 0.0f) n.v_scale = 1.0f;
    n.flip_v = p.flip_v;
    n.wrap = std::clamp(p.wrap_mode, 0, 2);
    return n;
}

// Try the single-kernel CUDA path (zero scratch). False on any failure.
bool try_cuda_render(void* stream, OFX::Image* src, OFX::Image* bgimg, OFX::Image* dst,
                     int tw, int th, const NormParams& np) {
    namespace cu = animecomp::ofx::cuda;
    if (!cu::is_available()) return false;
    void* ctx = nullptr;
    int dev = -1;
    if (!cu::get_current_ctx_and_dev(ctx, dev)) return false;
    static const char* kNames[] = {"uvmap_render_kernel"};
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
    int src_unpremul = (src->getPreMultiplication() == OFX::eImageUnPreMultiplied) ? 1 : 0;
    int dst_premul = (dst->getPreMultiplication() != OFX::eImageUnPreMultiplied) ? 1 : 0;

    const char* bg_bytes = nullptr;
    int bg_rb = 0, bw = 0, bh = 0, bg_unpremul = 0, has_bg = 0;
    if (bgimg) {
        bg_bytes = static_cast<const char*>(bgimg->getPixelData());
        if (!bg_bytes) return false;
        OfxRectI bb = bgimg->getBounds();
        bw = std::max(0, bb.x2 - bb.x1); bh = std::max(0, bb.y2 - bb.y1);
        bg_rb = bgimg->getRowBytes();
        if (bw <= 0 || bh <= 0 || bg_rb == 0) return false;
        bg_unpremul = (bgimg->getPreMultiplication() == OFX::eImageUnPreMultiplied) ? 1 : 0;
        has_bg = 1;
    }

    float u_off = np.u_off, v_off = np.v_off, u_scale = np.u_scale, v_scale = np.v_scale;
    int flip_v = np.flip_v ? 1 : 0, wrap = np.wrap;
    unsigned gx = unsigned((tw + 15) / 16), gy = unsigned((th + 15) / 16);
    void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul,
                 (void*)&bg_bytes, &bg_rb, &bw, &bh, &bg_unpremul, &has_bg,
                 (void*)&dst_bytes, &dst_rb, &dst_premul, &tw, &th,
                 &u_off, &v_off, &u_scale, &v_scale, &flip_v, &wrap};
    return cu::launch(mod->funcs[0], gx, gy, 1, 16, 16, 1, stream, a);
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
bool cpu_fallback_from_device(void* stream, OFX::Image* src, OFX::Image* bgimg, OFX::Image* dst,
                              int tw, int th, const animecomp::UVMapParams& params) {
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
    animecomp::ImageRGBA tex, uvimg;
    bool src_premul = (src->getPreMultiplication() != OFX::eImageUnPreMultiplied);
    staged_read(src_host.data(), src_rb, sw, sh, src_premul, tex, tw, th);

    if (bgimg) {
        const char* bg_dev = static_cast<const char*>(bgimg->getPixelData());
        OfxRectI bb = bgimg->getBounds();
        int bw = std::max(0, bb.x2 - bb.x1), bh = std::max(0, bb.y2 - bb.y1);
        int bg_rb = bgimg->getRowBytes();
        if (!bg_dev || bw <= 0 || bh <= 0 || bg_rb <= 0) return false;
        const size_t bg_need = size_t(bg_rb) * size_t(bh - 1) + size_t(bw) * 16u;
        std::vector<char> bg_host(bg_need);
        if (!cu::memcpy_dtoh_sync(bg_host.data(), bg_dev, bg_need, stream)) return false;
        bool bg_premul = (bgimg->getPreMultiplication() != OFX::eImageUnPreMultiplied);
        staged_read(bg_host.data(), bg_rb, bw, bh, bg_premul, uvimg, tw, th);
    }

    animecomp::ImageRGBA out;
    animecomp::render_uv_map(tex, uvimg, out, params);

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

class UVMapEffect : public OFX::ImageEffect {
public:
    explicit UVMapEffect(OfxImageEffectHandle handle) : OFX::ImageEffect(handle) {
        m_uOffset = fetchDoubleParam("uOffset"); m_vOffset = fetchDoubleParam("vOffset");
        m_uScale = fetchDoubleParam("uScale"); m_vScale = fetchDoubleParam("vScale");
        m_flipV = fetchBooleanParam("flipV"); m_wrapMode = fetchChoiceParam("wrapMode");
    }
    void render(const OFX::RenderArguments& args) override {
        OFX::Clip* srcClip = fetchClip(kOfxImageEffectSimpleSourceClipName);
        OFX::Clip* bgClip = fetchClip(kBGClipName);
        OFX::Clip* dstClip = fetchClip(kOfxImageEffectOutputClipName);
        if (!srcClip || !dstClip) return;
        double time = args.time;
        OFX::Image* src = srcClip->fetchImage(time);
        OFX::Image* dst = dstClip->fetchImage(time);
        if (!src || !dst) { delete src; delete dst; return; }
        OfxRectI db = dst->getBounds();
        int tw = std::max(0, db.x2 - db.x1); int th = std::max(0, db.y2 - db.y1);
        if (tw <= 0 || th <= 0) { delete src; delete dst; return; }
        animecomp::UVMapParams params;
        double v = 0; bool bv = false; int iv = 0;
        if (m_uOffset) { m_uOffset->getValueAtTime(time, v); params.u_offset = float(v); }
        if (m_vOffset) { m_vOffset->getValueAtTime(time, v); params.v_offset = float(v); }
        if (m_uScale) { m_uScale->getValueAtTime(time, v); params.u_scale = float(v); }
        if (m_vScale) { m_vScale->getValueAtTime(time, v); params.v_scale = float(v); }
        if (m_flipV) { m_flipV->getValueAtTime(time, bv); params.flip_v = bv; }
        if (m_wrapMode) { m_wrapMode->getValueAtTime(time, iv); params.wrap_mode = iv; }

        OFX::Image* bgimg = nullptr;
        if (bgClip) {
            try { bgimg = bgClip->fetchImage(time); } catch (...) { bgimg = nullptr; }
        }

        const bool float_rgba = (src->getPixelDepth() == OFX::eBitDepthFloat &&
                                 dst->getPixelDepth() == OFX::eBitDepthFloat &&
                                 src->getPixelComponentCount() == 4 &&
                                 dst->getPixelComponentCount() == 4);
        const bool bg_float_rgba = !bgimg ||
            (bgimg->getPixelDepth() == OFX::eBitDepthFloat && bgimg->getPixelComponentCount() == 4);
        if (args.isEnabledCudaRender && float_rgba && bg_float_rgba) {
            NormParams np = normalize_params(params);
            if (!try_cuda_render(args.pCudaStream, src, bgimg, dst, tw, th, np)) {
                (void)cpu_fallback_from_device(args.pCudaStream, src, bgimg, dst, tw, th, params);
            }
            delete bgimg;
            delete src; delete dst;
            return;
        }

        // CPU path with reusable per-thread workspaces.
        thread_local animecomp::ImageRGBA tex;
        thread_local animecomp::ImageRGBA uvimg;
        thread_local animecomp::ImageRGBA out;
        read_image_as_premul_into(src, tex, tw, th);
        uvimg.width = 0; uvimg.height = 0; uvimg.data.clear();
        if (bgimg) {
            read_image_as_premul_into(bgimg, uvimg, tw, th);
        }
        animecomp::render_uv_map(tex, uvimg, out, params);
        write_image_ofx_fast(dst, out, tw, th);
        delete bgimg;
        delete src; delete dst;
    }
private:
    OFX::DoubleParam* m_uOffset = nullptr; OFX::DoubleParam* m_vOffset = nullptr;
    OFX::DoubleParam* m_uScale = nullptr; OFX::DoubleParam* m_vScale = nullptr;
    OFX::BooleanParam* m_flipV = nullptr; OFX::ChoiceParam* m_wrapMode = nullptr;
};
class UVMapFactory : public OFX::PluginFactoryHelper<UVMapFactory> {
public:
    UVMapFactory() : OFX::PluginFactoryHelper<UVMapFactory>(kPluginId, 1, 0) {}
    void describe(OFX::ImageEffectDescriptor& desc) override {
        desc.setLabel(kPluginLabel); desc.setPluginGrouping(kPluginGroup);
        desc.setPluginDescription("AC UVMap: maps a texture through a UV map (BG clip).");
        desc.addSupportedContext(OFX::eContextGeneral); desc.addSupportedContext(OFX::eContextFilter);
        desc.addSupportedBitDepth(OFX::eBitDepthFloat); desc.addSupportedBitDepth(OFX::eBitDepthUByte); desc.addSupportedBitDepth(OFX::eBitDepthUShort);
        desc.setSupportsTiles(false); desc.setSupportsMultiResolution(true); desc.setRenderThreadSafety(OFX::eRenderFullySafe);
        desc.setSupportsMultipleClipDepths(true); desc.setSupportsMultipleClipPARs(false);
        if (animecomp::ofx::cuda::is_available()) {
            desc.getPropertySet().propSetString(kOfxImageEffectPropCudaRenderSupported, "true");
            desc.getPropertySet().propSetString(kOfxImageEffectPropCudaStreamSupported, "true");
        }
    }
    void describeInContext(OFX::ImageEffectDescriptor& desc, OFX::ContextEnum) override {
        OFX::ClipDescriptor* srcClip = desc.defineClip(kOfxImageEffectSimpleSourceClipName);
        srcClip->addSupportedComponent(OFX::ePixelComponentRGBA); srcClip->setTemporalClipAccess(false); srcClip->setOptional(false);
        OFX::ClipDescriptor* bgClip = desc.defineClip(kBGClipName);
        bgClip->addSupportedComponent(OFX::ePixelComponentRGBA); bgClip->setTemporalClipAccess(false); bgClip->setOptional(true);
        OFX::ClipDescriptor* dstClip = desc.defineClip(kOfxImageEffectOutputClipName);
        dstClip->addSupportedComponent(OFX::ePixelComponentRGBA); dstClip->setOptional(false);
        auto defineDouble = [&](const char* name, const char* label, double def, double lo, double hi) {
            OFX::DoubleParamDescriptor* p = desc.defineDoubleParam(name); p->setLabel(label); p->setScriptName(name); p->setDefault(def); p->setRange(lo, hi); p->setDisplayRange(lo, hi); p->setDoubleType(OFX::eDoubleTypeScale); p->setEnabled(true);
        };
        defineDouble("uOffset", "U Offset", 0.0, -2.0, 2.0);
        defineDouble("vOffset", "V Offset", 0.0, -2.0, 2.0);
        defineDouble("uScale", "U Scale", 1.0, 0.01, 10.0);
        defineDouble("vScale", "V Scale", 1.0, 0.01, 10.0);
        OFX::BooleanParamDescriptor* fv = desc.defineBooleanParam("flipV"); fv->setLabel("Flip V"); fv->setScriptName("flipV"); fv->setDefault(false); fv->setEnabled(true);
        OFX::ChoiceParamDescriptor* wm = desc.defineChoiceParam("wrapMode"); wm->setLabel("Wrap Mode"); wm->setScriptName("wrapMode");
        wm->appendOption("Clamp"); wm->appendOption("Repeat"); wm->appendOption("Transparent"); wm->setDefault(0); wm->setEnabled(true);
    }
    OFX::ImageEffect* createInstance(OfxImageEffectHandle handle, OFX::ContextEnum) override { return new UVMapEffect(handle); }
};

} // namespace

OFX::PluginFactory* OFX_plugin_factory = new UVMapFactory();

namespace OFX {
namespace Plugin {
void getPluginIDs(OFX::PluginFactoryArray& ids) { ids.push_back(OFX_plugin_factory); }
} // namespace Plugin
} // namespace OFX
