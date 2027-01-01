// AC AnimeSmoother - OFX 1.4 plugin. See docs/contracts/p2-olm-core.md.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "ofxCore.h"
#include "ofxsImageEffect.h"
#include "ofxsMultiThread.h"
#include "ofxsParam.h"

#include "ofx_plugin_base.h"
#include "ofx_cuda_runtime.h"
#include "animecomp/p2_olm.h"

using namespace animecomp::ofx;

namespace {

const char* kPluginId = "com.46slv.ac.animesmoother";
const char* kPluginLabel = "AC AnimeSmoother";
const char* kPluginGroup = "AC";
const char* kCudaKey = "animesmoother";

// CUDA kernels mirror render_anime_smoother (core/src/p2_olm.cpp) exactly:
// sanitize+straight/luma precompute, per-pair edge flags, then flat-copy or
// perpendicular edge-run weighted blend with inline premul sanitization.
const char* kCudaSource = R"CUDA(
extern "C" {

__device__ __forceinline__ float sm_finite(float v) { return isfinite(v) ? v : 0.0f; }
__device__ __forceinline__ float sm_clamp01(float v) {
    v = sm_finite(v);
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}
__device__ __forceinline__ float sm_max0(float v) { v = sm_finite(v); return v > 0.0f ? v : 0.0f; }

// Sanitized premul pixel from a raw source pixel (matches
// read_image_as_premul + sanitized_premul_copy), plus straight RGB + luma.
__device__ __forceinline__ void sm_sanitize_pixel(float r, float g, float b, float a,
                                                  int unpremul_src,
                                                  float4& cur, float4& str)
{
    r = sm_finite(r); g = sm_finite(g); b = sm_finite(b); a = sm_finite(a);
    float pa = sm_clamp01(a);
    float pr = 0.0f, pg = 0.0f, pb = 0.0f;
    if (pa > 0.0f) {
        if (unpremul_src) {
            pr = sm_max0(r * pa); pg = sm_max0(g * pa); pb = sm_max0(b * pa);
        } else {
            pr = sm_max0(r); pg = sm_max0(g); pb = sm_max0(b);
        }
    } else {
        pa = 0.0f;
    }
    cur = make_float4(pr, pg, pb, pa);
    float sr = 0.0f, sg = 0.0f, sb = 0.0f;
    if (pa > 1e-7f) {
        float inv = 1.0f / pa;
        sr = sm_finite(pr * inv); sg = sm_finite(pg * inv); sb = sm_finite(pb * inv);
    }
    str = make_float4(sr, sg, sb, 0.2126f * sr + 0.7152f * sg + 0.0722f * sb);
}

__device__ __forceinline__ float sm_edge_metric(float4 sa, float4 sb, float aa, float ba, int alpha_aware) {
    float m = fabsf(sa.w - sb.w);
    float md = fmaxf(fabsf(sa.x - sb.x), fmaxf(fabsf(sa.y - sb.y), fabsf(sa.z - sb.z)));
    m = fmaxf(m, 0.5f * md);
    if (alpha_aware) m = fmaxf(m, fabsf(sm_clamp01(aa) - sm_clamp01(ba)));
    return isfinite(m) ? m : 0.0f;
}

// write_image_ofx float conversion (premul img -> dst stored pixel).
__device__ __forceinline__ float4 sm_write_convert(float4 p, int dst_premul) {
    float oa = sm_clamp01(p.w);
    float orr, og, ob;
    if (dst_premul) {
        if (oa <= 0.0f) { orr = og = ob = 0.0f; }
        else {
            orr = fminf(sm_finite(p.x), oa);
            og = fminf(sm_finite(p.y), oa);
            ob = fminf(sm_finite(p.z), oa);
        }
    } else {
        if (oa <= 1e-7f) { orr = og = ob = 0.0f; oa = 0.0f; }
        else {
            float inv = 1.0f / oa;
            orr = sm_clamp01(sm_finite(p.x) * inv);
            og = sm_clamp01(sm_finite(p.y) * inv);
            ob = sm_clamp01(sm_finite(p.z) * inv);
        }
    }
    return make_float4(orr, og, ob, oa);
}

__device__ __forceinline__ bool sm_edge_between(const unsigned char* hedge, const unsigned char* vedge,
                                                int w, int ax, int ay, int bx, int by) {
    if (ay == by) return hedge[(size_t)ay * w + (size_t)(ax < bx ? ax : bx)] != 0;
    return vedge[(size_t)(ay < by ? ay : by) * w + (size_t)ax] != 0;
}

__global__ void sm_sanitize_prep(const char* __restrict__ src_bytes, int src_row_bytes,
                                 int w, int h, int unpremul_src,
                                 float4* __restrict__ d_cur, float4* __restrict__ d_str)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    const float4* sp = reinterpret_cast<const float4*>(src_bytes + (long long)y * src_row_bytes) + x;
    float4 s = *sp;
    float4 cur, str;
    sm_sanitize_pixel(s.x, s.y, s.z, s.w, unpremul_src, cur, str);
    size_t i = (size_t)y * w + x;
    d_cur[i] = cur;
    d_str[i] = str;
}

__global__ void sm_build_edges(const float4* __restrict__ d_cur, const float4* __restrict__ d_str,
                               int w, int h, float thr, int alpha_aware,
                               unsigned char* __restrict__ d_hedge, unsigned char* __restrict__ d_vedge)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    size_t i = (size_t)y * w + x;
    float4 s = d_str[i];
    unsigned char he = 0, ve = 0;
    if (x + 1 < w) {
        float4 sb = d_str[i + 1];
        he = (sm_edge_metric(s, sb, d_cur[i].w, d_cur[i + 1].w, alpha_aware) >= thr) ? 1 : 0;
    }
    if (y + 1 < h) {
        float4 sb = d_str[i + (size_t)w];
        ve = (sm_edge_metric(s, sb, d_cur[i].w, d_cur[i + (size_t)w].w, alpha_aware) >= thr) ? 1 : 0;
    }
    d_hedge[i] = he;
    d_vedge[i] = ve;
}

__global__ void sm_smooth_write(const float4* __restrict__ d_cur,
                                const unsigned char* __restrict__ d_hedge,
                                const unsigned char* __restrict__ d_vedge,
                                char* __restrict__ dst_bytes, int dst_row_bytes,
                                int w, int h,
                                int x_lo, int y_lo, int cols, int rows,
                                float strength, int search, int dst_premul)
{
    int x = x_lo + blockIdx.x * blockDim.x + threadIdx.x;
    int y = y_lo + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= x_lo + cols || y >= y_lo + rows) return;
    size_t i = (size_t)y * w + x;
    float4 p = d_cur[i];
    bool eR = (x + 1 < w) && d_hedge[i];
    bool eL = (x > 0) && d_hedge[i - 1];
    bool eD = (y + 1 < h) && d_vedge[i];
    bool eU = (y > 0) && d_vedge[i - (size_t)w];
    float4 outp;
    if (!(eR || eL || eD || eU)) {
        outp = p;
    } else {
        const int dxs[4] = {1, -1, 0, 0};
        const int dys[4] = {0, 0, 1, -1};
        const bool act[4] = {eR, eL, eD, eU};
        double acc_r = p.x, acc_g = p.y, acc_b = p.z, acc_a = p.w;
        double wsum = 1.0;
        for (int di = 0; di < 4; ++di) {
            if (!act[di]) continue;
            int dx = dxs[di], dy = dys[di];
            int nx = x + dx, ny = y + dy;
            float4 q = d_cur[(size_t)ny * w + nx];
            int px = -dy, py = dx;
            int run = 1;
            for (int s = 1; s <= search; ++s) {
                int ax = x + px * s, ay = y + py * s;
                int bx = nx + px * s, by = ny + py * s;
                if (ax < 0 || ax >= w || ay < 0 || ay >= h || bx < 0 || bx >= w || by < 0 || by >= h) break;
                if (sm_edge_between(d_hedge, d_vedge, w, ax, ay, bx, by)) ++run; else break;
            }
            for (int s = 1; s <= search; ++s) {
                int ax = x - px * s, ay = y - py * s;
                int bx = nx - px * s, by = ny - py * s;
                if (ax < 0 || ax >= w || ay < 0 || ay >= h || bx < 0 || bx >= w || by < 0 || by >= h) break;
                if (sm_edge_between(d_hedge, d_vedge, w, ax, ay, bx, by)) ++run; else break;
            }
            double frac = double(run < search + 1 ? run : search + 1) - 1.0;
            frac /= double(search > 1 ? search : 1);
            double wi = 0.60 - 0.45 * frac;
            if (wi < 0.15) wi = 0.15;
            acc_r += wi * double(q.x); acc_g += wi * double(q.y);
            acc_b += wi * double(q.z); acc_a += wi * double(q.w);
            wsum += wi;
        }
        float invs = 1.0f - strength;
        float br = p.x * invs + float(acc_r / wsum) * strength;
        float bg = p.y * invs + float(acc_g / wsum) * strength;
        float bb = p.z * invs + float(acc_b / wsum) * strength;
        float ba = p.w * invs + float(acc_a / wsum) * strength;
        float oa = sm_clamp01(ba);
        float orr = sm_max0(br), og = sm_max0(bg), ob = sm_max0(bb);
        if (oa <= 0.0f) { orr = og = ob = 0.0f; }
        outp = make_float4(orr, og, ob, oa);
    }
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_row_bytes) + x;
    *dp = sm_write_convert(outp, dst_premul);
}

__global__ void sm_direct_write(const char* __restrict__ src_bytes, int src_row_bytes,
                                char* __restrict__ dst_bytes, int dst_row_bytes,
                                int w, int h,
                                int x_lo, int y_lo, int cols, int rows,
                                int unpremul_src, int dst_premul)
{
    int x = x_lo + blockIdx.x * blockDim.x + threadIdx.x;
    int y = y_lo + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= x_lo + cols || y >= y_lo + rows) return;
    const float4* sp = reinterpret_cast<const float4*>(src_bytes + (long long)y * src_row_bytes) + x;
    float4 s = *sp;
    float4 cur, str;
    sm_sanitize_pixel(s.x, s.y, s.z, s.w, unpremul_src, cur, str);
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_row_bytes) + x;
    *dp = sm_write_convert(cur, dst_premul);
}

} // extern "C"
)CUDA";

enum CudaKernelIdx { K_PREP = 0, K_EDGES, K_SMOOTH, K_DIRECT, K_COUNT };

// Normalized parameters, identical to the core's normalization.
struct NormParams {
    float strength = 0.0f;      // raw (<=0 selects the direct path)
    float strength_clamped = 0.0f;
    float thr = 0.08f;
    int search = 8;
    bool alpha_aware = true;
};

NormParams normalize_params(const animecomp::AnimeSmootherParams& p) {
    NormParams n;
    n.strength = std::isfinite(p.strength) ? p.strength : 0.0f;
    n.strength_clamped = animecomp::clamp01(n.strength);
    float thr = std::isfinite(p.edge_threshold) ? p.edge_threshold : 0.08f;
    n.thr = std::clamp(thr, 0.0f, 1.0f);
    n.search = std::clamp(p.search_length, 1, 64);
    n.alpha_aware = p.alpha_aware;
    return n;
}

// Render-window intersection in dst-relative pixel coordinates. An empty
// render window is treated as the full frame (some hosts leave it unset).
void render_rect_relative(const OFX::RenderArguments& args, OfxRectI dst_bounds, int tw, int th,
                          int& x_lo, int& y_lo, int& cols, int& rows) {
    int rw_x1 = dst_bounds.x1, rw_y1 = dst_bounds.y1, rw_x2 = dst_bounds.x2, rw_y2 = dst_bounds.y2;
    if (args.renderWindow.x2 > args.renderWindow.x1 && args.renderWindow.y2 > args.renderWindow.y1) {
        rw_x1 = args.renderWindow.x1; rw_y1 = args.renderWindow.y1;
        rw_x2 = args.renderWindow.x2; rw_y2 = args.renderWindow.y2;
    }
    x_lo = std::clamp(std::max(dst_bounds.x1, rw_x1) - dst_bounds.x1, 0, tw);
    y_lo = std::clamp(std::max(dst_bounds.y1, rw_y1) - dst_bounds.y1, 0, th);
    int x_hi = std::clamp(std::min(dst_bounds.x2, rw_x2) - dst_bounds.x1, 0, tw);
    int y_hi = std::clamp(std::min(dst_bounds.y2, rw_y2) - dst_bounds.y1, 0, th);
    cols = std::max(0, x_hi - x_lo);
    rows = std::max(0, y_hi - y_lo);
}

// Try the native Resolve CUDA path. Returns false on any failure before a
// successful launch sequence; the caller then runs the CPU path over
// host-staged copies (GPU pointers are never dereferenced on the CPU).
bool try_cuda_render(const OFX::RenderArguments& args, OFX::Image* src, OFX::Image* dst,
                     int tw, int th, const NormParams& np) {
    namespace cu = animecomp::ofx::cuda;
    if (!cu::is_available()) return false;
    void* ctx = nullptr;
    int dev = -1;
    if (!cu::get_current_ctx_and_dev(ctx, dev)) return false;
    static const char* kNames[K_COUNT] = {"sm_sanitize_prep", "sm_build_edges", "sm_smooth_write", "sm_direct_write"};
    cu::CompiledModule* mod = cu::get_or_compile(ctx, dev, kCudaKey, kCudaSource,
                                                 std::vector<const char*>(kNames, kNames + K_COUNT));
    if (!mod || !mod->ok) return false;
    void* stream = args.pCudaStream;
    cu::ScratchSlot* slot = cu::get_scratch_slot(ctx, stream, kCudaKey);
    if (!slot) return false;
    std::lock_guard<std::recursive_mutex> lock(slot->mutex);

    const size_t pix = size_t(tw) * size_t(th);
    const char* src_bytes = static_cast<const char*>(src->getPixelData());
    char* dst_bytes = static_cast<char*>(dst->getPixelData());
    if (!src_bytes || !dst_bytes) return false;
    int src_rb = src->getRowBytes();
    int dst_rb = dst->getRowBytes();
    if (src_rb == 0 || dst_rb == 0) return false;
    int unpremul_src = (src->getPreMultiplication() == OFX::eImageUnPreMultiplied) ? 1 : 0;
    int dst_premul = (dst->getPreMultiplication() != OFX::eImageUnPreMultiplied) ? 1 : 0;

    int x_lo = 0, y_lo = 0, cols = tw, rows = th;
    render_rect_relative(args, dst->getBounds(), tw, th, x_lo, y_lo, cols, rows);
    if (cols <= 0 || rows <= 0) return true; // nothing to write

    const unsigned gx = unsigned((tw + 15) / 16), gy = unsigned((th + 15) / 16);
    const unsigned cgx = unsigned((cols + 15) / 16), cgy = unsigned((rows + 15) / 16);

    if (np.strength <= 0.0f) {
        // Single kernel: sanitize src and write dst directly.
        void* a[] = {(void*)&src_bytes, &src_rb, (void*)&dst_bytes, &dst_rb, &tw, &th,
                     &x_lo, &y_lo, &cols, &rows, &unpremul_src, &dst_premul};
        return cu::launch(mod->funcs[K_DIRECT], cgx, cgy, 1, 16, 16, 1, stream, a);
    }

    void* d_cur = cu::ensure_bytes(*slot, stream, 0, pix * 16u);
    void* d_str = cu::ensure_bytes(*slot, stream, 1, pix * 16u);
    void* d_hedge = cu::ensure_bytes(*slot, stream, 2, pix);
    void* d_vedge = cu::ensure_bytes(*slot, stream, 3, pix);
    if (!d_cur || !d_str || !d_hedge || !d_vedge) return false;

    float thr = np.thr;
    int alpha_aware = np.alpha_aware ? 1 : 0;
    {
        void* a[] = {(void*)&src_bytes, &src_rb, &tw, &th, &unpremul_src, &d_cur, &d_str};
        if (!cu::launch(mod->funcs[K_PREP], gx, gy, 1, 16, 16, 1, stream, a)) return false;
    }
    {
        void* a[] = {&d_cur, &d_str, &tw, &th, &thr, &alpha_aware, &d_hedge, &d_vedge};
        if (!cu::launch(mod->funcs[K_EDGES], gx, gy, 1, 16, 16, 1, stream, a)) return false;
    }
    {
        float strength = np.strength_clamped;
        int search = np.search;
        void* a[] = {&d_cur, &d_hedge, &d_vedge, (void*)&dst_bytes, &dst_rb, &tw, &th,
                     &x_lo, &y_lo, &cols, &rows, &strength, &search, &dst_premul};
        if (!cu::launch(mod->funcs[K_SMOOTH], cgx, cgy, 1, 16, 16, 1, stream, a)) return false;
    }
    return true;
}

// CPU fallback when the images live on the GPU but CUDA rendering failed:
// stage src to host, run the optimized CPU core, stage dst back. Never
// dereferences a device pointer on the CPU.
bool cpu_fallback_from_device(const OFX::RenderArguments& args, OFX::Image* src, OFX::Image* dst,
                              int tw, int th, const animecomp::AnimeSmootherParams& params) {
    namespace cu = animecomp::ofx::cuda;
    if (!cu::is_available()) return false;
    const char* src_dev = static_cast<const char*>(src->getPixelData());
    char* dst_dev = static_cast<char*>(dst->getPixelData());
    if (!src_dev || !dst_dev) return false;
    int src_rb = src->getRowBytes();
    int dst_rb = dst->getRowBytes();
    if (src_rb <= 0 || dst_rb <= 0) return false;
    void* stream = args.pCudaStream;
    const size_t src_need = size_t(src_rb) * size_t(th - 1) + size_t(tw) * 16u;
    const size_t dst_need = size_t(dst_rb) * size_t(th - 1) + size_t(tw) * 16u;
    std::vector<char> src_host(src_need), dst_host(dst_need, 0);
    if (!cu::memcpy_dtoh_sync(src_host.data(), src_dev, src_need, stream)) return false;

    bool premul_src = (src->getPreMultiplication() != OFX::eImageUnPreMultiplied);
    animecomp::ImageRGBA fg(tw, th, animecomp::AlphaMode::Premultiplied);
    for (int y = 0; y < th; ++y) {
        const float* srow = reinterpret_cast<const float*>(src_host.data() + size_t(y) * size_t(src_rb));
        for (int x = 0; x < tw; ++x) {
            const float* p = srow + size_t(x) * 4u;
            float pr, pg, pb, pa;
            if (premul_src) {
                pa = clamp01f(read_sample(p, 3));
                if (pa <= 0.0f) { pr = pg = pb = 0.0f; }
                else { pr = read_sample(p, 0); pg = read_sample(p, 1); pb = read_sample(p, 2); }
            } else {
                straight_to_premul(read_sample(p, 0), read_sample(p, 1), read_sample(p, 2), read_sample(p, 3), pr, pg, pb, pa);
            }
            size_t o = (size_t(y) * size_t(tw) + size_t(x)) * 4u;
            fg.data[o] = pr; fg.data[o + 1] = pg; fg.data[o + 2] = pb; fg.data[o + 3] = pa;
        }
    }
    animecomp::ImageRGBA out;
    animecomp::render_anime_smoother(fg, out, params);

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

class AnimeSmootherEffect : public OFX::ImageEffect {
public:
    explicit AnimeSmootherEffect(OfxImageEffectHandle handle) : OFX::ImageEffect(handle) {
        m_strength = fetchDoubleParam("strength");
        m_edge = fetchDoubleParam("edgeThreshold");
        m_search = fetchIntParam("searchLength");
        m_alphaAware = fetchBooleanParam("alphaAware");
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
        OfxRectI sb = src->getBounds();
        int tw = std::max(0, db.x2 - db.x1); int th = std::max(0, db.y2 - db.y1);
        int sw = std::max(0, sb.x2 - sb.x1); int sh = std::max(0, sb.y2 - sb.y1);
        if (tw <= 0 || th <= 0) { delete src; delete dst; return; }
        animecomp::AnimeSmootherParams params;
        double v = 0; int iv = 8; bool bv = true;
        if (m_strength) { m_strength->getValueAtTime(time, v); params.strength = float(v); }
        if (m_edge) { m_edge->getValueAtTime(time, v); params.edge_threshold = float(v); }
        if (m_search) { m_search->getValueAtTime(time, iv); params.search_length = iv; }
        if (m_alphaAware) { m_alphaAware->getValueAtTime(time, bv); params.alpha_aware = bv; }

        const bool cuda_eligible =
            args.isEnabledCudaRender &&
            src->getPixelDepth() == OFX::eBitDepthFloat &&
            dst->getPixelDepth() == OFX::eBitDepthFloat &&
            src->getPixelComponentCount() == 4 &&
            dst->getPixelComponentCount() == 4 &&
            sw == tw && sh == th;
        if (cuda_eligible) {
            NormParams np = normalize_params(params);
            if (!try_cuda_render(args, src, dst, tw, th, np)) {
                (void)cpu_fallback_from_device(args, src, dst, tw, th, params);
            }
            delete src; delete dst;
            return;
        }

        // Reusable per-thread workspaces (capacity kept across frames).
        thread_local animecomp::ImageRGBA fg;
        thread_local animecomp::ImageRGBA out;
        read_image_as_premul_into(src, fg, tw, th);
        animecomp::render_anime_smoother(fg, out, params);
        write_image_ofx_fast(dst, out, tw, th);
        delete src; delete dst;
    }
private:
    OFX::DoubleParam* m_strength = nullptr;
    OFX::DoubleParam* m_edge = nullptr;
    OFX::IntParam* m_search = nullptr;
    OFX::BooleanParam* m_alphaAware = nullptr;
};

class AnimeSmootherFactory : public OFX::PluginFactoryHelper<AnimeSmootherFactory> {
public:
    AnimeSmootherFactory() : OFX::PluginFactoryHelper<AnimeSmootherFactory>(kPluginId, 1, 0) {}
    void describe(OFX::ImageEffectDescriptor& desc) override {
        desc.setLabel(kPluginLabel); desc.setPluginGrouping(kPluginGroup);
        desc.setPluginDescription("AC AnimeSmoother: OLM-style staircase edge smoothing for cels.");
        desc.addSupportedContext(OFX::eContextGeneral); desc.addSupportedContext(OFX::eContextFilter);
        desc.addSupportedBitDepth(OFX::eBitDepthFloat); desc.addSupportedBitDepth(OFX::eBitDepthUByte); desc.addSupportedBitDepth(OFX::eBitDepthUShort);
        desc.setSupportsTiles(false); desc.setSupportsMultiResolution(true); desc.setRenderThreadSafety(OFX::eRenderFullySafe);
        desc.setSupportsMultipleClipDepths(true); desc.setSupportsMultipleClipPARs(false);
        if (animecomp::ofx::cuda::is_available()) {
            desc.setSupportsCudaRender(true);
            desc.setSupportsCudaStream(true);
        }
    }
    void describeInContext(OFX::ImageEffectDescriptor& desc, OFX::ContextEnum) override {
        OFX::ClipDescriptor* srcClip = desc.defineClip(kOfxImageEffectSimpleSourceClipName);
        srcClip->addSupportedComponent(OFX::ePixelComponentRGBA); srcClip->setTemporalClipAccess(false); srcClip->setOptional(false);
        OFX::ClipDescriptor* dstClip = desc.defineClip(kOfxImageEffectOutputClipName);
        dstClip->addSupportedComponent(OFX::ePixelComponentRGBA); dstClip->setOptional(false);
        auto defineDouble = [&](const char* name, const char* label, double def, double lo, double hi) {
            OFX::DoubleParamDescriptor* p = desc.defineDoubleParam(name); p->setLabel(label); p->setScriptName(name); p->setDefault(def); p->setRange(lo, hi); p->setDisplayRange(lo, hi); p->setDoubleType(OFX::eDoubleTypeScale); p->setEnabled(true);
        };
        defineDouble("strength", "Strength", 0.8, 0.0, 1.0);
        defineDouble("edgeThreshold", "Edge Threshold", 0.08, 0.01, 0.5);
        OFX::IntParamDescriptor* sl = desc.defineIntParam("searchLength"); sl->setLabel("Search Length"); sl->setScriptName("searchLength"); sl->setDefault(8); sl->setRange(2, 16); sl->setDisplayRange(2, 16); sl->setEnabled(true);
        OFX::BooleanParamDescriptor* aa = desc.defineBooleanParam("alphaAware"); aa->setLabel("Alpha Aware"); aa->setScriptName("alphaAware"); aa->setDefault(true); aa->setEnabled(true);
    }
    OFX::ImageEffect* createInstance(OfxImageEffectHandle handle, OFX::ContextEnum) override { return new AnimeSmootherEffect(handle); }
};

} // namespace

OFX::PluginFactory* OFX_plugin_factory = new AnimeSmootherFactory();

namespace OFX {
namespace Plugin {
void getPluginIDs(OFX::PluginFactoryArray& ids) { ids.push_back(OFX_plugin_factory); }
} // namespace Plugin
} // namespace OFX
