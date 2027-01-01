// AC ColorTools - OFX 1.4 plugin. See docs/contracts/p2-utils.md.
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
#include "animecomp/p2_utils.h"

using namespace animecomp::ofx;

namespace {

const char* kPluginId = "com.46slv.ac.colortools";
const char* kPluginLabel = "AC ColorTools";
const char* kPluginGroup = "AC";
const char* kCudaKey = "colortools_v1";

// Kernels mirror render_color_tools after the OFX premul read: inline
// sanitized premul pixels, squared-distance color matching.
const char* kCudaSource = R"CUDA(
extern "C" {

__device__ __forceinline__ float ct_finite(float v) { return isfinite(v) ? v : 0.0f; }
__device__ __forceinline__ float ct_clamp01(float v) {
    v = ct_finite(v);
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}
__device__ __forceinline__ float ct_max0fin(float v) { v = ct_finite(v); return v > 0.0f ? v : 0.0f; }

__device__ __forceinline__ int ct_sample_coord(int i, int src_n, int dst_n) {
    int s = (src_n == dst_n) ? i : int((long long)i * src_n / (dst_n > 0 ? dst_n : 1));
    return s < 0 ? 0 : (s >= src_n ? src_n - 1 : s);
}

__device__ __forceinline__ float4 ct_read_raw(const char* bytes, int rb, int x, int y) {
    return *(reinterpret_cast<const float4*>(bytes + (long long)y * rb) + x);
}

// OFX premul read pixel (may carry negative RGB; sanitized by the core step).
__device__ __forceinline__ float4 ct_read_premul(float4 s, int unpremul) {
    float pa = ct_clamp01(s.w);
    if (pa <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (unpremul) {
        return make_float4(ct_finite(s.x) * pa, ct_finite(s.y) * pa, ct_finite(s.z) * pa, pa);
    }
    return make_float4(ct_finite(s.x), ct_finite(s.y), ct_finite(s.z), pa);
}

// Core sanitized premul pixel.
__device__ __forceinline__ float4 ct_sanitize(float4 pm_read) {
    float a = ct_clamp01(pm_read.w);
    if (a <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return make_float4(ct_max0fin(pm_read.x), ct_max0fin(pm_read.y), ct_max0fin(pm_read.z), a);
}

// Sanitized premul pixel at virtual target coords via proportional sampling.
__device__ __forceinline__ float4 ct_px_at(const char* bytes, int rb, int sw, int sh, int unpremul,
                                           int tw, int th_img, int x, int y) {
    int sx = ct_sample_coord(x, sw, tw);
    int sy = ct_sample_coord(y, sh, th_img);
    return ct_sanitize(ct_read_premul(ct_read_raw(bytes, rb, sx, sy), unpremul));
}

// write_image_ofx float conversion (premul -> stored pixel).
__device__ __forceinline__ float4 ct_write_convert(float4 p, int dst_premul) {
    float oa = ct_clamp01(p.w);
    float orr, og, ob;
    if (dst_premul) {
        if (oa <= 0.0f) { orr = og = ob = 0.0f; }
        else {
            orr = fminf(ct_finite(p.x), oa);
            og = fminf(ct_finite(p.y), oa);
            ob = fminf(ct_finite(p.z), oa);
        }
    } else {
        if (oa <= 1e-7f) { orr = og = ob = 0.0f; oa = 0.0f; }
        else {
            float inv = 1.0f / oa;
            orr = ct_clamp01(ct_finite(p.x) * inv);
            og = ct_clamp01(ct_finite(p.y) * inv);
            ob = ct_clamp01(ct_finite(p.z) * inv);
        }
    }
    return make_float4(orr, og, ob, oa);
}

// put_premul core math.
__device__ __forceinline__ float4 ct_put(float r, float g, float b, float a) {
    a = ct_clamp01(a);
    if (a <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return make_float4(ct_clamp01(r) * a, ct_clamp01(g) * a, ct_clamp01(b) * a, a);
}

// straight_of(sanitized premul) with finite-mapped channels for matches().
__device__ __forceinline__ bool ct_matches(float4 pm, float tr, float tg, float tb, double tol2) {
    if (ct_clamp01(pm.w) <= 0.0f) return false;
    float pa = ct_clamp01(pm.w);
    float sr = 0.0f, sg = 0.0f, sb = 0.0f;
    if (pa > 1e-7f) {
        float inv = 1.0f / pa;
        sr = ct_finite(ct_finite(pm.x) * inv);
        sg = ct_finite(ct_finite(pm.y) * inv);
        sb = ct_finite(ct_finite(pm.z) * inv);
    }
    double dr = double(sr) - double(tr);
    double dg = double(sg) - double(tg);
    double db = double(sb) - double(tb);
    return (dr * dr + dg * dg + db * db) <= tol2;
}

// Unmapped straight RGB (as to_straight returns; may overflow to inf).
__device__ __forceinline__ float3 ct_straight_raw(float4 pm) {
    float pa = ct_clamp01(pm.w);
    if (pa <= 1e-7f) return make_float3(0.0f, 0.0f, 0.0f);
    float inv = 1.0f / pa;
    return make_float3(ct_finite(pm.x) * inv, ct_finite(pm.y) * inv, ct_finite(pm.z) * inv);
}

// Modes 0,1,2,3 pixel kernel (zero scratch).
__global__ void ct_pixel_modes(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                               char* __restrict__ dst_bytes, int dst_rb, int dst_premul,
                               int tw, int th_img, int mode, float tol,
                               float tr, float tg, float tb, float sr2, float sg2, float sb2,
                               float rr, float rg, float rb, int invert) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    const double tol2 = double(tol) * double(tol);
    float4 pm = ct_px_at(src_bytes, src_rb, sw, sh, src_unpremul, tw, th_img, x, y);
    float4 outp;
    if (mode == 0) {
        bool m = ct_matches(pm, tr, tg, tb, tol2);
        bool keep = invert ? !m : m;
        outp = (keep && pm.w > 0.0f) ? pm : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else if (mode == 1) {
        outp = ct_matches(pm, tr, tg, tb, tol2) ? ct_put(rr, rg, rb, pm.w) : pm;
    } else if (mode == 2) {
        bool m = ct_matches(pm, tr, tg, tb, tol2);
        bool is_sec = ct_matches(pm, sr2, sg2, sb2, tol2);
        bool edge = false;
        const int dirs_x[4] = {1, -1, 0, 0};
        const int dirs_y[4] = {0, 0, 1, -1};
        for (int di = 0; di < 4; ++di) {
            int nx = x + dirs_x[di], ny = y + dirs_y[di];
            if (nx < 0 || nx >= tw || ny < 0 || ny >= th_img) {
                if (m) edge = true;
                continue;
            }
            float4 q = ct_px_at(src_bytes, src_rb, sw, sh, src_unpremul, tw, th_img, nx, ny);
            bool q_target = ct_matches(q, tr, tg, tb, tol2);
            bool q_sec = ct_matches(q, sr2, sg2, sb2, tol2);
            bool q_transp = ct_clamp01(q.w) <= 0.0f;
            if (m && (q_sec || q_transp)) edge = true;
            if (is_sec && q_target) edge = true;
        }
        outp = (edge && pm.w > 0.0f) ? ct_put(rr, rg, rb, pm.w) : pm;
    } else { // mode 3 MainLineRepaint
        if (!ct_matches(pm, tr, tg, tb, tol2)) {
            outp = pm;
        } else {
            bool found = false;
            float best_luma = 1e30f;
            float3 best = make_float3(0.0f, 0.0f, 0.0f);
            double sum_r = 0.0, sum_g = 0.0, sum_b = 0.0;
            int cnt = 0;
            for (int ddy = -1; ddy <= 1; ++ddy) {
                for (int ddx = -1; ddx <= 1; ++ddx) {
                    if (ddx == 0 && ddy == 0) continue;
                    int nx = x + ddx, ny = y + ddy;
                    if (nx < 0 || nx >= tw || ny < 0 || ny >= th_img) continue;
                    float4 q = ct_px_at(src_bytes, src_rb, sw, sh, src_unpremul, tw, th_img, nx, ny);
                    if (ct_clamp01(q.w) <= 0.0f) continue;
                    if (ct_matches(q, tr, tg, tb, tol2)) continue;
                    float3 qs = ct_straight_raw(q);
                    float lum = 0.2126f * ct_finite(qs.x) + 0.7152f * ct_finite(qs.y) + 0.0722f * ct_finite(qs.z);
                    sum_r += (double)qs.x; sum_g += (double)qs.y; sum_b += (double)qs.z; ++cnt;
                    if (lum < best_luma) { best_luma = lum; best = qs; found = true; }
                }
            }
            if (found) outp = ct_put(best.x, best.y, best.z, pm.w);
            else if (cnt > 0) outp = ct_put(float(sum_r / cnt), float(sum_g / cnt), float(sum_b / cnt), pm.w);
            else outp = pm;
        }
    }
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_rb) + x;
    *dp = ct_write_convert(outp, dst_premul);
}

__global__ void ct_passthrough(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                               char* __restrict__ dst_bytes, int dst_rb, int dst_premul,
                               int tw, int th_img) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    float4 pm = ct_px_at(src_bytes, src_rb, sw, sh, src_unpremul, tw, th_img, x, y);
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_rb) + x;
    *dp = ct_write_convert(pm, dst_premul);
}

__global__ void ct_load_sanitized(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                                  float4* __restrict__ d_cur, int tw, int th_img) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    d_cur[(size_t)y * tw + x] = ct_px_at(src_bytes, src_rb, sw, sh, src_unpremul, tw, th_img, x, y);
}

__global__ void ct_selblur_compose(const float4* __restrict__ d_cur, const float4* __restrict__ d_blurred,
                                   char* __restrict__ dst_bytes, int dst_rb, int dst_premul,
                                   int tw, int th_img, float tol,
                                   float tr, float tg, float tb) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    const double tol2 = double(tol) * double(tol);
    size_t idx = (size_t)y * tw + x;
    float4 pm = d_cur[idx];
    float4 outp;
    if (ct_matches(pm, tr, tg, tb, tol2)) {
        float4 bl = d_blurred[idx];
        float oa = ct_clamp01(bl.w);
        outp = (oa <= 0.0f) ? make_float4(0.0f, 0.0f, 0.0f, 0.0f)
                            : make_float4(ct_max0fin(bl.x), ct_max0fin(bl.y), ct_max0fin(bl.z), oa);
    } else {
        outp = pm;
    }
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_rb) + x;
    *dp = ct_write_convert(outp, dst_premul);
}

} // extern "C"
)CUDA";

enum CudaKernelIdx { K_PIXEL = 0, K_PASS, K_LOAD, K_SELBLUR, K_COUNT };

// Host-side normalization identical to render_color_tools.
struct NormParams {
    int mode = 0;
    float tol = 0.0f;
    float tr = 0.0f, tg = 0.0f, tb = 0.0f;
    float sr2 = 0.0f, sg2 = 0.0f, sb2 = 0.0f;
    float rr = 0.0f, rg = 0.0f, rb = 0.0f;
    bool invert = false;
    float blur_radius = 4.0f;
};

NormParams normalize_params(const animecomp::ColorToolsParams& p) {
    auto finite_or = [](float v, float fb) { return std::isfinite(v) ? v : fb; };
    auto clamp01v = [](float v) { return animecomp::clamp01(std::isfinite(v) ? v : 0.0f); };
    NormParams n;
    n.mode = std::clamp(p.tool_mode, 0, 4);
    n.tr = clamp01v(p.target_r); n.tg = clamp01v(p.target_g); n.tb = clamp01v(p.target_b);
    n.sr2 = clamp01v(p.sec_r); n.sg2 = clamp01v(p.sec_g); n.sb2 = clamp01v(p.sec_b);
    n.rr = clamp01v(p.rep_r); n.rg = clamp01v(p.rep_g); n.rb = clamp01v(p.rep_b);
    float t = finite_or(p.tolerance, 0.08f);
    n.tol = std::clamp(t, 0.0f, 1.7320508f);
    n.invert = p.invert;
    n.blur_radius = std::clamp(finite_or(p.blur_radius, 4.0f), 0.0f, 64.0f);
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
    static const char* kNames[K_COUNT] = {"ct_pixel_modes", "ct_passthrough", "ct_load_sanitized", "ct_selblur_compose"};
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

    if (np.mode != 4) {
        float tol = np.tol;
        float tr = np.tr, tg = np.tg, tb = np.tb, sr2 = np.sr2, sg2 = np.sg2, sb2 = np.sb2;
        float rr = np.rr, rg = np.rg, rb = np.rb;
        int mode_i = np.mode, invert = np.invert ? 1 : 0;
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul,
                     (void*)&dst_bytes, &dst_rb, &dst_premul, &tw, &th_img, &mode_i, &tol,
                     &tr, &tg, &tb, &sr2, &sg2, &sb2, &rr, &rg, &rb, &invert};
        return cu::launch(mod->funcs[K_PIXEL], gx, gy, 1, 16, 16, 1, stream, a);
    }

    if (np.blur_radius <= 0.0f) {
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul,
                     (void*)&dst_bytes, &dst_rb, &dst_premul, &tw, &th_img};
        return cu::launch(mod->funcs[K_PASS], gx, gy, 1, 16, 16, 1, stream, a);
    }

    cu::ScratchSlot* slot = cu::get_scratch_slot(ctx, stream, kCudaKey);
    if (!slot) return false;
    std::lock_guard<std::recursive_mutex> lock(slot->mutex);
    const size_t n = size_t(tw) * size_t(th_img);
    void* d_cur = cu::ensure_bytes(*slot, stream, 0, n * 4u * sizeof(float));
    void* d_blurred = cu::ensure_bytes(*slot, stream, 1, n * 4u * sizeof(float));
    void* d_tmp = cu::ensure_bytes(*slot, stream, 2, n * 4u * sizeof(float));
    if (!d_cur || !d_blurred || !d_tmp) return false;
    (void)d_tmp;

    {
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul, &d_cur, &tw, &th_img};
        if (!cu::launch(mod->funcs[K_LOAD], gx, gy, 1, 16, 16, 1, stream, a)) return false;
    }
    if (!cu::gaussian_blur_rgba(ctx, dev, stream, d_cur, d_blurred, tw, th_img, np.blur_radius, *slot, 2, 3, 1.0f, 0)) return false;
    {
        float tol = np.tol, tr = np.tr, tg = np.tg, tb = np.tb;
        void* a[] = {&d_cur, &d_blurred, (void*)&dst_bytes, &dst_rb, &dst_premul,
                     &tw, &th_img, &tol, &tr, &tg, &tb};
        if (!cu::launch(mod->funcs[K_SELBLUR], gx, gy, 1, 16, 16, 1, stream, a)) return false;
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
                              int tw, int th_img, const animecomp::ColorToolsParams& params) {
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
    animecomp::render_color_tools(fg, out, params);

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
        m_target = fetchRGBParam("targetColor"); m_sec = fetchRGBParam("secondaryColor"); m_replace = fetchRGBParam("replaceColor");
        m_tol = fetchDoubleParam("tolerance"); m_blur = fetchDoubleParam("blurRadius"); m_invert = fetchBooleanParam("invert");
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
        animecomp::ColorToolsParams params;
        double v = 0; int iv = 0; bool bv = false; double cr=0,cg=0,cb=0;
        if (m_mode) { m_mode->getValueAtTime(time, iv); params.tool_mode = iv; }
        if (m_target) { m_target->getValueAtTime(time, cr, cg, cb); params.target_r=float(cr); params.target_g=float(cg); params.target_b=float(cb); }
        if (m_sec) { m_sec->getValueAtTime(time, cr, cg, cb); params.sec_r=float(cr); params.sec_g=float(cg); params.sec_b=float(cb); }
        if (m_replace) { m_replace->getValueAtTime(time, cr, cg, cb); params.rep_r=float(cr); params.rep_g=float(cg); params.rep_b=float(cb); }
        if (m_tol) { m_tol->getValueAtTime(time, v); params.tolerance = float(v); }
        if (m_blur) { m_blur->getValueAtTime(time, v); params.blur_radius = float(v); }
        if (m_invert) { m_invert->getValueAtTime(time, bv); params.invert = bv; }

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
        animecomp::render_color_tools(fg, out, params);
        write_image_ofx_fast(dst, out, tw, th_img);
        delete src; delete dst;
    }
private:
    OFX::ChoiceParam* m_mode = nullptr;
    OFX::RGBParam* m_target = nullptr; OFX::RGBParam* m_sec = nullptr; OFX::RGBParam* m_replace = nullptr;
    OFX::DoubleParam* m_tol = nullptr; OFX::DoubleParam* m_blur = nullptr; OFX::BooleanParam* m_invert = nullptr;
};

class Factory : public OFX::PluginFactoryHelper<Factory> {
public:
    Factory() : OFX::PluginFactoryHelper<Factory>(kPluginId, 1, 0) {}
    void describe(OFX::ImageEffectDescriptor& desc) override {
        desc.setLabel(kPluginLabel); desc.setPluginGrouping(kPluginGroup);
        desc.setPluginDescription("AC ColorTools: select/switch/edge/repaint/selective-blur colour tools.");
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
        srcClip->addSupportedComponent(OFX::ePixelComponentRGBA); srcClip->setTemporalClipAccess(false); srcClip->setOptional(false);
        OFX::ClipDescriptor* dstClip = desc.defineClip(kOfxImageEffectOutputClipName);
        dstClip->addSupportedComponent(OFX::ePixelComponentRGBA); dstClip->setOptional(false);

        auto defineChoiceMode = [&](const char* n, const char* lbl) {
            OFX::ChoiceParamDescriptor* p = desc.defineChoiceParam(n); p->setLabel(lbl); p->setScriptName(n);
            return p;
        };
        {
            OFX::ChoiceParamDescriptor* tm = defineChoiceMode("toolMode", "Tool Mode");
            tm->appendOption("SelectColor"); tm->appendOption("ColorSwitch"); tm->appendOption("EdgeLine"); tm->appendOption("MainLineRepaint"); tm->appendOption("SelectiveColorBlur");
            tm->setDefault(0); tm->setEnabled(true);
        }
        auto defineRGB = [&](const char* n, const char* lbl, double r, double g, double b) {
            OFX::RGBParamDescriptor* p = desc.defineRGBParam(n); p->setLabel(lbl); p->setScriptName(n); p->setDefault(r, g, b); p->setEnabled(true);
        };
        defineRGB("targetColor", "Target Color", 0.0, 0.0, 0.0);
        defineRGB("secondaryColor", "Secondary Color", 1.0, 1.0, 1.0);
        defineRGB("replaceColor", "Replace Color", 1.0, 0.0, 0.0);
        auto defineDouble = [&](const char* n, const char* lbl, double def, double lo, double hi) {
            OFX::DoubleParamDescriptor* p = desc.defineDoubleParam(n); p->setLabel(lbl); p->setScriptName(n); p->setDefault(def); p->setRange(lo, hi); p->setDisplayRange(lo, hi); p->setDoubleType(OFX::eDoubleTypeScale); p->setEnabled(true);
        };
        defineDouble("tolerance", "Tolerance", 0.08, 0.0, 1.0);
        defineDouble("blurRadius", "Blur Radius", 4.0, 0.0, 64.0);
        OFX::BooleanParamDescriptor* inv = desc.defineBooleanParam("invert"); inv->setLabel("Invert"); inv->setScriptName("invert"); inv->setDefault(false); inv->setEnabled(true);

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
