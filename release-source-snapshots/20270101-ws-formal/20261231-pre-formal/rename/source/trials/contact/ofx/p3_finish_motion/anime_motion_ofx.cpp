// AC AnimeMotion - OFX 1.4 plugin. See docs/contracts/p3-finish-motion.md.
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
#include "animecomp/p3_finish_motion.h"


using namespace animecomp::ofx;

namespace {

const char* kPluginId = "com.46slv.ac.animemotion";
const char* kPluginLabel = "AC AnimeMotion";
const char* kPluginGroup = "AC";
const char* kCudaKey = "animemotion_v1";

// Host copy of the core hash (bit-identical; second mix shift is >>15).
inline float hash01_host(int64_t a, int64_t b, int64_t c, int64_t d) {
    uint32_t h = uint32_t(a) * 2654435761u + 0x9e3779b9u;
    h ^= uint32_t(b) * 2246822519u; h = (h << 13) | (h >> 19); h *= 3266489917u;
    h ^= uint32_t(c) * 668265263u;  h = (h << 17) | (h >> 15); h *= 2246822519u;
    h ^= uint32_t(d) * 374761393u;
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
    return float(h >> 8) * (1.0f / 16777216.0f);
}
inline float hash_sym_host(int64_t a, int64_t b, int64_t c, int64_t d) {
    return hash01_host(a, b, c, d) * 2.0f - 1.0f;
}

// Single kernel mirroring render_anime_motion over the virtual target grid:
// exact 32-bit hash/value-noise, inline-sanitized bilinear src sampling.
const char* kCudaSource = R"CUDA(
extern "C" {

__device__ __forceinline__ float am_finite(float v) { return isfinite(v) ? v : 0.0f; }
__device__ __forceinline__ float am_clamp01(float v) {
    v = am_finite(v);
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}
__device__ __forceinline__ float am_max0fin(float v) { v = am_finite(v); return v > 0.0f ? v : 0.0f; }

// Bit-identical to core hash01 (uint32 casts of int64 keys, >>15 second mix).
__device__ __forceinline__ float am_hash01(long long a, long long b, long long c, long long d) {
    unsigned int h = (unsigned int)a * 2654435761u + 0x9e3779b9u;
    h ^= (unsigned int)b * 2246822519u; h = (h << 13) | (h >> 19); h *= 3266489917u;
    h ^= (unsigned int)c * 668265263u;  h = (h << 17) | (h >> 15); h *= 2246822519u;
    h ^= (unsigned int)d * 374761393u;
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
    return float(h >> 8) * (1.0f / 16777216.0f);
}
__device__ __forceinline__ float am_hash_sym(long long a, long long b, long long c, long long d) {
    return am_hash01(a, b, c, d) * 2.0f - 1.0f;
}

__device__ __forceinline__ float am_smoothstep(float t) {
    t = fminf(fmaxf(t, 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

__device__ __forceinline__ float am_value_noise(float x, float y, long long seed, long long time_key, long long channel) {
    float ix_f = floorf(x), iy_f = floorf(y);
    long long ix = (long long)ix_f, iy = (long long)iy_f;
    float fx = x - ix_f, fy = y - iy_f;
    float sx = am_smoothstep(fx), sy = am_smoothstep(fy);
    float v00 = am_hash_sym(seed, time_key, ix, iy + channel * 7919);
    float v10 = am_hash_sym(seed, time_key, ix + 1, iy + channel * 7919);
    float v01 = am_hash_sym(seed, time_key, ix, iy + 1 + channel * 7919);
    float v11 = am_hash_sym(seed, time_key, ix + 1, iy + 1 + channel * 7919);
    float top = v00 + (v10 - v00) * sx;
    float bot = v01 + (v11 - v01) * sx;
    return top + (bot - top) * sy;
}

__device__ __forceinline__ float4 am_read_raw(const char* bytes, int rb, int x, int y) {
    return *(reinterpret_cast<const float4*>(bytes + (long long)y * rb) + x);
}

// OFX premul read pixel (may carry negative RGB; sanitized by the core step).
__device__ __forceinline__ float4 am_read_premul(float4 s, int unpremul) {
    float pa = am_clamp01(s.w);
    if (pa <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (unpremul) {
        return make_float4(am_finite(s.x) * pa, am_finite(s.y) * pa, am_finite(s.z) * pa, pa);
    }
    return make_float4(am_finite(s.x), am_finite(s.y), am_finite(s.z), pa);
}

// Core sanitized premul pixel.
__device__ __forceinline__ float4 am_sanitize(float4 pm_read) {
    float a = am_clamp01(pm_read.w);
    if (a <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return make_float4(am_max0fin(pm_read.x), am_max0fin(pm_read.y), am_max0fin(pm_read.z), a);
}

// write_image_ofx float conversion (premul -> stored pixel).
__device__ __forceinline__ float4 am_write_convert(float4 p, int dst_premul) {
    float oa = am_clamp01(p.w);
    float orr, og, ob;
    if (dst_premul) {
        if (oa <= 0.0f) { orr = og = ob = 0.0f; }
        else {
            orr = fminf(am_finite(p.x), oa);
            og = fminf(am_finite(p.y), oa);
            ob = fminf(am_finite(p.z), oa);
        }
    } else {
        if (oa <= 1e-7f) { orr = og = ob = 0.0f; oa = 0.0f; }
        else {
            float inv = 1.0f / oa;
            orr = am_clamp01(am_finite(p.x) * inv);
            og = am_clamp01(am_finite(p.y) * inv);
            ob = am_clamp01(am_finite(p.z) * inv);
        }
    }
    return make_float4(orr, og, ob, oa);
}

__device__ __forceinline__ int am_sample_coord(int i, int src_n, int dst_n) {
    int s = (src_n == dst_n) ? i : int((long long)i * src_n / (dst_n > 0 ? dst_n : 1));
    return s < 0 ? 0 : (s >= src_n ? src_n - 1 : s);
}

__device__ __forceinline__ float4 am_tex_at(const char* bytes, int rb, int sw, int sh, int unpremul,
                                            int tw, int th_img, int x, int y) {
    int sx = am_sample_coord(x, sw, tw);
    int sy = am_sample_coord(y, sh, th_img);
    return am_sanitize(am_read_premul(am_read_raw(bytes, rb, sx, sy), unpremul));
}

// bilinear_premul over the virtual target grid (same weights/clamp_finite).
__device__ __forceinline__ float4 am_bilinear(const char* bytes, int rb, int sw, int sh, int unpremul,
                                              int tw, int th_img, float x, float y) {
    x = fminf(fmaxf(x, 0.0f), float(tw - 1));
    y = fminf(fmaxf(y, 0.0f), float(th_img - 1));
    int x0 = int(floorf(x)), y0 = int(floorf(y));
    int x1 = x0 + 1 < tw ? x0 + 1 : tw - 1;
    int y1 = y0 + 1 < th_img ? y0 + 1 : th_img - 1;
    float fx = x - float(x0), fy = y - float(y0);
    float4 p00 = am_tex_at(bytes, rb, sw, sh, unpremul, tw, th_img, x0, y0);
    float4 p10 = am_tex_at(bytes, rb, sw, sh, unpremul, tw, th_img, x1, y0);
    float4 p01 = am_tex_at(bytes, rb, sw, sh, unpremul, tw, th_img, x0, y1);
    float4 p11 = am_tex_at(bytes, rb, sw, sh, unpremul, tw, th_img, x1, y1);
    float w00 = (1.0f - fx) * (1.0f - fy), w10 = fx * (1.0f - fy);
    float w01 = (1.0f - fx) * fy, w11 = fx * fy;
    return make_float4(am_finite(p00.x * w00 + p10.x * w10 + p01.x * w01 + p11.x * w11),
                       am_finite(p00.y * w00 + p10.y * w10 + p01.y * w01 + p11.y * w11),
                       am_finite(p00.z * w00 + p10.z * w10 + p01.z * w01 + p11.z * w11),
                       am_finite(p00.w * w00 + p10.w * w10 + p01.w * w01 + p11.w * w11));
}

__global__ void am_render_kernel(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                                 char* __restrict__ dst_bytes, int dst_rb, int dst_premul,
                                 int tw, int th_img, int mode,
                                 float amp, float cell, float cx, float cy,
                                 long long seed, long long q,
                                 float jit_dx, float jit_dy,
                                 float ring_r, float ring_w2, int line_mask_protect) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    float dx = 0.0f, dy = 0.0f;
    if (mode == 0) {
        float n1 = am_value_noise(float(x) / cell, float(y) / cell, seed, q, 0);
        float n2 = am_value_noise(float(x) / cell, float(y) / cell, seed, q, 1);
        float weight = 1.0f;
        if (line_mask_protect) {
            float4 pm = am_tex_at(src_bytes, src_rb, sw, sh, src_unpremul, tw, th_img, x, y);
            float a = pm.w;
            float luma = 0.0f;
            if (a > 1e-7f) {
                float inv = 1.0f / a;
                luma = 0.2126f * (pm.x * inv) + 0.7152f * (pm.y * inv) + 0.0722f * (pm.z * inv);
            }
            weight = (luma < 0.25f) ? 1.0f : 0.12f;
            if (a <= 0.0f) weight = 0.0f;
        }
        dx = amp * n1 * weight;
        dy = amp * n2 * weight;
    } else if (mode == 1) {
        float rise = float(q) * 3.0f;
        float n1 = am_value_noise(float(x) / cell, (float(y) - rise) / (cell * 3.0f), seed, q, 2);
        float n2 = am_value_noise(float(x) / cell, (float(y) - rise) / (cell * 3.0f), seed, q, 3);
        dx = amp * n1;
        dy = amp * 0.35f * n2;
    } else if (mode == 2) {
        float ddx = float(x) - cx, ddy = float(y) - cy;
        float r = sqrtf(ddx * ddx + ddy * ddy);
        float g = expf(-((r - ring_r) * (r - ring_r)) / ring_w2);
        if (r > 1e-6f) { dx = ddx / r * amp * g; dy = ddy / r * amp * g; }
    } else {
        dx = jit_dx; dy = jit_dy;
    }
    float4 s = am_bilinear(src_bytes, src_rb, sw, sh, src_unpremul, tw, th_img,
                           float(x) + dx, float(y) + dy);
    float4 outp = make_float4(s.x, s.y, s.z, am_clamp01(s.w));
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_rb) + x;
    *dp = am_write_convert(outp, dst_premul);
}

} // extern "C"
)CUDA";

// Host-side normalization identical to render_anime_motion.
struct NormParams {
    int mode = 0;
    float amp = 0.0f;
    float cell = 1.0f;
    float cx = 0.0f, cy = 0.0f;
    long long seed = 0;
    long long q = 0;
    float jit_dx = 0.0f, jit_dy = 0.0f;
    float ring_r = 0.0f, ring_w2 = 0.0f;
    bool line_mask_protect = false;
};

NormParams normalize_params(const animecomp::AnimeMotionParams& p, int tw, int th_img) {
    NormParams n;
    n.mode = std::clamp(p.motion_mode, 0, 3);
    float amp = std::max(0.0f, std::isfinite(p.amplitude) ? p.amplitude : 0.0f);
    n.amp = amp;
    float freq = std::max(0.5f, std::isfinite(p.frequency) ? p.frequency : 12.0f);
    int hold = std::clamp(p.hold_frames, 1, 24);
    int frame = std::max(0, p.frame);
    n.q = int64_t(frame / hold);
    n.seed = int64_t(p.seed);
    n.cx = animecomp::clamp01(std::isfinite(p.center_x) ? p.center_x : 0.5f) * float(std::max(0, tw - 1));
    n.cy = animecomp::clamp01(std::isfinite(p.center_y) ? p.center_y : 0.5f) * float(std::max(0, th_img - 1));
    n.cell = std::max(1.0f, freq);
    if (n.mode == 3) {
        n.jit_dx = hash_sym_host(n.seed, n.q, 9101, 1) * amp;
        n.jit_dy = hash_sym_host(n.seed, n.q, 9102, 2) * amp;
    }
    if (n.mode == 2) {
        float diag = std::sqrt(float(tw) * float(tw) + float(th_img) * float(th_img));
        float phase = float(n.q % 8);
        n.ring_r = (0.12f + 0.05f * phase) * diag * 0.5f + 0.18f * diag * 0.5f;
        float ring_w = std::max(4.0f, 0.045f * diag);
        n.ring_w2 = ring_w * ring_w;
    }
    n.line_mask_protect = p.line_mask_protect;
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
    static const char* kNames[] = {"am_render_kernel"};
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

    float amp = np.amp, cell = np.cell, cx = np.cx, cy = np.cy;
    long long seed = np.seed, q = np.q;
    float jit_dx = np.jit_dx, jit_dy = np.jit_dy;
    float ring_r = np.ring_r, ring_w2 = np.ring_w2;
    int mode_i = np.mode, protect = np.line_mask_protect ? 1 : 0;
    unsigned gx = unsigned((tw + 15) / 16), gy = unsigned((th_img + 15) / 16);
    void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul,
                 (void*)&dst_bytes, &dst_rb, &dst_premul, &tw, &th_img, &mode_i,
                 &amp, &cell, &cx, &cy, &seed, &q,
                 &jit_dx, &jit_dy, &ring_r, &ring_w2, &protect};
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
                              int tw, int th_img, const animecomp::AnimeMotionParams& params) {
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
    animecomp::render_anime_motion(fg, out, params);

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
        m_mode = fetchChoiceParam("motionMode");
        m_amp = fetchDoubleParam("amplitude"); m_freq = fetchDoubleParam("frequency");
        m_hold = fetchIntParam("holdFrames"); m_frame = fetchIntParam("frame"); m_seed = fetchIntParam("seed");
        m_protect = fetchBooleanParam("lineMaskProtect"); m_cx = fetchDoubleParam("centerX"); m_cy = fetchDoubleParam("centerY");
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
        animecomp::AnimeMotionParams params;
        double v = 0; int iv = 0; bool bv = false;
        if (m_mode) { m_mode->getValueAtTime(time, iv); params.motion_mode = iv; }
        if (m_amp) { m_amp->getValueAtTime(time, v); params.amplitude = float(v); }
        if (m_freq) { m_freq->getValueAtTime(time, v); params.frequency = float(v); }
        if (m_hold) { m_hold->getValueAtTime(time, iv); params.hold_frames = iv; }
        if (m_frame) { m_frame->getValueAtTime(time, iv); params.frame = iv; }
        if (m_seed) { m_seed->getValueAtTime(time, iv); params.seed = iv; }
        if (m_protect) { m_protect->getValueAtTime(time, bv); params.line_mask_protect = bv; }
        if (m_cx) { m_cx->getValueAtTime(time, v); params.center_x = float(v); }
        if (m_cy) { m_cy->getValueAtTime(time, v); params.center_y = float(v); }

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
        animecomp::render_anime_motion(fg, out, params);
        write_image_ofx_fast(dst, out, tw, th_img);
        delete src; delete dst;
    }
private:
    OFX::ChoiceParam* m_mode = nullptr;
    OFX::DoubleParam* m_amp = nullptr; OFX::DoubleParam* m_freq = nullptr;
    OFX::IntParam* m_hold = nullptr; OFX::IntParam* m_frame = nullptr; OFX::IntParam* m_seed = nullptr;
    OFX::BooleanParam* m_protect = nullptr; OFX::DoubleParam* m_cx = nullptr; OFX::DoubleParam* m_cy = nullptr;
};


class Factory : public OFX::PluginFactoryHelper<Factory> {
public:
    Factory() : OFX::PluginFactoryHelper<Factory>(kPluginId, 1, 0) {}
    void describe(OFX::ImageEffectDescriptor& desc) override {
        desc.setLabel(kPluginLabel); desc.setPluginGrouping(kPluginGroup);
        desc.setPluginDescription("AC AnimeMotion: LineBoil/HeatHaze/Shockwave/Jitter with holdFrames time quantization (deterministic seed).");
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
        auto defineDouble = [&](const char* n, const char* lbl, double def, double lo, double hi) {
            OFX::DoubleParamDescriptor* p = desc.defineDoubleParam(n); p->setLabel(lbl); p->setScriptName(n); p->setDefault(def); p->setRange(lo, hi); p->setDisplayRange(lo, hi); p->setDoubleType(OFX::eDoubleTypeScale); p->setEnabled(true);
        };
        auto defineInt = [&](const char* n, const char* lbl, int def, int lo, int hi) {
            OFX::IntParamDescriptor* p = desc.defineIntParam(n); p->setLabel(lbl); p->setScriptName(n); p->setDefault(def); p->setRange(lo, hi); p->setDisplayRange(lo, hi); p->setEnabled(true);
        };
        {
            OFX::ChoiceParamDescriptor* m = desc.defineChoiceParam("motionMode"); m->setLabel("Motion Mode"); m->setScriptName("motionMode");
            m->appendOption("LineBoil"); m->appendOption("HeatHaze"); m->appendOption("Shockwave"); m->appendOption("Jitter");
            m->setDefault(0); m->setEnabled(true);
        }
        defineDouble("amplitude", "Amplitude", 2.0, 0.0, 50.0);
        defineDouble("frequency", "Frequency", 12.0, 0.5, 100.0);
        defineInt("holdFrames", "Hold Frames", 3, 1, 24);
        defineInt("frame", "Frame", 0, 0, 99999);
        defineInt("seed", "Seed", 1, 0, 99999);
        {
            OFX::BooleanParamDescriptor* b = desc.defineBooleanParam("lineMaskProtect"); b->setLabel("Line Mask Protect"); b->setScriptName("lineMaskProtect"); b->setDefault(false); b->setEnabled(true);
        }
        defineDouble("centerX", "Center X", 0.5, 0.0, 1.0);
        defineDouble("centerY", "Center Y", 0.5, 0.0, 1.0);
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
