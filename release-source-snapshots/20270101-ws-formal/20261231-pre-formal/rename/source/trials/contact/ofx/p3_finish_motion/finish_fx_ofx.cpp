// AC FinishFX - OFX 1.4 plugin (P3-16). See docs/contracts/p3-finish-motion.md.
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

const char* kPluginId = "com.46slv.ac.finishfx";
const char* kPluginLabel = "AC FinishFX";
const char* kPluginGroup = "AC";
const char* kCudaKey = "finishfx_v1";

// Host copy of the core hash (bit-identical; second mix shift is >>15).
inline float hash01_host_ffx(int64_t a, int64_t b, int64_t c, int64_t d) {
    uint32_t h = uint32_t(a) * 2654435761u + 0x9e3779b9u;
    h ^= uint32_t(b) * 2246822519u; h = (h << 13) | (h >> 19); h *= 3266489917u;
    h ^= uint32_t(c) * 668265263u;  h = (h << 17) | (h >> 15); h *= 2246822519u;
    h ^= uint32_t(d) * 374761393u;
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
    return float(h >> 8) * (1.0f / 16777216.0f);
}
inline float hash_sym_host_ffx(int64_t a, int64_t b, int64_t c, int64_t d) {
    return hash01_host_ffx(a, b, c, d) * 2.0f - 1.0f;
}

// Single kernel mirroring render_finish_fx over the virtual target grid
// (zero scratch): exact hash/value-noise, inline-sanitized bilinear reads.
const char* kCudaSource = R"CUDA(
extern "C" {

__device__ __forceinline__ float ffx_finite(float v) { return isfinite(v) ? v : 0.0f; }
__device__ __forceinline__ float ffx_clamp01(float v) {
    v = ffx_finite(v);
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}
__device__ __forceinline__ float ffx_max0fin(float v) { v = ffx_finite(v); return v > 0.0f ? v : 0.0f; }

// Bit-identical to core hash01 (uint32 casts of int64 keys, >>15 second mix).
__device__ __forceinline__ float ffx_hash01(long long a, long long b, long long c, long long d) {
    unsigned int h = (unsigned int)a * 2654435761u + 0x9e3779b9u;
    h ^= (unsigned int)b * 2246822519u; h = (h << 13) | (h >> 19); h *= 3266489917u;
    h ^= (unsigned int)c * 668265263u;  h = (h << 17) | (h >> 15); h *= 2246822519u;
    h ^= (unsigned int)d * 374761393u;
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
    return float(h >> 8) * (1.0f / 16777216.0f);
}
__device__ __forceinline__ float ffx_hash_sym(long long a, long long b, long long c, long long d) {
    return ffx_hash01(a, b, c, d) * 2.0f - 1.0f;
}

__device__ __forceinline__ float ffx_smoothstep(float t) {
    t = fminf(fmaxf(t, 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

__device__ __forceinline__ float ffx_value_noise(float x, float y, long long seed, long long time_key, long long channel) {
    float ix_f = floorf(x), iy_f = floorf(y);
    long long ix = (long long)ix_f, iy = (long long)iy_f;
    float fx = x - ix_f, fy = y - iy_f;
    float sx = ffx_smoothstep(fx), sy = ffx_smoothstep(fy);
    float v00 = ffx_hash_sym(seed, time_key, ix, iy + channel * 7919);
    float v10 = ffx_hash_sym(seed, time_key, ix + 1, iy + channel * 7919);
    float v01 = ffx_hash_sym(seed, time_key, ix, iy + 1 + channel * 7919);
    float v11 = ffx_hash_sym(seed, time_key, ix + 1, iy + 1 + channel * 7919);
    float top = v00 + (v10 - v00) * sx;
    float bot = v01 + (v11 - v01) * sx;
    return top + (bot - top) * sy;
}

__device__ __forceinline__ float4 ffx_read_raw(const char* bytes, int rb, int x, int y) {
    return *(reinterpret_cast<const float4*>(bytes + (long long)y * rb) + x);
}

// OFX premul read pixel (may carry negative RGB; sanitized by the core step).
__device__ __forceinline__ float4 ffx_read_premul(float4 s, int unpremul) {
    float pa = ffx_clamp01(s.w);
    if (pa <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (unpremul) {
        return make_float4(ffx_finite(s.x) * pa, ffx_finite(s.y) * pa, ffx_finite(s.z) * pa, pa);
    }
    return make_float4(ffx_finite(s.x), ffx_finite(s.y), ffx_finite(s.z), pa);
}

// Core sanitized premul pixel.
__device__ __forceinline__ float4 ffx_sanitize(float4 pm_read) {
    float a = ffx_clamp01(pm_read.w);
    if (a <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return make_float4(ffx_max0fin(pm_read.x), ffx_max0fin(pm_read.y), ffx_max0fin(pm_read.z), a);
}

// Sanitized premul pixel at virtual target coords via proportional sampling.
__device__ __forceinline__ float4 ffx_px_at(const char* bytes, int rb, int sw, int sh, int unpremul,
                                            int tw, int th_img, int x, int y) {
    int sx = (sw == tw) ? x : int((long long)x * sw / (tw > 0 ? tw : 1));
    sx = sx < 0 ? 0 : (sx >= sw ? sw - 1 : sx);
    int sy = (sh == th_img) ? y : int((long long)y * sh / (th_img > 0 ? th_img : 1));
    sy = sy < 0 ? 0 : (sy >= sh ? sh - 1 : sy);
    return ffx_sanitize(ffx_read_premul(ffx_read_raw(bytes, rb, sx, sy), unpremul));
}

// write_image_ofx float conversion (premul -> stored pixel).
__device__ __forceinline__ float4 ffx_write_convert(float4 p, int dst_premul) {
    float oa = ffx_clamp01(p.w);
    float orr, og, ob;
    if (dst_premul) {
        if (oa <= 0.0f) { orr = og = ob = 0.0f; }
        else {
            orr = fminf(ffx_finite(p.x), oa);
            og = fminf(ffx_finite(p.y), oa);
            ob = fminf(ffx_finite(p.z), oa);
        }
    } else {
        if (oa <= 1e-7f) { orr = og = ob = 0.0f; oa = 0.0f; }
        else {
            float inv = 1.0f / oa;
            orr = ffx_clamp01(ffx_finite(p.x) * inv);
            og = ffx_clamp01(ffx_finite(p.y) * inv);
            ob = ffx_clamp01(ffx_finite(p.z) * inv);
        }
    }
    return make_float4(orr, og, ob, oa);
}

// bilinear_premul over the virtual target grid (product weights, clamp_finite).
__device__ __forceinline__ float4 ffx_bilinear_premul(const char* bytes, int rb, int sw, int sh, int unpremul,
                                                      int tw, int th_img, float x, float y) {
    x = fminf(fmaxf(x, 0.0f), float(tw - 1));
    y = fminf(fmaxf(y, 0.0f), float(th_img - 1));
    int x0 = int(floorf(x)), y0 = int(floorf(y));
    int x1 = x0 + 1 < tw ? x0 + 1 : tw - 1;
    int y1 = y0 + 1 < th_img ? y0 + 1 : th_img - 1;
    float fx = x - float(x0), fy = y - float(y0);
    float4 p00 = ffx_px_at(bytes, rb, sw, sh, unpremul, tw, th_img, x0, y0);
    float4 p10 = ffx_px_at(bytes, rb, sw, sh, unpremul, tw, th_img, x1, y0);
    float4 p01 = ffx_px_at(bytes, rb, sw, sh, unpremul, tw, th_img, x0, y1);
    float4 p11 = ffx_px_at(bytes, rb, sw, sh, unpremul, tw, th_img, x1, y1);
    float w00 = (1.0f - fx) * (1.0f - fy), w10 = fx * (1.0f - fy);
    float w01 = (1.0f - fx) * fy, w11 = fx * fy;
    return make_float4(ffx_finite(p00.x * w00 + p10.x * w10 + p01.x * w01 + p11.x * w11),
                       ffx_finite(p00.y * w00 + p10.y * w10 + p01.y * w01 + p11.y * w11),
                       ffx_finite(p00.z * w00 + p10.z * w10 + p01.z * w01 + p11.z * w11),
                       ffx_finite(p00.w * w00 + p10.w * w10 + p01.w * w01 + p11.w * w11));
}

// bilinear_channel over the virtual target grid (top/bot grouping).
__device__ __forceinline__ float ffx_bilinear_ch(const char* bytes, int rb, int sw, int sh, int unpremul,
                                                 int tw, int th_img, int c, float x, float y) {
    x = fminf(fmaxf(x, 0.0f), float(tw - 1));
    y = fminf(fmaxf(y, 0.0f), float(th_img - 1));
    int x0 = int(floorf(x)), y0 = int(floorf(y));
    int x1 = x0 + 1 < tw ? x0 + 1 : tw - 1;
    int y1 = y0 + 1 < th_img ? y0 + 1 : th_img - 1;
    float fx = x - float(x0), fy = y - float(y0);
    float a00 = c == 0 ? ffx_px_at(bytes, rb, sw, sh, unpremul, tw, th_img, x0, y0).x
              : c == 1 ? ffx_px_at(bytes, rb, sw, sh, unpremul, tw, th_img, x0, y0).y
              : c == 2 ? ffx_px_at(bytes, rb, sw, sh, unpremul, tw, th_img, x0, y0).z
                       : ffx_px_at(bytes, rb, sw, sh, unpremul, tw, th_img, x0, y0).w;
    float a10 = c == 0 ? ffx_px_at(bytes, rb, sw, sh, unpremul, tw, th_img, x1, y0).x
              : c == 1 ? ffx_px_at(bytes, rb, sw, sh, unpremul, tw, th_img, x1, y0).y
              : c == 2 ? ffx_px_at(bytes, rb, sw, sh, unpremul, tw, th_img, x1, y0).z
                       : ffx_px_at(bytes, rb, sw, sh, unpremul, tw, th_img, x1, y0).w;
    float a01 = c == 0 ? ffx_px_at(bytes, rb, sw, sh, unpremul, tw, th_img, x0, y1).x
              : c == 1 ? ffx_px_at(bytes, rb, sw, sh, unpremul, tw, th_img, x0, y1).y
              : c == 2 ? ffx_px_at(bytes, rb, sw, sh, unpremul, tw, th_img, x0, y1).z
                       : ffx_px_at(bytes, rb, sw, sh, unpremul, tw, th_img, x0, y1).w;
    float a11 = c == 0 ? ffx_px_at(bytes, rb, sw, sh, unpremul, tw, th_img, x1, y1).x
              : c == 1 ? ffx_px_at(bytes, rb, sw, sh, unpremul, tw, th_img, x1, y1).y
              : c == 2 ? ffx_px_at(bytes, rb, sw, sh, unpremul, tw, th_img, x1, y1).z
                       : ffx_px_at(bytes, rb, sw, sh, unpremul, tw, th_img, x1, y1).w;
    float top = a00 * (1.0f - fx) + a10 * fx;
    float bot = a01 * (1.0f - fx) + a11 * fx;
    return ffx_finite(top * (1.0f - fy) + bot * fy);
}

__global__ void ffx_render_kernel(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                                  char* __restrict__ dst_bytes, int dst_rb, int dst_premul,
                                  int tw, int th_img, int mode,
                                  float amp, float shx, float shy, float amount, float scale,
                                  long long seed, long long frame,
                                  float shake_dx, float shake_dy, float shake_ca, float shake_sa,
                                  float shake_cx, float shake_cy, float maxr) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_rb) + x;
    if (mode == 3 || mode == 4) {
        float4 pm = ffx_px_at(src_bytes, src_rb, sw, sh, src_unpremul, tw, th_img, x, y);
        if (pm.w <= 0.0f) { *dp = make_float4(0.0f, 0.0f, 0.0f, 0.0f); return; }
        float nn = (mode == 3) ? ffx_hash_sym(seed, frame, x, y)
                               : ffx_value_noise(float(x) / scale, float(y) / scale, seed, frame, 3);
        float d = amount * nn;
        float4 outp = make_float4(ffx_clamp01(pm.x + d), ffx_clamp01(pm.y + d), ffx_clamp01(pm.z + d), pm.w);
        *dp = ffx_write_convert(outp, dst_premul);
        return;
    }
    if (mode == 0) {
        float rx = float(x) - shake_cx, ry = float(y) - shake_cy;
        float sx = shake_cx + rx * shake_ca - ry * shake_sa + shake_dx;
        float sy = shake_cy + rx * shake_sa + ry * shake_ca + shake_dy;
        float4 s = ffx_bilinear_premul(src_bytes, src_rb, sw, sh, src_unpremul, tw, th_img, sx, sy);
        float oa = ffx_clamp01(s.w);
        float4 outp = (oa <= 0.0f) ? make_float4(0.0f, 0.0f, 0.0f, 0.0f)
                                   : make_float4(s.x, s.y, s.z, oa);
        *dp = ffx_write_convert(outp, dst_premul);
        return;
    }
    // Modes 1 & 2 read G and A directly at integer (x, y).
    float4 pm = ffx_px_at(src_bytes, src_rb, sw, sh, src_unpremul, tw, th_img, x, y);
    float oa = ffx_clamp01(pm.w);
    if (oa <= 0.0f) { *dp = make_float4(0.0f, 0.0f, 0.0f, 0.0f); return; }
    float r, b;
    if (mode == 1) {
        r = ffx_bilinear_ch(src_bytes, src_rb, sw, sh, src_unpremul, tw, th_img, 0, float(x) + shx, float(y) + shy);
        b = ffx_bilinear_ch(src_bytes, src_rb, sw, sh, src_unpremul, tw, th_img, 2, float(x) - shx, float(y) - shy);
    } else {
        float ddx = float(x) - shake_cx, ddy = float(y) - shake_cy;
        float rad = sqrtf(ddx * ddx + ddy * ddy);
        float fall = rad / maxr;
        float ox = 0.0f, oy = 0.0f;
        if (rad > 1e-6f) { ox = ddx / rad * amp * fall; oy = ddy / rad * amp * fall; }
        r = ffx_bilinear_ch(src_bytes, src_rb, sw, sh, src_unpremul, tw, th_img, 0, float(x) + ox, float(y) + oy);
        b = ffx_bilinear_ch(src_bytes, src_rb, sw, sh, src_unpremul, tw, th_img, 2, float(x) - ox, float(y) - oy);
    }
    float4 outp = make_float4(r, pm.y, b, oa);
    *dp = ffx_write_convert(outp, dst_premul);
}

} // extern "C"
)CUDA";

// Host-side normalization identical to render_finish_fx.
struct NormParams {
    int mode = 0;
    float amp = 0.0f;
    float shx = 0.0f, shy = 0.0f;
    float amount = 0.0f;
    float scale = 16.0f;
    long long seed = 0;
    long long frame = 0;
    float shake_dx = 0.0f, shake_dy = 0.0f, shake_ca = 1.0f, shake_sa = 0.0f;
    float shake_cx = 0.0f, shake_cy = 0.0f;
    float maxr = 1.0f;
};

NormParams normalize_params(const animecomp::FinishFXParams& p, int tw, int th_img) {
    auto finite_or = [](float v, float fb) { return std::isfinite(v) ? v : fb; };
    NormParams n;
    n.mode = std::clamp(p.fx_mode, 0, 4);
    n.amp = std::isfinite(p.amplitude) ? p.amplitude : 0.0f;
    n.shx = finite_or(p.shift_x, 0.0f);
    n.shy = finite_or(p.shift_y, 0.0f);
    n.amount = animecomp::clamp01(finite_or(p.amount, 0.0f));
    n.scale = std::max(1.0f, finite_or(p.scale, 16.0f));
    n.seed = int64_t(p.seed);
    n.frame = int64_t(p.frame);
    const double kPiD = 3.14159265358979323846;
    float ang_deg = hash_sym_host_ffx(n.seed, n.frame, 103, 3) * n.amp * 0.15f;
    float ang = ang_deg * float(kPiD) / 180.0f;
    n.shake_dx = hash_sym_host_ffx(n.seed, n.frame, 101, 1) * n.amp;
    n.shake_dy = hash_sym_host_ffx(n.seed, n.frame, 102, 2) * n.amp;
    n.shake_ca = std::cos(ang);
    n.shake_sa = std::sin(ang);
    n.shake_cx = float(tw - 1) * 0.5f;
    n.shake_cy = float(th_img - 1) * 0.5f;
    n.maxr = std::max(1.0f, 0.5f * std::sqrt(float(tw) * float(tw) + float(th_img) * float(th_img)));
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
    static const char* kNames[] = {"ffx_render_kernel"};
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

    float amp = np.amp, shx = np.shx, shy = np.shy, amount = np.amount, scale = np.scale;
    long long seed = np.seed, frame = np.frame;
    float shake_dx = np.shake_dx, shake_dy = np.shake_dy, shake_ca = np.shake_ca, shake_sa = np.shake_sa;
    float shake_cx = np.shake_cx, shake_cy = np.shake_cy, maxr = np.maxr;
    int mode_i = np.mode;
    unsigned gx = unsigned((tw + 15) / 16), gy = unsigned((th_img + 15) / 16);
    void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul,
                 (void*)&dst_bytes, &dst_rb, &dst_premul, &tw, &th_img, &mode_i,
                 &amp, &shx, &shy, &amount, &scale, &seed, &frame,
                 &shake_dx, &shake_dy, &shake_ca, &shake_sa, &shake_cx, &shake_cy, &maxr};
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
                              int tw, int th_img, const animecomp::FinishFXParams& params) {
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
    animecomp::render_finish_fx(fg, out, params);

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
        m_mode = fetchChoiceParam("fxMode");
        m_amp = fetchDoubleParam("amplitude"); m_sx = fetchDoubleParam("shiftX"); m_sy = fetchDoubleParam("shiftY");
        m_amount = fetchDoubleParam("amount"); m_scale = fetchDoubleParam("scale");
        m_seed = fetchIntParam("seed"); m_frame = fetchIntParam("frame");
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
        animecomp::FinishFXParams params;
        double v = 0; int iv = 0;
        if (m_mode) { m_mode->getValueAtTime(time, iv); params.fx_mode = iv; }
        if (m_amp) { m_amp->getValueAtTime(time, v); params.amplitude = float(v); }
        if (m_sx) { m_sx->getValueAtTime(time, v); params.shift_x = float(v); }
        if (m_sy) { m_sy->getValueAtTime(time, v); params.shift_y = float(v); }
        if (m_amount) { m_amount->getValueAtTime(time, v); params.amount = float(v); }
        if (m_scale) { m_scale->getValueAtTime(time, v); params.scale = float(v); }
        if (m_seed) { m_seed->getValueAtTime(time, iv); params.seed = iv; }
        if (m_frame) { m_frame->getValueAtTime(time, iv); params.frame = iv; }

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
        animecomp::render_finish_fx(fg, out, params);
        write_image_ofx_fast(dst, out, tw, th_img);
        delete src; delete dst;
    }
private:
    OFX::ChoiceParam* m_mode = nullptr;
    OFX::DoubleParam* m_amp = nullptr; OFX::DoubleParam* m_sx = nullptr; OFX::DoubleParam* m_sy = nullptr;
    OFX::DoubleParam* m_amount = nullptr; OFX::DoubleParam* m_scale = nullptr;
    OFX::IntParam* m_seed = nullptr; OFX::IntParam* m_frame = nullptr;
};


class Factory : public OFX::PluginFactoryHelper<Factory> {
public:
    Factory() : OFX::PluginFactoryHelper<Factory>(kPluginId, 1, 0) {}
    void describe(OFX::ImageEffectDescriptor& desc) override {
        desc.setLabel(kPluginLabel); desc.setPluginGrouping(kPluginGroup);
        desc.setPluginDescription("AC FinishFX: CameraShake/RGBShifter/Chroma/Grain/SimplexNoise finish effects (deterministic seed+frame).");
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
            OFX::ChoiceParamDescriptor* m = desc.defineChoiceParam("fxMode"); m->setLabel("FX Mode"); m->setScriptName("fxMode");
            m->appendOption("CameraShake"); m->appendOption("RGBShifter"); m->appendOption("Chroma"); m->appendOption("Grain"); m->appendOption("SimplexNoise");
            m->setDefault(0); m->setEnabled(true);
        }
        defineDouble("amplitude", "Amplitude", 4.0, 0.0, 100.0);
        defineDouble("shiftX", "Shift X", 3.0, -100.0, 100.0);
        defineDouble("shiftY", "Shift Y", 0.0, -100.0, 100.0);
        defineDouble("amount", "Amount", 0.15, 0.0, 1.0);
        defineDouble("scale", "Scale", 16.0, 1.0, 200.0);
        defineInt("seed", "Seed", 1, 0, 99999);
        defineInt("frame", "Frame", 0, 0, 99999);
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
