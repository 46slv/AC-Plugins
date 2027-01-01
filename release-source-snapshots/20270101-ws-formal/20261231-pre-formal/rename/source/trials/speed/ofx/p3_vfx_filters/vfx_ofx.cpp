// AC VFX - OFX 1.4 plugin (P3-18). See docs/contracts/p3-vfx-filters.md.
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
#include "animecomp/p3_vfx_filters.h"

using namespace animecomp::ofx;

namespace {

const char* kPluginId = "com.46slv.ac.vfx";
const char* kPluginLabel = "AC VFX";
const char* kPluginGroup = "AC";
const char* kCudaKey = "vfx_v1";

// Kernels mirror render_vfx after the OFX premul read: exact 32-bit hash,
// stamp-disc accumulation (atomic for sputtering), per-pixel star /
// lightning / muzzle evaluation fused with the compose.
const char* kCudaSource = R"CUDA(
extern "C" {

__device__ __forceinline__ float vfx_finite(float v) { return isfinite(v) ? v : 0.0f; }
__device__ __forceinline__ float vfx_clamp01(float v) {
    v = vfx_finite(v);
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}
__device__ __forceinline__ float vfx_max0fin(float v) { v = vfx_finite(v); return v > 0.0f ? v : 0.0f; }

// Bit-identical to core hash01 (uint32 casts of int64 keys, >>15 second mix).
__device__ __forceinline__ float vfx_hash01(long long a, long long b, long long c, long long d) {
    unsigned int h = (unsigned int)a * 2654435761u + 0x9e3779b9u;
    h ^= (unsigned int)b * 2246822519u; h = (h << 13) | (h >> 19); h *= 3266489917u;
    h ^= (unsigned int)c * 668265263u;  h = (h << 17) | (h >> 15); h *= 2246822519u;
    h ^= (unsigned int)d * 374761393u;
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
    return float(h >> 8) * (1.0f / 16777216.0f);
}
__device__ __forceinline__ float vfx_hash_sym(long long a, long long b, long long c, long long d) {
    return vfx_hash01(a, b, c, d) * 2.0f - 1.0f;
}

__device__ __forceinline__ float4 vfx_read_raw(const char* bytes, int rb, int x, int y) {
    return *(reinterpret_cast<const float4*>(bytes + (long long)y * rb) + x);
}

// OFX premul read pixel (may carry negative RGB; sanitized by the core step).
__device__ __forceinline__ float4 vfx_read_premul(float4 s, int unpremul) {
    float pa = vfx_clamp01(s.w);
    if (pa <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (unpremul) {
        return make_float4(vfx_finite(s.x) * pa, vfx_finite(s.y) * pa, vfx_finite(s.z) * pa, pa);
    }
    return make_float4(vfx_finite(s.x), vfx_finite(s.y), vfx_finite(s.z), pa);
}

// Core sanitized premul pixel.
__device__ __forceinline__ float4 vfx_sanitize(float4 pm_read) {
    float a = vfx_clamp01(pm_read.w);
    if (a <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return make_float4(vfx_max0fin(pm_read.x), vfx_max0fin(pm_read.y), vfx_max0fin(pm_read.z), a);
}

// write_image_ofx float conversion (premul -> stored pixel).
__device__ __forceinline__ float4 vfx_write_convert(float4 p, int dst_premul) {
    float oa = vfx_clamp01(p.w);
    float orr, og, ob;
    if (dst_premul) {
        if (oa <= 0.0f) { orr = og = ob = 0.0f; }
        else {
            orr = fminf(vfx_finite(p.x), oa);
            og = fminf(vfx_finite(p.y), oa);
            ob = fminf(vfx_finite(p.z), oa);
        }
    } else {
        if (oa <= 1e-7f) { orr = og = ob = 0.0f; oa = 0.0f; }
        else {
            float inv = 1.0f / oa;
            orr = vfx_clamp01(vfx_finite(p.x) * inv);
            og = vfx_clamp01(vfx_finite(p.y) * inv);
            ob = vfx_clamp01(vfx_finite(p.z) * inv);
        }
    }
    return make_float4(orr, og, ob, oa);
}

__device__ __forceinline__ int vfx_sample_coord(int i, int src_n, int dst_n) {
    int s = (src_n == dst_n) ? i : int((long long)i * src_n / (dst_n > 0 ? dst_n : 1));
    return s < 0 ? 0 : (s >= src_n ? src_n - 1 : s);
}

__device__ __forceinline__ float4 vfx_base_at(const char* bytes, int rb, int sw, int sh, int unpremul,
                                              int tw, int th_img, int x, int y) {
    int sx = vfx_sample_coord(x, sw, tw);
    int sy = vfx_sample_coord(y, sh, th_img);
    return vfx_sanitize(vfx_read_premul(vfx_read_raw(bytes, rb, sx, sy), unpremul));
}

// Shared composite: fx_only or over-composite of straight fx color.
__device__ __forceinline__ float4 vfx_compose(float4 base, float mask_v, float intensity,
                                              float fxr, float fxg, float fxb, int fx_only) {
    float la = vfx_clamp01(mask_v * intensity);
    if (fx_only) {
        if (la <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return make_float4(fxr * la, fxg * la, fxb * la, la);
    }
    if (la <= 0.0f) return base;
    float oa = vfx_clamp01(base.w * (1.0f - la) + la);
    return make_float4(vfx_max0fin(base.x * (1.0f - la) + fxr * la),
                       vfx_max0fin(base.y * (1.0f - la) + fxg * la),
                       vfx_max0fin(base.z * (1.0f - la) + fxb * la), oa);
}

// ---- Mode 0: sputtering stamps (1 thread per particle, atomic adds) ----
__global__ void vfx_sputter_stamp(float* __restrict__ d_mask, int tw, int th_img, int npart,
                                  float cx, float cy, float radius_px, float mn,
                                  long long seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= npart) return;
    const float kPi = 3.141592653589793f;
    float ha = vfx_hash01(seed, 101, i, 1);
    float hr = sqrtf(vfx_hash01(seed, 102, i, 2));
    float ang = ha * (2.0f * kPi);
    float rr = hr * radius_px;
    float px = cx + cosf(ang) * rr;
    float py = cy + sinf(ang) * rr;
    float sig_scale = fminf(fmaxf(mn / 256.0f, 0.6f), 1.4f);
    float sig = (0.8f + 2.6f * vfx_hash01(seed, 103, i, 3)) * sig_scale;
    float amp = 0.35f + 0.65f * vfx_hash01(seed, 104, i, 4);
    if (!(sig > 0.0f) || amp <= 0.0f) return;
    int rad = int(ceilf(sig * 2.5f));
    if (rad < 1) rad = 1;
    int x0 = int(floorf(px)) - rad; if (x0 < 0) x0 = 0;
    int x1 = int(ceilf(px)) + rad; if (x1 > tw - 1) x1 = tw - 1;
    int y0 = int(floorf(py)) - rad; if (y0 < 0) y0 = 0;
    int y1 = int(ceilf(py)) + rad; if (y1 > th_img - 1) y1 = th_img - 1;
    float inv = 1.0f / fmaxf(1e-6f, sig * sig);
    for (int yy = y0; yy <= y1; ++yy) {
        for (int xx = x0; xx <= x1; ++xx) {
            float dx = float(xx) - px, dy = float(yy) - py;
            float d2 = (dx * dx + dy * dy) * inv;
            if (d2 > 6.25f) continue;
            float fall = fmaxf(0.0f, 1.0f - d2 * 0.16f);
            atomicAdd(&d_mask[(size_t)yy * tw + xx], amp * fall * fall);
        }
    }
}

__global__ void vfx_compose_mask(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                                 const float* __restrict__ d_mask,
                                 char* __restrict__ dst_bytes, int dst_rb, int dst_premul,
                                 int tw, int th_img, float intensity,
                                 float fxr, float fxg, float fxb, int fx_only) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    float4 base = vfx_base_at(src_bytes, src_rb, sw, sh, src_unpremul, tw, th_img, x, y);
    float4 outp = vfx_compose(base, d_mask[(size_t)y * tw + x], intensity, fxr, fxg, fxb, fx_only);
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_rb) + x;
    *dp = vfx_write_convert(outp, dst_premul);
}

// ---- Mode 1: star sparkles, per-pixel loop over stars ----
__global__ void vfx_star_compose(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                                 char* __restrict__ dst_bytes, int dst_rb, int dst_premul,
                                 int tw, int th_img, float cx, float cy, float radius_px, float mn,
                                 long long seed, int nstars,
                                 float intensity, float fxr, float fxg, float fxb, int fx_only) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    const float kPi = 3.141592653589793f;
    const float thick = fmaxf(1.0f, mn * 0.006f);
    const float thick2 = thick * thick;
    const float r2_denom = fmaxf(1.0f, thick * thick * 4.0f);
    float mask_v = 0.0f;
    for (int s = 0; s < nstars; ++s) {
        float ha = vfx_hash01(seed, 201, s, 1);
        float sx, sy;
        if (s == 0) { sx = cx; sy = cy; }
        else {
            float ang = ha * (2.0f * kPi);
            float rr = sqrtf(vfx_hash01(seed, 202, s, 2)) * radius_px * 0.9f;
            sx = cx + cosf(ang) * rr; sy = cy + sinf(ang) * rr;
        }
        float L = fmaxf(4.0f, radius_px * (0.25f + 0.45f * vfx_hash01(seed, 203, s, 3)));
        int rad = int(ceilf(L)) + 2;
        int x0 = int(floorf(sx)) - rad; if (x0 < 0) x0 = 0;
        int x1 = int(ceilf(sx)) + rad; if (x1 > tw - 1) x1 = tw - 1;
        int y0 = int(floorf(sy)) - rad; if (y0 < 0) y0 = 0;
        int y1 = int(ceilf(sy)) + rad; if (y1 > th_img - 1) y1 = th_img - 1;
        if (x < x0 || x > x1 || y < y0 || y > y1) continue;
        float rot = vfx_hash01(seed, 204, s, 4) * kPi;
        float amp = 0.55f + 0.45f * vfx_hash01(seed, 205, s, 5);
        float cr = cosf(rot), sr = sinf(rot);
        float dx = float(x) - sx, dy = float(y) - sy;
        float u = dx * cr + dy * sr;
        float v = -dx * sr + dy * cr;
        float au = fabsf(u), av = fabsf(v);
        float c = 0.0f;
        if (au < L) c = fmaxf(c, (1.0f - au / L) * expf(-(v * v) / thick2));
        if (av < L) c = fmaxf(c, (1.0f - av / L) * expf(-(u * u) / thick2));
        float d45 = (au + av) * 0.70710678f;
        float w45 = fabsf(u - v) * 0.70710678f;
        float w45b = fabsf(u + v) * 0.70710678f;
        if (d45 < L * 0.7f) {
            c = fmaxf(c, 0.55f * (1.0f - d45 / (L * 0.7f)) * expf(-(w45 * w45) / thick2));
            c = fmaxf(c, 0.55f * (1.0f - d45 / (L * 0.7f)) * expf(-(w45b * w45b) / thick2));
        }
        float r2 = dx * dx + dy * dy;
        c += 0.8f * expf(-r2 / r2_denom);
        if (c > 0.0f) mask_v += amp * c;
    }
    float4 base = vfx_base_at(src_bytes, src_rb, sw, sh, src_unpremul, tw, th_img, x, y);
    float4 outp = vfx_compose(base, mask_v, intensity, fxr, fxg, fxb, fx_only);
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_rb) + x;
    *dp = vfx_write_convert(outp, dst_premul);
}

// ---- Mode 2: lightning segments (host-packed, uploaded per frame) ----
struct LightningSeg {
    float ax, ay, bx, by, amp, core_sig, glow_sig;
    int cnt;
    float min_x, max_x, min_y, max_y;
};

__device__ __forceinline__ float vfx_stamp_at(float px, float py, float sig, float amp_st, float fx, float fy) {
    if (!(sig > 0.0f) || amp_st <= 0.0f) return 0.0f;
    int rad = int(ceilf(sig * 2.5f));
    if (rad < 1) rad = 1;
    int tw_dummy = 0; (void)tw_dummy;
    float x0f = floorf(px) - float(rad);
    float x1f = ceilf(px) + float(rad);
    float y0f = floorf(py) - float(rad);
    float y1f = ceilf(py) + float(rad);
    if (fx < x0f || fx > x1f || fy < y0f || fy > y1f) return 0.0f;
    float inv = 1.0f / fmaxf(1e-6f, sig * sig);
    float dx = fx - px, dy = fy - py;
    float d2 = (dx * dx + dy * dy) * inv;
    if (d2 > 6.25f) return 0.0f;
    float fall = fmaxf(0.0f, 1.0f - d2 * 0.16f);
    return amp_st * fall * fall;
}

__global__ void vfx_lightning_compose(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                                      const LightningSeg* __restrict__ d_segs, int nsegs,
                                      char* __restrict__ dst_bytes, int dst_rb, int dst_premul,
                                      int tw, int th_img,
                                      float intensity, float fxr, float fxg, float fxb, int fx_only) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    float mask_v = 0.0f;
    float fx = float(x), fy = float(y);
    for (int si = 0; si < nsegs; ++si) {
        const LightningSeg& sg = d_segs[si];
        if (fx < sg.min_x || fx > sg.max_x || fy < sg.min_y || fy > sg.max_y) continue;
        for (int k = 0; k <= sg.cnt; ++k) {
            float t = float(k) / float(sg.cnt);
            float sx = sg.ax + (sg.bx - sg.ax) * t;
            float sy = sg.ay + (sg.by - sg.ay) * t;
            mask_v += vfx_stamp_at(sx, sy, sg.glow_sig, sg.amp * 0.35f, fx, fy);
            mask_v += vfx_stamp_at(sx, sy, sg.core_sig, sg.amp, fx, fy);
        }
    }
    float4 base = vfx_base_at(src_bytes, src_rb, sw, sh, src_unpremul, tw, th_img, x, y);
    float4 outp = vfx_compose(base, mask_v, intensity, fxr, fxg, fxb, fx_only);
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_rb) + x;
    *dp = vfx_write_convert(outp, dst_premul);
}

// ---- Mode 3: muzzle flash, per-pixel spike loop ----
__global__ void vfx_muzzle_compose(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                                   char* __restrict__ dst_bytes, int dst_rb, int dst_premul,
                                   int tw, int th_img, float cx, float cy, float radius_px,
                                   long long seed, int nspike, int bx0, int bx1, int by0, int by1,
                                   float glow_denom,
                                   float intensity, float fxr, float fxg, float fxb, int fx_only) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    float mask_v = 0.0f;
    if (x >= bx0 && x <= bx1 && y >= by0 && y <= by1) {
        const float kPi = 3.141592653589793f;
        float dx = float(x) - cx, dy = float(y) - cy;
        float r = sqrtf(dx * dx + dy * dy);
        float c = expf(-(r * r) / glow_denom);
        if (r > 1e-4f) {
            float ang = atan2f(dy, dx);
            float best = 0.0f;
            for (int i = 0; i < nspike; ++i) {
                float sp_ang = (2.0f * kPi) * float(i) / float(nspike) + vfx_hash_sym(seed, 401, i, 1) * 0.35f;
                float sp_len = radius_px * (0.45f + 0.55f * vfx_hash01(seed, 402, i, 2));
                float sp_wid = 0.10f + 0.20f * vfx_hash01(seed, 403, i, 3);
                float sp_amp = 0.6f + 0.4f * vfx_hash01(seed, 404, i, 4);
                float d = ang - sp_ang;
                while (d > kPi) d -= 2.0f * kPi;
                while (d < -kPi) d += 2.0f * kPi;
                float ad = fabsf(d);
                if (ad < sp_wid && r < sp_len) {
                    float across = 1.0f - ad / sp_wid;
                    float along = 1.0f - r / sp_len;
                    best = fmaxf(best, across * along * sp_amp);
                }
            }
            c = fmaxf(c, best);
        }
        if (c > 0.0f) mask_v = c;
    }
    float4 base = vfx_base_at(src_bytes, src_rb, sw, sh, src_unpremul, tw, th_img, x, y);
    float4 outp = vfx_compose(base, mask_v, intensity, fxr, fxg, fxb, fx_only);
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_rb) + x;
    *dp = vfx_write_convert(outp, dst_premul);
}

} // extern "C"
)CUDA";

enum CudaKernelIdx { K_SPUTTER = 0, K_COMPOSE_MASK, K_STAR, K_LIGHTNING, K_MUZZLE, K_COUNT };

// Host-side normalization identical to render_vfx.
float clamp_finite_host(float v, float lo, float hi, float fb) {
    return std::isfinite(v) ? std::clamp(v, lo, hi) : fb;
}

struct NormParams {
    int mode = 0;
    float cx = 0.0f, cy = 0.0f;
    float radius_n = 0.25f;
    float density = 1.0f;
    float intensity = 1.0f;
    float fxr = 0.0f, fxg = 0.0f, fxb = 0.0f;
    long long seed = 0;
    bool fx_only = false;
    float mn = 0.0f;
    float radius_px = 2.0f;
};

NormParams normalize_params(const animecomp::VFXParams& p, int tw, int th_img) {
    auto finite_or = [](float v, float fb) { return std::isfinite(v) ? v : fb; };
    NormParams n;
    n.mode = std::clamp(p.vfx_mode, 0, 3);
    n.cx = animecomp::clamp01(clamp_finite_host(p.center_x, 0.0f, 1.0f, 0.5f)) * float(std::max(0, tw - 1));
    n.cy = animecomp::clamp01(clamp_finite_host(p.center_y, 0.0f, 1.0f, 0.5f)) * float(std::max(0, th_img - 1));
    n.radius_n = clamp_finite_host(p.radius, 0.01f, 1.0f, 0.25f);
    n.density = clamp_finite_host(p.density, 0.1f, 5.0f, 1.0f);
    n.intensity = clamp_finite_host(p.intensity, 0.0f, 5.0f, 1.0f);
    n.fxr = animecomp::clamp01(finite_or(p.fx_r, 0.0f));
    n.fxg = animecomp::clamp01(finite_or(p.fx_g, 0.0f));
    n.fxb = animecomp::clamp01(finite_or(p.fx_b, 0.0f));
    n.seed = int64_t(p.seed);
    n.fx_only = p.fx_only;
    n.mn = float(std::min(tw, th_img));
    n.radius_px = std::max(2.0f, n.radius_n * n.mn);
    return n;
}

// Host copy of the core hash (bit-identical) for lightning segment packing.
inline float hash01_host_lp(int64_t a, int64_t b, int64_t c, int64_t d) {
    uint32_t h = uint32_t(a) * 2654435761u + 0x9e3779b9u;
    h ^= uint32_t(b) * 2246822519u; h = (h << 13) | (h >> 19); h *= 3266489917u;
    h ^= uint32_t(c) * 668265263u;  h = (h << 17) | (h >> 15); h *= 2246822519u;
    h ^= uint32_t(d) * 374761393u;
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
    return float(h >> 8) * (1.0f / 16777216.0f);
}
inline float hash_sym_host_lp(int64_t a, int64_t b, int64_t c, int64_t d) {
    return hash01_host_lp(a, b, c, d) * 2.0f - 1.0f;
}

struct LightningSegHost {
    float ax, ay, bx, by, amp, core_sig, glow_sig;
    int cnt;
    float min_x, max_x, min_y, max_y;
};

// Replicate the CPU lightning polyline generation exactly, packed per segment.
std::vector<LightningSegHost> build_lightning_segments(int tw, int th_img, const NormParams& np) {
    const double kPiD = 3.14159265358979323846;
    float base_ang = hash01_host_lp(np.seed, 301, 1, 1) * float(2.0 * kPiD);
    float dirx = std::cos(base_ang), diry = std::sin(base_ang);
    float perpx = -diry, perpy = dirx;
    float len = np.radius_px * 2.0f;
    const int steps = 28;
    float lx[29], ly[29];
    for (int i = 0; i <= steps; ++i) {
        float t = float(i) / float(steps);
        float jitter = (i == 0 || i == steps) ? 0.0f : hash_sym_host_lp(np.seed, 302, i, 2) * np.radius_px * 0.28f * std::sin(float(kPiD) * t);
        lx[i] = np.cx + dirx * (t - 0.5f) * len + perpx * jitter;
        ly[i] = np.cy + diry * (t - 0.5f) * len + perpy * jitter;
    }
    float core_sig = std::max(0.7f, np.mn * 0.004f);
    float glow_sig = std::max(2.0f, np.mn * 0.018f);
    std::vector<LightningSegHost> segs;
    auto add_polyline = [&](const float* px, const float* py, int count, float amp, float csig, float gsig) {
        for (int i = 1; i < count; ++i) {
            float ax = px[i - 1], ay = py[i - 1], bx = px[i], by = py[i];
            float seg = std::hypot(bx - ax, by - ay);
            int cnt = std::max(1, int(std::ceil(seg * 2.0f)));
            LightningSegHost sg;
            sg.ax = ax; sg.ay = ay; sg.bx = bx; sg.by = by;
            sg.amp = amp; sg.core_sig = csig; sg.glow_sig = gsig; sg.cnt = cnt;
            int mnx = INT_MAX, mxx = INT_MIN, mny = INT_MAX, mxy = INT_MIN;
            for (int k = 0; k <= cnt; ++k) {
                float t = float(k) / float(cnt);
                float sx = ax + (bx - ax) * t, sy = ay + (by - ay) * t;
                const float sigs[2] = {gsig, csig};
                for (float sig : sigs) {
                    int rad = std::max(1, int(std::ceil(sig * 2.5f)));
                    mnx = std::min(mnx, int(std::floor(sx)) - rad);
                    mxx = std::max(mxx, int(std::ceil(sx)) + rad);
                    mny = std::min(mny, int(std::floor(sy)) - rad);
                    mxy = std::max(mxy, int(std::ceil(sy)) + rad);
                }
            }
            sg.min_x = float(mnx); sg.max_x = float(mxx);
            sg.min_y = float(mny); sg.max_y = float(mxy);
            segs.push_back(sg);
        }
    };
    add_polyline(lx, ly, steps + 1, 1.0f, core_sig, glow_sig);
    int nbranch = std::clamp(int(std::lround(1.0 + np.density * 1.5)), 1, 10);
    for (int b = 0; b < nbranch; ++b) {
        int anchor = 4 + int(hash01_host_lp(np.seed, 303, b, 3) * float(steps - 8));
        float ang = base_ang + (hash01_host_lp(np.seed, 304, b, 4) - 0.5f) * 2.4f + (hash01_host_lp(np.seed, 305, b, 5) > 0.5f ? 0.9f : -0.9f);
        float blen = np.radius_px * (0.3f + 0.5f * hash01_host_lp(np.seed, 306, b, 6));
        const int bs = 8;
        float bx[9], by[9];
        for (int i = 0; i <= bs; ++i) {
            float t = float(i) / float(bs);
            float jit = hash_sym_host_lp(np.seed, 307 + b, i, 7) * np.radius_px * 0.08f;
            bx[i] = lx[anchor] + std::cos(ang) * blen * t - std::sin(ang) * jit;
            by[i] = ly[anchor] + std::sin(ang) * blen * t + std::cos(ang) * jit;
        }
        add_polyline(bx, by, bs + 1, 0.75f, core_sig, glow_sig * 0.7f);
    }
    (void)tw; (void)th_img;
    return segs;
}

// Try the native CUDA path. False on any failure.
bool try_cuda_render(void* stream, OFX::Image* src, OFX::Image* dst,
                     int tw, int th_img, const NormParams& np) {
    namespace cu = animecomp::ofx::cuda;
    if (!cu::is_available()) return false;
    void* ctx = nullptr;
    int dev = -1;
    if (!cu::get_current_ctx_and_dev(ctx, dev)) return false;
    static const char* kNames[K_COUNT] = {"vfx_sputter_stamp", "vfx_compose_mask", "vfx_star_compose",
                                          "vfx_lightning_compose", "vfx_muzzle_compose"};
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
    const size_t n = size_t(tw) * size_t(th_img);
    float intensity = np.intensity, fxr = np.fxr, fxg = np.fxg, fxb = np.fxb;
    int fx_only = np.fx_only ? 1 : 0;

    if (np.mode == 0) { // Sputtering via atomic stamps into d_mask
        cu::ScratchSlot* slot = cu::get_scratch_slot(ctx, stream, kCudaKey);
        if (!slot) return false;
        std::lock_guard<std::recursive_mutex> lock(slot->mutex);
        void* d_mask = cu::ensure_bytes(*slot, stream, 0, n * sizeof(float));
        if (!d_mask) return false;
        if (!cu::memset_d32_async(d_mask, 0, n, stream)) return false;
        double area_scale = double(tw) * double(th_img) / (128.0 * 128.0);
        int npart = int(std::lround(320.0 * np.density * std::max(1.0, area_scale)));
        npart = std::clamp(npart, 16, 120000);
        {
            float cx = np.cx, cy = np.cy, radius_px = np.radius_px, mn = np.mn;
            long long seed = np.seed;
            unsigned sgx = unsigned((npart + 255) / 256);
            void* a[] = {&d_mask, &tw, &th_img, &npart, &cx, &cy, &radius_px, &mn, &seed};
            if (!cu::launch(mod->funcs[K_SPUTTER], sgx, 1, 1, 256, 1, 1, stream, a)) return false;
        }
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul,
                     &d_mask, (void*)&dst_bytes, &dst_rb, &dst_premul,
                     &tw, &th_img, &intensity, &fxr, &fxg, &fxb, &fx_only};
        return cu::launch(mod->funcs[K_COMPOSE_MASK], gx, gy, 1, 16, 16, 1, stream, a);
    }

    if (np.mode == 1) { // Star: zero scratch
        int nstars = std::clamp(int(std::lround(4.0 + np.density * 5.0)), 1, 40);
        float cx = np.cx, cy = np.cy, radius_px = np.radius_px, mn = np.mn;
        long long seed = np.seed;
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul,
                     (void*)&dst_bytes, &dst_rb, &dst_premul, &tw, &th_img,
                     &cx, &cy, &radius_px, &mn, &seed, &nstars,
                     &intensity, &fxr, &fxg, &fxb, &fx_only};
        return cu::launch(mod->funcs[K_STAR], gx, gy, 1, 16, 16, 1, stream, a);
    }

    if (np.mode == 2) { // Lightning: host-packed segments uploaded per frame
        cu::ScratchSlot* slot = cu::get_scratch_slot(ctx, stream, kCudaKey);
        if (!slot) return false;
        std::lock_guard<std::recursive_mutex> lock(slot->mutex);
        std::vector<LightningSegHost> segs = build_lightning_segments(tw, th_img, np);
        if (segs.empty()) return false;
        void* d_segs = cu::ensure_bytes(*slot, stream, 1, segs.size() * sizeof(LightningSegHost));
        if (!d_segs) return false;
        if (!cu::memcpy_htod_sync(d_segs, segs.data(), segs.size() * sizeof(LightningSegHost), stream)) return false;
        int nsegs = int(segs.size());
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul,
                     &d_segs, &nsegs, (void*)&dst_bytes, &dst_rb, &dst_premul,
                     &tw, &th_img, &intensity, &fxr, &fxg, &fxb, &fx_only};
        return cu::launch(mod->funcs[K_LIGHTNING], gx, gy, 1, 16, 16, 1, stream, a);
    }

    // Mode 3: MuzzleFlash, zero scratch.
    {
        int nspike = std::clamp(int(std::lround(7.0 + np.density * 3.0)), 3, 32);
        int rad = int(std::ceil(np.radius_px)) + 2;
        int bx0 = std::max(0, int(std::floor(np.cx)) - rad);
        int bx1 = std::min(tw - 1, int(std::ceil(np.cx)) + rad);
        int by0 = std::max(0, int(std::floor(np.cy)) - rad);
        int by1 = std::min(th_img - 1, int(std::ceil(np.cy)) + rad);
        float glow_denom = std::max(1.0f, (np.radius_px * 0.22f) * (np.radius_px * 0.22f));
        float cx = np.cx, cy = np.cy, radius_px = np.radius_px;
        long long seed = np.seed;
        void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul,
                     (void*)&dst_bytes, &dst_rb, &dst_premul, &tw, &th_img,
                     &cx, &cy, &radius_px, &seed, &nspike, &bx0, &bx1, &by0, &by1,
                     &glow_denom, &intensity, &fxr, &fxg, &fxb, &fx_only};
        return cu::launch(mod->funcs[K_MUZZLE], gx, gy, 1, 16, 16, 1, stream, a);
    }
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
                              int tw, int th_img, const animecomp::VFXParams& params) {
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
    animecomp::render_vfx(fg, out, params);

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
        m_mode = fetchChoiceParam("vfxMode");
        m_cx = fetchDoubleParam("centerX"); m_cy = fetchDoubleParam("centerY");
        m_radius = fetchDoubleParam("radius"); m_density = fetchDoubleParam("density");
        m_intensity = fetchDoubleParam("intensity"); m_fxColor = fetchRGBParam("fxColor");
        m_seed = fetchIntParam("seed"); m_fxOnly = fetchBooleanParam("fxOnly");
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
        animecomp::VFXParams params;
        double v = 0; int iv = 0; bool bv = false;
        if (m_mode) { m_mode->getValueAtTime(time, iv); params.vfx_mode = iv; }
        if (m_cx) { m_cx->getValueAtTime(time, v); params.center_x = float(v); }
        if (m_cy) { m_cy->getValueAtTime(time, v); params.center_y = float(v); }
        if (m_radius) { m_radius->getValueAtTime(time, v); params.radius = float(v); }
        if (m_density) { m_density->getValueAtTime(time, v); params.density = float(v); }
        if (m_intensity) { m_intensity->getValueAtTime(time, v); params.intensity = float(v); }
        if (m_fxColor) { double r=1.0,g=0.9,b=0.6; m_fxColor->getValueAtTime(time, r, g, b); params.fx_r=float(r); params.fx_g=float(g); params.fx_b=float(b); }
        if (m_seed) { m_seed->getValueAtTime(time, iv); params.seed = iv; }
        if (m_fxOnly) { m_fxOnly->getValueAtTime(time, bv); params.fx_only = bv; }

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
        animecomp::render_vfx(fg, out, params);
        write_image_ofx_fast(dst, out, tw, th_img);
        delete src; delete dst;
    }
private:
    OFX::ChoiceParam* m_mode = nullptr;
    OFX::DoubleParam* m_cx = nullptr; OFX::DoubleParam* m_cy = nullptr;
    OFX::DoubleParam* m_radius = nullptr; OFX::DoubleParam* m_density = nullptr;
    OFX::DoubleParam* m_intensity = nullptr;
    OFX::RGBParam* m_fxColor = nullptr;
    OFX::IntParam* m_seed = nullptr; OFX::BooleanParam* m_fxOnly = nullptr;
};


class Factory : public OFX::PluginFactoryHelper<Factory> {
public:
    Factory() : OFX::PluginFactoryHelper<Factory>(kPluginId, 1, 0) {}
    void describe(OFX::ImageEffectDescriptor& desc) override {
        desc.setLabel(kPluginLabel); desc.setPluginGrouping(kPluginGroup);
        desc.setPluginDescription("AC VFX: deterministic Sputtering/Star/Lightning/MuzzleFlash effects (seeded).");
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
            OFX::ChoiceParamDescriptor* m = desc.defineChoiceParam("vfxMode"); m->setLabel("VFX Mode"); m->setScriptName("vfxMode");
            m->appendOption("Sputtering"); m->appendOption("Star"); m->appendOption("Lightning"); m->appendOption("MuzzleFlash");
            m->setDefault(0); m->setEnabled(true);
        }
        defineDouble("centerX", "Center X", 0.5, 0.0, 1.0);
        defineDouble("centerY", "Center Y", 0.5, 0.0, 1.0);
        defineDouble("radius", "Radius", 0.25, 0.01, 1.0);
        defineDouble("density", "Density", 1.0, 0.1, 5.0);
        defineDouble("intensity", "Intensity", 1.0, 0.0, 5.0);
        {
            OFX::RGBParamDescriptor* fc = desc.defineRGBParam("fxColor"); fc->setLabel("FX Color"); fc->setScriptName("fxColor"); fc->setDefault(1.0, 0.9, 0.6); fc->setRange(0.0, 0.0, 0.0, 1.0, 1.0, 1.0); fc->setEnabled(true);
        }
        defineInt("seed", "Seed", 1, 0, 99999);
        {
            OFX::BooleanParamDescriptor* fo = desc.defineBooleanParam("fxOnly"); fo->setLabel("FX Only"); fo->setScriptName("fxOnly"); fo->setDefault(false); fo->setEnabled(true);
        }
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
