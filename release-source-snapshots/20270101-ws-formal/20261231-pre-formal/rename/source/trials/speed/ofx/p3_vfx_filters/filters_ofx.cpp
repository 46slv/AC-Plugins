// AC Filters - OFX 1.4 plugin. See docs/contracts/p3-vfx-filters.md.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "ofxCore.h"
#include "ofxsImageEffect.h"
#include "ofxsMultiThread.h"
#include "ofxsParam.h"

#include "ofx_plugin_base.h"
#include "ofx_cuda_runtime.h"
#include "animecomp/p3_vfx_filters.h"

using namespace animecomp::ofx;

namespace {

const char* kPluginId = "com.46slv.ac.filters";
const char* kPluginLabel = "AC Filters";
const char* kPluginGroup = "AC";
const char* kCudaKey = "filters";

// Deterministic hash RNG: identical recipe to core/src/p3_vfx_filters.cpp.
inline float hash01_host(int64_t a, int64_t b, int64_t c, int64_t d) {
    uint32_t h = uint32_t(a) * 2654435761u + 0x9e3779b9u;
    h ^= uint32_t(b) * 2246822519u; h = (h << 13) | (h >> 19); h *= 3266489917u;
    h ^= uint32_t(c) * 668265263u;  h = (h << 17) | (h >> 15); h *= 2246822519u;
    h ^= uint32_t(d) * 374761393u;
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
    return float(h >> 8) * (1.0f / 16777216.0f);
}

// CUDA kernels mirror render_utility_filter exactly (sanitize src to
// premul, straight-space math, put_premul, write_image_ofx conversion).
const char* kCudaSource = R"CUDA(
extern "C" {

__device__ __forceinline__ float fl_finite(float v) { return isfinite(v) ? v : 0.0f; }
__device__ __forceinline__ float fl_clamp01(float v) {
    v = fl_finite(v);
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}
__device__ __forceinline__ float fl_max0fin(float v) { v = fl_finite(v); return v > 0.0f ? v : 0.0f; }

// Sanitized premul pixel from raw src (read_image_as_premul float path +
// sanitized_premul_copy element).
__device__ __forceinline__ float4 fl_sanitize(float4 s, int unpremul_src) {
    float pa = fl_clamp01(fl_finite(s.w));
    if (pa <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float pr, pg, pb;
    if (unpremul_src) {
        pr = fl_max0fin(fl_finite(s.x) * pa);
        pg = fl_max0fin(fl_finite(s.y) * pa);
        pb = fl_max0fin(fl_finite(s.z) * pa);
    } else {
        pr = fl_max0fin(s.x); pg = fl_max0fin(s.y); pb = fl_max0fin(s.z);
    }
    return make_float4(pr, pg, pb, pa);
}

// straight_rgb over a sanitized premul pixel (alpha collapses <= 1e-7).
__device__ __forceinline__ float4 fl_straight(float4 pm) {
    if (pm.w <= 1e-7f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float inv = 1.0f / pm.w;
    return make_float4(fl_finite(pm.x) * inv, fl_finite(pm.y) * inv, fl_finite(pm.z) * inv, pm.w);
}

// put_premul: straight RGB + alpha -> sanitized premul.
__device__ __forceinline__ float4 fl_put_premul(float r, float g, float b, float a) {
    a = fl_clamp01(a);
    if (a <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return make_float4(fl_clamp01(r) * a, fl_clamp01(g) * a, fl_clamp01(b) * a, a);
}

// write_image_ofx float conversion (premul img -> dst stored pixel).
__device__ __forceinline__ float4 fl_write_convert(float4 p, int dst_premul) {
    float oa = fl_clamp01(p.w);
    float orr, og, ob;
    if (dst_premul) {
        if (oa <= 0.0f) { orr = og = ob = 0.0f; }
        else {
            orr = fminf(fl_finite(p.x), oa);
            og = fminf(fl_finite(p.y), oa);
            ob = fminf(fl_finite(p.z), oa);
        }
    } else {
        if (oa <= 1e-7f) { orr = og = ob = 0.0f; oa = 0.0f; }
        else {
            float inv = 1.0f / oa;
            orr = fl_clamp01(fl_finite(p.x) * inv);
            og = fl_clamp01(fl_finite(p.y) * inv);
            ob = fl_clamp01(fl_finite(p.z) * inv);
        }
    }
    return make_float4(orr, og, ob, oa);
}

__device__ __forceinline__ float4 fl_load_sanitize(const char* src_bytes, int src_rb, int x, int y, int unpremul_src) {
    const float4* sp = reinterpret_cast<const float4*>(src_bytes + (long long)y * src_rb) + x;
    return fl_sanitize(*sp, unpremul_src);
}
__device__ __forceinline__ float4 fl_load_straight(const char* src_bytes, int src_rb, int w, int h, int x, int y, int unpremul_src) {
    int cx = x < 0 ? 0 : (x >= w ? w - 1 : x);
    int cy = y < 0 ? 0 : (y >= h ? h - 1 : y);
    return fl_straight(fl_load_sanitize(src_bytes, src_rb, cx, cy, unpremul_src));
}
__device__ __forceinline__ void fl_store(char* dst_bytes, int dst_rb, int x, int y, float4 premul, int dst_premul) {
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_rb) + x;
    *dp = fl_write_convert(premul, dst_premul);
}

// Modes 1,2,3,4,7,8,9,10,11: one thread per pixel, src -> dst directly.
__global__ void flt_pixel_modes(const char* __restrict__ src_bytes, int src_rb,
                                char* __restrict__ dst_bytes, int dst_rb,
                                int w, int h,
                                int x_lo, int y_lo, int cols, int rows,
                                int mode, int unpremul_src, int dst_premul,
                                float amount, float tolerance, int levels,
                                float fr, float fg, float fb,
                                int seed_ix, int seed_iy)
{
    int x = x_lo + blockIdx.x * blockDim.x + threadIdx.x;
    int y = y_lo + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= x_lo + cols || y >= y_lo + rows) return;

    float4 outp;
    if (mode == 1) { // Emboss
        float4 c = fl_load_straight(src_bytes, src_rb, w, h, x, y, unpremul_src);
        if (c.w <= 0.0f) {
            outp = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        } else {
            float4 nw = fl_load_straight(src_bytes, src_rb, w, h, x - 1, y - 1, unpremul_src);
            float4 n = fl_load_straight(src_bytes, src_rb, w, h, x, y - 1, unpremul_src);
            float4 west = fl_load_straight(src_bytes, src_rb, w, h, x - 1, y, unpremul_src);
            float4 s = fl_load_straight(src_bytes, src_rb, w, h, x, y + 1, unpremul_src);
            float4 e = fl_load_straight(src_bytes, src_rb, w, h, x + 1, y, unpremul_src);
            float4 se = fl_load_straight(src_bytes, src_rb, w, h, x + 1, y + 1, unpremul_src);
            float k = amount * 0.25f;
            float orr = 0.5f + k * ((se.x + s.x + e.x) - (nw.x + n.x + west.x));
            float og = 0.5f + k * ((se.y + s.y + e.y) - (nw.y + n.y + west.y));
            float ob = 0.5f + k * ((se.z + s.z + e.z) - (nw.z + n.z + west.z));
            outp = fl_put_premul(orr, og, ob, c.w);
        }
        fl_store(dst_bytes, dst_rb, x, y, outp, dst_premul);
        return;
    }

    if (mode == 10) { // ColorSampler: seed straight colour, per-pixel premul alpha
        float4 pm = fl_load_sanitize(src_bytes, src_rb, x, y, unpremul_src);
        float4 ss = fl_load_straight(src_bytes, src_rb, w, h, seed_ix, seed_iy, unpremul_src);
        outp = fl_put_premul(ss.x, ss.y, ss.z, pm.w);
        fl_store(dst_bytes, dst_rb, x, y, outp, dst_premul);
        return;
    }

    float4 c = fl_load_straight(src_bytes, src_rb, w, h, x, y, unpremul_src);
    if (c.w <= 0.0f) {
        fl_store(dst_bytes, dst_rb, x, y, make_float4(0.0f, 0.0f, 0.0f, 0.0f), dst_premul);
        return;
    }
    float orr = c.x, og = c.y, ob = c.z;
    if (mode == 2) {
        float t = (w > 1) ? float(x) / float(w - 1) : 0.0f;
        float k = fl_clamp01(amount) * t;
        orr = c.x + (fr - c.x) * k;
        og = c.y + (fg - c.y) * k;
        ob = c.z + (fb - c.z) * k;
    } else if (mode == 3) {
        orr = 0.5f + 0.5f * tanhf(2.0f * amount * (fminf(fmaxf(c.x, 0.0f), 1.0f) - 0.5f));
        og = 0.5f + 0.5f * tanhf(2.0f * amount * (fminf(fmaxf(c.y, 0.0f), 1.0f) - 0.5f));
        ob = 0.5f + 0.5f * tanhf(2.0f * amount * (fminf(fmaxf(c.z, 0.0f), 1.0f) - 0.5f));
    } else if (mode == 4) {
        float l = 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
        orr = og = ob = l;
    } else if (mode == 7) {
        float m = fmaxf(fl_finite(amount), 0.0f);
        orr = c.x * fr * m; og = c.y * fg * m; ob = c.z * fb * m;
    } else if (mode == 8) {
        float inv_levels = 1.0f / float(levels - 1 > 1 ? levels - 1 : 1);
        float lv = float(levels - 1);
        orr = floorf(fl_clamp01(c.x) * lv + 0.5f) * inv_levels;
        og = floorf(fl_clamp01(c.y) * lv + 0.5f) * inv_levels;
        ob = floorf(fl_clamp01(c.z) * lv + 0.5f) * inv_levels;
    } else if (mode == 9) {
        float l = 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
        float v = (l >= tolerance) ? 1.0f : 0.0f;
        orr = og = ob = v;
    } else { // 11 ColorSpaceInvert
        orr = 1.0f - fl_clamp01(c.x);
        og = 1.0f - fl_clamp01(c.y);
        ob = 1.0f - fl_clamp01(c.z);
    }
    outp = fl_put_premul(orr, og, ob, c.w);
    fl_store(dst_bytes, dst_rb, x, y, outp, dst_premul);
}

// Shared-memory tile reduction + fill (mode 5 mosaic tile / mode 6 cell).
__device__ __forceinline__ void fl_tile_reduce_fill(
    const char* __restrict__ src_bytes, int src_rb,
    char* __restrict__ dst_bytes, int dst_rb,
    int w, int x0, int y0, int x1, int y1,
    int wr_x0, int wr_y0, int wr_x1, int wr_y1,
    int unpremul_src, int dst_premul,
    double* shr_r, double* shr_g, double* shr_b, double* shr_a)
{
    int tw = x1 - x0, th = y1 - y0;
    int cnt = tw * th;
    double sr = 0.0, sg = 0.0, sb = 0.0, sa = 0.0;
    for (int i = (int)threadIdx.x; i < cnt; i += (int)blockDim.x) {
        int px = x0 + (i % tw);
        int py = y0 + (i / tw);
        float4 pm = fl_load_sanitize(src_bytes, src_rb, px, py, unpremul_src);
        sr += (double)pm.x; sg += (double)pm.y; sb += (double)pm.z; sa += (double)pm.w;
    }
    int tid = (int)threadIdx.x;
    shr_r[tid] = sr; shr_g[tid] = sg; shr_b[tid] = sb; shr_a[tid] = sa;
    __syncthreads();
    for (int stride = (int)blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shr_r[tid] += shr_r[tid + stride];
            shr_g[tid] += shr_g[tid + stride];
            shr_b[tid] += shr_b[tid + stride];
            shr_a[tid] += shr_a[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        float mr = cnt > 0 ? float(shr_r[0] / (double)cnt) : 0.0f;
        float mg = cnt > 0 ? float(shr_g[0] / (double)cnt) : 0.0f;
        float mb = cnt > 0 ? float(shr_b[0] / (double)cnt) : 0.0f;
        float ma = cnt > 0 ? fl_clamp01(float(shr_a[0] / (double)cnt)) : 0.0f;
        float4 val;
        if (ma <= 0.0f) val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        else val = make_float4(fl_max0fin(mr), fl_max0fin(mg), fl_max0fin(mb), ma);
        int wx0 = x0 > wr_x0 ? x0 : wr_x0;
        int wy0 = y0 > wr_y0 ? y0 : wr_y0;
        int wx1 = x1 < wr_x1 ? x1 : wr_x1;
        int wy1 = y1 < wr_y1 ? y1 : wr_y1;
        (void)w;
        for (int yy = wy0; yy < wy1; ++yy)
            for (int xx = wx0; xx < wx1; ++xx)
                fl_store(dst_bytes, dst_rb, xx, yy, val, dst_premul);
    }
}

__global__ void flt_mosaic_tile(const char* __restrict__ src_bytes, int src_rb,
                                char* __restrict__ dst_bytes, int dst_rb,
                                int w, int h, int block,
                                int wr_x0, int wr_y0, int wr_x1, int wr_y1,
                                int unpremul_src, int dst_premul)
{
    __shared__ double shr_r[128], shr_g[128], shr_b[128], shr_a[128];
    int x0 = (int)blockIdx.x * block;
    int y0 = (int)blockIdx.y * block;
    int x1 = x0 + block < w ? x0 + block : w;
    int y1 = y0 + block < h ? y0 + block : h;
    fl_tile_reduce_fill(src_bytes, src_rb, dst_bytes, dst_rb, w, x0, y0, x1, y1,
                        wr_x0, wr_y0, wr_x1, wr_y1, unpremul_src, dst_premul,
                        shr_r, shr_g, shr_b, shr_a);
}

__global__ void flt_random_tile(const char* __restrict__ src_bytes, int src_rb,
                                char* __restrict__ dst_bytes, int dst_rb,
                                int w, int h,
                                const int4* __restrict__ cells,
                                int wr_x0, int wr_y0, int wr_x1, int wr_y1,
                                int unpremul_src, int dst_premul)
{
    __shared__ double shr_r[64], shr_g[64], shr_b[64], shr_a[64];
    int4 c = cells[blockIdx.x];
    fl_tile_reduce_fill(src_bytes, src_rb, dst_bytes, dst_rb, w, c.x, c.y, c.z, c.w,
                        wr_x0, wr_y0, wr_x1, wr_y1, unpremul_src, dst_premul,
                        shr_r, shr_g, shr_b, shr_a);
    (void)h;
}

} // extern "C"
)CUDA";

enum CudaKernelIdx { K_PIXEL = 0, K_MOSAIC, K_RANDOM, K_COUNT };

// Normalized parameters, identical to the core's normalization.
struct NormParams {
    int mode = 0;
    float tolerance = 0.1f;
    float amount = 1.0f;
    int block = 8;
    int levels = 6;
    float fr = 1.0f, fg = 0.0f, fb = 0.0f;
    int seed_ix = 0, seed_iy = 0;
    int64_t seed = 1;
};

float clamp_finite_host(float v, float lo, float hi, float fb) {
    return std::isfinite(v) ? std::clamp(v, lo, hi) : fb;
}

NormParams normalize_params(const animecomp::UtilityFilterParams& p, int w, int h) {
    NormParams n;
    n.mode = std::clamp(p.filter_mode, 0, 11);
    float sxf = clamp_finite_host(p.seed_x, 0.0f, 1.0f, 0.5f) * float(std::max(0, w - 1));
    float syf = clamp_finite_host(p.seed_y, 0.0f, 1.0f, 0.5f) * float(std::max(0, h - 1));
    n.seed_ix = std::clamp(int(std::lround(sxf)), 0, std::max(0, w - 1));
    n.seed_iy = std::clamp(int(std::lround(syf)), 0, std::max(0, h - 1));
    n.tolerance = clamp_finite_host(p.tolerance, 0.0f, 1.0f, 0.1f);
    n.amount = clamp_finite_host(p.amount, -10.0f, 10.0f, 1.0f);
    n.block = std::clamp(p.block_size, 1, 128);
    n.levels = std::clamp(p.levels, 2, 64);
    n.fr = animecomp::clamp01(std::isfinite(p.fill_r) ? p.fill_r : 0.0f);
    n.fg = animecomp::clamp01(std::isfinite(p.fill_g) ? p.fill_g : 0.0f);
    n.fb = animecomp::clamp01(std::isfinite(p.fill_b) ? p.fill_b : 0.0f);
    n.seed = int64_t(p.seed);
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

// Exact RandomMosaic cell partition (mirrors the core builder).
std::vector<std::array<int, 4>> build_random_cells(int w, int h, int block, int64_t seed) {
    std::vector<std::array<int, 4>> cells;
    int y = 0;
    int64_t row = 0;
    while (y < h) {
        const int rh = std::clamp(int(1.0f + hash01_host(seed, 501, row, 1) * float(block) * 1.5f), 1, std::max(1, h - y));
        int x = 0;
        int64_t col = 0;
        while (x < w) {
            const int cw = std::clamp(int(1.0f + hash01_host(seed, 502 + row, col, 2) * float(block) * 1.5f), 1, std::max(1, w - x));
            cells.push_back({x, y, std::min(w, x + cw), std::min(h, y + rh)});
            x += cw; ++col;
        }
        y += rh; ++row;
    }
    return cells;
}

// Try the native Resolve CUDA paths (modes 1-11; mode 0 falls to CPU).
// Returns false on any failure; the caller then stages via host memory.
bool try_cuda_render(const OFX::RenderArguments& args, OFX::Image* src, OFX::Image* dst,
                     int tw, int th, const NormParams& np) {
    namespace cu = animecomp::ofx::cuda;
    if (np.mode == 0) return false; // FloodFill: host staged CPU path
    if (!cu::is_available()) return false;
    void* ctx = nullptr;
    int dev = -1;
    if (!cu::get_current_ctx_and_dev(ctx, dev)) return false;
    static const char* kNames[K_COUNT] = {"flt_pixel_modes", "flt_mosaic_tile", "flt_random_tile"};
    cu::CompiledModule* mod = cu::get_or_compile(ctx, dev, kCudaKey, kCudaSource,
                                                 std::vector<const char*>(kNames, kNames + K_COUNT));
    if (!mod || !mod->ok) return false;
    void* stream = args.pCudaStream;
    cu::ScratchSlot* slot = cu::get_scratch_slot(ctx, stream, kCudaKey);
    if (!slot) return false;
    std::lock_guard<std::recursive_mutex> lock(slot->mutex);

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
    if (cols <= 0 || rows <= 0) return true;
    const int wr_x1 = x_lo + cols, wr_y1 = y_lo + rows;

    if (np.mode == 5) { // Mosaic: one block per tile, 128 threads
        int mode_i = np.mode, blk = np.block;
        unsigned gx = unsigned((tw + blk - 1) / blk), gy = unsigned((th + blk - 1) / blk);
        void* a[] = {(void*)&src_bytes, &src_rb, (void*)&dst_bytes, &dst_rb, &tw, &th, &blk,
                     &x_lo, &y_lo, (void*)&wr_x1, (void*)&wr_y1, &unpremul_src, &dst_premul};
        (void)mode_i;
        return cu::launch(mod->funcs[K_MOSAIC], gx, gy, 1, 128, 1, 1, stream, a);
    }
    if (np.mode == 6) { // RandomMosaic: host-built cells uploaded per frame
        std::vector<std::array<int, 4>> cells = build_random_cells(tw, th, np.block, np.seed);
        if (cells.empty()) return true;
        void* d_cells = cu::ensure_bytes(*slot, stream, 0, cells.size() * 16u);
        if (!d_cells) return false;
        if (!cu::memcpy_htod_sync(d_cells, cells.data(), cells.size() * 16u, stream)) return false;
        void* a[] = {(void*)&src_bytes, &src_rb, (void*)&dst_bytes, &dst_rb, &tw, &th, &d_cells,
                     &x_lo, &y_lo, (void*)&wr_x1, (void*)&wr_y1, &unpremul_src, &dst_premul};
        return cu::launch(mod->funcs[K_RANDOM], unsigned(cells.size()), 1, 1, 64, 1, 1, stream, a);
    }
    // Modes 1,2,3,4,7,8,9,10,11: single pixel kernel.
    {
        int mode_i = np.mode, levels = np.levels, six = np.seed_ix, siy = np.seed_iy;
        float amount = np.amount, tolerance = np.tolerance;
        float fr = np.fr, fg = np.fg, fb = np.fb;
        unsigned gx = unsigned((cols + 15) / 16), gy = unsigned((rows + 15) / 16);
        void* a[] = {(void*)&src_bytes, &src_rb, (void*)&dst_bytes, &dst_rb, &tw, &th,
                     &x_lo, &y_lo, &cols, &rows, &mode_i, &unpremul_src, &dst_premul,
                     &amount, &tolerance, &levels, &fr, &fg, &fb, &six, &siy};
        return cu::launch(mod->funcs[K_PIXEL], gx, gy, 1, 16, 16, 1, stream, a);
    }
}

// CPU fallback when the images live on the GPU (FloodFill or CUDA error):
// stage src to host, run the optimized CPU core, stage dst back. Never
// dereferences a device pointer on the CPU.
bool cpu_fallback_from_device(const OFX::RenderArguments& args, OFX::Image* src, OFX::Image* dst,
                              int tw, int th, const animecomp::UtilityFilterParams& params) {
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
    animecomp::render_utility_filter(fg, out, params);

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

class Effect : public OFX::ImageEffect {
public:
    explicit Effect(OfxImageEffectHandle handle) : OFX::ImageEffect(handle) {
        m_mode = fetchChoiceParam("filterMode");
        m_seedX = fetchDoubleParam("seedX"); m_seedY = fetchDoubleParam("seedY");
        m_tol = fetchDoubleParam("tolerance"); m_amount = fetchDoubleParam("amount");
        m_block = fetchIntParam("blockSize"); m_levels = fetchIntParam("levels");
        m_fill = fetchRGBParam("fillColor"); m_seed = fetchIntParam("seed");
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
        animecomp::UtilityFilterParams params;
        double v = 0; int iv = 0;
        if (m_mode) { m_mode->getValueAtTime(time, iv); params.filter_mode = iv; }
        if (m_seedX) { m_seedX->getValueAtTime(time, v); params.seed_x = float(v); }
        if (m_seedY) { m_seedY->getValueAtTime(time, v); params.seed_y = float(v); }
        if (m_tol) { m_tol->getValueAtTime(time, v); params.tolerance = float(v); }
        if (m_amount) { m_amount->getValueAtTime(time, v); params.amount = float(v); }
        if (m_block) { m_block->getValueAtTime(time, iv); params.block_size = iv; }
        if (m_levels) { m_levels->getValueAtTime(time, iv); params.levels = iv; }
        if (m_fill) { double r=1.0,g=0.0,b=0.0; m_fill->getValueAtTime(time, r, g, b); params.fill_r=float(r); params.fill_g=float(g); params.fill_b=float(b); }
        if (m_seed) { m_seed->getValueAtTime(time, iv); params.seed = iv; }

        const bool cuda_eligible =
            args.isEnabledCudaRender &&
            src->getPixelDepth() == OFX::eBitDepthFloat &&
            dst->getPixelDepth() == OFX::eBitDepthFloat &&
            src->getPixelComponentCount() == 4 &&
            dst->getPixelComponentCount() == 4 &&
            sw == tw && sh == th;
        if (cuda_eligible) {
            NormParams np = normalize_params(params, tw, th);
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
        animecomp::render_utility_filter(fg, out, params);
        write_image_ofx_fast(dst, out, tw, th);
        delete src; delete dst;
    }
private:
    OFX::ChoiceParam* m_mode = nullptr;
    OFX::DoubleParam* m_seedX = nullptr; OFX::DoubleParam* m_seedY = nullptr;
    OFX::DoubleParam* m_tol = nullptr; OFX::DoubleParam* m_amount = nullptr;
    OFX::IntParam* m_block = nullptr; OFX::IntParam* m_levels = nullptr;
    OFX::RGBParam* m_fill = nullptr; OFX::IntParam* m_seed = nullptr;
};


class Factory : public OFX::PluginFactoryHelper<Factory> {
public:
    Factory() : OFX::PluginFactoryHelper<Factory>(kPluginId, 1, 0) {}
    void describe(OFX::ImageEffectDescriptor& desc) override {
        desc.setLabel(kPluginLabel); desc.setPluginGrouping(kPluginGroup);
        desc.setPluginDescription("AC Filters: 12 utility filters incl. FloodFill/Emboss/Gradient/Hyperbolic/LogicGray/Mosaic/RandomMosaic/Mult/Posterization/Threshold/ColorSampler/ColorSpaceInvert.");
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
        auto defineDouble = [&](const char* n, const char* lbl, double def, double lo, double hi) {
            OFX::DoubleParamDescriptor* p = desc.defineDoubleParam(n); p->setLabel(lbl); p->setScriptName(n); p->setDefault(def); p->setRange(lo, hi); p->setDisplayRange(lo, hi); p->setDoubleType(OFX::eDoubleTypeScale); p->setEnabled(true);
        };
        auto defineInt = [&](const char* n, const char* lbl, int def, int lo, int hi) {
            OFX::IntParamDescriptor* p = desc.defineIntParam(n); p->setLabel(lbl); p->setScriptName(n); p->setDefault(def); p->setRange(lo, hi); p->setDisplayRange(lo, hi); p->setEnabled(true);
        };
        {
            OFX::ChoiceParamDescriptor* m = desc.defineChoiceParam("filterMode"); m->setLabel("Filter Mode"); m->setScriptName("filterMode");
            m->appendOption("FloodFill"); m->appendOption("Emboss"); m->appendOption("Gradient"); m->appendOption("Hyperbolic");
            m->appendOption("LogicGray"); m->appendOption("Mosaic"); m->appendOption("RandomMosaic"); m->appendOption("Mult");
            m->appendOption("Posterization"); m->appendOption("Threshold"); m->appendOption("ColorSampler"); m->appendOption("ColorSpaceInvert");
            m->setDefault(0); m->setEnabled(true);
        }
        defineDouble("seedX", "Seed X", 0.5, 0.0, 1.0);
        defineDouble("seedY", "Seed Y", 0.5, 0.0, 1.0);
        defineDouble("tolerance", "Tolerance", 0.1, 0.0, 1.0);
        defineDouble("amount", "Amount", 1.0, -10.0, 10.0);
        defineInt("blockSize", "Block Size", 8, 1, 128);
        defineInt("levels", "Levels", 6, 2, 64);
        {
            OFX::RGBParamDescriptor* fc = desc.defineRGBParam("fillColor"); fc->setLabel("Fill Color"); fc->setScriptName("fillColor"); fc->setDefault(1.0, 0.0, 0.0); fc->setRange(0.0, 0.0, 0.0, 1.0, 1.0, 1.0); fc->setEnabled(true);
        }
        defineInt("seed", "Seed", 1, 0, 99999);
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
