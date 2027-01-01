// AC ActionLines - OFX 1.4 plugin. See docs/contracts/p3-finish-motion.md.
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

const char* kPluginId = "com.46slv.ac.actionlines";
const char* kPluginLabel = "AC ActionLines";
const char* kPluginGroup = "AC";
const char* kCudaKey = "actionlines_v1";

// Single kernel mirroring render_action_lines: line/row parameters are
// recomputed inline per pixel from the exact hash (zero scratch, zero
// host upload); base pixel sanitized inline from the premul read.
const char* kCudaSource = R"CUDA(
extern "C" {

__device__ __forceinline__ float al_finite(float v) { return isfinite(v) ? v : 0.0f; }
__device__ __forceinline__ float al_clamp01(float v) {
    v = al_finite(v);
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}
__device__ __forceinline__ float al_max0fin(float v) { v = al_finite(v); return v > 0.0f ? v : 0.0f; }

// Bit-identical to core hash01 (uint32 casts of int64 keys, >>15 second mix).
__device__ __forceinline__ float al_hash01(long long a, long long b, long long c, long long d) {
    unsigned int h = (unsigned int)a * 2654435761u + 0x9e3779b9u;
    h ^= (unsigned int)b * 2246822519u; h = (h << 13) | (h >> 19); h *= 3266489917u;
    h ^= (unsigned int)c * 668265263u;  h = (h << 17) | (h >> 15); h *= 2246822519u;
    h ^= (unsigned int)d * 374761393u;
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
    return float(h >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float al_wrap_angle(float a) {
    const float kPi = 3.141592653589793f;
    while (a > kPi) a -= 2.0f * kPi;
    while (a < -kPi) a += 2.0f * kPi;
    return a;
}

__device__ __forceinline__ float4 al_read_raw(const char* bytes, int rb, int x, int y) {
    return *(reinterpret_cast<const float4*>(bytes + (long long)y * rb) + x);
}

// OFX premul read pixel (may carry negative RGB; sanitized by the core step).
__device__ __forceinline__ float4 al_read_premul(float4 s, int unpremul) {
    float pa = al_clamp01(s.w);
    if (pa <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (unpremul) {
        return make_float4(al_finite(s.x) * pa, al_finite(s.y) * pa, al_finite(s.z) * pa, pa);
    }
    return make_float4(al_finite(s.x), al_finite(s.y), al_finite(s.z), pa);
}

// Core sanitized premul pixel.
__device__ __forceinline__ float4 al_sanitize(float4 pm_read) {
    float a = al_clamp01(pm_read.w);
    if (a <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return make_float4(al_max0fin(pm_read.x), al_max0fin(pm_read.y), al_max0fin(pm_read.z), a);
}

// write_image_ofx float conversion (premul -> stored pixel).
__device__ __forceinline__ float4 al_write_convert(float4 p, int dst_premul) {
    float oa = al_clamp01(p.w);
    float orr, og, ob;
    if (dst_premul) {
        if (oa <= 0.0f) { orr = og = ob = 0.0f; }
        else {
            orr = fminf(al_finite(p.x), oa);
            og = fminf(al_finite(p.y), oa);
            ob = fminf(al_finite(p.z), oa);
        }
    } else {
        if (oa <= 1e-7f) { orr = og = ob = 0.0f; oa = 0.0f; }
        else {
            float inv = 1.0f / oa;
            orr = al_clamp01(al_finite(p.x) * inv);
            og = al_clamp01(al_finite(p.y) * inv);
            ob = al_clamp01(al_finite(p.z) * inv);
        }
    }
    return make_float4(orr, og, ob, oa);
}

__device__ __forceinline__ int al_sample_coord(int i, int src_n, int dst_n) {
    int s = (src_n == dst_n) ? i : int((long long)i * src_n / (dst_n > 0 ? dst_n : 1));
    return s < 0 ? 0 : (s >= src_n ? src_n - 1 : s);
}

__global__ void al_render_kernel(const char* __restrict__ src_bytes, int src_rb, int sw, int sh, int src_unpremul,
                                 char* __restrict__ dst_bytes, int dst_rb, int dst_premul,
                                 int tw, int th_img, int mode,
                                 float cx, float cy, float ca, float sa, float opacity,
                                 float lr, float lg, float lb, long long seed,
                                 int nlines, float sector, float rmax, float r0_base,
                                 float speed_spacing, long long row_min, long long row_max) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tw || y >= th_img) return;
    const float kPi = 3.141592653589793f;
    float dx = float(x) - cx, dy = float(y) - cy;
    float rx = dx * ca + dy * sa;
    float ry = -dx * sa + dy * ca;
    float mask = 0.0f;
    if (mode == 2) {
        long long row = (long long)floorf(ry / speed_spacing);
        if (row >= row_min && row <= row_max) {
            bool on = al_hash01(seed, 5001, row, 7) > 0.25f;
            if (on) {
                float row_off = (al_hash01(seed, 5002, row, 8) - 0.5f) * speed_spacing * 0.6f;
                float line_y = float(row) * speed_spacing + speed_spacing * 0.5f + row_off;
                float width = 1.0f + 1.2f * al_hash01(seed, 5003, row, 9);
                float seg_len = (0.35f + 0.55f * al_hash01(seed, 5004, row, 10)) * rmax * 2.0f;
                float seg_start = -rmax + al_hash01(seed, 5005, row, 11) * rmax * 0.8f;
                float inten = 0.55f + 0.45f * al_hash01(seed, 5006, row, 12);
                float perp = fabsf(ry - line_y);
                float along = rx - seg_start;
                if (perp < width && along > 0.0f && along < seg_len) {
                    float across = 1.0f - perp / width;
                    float taper = fminf(1.0f, fminf(along, seg_len - along) / 18.0f);
                    mask = al_clamp01(across * fmaxf(taper, 0.0f) * inten);
                }
            }
        }
    } else {
        float r = sqrtf(rx * rx + ry * ry);
        float theta = atan2f(ry, rx);
        float t01 = (theta + kPi) / (2.0f * kPi);
        long long k = (long long)floorf(t01 * float(nlines));
        if (k < 0) k = 0; if (k >= nlines) k = nlines - 1;
        float h_on, h_wid, h_len, h_off, h_int;
        float lp_angle;
        if (mode == 0) {
            h_on = al_hash01(seed, 6001, k, 1); h_wid = al_hash01(seed, 6002, k, 2);
            h_len = al_hash01(seed, 6003, k, 3); h_off = al_hash01(seed, 6004, k, 4); h_int = al_hash01(seed, 6005, k, 5);
            lp_angle = -kPi + (float(k) + 0.5f) * sector + (h_off - 0.5f) * sector * 0.7f;
        } else if (mode == 1) {
            h_on = (k % 2 == 0) ? 0.9f : 0.45f; h_wid = al_hash01(seed, 7002, k, 2);
            h_len = al_hash01(seed, 7003, k, 3); h_off = 0.5f; h_int = al_hash01(seed, 7005, k, 5);
            lp_angle = -kPi + (float(k) + 0.5f) * sector;
        } else {
            h_on = al_hash01(seed, 8001, k, 1); h_wid = al_hash01(seed, 8002, k, 2);
            h_len = al_hash01(seed, 8003, k, 3); h_off = al_hash01(seed, 8004, k, 4); h_int = al_hash01(seed, 8005, k, 5);
            lp_angle = -kPi + (float(k) + 0.5f) * sector + (h_off - 0.5f) * sector * 0.8f;
        }
        bool on = h_on > (mode == 1 ? 0.05f : 0.28f);
        float lp_width = (mode == 1 ? 0.9f : 1.3f) + 1.6f * h_wid;
        float lp_inten = (mode == 1) ? (0.7f + 0.3f * h_int) : (0.55f + 0.45f * h_int);
        float lp_rstart, lp_rend;
        if (mode == 3) {
            float seg = 18.0f + 55.0f * h_len;
            float avail = fmaxf(1.0f, rmax * 0.95f - r0_base);
            lp_rstart = r0_base + h_len * avail * 0.8f;
            lp_rend = fminf(rmax * 1.05f, lp_rstart + seg);
        } else {
            lp_rstart = r0_base * (0.85f + 0.3f * h_off);
            if (mode == 1) lp_rstart = fminf(lp_rstart, r0_base * 0.5f);
            lp_rend = rmax * (0.65f + 0.40f * h_len);
        }
        if (on) {
            float dtheta = fabsf(al_wrap_angle(theta - lp_angle));
            float cross = dtheta * fmaxf(r, 1.0f);
            if (r >= lp_rstart && r <= lp_rend && cross < lp_width * 2.0f) {
                float across = 1.0f - cross / (lp_width * 2.0f);
                float along_fade = fminf(1.0f, fminf(r - lp_rstart, lp_rend - r) / 8.0f);
                mask = al_clamp01(across * fmaxf(along_fade, 0.0f) * lp_inten);
            }
        }
    }

    int sx = al_sample_coord(x, sw, tw);
    int sy = al_sample_coord(y, sh, th_img);
    float4 base = al_sanitize(al_read_premul(al_read_raw(src_bytes, src_rb, sx, sy), src_unpremul));
    float la = al_clamp01(mask * opacity);
    float4 outp;
    if (la <= 0.0f) {
        outp = base;
    } else {
        float oa = al_clamp01(base.w * (1.0f - la) + la);
        outp = make_float4(al_max0fin(base.x * (1.0f - la) + lr * la),
                           al_max0fin(base.y * (1.0f - la) + lg * la),
                           al_max0fin(base.z * (1.0f - la) + lb * la), oa);
    }
    float4* dp = reinterpret_cast<float4*>(dst_bytes + (long long)y * dst_rb) + x;
    *dp = al_write_convert(outp, dst_premul);
}

} // extern "C"
)CUDA";

// Host-side normalization identical to render_action_lines.
struct NormParams {
    int mode = 0;
    float cx = 0.0f, cy = 0.0f, ca = 1.0f, sa = 0.0f;
    float opacity = 0.0f;
    float lr = 0.0f, lg = 0.0f, lb = 0.0f;
    long long seed = 0;
    int nlines = 0;
    float sector = 0.0f;
    float rmax = 1.0f, r0_base = 0.0f;
    float speed_spacing = 3.0f;
    long long row_min = 0, row_max = 0;
};

NormParams normalize_params(const animecomp::ActionLinesParams& p, int tw, int th_img) {
    auto finite_or = [](float v, float fb) { return std::isfinite(v) ? v : fb; };
    NormParams n;
    n.mode = std::clamp(p.line_mode, 0, 3);
    n.cx = animecomp::clamp01(std::isfinite(p.center_x) ? p.center_x : 0.5f) * float(std::max(0, tw - 1));
    n.cy = animecomp::clamp01(std::isfinite(p.center_y) ? p.center_y : 0.5f) * float(std::max(0, th_img - 1));
    const double kPiD = 3.14159265358979323846;
    float ang = finite_or(p.angle_deg, 0.0f) * float(kPiD) / 180.0f;
    n.ca = std::cos(ang); n.sa = std::sin(ang);
    float density = std::clamp(std::isfinite(p.density) ? p.density : 1.0f, 0.1f, 5.0f);
    float inner = animecomp::clamp01(std::isfinite(p.inner_radius) ? p.inner_radius : 0.25f);
    n.opacity = animecomp::clamp01(std::isfinite(p.opacity) ? p.opacity : 0.8f);
    n.lr = std::max(0.0f, finite_or(p.line_r, 0.0f));
    n.lg = std::max(0.0f, finite_or(p.line_g, 0.0f));
    n.lb = std::max(0.0f, finite_or(p.line_b, 0.0f));
    n.seed = int64_t(p.seed);
    float diag = std::sqrt(float(tw) * float(tw) + float(th_img) * float(th_img));
    n.rmax = std::max(1.0f, 0.5f * diag);
    n.r0_base = inner * n.rmax;
    n.speed_spacing = std::max(3.0f, 9.0f / density);
    if (n.mode == 2) {
        int64_t row_max = int64_t(std::floor(diag / n.speed_spacing)) + 2;
        n.row_min = -row_max;
        n.row_max = row_max;
    } else {
        int nlines_pre = (n.mode == 0) ? int(std::lround(64.0f * density))
                         : (n.mode == 1) ? int(std::lround(48.0f * density))
                                         : int(std::lround(56.0f * density));
        n.nlines = std::clamp(nlines_pre, 4, 400);
        n.sector = float(2.0 * kPiD) / float(n.nlines);
    }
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
    static const char* kNames[] = {"al_render_kernel"};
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

    float cx = np.cx, cy = np.cy, ca = np.ca, sa = np.sa, opacity = np.opacity;
    float lr = np.lr, lg = np.lg, lb = np.lb;
    long long seed = np.seed;
    int mode_i = np.mode, nlines = np.nlines;
    float sector = np.sector, rmax = np.rmax, r0_base = np.r0_base;
    float speed_spacing = np.speed_spacing;
    long long row_min = np.row_min, row_max = np.row_max;
    unsigned gx = unsigned((tw + 15) / 16), gy = unsigned((th_img + 15) / 16);
    void* a[] = {(void*)&src_bytes, &src_rb, &sw, &sh, &src_unpremul,
                 (void*)&dst_bytes, &dst_rb, &dst_premul, &tw, &th_img, &mode_i,
                 &cx, &cy, &ca, &sa, &opacity, &lr, &lg, &lb, &seed,
                 &nlines, &sector, &rmax, &r0_base, &speed_spacing, &row_min, &row_max};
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
                              int tw, int th_img, const animecomp::ActionLinesParams& params) {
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
    animecomp::render_action_lines(fg, out, params);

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
        m_mode = fetchChoiceParam("lineMode");
        m_cx = fetchDoubleParam("centerX"); m_cy = fetchDoubleParam("centerY"); m_ang = fetchDoubleParam("angleDeg");
        m_density = fetchDoubleParam("density"); m_inner = fetchDoubleParam("innerRadius");
        m_color = fetchRGBParam("lineColor"); m_opacity = fetchDoubleParam("opacity"); m_seed = fetchIntParam("seed");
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
        animecomp::ActionLinesParams params;
        double v = 0; int iv = 0; double cr=0,cg=0,cb=0;
        if (m_mode) { m_mode->getValueAtTime(time, iv); params.line_mode = iv; }
        if (m_cx) { m_cx->getValueAtTime(time, v); params.center_x = float(v); }
        if (m_cy) { m_cy->getValueAtTime(time, v); params.center_y = float(v); }
        if (m_ang) { m_ang->getValueAtTime(time, v); params.angle_deg = float(v); }
        if (m_density) { m_density->getValueAtTime(time, v); params.density = float(v); }
        if (m_inner) { m_inner->getValueAtTime(time, v); params.inner_radius = float(v); }
        if (m_color) { m_color->getValueAtTime(time, cr, cg, cb); params.line_r=float(cr); params.line_g=float(cg); params.line_b=float(cb); }
        if (m_opacity) { m_opacity->getValueAtTime(time, v); params.opacity = float(v); }
        if (m_seed) { m_seed->getValueAtTime(time, iv); params.seed = iv; }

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
        animecomp::render_action_lines(fg, out, params);
        write_image_ofx_fast(dst, out, tw, th_img);
        delete src; delete dst;
    }
private:
    OFX::ChoiceParam* m_mode = nullptr;
    OFX::DoubleParam* m_cx = nullptr; OFX::DoubleParam* m_cy = nullptr; OFX::DoubleParam* m_ang = nullptr;
    OFX::DoubleParam* m_density = nullptr; OFX::DoubleParam* m_inner = nullptr;
    OFX::RGBParam* m_color = nullptr; OFX::DoubleParam* m_opacity = nullptr; OFX::IntParam* m_seed = nullptr;
};


class Factory : public OFX::PluginFactoryHelper<Factory> {
public:
    Factory() : OFX::PluginFactoryHelper<Factory>(kPluginId, 1, 0) {}
    void describe(OFX::ImageEffectDescriptor& desc) override {
        desc.setLabel(kPluginLabel); desc.setPluginGrouping(kPluginGroup);
        desc.setPluginDescription("AC ActionLines: Burst/Radial/Speed/Touch lines composited over fg (deterministic seed).");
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
            OFX::ChoiceParamDescriptor* m = desc.defineChoiceParam("lineMode"); m->setLabel("Line Mode"); m->setScriptName("lineMode");
            m->appendOption("BurstLines"); m->appendOption("RadialLines"); m->appendOption("SpeedLines"); m->appendOption("TouchLines");
            m->setDefault(0); m->setEnabled(true);
        }
        defineDouble("centerX", "Center X", 0.5, 0.0, 1.0);
        defineDouble("centerY", "Center Y", 0.5, 0.0, 1.0);
        defineDouble("angleDeg", "Angle (deg)", 0.0, -360.0, 360.0);
        defineDouble("density", "Density", 1.0, 0.1, 5.0);
        defineDouble("innerRadius", "Inner Radius", 0.25, 0.0, 1.0);
        {
            OFX::RGBParamDescriptor* c = desc.defineRGBParam("lineColor"); c->setLabel("Line Color"); c->setScriptName("lineColor"); c->setDefault(1.0, 1.0, 1.0); c->setEnabled(true);
        }
        defineDouble("opacity", "Opacity", 0.8, 0.0, 1.0);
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
