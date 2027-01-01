// AC ColorKey & AC Smoother CUDA backend (dynamic nvcuda.dll + NVRTC, zero
// build-time CUDA Toolkit dependency). Resolve owns the CUDA context/stream;
// this file only borrows the caller's current context and stream. All caches
// are heap-allocated singletons that are intentionally never destroyed, so no
// static destructor can run CUDA teardown while the host is exiting.
// Kernels mirror src/ac_colorkey_core.cpp / src/ac_smoother_core.cpp exactly.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include "ac_cuda.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace ac {
namespace {

typedef int CUresult;
typedef int CUdevice;
typedef void* CUcontext;
typedef void* CUmodule;
typedef void* CUfunction;
typedef void* CUstream;
typedef unsigned long long CUdeviceptr;
static const CUresult CUDA_SUCCESS = 0;
static const int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75;
static const int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76;

typedef CUresult(__stdcall* PFN_cuCtxGetCurrent)(CUcontext*);
typedef CUresult(__stdcall* PFN_cuCtxGetDevice)(CUdevice*);
typedef CUresult(__stdcall* PFN_cuDeviceGetAttribute)(int*, int, CUdevice);
typedef CUresult(__stdcall* PFN_cuModuleLoadDataEx)(CUmodule*, const void*, unsigned int, int*, void**);
typedef CUresult(__stdcall* PFN_cuModuleGetFunction)(CUfunction*, CUmodule, const char*);
typedef CUresult(__stdcall* PFN_cuMemAlloc_v2)(CUdeviceptr*, size_t);
typedef CUresult(__stdcall* PFN_cuMemFree_v2)(CUdeviceptr);
typedef CUresult(__stdcall* PFN_cuMemcpyHtoDAsync_v2)(CUdeviceptr, const void*, size_t, CUstream);
typedef CUresult(__stdcall* PFN_cuMemcpyDtoHAsync_v2)(void*, CUdeviceptr, size_t, CUstream);
typedef CUresult(__stdcall* PFN_cuStreamSynchronize)(CUstream);
typedef CUresult(__stdcall* PFN_cuMemcpyHtoD_v2)(CUdeviceptr, const void*, size_t);
typedef CUresult(__stdcall* PFN_cuLaunchKernel)(
    CUfunction, unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, CUstream, void**, void**);

typedef int nvrtcResult;
typedef void* nvrtcProgram;
static const nvrtcResult NVRTC_SUCCESS = 0;
typedef nvrtcResult(__cdecl* PFN_nvrtcCreateProgram)(nvrtcProgram*, const char*, const char*, int, const char* const*, const char* const*);
typedef nvrtcResult(__cdecl* PFN_nvrtcCompileProgram)(nvrtcProgram, int, const char* const*);
typedef nvrtcResult(__cdecl* PFN_nvrtcGetPTXSize)(nvrtcProgram, size_t*);
typedef nvrtcResult(__cdecl* PFN_nvrtcGetPTX)(nvrtcProgram, char*);
typedef nvrtcResult(__cdecl* PFN_nvrtcGetProgramLogSize)(nvrtcProgram, size_t*);
typedef nvrtcResult(__cdecl* PFN_nvrtcGetProgramLog)(nvrtcProgram, char*);
typedef nvrtcResult(__cdecl* PFN_nvrtcDestroyProgram)(nvrtcProgram*);

struct Loader {
    HMODULE cuda_dll = nullptr;
    HMODULE nvrtc_dll = nullptr;
    PFN_cuCtxGetCurrent cuCtxGetCurrent = nullptr;
    PFN_cuCtxGetDevice cuCtxGetDevice = nullptr;
    PFN_cuDeviceGetAttribute cuDeviceGetAttribute = nullptr;
    PFN_cuModuleLoadDataEx cuModuleLoadDataEx = nullptr;
    PFN_cuModuleGetFunction cuModuleGetFunction = nullptr;
    PFN_cuMemAlloc_v2 cuMemAlloc_v2 = nullptr;
    PFN_cuMemFree_v2 cuMemFree_v2 = nullptr;
    PFN_cuMemcpyHtoD_v2 cuMemcpyHtoD_v2 = nullptr;
    PFN_cuMemcpyHtoDAsync_v2 cuMemcpyHtoDAsync_v2 = nullptr;
    PFN_cuMemcpyDtoHAsync_v2 cuMemcpyDtoHAsync_v2 = nullptr;
    PFN_cuStreamSynchronize cuStreamSynchronize = nullptr;
    PFN_cuLaunchKernel cuLaunchKernel = nullptr;
    PFN_nvrtcCreateProgram nvrtcCreateProgram = nullptr;
    PFN_nvrtcCompileProgram nvrtcCompileProgram = nullptr;
    PFN_nvrtcGetPTXSize nvrtcGetPTXSize = nullptr;
    PFN_nvrtcGetPTX nvrtcGetPTX = nullptr;
    PFN_nvrtcGetProgramLogSize nvrtcGetProgramLogSize = nullptr;
    PFN_nvrtcGetProgramLog nvrtcGetProgramLog = nullptr;
    PFN_nvrtcDestroyProgram nvrtcDestroyProgram = nullptr;
    bool ok = false;
};

HMODULE load_nvrtc_dll() {
    static const char* kNames[] = {"nvrtc64_120_0.dll", "nvrtc64_130_0.dll", "nvrtc64_112_0.dll"};
    for (const char* n : kNames) {
        if (HMODULE h = GetModuleHandleA(n)) return h;
    }
    char exe[MAX_PATH] = {};
    DWORD len = GetModuleFileNameA(nullptr, exe, MAX_PATH);
    if (len > 0 && len < MAX_PATH) {
        std::string path(exe, len);
        size_t slash = path.find_last_of("\\/");
        if (slash != std::string::npos) {
            std::string dir = path.substr(0, slash + 1);
            for (const char* n : kNames) {
                if (HMODULE h = LoadLibraryA((dir + n).c_str())) return h;
            }
        }
    }
    for (int i = 0; i < 2; ++i) {
        if (HMODULE h = LoadLibraryA(kNames[i])) return h;
    }
    if (HMODULE h = LoadLibraryA("C:\\Program Files\\Blackmagic Design\\DaVinci Resolve\\nvrtc64_120_0.dll")) return h;
    return nullptr;
}

Loader* loader() {
    static Loader* inst = new Loader(); // leaked intentionally (exit-safe)
    static std::once_flag once;
    std::call_once(once, [&]() {
        Loader* L = inst;
        L->cuda_dll = LoadLibraryA("nvcuda.dll");
        if (!L->cuda_dll) return;
        L->nvrtc_dll = load_nvrtc_dll();
        if (!L->nvrtc_dll) return;
        {
            char nvpath[MAX_PATH] = {};
            DWORD n = GetModuleFileNameA(L->nvrtc_dll, nvpath, MAX_PATH);
            if (n > 0 && n < MAX_PATH) {
                std::string full(nvpath, n);
                size_t slash = full.find_last_of("\\/");
                if (slash != std::string::npos) {
                    const std::string dir = full.substr(0, slash + 1);
                    static const char* kBuiltins[] = {
                        "nvrtc-builtins64_128.dll", "nvrtc-builtins64_122.dll",
                        "nvrtc-builtins64_120.dll", "nvrtc-builtins64_112.dll",
                        "nvrtc-builtins64_80.dll"};
                    for (const char* b : kBuiltins) LoadLibraryA((dir + b).c_str());
                }
            }
        }
        HMODULE c = L->cuda_dll;
        HMODULE nn = L->nvrtc_dll;
        L->cuCtxGetCurrent = (PFN_cuCtxGetCurrent)GetProcAddress(c, "cuCtxGetCurrent");
        L->cuCtxGetDevice = (PFN_cuCtxGetDevice)GetProcAddress(c, "cuCtxGetDevice");
        L->cuDeviceGetAttribute = (PFN_cuDeviceGetAttribute)GetProcAddress(c, "cuDeviceGetAttribute");
        L->cuModuleLoadDataEx = (PFN_cuModuleLoadDataEx)GetProcAddress(c, "cuModuleLoadDataEx");
        L->cuModuleGetFunction = (PFN_cuModuleGetFunction)GetProcAddress(c, "cuModuleGetFunction");
        L->cuMemAlloc_v2 = (PFN_cuMemAlloc_v2)GetProcAddress(c, "cuMemAlloc_v2");
        L->cuMemFree_v2 = (PFN_cuMemFree_v2)GetProcAddress(c, "cuMemFree_v2");
        L->cuMemcpyHtoD_v2 = (PFN_cuMemcpyHtoD_v2)GetProcAddress(c, "cuMemcpyHtoD_v2");
        L->cuMemcpyHtoDAsync_v2 = (PFN_cuMemcpyHtoDAsync_v2)GetProcAddress(c, "cuMemcpyHtoDAsync_v2");
        L->cuMemcpyDtoHAsync_v2 = (PFN_cuMemcpyDtoHAsync_v2)GetProcAddress(c, "cuMemcpyDtoHAsync_v2");
        L->cuStreamSynchronize = (PFN_cuStreamSynchronize)GetProcAddress(c, "cuStreamSynchronize");
        L->cuLaunchKernel = (PFN_cuLaunchKernel)GetProcAddress(c, "cuLaunchKernel");
        L->nvrtcCreateProgram = (PFN_nvrtcCreateProgram)GetProcAddress(nn, "nvrtcCreateProgram");
        L->nvrtcCompileProgram = (PFN_nvrtcCompileProgram)GetProcAddress(nn, "nvrtcCompileProgram");
        L->nvrtcGetPTXSize = (PFN_nvrtcGetPTXSize)GetProcAddress(nn, "nvrtcGetPTXSize");
        L->nvrtcGetPTX = (PFN_nvrtcGetPTX)GetProcAddress(nn, "nvrtcGetPTX");
        L->nvrtcGetProgramLogSize = (PFN_nvrtcGetProgramLogSize)GetProcAddress(nn, "nvrtcGetProgramLogSize");
        L->nvrtcGetProgramLog = (PFN_nvrtcGetProgramLog)GetProcAddress(nn, "nvrtcGetProgramLog");
        L->nvrtcDestroyProgram = (PFN_nvrtcDestroyProgram)GetProcAddress(nn, "nvrtcDestroyProgram");
        L->ok = L->cuCtxGetCurrent && L->cuCtxGetDevice && L->cuDeviceGetAttribute &&
                L->cuModuleLoadDataEx && L->cuModuleGetFunction && L->cuMemAlloc_v2 &&
                L->cuMemFree_v2 && L->cuMemcpyHtoD_v2 && L->cuMemcpyHtoDAsync_v2 &&
                L->cuMemcpyDtoHAsync_v2 && L->cuStreamSynchronize &&
                L->cuLaunchKernel && L->nvrtcCreateProgram && L->nvrtcCompileProgram &&
                L->nvrtcGetPTXSize && L->nvrtcGetPTX && L->nvrtcGetProgramLogSize &&
                L->nvrtcGetProgramLog && L->nvrtcDestroyProgram;
    });
    return inst;
}

// Host mirrors of the device spec structs (identical field order/types).
struct CKSpecHost {
    float kr[8], kg[8], kb[8];
    float kL[8], ka[8], kbv[8];
    int en[8];
    int match_mode;
    float tol;
    float soft;
    int selection;
    int ignore_transp;
    int include_alpha;
    int expand;
    float edge_soften;
    int invert;
    int output;
    int mask_ch;
    int invert_mask;
};

struct SMSpecHost {
    int mode;
    float strength;
    float thr;
    int search;
    float soften_radius;
    int iterations;
    float cp;
    float atten;
    int alpha_aware;
    int mask_ch;
    int invert_mask;
    float fl;
    int protect_dark;
    float line_thr;
};

static const char* kCudaSourceA = R"CUDA(
extern "C" {

__device__ __forceinline__ float d_finite_or(float v) {
    const float inf = __int_as_float(0x7f800000);
    return (v != v || v == inf || v == -inf) ? 0.0f : v;
}
__device__ __forceinline__ float d_clamp01(float v) {
    const float inf = __int_as_float(0x7f800000);
    if (v != v || v == inf || v == -inf || v <= 0.0f) return 0.0f;
    return (v >= 1.0f) ? 1.0f : v;
}
__device__ __forceinline__ float d_san(float v) { return d_clamp01(d_finite_or(v)); }
__device__ __forceinline__ float d_fmax3(float a, float b, float c) {
    float m = a > b ? a : b;
    return m > c ? m : c;
}
__device__ __forceinline__ float d_srgb_lin(float c) {
    c = d_clamp01(c);
    return (c <= 0.04045f) ? (c / 12.92f) : powf((c + 0.055f) / 1.055f, 2.4f);
}
__device__ __forceinline__ void d_oklab(float r, float g, float b, float& L, float& oa, float& ob) {
    const float lr = d_srgb_lin(r);
    const float lg = d_srgb_lin(g);
    const float lb = d_srgb_lin(b);
    const float l = 0.4122214708f * lr + 0.5363325363f * lg + 0.0514459929f * lb;
    const float m = 0.2119034982f * lr + 0.6806995451f * lg + 0.1073969566f * lb;
    const float s = 0.0883024619f * lr + 0.2817188376f * lg + 0.6299787005f * lb;
    const float l_ = cbrtf(l > 0.0f ? l : 0.0f);
    const float m_ = cbrtf(m > 0.0f ? m : 0.0f);
    const float s_ = cbrtf(s > 0.0f ? s : 0.0f);
    L  = 0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_;
    oa = 1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_;
    ob = 0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_;
}

// Read + sanitize one premul pixel from device float RGBA (row pitch in bytes).
__device__ __forceinline__ void d_read_san(
    const float* __restrict__ src, int row_bytes, int sx, int sy, int unpremul,
    float& r, float& g, float& b, float& a) {
    const float* p = reinterpret_cast<const float*>(
        reinterpret_cast<const char*>(src) + (long long)sy * (long long)row_bytes) + (size_t)sx * 4;
    float vr = p[0], vg = p[1], vb = p[2], va = p[3];
    if (unpremul) { vr *= va; vg *= va; vb *= va; }
    a = d_san(va);
    r = d_san(vr); g = d_san(vg); b = d_san(vb);
    if (a <= 0.0f) { r = 0.0f; g = 0.0f; b = 0.0f; }
}

// Device mask sampling mirroring CPU sample_mask_view + aligned-buffer semantics:
// disconnected -> 1.0 (no invert); OOB -> raw 0 (then invert applied).
__device__ __forceinline__ float d_sample_mask(
    const float* __restrict__ mptr, int m_row_bytes, int m_x1, int m_y1, int m_w, int m_h,
    int m_comps, int m_unpremul, int gx, int gy, int ch, int invert) {
    if (!mptr || (m_comps != 1 && m_comps != 4)) return 1.0f;
    const int mx = gx - m_x1;
    const int my = gy - m_y1;
    float v = 0.0f;
    if (mx >= 0 && mx < m_w && my >= 0 && my < m_h) {
        const float* row = reinterpret_cast<const float*>(
            reinterpret_cast<const char*>(mptr) + (long long)my * (long long)m_row_bytes);
        if (m_comps == 1) {
            v = d_clamp01(row[mx]);
        } else {
            const float* p = row + (size_t)mx * 4;
            float r = p[0], g = p[1], b = p[2];
            const float a = p[3];
            if (m_unpremul) { r *= a; g *= a; b *= a; }
            if (ch == 0) v = d_clamp01(a);
            else if (ch == 1) v = d_clamp01(0.2126f * d_finite_or(r) + 0.7152f * d_finite_or(g) + 0.0722f * d_finite_or(b));
            else v = d_clamp01(r);
        }
    }
    return invert ? (1.0f - v) : v;
}

struct CKSpec {
    float kr[8], kg[8], kb[8];
    float kL[8], ka[8], kbv[8];
    int en[8];
    int match_mode;
    float tol;
    float soft;
    int selection;
    int ignore_transp;
    int include_alpha;
    int expand;
    float edge_soften;
    int invert;
    int output;
    int mask_ch;
    int invert_mask;
};

struct SMSpec {
    int mode;
    float strength;
    float thr;
    int search;
    float soften_radius;
    int iterations;
    float cp;
    float atten;
    int alpha_aware;
    int mask_ch;
    int invert_mask;
    float fl;
    int protect_dark;
    float line_thr;
};

__device__ __forceinline__ float d_score_from_dist(float d, float tol, float soft) {
    if (d <= tol) return 1.0f;
    if (soft <= 1e-6f) return 0.0f;
    if (d >= tol + soft) return 0.0f;
    return 1.0f - (d - tol) / soft;
}

__global__ void ck_score(
    const float* __restrict__ src, int src_row_bytes, int unpremul,
    int W, int H, float* __restrict__ best_score, short* __restrict__ best_slot,
    const CKSpec* __restrict__ spec) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const size_t idx = (size_t)y * (size_t)W + (size_t)x;
    float r, g, b, a;
    d_read_san(src, src_row_bytes, x, y, unpremul, r, g, b, a);
    float bs = 0.0f;
    short bslot = -1;
    const float eps = 1.5f / 255.0f;
    if (!(spec->ignore_transp && a <= eps)) {
        float sr, sg, sb;
        if (a > eps) { sr = d_clamp01(r / a); sg = d_clamp01(g / a); sb = d_clamp01(b / a); }
        else { sr = r; sg = g; sb = b; }
        float pL = 0.0f, poa = 0.0f, pob = 0.0f;
        if (spec->match_mode == 2) d_oklab(sr, sg, sb, pL, poa, pob);
        float best_d = 0.0f;
        bool have = false;
        for (int k = 0; k < 8; ++k) {
            if (!spec->en[k]) continue;
            float d;
            if (spec->match_mode == 0) {
                d = d_fmax3(fabsf(sr - spec->kr[k]), fabsf(sg - spec->kg[k]), fabsf(sb - spec->kb[k]));
            } else if (spec->match_mode == 1) {
                const float dr = sr - spec->kr[k], dg = sg - spec->kg[k], db = sb - spec->kb[k];
                d = sqrtf(dr * dr + dg * dg + db * db) * 0.5773502691896258f;
            } else {
                const float dL = pL - spec->kL[k], da = poa - spec->ka[k], db = pob - spec->kbv[k];
                d = sqrtf(dL * dL + da * da + db * db);
            }
            const float s = d_score_from_dist(d, spec->tol, spec->soft);
            if (s > 0.0f && (!have || d < best_d)) { have = true; best_d = d; bslot = (short)k; bs = s; }
        }
    }
    best_score[idx] = bs;
    best_slot[idx] = bslot;
}

__global__ void ck_select(
    const float* __restrict__ best_score, const short* __restrict__ best_slot,
    int W, int H, int selection, float* __restrict__ matte) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const size_t idx = (size_t)y * (size_t)W + (size_t)x;
    float m0;
    if (selection == 0) {
        m0 = best_score[idx];
    } else if (best_slot[idx] < 0) {
        m0 = 0.0f;
    } else if (selection == 1) {
        float nb = 0.0f;
        for (int dy = -1; dy <= 1; ++dy) {
            const int ny = y + dy;
            if (ny < 0 || ny >= H) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                const int nx = x + dx;
                if (nx < 0 || nx >= W) continue;
                const size_t nidx = (size_t)ny * (size_t)W + (size_t)nx;
                if (best_slot[nidx] >= 0 && best_slot[nidx] != best_slot[idx])
                    nb = fmaxf(nb, best_score[nidx]);
            }
        }
        m0 = fminf(best_score[idx], nb);
    } else {
        float nb = 0.0f;
        for (int dy = -1; dy <= 1; ++dy) {
            const int ny = y + dy;
            if (ny < 0 || ny >= H) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                const int nx = x + dx;
                if (nx < 0 || nx >= W) continue;
                const size_t nidx = (size_t)ny * (size_t)W + (size_t)nx;
                nb = fmaxf(nb, 1.0f - best_score[nidx]);
            }
        }
        m0 = fminf(best_score[idx], nb);
    }
    matte[idx] = m0;
}

__global__ void ck_morph_h(
    const float* __restrict__ in, float* __restrict__ out,
    int W, int H, int R, int is_max) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const float* row = in + (size_t)y * (size_t)W;
    float acc = row[x];
    for (int k = -R; k <= R; ++k) {
        if (k == 0) continue;
        int xx = x + k;
        xx = xx < 0 ? 0 : (xx >= W ? W - 1 : xx);
        acc = is_max ? fmaxf(acc, row[xx]) : fminf(acc, row[xx]);
    }
    out[(size_t)y * (size_t)W + (size_t)x] = acc;
}

__global__ void ck_morph_v(
    const float* __restrict__ in, float* __restrict__ out,
    int W, int H, int R, int is_max) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    float acc = in[(size_t)y * (size_t)W + (size_t)x];
    for (int k = -R; k <= R; ++k) {
        if (k == 0) continue;
        int yy = y + k;
        yy = yy < 0 ? 0 : (yy >= H ? H - 1 : yy);
        const float v = in[(size_t)yy * (size_t)W + (size_t)x];
        acc = is_max ? fmaxf(acc, v) : fminf(acc, v);
    }
    out[(size_t)y * (size_t)W + (size_t)x] = acc;
}

__global__ void ck_gauss_h(
    const float* __restrict__ in, float* __restrict__ out,
    const float* __restrict__ kern, int W, int H, int R) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const float* row = in + (size_t)y * (size_t)W;
    float acc = 0.0f;
    for (int k = -R; k <= R; ++k) {
        int xx = x + k;
        xx = xx < 0 ? 0 : (xx >= W ? W - 1 : xx);
        acc += kern[k + R] * row[xx];
    }
    out[(size_t)y * (size_t)W + (size_t)x] = acc;
}

__global__ void ck_gauss_v(
    const float* __restrict__ in, float* __restrict__ out,
    const float* __restrict__ kern, int W, int H, int R) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    float acc = 0.0f;
    for (int k = -R; k <= R; ++k) {
        int yy = y + k;
        yy = yy < 0 ? 0 : (yy >= H ? H - 1 : yy);
        acc += kern[k + R] * in[(size_t)yy * (size_t)W + (size_t)x];
    }
    out[(size_t)y * (size_t)W + (size_t)x] = acc;
}

__global__ void ck_compose(
    const float* __restrict__ src, int src_row_bytes, int src_x1, int src_y1, int unpremul,
    const float* __restrict__ matte,
    int W, int H,
    float* __restrict__ dst, int dst_row_bytes, int dst_x1, int dst_y1,
    int x_lo, int y_lo, int cols, int rows,
    const CKSpec* __restrict__ spec,
    const float* __restrict__ mptr, int m_row_bytes, int m_x1, int m_y1, int m_w, int m_h,
    int m_comps, int m_unpremul) {
    const int gx = x_lo + blockIdx.x * blockDim.x + threadIdx.x;
    const int gy = y_lo + blockIdx.y * blockDim.y + threadIdx.y;
    if (gx >= x_lo + cols || gy >= y_lo + rows) return;
    const int sx = gx - src_x1;
    const int sy = gy - src_y1;
    if (sx < 0 || sx >= W || sy < 0 || sy >= H) return;
    const size_t idx = (size_t)sy * (size_t)W + (size_t)sx;
    float r, g, b, a;
    d_read_san(src, src_row_bytes, sx, sy, unpremul, r, g, b, a);
    float m = matte[idx];
    const float eps = 1.5f / 255.0f;
    if (spec->invert) {
        if (spec->ignore_transp && !spec->include_alpha && a <= eps) m = 0.0f;
        else m = 1.0f - m;
    }
    const float gm = d_sample_mask(mptr, m_row_bytes, m_x1, m_y1, m_w, m_h, m_comps, m_unpremul,
                                   gx, gy, spec->mask_ch, spec->invert_mask);
    m = d_clamp01(m * gm);
    float* dp = reinterpret_cast<float*>(
        reinterpret_cast<char*>(dst) + (long long)(gy - dst_y1) * (long long)dst_row_bytes)
        + (size_t)(gx - dst_x1) * 4;
    if (spec->output == 1) {
        dp[0] = dp[1] = dp[2] = dp[3] = m;
    } else if (spec->output == 2) {
        const float t = 0.55f * m;
        const float it = 1.0f - t;
        dp[0] = r * it + 1.0f * t;
        dp[1] = g * it + 0.1f * t;
        dp[2] = b * it + 0.4f * t;
        dp[3] = fmaxf(a, t);
    } else {
        if (spec->invert && spec->include_alpha && a <= eps) {
            dp[0] = dp[1] = dp[2] = 0.0f;
            dp[3] = m;
        } else {
            dp[0] = r * m; dp[1] = g * m; dp[2] = b * m; dp[3] = a * m;
        }
    }
}

)CUDA";
static const char* kCudaSourceB = R"CUDA(
// ---------------- Smoother ----------------

__device__ __forceinline__ bool d_edge_ge(const float* a, const float* b, int alpha_aware, float thr) {
    const float eps = 1.5f / 255.0f;
    if (a[0] == b[0] && a[1] == b[1] && a[2] == b[2] && a[3] == b[3]) return false;
    if (!alpha_aware && (a[3] <= eps || b[3] <= eps)) return false;
    const float pm_d = d_fmax3(fabsf(a[0] - b[0]), fabsf(a[1] - b[1]), fabsf(a[2] - b[2]));
    if (pm_d >= thr) return true;
    if (alpha_aware && fabsf(a[3] - b[3]) >= thr) return true;
    const float ma = fminf(a[3], b[3]);
    if (ma <= eps) return false;
    const float need = thr / ma;
    if (fabsf(a[0] / a[3] - b[0] / b[3]) >= need) return true;
    if (fabsf(a[1] / a[3] - b[1] / b[3]) >= need) return true;
    if (fabsf(a[2] / a[3] - b[2] / b[3]) >= need) return true;
    return false;
}

__global__ void sm_init(
    const float* __restrict__ src, int src_row_bytes, int src_x1, int src_y1, int unpremul,
    int W, int H, float* __restrict__ bufA, float* __restrict__ M,
    const SMSpec* __restrict__ spec,
    const float* __restrict__ mptr, int m_row_bytes, int m_x1, int m_y1, int m_w, int m_h,
    int m_comps, int m_unpremul) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const size_t idx = (size_t)y * (size_t)W + (size_t)x;
    float r, g, b, a;
    d_read_san(src, src_row_bytes, x, y, unpremul, r, g, b, a);
    float* q = bufA + idx * 4;
    q[0] = r; q[1] = g; q[2] = b; q[3] = a;
    float rm = d_sample_mask(mptr, m_row_bytes, m_x1, m_y1, m_w, m_h, m_comps, m_unpremul,
                             src_x1 + x, src_y1 + y, spec->mask_ch, spec->invert_mask);
    const float eps = 1.5f / 255.0f;
    if (spec->protect_dark && a > eps) {
        const float sr = d_clamp01(r / a), sg = d_clamp01(g / a), sb = d_clamp01(b / a);
        const float lum = 0.2126f * sr + 0.7152f * sg + 0.0722f * sb;
        if (lum <= spec->line_thr) rm = 0.0f;
    }
    M[idx] = (rm <= spec->fl) ? 0.0f : (rm - spec->fl) / (1.0f - spec->fl);
}

__global__ void sm_edges(
    const float* __restrict__ P, const float* __restrict__ M,
    int W, int H, float thr, int alpha_aware, unsigned char* __restrict__ edges) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const size_t idx = (size_t)y * (size_t)W + (size_t)x;
    unsigned char e = 0;
    if (M[idx] > 0.0f) {
        const float* pp = P + idx * 4;
        if (y > 0 && M[idx - (size_t)W] > 0.0f && d_edge_ge(pp, P + (idx - (size_t)W) * 4, alpha_aware, thr)) e |= 1;
        if (x > 0 && M[idx - 1] > 0.0f && d_edge_ge(pp, P + (idx - 1) * 4, alpha_aware, thr)) e |= 2;
    }
    edges[idx] = e;
}

__device__ __forceinline__ float d_height_at(int kind, float h0, float h1, float L, float t) {
    if (kind == 1) {
        const float half = 0.5f * L;
        if (half <= 0.0f) return 0.0f;
        if (t <= half) return h0 * (1.0f - t / half);
        return h1 * ((t - half) / half);
    }
    if (L <= 0.0f) return h0;
    return h0 + (h1 - h0) * (t / L);
}

__device__ __forceinline__ void d_integrate(int kind, float h0, float h1, float L, float a, float b,
                                            float& area_pos, float& area_neg) {
    area_pos = 0.0f; area_neg = 0.0f;
    if (b <= a) return;
    float pts[8];
    int npts = 0;
    if (a >= a && a <= b) pts[npts++] = a;
    if (b >= a && b <= b) pts[npts++] = b;
    if (kind == 1) {
        const float tc = 0.5f * L;
        if (tc >= a && tc <= b) pts[npts++] = tc;
    } else {
        if (h0 != h1) {
            const float tz = L * h0 / (h0 - h1);
            if (tz >= a && tz <= b) pts[npts++] = tz;
        }
    }
    for (int i = 1; i < npts; ++i) {
        float v = pts[i]; int j = i - 1;
        while (j >= 0 && pts[j] > v) { pts[j + 1] = pts[j]; --j; }
        pts[j + 1] = v;
    }
    for (int i = 0; i + 1 < npts; ++i) {
        const float t0 = pts[i], t1 = pts[i + 1];
        const float dt = t1 - t0;
        if (dt <= 0.0f) continue;
        const float ha = d_height_at(kind, h0, h1, L, t0);
        const float hb = d_height_at(kind, h0, h1, L, t1);
        if (ha >= 0.0f && hb >= 0.0f) {
            area_pos += 0.5f * (ha + hb) * dt;
        } else if (ha <= 0.0f && hb <= 0.0f) {
            area_neg += -0.5f * (ha + hb) * dt;
        } else {
            const float tm = 0.5f * (t0 + t1);
            const float hm = d_height_at(kind, h0, h1, L, tm);
            const float segs_x[2] = {t0, tm};
            const float segs_y[2] = {tm, t1};
            const float segs_h0[2] = {ha, hm};
            const float segs_h1[2] = {hm, hb};
            for (int sgi = 0; sgi < 2; ++sgi) {
                const float x0 = segs_x[sgi], x1 = segs_y[sgi];
                const float hx0 = segs_h0[sgi], hx1 = segs_h1[sgi];
                const float dd = x1 - x0;
                if (hx0 >= 0.0f && hx1 >= 0.0f) area_pos += 0.5f * (hx0 + hx1) * dd;
                else if (hx0 <= 0.0f && hx1 <= 0.0f) area_neg += -0.5f * (hx0 + hx1) * dd;
                else {
                    const float f = hx0 / (hx0 - hx1);
                    const float xz = x0 + f * dd;
                    if (hx0 > 0.0f) { area_pos += 0.5f * hx0 * (xz - x0); area_neg += -0.5f * hx1 * (x1 - xz); }
                    else { area_neg += -0.5f * hx0 * (xz - x0); area_pos += 0.5f * hx1 * (x1 - xz); }
                }
            }
        }
    }
}

__device__ __forceinline__ float d_h_from_code(int c) {
    if (c == 1) return 0.5f;
    if (c == 2) return -0.5f;
    return 0.0f;
}

__global__ void sm_aa_weights(
    const unsigned char* __restrict__ edges, int W, int H, int atten_unused,
    int search, float atten,
    float* __restrict__ wHC, float* __restrict__ wHU,
    float* __restrict__ wVC, float* __restrict__ wVL) {
    (void)atten_unused;
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const size_t idx = (size_t)y * (size_t)W + (size_t)x;
    wHC[idx] = wHU[idx] = wVC[idx] = wVL[idx] = 0.0f;
    const unsigned char e = edges[idx];
    if (e == 0) return;
    // has_h/has_v via inline bounds-checked reads
    if (e & 1) {
        int dl = 0;
        while (dl < search && x - dl - 1 >= 0) {
            const unsigned char ee = edges[(size_t)y * (size_t)W + (size_t)(x - dl - 1)];
            if (!(ee & 1)) break;
            ++dl;
        }
        int dr = 0;
        while (dr < search && x + dr + 1 < W) {
            const unsigned char ee = edges[(size_t)y * (size_t)W + (size_t)(x + dr + 1)];
            if (!(ee & 1)) break;
            ++dr;
        }
        const int lx = x - dl, rx = x + dr;
        const int L = dl + dr + 1;
        // has_v(lx, y-1), has_v(lx, y), has_v(rx+1, y-1), has_v(rx+1, y)
        bool l_up = false, l_dn = false, r_up = false, r_dn = false;
        if (lx >= 0 && lx < W) {
            if (y - 1 >= 0) l_up = (edges[(size_t)(y - 1) * (size_t)W + (size_t)lx] & 2) != 0;
            l_dn = (edges[(size_t)y * (size_t)W + (size_t)lx] & 2) != 0;
        }
        if (rx + 1 < W) {
            if (y - 1 >= 0) r_up = (edges[(size_t)(y - 1) * (size_t)W + (size_t)(rx + 1)] & 2) != 0;
            r_dn = (edges[(size_t)y * (size_t)W + (size_t)(rx + 1)] & 2) != 0;
        }
        const int cL = (l_up ? 1 : 0) | (l_dn ? 2 : 0);
        const int cR = (r_up ? 1 : 0) | (r_dn ? 2 : 0);
        const float h0 = d_h_from_code(cL);
        const float h1 = d_h_from_code(cR);
        const bool crossL = (cL == 1 || cL == 2);
        const bool crossR = (cR == 1 || cR == 2);
        const bool is_u = (cL == cR && (cL == 1 || cL == 2));
        const bool is_l = (crossL != crossR);
        float ap, an;
        d_integrate(is_u ? 1 : 0, h0, h1, (float)L, (float)dl, (float)(dl + 1), ap, an);
        float factor = 1.0f;
        if (is_u) factor *= atten;
        bool l_wall = false, r_wall = false;
        if (l_up && y >= 2) l_wall = (edges[(size_t)(y - 2) * (size_t)W + (size_t)lx] & 2) != 0;
        if (l_dn && y + 1 < H) l_wall = l_wall || ((edges[(size_t)(y + 1) * (size_t)W + (size_t)lx] & 2) != 0);
        if (rx + 1 < W) {
            if (r_up && y >= 2) r_wall = (edges[(size_t)(y - 2) * (size_t)W + (size_t)(rx + 1)] & 2) != 0;
            if (r_dn && y + 1 < H) r_wall = r_wall || ((edges[(size_t)(y + 1) * (size_t)W + (size_t)(rx + 1)] & 2) != 0);
        }
        bool attL = false, attR = false;
        if (dl == 0 && l_wall) attL = true;
        if (dr == 0 && r_wall) attR = true;
        if (is_l) {
            if (crossL && l_wall) attL = true;
            if (crossR && r_wall) attR = true;
        }
        if (attL) factor *= atten;
        if (attR) factor *= atten;
        wHC[idx] = ap * factor;
        wHU[idx] = an * factor;
    }
    if (e & 2) {
        int du = 0;
        while (du < search && y - du - 1 >= 0) {
            const unsigned char ee = edges[(size_t)(y - du - 1) * (size_t)W + (size_t)x];
            if (!(ee & 2)) break;
            ++du;
        }
        int dd = 0;
        while (dd < search && y + dd + 1 < H) {
            const unsigned char ee = edges[(size_t)(y + dd + 1) * (size_t)W + (size_t)x];
            if (!(ee & 2)) break;
            ++dd;
        }
        const int ty = y - du, by = y + dd;
        const int L = du + dd + 1;
        bool t_lt = false, t_rt = false, b_lt = false, b_rt = false;
        if (ty >= 0 && ty < H) {
            if (x - 1 >= 0) t_lt = (edges[(size_t)ty * (size_t)W + (size_t)(x - 1)] & 1) != 0;
            t_rt = (edges[(size_t)ty * (size_t)W + (size_t)x] & 1) != 0;
        }
        if (by + 1 < H) {
            if (x - 1 >= 0) b_lt = (edges[(size_t)(by + 1) * (size_t)W + (size_t)(x - 1)] & 1) != 0;
            b_rt = (edges[(size_t)(by + 1) * (size_t)W + (size_t)x] & 1) != 0;
        }
        const int cT = (t_lt ? 1 : 0) | (t_rt ? 2 : 0);
        const int cB = (b_lt ? 1 : 0) | (b_rt ? 2 : 0);
        const float h0 = d_h_from_code(cT);
        const float h1 = d_h_from_code(cB);
        const bool crossT = (cT == 1 || cT == 2);
        const bool crossB = (cB == 1 || cB == 2);
        const bool is_u = (cT == cB && (cT == 1 || cT == 2));
        const bool is_l = (crossT != crossB);
        float ap, an;
        d_integrate(is_u ? 1 : 0, h0, h1, (float)L, (float)du, (float)(du + 1), ap, an);
        float factor = 1.0f;
        if (is_u) factor *= atten;
        bool t_wall = false, b_wall = false;
        if (t_lt && x >= 2) t_wall = (edges[(size_t)ty * (size_t)W + (size_t)(x - 2)] & 1) != 0;
        if (t_rt && x + 1 < W) t_wall = t_wall || ((edges[(size_t)ty * (size_t)W + (size_t)(x + 1)] & 1) != 0);
        if (by + 1 < H) {
            if (b_lt && x >= 2) b_wall = (edges[(size_t)(by + 1) * (size_t)W + (size_t)(x - 2)] & 1) != 0;
            if (b_rt && x + 1 < W) b_wall = b_wall || ((edges[(size_t)(by + 1) * (size_t)W + (size_t)(x + 1)] & 1) != 0);
        }
        bool attT = false, attB = false;
        if (du == 0 && t_wall) attT = true;
        if (dd == 0 && b_wall) attB = true;
        if (is_l) {
            if (crossT && t_wall) attT = true;
            if (crossB && b_wall) attB = true;
        }
        if (attT) factor *= atten;
        if (attB) factor *= atten;
        wVC[idx] = ap * factor;
        wVL[idx] = an * factor;
    }
}

__global__ void sm_aa_blend(
    const float* __restrict__ cur, float* __restrict__ nxt,
    const float* __restrict__ M,
    const float* __restrict__ wHC, const float* __restrict__ wHU,
    const float* __restrict__ wVC, const float* __restrict__ wVL,
    int W, int H, float strength) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const size_t idx = (size_t)y * (size_t)W + (size_t)x;
    float* op = nxt + idx * 4;
    const float* pp = cur + idx * 4;
    const float selfM = M[idx];
    float w_up = 0.0f, w_dn = 0.0f, w_lt = 0.0f, w_rt = 0.0f;
    if (y > 0) w_up = wHC[idx] * strength * fminf(selfM, M[idx - (size_t)W]);
    if (y + 1 < H) w_dn = wHU[idx + (size_t)W] * strength * fminf(selfM, M[idx + (size_t)W]);
    if (x > 0) w_lt = wVC[idx] * strength * fminf(selfM, M[idx - 1]);
    if (x + 1 < W) w_rt = wVL[idx + 1] * strength * fminf(selfM, M[idx + 1]);
    const float wsum = w_up + w_dn + w_lt + w_rt;
    if (wsum <= 1e-6f) { op[0] = pp[0]; op[1] = pp[1]; op[2] = pp[2]; op[3] = pp[3]; return; }
    float s = wsum;
    if (s > 1.0f) {
        const float inv = 1.0f / s;
        w_up *= inv; w_dn *= inv; w_lt *= inv; w_rt *= inv; s = 1.0f;
    }
    const float selfw = 1.0f - s;
    float acc0 = selfw * pp[0], acc1 = selfw * pp[1], acc2 = selfw * pp[2], acc3 = selfw * pp[3];
    if (w_up > 0.0f) { const float* q = cur + (idx - (size_t)W) * 4;
        acc0 += w_up * q[0]; acc1 += w_up * q[1]; acc2 += w_up * q[2]; acc3 += w_up * q[3]; }
    if (w_dn > 0.0f) { const float* q = cur + (idx + (size_t)W) * 4;
        acc0 += w_dn * q[0]; acc1 += w_dn * q[1]; acc2 += w_dn * q[2]; acc3 += w_dn * q[3]; }
    if (w_lt > 0.0f) { const float* q = cur + (idx - 1) * 4;
        acc0 += w_lt * q[0]; acc1 += w_lt * q[1]; acc2 += w_lt * q[2]; acc3 += w_lt * q[3]; }
    if (w_rt > 0.0f) { const float* q = cur + (idx + 1) * 4;
        acc0 += w_rt * q[0]; acc1 += w_rt * q[1]; acc2 += w_rt * q[2]; acc3 += w_rt * q[3]; }
    op[0] = acc0; op[1] = acc1; op[2] = acc2; op[3] = acc3;
}

)CUDA";
static const char* kCudaSourceC = R"CUDA(
__global__ void sm_soft_seed(
    const float* __restrict__ cur, const float* __restrict__ M,
    int W, int H, float thr, int alpha_aware, float* __restrict__ E0) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const size_t idx = (size_t)y * (size_t)W + (size_t)x;
    float e0 = 0.0f;
    if (M[idx] > 0.0f) {
        const float* pp = cur + idx * 4;
        bool hit = false;
        if (y > 0) { const size_t ni = idx - (size_t)W; if (M[ni] > 0.0f && d_edge_ge(pp, cur + ni * 4, alpha_aware, thr)) hit = true; }
        if (!hit && y + 1 < H) { const size_t ni = idx + (size_t)W; if (M[ni] > 0.0f && d_edge_ge(pp, cur + ni * 4, alpha_aware, thr)) hit = true; }
        if (!hit && x > 0) { const size_t ni = idx - 1; if (M[ni] > 0.0f && d_edge_ge(pp, cur + ni * 4, alpha_aware, thr)) hit = true; }
        if (!hit && x + 1 < W) { const size_t ni = idx + 1; if (M[ni] > 0.0f && d_edge_ge(pp, cur + ni * 4, alpha_aware, thr)) hit = true; }
        e0 = hit ? 1.0f : 0.0f;
    }
    E0[idx] = e0;
}

__global__ void sm_soft_h(
    const float* __restrict__ cur, const float* __restrict__ M,
    const float* __restrict__ E0, const float* __restrict__ kern, int R,
    int W, int H, float* __restrict__ tmp, float* __restrict__ tmpE) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const size_t idx = (size_t)y * (size_t)W + (size_t)x;
    float* tp = tmp + idx * 4;
    const float* pp = cur + idx * 4;
    if (M[idx] <= 0.0f) { tp[0] = pp[0]; tp[1] = pp[1]; tp[2] = pp[2]; tp[3] = pp[3]; tmpE[idx] = 0.0f; return; }
    float sr = kern[0] * M[idx] * pp[0];
    float sg = kern[0] * M[idx] * pp[1];
    float sb = kern[0] * M[idx] * pp[2];
    float sa = kern[0] * M[idx] * pp[3];
    float sw = kern[0] * M[idx];
    float se = kern[0] * E0[idx];
    float sew = kern[0];
    for (int dx = 1; dx <= R; ++dx) {
        const int nx = x + dx;
        if (nx >= W) break;
        const size_t ni = idx + (size_t)dx;
        if (M[ni] <= 0.0f) break;
        const float wk = kern[dx] * M[ni];
        const float* qp = cur + ni * 4;
        sr += wk * qp[0]; sg += wk * qp[1]; sb += wk * qp[2]; sa += wk * qp[3];
        sw += wk; se += kern[dx] * E0[ni]; sew += kern[dx];
    }
    for (int dx = 1; dx <= R; ++dx) {
        const int nx = x - dx;
        if (nx < 0) break;
        const size_t ni = idx - (size_t)dx;
        if (M[ni] <= 0.0f) break;
        const float wk = kern[dx] * M[ni];
        const float* qp = cur + ni * 4;
        sr += wk * qp[0]; sg += wk * qp[1]; sb += wk * qp[2]; sa += wk * qp[3];
        sw += wk; se += kern[dx] * E0[ni]; sew += kern[dx];
    }
    const float inv = (sw > 0.0f) ? (1.0f / sw) : 0.0f;
    tp[0] = sr * inv; tp[1] = sg * inv; tp[2] = sb * inv; tp[3] = sa * inv;
    tmpE[idx] = (sew > 0.0f) ? (se / sew) : 0.0f;
}

__global__ void sm_soft_v(
    const float* __restrict__ cur, const float* __restrict__ tmp,
    const float* __restrict__ M, const float* __restrict__ tmpE,
    const float* __restrict__ kern, int R, int W, int H,
    float* __restrict__ smooth, float* __restrict__ bandE) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const size_t idx = (size_t)y * (size_t)W + (size_t)x;
    float* sp = smooth + idx * 4;
    const float* tp = tmp + idx * 4;
    if (M[idx] <= 0.0f) {
        const float* pp = cur + idx * 4;
        sp[0] = pp[0]; sp[1] = pp[1]; sp[2] = pp[2]; sp[3] = pp[3];
        bandE[idx] = 0.0f;
        return;
    }
    float sr = kern[0] * M[idx] * tp[0];
    float sg = kern[0] * M[idx] * tp[1];
    float sb = kern[0] * M[idx] * tp[2];
    float sa = kern[0] * M[idx] * tp[3];
    float sw = kern[0] * M[idx];
    float se = kern[0] * tmpE[idx];
    float sew = kern[0];
    for (int dy = 1; dy <= R; ++dy) {
        const int ny = y + dy;
        if (ny >= H) break;
        const size_t ni = idx + (size_t)dy * (size_t)W;
        if (M[ni] <= 0.0f) break;
        const float wk = kern[dy] * M[ni];
        const float* qp = tmp + ni * 4;
        sr += wk * qp[0]; sg += wk * qp[1]; sb += wk * qp[2]; sa += wk * qp[3];
        sw += wk; se += kern[dy] * tmpE[ni]; sew += kern[dy];
    }
    for (int dy = 1; dy <= R; ++dy) {
        const int ny = y - dy;
        if (ny < 0) break;
        const size_t ni = idx - (size_t)dy * (size_t)W;
        if (M[ni] <= 0.0f) break;
        const float wk = kern[dy] * M[ni];
        const float* qp = tmp + ni * 4;
        sr += wk * qp[0]; sg += wk * qp[1]; sb += wk * qp[2]; sa += wk * qp[3];
        sw += wk; se += kern[dy] * tmpE[ni]; sew += kern[dy];
    }
    const float inv = (sw > 0.0f) ? (1.0f / sw) : 0.0f;
    sp[0] = sr * inv; sp[1] = sg * inv; sp[2] = sb * inv; sp[3] = sa * inv;
    bandE[idx] = (sew > 0.0f) ? (se / sew) : 0.0f;
}

__global__ void sm_soft_blend(
    const float* __restrict__ cur, const float* __restrict__ smooth,
    const float* __restrict__ bandE, const float* __restrict__ M,
    const unsigned char* __restrict__ edges, int W, int H,
    float strength, float atten, float* __restrict__ nxt) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const size_t idx = (size_t)y * (size_t)W + (size_t)x;
    float* op = nxt + idx * 4;
    const float* pp = cur + idx * 4;
    if (M[idx] <= 0.0f) { op[0] = pp[0]; op[1] = pp[1]; op[2] = pp[2]; op[3] = pp[3]; return; }
    // has_h/has_v inline (bit0=H at (x,y), bit1=V at (x,y))
    bool corner = false;
    bool h_y = false, h_yp1 = false, v_x = false, v_xp1 = false;
    h_y = (edges[idx] & 1) != 0;
    if (y + 1 < H) h_yp1 = (edges[idx + (size_t)W] & 1) != 0;
    v_x = (edges[idx] & 2) != 0;
    if (x + 1 < W) v_xp1 = (edges[idx + 1] & 2) != 0;
    // junction helpers read neighbors directly
    bool h_xm1_y = false, h_xp1_y = false, h_xm1_yp1 = false, h_xp1_yp1 = false;
    bool v_x_ym1 = false, v_x_yp1 = false, v_xp1_ym1 = false, v_xp1_yp1 = false;
    if (x > 0) h_xm1_y = (edges[idx - 1] & 1) != 0;
    if (x + 1 < W) h_xp1_y = (edges[idx + 1] & 1) != 0;
    if (x > 0 && y + 1 < H) h_xm1_yp1 = (edges[idx + (size_t)W - 1] & 1) != 0;
    if (x + 1 < W && y + 1 < H) h_xp1_yp1 = (edges[idx + (size_t)W + 1] & 1) != 0;
    if (y > 0) v_x_ym1 = (edges[idx - (size_t)W] & 2) != 0;
    if (y + 1 < H) v_x_yp1 = (edges[idx + (size_t)W] & 2) != 0;
    if (x + 1 < W && y > 0) v_xp1_ym1 = (edges[idx - (size_t)W + 1] & 2) != 0;
    if (x + 1 < W && y + 1 < H) v_xp1_yp1 = (edges[idx + (size_t)W + 1] & 2) != 0;
    if (h_y && v_x && h_xp1_y && v_x_yp1) corner = true;
    if (h_y && v_xp1 && h_xm1_y && v_xp1_yp1) corner = true;
    if (h_yp1 && v_x && h_xp1_yp1 && v_x_ym1) corner = true;
    if (h_yp1 && v_xp1 && h_xm1_yp1 && v_xp1_ym1) corner = true;
    const float C = corner ? atten : 1.0f;
    const float B = d_clamp01(bandE[idx] * 2.5f) * M[idx];
    const float t = d_clamp01(strength * B * C);
    const float* sq = smooth + idx * 4;
    const float it = 1.0f - t;
    op[0] = it * pp[0] + t * sq[0];
    op[1] = it * pp[1] + t * sq[1];
    op[2] = it * pp[2] + t * sq[2];
    op[3] = it * pp[3] + t * sq[3];
}

__global__ void sm_copy_rw(
    const float* __restrict__ srcbuf, int src_x1, int src_y1, int W, int H,
    float* __restrict__ dst, int dst_row_bytes, int dst_x1, int dst_y1,
    int x_lo, int y_lo, int cols, int rows) {
    const int gx = x_lo + blockIdx.x * blockDim.x + threadIdx.x;
    const int gy = y_lo + blockIdx.y * blockDim.y + threadIdx.y;
    if (gx >= x_lo + cols || gy >= y_lo + rows) return;
    const int sx = gx - src_x1;
    const int sy = gy - src_y1;
    if (sx < 0 || sx >= W || sy < 0 || sy >= H) return;
    const float* sp = srcbuf + ((size_t)sy * (size_t)W + (size_t)sx) * 4;
    float* dp = reinterpret_cast<float*>(
        reinterpret_cast<char*>(dst) + (long long)(gy - dst_y1) * (long long)dst_row_bytes)
        + (size_t)(gx - dst_x1) * 4;
    dp[0] = sp[0]; dp[1] = sp[1]; dp[2] = sp[2]; dp[3] = sp[3];
}

} // extern "C"
)CUDA";

enum KernelIdx {
    K_CK_SCORE = 0, K_CK_SELECT, K_CK_MORPH_H, K_CK_MORPH_V, K_CK_GAUSS_H, K_CK_GAUSS_V, K_CK_COMPOSE,
    K_SM_INIT, K_SM_EDGES, K_SM_AA_WEIGHTS, K_SM_AA_BLEND, K_SM_SOFT_SEED, K_SM_SOFT_H, K_SM_SOFT_V,
    K_SM_SOFT_BLEND, K_SM_COPY_RW, K_COUNT
};

struct ScratchSlot {
    std::mutex mutex;
    CUdeviceptr d_score = 0, d_slot = 0, d_matteA = 0, d_matteB = 0;
    CUdeviceptr d_bufA = 0, d_bufB = 0, d_bufC = 0;
    CUdeviceptr d_M = 0, d_edges = 0;
    CUdeviceptr d_wHC = 0, d_wHU = 0, d_wVC = 0, d_wVL = 0;
    CUdeviceptr d_f1 = 0, d_f2 = 0, d_f3 = 0;
    CUdeviceptr d_spec = 0, d_ker = 0;
    size_t cap_pix = 0;
    bool alloc_failed = false;
};

struct CtxState {
    CUmodule module = nullptr;
    CUfunction fn[K_COUNT] = {};
    bool broken = false;
    std::mutex slots_mutex;
    std::map<CUstream, ScratchSlot*> slots;
};

struct GlobalState {
    std::mutex mutex;
    std::map<CUcontext, CtxState*> by_ctx;
};

GlobalState* global_state() {
    static GlobalState* g = new GlobalState();
    return g;
}

CtxState* get_ctx_state(Loader* L, CUcontext ctx, CUdevice dev) {
    GlobalState* G = global_state();
    std::lock_guard<std::mutex> lock(G->mutex);
    auto it = G->by_ctx.find(ctx);
    if (it != G->by_ctx.end()) return it->second;
    CtxState* st = new CtxState();
    G->by_ctx[ctx] = st;

    int maj = 0, min = 0;
    if (L->cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev) != CUDA_SUCCESS ||
        L->cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev) != CUDA_SUCCESS) {
        st->broken = true;
        return st;
    }
    static const char* kNames[K_COUNT] = {
        "ck_score", "ck_select", "ck_morph_h", "ck_morph_v", "ck_gauss_h", "ck_gauss_v", "ck_compose",
        "sm_init", "sm_edges", "sm_aa_weights", "sm_aa_blend", "sm_soft_seed", "sm_soft_h", "sm_soft_v",
        "sm_soft_blend", "sm_copy_rw"};

    struct ArchCand { int maj, min; };
    const ArchCand cands[] = {{maj, min}, {9, 0}, {8, 6}, {8, 0}, {7, 5}};
    bool loaded = false;
    std::string last_log;
    for (const ArchCand& c : cands) {
        nvrtcProgram prog = nullptr;
        static const std::string kCudaSourceAll = std::string(kCudaSourceA) + std::string(kCudaSourceB) + std::string(kCudaSourceC);
        if (L->nvrtcCreateProgram(&prog, kCudaSourceAll.c_str(), "ac.cu", 0, nullptr, nullptr) != NVRTC_SUCCESS || !prog) continue;
        char arch_opt[64];
        std::snprintf(arch_opt, sizeof(arch_opt), "--gpu-architecture=compute_%d%d", c.maj, c.min);
        const char* opts[] = {arch_opt};
        nvrtcResult nr = L->nvrtcCompileProgram(prog, 1, opts);
        size_t ptx_size = 0;
        std::vector<char> ptx;
        if (nr == NVRTC_SUCCESS) nr = L->nvrtcGetPTXSize(prog, &ptx_size);
        if (nr == NVRTC_SUCCESS && ptx_size > 0) {
            ptx.resize(ptx_size);
            nr = L->nvrtcGetPTX(prog, ptx.data());
        }
        if (nr != NVRTC_SUCCESS) {
            size_t log_size = 0;
            if (L->nvrtcGetProgramLogSize(prog, &log_size) == NVRTC_SUCCESS && log_size > 1) {
                std::vector<char> logbuf(log_size);
                if (L->nvrtcGetProgramLog(prog, logbuf.data()) == NVRTC_SUCCESS) last_log.assign(logbuf.data());
            }
        }
        L->nvrtcDestroyProgram(&prog);
        if (nr != NVRTC_SUCCESS || ptx_size == 0) continue;
        if (L->cuModuleLoadDataEx(&st->module, ptx.data(), 0, nullptr, nullptr) != CUDA_SUCCESS || !st->module) continue;
        loaded = true;
        break;
    }
    if (!loaded) {
        std::fprintf(stderr, "AC CUDA: NVRTC compile failed for all arch candidates.\n%s\n", last_log.c_str());
        st->broken = true;
        return st;
    }
    for (int i = 0; i < K_COUNT; ++i) {
        if (L->cuModuleGetFunction(&st->fn[i], st->module, kNames[i]) != CUDA_SUCCESS || !st->fn[i]) {
            st->broken = true;
            return st;
        }
    }
    return st;
}

ScratchSlot* get_slot(Loader* L, CtxState* st, CUstream stream) {
    std::lock_guard<std::mutex> lock(st->slots_mutex);
    auto it = st->slots.find(stream);
    if (it != st->slots.end()) return it->second;
    ScratchSlot* slot = new ScratchSlot();
    st->slots[stream] = slot;
    if (L->cuMemAlloc_v2(&slot->d_spec, 4096) != CUDA_SUCCESS) slot->alloc_failed = true;
    if (L->cuMemAlloc_v2(&slot->d_ker, 81 * sizeof(float)) != CUDA_SUCCESS) slot->alloc_failed = true;
    return slot;
}

bool ensure_scratch(Loader* L, ScratchSlot* slot, CUstream stream, size_t pix) {
    if (pix <= slot->cap_pix) return true;
    if (slot->cap_pix > 0) {
        if (L->cuStreamSynchronize(stream) != CUDA_SUCCESS) return false;
    }
    struct Item { CUdeviceptr* dst; size_t bytes; };
    CUdeviceptr tmp[14] = {};
    const Item items[14] = {
        {&tmp[0], pix * 4},   // score
        {&tmp[1], pix * 2},   // slot (int16)
        {&tmp[2], pix * 4},   // matteA
        {&tmp[3], pix * 4},   // matteB
        {&tmp[4], pix * 16},  // bufA
        {&tmp[5], pix * 16},  // bufB
        {&tmp[6], pix * 16},  // bufC
        {&tmp[7], pix * 4},   // M
        {&tmp[8], pix},       // edges
        {&tmp[9], pix * 4},   // wHC
        {&tmp[10], pix * 4},  // wHU
        {&tmp[11], pix * 4},  // wVC
        {&tmp[12], pix * 4},  // wVL
        {&tmp[13], pix * 4 * 3}, // f1..f3 carved below (single block split manually unused)
    };
    // First 13 items are distinct buffers; item 13 placeholder replaced by 3 allocs.
    const int kN = 13;
    bool ok = true;
    for (int i = 0; i < kN && ok; ++i) {
        ok = L->cuMemAlloc_v2(&tmp[i], items[i].bytes) == CUDA_SUCCESS;
    }
    CUdeviceptr f1 = 0, f2 = 0, f3 = 0;
    if (ok) ok = L->cuMemAlloc_v2(&f1, pix * 4) == CUDA_SUCCESS;
    if (ok) ok = L->cuMemAlloc_v2(&f2, pix * 4) == CUDA_SUCCESS;
    if (ok) ok = L->cuMemAlloc_v2(&f3, pix * 4) == CUDA_SUCCESS;
    if (!ok) {
        for (int i = 0; i < kN; ++i) if (tmp[i]) L->cuMemFree_v2(tmp[i]);
        if (f1) L->cuMemFree_v2(f1);
        if (f2) L->cuMemFree_v2(f2);
        if (f3) L->cuMemFree_v2(f3);
        return false;
    }
    auto release_old = [&](CUdeviceptr p) { if (p) L->cuMemFree_v2(p); };
    release_old(slot->d_score); release_old(slot->d_slot); release_old(slot->d_matteA); release_old(slot->d_matteB);
    release_old(slot->d_bufA); release_old(slot->d_bufB); release_old(slot->d_bufC);
    release_old(slot->d_M); release_old(slot->d_edges);
    release_old(slot->d_wHC); release_old(slot->d_wHU); release_old(slot->d_wVC); release_old(slot->d_wVL);
    release_old(slot->d_f1); release_old(slot->d_f2); release_old(slot->d_f3);
    slot->d_score = tmp[0]; slot->d_slot = tmp[1]; slot->d_matteA = tmp[2]; slot->d_matteB = tmp[3];
    slot->d_bufA = tmp[4]; slot->d_bufB = tmp[5]; slot->d_bufC = tmp[6];
    slot->d_M = tmp[7]; slot->d_edges = tmp[8];
    slot->d_wHC = tmp[9]; slot->d_wHU = tmp[10]; slot->d_wVC = tmp[11]; slot->d_wVL = tmp[12];
    slot->d_f1 = f1; slot->d_f2 = f2; slot->d_f3 = f3;
    slot->cap_pix = pix;
    return true;
}

struct LaunchCtx {
    Loader* L;
    CtxState* st;
    CUstream stream;
    bool launch2d(int idx, int W, int H, void** args) const {
        const unsigned gx = (unsigned)((W + 15) / 16);
        const unsigned gy = (unsigned)((H + 15) / 16);
        return L->cuLaunchKernel(st->fn[idx], gx, gy, 1, 16, 16, 1, 0, stream, args, nullptr) == CUDA_SUCCESS;
    }
    bool launch_rw(int idx, int cols, int rows, void** args) const {
        const unsigned gx = (unsigned)((cols + 15) / 16);
        const unsigned gy = (unsigned)((rows + 15) / 16);
        return L->cuLaunchKernel(st->fn[idx], gx, gy, 1, 16, 16, 1, 0, stream, args, nullptr) == CUDA_SUCCESS;
    }
};

struct MaskArgs {
    const float* ptr = nullptr;
    int row_bytes = 0, x1 = 0, y1 = 0, w = 0, h = 0, comps = 0, unpremul = 0;
};

MaskArgs mask_args_from(const CudaMaskDesc& m) {
    MaskArgs a;
    if (m.dev_ptr && (m.comps == 1 || m.comps == 4)) {
        a.ptr = static_cast<const float*>(m.dev_ptr);
        a.row_bytes = m.row_bytes;
        a.x1 = m.x1; a.y1 = m.y1; a.w = m.w; a.h = m.h;
        a.comps = m.comps;
        a.unpremul = m.unpremul ? 1 : 0;
    }
    return a;
}

} // namespace

bool cuda_is_available() {
    return loader()->ok;
}

bool cuda_memcpy_dtoh_sync(void* host_dst, const void* dev_src, size_t bytes, void* cuda_stream) {
    Loader* L = loader();
    if (!L->ok || !host_dst || !dev_src || bytes == 0) return false;
    CUstream stream = (CUstream)cuda_stream;
    if (L->cuMemcpyDtoHAsync_v2(host_dst, (CUdeviceptr)dev_src, bytes, stream) != CUDA_SUCCESS) return false;
    return L->cuStreamSynchronize(stream) == CUDA_SUCCESS;
}

bool cuda_memcpy_htod_sync(void* dev_dst, const void* host_src, size_t bytes, void* cuda_stream) {
    Loader* L = loader();
    if (!L->ok || !dev_dst || !host_src || bytes == 0) return false;
    CUstream stream = (CUstream)cuda_stream;
    if (L->cuMemcpyHtoDAsync_v2((CUdeviceptr)dev_dst, host_src, bytes, stream) != CUDA_SUCCESS) return false;
    return L->cuStreamSynchronize(stream) == CUDA_SUCCESS;
}

bool render_colorkey_cuda(
    void* cuda_stream,
    const void* src_dev_ptr, int src_row_bytes, int src_x1, int src_y1, int src_w, int src_h,
    void* dst_dev_ptr, int dst_row_bytes, int dst_x1, int dst_y1, int dst_w, int dst_h,
    int rw_x1, int rw_y1, int rw_x2, int rw_y2,
    bool unpremul_src,
    const CudaMaskDesc& mask,
    const ColorKeyParams& params) {
    Loader* L = loader();
    if (!L->ok || !src_dev_ptr || !dst_dev_ptr) return false;
    if (src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) return false;
    if (src_row_bytes == 0 || dst_row_bytes == 0) return false;

    int x_lo = std::max(dst_x1, rw_x1), x_hi = std::min(dst_x1 + dst_w, rw_x2);
    int y_lo = std::max(dst_y1, rw_y1), y_hi = std::min(dst_y1 + dst_h, rw_y2);
    if (x_hi <= x_lo || y_hi <= y_lo) return true;

    CUcontext ctx = nullptr;
    CUdevice dev = -1;
    if (L->cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || !ctx) return false;
    if (L->cuCtxGetDevice(&dev) != CUDA_SUCCESS || dev < 0) return false;
    CtxState* st = get_ctx_state(L, ctx, dev);
    if (!st || st->broken) return false;
    CUstream stream = (CUstream)cuda_stream;
    ScratchSlot* slot = get_slot(L, st, stream);
    if (!slot || slot->alloc_failed) return false;
    std::lock_guard<std::mutex> slot_lock(slot->mutex);

    const size_t N = static_cast<size_t>(src_w) * static_cast<size_t>(src_h);
    if (!ensure_scratch(L, slot, stream, N)) return false;
    LaunchCtx lc{L, st, stream};

    CKSpecHost spec{};
    for (int k = 0; k < kMaxKeyColors; ++k) {
        spec.en[k] = params.enabled[k] ? 1 : 0;
        spec.kr[k] = clamp01(finite_or(params.colors[k][0]));
        spec.kg[k] = clamp01(finite_or(params.colors[k][1]));
        spec.kb[k] = clamp01(finite_or(params.colors[k][2]));
        float Lv, oa, ob;
        srgb_to_oklab(spec.kr[k], spec.kg[k], spec.kb[k], Lv, oa, ob);
        spec.kL[k] = Lv; spec.ka[k] = oa; spec.kbv[k] = ob;
    }
    spec.match_mode = static_cast<int>(params.match_mode);
    spec.tol = std::max(0.0f, finite_or(params.tolerance));
    spec.soft = std::max(0.0f, finite_or(params.softness));
    spec.selection = static_cast<int>(params.selection_mode);
    spec.ignore_transp = params.ignore_transparent ? 1 : 0;
    spec.include_alpha = params.include_alpha_in_invert ? 1 : 0;
    spec.expand = params.expand;
    spec.edge_soften = finite_or(params.edge_soften);
    spec.invert = params.invert_matte ? 1 : 0;
    spec.output = static_cast<int>(params.output_mode);
    spec.mask_ch = static_cast<int>(params.mask_channel);
    spec.invert_mask = params.invert_input_mask ? 1 : 0;

    if (L->cuMemcpyHtoDAsync_v2(slot->d_spec, &spec, sizeof(spec), stream) != CUDA_SUCCESS) return false;

    const float* src = static_cast<const float*>(src_dev_ptr);
    int unpremul_i = unpremul_src ? 1 : 0;
    int W = src_w, H = src_h;
    {
        void* a[] = {(void*)&src, &src_row_bytes, &unpremul_i, &W, &H,
                     &slot->d_score, &slot->d_slot, &slot->d_spec};
        if (!lc.launch2d(K_CK_SCORE, W, H, a)) return false;
    }
    {
        void* a[] = {&slot->d_score, &slot->d_slot, &W, &H, &spec.selection, &slot->d_matteA};
        if (!lc.launch2d(K_CK_SELECT, W, H, a)) return false;
    }
    CUdeviceptr matte_cur = slot->d_matteA;
    CUdeviceptr matte_nxt = slot->d_matteB;
    if (params.expand != 0) {
        int R = std::min(std::abs(params.expand), 16);
        int is_max = params.expand > 0 ? 1 : 0;
        {
            void* a[] = {&matte_cur, &matte_nxt, &W, &H, &R, &is_max};
            if (!lc.launch2d(K_CK_MORPH_H, W, H, a)) return false;
        }
        {
            void* a[] = {&matte_nxt, &matte_cur, &W, &H, &R, &is_max};
            if (!lc.launch2d(K_CK_MORPH_V, W, H, a)) return false;
        }
    }
    if (params.edge_soften > 0.0f && std::isfinite(params.edge_soften)) {
        const float sigma = params.edge_soften * 0.5f;
        int R = static_cast<int>(std::ceil(2.5f * sigma));
        R = std::min(40, std::max(1, R));
        float kern[81];
        const float denom = 2.0f * sigma * sigma;
        float wsum = 0.0f;
        for (int k = -R; k <= R; ++k) { kern[k + R] = std::exp(-static_cast<float>(k * k) / denom); wsum += kern[k + R]; }
        const float inv = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
        for (int k = 0; k < 2 * R + 1; ++k) kern[k] *= inv;
        if (L->cuMemcpyHtoDAsync_v2(slot->d_ker, kern, static_cast<size_t>(2 * R + 1) * sizeof(float), stream) != CUDA_SUCCESS) return false;
        {
            void* a[] = {&matte_cur, &matte_nxt, &slot->d_ker, &W, &H, &R};
            if (!lc.launch2d(K_CK_GAUSS_H, W, H, a)) return false;
        }
        {
            void* a[] = {&matte_nxt, &matte_cur, &slot->d_ker, &W, &H, &R};
            if (!lc.launch2d(K_CK_GAUSS_V, W, H, a)) return false;
        }
    }
    MaskArgs ma = mask_args_from(mask);
    float* dst = static_cast<float*>(dst_dev_ptr);
    int cols = x_hi - x_lo, rows = y_hi - y_lo;
    {
        void* a[] = {(void*)&src, &src_row_bytes, &src_x1, &src_y1, &unpremul_i,
                     &matte_cur, &W, &H,
                     (void*)&dst, &dst_row_bytes, &dst_x1, &dst_y1,
                     &x_lo, &y_lo, &cols, &rows,
                     &slot->d_spec,
                     (void*)&ma.ptr, &ma.row_bytes, &ma.x1, &ma.y1, &ma.w, &ma.h, &ma.comps, &ma.unpremul};
        if (!lc.launch_rw(K_CK_COMPOSE, cols, rows, a)) return false;
    }
    return true;
}

bool render_smoother_cuda(
    void* cuda_stream,
    const void* src_dev_ptr, int src_row_bytes, int src_x1, int src_y1, int src_w, int src_h,
    void* dst_dev_ptr, int dst_row_bytes, int dst_x1, int dst_y1, int dst_w, int dst_h,
    int rw_x1, int rw_y1, int rw_x2, int rw_y2,
    bool unpremul_src,
    const CudaMaskDesc& mask,
    const SmootherParams& params) {
    Loader* L = loader();
    if (!L->ok || !src_dev_ptr || !dst_dev_ptr) return false;
    if (src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) return false;
    if (src_row_bytes == 0 || dst_row_bytes == 0) return false;

    int x_lo = std::max(dst_x1, rw_x1), x_hi = std::min(dst_x1 + dst_w, rw_x2);
    int y_lo = std::max(dst_y1, rw_y1), y_hi = std::min(dst_y1 + dst_h, rw_y2);
    if (x_hi <= x_lo || y_hi <= y_lo) return true;

    CUcontext ctx = nullptr;
    CUdevice dev = -1;
    if (L->cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || !ctx) return false;
    if (L->cuCtxGetDevice(&dev) != CUDA_SUCCESS || dev < 0) return false;
    CtxState* st = get_ctx_state(L, ctx, dev);
    if (!st || st->broken) return false;
    CUstream stream = (CUstream)cuda_stream;
    ScratchSlot* slot = get_slot(L, st, stream);
    if (!slot || slot->alloc_failed) return false;
    std::lock_guard<std::mutex> slot_lock(slot->mutex);

    const size_t N = static_cast<size_t>(src_w) * static_cast<size_t>(src_h);
    if (!ensure_scratch(L, slot, stream, N)) return false;
    LaunchCtx lc{L, st, stream};

    SMSpecHost spec{};
    spec.mode = static_cast<int>(params.mode);
    spec.strength = finite_or(params.strength);
    spec.thr = std::max(0.0f, finite_or(params.edge_threshold));
    spec.search = std::min(64, std::max(1, params.search_range));
    spec.soften_radius = finite_or(params.soften_radius);
    spec.iterations = std::min(4, std::max(1, params.iterations));
    spec.cp = clamp01(finite_or(params.corner_preserve));
    spec.atten = 1.0f - spec.cp;
    spec.alpha_aware = params.alpha_aware ? 1 : 0;
    spec.mask_ch = static_cast<int>(params.mask_channel);
    spec.invert_mask = params.invert_mask ? 1 : 0;
    spec.fl = std::min(0.99f, std::max(0.0f, finite_or(params.mask_floor)));
    spec.protect_dark = params.protect_dark_lines ? 1 : 0;
    spec.line_thr = finite_or(params.line_threshold);

    if (L->cuMemcpyHtoDAsync_v2(slot->d_spec, &spec, sizeof(spec), stream) != CUDA_SUCCESS) return false;

    const float* src = static_cast<const float*>(src_dev_ptr);
    int unpremul_i = unpremul_src ? 1 : 0;
    int W = src_w, H = src_h;
    MaskArgs ma = mask_args_from(mask);
    {
        void* a[] = {(void*)&src, &src_row_bytes, &src_x1, &src_y1, &unpremul_i, &W, &H,
                     &slot->d_bufA, &slot->d_M, &slot->d_spec,
                     (void*)&ma.ptr, &ma.row_bytes, &ma.x1, &ma.y1, &ma.w, &ma.h, &ma.comps, &ma.unpremul};
        if (!lc.launch2d(K_SM_INIT, W, H, a)) return false;
    }

    float* dst = static_cast<float*>(dst_dev_ptr);
    int cols = x_hi - x_lo, rows = y_hi - y_lo;
    CUdeviceptr cur_buf = slot->d_bufA;
    CUdeviceptr nxt_buf = slot->d_bufB;

    auto launch_copy_rw = [&](CUdeviceptr from) -> bool {
        void* a[] = {&from, &src_x1, &src_y1, &W, &H,
                     (void*)&dst, &dst_row_bytes, &dst_x1, &dst_y1,
                     &x_lo, &y_lo, &cols, &rows};
        return lc.launch_rw(K_SM_COPY_RW, cols, rows, a);
    };

    if (spec.strength <= 0.0f) {
        return launch_copy_rw(cur_buf);
    }

    if (params.mode == SMOOTH_STAIRCASE_AA) {
        for (int it = 0; it < spec.iterations; ++it) {
            {
                void* a[] = {&cur_buf, &slot->d_M, &W, &H, &spec.thr, &spec.alpha_aware, &slot->d_edges};
                if (!lc.launch2d(K_SM_EDGES, W, H, a)) return false;
            }
            {
                int zero_i = 0;
                void* a[] = {&slot->d_edges, &W, &H, &zero_i, &spec.search, &spec.atten,
                             &slot->d_wHC, &slot->d_wHU, &slot->d_wVC, &slot->d_wVL};
                if (!lc.launch2d(K_SM_AA_WEIGHTS, W, H, a)) return false;
            }
            {
                void* a[] = {&cur_buf, &nxt_buf, &slot->d_M,
                             &slot->d_wHC, &slot->d_wHU, &slot->d_wVC, &slot->d_wVL,
                             &W, &H, &spec.strength};
                if (!lc.launch2d(K_SM_AA_BLEND, W, H, a)) return false;
            }
            std::swap(cur_buf, nxt_buf);
        }
    } else {
        const float sigma = std::max(0.25f, finite_or(params.soften_radius) * 0.5f);
        int R = static_cast<int>(std::ceil(2.5f * sigma));
        R = std::min(40, std::max(1, R));
        float kern[41];
        for (int k = 0; k <= R; ++k) kern[k] = std::exp(-static_cast<float>(k * k) / (2.0f * sigma * sigma));
        if (L->cuMemcpyHtoDAsync_v2(slot->d_ker, kern, static_cast<size_t>(R + 1) * sizeof(float), stream) != CUDA_SUCCESS) return false;

        for (int it = 0; it < spec.iterations; ++it) {
            {
                void* a[] = {&cur_buf, &slot->d_M, &W, &H, &spec.thr, &spec.alpha_aware, &slot->d_edges};
                if (!lc.launch2d(K_SM_EDGES, W, H, a)) return false;
            }
            {
                void* a[] = {&cur_buf, &slot->d_M, &W, &H, &spec.thr, &spec.alpha_aware, &slot->d_f1};
                if (!lc.launch2d(K_SM_SOFT_SEED, W, H, a)) return false;
            }
            {
                void* a[] = {&cur_buf, &slot->d_M, &slot->d_f1, &slot->d_ker, &R, &W, &H, &nxt_buf, &slot->d_f2};
                if (!lc.launch2d(K_SM_SOFT_H, W, H, a)) return false;
            }
            {
                void* a[] = {&cur_buf, &nxt_buf, &slot->d_M, &slot->d_f2, &slot->d_ker, &R, &W, &H,
                             &slot->d_bufC, &slot->d_f3};
                if (!lc.launch2d(K_SM_SOFT_V, W, H, a)) return false;
            }
            {
                void* a[] = {&cur_buf, &slot->d_bufC, &slot->d_f3, &slot->d_M, &slot->d_edges,
                             &W, &H, &spec.strength, &spec.atten, &nxt_buf};
                if (!lc.launch2d(K_SM_SOFT_BLEND, W, H, a)) return false;
            }
            std::swap(cur_buf, nxt_buf);
        }
    }

    return launch_copy_rw(cur_buf);
}

} // namespace ac
