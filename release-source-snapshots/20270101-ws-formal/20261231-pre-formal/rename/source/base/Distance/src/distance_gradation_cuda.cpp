// AC DistanceGradation CUDA backend (dynamic nvcuda.dll + NVRTC, zero build-time
// CUDA Toolkit dependency). Resolve owns the CUDA context/stream; this file
// only borrows the caller's current context and stream. All caches are
// heap-allocated singletons that are intentionally never destroyed, so no
// static destructor can run CUDA teardown while the host is exiting.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include "distance_gradation_cuda.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace dg {
namespace {

// ---- Minimal CUDA Driver API types (loaded dynamically) ----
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
typedef CUresult(__stdcall* PFN_cuMemcpyHtoD_v2)(CUdeviceptr, const void*, size_t);
typedef CUresult(__stdcall* PFN_cuMemcpyHtoDAsync_v2)(CUdeviceptr, const void*, size_t, CUstream);
typedef CUresult(__stdcall* PFN_cuMemcpyDtoHAsync_v2)(void*, CUdeviceptr, size_t, CUstream);
typedef CUresult(__stdcall* PFN_cuMemsetD32Async)(CUdeviceptr, unsigned int, size_t, CUstream);
typedef CUresult(__stdcall* PFN_cuStreamSynchronize)(CUstream);
typedef CUresult(__stdcall* PFN_cuLaunchKernel)(
    CUfunction, unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, CUstream, void**, void**);

// ---- Minimal NVRTC API types (loaded dynamically) ----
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
    PFN_cuMemsetD32Async cuMemsetD32Async = nullptr;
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
    // 1) Already loaded in the host process (e.g. Resolve).
    for (const char* n : kNames) {
        if (HMODULE h = GetModuleHandleA(n)) return h;
    }
    // 2) Host executable directory.
    char exe[MAX_PATH] = {};
    DWORD len = GetModuleFileNameA(nullptr, exe, MAX_PATH);
    if (len > 0 && len < MAX_PATH) {
        std::string path(exe, len);
        size_t slash = path.find_last_of("\\/");
        if (slash != std::string::npos) {
            std::string dir = path.substr(0, slash + 1);
            for (const char* n : kNames) {
                // Full-path load (as in the verified probe): NVRTC then finds
                // its sibling nvrtc-builtins DLL in the same directory.
                if (HMODULE h = LoadLibraryA((dir + n).c_str())) return h;
            }
        }
    }
    // 3) Standard search path.
    for (int i = 0; i < 2; ++i) {
        if (HMODULE h = LoadLibraryA(kNames[i])) return h;
    }
    // 4) Explicit Resolve install location.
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
        // NVRTC opens its builtins DLL by bare name at compile time; the
        // standard search path does not include NVRTC's own directory
        // (Resolve works only because its exe dir is that directory), so
        // preload any builtins sibling from the loaded NVRTC's directory.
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
        HMODULE n = L->nvrtc_dll;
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
        L->cuMemsetD32Async = (PFN_cuMemsetD32Async)GetProcAddress(c, "cuMemsetD32Async");
        L->cuStreamSynchronize = (PFN_cuStreamSynchronize)GetProcAddress(c, "cuStreamSynchronize");
        L->cuLaunchKernel = (PFN_cuLaunchKernel)GetProcAddress(c, "cuLaunchKernel");
        L->nvrtcCreateProgram = (PFN_nvrtcCreateProgram)GetProcAddress(n, "nvrtcCreateProgram");
        L->nvrtcCompileProgram = (PFN_nvrtcCompileProgram)GetProcAddress(n, "nvrtcCompileProgram");
        L->nvrtcGetPTXSize = (PFN_nvrtcGetPTXSize)GetProcAddress(n, "nvrtcGetPTXSize");
        L->nvrtcGetPTX = (PFN_nvrtcGetPTX)GetProcAddress(n, "nvrtcGetPTX");
        L->nvrtcGetProgramLogSize = (PFN_nvrtcGetProgramLogSize)GetProcAddress(n, "nvrtcGetProgramLogSize");
        L->nvrtcGetProgramLog = (PFN_nvrtcGetProgramLog)GetProcAddress(n, "nvrtcGetProgramLog");
        L->nvrtcDestroyProgram = (PFN_nvrtcDestroyProgram)GetProcAddress(n, "nvrtcDestroyProgram");
        L->ok = L->cuCtxGetCurrent && L->cuCtxGetDevice && L->cuDeviceGetAttribute &&
                L->cuModuleLoadDataEx && L->cuModuleGetFunction && L->cuMemAlloc_v2 &&
                L->cuMemFree_v2 && L->cuMemcpyHtoD_v2 && L->cuMemcpyHtoDAsync_v2 &&
                L->cuMemcpyDtoHAsync_v2 && L->cuMemsetD32Async && L->cuStreamSynchronize &&
                L->cuLaunchKernel && L->nvrtcCreateProgram && L->nvrtcCompileProgram &&
                L->nvrtcGetPTXSize && L->nvrtcGetPTX && L->nvrtcGetProgramLogSize &&
                L->nvrtcGetProgramLog && L->nvrtcDestroyProgram;
    });
    return inst;
}

static const char* kCudaSource = R"CUDA(
extern "C" {

// Kernel 1a: Extract mask & compute Pass-1 vertical distance g (uint16_t) in ROW-MAJOR [y * PW + x] (100% COALESCED!)
__global__ void pass1_cols_coalesced(
    const char* __restrict__ src_bytes,
    int src_row_bytes,
    int W, int H,
    int pad, int PW, int PH,
    int invert_mask,
    int virtual_zero_border,
    int T_cap,
    unsigned short* __restrict__ g,
    unsigned int* __restrict__ flags)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= PW) return;

    int sx = x - pad;
    bool in_x = (sx >= 0 && sx < W);
    unsigned int local_has_one = 0;
    unsigned int local_has_zero = 0;

    int d = virtual_zero_border ? 0 : T_cap;

    // Top-down
    for (int y = 0; y < PH; ++y) {
        int sy = y - pad;
        int m = 0;
        if (in_x && sy >= 0 && sy < H) {
            const float* srowf = reinterpret_cast<const float*>(src_bytes + (long long)sy * src_row_bytes);
            float a = srowf[(size_t)sx * 4 + 3];
            m = (a > (1.5f / 255.0f)) ? 1 : 0;
        }
        if (m) local_has_one = 1; else local_has_zero = 1;
        int eff_m = invert_mask ? (1 - m) : m;
        if (eff_m == 0) {
            d = 0;
        } else {
            if (d < T_cap) ++d;
        }
        g[(size_t)y * PW + x] = (unsigned short)d;
    }

    // Bottom-up
    d = virtual_zero_border ? 0 : T_cap;
    for (int y = PH - 1; y >= 0; --y) {
        int cur = (int)g[(size_t)y * PW + x];
        if (cur == 0) {
            d = 0;
        } else {
            if (d < T_cap) ++d;
            if (d < cur) g[(size_t)y * PW + x] = (unsigned short)d;
        }
    }

    if (virtual_zero_border && pad == 0) {
        local_has_zero = 1;
    }
    if (local_has_one) atomicOr(&flags[0], 1u);
    if (local_has_zero) atomicOr(&flags[1], 1u);
}

// Kernel 1b: 32x32 shared-memory tiled transpose uint16_t [PH x PW] -> [PW x PH]
__global__ void transpose_u16(
    const unsigned short* __restrict__ in,
    unsigned short* __restrict__ out,
    int PW, int PH)
{
    __shared__ unsigned short tile[32][33];
    int x = blockIdx.x * 32 + threadIdx.x;
    int y = blockIdx.y * 32 + threadIdx.y;
    if (x < PW && y < PH) {
        tile[threadIdx.y][threadIdx.x] = in[(size_t)y * PW + x];
    }
    __syncthreads();
    int ox = blockIdx.y * 32 + threadIdx.x;
    int oy = blockIdx.x * 32 + threadIdx.y;
    if (ox < PH && oy < PW) {
        out[(size_t)oy * PH + ox] = tile[threadIdx.x][threadIdx.y];
    }
}

// Kernel 2b: 32x32 shared-memory tiled transpose float [PW x PH] -> [PH x PW]
__global__ void transpose_f32(
    const float* __restrict__ in,
    float* __restrict__ out,
    int PH, int PW)
{
    __shared__ float tile[32][33];
    int x = blockIdx.x * 32 + threadIdx.x;
    int y = blockIdx.y * 32 + threadIdx.y;
    if (x < PH && y < PW) {
        tile[threadIdx.y][threadIdx.x] = in[(size_t)y * PH + x];
    }
    __syncthreads();
    int ox = blockIdx.y * 32 + threadIdx.x;
    int oy = blockIdx.x * 32 + threadIdx.y;
    if (ox < PW && oy < PH) {
        out[(size_t)oy * PW + ox] = tile[threadIdx.x][threadIdx.y];
    }
}

// Kernel 2: Exact Meijster Pass-2 along rows (1 thread per row y in [0, PH)).
// Reads g_T[x * PH + y] (100% coalesced across warps!)
// Uses scratch v_T, t_T, gsq_T in transposed layout [k * PH + y] (100% coalesced!).
// Writes clamped distance (or 0/1 for constant) to dist_out[y * PW + x] (or dist_T[x * PH + y]).
// Updates atomicMax on *raw_max_bits (IEEE-754 non-negative float bits).
__device__ __forceinline__ int floor_div_i64(long long num, long long den) {
    return (int)((num >= 0) ? (num / den) : ((num - den + 1) / den));
}

__global__ void pass2_rows_exact(
    const unsigned short* __restrict__ g_T,
    int PW, int PH,
    int virtual_zero_border,
    int threshold,
    int T_cap,
    int is_constant,
    int* __restrict__ v_T,
    int* __restrict__ t_T,
    int* __restrict__ gsq_T,
    float* __restrict__ dist_out,
    unsigned int* __restrict__ raw_max_bits)
{
    int y = blockIdx.x * blockDim.x + threadIdx.x;
    if (y >= PH) return;

    const float T_f = is_constant ? (float)threshold : (threshold > 1 ? (float)threshold : 1.0f);
    const long long T_sq = is_constant ? ((long long)threshold * threshold)
                                       : ((long long)(threshold > 1 ? threshold : 1) * (threshold > 1 ? threshold : 1));
    const size_t stride = (size_t)PH;

    int hull = 0;

    auto push_parabola = [&](int q, int gq_sq) {
        long long fq = (long long)q * q + gq_sq;
        while (hull > 0) {
            int i = v_T[(size_t)(hull - 1) * stride + y];
            int gi_sq = gsq_T[(size_t)(hull - 1) * stride + y];
            long long fi = (long long)i * i + gi_sq;
            int t_new = 1 + floor_div_i64(fq - fi, 2LL * (q - i));
            if (t_new <= t_T[(size_t)(hull - 1) * stride + y]) {
                --hull;
            } else {
                v_T[(size_t)hull * stride + y] = q;
                gsq_T[(size_t)hull * stride + y] = gq_sq;
                t_T[(size_t)hull * stride + y] = t_new;
                ++hull;
                return;
            }
        }
        v_T[(size_t)0 * stride + y] = q;
        gsq_T[(size_t)0 * stride + y] = gq_sq;
        t_T[(size_t)0 * stride + y] = -1000000000;
        hull = 1;
    };

    if (virtual_zero_border) {
        push_parabola(-1, 0);
    }

    for (int q = 0; q < PW; ++q) {
        int gq = (int)g_T[(size_t)q * stride + y];
        if (gq < T_cap) {
            push_parabola(q, gq * gq);
        }
    }

    if (virtual_zero_border) {
        push_parabola(PW, 0);
    }

    if (hull == 0) {
        float fill_val = is_constant ? 1.0f : T_f;
        for (int x = 0; x < PW; ++x) dist_out[(size_t)x * stride + y] = fill_val;
        if (!is_constant) atomicMax(raw_max_bits, __float_as_uint(T_f));
        return;
    }

    int k = 0;
    float local_max = 0.0f;
    for (int x = 0; x < PW; ++x) {
        while (k + 1 < hull && t_T[(size_t)(k + 1) * stride + y] <= x) {
            ++k;
        }
        int vk = v_T[(size_t)k * stride + y];
        int gsqk = gsq_T[(size_t)k * stride + y];
        long long dx = (long long)(x - vk);
        long long sq = dx * dx + gsqk;
        float val;
        if (is_constant) {
            val = (sq > T_sq) ? 1.0f : 0.0f;
        } else {
            if (sq == 0) {
                val = 0.0f;
            } else if (sq >= T_sq) {
                val = T_f;
            } else {
                val = sqrtf((float)sq);
            }
            if (val > local_max) local_max = val;
        }
        dist_out[(size_t)x * stride + y] = val;
    }

    if (!is_constant && local_max > 0.0f) {
        atomicMax(raw_max_bits, __float_as_uint(local_max));
    }
}

// Kernel 3: Normalize single field (or merge inside & outside for BOTH) + optional constant binarize
__global__ void normalize_field(
    float* __restrict__ X,
    const unsigned int* __restrict__ raw_max_bits,
    int N,
    int is_constant,
    int binarize_for_blur)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float v = X[idx];
    if (!is_constant) {
        float rm = __uint_as_float(*raw_max_bits);
        v = (rm > 0.0f) ? (v / rm) : 0.0f;
    }
    if (binarize_for_blur) {
        v = (v >= 1.0f) ? 1.0f : 0.0f;
    }
    X[idx] = v;
}

__global__ void normalize_merge_both(
    float* __restrict__ Xin,
    const float* __restrict__ Xout,
    const unsigned int* __restrict__ rm_in_bits,
    const unsigned int* __restrict__ rm_out_bits,
    int N,
    int is_constant,
    int binarize_for_blur)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float a = Xin[idx];
    float b = Xout[idx];
    if (!is_constant) {
        float rmi = __uint_as_float(*rm_in_bits);
        float rmo = __uint_as_float(*rm_out_bits);
        a = (rmi > 0.0f) ? (a / rmi) : 0.0f;
        b = (rmo > 0.0f) ? (b / rmo) : 0.0f;
    }
    float v = (a > b) ? a : b;
    if (binarize_for_blur) {
        v = (v >= 1.0f) ? 1.0f : 0.0f;
    }
    Xin[idx] = v;
}

// Kernel 4a/4b: Box Blur (replicated border, 2D separable, FP32 fast)
__global__ void box_blur_h(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int PW, int PH, int bs)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= PW || y >= PH) return;
    const float* row = src + (size_t)y * PW;
    float sum = 0.0f;
    for (int kx = -bs; kx <= bs; ++kx) {
        int xx = x + kx;
        if (xx < 0) xx = 0; else if (xx >= PW) xx = PW - 1;
        sum += row[xx];
    }
    dst[(size_t)y * PW + x] = sum / (float)(2 * bs + 1);
}

__global__ void box_blur_v(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int PW, int PH, int bs)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= PW || y >= PH) return;
    float sum = 0.0f;
    for (int ky = -bs; ky <= bs; ++ky) {
        int yy = y + ky;
        if (yy < 0) yy = 0; else if (yy >= PH) yy = PH - 1;
        sum += src[(size_t)yy * PW + x];
    }
    dst[(size_t)y * PW + x] = sum / (float)(2 * bs + 1);
}

// Kernel 4c/4d: Gaussian Blur (replicated border, 2D separable)
__global__ void gauss_blur_h(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const float* __restrict__ ker,
    int PW, int PH, int bs)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= PW || y >= PH) return;
    const float* row = src + (size_t)y * PW;
    float sum = row[x] * ker[bs];
    for (int d = 1; d <= bs; ++d) {
        int xl = x - d; if (xl < 0) xl = 0;
        int xr = x + d; if (xr >= PW) xr = PW - 1;
        sum += (row[xl] + row[xr]) * ker[bs + d];
    }
    dst[(size_t)y * PW + x] = sum;
}

__global__ void gauss_blur_v(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const float* __restrict__ ker,
    int PW, int PH, int bs)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= PW || y >= PH) return;
    float sum = src[(size_t)y * PW + x] * ker[bs];
    for (int d = 1; d <= bs; ++d) {
        int yu = y - d; if (yu < 0) yu = 0;
        int yd = y + d; if (yd >= PH) yd = PH - 1;
        sum += (src[(size_t)yu * PW + x] + src[(size_t)yd * PW + x]) * ker[bs + d];
    }
    dst[(size_t)y * PW + x] = sum;
}

// Kernel 5: Fused crop + invert + interpolation + compose directly into Resolve GPU dst RGBA
__global__ void compose_rgba(
    const char* __restrict__ src_bytes,
    int src_row_bytes,
    int src_x1, int src_y1,
    const float* __restrict__ Xfield,
    int PW, int pad,
    char* __restrict__ dst_bytes,
    int dst_row_bytes,
    int dst_x1, int dst_y1,
    int x_lo, int y_lo, int cols, int rows,
    int src_w, int src_h,
    int unpremul_src,
    int invert,
    int in_out,
    int render_mode,
    int use_bg_color,
    float grad_r, float grad_g, float grad_b,
    float bg_r, float bg_g, float bg_b,
    int interp_mode,
    float power,
    int blur_active,
    const unsigned int* __restrict__ flags)
{
    int x = x_lo + blockIdx.x * blockDim.x + threadIdx.x;
    int y = y_lo + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= x_lo + cols || y >= y_lo + rows) return;
    int sx = x - src_x1;
    int sy = y - src_y1;
    if (sx < 0 || sx >= src_w || sy < 0 || sy >= src_h) return;

    bool degenerate = !(flags[0] && flags[1]);
    const float* src_px = reinterpret_cast<const float*>(src_bytes + (long long)sy * src_row_bytes) + (size_t)sx * 4;
    float* dst_px = reinterpret_cast<float*>(dst_bytes + (long long)(y - dst_y1) * dst_row_bytes) + (size_t)(x - dst_x1) * 4;

    if (degenerate) {
        if (use_bg_color) {
            dst_px[0] = bg_r;
            dst_px[1] = bg_g;
            dst_px[2] = bg_b;
            dst_px[3] = 1.0f;
        } else {
            dst_px[0] = 0.0f;
            dst_px[1] = 0.0f;
            dst_px[2] = 0.0f;
            dst_px[3] = 0.0f;
        }
        return;
    }

    float xv = Xfield[(size_t)(sy + pad) * PW + (sx + pad)];
    if (!invert) xv = 1.0f - xv;

    if (interp_mode == 0) { // CONSTANT
        if (!blur_active) xv = (xv > 0.0f) ? 1.0f : 0.0f;
    } else if (interp_mode == 2) { // SPHERE
        double xd = (double)xv;
        double om = 1.0 - xd;
        double v = 1.0 - om * om;
        xv = (float)sqrt(v > 0.0 ? v : 0.0);
    } else if (interp_mode == 3) { // POWER
        if (power != 1.0f) {
            xv = (xv <= 0.0f) ? 0.0f : ((xv >= 1.0f) ? 1.0f : powf(xv, power));
        }
    }

    float src_r = src_px[0];
    float src_g = src_px[1];
    float src_b = src_px[2];
    float src_a = src_px[3];
    if (unpremul_src) {
        src_r *= src_a;
        src_g *= src_a;
        src_b *= src_a;
    }

    float d_alpha;
    if (in_out == 0) d_alpha = src_a;
    else if (in_out == 1) { d_alpha = 1.0f - src_a; if (d_alpha < 0.0f) d_alpha = 0.0f; if (d_alpha > 1.0f) d_alpha = 1.0f; }
    else d_alpha = 1.0f;

    float fg_r, fg_g, fg_b;
    if (render_mode == 0) {
        fg_r = grad_r; fg_g = grad_g; fg_b = grad_b;
    } else {
        if (src_a > 0.0f) {
            float inv_a = 1.0f / src_a;
            fg_r = fminf(fmaxf(src_r * inv_a, 0.0f), 1.0f);
            fg_g = fminf(fmaxf(src_g * inv_a, 0.0f), 1.0f);
            fg_b = fminf(fmaxf(src_b * inv_a, 0.0f), 1.0f);
        } else {
            fg_r = fg_g = fg_b = 0.0f;
        }
    }

    float out_a, out_r, out_g, out_b;
    if (use_bg_color) {
        out_a = d_alpha;
        float omx = 1.0f - xv;
        out_r = (omx * bg_r + xv * fg_r) * out_a;
        out_g = (omx * bg_g + xv * fg_g) * out_a;
        out_b = (omx * bg_b + xv * fg_b) * out_a;
    } else {
        out_a = d_alpha * xv;
        out_r = fg_r * out_a;
        out_g = fg_g * out_a;
        out_b = fg_b * out_a;
    }

    dst_px[0] = out_r;
    dst_px[1] = out_g;
    dst_px[2] = out_b;
    dst_px[3] = out_a;
}

} // extern "C"
)CUDA";

// ---- Per-context / per-stream caches (never destroyed) ----
struct ScratchSlot {
    std::mutex mutex;
    CUdeviceptr d_g = 0, d_gT = 0, d_vT = 0, d_tT = 0, d_gsqT = 0;
    CUdeviceptr d_X1 = 0, d_X2 = 0, d_XT = 0, d_flags = 0, d_ker = 0;
    size_t cap_pix = 0;
    size_t cap_hull = 0;
    bool alloc_failed = false;
    int last_gauss_bs = -1;
    std::vector<float> ker_host;
};

enum KernelIdx { K_PASS1 = 0, K_TRANS_U16, K_TRANS_F32, K_PASS2, K_NORM, K_NORM_BOTH,
                 K_BOX_H, K_BOX_V, K_GAUSS_H, K_GAUSS_V, K_COMPOSE, K_COUNT };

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
    static GlobalState* g = new GlobalState(); // leaked intentionally
    return g;
}

CtxState* get_ctx_state(Loader* L, CUcontext ctx, CUdevice dev) {
    GlobalState* G = global_state();
    std::lock_guard<std::mutex> lock(G->mutex);
    auto it = G->by_ctx.find(ctx);
    if (it != G->by_ctx.end()) return it->second;
    CtxState* st = new CtxState(); // leaked intentionally
    G->by_ctx[ctx] = st;

    int maj = 0, min = 0;
    if (L->cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev) != CUDA_SUCCESS ||
        L->cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev) != CUDA_SUCCESS) {
        st->broken = true;
        return st;
    }
    nvrtcProgram prog = nullptr;
    if (L->nvrtcCreateProgram(&prog, kCudaSource, "dg.cu", 0, nullptr, nullptr) != NVRTC_SUCCESS || !prog) {
        st->broken = true;
        return st;
    }
    char arch_opt[64];
    std::snprintf(arch_opt, sizeof(arch_opt), "--gpu-architecture=compute_%d%d", maj, min);
    const char* opts[] = {arch_opt};
    nvrtcResult nr = L->nvrtcCompileProgram(prog, 1, opts);
    size_t ptx_size = 0;
    if (nr == NVRTC_SUCCESS) nr = L->nvrtcGetPTXSize(prog, &ptx_size);
    std::vector<char> ptx(ptx_size);
    if (nr == NVRTC_SUCCESS && ptx_size > 0) nr = L->nvrtcGetPTX(prog, ptx.data());
    L->nvrtcDestroyProgram(&prog);
    if (nr != NVRTC_SUCCESS || ptx_size == 0) {
        st->broken = true;
        return st;
    }
    if (L->cuModuleLoadDataEx(&st->module, ptx.data(), 0, nullptr, nullptr) != CUDA_SUCCESS || !st->module) {
        st->broken = true;
        return st;
    }
    static const char* kNames[K_COUNT] = {
        "pass1_cols_coalesced", "transpose_u16", "transpose_f32", "pass2_rows_exact",
        "normalize_field", "normalize_merge_both", "box_blur_h", "box_blur_v",
        "gauss_blur_h", "gauss_blur_v", "compose_rgba"};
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
    ScratchSlot* slot = new ScratchSlot(); // leaked intentionally
    st->slots[stream] = slot;
    if (L->cuMemAlloc_v2(&slot->d_flags, 16) != CUDA_SUCCESS) slot->alloc_failed = true;
    if (L->cuMemAlloc_v2(&slot->d_ker, 8193 * sizeof(float)) != CUDA_SUCCESS) slot->alloc_failed = true;
    return slot;
}

// Grow scratch buffers if needed. Returns false on allocation failure (old
// buffers left intact). Synchronizes the stream first when freeing old
// buffers that queued kernels may still reference.
bool ensure_scratch(Loader* L, ScratchSlot* slot, CUstream stream, size_t pix, size_t hull) {
    const bool need_pix = pix > slot->cap_pix;
    const bool need_hull = hull > slot->cap_hull;
    if (!need_pix && !need_hull) return true;
    if (slot->d_g || slot->d_vT) {
        if (L->cuStreamSynchronize(stream) != CUDA_SUCCESS) return false;
    }
    if (need_pix) {
        CUdeviceptr ng = 0, ngT = 0, nx1 = 0, nx2 = 0, nxT = 0;
        bool ok = L->cuMemAlloc_v2(&ng, pix * sizeof(unsigned short)) == CUDA_SUCCESS &&
                  L->cuMemAlloc_v2(&ngT, pix * sizeof(unsigned short)) == CUDA_SUCCESS &&
                  L->cuMemAlloc_v2(&nx1, pix * sizeof(float)) == CUDA_SUCCESS &&
                  L->cuMemAlloc_v2(&nx2, pix * sizeof(float)) == CUDA_SUCCESS &&
                  L->cuMemAlloc_v2(&nxT, pix * sizeof(float)) == CUDA_SUCCESS;
        if (!ok) {
            if (ng) L->cuMemFree_v2(ng);
            if (ngT) L->cuMemFree_v2(ngT);
            if (nx1) L->cuMemFree_v2(nx1);
            if (nx2) L->cuMemFree_v2(nx2);
            if (nxT) L->cuMemFree_v2(nxT);
            return false;
        }
        if (slot->d_g) { L->cuMemFree_v2(slot->d_g); L->cuMemFree_v2(slot->d_gT); }
        if (slot->d_X1) { L->cuMemFree_v2(slot->d_X1); L->cuMemFree_v2(slot->d_X2); L->cuMemFree_v2(slot->d_XT); }
        slot->d_g = ng; slot->d_gT = ngT; slot->d_X1 = nx1; slot->d_X2 = nx2; slot->d_XT = nxT;
        slot->cap_pix = pix;
    }
    if (need_hull) {
        CUdeviceptr nv = 0, nt = 0, ngsq = 0;
        bool ok = L->cuMemAlloc_v2(&nv, hull * sizeof(int)) == CUDA_SUCCESS &&
                  L->cuMemAlloc_v2(&nt, hull * sizeof(int)) == CUDA_SUCCESS &&
                  L->cuMemAlloc_v2(&ngsq, hull * sizeof(int)) == CUDA_SUCCESS;
        if (!ok) {
            if (nv) L->cuMemFree_v2(nv);
            if (nt) L->cuMemFree_v2(nt);
            if (ngsq) L->cuMemFree_v2(ngsq);
            return false;
        }
        if (slot->d_vT) { L->cuMemFree_v2(slot->d_vT); L->cuMemFree_v2(slot->d_tT); L->cuMemFree_v2(slot->d_gsqT); }
        slot->d_vT = nv; slot->d_tT = nt; slot->d_gsqT = ngsq;
        slot->cap_hull = hull;
    }
    return true;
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

bool render_cuda(
    void* cuda_stream,
    const void* src_dev_ptr, int src_row_bytes, int src_x1, int src_y1, int src_w, int src_h,
    void* dst_dev_ptr, int dst_row_bytes, int dst_x1, int dst_y1, int dst_w, int dst_h,
    int rw_x1, int rw_y1, int rw_x2, int rw_y2,
    bool unpremul_src,
    const Params& p) {
    Loader* L = loader();
    if (!L->ok) return false;
    if (!src_dev_ptr || !dst_dev_ptr) return false;
    if (src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) return false;
    if (src_row_bytes == 0 || dst_row_bytes == 0) return false;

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

    const bool blur_active = (p.blur_mode != BLUR_NONE) && (p.blur_size > 0);
    const bool is_const = (p.interp_mode == INTERP_CONSTANT);
    if (is_const && p.inside_threshold < 0 && p.in_out != IN_OUT_OUTSIDE) return false;
    if (is_const && p.outside_threshold < 0 && p.in_out != IN_OUT_INSIDE) return false;

    // Padding scheme (exact vs CPU contract; see Slice 1 virtual-boundary proof).
    int pad = 0;
    bool virtual_zero = false;
    if (p.use_padding) {
        if (p.in_out == IN_OUT_INSIDE && !blur_active) {
            pad = 0;
            virtual_zero = true;
        } else if (p.in_out == IN_OUT_INSIDE && blur_active) {
            pad = std::max(1, (int)std::llround((double)p.blur_size));
            if (pad > 4096) return false;
        } else {
            int maxt = std::max(p.inside_threshold, p.outside_threshold);
            int bs0 = (p.blur_mode != BLUR_NONE) ? p.blur_size : 0;
            pad = maxt + bs0 + 1;
            if (pad < 0) pad = 0;
            if (pad > 4096) pad = 4096;
        }
    }
    const int64_t PW64 = (int64_t)src_w + 2LL * pad;
    const int64_t PH64 = (int64_t)src_h + 2LL * pad;
    if (PW64 <= 0 || PH64 <= 0 || PW64 > 0x3fffffffLL || PH64 > 0x3fffffffLL) return false;
    int PW = (int)PW64, PH = (int)PH64;
    const size_t N = (size_t)PW * (size_t)PH;
    if (N > 0x7fffffffULL) return false;
    const size_t hull_n = (size_t)(PW + 2) * (size_t)PH;

    auto tcap_for = [&](int threshold) -> int {
        return is_const ? (std::max(threshold, 0) + 1) : (std::max(threshold, 1) + 1);
    };
    const int tcap_in = tcap_for(p.inside_threshold);
    const int tcap_out = tcap_for(p.outside_threshold);
    if ((p.in_out != IN_OUT_OUTSIDE && tcap_in >= 65535) ||
        (p.in_out != IN_OUT_INSIDE && tcap_out >= 65535)) return false;

    if (!ensure_scratch(L, slot, stream, N, hull_n)) return false;

    const char* src_bytes = (const char*)src_dev_ptr;
    char* dst_bytes = (char*)dst_dev_ptr;
    int src_rb = src_row_bytes;
    int dst_rb = dst_row_bytes;
    CUdeviceptr d_src = (CUdeviceptr)src_dev_ptr;
    CUdeviceptr d_dst = (CUdeviceptr)dst_dev_ptr;
    if (L->cuMemsetD32Async(slot->d_flags, 0, 4, stream) != CUDA_SUCCESS) return false;

    int vz = virtual_zero ? 1 : 0;
    int is_const_i = is_const ? 1 : 0;
    int bin_blur = (blur_active && is_const) ? 1 : 0;
    int Ni = (int)N;
    CUdeviceptr d_rm_in = slot->d_flags + 8;
    CUdeviceptr d_rm_out = slot->d_flags + 12;

    auto launch = [&](int idx, unsigned gx, unsigned gy, unsigned gz,
                      unsigned bx, unsigned by, unsigned bz, void** args) -> bool {
        CUresult lr = L->cuLaunchKernel(st->fn[idx], gx, gy, gz, bx, by, bz, 0, stream, args, nullptr);
        return lr == CUDA_SUCCESS;
    };

    auto run_edt = [&](int invert_mask, int thresh, CUdeviceptr d_out, CUdeviceptr d_rm) -> bool {
        int t_cap = tcap_for(thresh);
        void* a1[] = {(void*)&src_bytes, &src_rb, &src_w, &src_h, &pad, &PW, &PH,
                      &invert_mask, (void*)&vz, &t_cap, &slot->d_g, &slot->d_flags};
        if (!launch(K_PASS1, (unsigned)((PW + 127) / 128), 1, 1, 128, 1, 1, a1)) return false;
        void* at1[] = {&slot->d_g, &slot->d_gT, &PW, &PH};
        if (!launch(K_TRANS_U16, (unsigned)((PW + 31) / 32), (unsigned)((PH + 31) / 32), 1, 32, 32, 1, at1)) return false;
        void* a2[] = {&slot->d_gT, &PW, &PH, (void*)&vz, &thresh, &t_cap, &is_const_i,
                      &slot->d_vT, &slot->d_tT, &slot->d_gsqT, &slot->d_XT, &d_rm};
        if (!launch(K_PASS2, (unsigned)((PH + 127) / 128), 1, 1, 128, 1, 1, a2)) return false;
        void* at2[] = {&slot->d_XT, &d_out, &PH, &PW};
        if (!launch(K_TRANS_F32, (unsigned)((PH + 31) / 32), (unsigned)((PW + 31) / 32), 1, 32, 32, 1, at2)) return false;
        return true;
    };

    const unsigned norm_blocks = (unsigned)((Ni + 255) / 256);
    if (p.in_out == IN_OUT_INSIDE) {
        if (!run_edt(0, p.inside_threshold, slot->d_X1, d_rm_in)) return false;
        void* an[] = {&slot->d_X1, &d_rm_in, &Ni, &is_const_i, &bin_blur};
        if (!launch(K_NORM, norm_blocks, 1, 1, 256, 1, 1, an)) return false;
    } else if (p.in_out == IN_OUT_OUTSIDE) {
        if (!run_edt(1, p.outside_threshold, slot->d_X1, d_rm_out)) return false;
        void* an[] = {&slot->d_X1, &d_rm_out, &Ni, &is_const_i, &bin_blur};
        if (!launch(K_NORM, norm_blocks, 1, 1, 256, 1, 1, an)) return false;
    } else {
        if (!run_edt(0, p.inside_threshold, slot->d_X1, d_rm_in)) return false;
        if (!run_edt(1, p.outside_threshold, slot->d_X2, d_rm_out)) return false;
        void* an[] = {&slot->d_X1, &slot->d_X2, &d_rm_in, &d_rm_out, &Ni, &is_const_i, &bin_blur};
        if (!launch(K_NORM_BOTH, norm_blocks, 1, 1, 256, 1, 1, an)) return false;
    }

    if (blur_active) {
        int bs = std::max(1, (int)std::llround((double)p.blur_size));
        if (bs > 4096) return false;
        const unsigned gx = (unsigned)((PW + 15) / 16), gy = (unsigned)((PH + 15) / 16);
        if (p.blur_mode == BLUR_NO_SCALE) {
            void* ah[] = {&slot->d_X1, &slot->d_X2, &PW, &PH, &bs};
            if (!launch(K_BOX_H, gx, gy, 1, 16, 16, 1, ah)) return false;
            void* av[] = {&slot->d_X2, &slot->d_X1, &PW, &PH, &bs};
            if (!launch(K_BOX_V, gx, gy, 1, 16, 16, 1, av)) return false;
        } else {
            if (bs != slot->last_gauss_bs) {
                const int ksize = 2 * bs + 1;
                const double sigma = 0.3 * ((ksize - 1) * 0.5 - 1.0) + 0.8;
                slot->ker_host.assign((size_t)ksize, 0.0f);
                double sumk = 0.0;
                for (int i = 0; i < ksize; ++i) {
                    int d = i - bs;
                    double v = std::exp(-(double)d * (double)d / (2.0 * sigma * sigma));
                    slot->ker_host[(size_t)i] = (float)v;
                    sumk += v;
                }
                for (int i = 0; i < ksize; ++i) slot->ker_host[(size_t)i] /= (float)sumk;
                if (L->cuMemcpyHtoD_v2(slot->d_ker, slot->ker_host.data(), (size_t)ksize * sizeof(float)) != CUDA_SUCCESS)
                    return false;
                slot->last_gauss_bs = bs;
            }
            void* ah[] = {&slot->d_X1, &slot->d_X2, &slot->d_ker, &PW, &PH, &bs};
            if (!launch(K_GAUSS_H, gx, gy, 1, 16, 16, 1, ah)) return false;
            void* av[] = {&slot->d_X2, &slot->d_X1, &slot->d_ker, &PW, &PH, &bs};
            if (!launch(K_GAUSS_V, gx, gy, 1, 16, 16, 1, av)) return false;
        }
    }

    // Compose only over renderWindow ∩ dstBounds.
    int x_lo = std::max(dst_x1, rw_x1); const int x_hi = std::min(dst_x1 + dst_w, rw_x2);
    int y_lo = std::max(dst_y1, rw_y1); const int y_hi = std::min(dst_y1 + dst_h, rw_y2);
    if (x_hi <= x_lo || y_hi <= y_lo) return true;
    int cols = x_hi - x_lo; int rows = y_hi - y_lo;
    int unpremul = unpremul_src ? 1 : 0;
    int inv = p.invert ? 1 : 0;
    int io = (int)p.in_out;
    int rm = (int)p.render_mode;
    int ubg = p.use_bg_color ? 1 : 0;
    float gr = p.grad_color[0], gg = p.grad_color[1], gb = p.grad_color[2];
    float br = p.bg_color[0], bgc = p.bg_color[1], bb = p.bg_color[2];
    int im = (int)p.interp_mode;
    float pwf = p.power;
    int ba = blur_active ? 1 : 0;
    void* ac[] = {
        (void*)&src_bytes, &src_rb, &src_x1, &src_y1,
        &slot->d_X1, &PW, &pad,
        (void*)&dst_bytes, &dst_rb, &dst_x1, &dst_y1,
        &x_lo, &y_lo, &cols, &rows, &src_w, &src_h,
        &unpremul, &inv, &io, &rm, &ubg, &gr, &gg, &gb, &br, &bgc, &bb, &im, &pwf, &ba, &slot->d_flags};
    (void)d_src; (void)d_dst;
    if (!launch(K_COMPOSE, (unsigned)((cols + 15) / 16), (unsigned)((rows + 15) / 16), 1, 16, 16, 1, ac)) return false;
    return true;
}

} // namespace dg
