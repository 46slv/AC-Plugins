// Dynamic CUDA Driver + NVRTC runtime (see ofx_cuda_runtime.h). Adapted
// from the proven zero-toolkit backend in DistanceGradation-ofx. All
// singletons are leaked intentionally (exit-safe).
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include "ofx_cuda_runtime.h"

#include <algorithm>
#include <cstdio>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace animecomp {
namespace ofx {
namespace cuda {
namespace {

// ---- Minimal CUDA Driver API types (loaded dynamically) ----
typedef int CUresult;
typedef int CUdevice;
typedef void* CUcontext;
typedef void* CUmodule;
typedef void* CUfunction;
typedef void* CUstream;
typedef unsigned long long CUdeviceptr;
const CUresult CUDA_SUCCESS = 0;
const int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75;
const int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76;

typedef CUresult(__stdcall* PFN_cuCtxGetCurrent)(CUcontext*);
typedef CUresult(__stdcall* PFN_cuCtxGetDevice)(CUdevice*);
typedef CUresult(__stdcall* PFN_cuCtxSetCurrent)(CUcontext);
typedef CUresult(__stdcall* PFN_cuDeviceGetAttribute)(int*, int, CUdevice);
typedef CUresult(__stdcall* PFN_cuModuleLoadDataEx)(CUmodule*, const void*, unsigned int, int*, void**);
typedef CUresult(__stdcall* PFN_cuModuleGetFunction)(CUfunction*, CUmodule, const char*);
typedef CUresult(__stdcall* PFN_cuMemAlloc_v2)(CUdeviceptr*, size_t);
typedef CUresult(__stdcall* PFN_cuMemFree_v2)(CUdeviceptr);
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
const nvrtcResult NVRTC_SUCCESS = 0;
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
    PFN_cuCtxSetCurrent cuCtxSetCurrent = nullptr; // optional
    PFN_cuDeviceGetAttribute cuDeviceGetAttribute = nullptr;
    PFN_cuModuleLoadDataEx cuModuleLoadDataEx = nullptr;
    PFN_cuModuleGetFunction cuModuleGetFunction = nullptr;
    PFN_cuMemAlloc_v2 cuMemAlloc_v2 = nullptr;
    PFN_cuMemFree_v2 cuMemFree_v2 = nullptr;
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
                // Full-path load: NVRTC then finds its sibling builtins DLL.
                if (HMODULE h = LoadLibraryA((dir + n).c_str())) return h;
            }
        }
    }
    // 3) Standard search path.
    for (const char* n : kNames) {
        if (HMODULE h = LoadLibraryA(n)) return h;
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
        L->cuCtxSetCurrent = (PFN_cuCtxSetCurrent)GetProcAddress(c, "cuCtxSetCurrent");
        L->cuDeviceGetAttribute = (PFN_cuDeviceGetAttribute)GetProcAddress(c, "cuDeviceGetAttribute");
        L->cuModuleLoadDataEx = (PFN_cuModuleLoadDataEx)GetProcAddress(c, "cuModuleLoadDataEx");
        L->cuModuleGetFunction = (PFN_cuModuleGetFunction)GetProcAddress(c, "cuModuleGetFunction");
        L->cuMemAlloc_v2 = (PFN_cuMemAlloc_v2)GetProcAddress(c, "cuMemAlloc_v2");
        L->cuMemFree_v2 = (PFN_cuMemFree_v2)GetProcAddress(c, "cuMemFree_v2");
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
                L->cuMemFree_v2 && L->cuMemcpyHtoDAsync_v2 && L->cuMemcpyDtoHAsync_v2 &&
                L->cuMemsetD32Async && L->cuStreamSynchronize && L->cuLaunchKernel &&
                L->nvrtcCreateProgram && L->nvrtcCompileProgram && L->nvrtcGetPTXSize &&
                L->nvrtcGetPTX && L->nvrtcGetProgramLogSize && L->nvrtcGetProgramLog &&
                L->nvrtcDestroyProgram;
    });
    return inst;
}

struct GlobalState {
    std::mutex mutex;
    // (ctx, key) -> compiled module; (ctx, stream, key) -> scratch slot.
    std::map<std::pair<void*, std::string>, CompiledModule*> modules;
    std::map<std::pair<void*, std::pair<void*, std::string>>, ScratchSlot*> slots;
};

GlobalState* global_state() {
    static GlobalState* g = new GlobalState(); // leaked intentionally
    return g;
}

} // namespace

bool is_available() { return loader()->ok; }

bool get_current_ctx_and_dev(void*& ctx, int& dev) {
    Loader* L = loader();
    ctx = nullptr;
    dev = -1;
    if (!L->ok) return false;
    CUcontext c = nullptr;
    if (L->cuCtxGetCurrent(&c) != CUDA_SUCCESS || !c) return false;
    CUdevice d = -1;
    if (L->cuCtxGetDevice(&d) != CUDA_SUCCESS || d < 0) return false;
    ctx = c;
    dev = (int)d;
    return true;
}

CompiledModule* get_or_compile(void* ctx, int dev, const char* key, const char* cuda_src,
                               const std::vector<const char*>& kernel_names) {
    Loader* L = loader();
    // Held across the first (slow) compile per (ctx,key) so concurrent
    // renders wait for the finished module instead of seeing a
    // half-built entry. Compilation touches no GlobalState, so no
    // re-entry deadlock is possible.
    static std::mutex compile_mutex;
    std::lock_guard<std::mutex> compile_lock(compile_mutex);
    GlobalState* G = global_state();
    {
        std::lock_guard<std::mutex> lock(G->mutex);
        auto mk = std::make_pair(ctx, std::string(key ? key : ""));
        auto it = G->modules.find(mk);
        if (it != G->modules.end()) return it->second;
        CompiledModule* fresh = new CompiledModule(); // cached below even on failure
        G->modules[mk] = fresh;
    }
    CompiledModule* mod = G->modules[std::make_pair(ctx, std::string(key ? key : ""))];
    if (!L->ok || !ctx || dev < 0 || !cuda_src) return mod;
    if (L->cuCtxSetCurrent) (void)L->cuCtxSetCurrent((CUcontext)ctx);

    int maj = 0, min = 0;
    if (L->cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, (CUdevice)dev) != CUDA_SUCCESS ||
        L->cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, (CUdevice)dev) != CUDA_SUCCESS) {
        return mod;
    }
    nvrtcProgram prog = nullptr;
    if (L->nvrtcCreateProgram(&prog, cuda_src, key ? key : "runtime.cu", 0, nullptr, nullptr) != NVRTC_SUCCESS || !prog) {
        return mod;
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
    if (nr != NVRTC_SUCCESS || ptx_size == 0) return mod;

    CUmodule module = nullptr;
    if (L->cuModuleLoadDataEx(&module, ptx.data(), 0, nullptr, nullptr) != CUDA_SUCCESS || !module) return mod;
    mod->module = module;
    mod->funcs.assign(kernel_names.size(), nullptr);
    for (size_t i = 0; i < kernel_names.size(); ++i) {
        CUfunction fn = nullptr;
        if (L->cuModuleGetFunction(&fn, module, kernel_names[i]) != CUDA_SUCCESS || !fn) {
            mod->funcs.clear();
            mod->module = nullptr;
            return mod;
        }
        mod->funcs[i] = fn;
    }
    mod->ok = true;
    return mod;
}

ScratchSlot* get_scratch_slot(void* ctx, void* stream, const char* key) {
    GlobalState* G = global_state();
    std::lock_guard<std::mutex> lock(G->mutex);
    auto mk = std::make_pair(ctx, std::make_pair(stream, std::string(key ? key : "")));
    auto it = G->slots.find(mk);
    if (it != G->slots.end()) return it->second;
    ScratchSlot* slot = new ScratchSlot(); // leaked intentionally
    G->slots[mk] = slot;
    return slot;
}

void* ensure_bytes(ScratchSlot& slot, void* stream, int idx, size_t bytes) {
    Loader* L = loader();
    if (!L->ok || idx < 0 || bytes == 0) return nullptr;
    std::lock_guard<std::recursive_mutex> lock(slot.mutex);
    if ((int)slot.bufs.size() <= idx) {
        slot.bufs.resize(size_t(idx) + 1, 0);
        slot.caps.resize(size_t(idx) + 1, 0);
    }
    if (slot.caps[size_t(idx)] >= bytes && slot.bufs[size_t(idx)] != 0) {
        return (void*)(uintptr_t)slot.bufs[size_t(idx)];
    }
    CUdeviceptr old = (CUdeviceptr)slot.bufs[size_t(idx)];
    if (old) {
        // Queued kernels on this stream may still reference the old buffer.
        if (L->cuStreamSynchronize((CUstream)stream) != CUDA_SUCCESS) return nullptr;
    }
    CUdeviceptr nb = 0;
    if (L->cuMemAlloc_v2(&nb, bytes) != CUDA_SUCCESS || !nb) {
        slot.alloc_failed = true; // old buffer (if any) left intact
        return nullptr;
    }
    if (old) (void)L->cuMemFree_v2(old);
    slot.bufs[size_t(idx)] = (unsigned long long)nb;
    slot.caps[size_t(idx)] = bytes;
    return (void*)(uintptr_t)nb;
}

bool launch(void* fn, unsigned gx, unsigned gy, unsigned gz,
            unsigned bx, unsigned by, unsigned bz, void* stream, void** args) {
    Loader* L = loader();
    if (!L->ok || !fn || !args) return false;
    return L->cuLaunchKernel((CUfunction)fn, gx, gy, gz, bx, by, bz, 0,
                             (CUstream)stream, args, nullptr) == CUDA_SUCCESS;
}

bool memcpy_dtoh_sync(void* host_dst, const void* dev_src, size_t bytes, void* stream) {
    Loader* L = loader();
    if (!L->ok || !host_dst || !dev_src || bytes == 0) return false;
    if (L->cuMemcpyDtoHAsync_v2(host_dst, (CUdeviceptr)dev_src, bytes, (CUstream)stream) != CUDA_SUCCESS) return false;
    return L->cuStreamSynchronize((CUstream)stream) == CUDA_SUCCESS;
}

bool memcpy_htod_sync(void* dev_dst, const void* host_src, size_t bytes, void* stream) {
    Loader* L = loader();
    if (!L->ok || !dev_dst || !host_src || bytes == 0) return false;
    if (L->cuMemcpyHtoDAsync_v2((CUdeviceptr)dev_dst, host_src, bytes, (CUstream)stream) != CUDA_SUCCESS) return false;
    return L->cuStreamSynchronize((CUstream)stream) == CUDA_SUCCESS;
}

bool memset_d32_async(void* dev_dst, unsigned int value, size_t count, void* stream) {
    Loader* L = loader();
    if (!L->ok || !dev_dst) return false;
    return L->cuMemsetD32Async((CUdeviceptr)dev_dst, value, count, (CUstream)stream) == CUDA_SUCCESS;
}

bool stream_synchronize(void* stream) {
    Loader* L = loader();
    if (!L->ok) return false;
    return L->cuStreamSynchronize((CUstream)stream) == CUDA_SUCCESS;
}

} // namespace cuda
} // namespace ofx
} // namespace animecomp
