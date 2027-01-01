#pragma once
// Reusable dynamic CUDA runtime for AC Suite OFX plugins.
//
// Loads nvcuda.dll (CUDA Driver API) and Resolve's nvrtc64_120_0.dll
// (NVRTC) at runtime: zero build-time CUDA Toolkit dependency. The host
// (Resolve / suite_bench) owns the CUDA context and stream; plugins only
// borrow the caller's current context/stream. All caches are heap-allocated
// singletons that are intentionally never destroyed, so no static
// destructor can run CUDA teardown while the host is exiting (exit-safe in
// Resolve).
#include <cstddef>
#include <mutex>
#include <vector>

namespace animecomp {
namespace ofx {
namespace cuda {

// True when nvcuda.dll + an NVRTC DLL loaded and every entry point resolved.
bool is_available();

// Borrow the host's current CUDA context/device. False when none is current.
bool get_current_ctx_and_dev(void*& ctx, int& dev);

struct CompiledModule {
    void* module = nullptr;              // CUmodule
    std::vector<void*> funcs;            // CUfunction, in caller-given order
    bool ok = false;
};

// Compile (once per (ctx, key), cached in an exit-safe leaked singleton)
// the given CUDA source with NVRTC for the device's compute capability and
// resolve kernel_names. A failed compile is cached as a broken module
// (ok == false) so it is not retried every frame.
CompiledModule* get_or_compile(void* ctx, int dev, const char* key, const char* cuda_src,
                               const std::vector<const char*>& kernel_names);

// Per-(ctx, stream, key) reusable device-buffer pool. Grow-through
// ensure_bytes(): it synchronizes the owning stream before freeing a grown
// buffer that queued kernels may still reference, and on allocation
// failure frees the partial new set, leaves the old buffers intact and
// returns nullptr. Callers hold slot->mutex across a whole render that
// uses the buffers (recursive, so ensure_bytes may lock internally too).
struct ScratchSlot {
    std::recursive_mutex mutex;
    std::vector<unsigned long long> bufs;  // CUdeviceptr per idx
    std::vector<size_t> caps;              // capacity in bytes per idx
    bool alloc_failed = false;
};

// Get (creating on first use) the scratch slot for (ctx, stream, key).
ScratchSlot* get_scratch_slot(void* ctx, void* stream, const char* key);

// Ensure slot buffer `idx` holds at least `bytes`; returns the device
// pointer (as void*) or nullptr on allocation failure.
void* ensure_bytes(ScratchSlot& slot, void* stream, int idx, size_t bytes);

// Thin wrappers over the dynamically loaded Driver API. `stream` is the
// host's CUstream (opaque). launch() takes a CUfunction from a
// CompiledModule and a raw void** kernel-arg array.
bool launch(void* fn, unsigned gx, unsigned gy, unsigned gz,
            unsigned bx, unsigned by, unsigned bz, void* stream, void** args);
bool memcpy_dtoh_sync(void* host_dst, const void* dev_src, size_t bytes, void* stream);
bool memcpy_htod_sync(void* dev_dst, const void* host_src, size_t bytes, void* stream);
bool memset_d32_async(void* dev_dst, unsigned int value, size_t count, void* stream);
bool stream_synchronize(void* stream);

} // namespace cuda
} // namespace ofx
} // namespace animecomp
