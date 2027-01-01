#pragma once
#include "distance_gradation_core.h"

namespace dg {
// Returns true if nvcuda.dll and NVRTC runtime compiler DLL are loadable at runtime.
bool cuda_is_available();

// Renders directly from GPU device srcData to GPU device dstData on the caller's CUstream.
// Returns true on success, false if CUDA execution cannot run (caller falls back to CPU).
bool render_cuda(
    void* cuda_stream,
    const void* src_dev_ptr, int src_row_bytes, int src_x1, int src_y1, int src_w, int src_h,
    void* dst_dev_ptr, int dst_row_bytes, int dst_x1, int dst_y1, int dst_w, int dst_h,
    int rw_x1, int rw_y1, int rw_x2, int rw_y2,
    bool unpremul_src,
    const Params& p);

// Helper for CPU fallback when args.isEnabledCudaRender is true: copies device<->host on stream.
bool cuda_memcpy_dtoh_sync(void* host_dst, const void* dev_src, size_t bytes, void* cuda_stream);
bool cuda_memcpy_htod_sync(void* dev_dst, const void* host_src, size_t bytes, void* cuda_stream);
} // namespace dg
