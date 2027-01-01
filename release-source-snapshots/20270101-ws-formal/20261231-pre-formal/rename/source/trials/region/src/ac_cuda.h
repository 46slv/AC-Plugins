#pragma once

#include "ac_colorkey_core.h"
#include "ac_smoother_core.h"

namespace ac {

// Returns true if nvcuda.dll and NVRTC runtime compiler DLL are loadable at runtime.
bool cuda_is_available();

// Device-pointer descriptor for optional Mask clip (dev_ptr == nullptr when disconnected).
struct CudaMaskDesc {
    const void* dev_ptr = nullptr;
    int row_bytes = 0;
    int x1 = 0, y1 = 0, w = 0, h = 0;
    int comps = 0; // 1 = Alpha float, 4 = RGBA float
    bool unpremul = false;
};

// Render AC ColorKey directly on GPU device pointers on caller's CUstream.
bool render_colorkey_cuda(
    void* cuda_stream,
    const void* src_dev_ptr, int src_row_bytes, int src_x1, int src_y1, int src_w, int src_h,
    void* dst_dev_ptr, int dst_row_bytes, int dst_x1, int dst_y1, int dst_w, int dst_h,
    int rw_x1, int rw_y1, int rw_x2, int rw_y2,
    bool unpremul_src,
    const CudaMaskDesc& mask,
    const ColorKeyParams& params);

// Render AC Smoother directly on GPU device pointers on caller's CUstream.
bool render_smoother_cuda(
    void* cuda_stream,
    const void* src_dev_ptr, int src_row_bytes, int src_x1, int src_y1, int src_w, int src_h,
    void* dst_dev_ptr, int dst_row_bytes, int dst_x1, int dst_y1, int dst_w, int dst_h,
    int rw_x1, int rw_y1, int rw_x2, int rw_y2,
    bool unpremul_src,
    const CudaMaskDesc& mask,
    const SmootherParams& params);

// Sync device<->host helpers for safe CPU fallback when host passed GPU pointers.
bool cuda_memcpy_dtoh_sync(void* host_dst, const void* dev_src, size_t bytes, void* cuda_stream);
bool cuda_memcpy_htod_sync(void* dev_dst, const void* host_src, size_t bytes, void* cuda_stream);

} // namespace ac
