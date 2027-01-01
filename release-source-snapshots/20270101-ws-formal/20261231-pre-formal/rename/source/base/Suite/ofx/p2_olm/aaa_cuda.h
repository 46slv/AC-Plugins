#pragma once
#include "celrestore/celrestore_core.h"
namespace celrestore::gpu {
struct Image {
    void* ptr;
    int rowBytes, x1, y1, width, height;
    BitDepth depth;
    bool premult;
};
struct Window {int x1,y1,x2,y2;};
// Returns true only on successful GPU execution. Failed/unsupported configurations
// must call device_cpu_fallback (never dereference host-owned device pointers).
bool render(void* stream, const Image& src, const Image& dst, Window window,
            const Params& params, float strength, double frameTime=-1.0);
bool device_cpu_fallback(void* stream, const Image& src, const Image& dst,
                         Window window,const Params& params,float strength);
bool available();
}
