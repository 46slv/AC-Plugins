#pragma once
#include "sparkle_core.h"
namespace acspark {
struct GpuResult {bool ok=false;int code=0;const char*stage="";size_t seeds=0,components=0;double copyMs=0,detectMs=0,kernelMs=0,wallMs=0;};
GpuResult renderGPU(const Image&,const Image&,Rect,Settings,void* stream,bool streamSupplied);
void cleanupGPU();
}
