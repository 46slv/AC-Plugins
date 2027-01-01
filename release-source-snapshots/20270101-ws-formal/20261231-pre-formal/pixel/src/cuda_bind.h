#pragma once
#include "pixel_sort_core.h"
#include <string>
namespace acps {
struct DeviceImage { const char* data; int stride,x1,y1,x2,y2,rx1,ry1,rx2,ry2,channels,premul; };
struct DeviceOutput { char* data; int stride,x1,y1,x2,y2,premul; };
struct Window { int x1,y1,x2,y2; };
struct GPUReport { bool directInput=false,directOutput=false,asyncAlloc=false;size_t scratchBytes=0;unsigned segments=0,overflow=0; };
bool cuda_available() noexcept;
void cuda_cleanup() noexcept;
// Device buffers only. The supplied host stream owns all launches and async frees.
// syncForTest captures the count/overflow on host and waits, for standalone QA only.
bool cuda_render(DeviceImage src,DeviceOutput dst,const DeviceImage* mask,Window win,Geometry g,Params p,
                 void* stream,bool streamProvided,bool syncForTest,GPUReport& report,std::string& error);
}
