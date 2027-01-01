#pragma once
#include "ground_core.h"
namespace acground {struct GpuResult{bool ok=false;const char*stage="init";int code=0;double wallMs=0;};GpuResult renderGPU(const Image&,const Image&,Rect,Settings,void*,bool);void cleanupGPU();}
