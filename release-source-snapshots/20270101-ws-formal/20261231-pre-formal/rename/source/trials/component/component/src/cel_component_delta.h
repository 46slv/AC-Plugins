#pragma once
#include "cel_replace.h"
#include "cel_component_delta_shared.h"
namespace celpalette{
bool delta_cpu(CPView src,CPView oldA,CPView newA,CPView oldB,CPView newB,CPView dst,CPWindow win,CPDelta p);
bool delta_gpu_available();
bool delta_gpu(CPView src,CPView oldA,CPView newA,CPView oldB,CPView newB,CPView dst,CPWindow win,CPDelta p,void* stream);
}
extern "C" int cel_delta_render(const float* src,const float* oldA,const float* newA,const float* oldB,const float* newB,float* dst,int w,int h,int sp,int a0p,int a1p,int b0p,int b1p,int dp,float amount);
