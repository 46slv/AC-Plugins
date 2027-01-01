#pragma once
#include "cel_replace_shared.h"
#include <cstdint>
#include <cstddef>
namespace celpalette{
bool replace_cpu(CPView src,CPView a,CPView b,CPView dst,CPWindow win,CPReplace p);
bool validView(const CPView&,bool required);
bool contains(const CPView&,CPWindow);
bool safeOverlap(CPView in,CPView out); // direct same-coordinate alias allowed; other alias rejected by GPU
bool replace_gpu_available();
bool replace_gpu(CPView src,CPView a,CPView b,CPView dst,CPWindow win,CPReplace p,void* stream);
}
extern "C" int cel_replace_render(const float* src,const float* a,const float* b,float* dst,int w,int h,int sp,int ap,int bp,int dp,float amount,int protect,float line,int overlap);
