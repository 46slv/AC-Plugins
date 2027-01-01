#pragma once
#include "pixel_sort_common.h"
#include <stddef.h>
namespace acps {
Params normalize(Params p);
Geometry geometry(int w,int h,Params p,float scaleX=1,float scaleY=1,float par=1);
void process(const Pixel* in,Pixel* out,const float* mask,Geometry g,Params p,int premul);
}
#ifdef _WIN32
#define ACPS_API extern "C" __declspec(dllexport)
#else
#define ACPS_API extern "C" __attribute__((visibility("default")))
#endif
ACPS_API int acps_render(const acps::Pixel* input,acps::Pixel* output,const float* mask,int width,int height,
                        const acps::Params* params,int premultiplied,float scaleX,float scaleY,float par);
