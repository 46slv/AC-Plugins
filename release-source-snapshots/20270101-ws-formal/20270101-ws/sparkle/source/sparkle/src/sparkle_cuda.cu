#include "sparkle_abi.h"
#include "sparkle_shared.h"
extern "C" __global__ void ac_sparkle(const char*src,char*dst,ImgSpec i,ImgSpec o,RenderSpec f,const Seed*seeds,const unsigned*offset,const unsigned*indices){
 int x=f.x1+int(blockIdx.x*blockDim.x+threadIdx.x),y=f.y1+int(blockIdx.y*blockDim.y+threadIdx.y);
 spAt(src,dst,i,o,f,seeds,offset,indices,x,y);
}
