#include "gpu_abi.h"
#include "channel_sweep_shared.h"
extern "C" __global__ void asc_route(const char*src,char*dst,ImgSpec s,ImgSpec d,ShootingSpec f){
 int x=f.x1+int(blockIdx.x*blockDim.x+threadIdx.x),y=f.y1+int(blockIdx.y*blockDim.y+threadIdx.y);
 if(x<f.x2&&y<f.y2){f.mode=0;routeAt(src,dst,s,d,f,x,y);}
}
extern "C" __global__ void asc_sweep(const char*src,char*dst,ImgSpec s,ImgSpec d,ShootingSpec f){
 int x=f.x1+int(blockIdx.x*blockDim.x+threadIdx.x),y=f.y1+int(blockIdx.y*blockDim.y+threadIdx.y);
 if(x<f.x2&&y<f.y2){f.mode=1;sweepAt(src,dst,s,d,f,x,y);}
}
extern "C" __global__ void asc_snapshot(const char*src,char*dst,ImgSpec s,ImgSpec d){
 int x=s.x1+int(blockIdx.x*blockDim.x+threadIdx.x),y=s.y1+int(blockIdx.y*blockDim.y+threadIdx.y);
 if(x<s.x2&&y<s.y2){
  const float*p=addr(src,s,x,y);float*q=reinterpret_cast<float*>(dst+(long long)(y-d.y1)*d.stride+16ll*(x-d.x1));
  q[0]=p[0];q[1]=p[1];q[2]=p[2];q[3]=p[3];
 }
}
