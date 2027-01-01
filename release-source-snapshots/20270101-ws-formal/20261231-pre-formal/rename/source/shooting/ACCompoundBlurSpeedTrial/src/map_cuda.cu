#include "gpu_abi.h"
#include "map_shared.h"
// Per-profile entry points keep unrelated code and dynamic register pressure out of
// the displacement/box kernels; the underlying formulas are unchanged.
extern "C" __global__ void aem_displace(const char*src,const char*map,char*dst,const DSum*sat,ImgSpec s,ImgSpec m,ImgSpec d,MapSpec f){
 f.mode=0;int x=f.x1+int(blockIdx.x*blockDim.x+threadIdx.x),y=f.y1+int(blockIdx.y*blockDim.y+threadIdx.y);
 if(x<f.x2&&y<f.y2)mapEffect(src,map,dst,sat,s,m,d,f,x,y);
}
extern "C" __global__ void aem_blur_box(const char*src,const char*map,char*dst,const DSum*sat,ImgSpec s,ImgSpec m,ImgSpec d,MapSpec f){
 f.mode=1;f.quality=0;int x=f.x1+int(blockIdx.x*blockDim.x+threadIdx.x),y=f.y1+int(blockIdx.y*blockDim.y+threadIdx.y);
 if(x<f.x2&&y<f.y2)mapEffect(src,map,dst,sat,s,m,d,f,x,y);
}
extern "C" __global__ void aem_blur_soft(const char*src,const char*map,char*dst,const DSum*sat,ImgSpec s,ImgSpec m,ImgSpec d,MapSpec f){
 f.mode=1;f.quality=1;int x=f.x1+int(blockIdx.x*blockDim.x+threadIdx.x),y=f.y1+int(blockIdx.y*blockDim.y+threadIdx.y);
 if(x<f.x2&&y<f.y2)mapEffect(src,map,dst,sat,s,m,d,f,x,y);
}
extern "C" __global__ void aem_snapshot(const char*src,char*dst,ImgSpec s,ImgSpec d){
 int x=s.x1+int(blockIdx.x*blockDim.x+threadIdx.x),y=s.y1+int(blockIdx.y*blockDim.y+threadIdx.y);
 if(x<s.x2&&y<s.y2){
  const float*p=addr(src,s,x,y);float*q=reinterpret_cast<float*>(dst+(long long)(y-d.y1)*d.stride+16ll*(x-d.x1));
  q[0]=p[0];q[1]=p[1];q[2]=p[2];q[3]=p[3];
 }
}
#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
// One cooperative block per source row, inclusive scan in chunks of 128.
// Partial chunks pad with zero; all threads participate in barriers.
extern "C" __global__ void aem_sat_rows(const char*src,DSum*sat,ImgSpec s){
 int row=int(blockIdx.y),lane=int(threadIdx.x),w=s.rodx2-s.rodx1,h=s.rody2-s.rody1;
 if(row>=h)return;
 __shared__ DSum v[128];__shared__ DSum carry;
 if(lane==0){carry={};sat[(row+1ll)*(w+1)]={};}__syncthreads();
 DSum*dst=sat+(row+1ll)*(w+1);
 for(int j=0;j<w;j+=128){
  int x=j+lane;v[lane]=x<w?toD(associated(raw(src,s,s.rodx1+x,s.rody1+row),s.assoc)):DSum{};
  __syncthreads();
  for(int step=1;step<128;step*=2){
   DSum prev=lane>=step?v[lane-step]:DSum{};__syncthreads();
   v[lane]=plusD(v[lane],prev);__syncthreads();
  }
  if(x<w)dst[x+1]=plusD(carry,v[lane]);__syncthreads();
  if(lane==0)carry=plusD(carry,v[127]);__syncthreads();
 }
}
// Coalesced contiguous columns; each thread owns one vertical prefix.
extern "C" __global__ void aem_sat_cols(DSum*sat,ImgSpec s){
 int w=s.rodx2-s.rodx1,h=s.rody2-s.rody1,x=int(blockIdx.x*blockDim.x+threadIdx.x);
 if(x>w)return;DSum v{};sat[x]=v;long long pitch=w+1ll;
 for(int y=1;y<=h;y++){auto i=y*pitch+x;v=plusD(v,sat[i]);sat[i]=v;}
}
#endif
