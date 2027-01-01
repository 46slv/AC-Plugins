#include "pixel_sort_common.h"
namespace acps {
struct Segment{int line,start,length;};
// Host must reset count and overflow in the same stream before scan.
// Source and output are distinct contiguous float RGBA arrays.
extern "C" __global__ void acps_copy(const Pixel* src,Pixel* dst,int n){
  for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x)dst[i]=src[i];
}
__device__ void emit(Segment* seg,int capacity,unsigned* count,unsigned* overflow,int line,int start,int length){
  if(length<2)return;
  unsigned i=atomicAdd(count,1u);
  if(i<(unsigned)capacity)seg[i]={line,start,length};else atomicExch(overflow,1u);
}
extern "C" __global__ void acps_scan(const Pixel* src,const float* mask,Geometry g,Params p,int pm,
                                    Segment* seg,int capacity,unsigned* count,unsigned* overflow){
 if(p.mix<=0.f||p.low>p.high||g.limit<2)return;
 for(int li=blockIdx.x*blockDim.x+threadIdx.x;li<g.numLines;li+=blockDim.x*gridDim.x){
  int line=g.firstLine+li,start=0,len=0,begin=0,end=0;bool needsSort=false;float prev=0;
  steps(g,line,begin,end);
  for(int step=begin;step<end;++step){
   float k=0;int ix=position(g,line,step);
   if(eligible(src,mask,ix,g,p,pm,k)){
    if(!len)start=step;else if(k<prev)needsSort=true;
    prev=k;
    if(++len==g.limit){if(needsSort)emit(seg,capacity,count,overflow,line,start,len);len=0;needsSort=false;}
   }else if(len){if(needsSort)emit(seg,capacity,count,overflow,line,start,len);len=0;needsSort=false;}
  }
  if(len&&needsSort)emit(seg,capacity,count,overflow,line,start,len);
 }
}
struct Pair{float k;int ordinal;};
__device__ bool less(Pair a,Pair b){return a.k<b.k||(a.k==b.k&&a.ordinal<b.ordinal);}
extern "C" __global__ void acps_sort(const Pixel* src,Pixel* dst,const float* mask,Geometry g,Params p,int pm,
                                    const Segment* ss,int capacity,const unsigned* count,const unsigned* overflow){
 // Launch exactly 256 threads per block. Count stays on device; each block works on one segment at a time.
 if(*overflow||blockDim.x!=256)return;
 __shared__ Pair vals[256];
 unsigned n=*count;if(n>(unsigned)capacity)return;
 for(unsigned si=blockIdx.x;si<n;si+=gridDim.x){
  Segment s=ss[si];int j=threadIdx.x;
  if(j<s.length){
   int ix=position(g,s.line,s.start+j);float k=key(straight(src[ix],pm),p.mode);
   vals[j]={k,j};
  }else vals[j]={3.402823466e38f,256+j};
  __syncthreads();
  // Deterministic bitonic, tie-break by scan ordinal.
  int sortingThreads=1;while(sortingThreads<s.length)sortingThreads*=2;
  for(int len=2;len<=sortingThreads;len*=2)for(int step=len/2;step>0;step/=2){
   int other=j^step;if(j<sortingThreads&&other>j){
     Pair a=vals[j],b=vals[other];bool asc=(j&len)==0;
     if((asc&&less(b,a))||(!asc&&less(a,b))){vals[j]=b;vals[other]=a;}
   }__syncthreads();
  }
  if(j<s.length){int di=position(g,s.line,s.start+j),srcIndex=position(g,s.line,s.start+vals[j].ordinal);
    if(di!=srcIndex)dst[di]=blend(src[di],src[srcIndex],p.mix*weight(di,g,p,mask),pm);
  }__syncthreads();
 }
}
// CUDA host binding: image metadata remains on host; image byte pointers are device-only.
// Data pointers designate the lower-left bound pixel, rows have positive CUDA strides.
struct DeviceImage { const char* data; int stride,x1,y1,x2,y2,rx1,ry1,rx2,ry2,channels,premul; };
struct DeviceOutput { char* data; int stride,x1,y1,x2,y2,premul; };
struct Window { int x1,y1,x2,y2; };
__device__ const char* address(DeviceImage i,int x,int y){return i.data+((int64_t)y-i.y1)*i.stride+((int64_t)x-i.x1)*i.channels*4;}
extern "C" __global__ void acps_pack(DeviceImage i,Pixel* packed,int x0,int y0,int w,int h){
 int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
 if(x>=w||y>=h)return;packed[y*w+x]=*(const Pixel*)address(i,x+x0,y+y0);
}
extern "C" __global__ void acps_mask_pack(DeviceImage i,float* mask,int x0,int y0,int w,int h){
 int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;if(x>=w||y>=h)return;
 int gx=x+x0,gy=y+y0;float v=0;
 if(gx>=i.x1&&gy>=i.y1&&gx<i.x2&&gy<i.y2&&gx>=i.rx1&&gy>=i.ry1&&gx<i.rx2&&gy<i.ry2){
  const float* ptr=(const float*)address(i,gx,gy);
  if(i.channels==1)v=ptr[0];
  else {Pixel c=*(const Pixel*)ptr;if(fin(c.a)&&c.a>0){v=.2126f*c.r+.7152f*c.g+.0722f*c.b;if(!i.premul)v*=c.a;}}
 }
 mask[y*w+x]=fin(v)?cl(v,0.f,1.f):0.f;
}
extern "C" __global__ void acps_unpack(const Pixel* packed,DeviceOutput d,Window win,int x0,int y0,int w,int h,int srcPm){
 int x=win.x1+blockIdx.x*blockDim.x+threadIdx.x,y=win.y1+blockIdx.y*blockDim.y+threadIdx.y;
 if(x>=win.x2||y>=win.y2)return;Pixel c={0,0,0,0};
 if(x>=x0&&y>=y0&&x<x0+w&&y<y0+h){
  c=packed[(y-y0)*w+x-x0];
  if(srcPm!=d.premul){
   if(!validColor(c)){c.r=c.g=c.b=0;}
   else if(srcPm)c=straight(c,1);else{c.r*=c.a;c.g*=c.a;c.b*=c.a;}
  }
 }
 *(Pixel*)(d.data+((int64_t)y-d.y1)*d.stride+((int64_t)x-d.x1)*16)=c;
}
// One warp per raster line. Eligible samples in groups of 32 are evaluated
// by lanes, then the leader carries contiguous runs across chunks. Emitted
// segments are the same bounded stable-sort domains as the CPU path.
__device__ unsigned mask_span(int start,int len){return len==32?0xffffffffu:(((1u<<len)-1u)<<start);}
extern "C" __global__ void acps_scan_warp(const Pixel* src,const float* mask,Geometry g,Params p,int pm,
                                    Segment* seg,int capacity,unsigned* count,unsigned* overflow){
 if(p.mix<=0.f||p.low>p.high||g.limit<2)return;
 int lane=threadIdx.x&31,warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;
 int warpCount=gridDim.x*(blockDim.x/32);
 for(int li=warp;li<g.numLines;li+=warpCount){
  int line=g.firstLine+li,begin=0,end=0;steps(g,line,begin,end);
  int start=0,len=0;bool needsSort=false,previousValid=false;float previousKey=0;
  for(int chunk=begin;chunk<end;chunk+=32){
   int step=chunk+lane;float k=0;int ix=step<end?position(g,line,step):-1;
   bool ok=eligible(src,mask,ix,g,p,pm,k);
   unsigned bits=__ballot_sync(0xffffffffu,ok);
   float prevLane=__shfl_up_sync(0xffffffffu,k,1);
   bool prevOK=lane?bool(bits&(1u<<(lane-1))):previousValid;
   float prevK=lane?prevLane:previousKey;
   unsigned falls=__ballot_sync(0xffffffffu,ok&&prevOK&&k<prevK);
   previousValid=(bits&0x80000000u)!=0;previousKey=__shfl_sync(0xffffffffu,k,31);
   if(lane==0){
    int pos=0,valid=end-chunk<32?end-chunk:32;
    while(pos<valid){
     unsigned rest=bits>>pos;
     if(!(rest&1u)){
      if(len){if(needsSort)emit(seg,capacity,count,overflow,line,start,len);len=0;needsSort=false;}
      if(!rest)break;pos+=__ffs((int)rest)-1;continue;
     }
     unsigned anti=~rest;int run=anti?__ffs((int)anti)-1:32;
     if(run>valid-pos)run=valid-pos;
     while(run>0){
      int take=run<g.limit-len?run:g.limit-len;
      if(len==0)start=chunk+pos;
      int skip=len?0:1;
      if(take>skip&&(falls&mask_span(pos+skip,take-skip)))needsSort=true;
      len+=take;pos+=take;run-=take;
      if(len==g.limit){if(needsSort)emit(seg,capacity,count,overflow,line,start,len);len=0;needsSort=false;}
     }
    }
   }
  }
  if(lane==0&&len&&needsSort)emit(seg,capacity,count,overflow,line,start,len);
 }
}

}
