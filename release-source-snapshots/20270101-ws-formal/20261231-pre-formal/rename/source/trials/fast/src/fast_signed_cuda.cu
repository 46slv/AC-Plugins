#include "fast_signed_shared.h"
extern "C" __global__ void fg_class(CPView src,FGMask a,FGMask b,FGLabel* lab,FGAccum* acc,FGParams p){
 int i=int(blockIdx.x*blockDim.x+threadIdx.x),w=src.x2-src.x1,h=src.y2-src.y1;if(i>=w*h)return;int x=src.x1+i%w,y=src.y1+i/w;
 lab[i]=fg_classify(cp_read(src,x,y),src.premult,a,b,x,y,p);acc[i]={0,0,0,0,0,0};
}
extern "C" __global__ void fg_seed_dist(const FGLabel* lab,unsigned short* dst,int w,int h,int color,FGParams p){
 int i=int(blockIdx.x*blockDim.x+threadIdx.x);if(i>=w*h)return;dst[i]=fg_seed(lab,i,w,h,color,p);
}
extern "C" __global__ void fg_wave(const FGLabel* lab,const unsigned short* in,unsigned short* out,int w,int h,int color,FGParams p){
 int i=int(blockIdx.x*blockDim.x+threadIdx.x);if(i>=w*h)return;out[i]=fg_relax(lab,in,i,w,h,color,p);
}
extern "C" __global__ void fg_add(const FGLabel* lab,const unsigned short* in,FGAccum* acc,int w,int h,int color,FGParams p){
 int i=int(blockIdx.x*blockDim.x+threadIdx.x);if(i>=w*h)return;fg_accum(acc[i],lab[i],in[i],color,p);
}
extern "C" __global__ void fg_output(CPView src,CPView dst,CPWindow rw,const FGLabel* lab,const FGAccum* acc,FGParams p){
 int i=int(blockIdx.x*blockDim.x+threadIdx.x),w=rw.x2-rw.x1,h=rw.y2-rw.y1;if(i>=w*h)return;
 int x=rw.x1+i%w,y=rw.y1+i/w,j=(y-src.y1)*(src.x2-src.x1)+x-src.x1;
 cp_write(dst,x,y,fg_finish(cp_read(src,x,y),lab[j],acc[j],src.premult,dst.premult,p));
}

#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
extern "C" __global__ void fg_box_init(FGBox* boxes,int w,int h){
 if(threadIdx.x<8)boxes[threadIdx.x]=fg_empty_box(w,h);
}
extern "C" __global__ void fg_box_seed(const FGLabel* lab,FGBox* boxes,int w,int h,FGParams p){
 __shared__ FGBox b[8];
 int t=int(threadIdx.x),i=int(blockIdx.x*blockDim.x+threadIdx.x);
 if(t<8)b[t]=fg_empty_box(w,h);
 __syncthreads();
 if(i<w*h){
  unsigned m=fg_seed_color_mask(lab,i,w,h,p);int x=i%w,y=i/w;
  while(m){int k=__ffs(int(m))-1;m&=m-1;
   atomicMin(&b[k].x1,x);atomicMin(&b[k].y1,y);
   atomicMax(&b[k].x2,x+1);atomicMax(&b[k].y2,y+1);
  }
 }
 __syncthreads();
 if(t<8&&!fg_box_empty(b[t])){
  atomicMin(&boxes[t].x1,b[t].x1);atomicMin(&boxes[t].y1,b[t].y1);
  atomicMax(&boxes[t].x2,b[t].x2);atomicMax(&boxes[t].y2,b[t].y2);
 }
}
#endif
extern "C" __global__ void fg_seed_region(const FGLabel*lab,unsigned short*dst,int w,int h,FGBox box,int color,FGParams p){
 int i=int(blockIdx.x*blockDim.x+threadIdx.x),bw=box.x2-box.x1,bh=box.y2-box.y1;if(i>=bw*bh)return;
 int j=(box.y1+i/bw)*w+box.x1+i%bw;
 dst[i]=fg_seed(lab,j,w,h,color,p);
}
extern "C" __global__ void fg_wave_region(const FGLabel*lab,const unsigned short*in,unsigned short*out,int w,FGBox box,int color,FGParams p){
 int i=int(blockIdx.x*blockDim.x+threadIdx.x);if(i>=(box.x2-box.x1)*(box.y2-box.y1))return;
 out[i]=fg_region_relax(lab,in,i,w,box,color,p);
}
extern "C" __global__ void fg_add_region(const FGLabel*lab,const unsigned short*dist,FGAccum*acc,int w,FGBox box,int color,FGParams p){
 int i=int(blockIdx.x*blockDim.x+threadIdx.x),bw=box.x2-box.x1,bh=box.y2-box.y1;if(i>=bw*bh)return;
 int j=(box.y1+i/bw)*w+box.x1+i%bw;
 fg_accum(acc[j],lab[j],dist[i],color,p);
}
