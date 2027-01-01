#include "gpu_abi.h"
#include "edge_tile_shared.h"
extern "C" __global__ void aet_effect(const char*src,char*dst,ImgSpec s,ImgSpec d,FxSpec f){
 int x=f.x1+int(blockIdx.x*blockDim.x+threadIdx.x), y=f.y1+int(blockIdx.y*blockDim.y+threadIdx.y);
#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
 // One conservative halo test per warp/block, no auxiliary global allocation.
 // Every thread participates; the decision is uniform and only enables mathematically exact all-1 blocks.
 if(f.mode==0&&!identityFx(f)&&sameGeom(s,d)){
  int bx=f.x1+int(blockIdx.x*blockDim.x),by=f.y1+int(blockIdx.y*blockDim.y);
  int ex=bx+int(blockDim.x),ey=by+int(blockDim.y);if(ex>f.x2)ex=f.x2;if(ey>f.y2)ey=f.y2;
  int hx=int(ceil(f.amount*s.sx/s.par))+2,hy=int(ceil(f.amount*s.sy))+2;
  int l=bx-hx,b=by-hy,r=ex+hx,t=ey+hy;
  bool all=!(f.frameEdge&&(l<s.rodx1||b<s.rody1||r>s.rodx2||t>s.rody2));
  l=l<s.rodx1?s.rodx1:l;b=b<s.rody1?s.rody1:b;r=r>s.rodx2?s.rodx2:r;t=t>s.rody2?s.rody2:t;
  int w=r-l,h=t-b;
  if(w<=0||h<=0||(long long)w*h>4096)all=false;
  if(all&&s.assoc!=2){int lane=int(threadIdx.y*blockDim.x+threadIdx.x),step=int(blockDim.x*blockDim.y);
   for(int i=lane;i<w*h&&all;i+=step)all=addr(src,s,l+i%w,b+i/w)[3]==1.f;
  }
  int uniform=__syncthreads_and(all);
  if(x<f.x2&&y<f.y2)roughAt(src,dst,s,d,f,x,y,uniform!=0);return;
 }
#endif
 if(x<f.x2&&y<f.y2)effectAt(src,dst,s,d,f,x,y);
}
extern "C" __global__ void aet_snapshot(const char*src,char*dst,ImgSpec s,ImgSpec d){
 int x=s.x1+int(blockIdx.x*blockDim.x+threadIdx.x), y=s.y1+int(blockIdx.y*blockDim.y+threadIdx.y);
 if(x<s.x2&&y<s.y2){
  const float*p=addr(src,s,x,y);float*q=reinterpret_cast<float*>(dst+(long long)(y-d.y1)*d.stride+16ll*(x-d.x1));
  q[0]=p[0];q[1]=p[1];q[2]=p[2];q[3]=p[3];
 }
}
