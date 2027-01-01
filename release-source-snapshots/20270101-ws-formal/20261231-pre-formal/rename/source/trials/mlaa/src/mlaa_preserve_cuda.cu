#include "mlaa_preserve_shared.h"
extern "C" __global__ void mp_plane(CPView src,MPPlane* plane){
 int i=int(blockIdx.x*blockDim.x+threadIdx.x),w=src.x2-src.x1,h=src.y2-src.y1;
 if(i>=w*h)return;plane[i]=mp_make_plane({src,nullptr},i%w,i/w,w,h);
}
extern "C" __global__ void mp_render(CPView src,CPView dst,CPWindow win,const MPPlane* plane,MPParams p){
 int i=int(blockIdx.x*blockDim.x+threadIdx.x),ow=win.x2-win.x1,oh=win.y2-win.y1;
 if(i>=ow*oh)return;int x=win.x1+i%ow,y=win.y1+i/ow;
 MPColor c=mp_pixel({src,plane},x-src.x1,y-src.y1,src.x2-src.x1,src.y2-src.y1,p);
 cp_write(dst,x,y,cp_associate({c.x,c.y,c.z,c.w},src.premult,dst.premult));
}
extern "C" __global__ void mp_copy(CPView src,CPView dst,CPWindow win){
 int i=int(blockIdx.x*blockDim.x+threadIdx.x),ow=win.x2-win.x1,oh=win.y2-win.y1;
 if(i>=ow*oh)return;int x=win.x1+i%ow,y=win.y1+i/ow;cp_write(dst,x,y,cp_read(src,x,y));
}
