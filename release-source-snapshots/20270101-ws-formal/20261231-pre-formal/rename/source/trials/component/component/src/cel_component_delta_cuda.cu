#include "cel_component_delta_shared.h"
extern "C" __global__ void cp_delta(CPView src,CPView a0,CPView a1,CPView b0,CPView b1,CPView dst,CPWindow rw,CPDelta p){
 int x=rw.x1+int(blockIdx.x*blockDim.x+threadIdx.x),y=rw.y1+int(blockIdx.y*blockDim.y+threadIdx.y);
 if(x>=rw.x2||y>=rw.y2)return;
 CPFloat4 v=cp_delta_pixel(cp_read(src,x,y),cp_read(a0,x,y),cp_read(a1,x,y),cp_read(b0,x,y),cp_read(b1,x,y),src.premult,a0.premult,a1.premult,b0.premult,b1.premult,dst.premult,p);
 cp_write(dst,x,y,v);
}
