// SPDX-License-Identifier: Apache-2.0
#include "particles_shared.h"
extern "C" __global__ void cp_clear(CPView v,CPWindow w){
 unsigned i=blockIdx.x*blockDim.x+threadIdx.x;unsigned W=w.x2-w.x1,H=w.y2-w.y1;
 if(i>=W*H)return;
 cp_ptr(v,w.x1+int(i%W),w.y1+int(i/W))->a=0.f;
}
extern "C" __global__ void cp_draw(CPView v,CPWindow w,const CPParticle* ps,CPMetric m){
 CPParticle p=ps[blockIdx.x];
 int x1=cp_maxi(p.x1,w.x1),x2=cp_mini(p.x2,w.x2),y1=cp_maxi(p.y1,w.y1),y2=cp_mini(p.y2,w.y2);
 if(x2<=x1||y2<=y1)return;
 unsigned W=x2-x1,N=W*unsigned(y2-y1);
 for(unsigned i=threadIdx.x;i<N;i+=blockDim.x){
  int x=x1+int(i%W),y=y1+int(i/W);float a=cp_coverage(p,m,x,y);
  // Coverage is finite and non-negative. Float bit order equals uint order.
  if(a>0.f)atomicMax(reinterpret_cast<unsigned*>(&cp_ptr(v,x,y)->a),__float_as_uint(a));
 }
}
extern "C" __global__ void cp_finish(CPView v,CPWindow w){
 unsigned i=blockIdx.x*blockDim.x+threadIdx.x;unsigned W=w.x2-w.x1,H=w.y2-w.y1;
 if(i>=W*H)return;
 CPFloat4* p=cp_ptr(v,w.x1+int(i%W),w.y1+int(i/W));
 float a=p->a,rgb=v.premult?a:(a>0.f?1.f:0.f);*p={rgb,rgb,rgb,a};
}
