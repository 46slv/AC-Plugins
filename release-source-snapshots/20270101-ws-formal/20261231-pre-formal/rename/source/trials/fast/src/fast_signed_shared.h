// Explicit palette local GPU wavefront, no guessed component means or topology.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "cel_replace_shared.h"
struct FGColor {float r,g,b;};
struct FGMask {unsigned long long p;long long stride;int x1,y1,x2,y2,ch,present;};
struct FGLabel {int anchor;float cov;}; // -1 = unselected, otherwise exact chosen group
struct FGAccum {float r,g,b,w,maxOther;int count;};
struct FGParams {FGColor colors[8];int first,second;float tolerance,lineThreshold,amount,radius;int protect,extracted,dx,dy,dc,cutoff;};
CPHD float fg_abs(float x){return x<0?-x:x;}
CPHD int fg_min(int a,int b){return a<b?a:b;}
CPHD int fg_group(int anchor,FGParams p){return anchor<0?0:anchor<p.first?1:2;}
CPHD float fg_mask(FGMask m,int x,int y,float al,FGParams p){
 if(!m.present)return 1.f;
 if(x<m.x1||x>=m.x2||y<m.y1||y>=m.y2)return 0.f;
 const float* q=reinterpret_cast<const float*>(m.p+static_cast<long long>(y-m.y1)*m.stride+static_cast<long long>(x-m.x1)*m.ch*4);
 float v=q[m.ch-1];return p.extracted?cp_sat(v/al):cp_sat(v);
}
CPHD FGLabel fg_classify(CPFloat4 s,int pm,FGMask ma,FGMask mb,int x,int y,FGParams p){
 if(!cp_valid(s))return {-1,0};auto c=cp_associate(s,pm,0);
 if(!cp_finite(c.r)||!cp_finite(c.g)||!cp_finite(c.b))return {-1,0};
 if(p.protect&&cp_max(cp_max(c.r,c.g),c.b)<=p.lineThreshold)return {-1,0};
 float ca=p.first?fg_mask(ma,x,y,s.a,p):0,cb=p.second?fg_mask(mb,x,y,s.a,p):0;
 int best=-1;float dist=1.e30f;bool amb=false;
 for(int j=0;j<p.first+p.second;++j){
  if((j<p.first?ca:cb)<=1e-6f)continue;
  FGColor a=p.colors[j];float d=cp_max(cp_max(fg_abs(c.r-a.r),fg_abs(c.g-a.g)),fg_abs(c.b-a.b));
  if(d>p.tolerance)continue;
  if(d<dist-1e-8f){best=j;dist=d;amb=false;}else if(fg_abs(d-dist)<=1e-8f&&best>=0&&fg_group(best,p)!=fg_group(j,p))amb=true;
 }
 return best>=0&&!amb?FGLabel{best,best<p.first?ca:cb}:FGLabel{-1,0};
}
constexpr unsigned short fg_inf=65535;
CPHD bool fg_same(const FGLabel* lab,int i,int g,FGParams p){return fg_group(lab[i].anchor,p)==g;}
CPHD unsigned short fg_seed(const FGLabel* lab,int i,int w,int h,int color,FGParams p){
 int own=lab[i].anchor,g=fg_group(color,p);if(fg_group(own,p)!=g)return fg_inf;if(own==color)return 0;
 int x=i%w,y=i/w,d=fg_inf;
 if(x>0&&lab[i-1].anchor==color)d=fg_min(d,p.dx/2);
 if(x+1<w&&lab[i+1].anchor==color)d=fg_min(d,p.dx/2);
 if(y>0&&lab[i-w].anchor==color)d=fg_min(d,p.dy/2);
 if(y+1<h&&lab[i+w].anchor==color)d=fg_min(d,p.dy/2);
 return d<=p.cutoff?static_cast<unsigned short>(d):fg_inf;
}
CPHD int fg_offer(int d,const unsigned short* in,const FGLabel* lab,int j,int g,int color,int cost,FGParams p){
 if(!fg_same(lab,j,g,p)||lab[j].anchor==color||in[j]==fg_inf)return d;
 int nd=int(in[j])+cost;return nd<=p.cutoff?fg_min(d,nd):d;
}
CPHD unsigned short fg_relax(const FGLabel* lab,const unsigned short* in,int i,int w,int h,int color,FGParams p){
 int own=lab[i].anchor,g=fg_group(color,p);if(fg_group(own,p)!=g)return fg_inf;if(own==color)return 0;
 int x=i%w,y=i/w,d=in[i];
 if(x>0)d=fg_offer(d,in,lab,i-1,g,color,p.dx,p);
 if(x+1<w)d=fg_offer(d,in,lab,i+1,g,color,p.dx,p);
 if(y>0)d=fg_offer(d,in,lab,i-w,g,color,p.dy,p);
 if(y+1<h)d=fg_offer(d,in,lab,i+w,g,color,p.dy,p);
 if(x>0&&y>0&&fg_same(lab,i-1,g,p)&&fg_same(lab,i-w,g,p))d=fg_offer(d,in,lab,i-w-1,g,color,p.dc,p);
 if(x+1<w&&y>0&&fg_same(lab,i+1,g,p)&&fg_same(lab,i-w,g,p))d=fg_offer(d,in,lab,i-w+1,g,color,p.dc,p);
 if(x>0&&y+1<h&&fg_same(lab,i-1,g,p)&&fg_same(lab,i+w,g,p))d=fg_offer(d,in,lab,i+w-1,g,color,p.dc,p);
 if(x+1<w&&y+1<h&&fg_same(lab,i+1,g,p)&&fg_same(lab,i+w,g,p))d=fg_offer(d,in,lab,i+w+1,g,color,p.dc,p);
 return static_cast<unsigned short>(d);
}
CPHD void fg_accum(FGAccum& a,FGLabel l,unsigned short dist,int color,FGParams p){
 if(l.anchor<0||l.anchor==color||dist==fg_inf||dist>p.cutoff)return;
 float t=cp_sat((p.radius-float(dist))/(2.f*p.radius)),v=t*t*(3.f-2.f*t);if(v<=1e-8f)return;
 FGColor c=p.colors[color];a.r+=c.r*v;a.g+=c.g*v;a.b+=c.b*v;a.w+=v;++a.count;a.maxOther=cp_max(a.maxOther,v);
}
CPHD CPFloat4 fg_finish(CPFloat4 src,FGLabel l,FGAccum a,int sp,int op,FGParams p){
 if(l.anchor<0||a.count==0||!(p.amount>0))return cp_associate(src,sp,op);
 FGColor c=p.colors[l.anchor];float own=1.f-a.maxOther;a.r+=c.r*own;a.g+=c.g*own;a.b+=c.b*own;a.w+=own;
 if(!(a.w>1e-12f))return cp_associate(src,sp,op);
 // Compute in the original storage association, exactly like the CPU
 // reference, then convert once if the host requests different association.
 CPFloat4 z=src;float f=p.amount*l.cov*(sp?src.a:1.f);
 z.r+=(a.r/a.w-c.r)*f;z.g+=(a.g/a.w-c.g)*f;z.b+=(a.b/a.w-c.b)*f;
 if(!cp_finite(z.r)||!cp_finite(z.g)||!cp_finite(z.b))z=src;
 return cp_associate(z,sp,op);
}

// Exact per-color face-seed footprint. Half-open source-local coordinates.
// Zero-distance own-color pixels are excluded as predecessors by fg_offer:
// only actual face seeds can initiate a non-own distance path.
struct FGBox{int x1,y1,x2,y2;};
CPHD FGBox fg_empty_box(int w,int h){return {w,h,0,0};}
CPHD bool fg_box_empty(FGBox b){return b.x1>=b.x2||b.y1>=b.y2;}
CPHD void fg_box_point(FGBox& b,int x,int y){
 b.x1=fg_min(b.x1,x);b.y1=fg_min(b.y1,y);
 if(x+1>b.x2)b.x2=x+1;if(y+1>b.y2)b.y2=y+1;
}
CPHD FGBox fg_expand_box(FGBox b,int w,int h,FGParams p){
 if(fg_box_empty(b))return fg_empty_box(w,h);
 // Diagonal cost is >= both axis costs, so any path <= cutoff stays
 // within this anisotropic, conservative expansion of its own face seed.
 int hx=p.cutoff/p.dx,hy=p.cutoff/p.dy;
 b.x1=b.x1>hx?b.x1-hx:0;b.y1=b.y1>hy?b.y1-hy:0;
 b.x2=fg_min(w,b.x2+hx);b.y2=fg_min(h,b.y2+hy);return b;
}
CPHD unsigned fg_contact_bit(const FGLabel*lab,int i,int g,int own,int cost,FGParams p){
 int k=lab[i].anchor;return k>=0&&k!=own&&fg_group(k,p)==g&&cost/2<=p.cutoff?1u<<k:0;
}
CPHD unsigned fg_seed_color_mask(const FGLabel*lab,int i,int w,int h,FGParams p){
 int own=lab[i].anchor,g=fg_group(own,p);if(own<0)return 0;
 int x=i%w,y=i/w;unsigned m=0;
 if(x>0)m|=fg_contact_bit(lab,i-1,g,own,p.dx,p);
 if(x+1<w)m|=fg_contact_bit(lab,i+1,g,own,p.dx,p);
 if(y>0)m|=fg_contact_bit(lab,i-w,g,own,p.dy,p);
 if(y+1<h)m|=fg_contact_bit(lab,i+w,g,own,p.dy,p);
 return m;
}
CPHD int fg_region_offer(int d,const unsigned short*in,const FGLabel*lab,int j,int q,int g,int color,int cost,FGParams p){
 if(!fg_same(lab,j,g,p)||lab[j].anchor==color||in[q]==fg_inf)return d;
 int nd=int(in[q])+cost;return nd<=p.cutoff?fg_min(d,nd):d;
}
CPHD unsigned short fg_region_relax(const FGLabel*lab,const unsigned short*in,int i,int w,FGBox box,int color,FGParams p){
 int bw=box.x2-box.x1,bh=box.y2-box.y1,x=i%bw,y=i/bw,j=(box.y1+y)*w+box.x1+x;
 int own=lab[j].anchor,g=fg_group(color,p);if(fg_group(own,p)!=g)return fg_inf;if(own==color)return 0;
 int d=in[i];
 if(x>0)d=fg_region_offer(d,in,lab,j-1,i-1,g,color,p.dx,p);
 if(x+1<bw)d=fg_region_offer(d,in,lab,j+1,i+1,g,color,p.dx,p);
 if(y>0)d=fg_region_offer(d,in,lab,j-w,i-bw,g,color,p.dy,p);
 if(y+1<bh)d=fg_region_offer(d,in,lab,j+w,i+bw,g,color,p.dy,p);
 if(x>0&&y>0&&fg_same(lab,j-1,g,p)&&fg_same(lab,j-w,g,p))d=fg_region_offer(d,in,lab,j-w-1,i-bw-1,g,color,p.dc,p);
 if(x+1<bw&&y>0&&fg_same(lab,j+1,g,p)&&fg_same(lab,j-w,g,p))d=fg_region_offer(d,in,lab,j-w+1,i-bw+1,g,color,p.dc,p);
 if(x>0&&y+1<bh&&fg_same(lab,j-1,g,p)&&fg_same(lab,j+w,g,p))d=fg_region_offer(d,in,lab,j+w-1,i+bw-1,g,color,p.dc,p);
 if(x+1<bw&&y+1<bh&&fg_same(lab,j+1,g,p)&&fg_same(lab,j+w,g,p))d=fg_region_offer(d,in,lab,j+w+1,i+bw+1,g,color,p.dc,p);
 return static_cast<unsigned short>(d);
}
