// AC Cel Component Delta. Only trusted, explicitly supplied coverage/old-new
// contribution pairs are used; flattened RGB alone does not identify ink.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "cel_replace_shared.h"
struct CPDelta {float amount;};
CPHD bool cp_cov(float a){return cp_finite(a)&&a>=0.f&&a<=1.f;}
CPHD float cp_abs(float a){return a<0?-a:a;}
CPHD bool cp_rgbfinite(CPFloat4 v){return cp_finite(v.r)&&cp_finite(v.g)&&cp_finite(v.b);}
CPHD bool cp_component_delta(CPFloat4 before,CPFloat4 after,int bp,int ap,CPFloat4& d){
 d={0,0,0,0};
 if(!cp_cov(before.a)||!cp_cov(after.a))return false;
 // Zero means no known component. Never grow coverage from zero.
 if(before.a==0.f||after.a==0.f)return before.a==after.a;
 const float tol=4e-6f*cp_max(before.a,after.a);
 if(cp_abs(before.a-after.a)>tol||!cp_rgbfinite(before)||!cp_rgbfinite(after))return false;
 // The OLD coverage is authoritative; tiny numeric differences are scaled
 // only to correct the after association. Hidden RGB at zero is ignored.
 CPFloat4 b=cp_associate(before,bp,1),a=cp_associate(after,ap,1);
 if(before.a!=after.a){const float s=before.a/after.a;a.r*=s;a.g*=s;a.b*=s;}
 d={a.r-b.r,a.g-b.g,a.b-b.b,before.a};
 return cp_rgbfinite(d);
}
CPHD CPFloat4 cp_delta_pixel(CPFloat4 src,CPFloat4 a0,CPFloat4 a1,CPFloat4 b0,CPFloat4 b1,
 int sp,int a0p,int a1p,int b0p,int b1p,int dp,CPDelta p){
 CPFloat4 orig=cp_associate(src,sp,dp);
 if(!cp_cov(src.a)||src.a==0.f||!cp_rgbfinite(src)||!(p.amount>0.f))return orig;
 CPFloat4 a,b;
 if(!cp_component_delta(a0,a1,a0p,a1p,a)||!cp_component_delta(b0,b1,b0p,b1p,b))return orig;
 // Absolute selected coverage cannot exceed the source. No renormalization
 // of competing/ambiguous groups; leave the entire pixel alone.
 const float sum=a.a+b.a;
 if(sum>src.a+4e-6f*src.a)return orig;
 const float r=a.r+b.r,g=a.g+b.g,bl=a.b+b.b;
 if(r==0.f&&g==0.f&&bl==0.f)return orig; // exact identity, including signed zero
 float f=cp_sat(p.amount);
 if(!dp)f/=src.a;
 CPFloat4 out={orig.r+r*f,orig.g+g*f,orig.b+bl*f,src.a};
 return cp_rgbfinite(out)?out:orig;
}
