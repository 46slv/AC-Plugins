#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
namespace pt {
struct Range {double lo=0,hi=0;bool valid=false;};
inline bool validRate(double x){return std::isfinite(x)&&x>0.&&x<=10000.;}
inline double sampleTime(double t,double rate,double target,Range source,Range output){
 if(!std::isfinite(t))return t;
 // 0, invalid, or at/above timeline FPS is an exact passthrough.
 if(!validRate(rate)||!validRate(target)||target>=rate)return t;
 long double a=output.valid?output.lo:0., e=(long double)t-a;
 // On the output-frame lattice, choose the first discrete output frame on
 // or after each ideal cadence boundary. It is never in the future.
 // Preserve the earliest frame and hold until the next boundary.
 long double q=e*target/rate;
 long double tol=1.e-10L;
 long double bucket=std::floor(q+tol), boundary=bucket*rate/target;
 long double s=a+std::ceil(boundary-tol);
 if(s>(long double)t+tol)s=a+std::floor(e+tol);
 double selected=double(s);
 if(selected>t)selected=t;
 if(source.valid)selected=std::clamp(selected,source.lo,source.hi);
 return selected;
}
}
