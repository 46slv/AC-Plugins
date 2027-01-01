#pragma once
struct ImgSpec{int x1,y1,x2,y2,rodx1,rody1,rodx2,rody2,assoc;long long stride;double par,sx,sy;};
struct Pixel{float r,g,b,a;};
struct Projection{double px,py,dx,dy,length,width,tip,skew,refH;int samples;};
struct Box{int x1,y1,x2,y2;};
struct Blur{int rx,ry;float wx[129],wy[129];};
struct OutputSpec{int shadowOnly,identity;float opacity,cr,cg,cb;};
