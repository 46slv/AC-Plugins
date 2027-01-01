#pragma once
// AC Sparkle original CPU/CUDA shared ABI.
struct ImgSpec {
 int x1,y1,x2,y2,rodx1,rody1,rodx2,rody2,assoc;
 long long stride;
 double par,sx,sy;
};
struct Seed {
 float cx,cy,core,major,minor,width,halo,strength,cr,cg,cb;
};
struct RenderSpec {
 int x1,y1,x2,y2,tile,cols,rows;
 float c,s,haloAmount,mix;
};
