#pragma once
// Kernel argument layouts shared with NVRTC and the host. No ABI-dependent bool/size_t.
struct NoiseSpec {
    unsigned seed;int octaves,pattern,cycle,gw,gh,gx,gy,channels;
    double pitch,c,sn,size,stretch,dx,dy,gain,phase,softness;
};
struct ImgSpec {
    int x1,y1,x2,y2,rodx1,rody1,rodx2,rody2,assoc;
    long long stride;
    double par,sx,sy;
};
struct WorkSpec {
    int x1,y1,x2,y2,edge,direction,mode,preserve,hasSrc;
    double amount,pin,mix,contrast,brightness;
    float darkR,darkG,darkB,lightR,lightG,lightB;
    int output;
};
static_assert(sizeof(NoiseSpec)==120,"NoiseSpec ABI");
static_assert(sizeof(ImgSpec)==72,"ImgSpec ABI");
static_assert(sizeof(WorkSpec)==112,"WorkSpec ABI");
