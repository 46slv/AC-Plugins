#pragma once
struct ImgSpec {
    int x1,y1,x2,y2,rodx1,rody1,rodx2,rody2,assoc;
    long long stride;
    double par,sx,sy;
};
struct FxSpec {
    int x1,y1,x2,y2,mode,seed,detail,frameEdge,mirrorX,mirrorY,cycle;
    double amount,size,irregularity,phase,mix,scaleX,scaleY,offsetX,offsetY,gapX,gapY;
};
static_assert(sizeof(ImgSpec)==72,"ImgSpec ABI");
static_assert(sizeof(FxSpec)==136,"FxSpec ABI");
