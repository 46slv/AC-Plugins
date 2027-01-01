#pragma once
struct ImgSpec {
 int x1,y1,x2,y2,rodx1,rody1,rodx2,rody2,assoc;
 long long stride;
 double par,sx,sy;
};
struct MapSpec {
 int x1,y1,x2,y2,mode,chX,chY,range,align,mapEdge,sourceEdge,useAlpha,invert,preserve,quality,hasMap,pinMode;
 double amountX,amountY,radius,mix,pin;
};
struct DSum { double r,g,b,a; };
static_assert(sizeof(ImgSpec)==72,"ImgSpec ABI");
static_assert(sizeof(MapSpec)==112,"MapSpec ABI");
static_assert(sizeof(DSum)==32,"DSum ABI");
