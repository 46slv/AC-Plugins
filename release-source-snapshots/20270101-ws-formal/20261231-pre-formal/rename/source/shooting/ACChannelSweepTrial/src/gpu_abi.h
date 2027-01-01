#pragma once
struct ImgSpec {
 int x1,y1,x2,y2,rodx1,rody1,rodx2,rody2,assoc;
 long long stride;
 double par,sx,sy;
};
struct ShootingSpec{
 int x1,y1,x2,y2,mode,routeMode,chR,chG,chB,chA,preset,blend;
 double mix,intensity,edgeIntensity,edgeWidth,width,feather,nx,ny,center;
 float colorR,colorG,colorB;
};
static_assert(sizeof(ImgSpec)==72,"ImgSpec ABI");
static_assert(sizeof(ShootingSpec)==136,"ShootingSpec ABI");
