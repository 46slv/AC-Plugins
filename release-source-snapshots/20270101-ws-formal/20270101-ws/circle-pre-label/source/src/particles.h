// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "particles_shared.h"
#include <vector>
namespace circle {
struct Params {int count;double speed,dir,dirRandom,size,sizeRandom;double lifetime=0,fade=.20,gap=.15,maxSpeed=0;bool sizeChange=false;};
struct Geometry {double x1,y1,x2,y2,scaleX,scaleY,par,fps;};
bool validView(CPView v);
bool contains(CPView v,CPWindow w);
bool makeParticles(const Geometry& g,const Params& p,double frame,std::vector<CPParticle>& particles,CPMetric& metric);
bool cpu(CPView dst,CPWindow w,const std::vector<CPParticle>& particles,CPMetric metric);
bool gpu_available();
bool gpu(CPView dst,CPWindow w,const std::vector<CPParticle>& particles,CPMetric metric,void* stream);
}
