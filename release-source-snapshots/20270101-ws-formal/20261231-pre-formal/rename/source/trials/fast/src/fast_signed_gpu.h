#pragma once
#include "fast_signed_shared.h"
#include "cel_replace.h"
namespace celpalette{
bool fast_gpu_available();
bool fast_gpu(CPView src,FGMask a,FGMask b,CPView dst,CPWindow rw,FGParams p,void* stream);
}
