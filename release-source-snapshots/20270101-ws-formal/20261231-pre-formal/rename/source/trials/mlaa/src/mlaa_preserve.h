#pragma once
#include "mlaa_preserve_shared.h"
#include "cel_replace.h"
namespace mlpreserve{
bool cpu(CPView src,CPView dst,CPWindow win,MPParams p);
bool gpu_available();
bool gpu(CPView src,CPView dst,CPWindow win,MPParams p,void* stream);
}
