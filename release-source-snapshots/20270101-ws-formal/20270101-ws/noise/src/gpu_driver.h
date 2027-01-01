#pragma once
#include "gpu_bridge.h"
namespace anf::gpu {
// The production driver is only the NVIDIA system driver. Tests instantiate a separate mock Driver.
Driver& systemDriver();
Bridge& bridge();
}
