#pragma once
// Small ABI declarations for the dynamically loaded, user-installed CUDA Driver.
// Existing AC Cast Shadow uses this same Windows driver approach. No CUDA Toolkit
// header installation or global dependency is required. GPU driver API 12+.
#include <cstddef>
#include <cstdint>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
using CUresult=int;using CUdevice=int;using CUcontext=void*;using CUmodule=void*;using CUfunction=void*;using CUstream=void*;using CUevent=void*;using CUdeviceptr=std::uint64_t;
constexpr CUresult CUDA_SUCCESS=0,CUDA_ERROR_NOT_SUPPORTED=801,CUDA_ERROR_SHARED_OBJECT_SYMBOL_NOT_FOUND=302;
constexpr unsigned CU_STREAM_NON_BLOCKING=1;
namespace acps_driver_abi{
 inline HMODULE library(){static HMODULE h=LoadLibraryExW(L"nvcuda.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);return h;}
 template<class T> T symbol(const char*n){auto h=library();return h?reinterpret_cast<T>(GetProcAddress(h,n)):nullptr;}
}
#define DRIVER_FN(name,sym,args,call) inline CUresult __stdcall name args {using F=CUresult(__stdcall*)args;static F acpsProc=acps_driver_abi::symbol<F>(sym);return acpsProc?acpsProc call:CUDA_ERROR_SHARED_OBJECT_SYMBOL_NOT_FOUND;}
DRIVER_FN(cuInit,"cuInit",(unsigned int a),(a))
DRIVER_FN(cuDeviceGet,"cuDeviceGet",(CUdevice*a,int b),(a,b))
DRIVER_FN(cuDeviceGetName,"cuDeviceGetName",(char*a,int b,CUdevice c),(a,b,c))
DRIVER_FN(cuDeviceComputeCapability,"cuDeviceComputeCapability",(int*a,int*b,CUdevice c),(a,b,c))
DRIVER_FN(cuDeviceGetAttribute,"cuDeviceGetAttribute",(int*a,int b,CUdevice c),(a,b,c))
DRIVER_FN(cuDevicePrimaryCtxRetain,"cuDevicePrimaryCtxRetain",(CUcontext*a,CUdevice b),(a,b))
DRIVER_FN(cuDevicePrimaryCtxRelease,"cuDevicePrimaryCtxRelease_v2",(CUdevice a),(a))
DRIVER_FN(cuCtxSetCurrent,"cuCtxSetCurrent",(CUcontext a),(a))
DRIVER_FN(cuCtxGetCurrent,"cuCtxGetCurrent",(CUcontext*a),(a))
DRIVER_FN(cuCtxGetDevice,"cuCtxGetDevice",(CUdevice*a),(a))
DRIVER_FN(cuCtxGetId,"cuCtxGetId",(CUcontext a,unsigned long long*b),(a,b))
DRIVER_FN(cuCtxPushCurrent,"cuCtxPushCurrent_v2",(CUcontext a),(a))
DRIVER_FN(cuCtxPopCurrent,"cuCtxPopCurrent_v2",(CUcontext*a),(a))
DRIVER_FN(cuStreamGetCtx,"cuStreamGetCtx",(CUstream a,CUcontext*b),(a,b))
DRIVER_FN(cuPointerGetAttribute,"cuPointerGetAttribute",(void*a,int b,CUdeviceptr c),(a,b,c))
DRIVER_FN(cuModuleLoadData,"cuModuleLoadData",(CUmodule*a,const void*b),(a,b))
DRIVER_FN(cuModuleGetFunction,"cuModuleGetFunction",(CUfunction*a,CUmodule b,const char*c),(a,b,c))
DRIVER_FN(cuModuleUnload,"cuModuleUnload",(CUmodule a),(a))
DRIVER_FN(cuMemAlloc,"cuMemAlloc_v2",(CUdeviceptr*a,size_t b),(a,b))
DRIVER_FN(cuMemFree,"cuMemFree_v2",(CUdeviceptr a),(a))
DRIVER_FN(cuMemAllocAsync,"cuMemAllocAsync",(CUdeviceptr*a,size_t b,CUstream c),(a,b,c))
DRIVER_FN(cuMemFreeAsync,"cuMemFreeAsync",(CUdeviceptr a,CUstream b),(a,b))
DRIVER_FN(cuMemsetD32Async,"cuMemsetD32Async",(CUdeviceptr a,unsigned b,size_t c,CUstream d),(a,b,c,d))
DRIVER_FN(cuLaunchKernel,"cuLaunchKernel",(CUfunction a,unsigned b,unsigned c,unsigned d,unsigned e,unsigned f,unsigned g,unsigned h,CUstream i,void**j,void**k),(a,b,c,d,e,f,g,h,i,j,k))
DRIVER_FN(cuStreamCreate,"cuStreamCreate",(CUstream*a,unsigned b),(a,b))
DRIVER_FN(cuStreamSynchronize,"cuStreamSynchronize",(CUstream a),(a))
DRIVER_FN(cuStreamDestroy,"cuStreamDestroy_v2",(CUstream a),(a))
DRIVER_FN(cuMemcpyHtoD,"cuMemcpyHtoD_v2",(CUdeviceptr a,const void*b,size_t c),(a,b,c))
DRIVER_FN(cuMemcpyDtoH,"cuMemcpyDtoH_v2",(void*a,CUdeviceptr b,size_t c),(a,b,c))
DRIVER_FN(cuMemcpyHtoDAsync,"cuMemcpyHtoDAsync_v2",(CUdeviceptr a,const void*b,size_t c,CUstream d),(a,b,c,d))
DRIVER_FN(cuMemAllocHost,"cuMemAllocHost_v2",(void**a,size_t b),(a,b))
DRIVER_FN(cuMemFreeHost,"cuMemFreeHost",(void*a),(a))
DRIVER_FN(cuEventCreate,"cuEventCreate",(CUevent*a,unsigned b),(a,b))
DRIVER_FN(cuEventRecord,"cuEventRecord",(CUevent a,CUstream b),(a,b))
DRIVER_FN(cuEventSynchronize,"cuEventSynchronize",(CUevent a),(a))
DRIVER_FN(cuEventElapsedTime,"cuEventElapsedTime",(float*a,CUevent b,CUevent c),(a,b,c))
DRIVER_FN(cuEventDestroy,"cuEventDestroy_v2",(CUevent a),(a))
DRIVER_FN(cuGetErrorName,"cuGetErrorName",(CUresult a,const char**b),(a,b))
#undef DRIVER_FN
