"""Compile candidate kernels with an existing authorized NVRTC installation. Does not execute kernels."""
import ctypes as C,sys,json,hashlib
from pathlib import Path
lib=C.CDLL(str(Path(sys.argv[1]).resolve()))
for n,args in [('nvrtcCreateProgram',[C.POINTER(C.c_void_p),C.c_char_p,C.c_char_p,C.c_int,C.c_void_p,C.c_void_p]),('nvrtcCompileProgram',[C.c_void_p,C.c_int,C.POINTER(C.c_char_p)]),('nvrtcGetProgramLogSize',[C.c_void_p,C.POINTER(C.c_size_t)]),('nvrtcGetProgramLog',[C.c_void_p,C.c_void_p]),('nvrtcGetPTXSize',[C.c_void_p,C.POINTER(C.c_size_t)]),('nvrtcGetPTX',[C.c_void_p,C.c_void_p]),('nvrtcDestroyProgram',[C.POINTER(C.c_void_p)])]:
 f=getattr(lib,n);f.argtypes=args;f.restype=C.c_int
src=Path('src/gpu_abi.h').read_bytes()+b'\n'+Path('src/channel_sweep_shared.h').read_bytes()+b'\n'+Path('src/channel_sweep_cuda.cu').read_bytes().replace(b'#include "gpu_abi.h"',b'').replace(b'#include "channel_sweep_shared.h"',b'')
results=[]
for arch in ('86','89'):
 p=C.c_void_p();assert lib.nvrtcCreateProgram(C.byref(p),src,b'asc.cu',0,None,None)==0
 opts=(C.c_char_p*2)(f'--gpu-architecture=compute_{arch}'.encode(),b'--fmad=false')
 status=lib.nvrtcCompileProgram(p,2,opts)
 l=C.c_size_t();lib.nvrtcGetProgramLogSize(p,C.byref(l));buf=C.create_string_buffer(l.value);lib.nvrtcGetProgramLog(p,buf)
 Path(f'proof/nvrtc-{arch}.log').write_bytes(buf.value)
 print('compute',arch,'status',status,buf.value.decode(errors='replace'))
 if status:raise SystemExit(1)
 n=C.c_size_t();assert lib.nvrtcGetPTXSize(p,C.byref(n))==0;ptx=C.create_string_buffer(n.value);assert lib.nvrtcGetPTX(p,ptx)==0
 data=ptx.value
 for e in [b'.entry asc_route(',b'.entry asc_sweep(',b'.entry asc_snapshot(']:assert e in data,e
 Path(f'proof/asc-compute-{arch}.ptx').write_bytes(data)
 results.append(dict(arch=arch,compiled=True,executed=False,sha256=hashlib.sha256(data).hexdigest(),bytes=len(data)))
 assert lib.nvrtcDestroyProgram(C.byref(p))==0
Path('proof/nvrtc-report.json').write_text(json.dumps(results,indent=2))
print(results)
