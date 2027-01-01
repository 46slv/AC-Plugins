"""Generate the optional exact SM86 binary for the unchanged AAA CUDA source.

No GPU access, driver context, nvcc, or download needed. NVRTC is selected
explicitly from an existing toolkit/Resolve installation. The runtime keeps
the original NVRTC route for all unsupported devices/load failures.
"""
from pathlib import Path
import argparse,ctypes,hashlib,json,os,re,time
p=argparse.ArgumentParser()
p.add_argument('--nvrtc',required=True,type=Path);p.add_argument('--kernel',required=True,type=Path);p.add_argument('--header',required=True,type=Path);p.add_argument('--receipt',required=True,type=Path);p.add_argument('--cubin',required=True,type=Path)
args=p.parse_args()
source=args.kernel.read_text('utf8')
source=source.split('R"CUDA(',1)[1].rsplit(')CUDA"',1)[0].encode('utf8')
source_sha=hashlib.sha256(source).hexdigest()
fnv=14695981039346656037
for byte in source:fnv=((fnv^byte)*1099511628211)&0xffffffffffffffff
dll=args.nvrtc.resolve(strict=True); handle=os.add_dll_directory(str(dll.parent))
# Preserve the loader's existing local builtins search path.
for b in sorted(dll.parent.glob('nvrtc-builtins64_*.dll')):
 try:ctypes.WinDLL(str(b))
 except OSError:pass
n=ctypes.CDLL(str(dll))
I=ctypes.c_int; V=ctypes.c_void_p; S=ctypes.c_size_t; C=ctypes.c_char_p
def sig(name,args):
 f=getattr(n,name);f.restype=I;f.argtypes=args;return f
ver=sig('nvrtcVersion',[ctypes.POINTER(I),ctypes.POINTER(I)])
create=sig('nvrtcCreateProgram',[ctypes.POINTER(V),C,C,I,ctypes.POINTER(C),ctypes.POINTER(C)])
compile_=sig('nvrtcCompileProgram',[V,I,ctypes.POINTER(C)])
get_logsize=sig('nvrtcGetProgramLogSize',[V,ctypes.POINTER(S)])
get_log=sig('nvrtcGetProgramLog',[V,V])
destroy=sig('nvrtcDestroyProgram',[ctypes.POINTER(V)])
major,minor=I(),I();assert ver(ctypes.byref(major),ctypes.byref(minor))==0
def build(arch,format_):
 prog=V();assert create(ctypes.byref(prog),source,b'aaa_item219.cu',0,None,None)==0
 args_=(C*1)(f'--gpu-architecture={arch}'.encode())
 t=time.perf_counter();rc=compile_(prog,1,args_);elapsed=(time.perf_counter()-t)*1000
 logsize=S();get_logsize(prog,ctypes.byref(logsize));log=ctypes.create_string_buffer(max(1,logsize.value));get_log(prog,log)
 try:
  if rc:raise RuntimeError(log.value.decode('utf8','replace'))
  size=S();fsize=sig('nvrtcGet'+format_+'Size',[V,ctypes.POINTER(S)])
  fget=sig('nvrtcGet'+format_,[V,V])
  assert fsize(prog,ctypes.byref(size))==0 and size.value>0
  buf=ctypes.create_string_buffer(size.value);assert fget(prog,buf)==0
  return buf.raw,dict(arch=arch,format=format_,compile_ms=elapsed,bytes=size.value,sha256=hashlib.sha256(buf.raw).hexdigest())
 finally:destroy(ctypes.byref(prog))
ptx,pr=build('compute_86','PTX')
cub,cr=build('sm_86','CUBIN');assert cub[:4]==b'\x7fELF'
args.cubin.write_bytes(cub)
head=("#pragma once\n// Generated from aaa_cuda_kernels.h by tools/generate_aaa_sm86.py.\n"
      f"// CUDA source SHA256 {source_sha}; NVRTC {major.value}.{minor.value}; binary SHA256 {cr['sha256']}.\n"
      f"static constexpr unsigned long long kAAA_sm86_source_fnv = 0x{fnv:016x}ULL;\n"
      "alignas(8) static constexpr unsigned char kAAA_sm86_cubin[] = {\n")
lines=['    '+','.join(f'0x{x:02x}' for x in cub[i:i+16])+',' for i in range(0,len(cub),16)]
args.header.write_text(head+'\n'.join(lines)+'\n};\n','utf8')
receipt=dict(source_sha256=source_sha,nvrtc_version=f'{major.value}.{minor.value}',nvrtc_dll_sha256=hashlib.sha256(dll.read_bytes()).hexdigest(),ptx=pr,cubin=cr,options='explicit arch only; same source/math, no fast math')
args.receipt.write_text(json.dumps(receipt,indent=2),'utf8')
print(json.dumps(receipt,indent=2))
