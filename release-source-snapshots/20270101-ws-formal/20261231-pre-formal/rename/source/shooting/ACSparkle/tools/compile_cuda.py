
import ctypes as C,os,json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1]; os.chdir(root)
install=Path(r'C:\Program Files\Blackmagic Design\DaVinci Resolve')
dll=install/'nvrtc64_120_0.dll'
with os.add_dll_directory(str(install)):
 lib=C.CDLL(str(dll))
 for n,args in [('nvrtcCreateProgram',[C.POINTER(C.c_void_p),C.c_char_p,C.c_char_p,C.c_int,C.c_void_p,C.c_void_p]),('nvrtcCompileProgram',[C.c_void_p,C.c_int,C.POINTER(C.c_char_p)]),('nvrtcGetProgramLogSize',[C.c_void_p,C.POINTER(C.c_size_t)]),('nvrtcGetProgramLog',[C.c_void_p,C.c_void_p]),('nvrtcGetPTXSize',[C.c_void_p,C.POINTER(C.c_size_t)]),('nvrtcGetPTX',[C.c_void_p,C.c_void_p]),('nvrtcGetCUBINSize',[C.c_void_p,C.POINTER(C.c_size_t)]),('nvrtcGetCUBIN',[C.c_void_p,C.c_void_p]),('nvrtcDestroyProgram',[C.POINTER(C.c_void_p)])]:
  f=getattr(lib,n);f.argtypes=args;f.restype=C.c_int
 src=(root/'src/sparkle_abi.h').read_bytes()+b'\n'+(root/'src/sparkle_shared.h').read_bytes()+b'\n'+(root/'src/sparkle_cuda.cu').read_bytes().replace(b'#include "sparkle_abi.h"',b'').replace(b'#include "sparkle_shared.h"',b'')
 result=[];pieces=['#pragma once']
 for arch,name,kind in [('sm_86','sparkleSm86','CUBIN'),('sm_89','sparkleSm89','CUBIN'),('compute_75','sparklePtx75','PTX')]:
  p=C.c_void_p();assert lib.nvrtcCreateProgram(C.byref(p),src,b'acsparkle.cu',0,None,None)==0
  opts=(C.c_char_p*3)(('--gpu-architecture='+arch).encode(),b'--fmad=false',b'--std=c++14');status=lib.nvrtcCompileProgram(p,3,opts)
  l=C.c_size_t();lib.nvrtcGetProgramLogSize(p,C.byref(l));buf=C.create_string_buffer(l.value);lib.nvrtcGetProgramLog(p,buf)
  (root/f'proof/nvrtc-{arch}.log').write_bytes(buf.value);print(arch,status,buf.value.decode(errors='replace'),flush=True)
  assert status==0
  n=C.c_size_t();assert getattr(lib,'nvrtcGet'+kind+'Size')(p,C.byref(n))==0;out=C.create_string_buffer(n.value);assert getattr(lib,'nvrtcGet'+kind)(p,out)==0
  data=out.raw
  if kind=='CUBIN':assert data[:4]==b'\x7fELF'
  else:assert b'.entry ac_sparkle(' in data
  (root/f'proof/{arch}.{kind.lower()}').write_bytes(data)
  pieces.append('inline constexpr unsigned char '+name+'[] = {\n'+',\n'.join(','.join(str(v) for v in data[i:i+48]) for i in range(0,len(data),48))+'\n};')
  result.append({'arch':arch,'kind':kind,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
  assert lib.nvrtcDestroyProgram(C.byref(p))==0
 (root/'src/embedded_sparkle.h').write_text('\n'.join(pieces)+'\n','utf8')
 (root/'proof/nvrtc-result.json').write_text(json.dumps({'source_sha256':hashlib.sha256(src).hexdigest(),'results':result},indent=2),'utf8')
 print(json.dumps(result),flush=True)
