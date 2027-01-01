from pathlib import Path
import ctypes as C,hashlib,json,sys
D=Path(__file__).resolve().parent.parent
src=(D/'src/cel_replace_shared.h').read_text()+'\n'+(D/'src/fast_signed_shared.h').read_text().replace('#include "cel_replace_shared.h"','')+'\n'+(D/'src/fast_signed_cuda.cu').read_text().replace('#include "fast_signed_shared.h"','')
lib=C.CDLL(str(Path(sys.argv[1]).resolve()))
for n,args in [('nvrtcCreateProgram',[C.POINTER(C.c_void_p),C.c_char_p,C.c_char_p,C.c_int,C.c_void_p,C.c_void_p]),('nvrtcCompileProgram',[C.c_void_p,C.c_int,C.POINTER(C.c_char_p)]),('nvrtcGetProgramLogSize',[C.c_void_p,C.POINTER(C.c_size_t)]),('nvrtcGetProgramLog',[C.c_void_p,C.c_void_p]),('nvrtcGetPTXSize',[C.c_void_p,C.POINTER(C.c_size_t)]),('nvrtcGetPTX',[C.c_void_p,C.c_void_p]),('nvrtcDestroyProgram',[C.POINTER(C.c_void_p)]),('nvrtcGetCUBINSize',[C.c_void_p,C.POINTER(C.c_size_t)]),('nvrtcGetCUBIN',[C.c_void_p,C.c_void_p])]:
 f=getattr(lib,n);f.argtypes=args;f.restype=C.c_int
kernels=['fg_class','fg_seed_dist','fg_wave','fg_add','fg_output','fg_box_init','fg_box_seed','fg_seed_region','fg_wave_region','fg_add_region'];report=[];header='#pragma once\n'
for a in ['86','89']:
 p=C.c_void_p();assert lib.nvrtcCreateProgram(C.byref(p),src.encode(),b'fast_signed.cu',0,None,None)==0
 opts=(C.c_char_p*3)(f'--gpu-architecture=compute_{a}'.encode(),b'--fmad=false',b'--std=c++17')
 rc=lib.nvrtcCompileProgram(p,3,opts);n=C.c_size_t();assert lib.nvrtcGetProgramLogSize(p,C.byref(n))==0;buf=C.create_string_buffer(n.value);lib.nvrtcGetProgramLog(p,buf)
 (D/'proof'/f'nvrtc-{a}.log').write_bytes(buf.value);print(a,rc,buf.value.decode(errors='replace'),flush=True);assert rc==0
 assert lib.nvrtcGetPTXSize(p,C.byref(n))==0;buf=C.create_string_buffer(n.value);assert lib.nvrtcGetPTX(p,buf)==0;raw=buf.value
 assert all(('.entry '+k+'(').encode()in raw for k in kernels)
 (D/'proof'/f'compute-{a}.ptx').write_bytes(raw);vals=list(raw)+[0];header+=f'static const char fg_ptx_{a}[] = {{\n'
 for k in range(0,len(vals),32):header+=','.join(str(x)for x in vals[k:k+32])+',\n'
 header+='};\n'
 report.append({'arch':a,'compiled':True,'executed':False,'kernels':kernels,'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()});lib.nvrtcDestroyProgram(C.byref(p))
# Architecture-targeted cubins for fast first render. PTX remains compatible
# fallback for a module/function load failure at the requested architecture.
for a in ['86','89']:
 p=C.c_void_p();assert lib.nvrtcCreateProgram(C.byref(p),src.encode(),b'fast_signed.cu',0,None,None)==0
 opts=(C.c_char_p*3)(f'--gpu-architecture=sm_{a}'.encode(),b'--fmad=false',b'--std=c++17')
 rc=lib.nvrtcCompileProgram(p,3,opts);n=C.c_size_t();assert lib.nvrtcGetProgramLogSize(p,C.byref(n))==0;buf=C.create_string_buffer(n.value);lib.nvrtcGetProgramLog(p,buf)
 (D/'proof'/f'cubin-{a}.log').write_bytes(buf.value);print('sm',a,rc,buf.value.decode(errors='replace'),flush=True);assert rc==0
 assert lib.nvrtcGetCUBINSize(p,C.byref(n))==0;buf=C.create_string_buffer(n.value);assert lib.nvrtcGetCUBIN(p,buf)==0;raw=buf.raw
 assert raw[:4]==bytes([127])+b'ELF'
 (D/'proof'/f'sm-{a}.cubin').write_bytes(raw);header+=f'static const unsigned char fg_cubin_{a}[] = {{\n'
 for k in range(0,len(raw),32):header+=','.join(str(x)for x in raw[k:k+32])+',\n'
 header+='};\n'
 report.append({'arch':a,'compiled':True,'executed':False,'format':'cubin','kernels':kernels,'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()});lib.nvrtcDestroyProgram(C.byref(p))
(D/'src/fast_signed_ptx.h').write_text(header);(D/'proof/nvrtc-report.json').write_text(json.dumps(report,indent=2))
