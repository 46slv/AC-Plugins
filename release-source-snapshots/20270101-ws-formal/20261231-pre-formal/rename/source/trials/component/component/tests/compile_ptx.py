from pathlib import Path
import ctypes as C,hashlib,json,sys
D=Path(__file__).resolve().parent.parent;src=(D/'src/cel_replace_shared.h').read_text()+'\n'+(D/'src/cel_component_delta_shared.h').read_text().replace('#include "cel_replace_shared.h"','')+'\n'+(D/'src/cel_component_delta_cuda.cu').read_text().replace('#include "cel_component_delta_shared.h"','')
lib=C.CDLL(str(Path(sys.argv[1]).resolve()))
for n,args in [('nvrtcCreateProgram',[C.POINTER(C.c_void_p),C.c_char_p,C.c_char_p,C.c_int,C.c_void_p,C.c_void_p]),('nvrtcCompileProgram',[C.c_void_p,C.c_int,C.POINTER(C.c_char_p)]),('nvrtcGetProgramLogSize',[C.c_void_p,C.POINTER(C.c_size_t)]),('nvrtcGetProgramLog',[C.c_void_p,C.c_void_p]),('nvrtcGetPTXSize',[C.c_void_p,C.POINTER(C.c_size_t)]),('nvrtcGetPTX',[C.c_void_p,C.c_void_p]),('nvrtcDestroyProgram',[C.POINTER(C.c_void_p)])]:
 f=getattr(lib,n);f.argtypes=args;f.restype=C.c_int
reports=[];header='#pragma once\n'
for a in ['86','89']:
 prog=C.c_void_p();assert lib.nvrtcCreateProgram(C.byref(prog),src.encode(),b'cel_component_delta.cu',0,None,None)==0
 opts=(C.c_char_p*3)(f'--gpu-architecture=compute_{a}'.encode(),b'--fmad=false',b'--std=c++17')
 rc=lib.nvrtcCompileProgram(prog,3,opts);n=C.c_size_t();assert lib.nvrtcGetProgramLogSize(prog,C.byref(n))==0;buf=C.create_string_buffer(n.value);lib.nvrtcGetProgramLog(prog,buf)
 (D/'proof'/f'delta-nvrtc-{a}.log').write_bytes(buf.value);print(a,rc,buf.value.decode(errors='replace'),flush=True);assert rc==0
 assert lib.nvrtcGetPTXSize(prog,C.byref(n))==0;buf=C.create_string_buffer(n.value);assert lib.nvrtcGetPTX(prog,buf)==0;raw=buf.value
 assert b'.entry cp_delta(' in raw
 (D/'proof'/f'delta-compute-{a}.ptx').write_bytes(raw)
 vals=list(raw)+[0];header+=f'static const char delta_ptx_{a}[] = {{\n'
 for k in range(0,len(vals),32):header+=','.join(str(x) for x in vals[k:k+32])+',\n'
 header+='};\n'
 reports.append({'arch':a,'compiled':True,'executed':False,'kernel':'cp_delta','bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()});lib.nvrtcDestroyProgram(C.byref(prog))
(D/'src/cel_component_delta_ptx.h').write_text(header)
(D/'proof/delta-nvrtc-report.json').write_text(json.dumps(reports,indent=2))
