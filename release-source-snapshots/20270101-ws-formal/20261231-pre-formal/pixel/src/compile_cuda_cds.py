import ctypes as C, pathlib, os, json, hashlib, sys
root=pathlib.Path(__file__).resolve().parent
out=pathlib.Path(sys.argv[1]).resolve();out.mkdir(parents=True,exist_ok=True)
install=pathlib.Path(r'C:\Program Files\Blackmagic Design\DaVinci Resolve')
# Use the exact NVRTC already bundled with Resolve, not download an SDK.
os.environ["PATH"]=str(install)+os.pathsep+os.environ.get("PATH","")
with os.add_dll_directory(str(install)):
 builtins=C.WinDLL(str(install/"nvrtc-builtins64_128.dll"))
 lib=C.CDLL(str(install/'nvrtc64_120_0.dll'))
 ptype=C.c_void_p
 def bind(n,args):
  f=getattr(lib,n);f.argtypes=args;f.restype=C.c_int;return f
 create=bind('nvrtcCreateProgram',[C.POINTER(ptype),C.c_char_p,C.c_char_p,C.c_int,C.POINTER(C.c_char_p),C.POINTER(C.c_char_p)])
 compile=bind('nvrtcCompileProgram',[ptype,C.c_int,C.POINTER(C.c_char_p)])
 getls=bind('nvrtcGetProgramLogSize',[ptype,C.POINTER(C.c_size_t)])
 getlog=bind('nvrtcGetProgramLog',[ptype,C.c_char_p])
 destroy=bind('nvrtcDestroyProgram',[C.POINTER(ptype)])
 version=bind('nvrtcVersion',[C.POINTER(C.c_int),C.POINTER(C.c_int)])
 ma=C.c_int();mi=C.c_int();assert version(C.byref(ma),C.byref(mi))==0
 headers=(C.c_char_p*3)((root/'pixel_sort_common.h').read_bytes(),b'typedef long long int64_t;',b'// CUDA device math builtins')
 names=(C.c_char_p*3)(b'pixel_sort_common.h',b'stdint.h',b'math.h')
 src=(root/'pixel_sort_cuda.cu').read_bytes()
 pieces=['// AC Pixel Sort GPU compiled from the fixed candidate; CUDA SASS and PTX fallback.']
 results=[]
 for arch,var,kind in [('sm_86','kAcpsSm86','CUBIN'),('sm_89','kAcpsSm89','CUBIN'),('compute_86','kAcpsPtx86','PTX')]:
  prog=ptype();assert create(C.byref(prog),src,b'pixel_sort_cuda.cu',3,headers,names)==0
  opts=(C.c_char_p*3)(('--gpu-architecture='+arch).encode(),b'--std=c++17',b'--fmad=false')
  rc=compile(prog,3,opts)
  n=C.c_size_t();getls(prog,C.byref(n));buf=C.create_string_buffer(n.value);getlog(prog,buf)
  (out/(arch+'.nvrtc.log')).write_bytes(buf.value)
  print(arch,rc,buf.value.decode(errors='replace'),flush=True)
  if rc:raise RuntimeError(f'NVRTC {arch} failed ({rc})')
  fsz=bind('nvrtcGet'+kind+'Size',[ptype,C.POINTER(C.c_size_t)])
  fget=bind('nvrtcGet'+kind,[ptype,C.c_char_p])
  assert fsz(prog,C.byref(n))==0
  data=C.create_string_buffer(n.value);assert fget(prog,data)==0
  raw=data.raw
  if kind=='CUBIN':assert raw[:4]==b'\x7fELF'
  else:assert all(x in raw for x in [b'acps_scan_warp',b'acps_pack',b'acps_sort',b'acps_unpack'])
  p=out/(arch+'.'+kind.lower());p.write_bytes(raw)
  pieces.append('inline constexpr unsigned char '+var+'[] = {\n'+',\n'.join(','.join(str(v) for v in raw[i:i+48]) for i in range(0,len(raw),48))+'\n};')
  results.append(dict(arch=arch,kind=kind,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
  assert destroy(C.byref(prog))==0
 (out/'acps_ptx.h').write_text('\n'.join(pieces)+'\n',encoding='ascii')
 (out/'nvrtc-report.json').write_text(json.dumps(dict(nvrtc=f'{ma.value}.{mi.value}',results=results),indent=2))
 print(json.dumps(results),flush=True)
