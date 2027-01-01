from pathlib import Path
import sys
a,b,out=map(Path,sys.argv[1:4])
s='// Generated from CUDA compiler PTX; do not edit.\n'
for name,path in [('kAcpsPtx86',a),('kAcpsPtx89',b)]:
 text=path.read_text(encoding='ascii')
 assert ')ACPSPTX"' not in text
 s+='static const char '+name+'[] = R"ACPSPTX('+text+')ACPSPTX";\n'
out.write_text(s,encoding='ascii')
