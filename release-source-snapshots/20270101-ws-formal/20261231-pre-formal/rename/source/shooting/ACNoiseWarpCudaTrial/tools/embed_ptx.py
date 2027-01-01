from pathlib import Path
import hashlib
p86=Path('proof/anf-compute-86.ptx')
p89=Path('proof/anf-compute-89.ptx')
# Compact upgrade omits byte-identical PTX except target line; verify original independent NVRTC SHA.
import json
receipts={x["arch"]:x["sha256"] for x in json.loads(Path("proof/nvrtc-report.json").read_text())}
if not p89.exists():
    source=p86.read_bytes()
    assert source.count(b".target sm_86\n")==1
    candidate=source.replace(b".target sm_86\n",b".target sm_89\n",1)
    assert hashlib.sha256(candidate).hexdigest()==receipts["89"]
    p89.write_bytes(candidate)
pieces=["#pragma once"]
for arch,p in (("86",p86),("89",p89)):
    data=p.read_bytes()
    assert hashlib.sha256(data).hexdigest()==receipts[arch],arch
    assert all(x<128 for x in data)
    # Numeric ASCII initializers avoid MSVC string literal size limits.
    lines=[",".join(str(x) for x in data[i:i+48]) for i in range(0,len(data),48)]
    pieces.append("inline constexpr char ptx"+arch+"[] = {\n"+",\n".join(lines)+",\n0};")
Path("src/embedded_ptx.h").write_text("\n".join(pieces)+"\n")
