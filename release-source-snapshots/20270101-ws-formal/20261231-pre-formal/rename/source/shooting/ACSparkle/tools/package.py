from pathlib import Path
import zipfile,hashlib,json
q=Path(__file__).resolve().parents[1]
files=[]
for d in ('src','vendor','licenses','tests','tools'):
 files+=sorted(x for x in (q/d).rglob('*') if x.is_file() and x.suffix not in ('.pyc','.obj','.pdb'))
files += [q/'README-JA.md',q/'build_win64.cmd',q/'dist/ACSparkle.ofx.bundle/Contents/Win64/ACSparkle.ofx']
proof=['cpu-dll.log','gpu-dll.log','gpu-monitor.csv','nvrtc-result.json','host-project.json','host-render-receipts.json','host-pixel-receipt.json','host-checks.json','host-motion-receipt.json','final-integrity.json','host-particles-fhd.png','Sparkle-Circle-CDS-QA-final.comp','Sparkle-Circle-CDS-QA-final.drp','Sparkle-Circle-Resolve-comparison.png','AC-Circle-to-Sparkle-Resolve-silent.mp4','preview-receipt.json','AC-Sparkle-silent-preview.mp4']
files += [q/'proof'/x for x in proof]
assert all(x.is_file() for x in files)
assert len(files)==len(set(files))
manifest=''.join(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(q).as_posix()}\n' for f in files)
dst=q/'AC-Sparkle-v0.1-Win64-CUDA-Trial.zip'
assert not dst.exists()
with zipfile.ZipFile(dst,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
 for f in files:z.write(f,f.relative_to(q).as_posix())
 z.writestr('SHA256-MANIFEST.txt',manifest)
with zipfile.ZipFile(dst) as z:
 assert z.testzip() is None
 for row in manifest.splitlines():
  sha,name=row.split('  ',1);assert hashlib.sha256(z.read(name)).hexdigest()==sha
 result={'sha256':hashlib.sha256(dst.read_bytes()).hexdigest(),'bytes':dst.stat().st_size,'files':len(z.namelist()),'manifest_verified':True}
(q/'proof/package-receipt.json').write_text(json.dumps(result,indent=2))
print(result)

