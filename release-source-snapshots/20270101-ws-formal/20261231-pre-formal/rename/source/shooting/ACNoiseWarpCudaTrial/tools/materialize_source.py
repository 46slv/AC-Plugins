"""Construct a NEW source tree from the verified CPU Compact ZIP and this upgrade folder.
Usage: python tools/materialize_source.py BASE_CPU.zip NEW_EMPTY_OR_NONEXISTING_DIRECTORY
No changes to original ZIP or existing source tree. No network or install operations.
"""
from pathlib import Path, PurePosixPath
import hashlib,sys,zipfile,shutil,json
src=Path(__file__).resolve().parent.parent; base=Path(sys.argv[1]); dest=Path(sys.argv[2]).resolve()
assert hashlib.sha256(base.read_bytes()).hexdigest()=="82e43ec2413c007bd39c2f164760fa43f3ecb6219bf2b6524d0a6e152d842f2b"
assert dest!=src.resolve() and not (dest.exists() and any(dest.iterdir()))
dest.mkdir(parents=True,exist_ok=True)
# Whitelist original SDK, source core and licenses only.
with zipfile.ZipFile(base) as z:
 for info in z.infolist():
  if not info.filename.startswith("ACNoiseWarpTrial/"):continue
  path=PurePosixPath(info.filename).relative_to("ACNoiseWarpTrial")
  if path==PurePosixPath("src/noise_core.h") or path.parts[0] in ("vendor","licenses"):
   if info.is_dir():continue
   assert not path.is_absolute() and ".." not in path.parts
   p=dest.joinpath(*path.parts);p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(info))
assert hashlib.sha256((dest/"src/noise_core.h").read_bytes()).hexdigest()=="26a76e7a40bb0f076571a5d439644093105c9e89361ead8a6f29c94fbb63131a"
manifest=json.loads((src/"MANIFEST-UPGRADE.json").read_text())
for file,meta in manifest.items():
 p=src/file;assert hashlib.sha256(p.read_bytes()).hexdigest()==meta["sha256"],file
 q=dest/file;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,q)
print("NEW independent source tree",dest)
