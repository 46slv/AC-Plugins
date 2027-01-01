"""Resolve 1-frame smoke check: --check-only loads DaVinciResolveScript without modifying projects."""
import argparse
import json
import sys
from pathlib import Path

SCRIPTING_MODULES = Path(r"C:\ProgramData\Blackmagic Design\DaVinci Resolve\Support\Developer\Scripting\Modules")
OFX_CANDIDATES = [
    Path(r"C:\ProgramData\Blackmagic Design\DaVinci Resolve\Support\Developer\OpenFX"),
]
FUSE_DIRS = [
    Path(r"C:\Program Files\Blackmagic Design\DaVinci Resolve\Support\Developer\Editors"),
    Path(r"C:\ProgramData\Blackmagic Design\DaVinci Resolve\Support\Developer"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    result = {"status": "blocked", "reason": "", "resolveVersion": None, "ofxExists": False, "fuseExists": False}
    result["ofxExists"] = any(p.is_dir() for p in OFX_CANDIDATES)
    # Fuse presence is informational; look for any .fuse under Developer area (bounded scan).
    fuse_found = False
    for base in FUSE_DIRS:
        if base.is_dir():
            try:
                fuse_found = any(base.rglob("*.fuse"))
            except Exception:
                fuse_found = False
            if fuse_found:
                break
    result["fuseExists"] = bool(fuse_found)
    if not SCRIPTING_MODULES.is_dir() or not (SCRIPTING_MODULES / "DaVinciResolveScript.py").is_file():
        result["reason"] = f"DaVinciResolveScript not found at {SCRIPTING_MODULES}"
        print(json.dumps(result))
        return 0
    if str(SCRIPTING_MODULES) not in sys.path:
        sys.path.insert(0, str(SCRIPTING_MODULES))
    try:
        import DaVinciResolveScript as dvr  # noqa
    except Exception as e:
        result["reason"] = f"import DaVinciResolveScript failed: {e}"
        print(json.dumps(result))
        return 0
    try:
        resolve = dvr.scriptapp("Resolve")
    except Exception as e:
        result["reason"] = f"connect to Resolve failed: {e}"
        print(json.dumps(result))
        return 0
    if resolve is None:
        result["reason"] = "Resolve not running or external scripting disabled (status blocked, no fake PASS)"
        print(json.dumps(result))
        return 0
    try:
        ver = resolve.GetVersionString()
    except Exception:
        ver = None
    result["resolveVersion"] = ver
    result["status"] = "ok"
    result["reason"] = "connected to Resolve (read-only check, no project modification)"
    # Deliberately do NOT create/modify any project in --check-only mode.
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
