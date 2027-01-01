"""Layer-2 owned independent verification gate for P3-18 VFX & P3-19 Utility Filters.
Workers MUST NOT modify this file.
"""
import json
import math
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MAGIC = 0x32334752


def write_rgba32f(path: Path, arr: np.ndarray) -> None:
    h, w, _ = arr.shape
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", MAGIC, w, h))
        f.write(f32.tobytes())


def read_rgba32f(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    magic, w, h = struct.unpack("<III", raw[:12])
    assert magic == MAGIC
    return np.frombuffer(raw[12:], dtype=np.float32).reshape((h, w, 4)).copy()


def psnr_db(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 120.0
    return 10.0 * math.log10(1.0 / mse)


def run_ofx(runner: Path, plugin: Path, in_p: Path, out_p: Path, params: list, extra: list = None):
    cmd = [str(runner), "--plugin", str(plugin), "--input", str(in_p), "--output", str(out_p)]
    for p in params:
        cmd += ["--param", p]
    if extra:
        cmd += extra
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"ofx_host_runner failed:\nSTDERR: {res.stderr}\nSTDOUT: {res.stdout}"
    return json.loads(res.stdout), read_rgba32f(out_p)


def check_hygiene(arr: np.ndarray, label: str) -> None:
    assert np.all(np.isfinite(arr)), f"{label}: NaN/Inf!"
    assert np.min(arr[:, :, 3]) >= -1e-5 and np.max(arr[:, :, 3]) <= 1.0 + 1e-5, f"{label}: alpha out of [0,1]"
    zero_a = arr[:, :, 3] <= 0.0
    if np.any(zero_a):
        assert float(np.max(np.abs(arr[zero_a, :3]))) <= 1e-5, f"{label}: alpha==0 fringe!"


def main() -> None:
    runner = ROOT / "build" / "Release" / "ofx_host_runner.exe"
    p_vfx = ROOT / "build" / "ACVFX.ofx.bundle" / "Contents" / "Win64" / "ACVFX.ofx"
    p_flt = ROOT / "build" / "ACFilters.ofx.bundle" / "Contents" / "Win64" / "ACFilters.ofx"
    assert runner.is_file() and p_vfx.is_file() and p_flt.is_file()

    # 128x128 synthetic cel with gradient interior + transparent border
    yy, xx = np.mgrid[0:128, 0:128]
    cel = np.zeros((128, 128, 4), dtype=np.float32)
    cel[16:112, 16:112, 0] = xx[16:112, 16:112] / 127.0
    cel[16:112, 16:112, 1] = yy[16:112, 16:112] / 127.0
    cel[16:112, 16:112, 2] = 0.4
    cel[16:112, 16:112, 3] = 1.0

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        in_p = tdp / "cel.rgba32f"
        write_rgba32f(in_p, cel)

        # --- P3-18 VFX: determinism + all 4 modes ---
        meta_v1, out_v1 = run_ofx(runner, p_vfx, in_p, tdp / "v1.rgba32f",
                                  ["vfxMode=0", "density=1.5", "intensity=1.0", "seed=77"], ["--bench-1080p"])
        _, out_v2 = run_ofx(runner, p_vfx, in_p, tdp / "v2.rgba32f",
                            ["vfxMode=0", "density=1.5", "intensity=1.0", "seed=77"])
        _, out_v3 = run_ofx(runner, p_vfx, in_p, tdp / "v3.rgba32f",
                            ["vfxMode=0", "density=1.5", "intensity=1.0", "seed=88"])
        assert meta_v1["pluginId"] == "com.46slv.ac.vfx"
        check_hygiene(out_v1, "Sputtering")
        assert float(np.max(np.abs(out_v1 - out_v2))) == 0.0, "VFX not deterministic for same seed!"
        assert float(np.mean(np.abs(out_v1 - out_v3))) > 1e-4, "VFX did not change for different seed!"
        for m in [1, 2, 3]:
            _, om = run_ofx(runner, p_vfx, in_p, tdp / f"vfx_{m}.rgba32f", [f"vfxMode={m}", "seed=77"])
            check_hygiene(om, f"VFX_{m}")
        _, out_v8 = run_ofx(runner, p_vfx, in_p, tdp / "v8.rgba32f",
                            ["vfxMode=0", "density=1.5", "intensity=1.0", "seed=77"], ["--bit-depth", "byte"])
        psnr_vfx = psnr_db(out_v1, out_v8)
        assert psnr_vfx >= 45.0
        bench_vfx = float(meta_v1.get("bench1080pMs", 0.0))
        assert bench_vfx > 0.0

        # --- P3-19 Utility Filters: all 12 modes + semantic checks ---
        # Posterization (mode=8)
        meta_p, out_p = run_ofx(runner, p_flt, in_p, tdp / "post.rgba32f",
                                ["filterMode=8", "levels=4"], ["--bench-1080p"])
        assert meta_p["pluginId"] == "com.46slv.ac.filters"
        check_hygiene(out_p, "Posterization")
        # ColorSpaceInvert (mode=11): invert twice == identity!
        _, out_inv1 = run_ofx(runner, p_flt, in_p, tdp / "inv1.rgba32f", ["filterMode=11"])
        check_hygiene(out_inv1, "Invert1")
        _, out_inv2 = run_ofx(runner, p_flt, tdp / "inv1.rgba32f", tdp / "inv2.rgba32f", ["filterMode=11"])
        assert float(np.max(np.abs(out_inv2 - cel))) < 1e-5, "Double ColorSpaceInvert must recover original!"
        # LogicGray (mode=4): R==G==B inside opaque region
        _, out_gr = run_ofx(runner, p_flt, in_p, tdp / "gray.rgba32f", ["filterMode=4"])
        check_hygiene(out_gr, "LogicGray")
        assert float(np.max(np.abs(out_gr[20:100, 20:100, 0] - out_gr[20:100, 20:100, 2]))) < 1e-4, "LogicGray not grayscale!"
        # All remaining modes hygiene check
        for m in [0, 1, 2, 3, 5, 6, 7, 9, 10]:
            _, om = run_ofx(runner, p_flt, in_p, tdp / f"flt_{m}.rgba32f",
                            [f"filterMode={m}", "blockSize=8", "levels=4", "seed=5"])
            check_hygiene(om, f"Filter_{m}")
        _, out_p8 = run_ofx(runner, p_flt, in_p, tdp / "post8.rgba32f",
                            ["filterMode=8", "levels=4"], ["--bit-depth", "byte"])
        psnr_flt = psnr_db(out_p, out_p8)
        assert psnr_flt >= 45.0
        bench_flt = float(meta_p.get("bench1080pMs", 0.0))
        assert bench_flt > 0.0

    for fn in ["AC_Posterization.fuse", "AC_Mosaic.fuse", "AC_Threshold.fuse"]:
        fp = ROOT / "fuse" / fn
        assert fp.is_file(), f"Missing Fuse: {fp}"
        txt = fp.read_text(encoding="utf-8")
        assert "CT_OptoTool" not in txt, f"{fn} must NOT use CT_OptoTool!"
        for tok in ["FuRegisterClass", "CT_Tool", "AC_", "DCTL", "Process"]:
            assert tok in txt, f"{fn} missing '{tok}'"

    print(f"[OK] P3-18 VFX (PSNR={psnr_vfx:.2f}dB, {bench_vfx:.2f}ms) & P3-19 Filters (PSNR={psnr_flt:.2f}dB, {bench_flt:.2f}ms) + 3 CT_Tool Fuses verified")
    print("ALL P3 VFX & FILTERS GATE CHECKS PASSED")


if __name__ == "__main__":
    main()
