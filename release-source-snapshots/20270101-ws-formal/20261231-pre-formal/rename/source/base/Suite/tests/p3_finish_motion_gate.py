"""Layer-2 owned independent verification gate for P3-16 FinishFX, P3-17 ActionLines & Item 205 A1-A3 AnimeMotion.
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
    p_fx = ROOT / "build" / "ACFinishFX.ofx.bundle" / "Contents" / "Win64" / "ACFinishFX.ofx"
    p_al = ROOT / "build" / "ACActionLines.ofx.bundle" / "Contents" / "Win64" / "ACActionLines.ofx"
    p_am = ROOT / "build" / "ACAnimeMotion.ofx.bundle" / "Contents" / "Win64" / "ACAnimeMotion.ofx"
    assert runner.is_file() and p_fx.is_file() and p_al.is_file() and p_am.is_file()

    cel = np.zeros((128, 128, 4), dtype=np.float32)
    cel[24:104, 24:104] = [0.6, 0.5, 0.4, 1.0]
    cel[62:66, 28:100] = [0.05, 0.05, 0.05, 1.0]

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        in_p = tdp / "cel.rgba32f"
        write_rgba32f(in_p, cel)

        # --- P3-16 FinishFX: determinism + all 5 modes ---
        meta_g1, out_g1 = run_ofx(runner, p_fx, in_p, tdp / "g1.rgba32f",
                                  ["fxMode=3", "amount=0.2", "seed=42", "frame=5"], ["--bench-1080p"])
        _, out_g2 = run_ofx(runner, p_fx, in_p, tdp / "g2.rgba32f",
                            ["fxMode=3", "amount=0.2", "seed=42", "frame=5"])
        _, out_g3 = run_ofx(runner, p_fx, in_p, tdp / "g3.rgba32f",
                            ["fxMode=3", "amount=0.2", "seed=99", "frame=5"])
        assert meta_g1["pluginId"] == "com.46slv.ac.finishfx"
        check_hygiene(out_g1, "Grain")
        assert float(np.max(np.abs(out_g1 - out_g2))) == 0.0, "Grain not deterministic for same seed!"
        assert float(np.mean(np.abs(out_g1 - out_g3))) > 1e-3, "Grain did not change for different seed!"
        for m in [0, 1, 2, 4]:
            _, om = run_ofx(runner, p_fx, in_p, tdp / f"fx_{m}.rgba32f",
                            [f"fxMode={m}", "amplitude=4.0", "shiftX=3.0", "amount=0.2", "seed=7", "frame=2"])
            check_hygiene(om, f"FinishFX_{m}")
        _, out_g8 = run_ofx(runner, p_fx, in_p, tdp / "g8.rgba32f",
                            ["fxMode=3", "amount=0.2", "seed=42", "frame=5"], ["--bit-depth", "byte"])
        psnr_fx = psnr_db(out_g1, out_g8)
        assert psnr_fx >= 45.0
        bench_fx = float(meta_g1.get("bench1080pMs", 0.0))
        assert bench_fx > 0.0

        # --- P3-17 ActionLines: determinism + all 4 modes ---
        meta_a1, out_a1 = run_ofx(runner, p_al, in_p, tdp / "al1.rgba32f",
                                  ["lineMode=0", "density=1.2", "opacity=0.8", "seed=12"], ["--bench-1080p"])
        _, out_a2 = run_ofx(runner, p_al, in_p, tdp / "al2.rgba32f",
                            ["lineMode=0", "density=1.2", "opacity=0.8", "seed=12"])
        assert meta_a1["pluginId"] == "com.46slv.ac.actionlines"
        check_hygiene(out_a1, "BurstLines")
        assert float(np.max(np.abs(out_a1 - out_a2))) == 0.0, "ActionLines not deterministic!"
        assert float(np.mean(np.abs(out_a1 - cel))) > 1e-3, "ActionLines produced no visible lines!"
        for m in [1, 2, 3]:
            _, om = run_ofx(runner, p_al, in_p, tdp / f"al_{m}.rgba32f", [f"lineMode={m}", "seed=12"])
            check_hygiene(om, f"ActionLines_{m}")
        _, out_a8 = run_ofx(runner, p_al, in_p, tdp / "al8.rgba32f",
                            ["lineMode=0", "density=1.2", "opacity=0.8", "seed=12"], ["--bit-depth", "byte"])
        psnr_al = psnr_db(out_a1, out_a8)
        assert psnr_al >= 45.0
        bench_al = float(meta_a1.get("bench1080pMs", 0.0))
        assert bench_al > 0.0

        # --- Item 205 A1-A3 AnimeMotion: holdFrames quantization + all 4 modes ---
        meta_m0, out_m0 = run_ofx(runner, p_am, in_p, tdp / "am0.rgba32f",
                                  ["motionMode=0", "amplitude=3.0", "holdFrames=4", "frame=0", "seed=5"], ["--bench-1080p"])
        _, out_m2 = run_ofx(runner, p_am, in_p, tdp / "am2.rgba32f",
                            ["motionMode=0", "amplitude=3.0", "holdFrames=4", "frame=2", "seed=5"])
        _, out_m4 = run_ofx(runner, p_am, in_p, tdp / "am4.rgba32f",
                            ["motionMode=0", "amplitude=3.0", "holdFrames=4", "frame=4", "seed=5"])
        assert meta_m0["pluginId"] == "com.46slv.ac.animemotion"
        check_hygiene(out_m0, "LineBoil")
        # frame 0 and frame 2 fall in same quantized bucket (floor(0/4)==floor(2/4)==0) -> EXACT match!
        assert float(np.max(np.abs(out_m0 - out_m2))) == 0.0, "LineBoil holdFrames quantization failed!"
        # frame 4 is next bucket -> must differ!
        assert float(np.mean(np.abs(out_m0 - out_m4))) > 1e-4, "LineBoil did not advance on next hold bucket!"
        for m in [1, 2, 3]:
            _, om = run_ofx(runner, p_am, in_p, tdp / f"am_mode_{m}.rgba32f",
                            [f"motionMode={m}", "amplitude=3.0", "holdFrames=3", "frame=5", "seed=5"])
            check_hygiene(om, f"AnimeMotion_{m}")
        _, out_m8 = run_ofx(runner, p_am, in_p, tdp / "am8.rgba32f",
                            ["motionMode=0", "amplitude=3.0", "holdFrames=4", "frame=0", "seed=5"], ["--bit-depth", "byte"])
        psnr_am = psnr_db(out_m0, out_m8)
        assert psnr_am >= 45.0
        bench_am = float(meta_m0.get("bench1080pMs", 0.0))
        assert bench_am > 0.0

    fuses = [
        "AC_CameraShake.fuse", "AC_RGBShifter.fuse", "AC_Grain.fuse",
        "AC_LineBoil.fuse", "AC_HeatHaze.fuse", "AC_Jitter.fuse",
    ]
    for fn in fuses:
        fp = ROOT / "fuse" / fn
        assert fp.is_file(), f"Missing Fuse: {fp}"
        txt = fp.read_text(encoding="utf-8")
        assert "CT_OptoTool" not in txt, f"{fn} must NOT use CT_OptoTool!"
        for tok in ["FuRegisterClass", "CT_Tool", "AC_", "DCTL", "Process"]:
            assert tok in txt, f"{fn} missing '{tok}'"

    print(f"[OK] P3-16 FinishFX (PSNR={psnr_fx:.2f}dB, {bench_fx:.2f}ms), P3-17 ActionLines (PSNR={psnr_al:.2f}dB, {bench_al:.2f}ms), A1-A3 AnimeMotion (PSNR={psnr_am:.2f}dB, {bench_am:.2f}ms) + 6 CT_Tool Fuses verified")
    print("ALL P3 FINISH & MOTION GATE CHECKS PASSED")


if __name__ == "__main__":
    main()
