"""Layer-2 owned independent verification gate for P1-7 TargetGrad & P1-8 FsFlare.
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
    p_tg = ROOT / "build" / "ACTargetGrad.ofx.bundle" / "Contents" / "Win64" / "ACTargetGrad.ofx"
    p_ff = ROOT / "build" / "ACFsFlare.ofx.bundle" / "Contents" / "Win64" / "ACFsFlare.ofx"
    assert runner.is_file() and p_tg.is_file() and p_ff.is_file()

    # 128x128 synthetic cel: left box white (1,1,1), right box green (0.1,0.8,0.2), transparent border
    cel = np.zeros((128, 128, 4), dtype=np.float32)
    cel[16:112, 16:64] = [1.0, 1.0, 1.0, 1.0]
    cel[16:112, 64:112] = [0.1, 0.8, 0.2, 1.0]

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        in_p = tdp / "cel.rgba32f"
        write_rgba32f(in_p, cel)

        # --- P1-7 TargetGrad Linear & Radial ---
        meta_id, out_id = run_ofx(runner, p_tg, in_p, tdp / "tg_id.rgba32f", ["opacity=0.0"])
        assert meta_id["pluginId"] == "com.46slv.ac.targetgrad"
        assert meta_id["group"] == "AC"
        check_hygiene(out_id, "tg_id")
        assert float(np.max(np.abs(out_id - cel))) < 1e-5, "TargetGrad opacity=0 must be identity"

        # Linear gradient targeting ONLY white box (targetAll=0, targetColor=1,1,1)
        meta_lin, out_lin = run_ofx(runner, p_tg, in_p, tdp / "tg_lin.rgba32f",
                                    ["gradMode=0", "startX=0.0", "startY=0.0", "endX=0.0", "endY=1.0",
                                     "startColor=1,0,0", "endColor=0,0,1", "targetAll=0", "targetColor=1,1,1",
                                     "opacity=1.0", "blendMode=0"], ["--bench-1080p"])
        check_hygiene(out_lin, "tg_lin")
        # Top of white box (y=20) should be redder than bottom (y=105)
        assert float(out_lin[20, 40, 0]) > float(out_lin[105, 40, 0]) + 0.3, "Linear vertical gradient failed"
        # Green box must remain UNCHANGED (target isolation!)
        assert float(np.max(np.abs(out_lin[20:108, 70:108, :] - cel[20:108, 70:108, :]))) < 1e-4, "TargetGrad leaked onto non-target color!"

        # Radial gradient
        _, out_rad = run_ofx(runner, p_tg, in_p, tdp / "tg_rad.rgba32f",
                             ["gradMode=1", "startX=0.5", "startY=0.5", "endX=0.5", "endY=0.9",
                              "startColor=1,1,0", "endColor=0,0,0", "targetAll=1", "opacity=1.0", "blendMode=0"])
        check_hygiene(out_rad, "tg_rad")
        assert float(out_rad[64, 64, 0]) > float(out_rad[20, 20, 0]) + 0.3, "Radial gradient center not brighter than edge"

        _, out_tg8 = run_ofx(runner, p_tg, in_p, tdp / "tg_b8.rgba32f",
                             ["gradMode=0", "startX=0.0", "startY=0.0", "endX=0.0", "endY=1.0",
                              "startColor=1,0,0", "endColor=0,0,1", "targetAll=0", "targetColor=1,1,1",
                              "opacity=1.0", "blendMode=0"], ["--bit-depth", "byte"])
        psnr_tg = psnr_db(out_lin, out_tg8)
        assert psnr_tg >= 45.0, f"TargetGrad Byte PSNR too low: {psnr_tg:.2f}"
        bench_tg = float(meta_lin.get("bench1080pMs", 0.0))
        assert bench_tg > 0.0

        # --- P1-8 FsFlare ---
        meta_fid, out_fid = run_ofx(runner, p_ff, in_p, tdp / "ff_id.rgba32f", ["radius=0.0"])
        assert meta_fid["pluginId"] == "com.46slv.ac.fsflare"
        assert meta_fid["group"] == "AC"
        check_hygiene(out_fid, "ff_id")
        assert float(np.max(np.abs(out_fid - cel))) < 1e-5, "FsFlare radius=0 must be identity"

        # With clipToAlpha=1, ZERO leak onto alpha==0
        meta_fc, out_fc = run_ofx(runner, p_ff, in_p, tdp / "ff_clip.rgba32f",
                                  ["radius=12.0", "intensity=1.5", "threshold=0.7", "clipToAlpha=1", "blendMode=0"],
                                  ["--bench-1080p"])
        check_hygiene(out_fc, "ff_clip")
        assert float(np.max(np.abs(out_fc[cel[:, :, 3] == 0.0]))) <= 1e-5, "FsFlare clipToAlpha leaked outside!"
        # With clipToAlpha=0, glow blooms into transparent region next to white box
        _, out_fu = run_ofx(runner, p_ff, in_p, tdp / "ff_unclip.rgba32f",
                            ["radius=12.0", "intensity=1.5", "threshold=0.7", "clipToAlpha=0", "blendMode=0"])
        check_hygiene(out_fu, "ff_unclip")
        assert float(np.mean(out_fu[40:80, 10:15, 3])) > 0.05, "FsFlare unclipped did not bloom outside white box"

        _, out_ff8 = run_ofx(runner, p_ff, in_p, tdp / "ff_b8.rgba32f",
                             ["radius=12.0", "intensity=1.5", "threshold=0.7", "clipToAlpha=1", "blendMode=0"],
                             ["--bit-depth", "byte"])
        psnr_ff = psnr_db(out_fc, out_ff8)
        assert psnr_ff >= 45.0, f"FsFlare Byte PSNR too low: {psnr_ff:.2f}"
        bench_ff = float(meta_fc.get("bench1080pMs", 0.0))
        assert bench_ff > 0.0

    fuse_p = ROOT / "fuse" / "AC_TargetGrad.fuse"
    assert fuse_p.is_file(), f"Missing {fuse_p}"
    txt = fuse_p.read_text(encoding="utf-8")
    for tok in ["FuRegisterClass", "AC_", "DCTL", "Process"]:
        assert tok in txt, f"AC_TargetGrad.fuse missing '{tok}'"

    print(f"[OK] P1-7 TargetGrad (PSNR={psnr_tg:.2f}dB, 1080p={bench_tg:.2f}ms) & P1-8 FsFlare (PSNR={psnr_ff:.2f}dB, 1080p={bench_ff:.2f}ms) verified")
    print("ALL P1-7/8 GRAD & FLARE GATE CHECKS PASSED")


if __name__ == "__main__":
    main()
