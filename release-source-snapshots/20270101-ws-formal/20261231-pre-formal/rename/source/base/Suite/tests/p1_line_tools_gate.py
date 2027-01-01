"""Layer-2 owned independent verification gate for P1-5 InkingLineBlur & P1-6 CellLineEraser.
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


def make_cel_with_lines() -> np.ndarray:
    # 128x128 cel: transparent outside box [16:112, 16:112],
    # left half light blue (0.6, 0.7, 0.9), right half darker blue (0.2, 0.3, 0.5),
    # 3px black ink line at y=64, 3px red trace line at x=64.
    img = np.zeros((128, 128, 4), dtype=np.float32)
    img[16:112, 16:64] = [0.6, 0.7, 0.9, 1.0]
    img[16:112, 64:112] = [0.2, 0.3, 0.5, 1.0]
    img[63:66, 20:108] = [0.0, 0.0, 0.0, 1.0]      # black ink line
    img[20:108, 63:66] = [1.0, 0.0, 0.0, 1.0]      # red trace line
    return img


def main() -> None:
    runner = ROOT / "build" / "Release" / "ofx_host_runner.exe"
    p_ilb = ROOT / "build" / "ACInkingLineBlur.ofx.bundle" / "Contents" / "Win64" / "ACInkingLineBlur.ofx"
    p_cle = ROOT / "build" / "ACCellLineEraser.ofx.bundle" / "Contents" / "Win64" / "ACCellLineEraser.ofx"
    assert runner.is_file() and p_ilb.is_file() and p_cle.is_file()

    cel = make_cel_with_lines()

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        in_p = tdp / "cel.rgba32f"
        write_rgba32f(in_p, cel)

        # --- P1-5 InkingLineBlur ---
        meta_id, out_id = run_ofx(runner, p_ilb, in_p, tdp / "ilb_id.rgba32f", ["blurRadius=0.0", "minMax=0"])
        assert meta_id["pluginId"] == "com.46slv.ac.inkinglineblur"
        assert meta_id["group"] == "AC"
        check_hygiene(out_id, "ilb_id")
        assert float(np.max(np.abs(out_id - cel))) < 1e-5, "InkingLineBlur blur=0,minMax=0 must be identity"

        meta_b, out_b = run_ofx(runner, p_ilb, in_p, tdp / "ilb_blur.rgba32f",
                                ["inkingColor=0,0,0", "colorTolerance=0.08", "blurRadius=6.0", "blendWithOriginal=1"],
                                ["--bench-1080p"])
        check_hygiene(out_b, "ilb_blur")
        # Neighbor row y=61 (2px above black line) must darken compared to original light blue
        assert float(np.mean(out_b[61, 30:55, :3])) < float(np.mean(cel[61, 30:55, :3])) - 0.02, "InkingLineBlur did not soften ink line"
        # Byte depth consistency
        _, out_b8 = run_ofx(runner, p_ilb, in_p, tdp / "ilb_b8.rgba32f",
                            ["inkingColor=0,0,0", "colorTolerance=0.08", "blurRadius=6.0", "blendWithOriginal=1"],
                            ["--bit-depth", "byte"])
        psnr_ilb = psnr_db(out_b, out_b8)
        assert psnr_ilb >= 45.0, f"InkingLineBlur Byte PSNR too low: {psnr_ilb:.2f}"
        bench_ilb = float(meta_b.get("bench1080pMs", 0.0))
        assert bench_ilb > 0.0

        # --- P1-6 CellLineEraser ---
        meta_c, out_c = run_ofx(runner, p_cle, in_p, tdp / "cle.rgba32f",
                                ["targetColor=1,0,0", "colorTolerance=0.08", "maxIterations=16"],
                                ["--bench-1080p"])
        assert meta_c["pluginId"] == "com.46slv.ac.celllineeraser"
        assert meta_c["group"] == "AC"
        check_hygiene(out_c, "cle")
        # Red trace line at x=64, y=30..50 must be completely erased (no pure red remaining)
        line_patch = out_c[30:50, 63:66, :]
        assert float(np.max(line_patch[:, :, 0] - line_patch[:, :, 2])) < 0.05, f"Red trace line was not erased! max R-B={np.max(line_patch[:,:,0]-line_patch[:,:,2])}"
        # Darkest-neighbor fill: right side (0.2,0.3,0.5) is darker than left side (0.6,0.7,0.9), so center x=64 should be filled with darker blue (~0.2,0.3,0.5)!
        assert float(np.mean(out_c[30:50, 64, 0])) < 0.35, f"CellLineEraser did not fill with darker neighbor: mean R={np.mean(out_c[30:50,64,0])}"
        _, out_c8 = run_ofx(runner, p_cle, in_p, tdp / "cle_b8.rgba32f",
                            ["targetColor=1,0,0", "colorTolerance=0.08", "maxIterations=16"],
                            ["--bit-depth", "byte"])
        psnr_cle = psnr_db(out_c, out_c8)
        assert psnr_cle >= 45.0, f"CellLineEraser Byte PSNR too low: {psnr_cle:.2f}"
        bench_cle = float(meta_c.get("bench1080pMs", 0.0))
        assert bench_cle > 0.0

    print(f"[OK] P1-5 InkingLineBlur (PSNR={psnr_ilb:.2f}dB, 1080p={bench_ilb:.2f}ms) & P1-6 CellLineEraser (PSNR={psnr_cle:.2f}dB, 1080p={bench_cle:.2f}ms) verified")
    print("ALL P1-5/6 LINE TOOLS GATE CHECKS PASSED")


if __name__ == "__main__":
    main()
