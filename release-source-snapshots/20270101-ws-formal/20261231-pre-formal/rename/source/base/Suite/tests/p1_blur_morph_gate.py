"""Layer-2 owned independent verification gate for P1-9 CelBlur & P1-10 MaxBlur.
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
    p_cb = ROOT / "build" / "ACCelBlur.ofx.bundle" / "Contents" / "Win64" / "ACCelBlur.ofx"
    p_mb = ROOT / "build" / "ACMaxBlur.ofx.bundle" / "Contents" / "Win64" / "ACMaxBlur.ofx"
    assert runner.is_file() and p_cb.is_file() and p_mb.is_file()

    # 128x128 synthetic cel: solid white square [24:104, 24:104] on transparent background
    cel = np.zeros((128, 128, 4), dtype=np.float32)
    cel[24:104, 24:104] = [1.0, 0.8, 0.6, 1.0]

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        in_p = tdp / "cel.rgba32f"
        write_rgba32f(in_p, cel)

        # --- P1-9 CelBlur ---
        meta_id, out_id = run_ofx(runner, p_cb, in_p, tdp / "cb_id.rgba32f", ["radius=0.0"])
        assert meta_id["pluginId"] == "com.46slv.ac.celblur"
        assert meta_id["group"] == "AC"
        check_hygiene(out_id, "cb_id")
        assert float(np.max(np.abs(out_id - cel))) < 1e-5, "CelBlur radius=0 must be identity"

        # With protectAlphaBoundary=1, solid-color cel edge MUST NOT darken from transparent black!
        meta_p, out_p = run_ofx(runner, p_cb, in_p, tdp / "cb_prot.rgba32f",
                                ["radius=8.0", "protectAlphaBoundary=1", "edgePreserve=0.0"], ["--bench-1080p"])
        check_hygiene(out_p, "cb_prot")
        edge_rgb = out_p[24, 64, :3]
        assert np.allclose(edge_rgb, [1.0, 0.8, 0.6], atol=1e-3), f"CelBlur darkened protected alpha edge: {edge_rgb}"
        assert float(np.max(np.abs(out_p[cel[:, :, 3] == 0.0]))) <= 1e-5, "CelBlur leaked outside alpha!"

        _, out_cb8 = run_ofx(runner, p_cb, in_p, tdp / "cb_b8.rgba32f",
                             ["radius=8.0", "protectAlphaBoundary=1", "edgePreserve=0.0"], ["--bit-depth", "byte"])
        psnr_cb = psnr_db(out_p, out_cb8)
        assert psnr_cb >= 45.0, f"CelBlur Byte PSNR too low: {psnr_cb:.2f}"
        bench_cb = float(meta_p.get("bench1080pMs", 0.0))
        assert bench_cb > 0.0

        # --- P1-10 MaxBlur ---
        meta_mid, out_mid = run_ofx(runner, p_mb, in_p, tdp / "mb_id.rgba32f", ["mode=0", "radius=0"])
        assert meta_mid["pluginId"] == "com.46slv.ac.maxblur"
        assert meta_mid["group"] == "AC"
        check_hygiene(out_mid, "mb_id")
        assert float(np.max(np.abs(out_mid - cel))) < 1e-5, "MaxBlur radius=0 must be identity"

        # Max (mode=0, radius=4) must expand alpha from x=24 to x=20
        meta_max, out_max = run_ofx(runner, p_mb, in_p, tdp / "mb_max.rgba32f",
                                    ["mode=0", "radius=4", "channels=0"], ["--bench-1080p"])
        check_hygiene(out_max, "mb_max")
        assert float(out_max[64, 20, 3]) > 0.99 and float(out_max[64, 19, 3]) < 0.01, "Max dilation radius=4 inaccurate"

        # Min (mode=1, radius=4) must erode alpha from x=24 to x=28
        _, out_min = run_ofx(runner, p_mb, in_p, tdp / "mb_min.rgba32f", ["mode=1", "radius=4", "channels=0"])
        check_hygiene(out_min, "mb_min")
        assert float(out_min[64, 27, 3]) < 0.01 and float(out_min[64, 28, 3]) > 0.99, "Min erosion radius=4 inaccurate"

        # MaxBlur (mode=2) Byte depth consistency
        _, out_mb_f = run_ofx(runner, p_mb, in_p, tdp / "mb_f.rgba32f", ["mode=2", "radius=4", "softness=3.0", "channels=0"])
        _, out_mb_b = run_ofx(runner, p_mb, in_p, tdp / "mb_b.rgba32f",
                              ["mode=2", "radius=4", "softness=3.0", "channels=0"], ["--bit-depth", "byte"])
        psnr_mb = psnr_db(out_mb_f, out_mb_b)
        assert psnr_mb >= 45.0, f"MaxBlur Byte PSNR too low: {psnr_mb:.2f}"
        bench_mb = float(meta_max.get("bench1080pMs", 0.0))
        assert bench_mb > 0.0

    print(f"[OK] P1-9 CelBlur (PSNR={psnr_cb:.2f}dB, 1080p={bench_cb:.2f}ms) & P1-10 MaxBlur (PSNR={psnr_mb:.2f}dB, 1080p={bench_mb:.2f}ms) verified")
    print("ALL P1-9/10 BLUR & MORPH GATE CHECKS PASSED")


if __name__ == "__main__":
    main()
