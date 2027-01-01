"""Layer-2 owned independent verification gate for P0-3 RimFill.
Workers MUST NOT modify this file.
"""
import json
import math
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MAGIC = 0x32334752


def png_to_premul_rgba32f(png_path: Path) -> np.ndarray:
    arr = np.asarray(Image.open(png_path).convert("RGBA"), dtype=np.float32) / 255.0
    out = arr.copy()
    out[:, :, :3] *= out[:, :, 3:4]
    return out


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


def run_rf(runner: Path, plugin: Path, in_p: Path, out_p: Path, params: list, extra: list = None):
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
    plugin = ROOT / "build" / "ACRimFill.ofx.bundle" / "Contents" / "Win64" / "ACRimFill.ofx"
    png_dir = ROOT / "tests" / "fixtures" / "png"
    assert runner.is_file(), f"Missing {runner}"
    assert plugin.is_file(), f"Missing {plugin}"

    cel = png_to_premul_rgba32f(png_dir / "cel_circle_aa.png")
    opaque = png_to_premul_rgba32f(png_dir / "cel_full_opaque.png")

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        cel_p = tdp / "cel.rgba32f"
        op_p = tdp / "opaque.rgba32f"
        write_rgba32f(cel_p, cel)
        write_rgba32f(op_p, opaque)

        # 1. Identity when distance=0
        meta_id, out_id = run_rf(runner, plugin, cel_p, tdp / "id.rgba32f", ["distance=0.0"])
        assert meta_id["pluginId"] == "com.46slv.ac.rimfill", f"bad pluginId: {meta_id}"
        assert meta_id["group"] == "AC", f"bad group: {meta_id}"
        check_hygiene(out_id, "identity")
        assert float(np.max(np.abs(out_id - cel))) < 1e-5, "distance=0 must be exact identity"

        # 2. Full opaque image must NOT trigger false positive rim!
        _, out_op = run_rf(runner, plugin, op_p, tdp / "out_op.rgba32f",
                           ["angle=45.0", "distance=10.0", "softness=0.0", "rimOnly=1"])
        check_hygiene(out_op, "opaque_rim_only")
        assert float(np.max(np.abs(out_op))) < 1e-5, f"False positive rim on fully opaque image! max={np.max(np.abs(out_op))}"

        # 3. 4 angles (0, 45, 90, 180) rimOnly + directional centroid check
        H, W = cel.shape[:2]
        yy, xx = np.mgrid[0:H, 0:W]
        centroids = {}
        for ang in [0, 45, 90, 180]:
            extra = ["--bench-1080p"] if ang == 45 else []
            meta_a, out_a = run_rf(runner, plugin, cel_p, tdp / f"rim_{ang}.rgba32f",
                                   [f"angle={ang}", "distance=8.0", "softness=0.0", "rimOnly=1"], extra)
            check_hygiene(out_a, f"angle_{ang}")
            mask = out_a[:, :, 3]
            total = float(np.sum(mask))
            assert total > 50.0, f"angle={ang} produced almost no rim (sum={total})"
            # Zero leak outside cel alpha
            assert float(np.max(np.abs(out_a[cel[:, :, 3] == 0.0]))) <= 1e-5, f"angle={ang} leaked outside alpha!"
            cx = float(np.sum(xx * mask) / total)
            cy = float(np.sum(yy * mask) / total)
            centroids[ang] = (cx, cy)
            if ang == 45:
                bench_ms = float(meta_a.get("bench1080pMs", 0.0))

        # angle=0 shifts sample left (x-d), so rim appears on LEFT side (cx < W/2);
        # angle=180 shifts sample right (x+d), so rim appears on RIGHT side (cx > W/2)!
        assert centroids[0][0] < W * 0.45 and centroids[180][0] > W * 0.55, f"Angle 0/180 centroids wrong: {centroids}"
        assert centroids[90][1] < H * 0.45, f"Angle 90 centroid wrong: {centroids}"

        # 4. Blend modes (Float vs Byte PSNR >= 45dB, Screen != Add)
        params_scr = ["angle=45.0", "distance=8.0", "softness=1.5", "opacity=0.8", "blendMode=0"]
        _, out_scr = run_rf(runner, plugin, cel_p, tdp / "scr.rgba32f", params_scr)
        _, out_add = run_rf(runner, plugin, cel_p, tdp / "add.rgba32f",
                            ["angle=45.0", "distance=8.0", "softness=1.5", "opacity=0.8", "blendMode=1"])
        _, out_byte = run_rf(runner, plugin, cel_p, tdp / "byte.rgba32f", params_scr, ["--bit-depth", "byte"])
        check_hygiene(out_scr, "screen")
        check_hygiene(out_add, "add")
        check_hygiene(out_byte, "byte")
        assert float(np.mean(out_add[:, :, :3])) > float(np.mean(out_scr[:, :, :3])) + 1e-4, "Add must differ from Screen"
        p_byte = psnr_db(out_scr, out_byte)
        assert p_byte >= 45.0, f"Byte vs Float PSNR too low: {p_byte:.2f} dB"
        assert bench_ms > 0.0, "Missing 1080p bench"

    # 5. Fuse check
    fuse_p = ROOT / "fuse" / "AC_RimFill.fuse"
    assert fuse_p.is_file(), f"Missing {fuse_p}"
    txt = fuse_p.read_text(encoding="utf-8")
    for tok in ["FuRegisterClass", "AC_", "DCTL", "Process"]:
        assert tok in txt, f"AC_RimFill.fuse missing '{tok}'"

    print(f"[OK] P0-3 RimFill verified: 4 angles directional OK, opaque FP=0, Byte PSNR={p_byte:.2f}dB, 1080p={bench_ms:.2f}ms")
    print("ALL P0-3 RIMFILL GATE CHECKS PASSED")


if __name__ == "__main__":
    main()
