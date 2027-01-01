"""Layer-2 owned independent verification gate for P0-4 InnerFlare & InnerFlareRot.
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
    p_if = ROOT / "build" / "ACInnerFlare.ofx.bundle" / "Contents" / "Win64" / "ACInnerFlare.ofx"
    p_rot = ROOT / "build" / "ACInnerFlareRot.ofx.bundle" / "Contents" / "Win64" / "ACInnerFlareRot.ofx"
    png_dir = ROOT / "tests" / "fixtures" / "png"
    assert runner.is_file(), f"Missing {runner}"
    assert p_if.is_file(), f"Missing {p_if}"
    assert p_rot.is_file(), f"Missing {p_rot}"

    cel = png_to_premul_rgba32f(png_dir / "cel_circle_aa.png")
    opaque = png_to_premul_rgba32f(png_dir / "cel_full_opaque.png")

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        cel_p = tdp / "cel.rgba32f"
        op_p = tdp / "op.rgba32f"
        write_rgba32f(cel_p, cel)
        write_rgba32f(op_p, opaque)

        # --- InnerFlare ---
        meta_id, out_id = run_ofx(runner, p_if, cel_p, tdp / "if_id.rgba32f", ["radius=0.0"])
        assert meta_id["pluginId"] == "com.46slv.ac.innerflare", f"bad pluginId: {meta_id}"
        assert meta_id["group"] == "AC"
        check_hygiene(out_id, "if_identity")
        assert float(np.max(np.abs(out_id - cel))) < 1e-5, "InnerFlare radius=0 must be identity"

        # High intensity must NOT leak outside alpha==0
        meta_hi, out_hi = run_ofx(runner, p_if, cel_p, tdp / "if_hi.rgba32f",
                                  ["radius=16.0", "intensity=3.0", "blendMode=1"], ["--bench-1080p"])
        check_hygiene(out_hi, "if_high_intensity")
        assert float(np.max(np.abs(out_hi[cel[:, :, 3] == 0.0]))) <= 1e-5, "InnerFlare high-intensity leaked outside alpha!"
        assert float(np.mean(out_hi[:, :, :3])) > float(np.mean(cel[:, :, :3])) + 0.01, "InnerFlare did not brighten interior"

        # Byte depth consistency
        _, out_scr = run_ofx(runner, p_if, cel_p, tdp / "if_scr.rgba32f", ["radius=16.0", "intensity=1.0", "blendMode=0"])
        _, out_b = run_ofx(runner, p_if, cel_p, tdp / "if_b.rgba32f",
                           ["radius=16.0", "intensity=1.0", "blendMode=0"], ["--bit-depth", "byte"])
        check_hygiene(out_b, "if_byte")
        psnr_if = psnr_db(out_scr, out_b)
        assert psnr_if >= 45.0, f"InnerFlare Byte PSNR too low: {psnr_if:.2f} dB"
        bench_if = float(meta_hi.get("bench1080pMs", 0.0))
        assert bench_if > 0.0

        # --- InnerFlareRot ---
        meta_rid, out_rid = run_ofx(runner, p_rot, cel_p, tdp / "rot_id.rgba32f", ["radius=0.0", "length=0.0"])
        assert meta_rid["pluginId"] == "com.46slv.ac.innerflarerot", f"bad pluginId: {meta_rid}"
        assert meta_rid["group"] == "AC"
        check_hygiene(out_rid, "rot_identity")
        assert float(np.max(np.abs(out_rid - cel))) < 1e-5, "InnerFlareRot radius=0,length=0 must be identity"

        # Full opaque must NOT trigger false positive
        _, out_rop = run_ofx(runner, p_rot, op_p, tdp / "rot_op.rgba32f",
                             ["angle=45.0", "length=12.0", "radius=4.0", "flareOnly=1"])
        check_hygiene(out_rop, "rot_opaque")
        assert float(np.max(np.abs(out_rop))) < 1e-5, "InnerFlareRot false positive on opaque image!"

        # Directional check: angle=0 vs angle=180
        H, W = cel.shape[:2]
        yy, xx = np.mgrid[0:H, 0:W]
        meta_r0, out_r0 = run_ofx(runner, p_rot, cel_p, tdp / "rot_0.rgba32f",
                                  ["angle=0.0", "length=12.0", "radius=4.0", "flareOnly=1"], ["--bench-1080p"])
        _, out_r180 = run_ofx(runner, p_rot, cel_p, tdp / "rot_180.rgba32f",
                              ["angle=180.0", "length=12.0", "radius=4.0", "flareOnly=1"])
        check_hygiene(out_r0, "rot_0")
        check_hygiene(out_r180, "rot_180")
        cx0 = float(np.sum(xx * out_r0[:, :, 3]) / max(1e-6, float(np.sum(out_r0[:, :, 3]))))
        cx180 = float(np.sum(xx * out_r180[:, :, 3]) / max(1e-6, float(np.sum(out_r180[:, :, 3]))))
        assert cx0 < W * 0.45 and cx180 > W * 0.55, f"InnerFlareRot directional centroids wrong: cx0={cx0}, cx180={cx180}"

        _, out_rscr = run_ofx(runner, p_rot, cel_p, tdp / "rot_scr.rgba32f",
                              ["angle=45.0", "length=12.0", "radius=8.0", "intensity=1.0", "blendMode=0"])
        _, out_rb = run_ofx(runner, p_rot, cel_p, tdp / "rot_b.rgba32f",
                            ["angle=45.0", "length=12.0", "radius=8.0", "intensity=1.0", "blendMode=0"], ["--bit-depth", "byte"])
        psnr_rot = psnr_db(out_rscr, out_rb)
        assert psnr_rot >= 45.0, f"InnerFlareRot Byte PSNR too low: {psnr_rot:.2f} dB"
        bench_rot = float(meta_r0.get("bench1080pMs", 0.0))
        assert bench_rot > 0.0

    print(f"[OK] P0-4 InnerFlare (PSNR={psnr_if:.2f}dB, 1080p={bench_if:.2f}ms) & InnerFlareRot (PSNR={psnr_rot:.2f}dB, 1080p={bench_rot:.2f}ms) verified")
    print("ALL P0-4 INNERFLARE GATE CHECKS PASSED")


if __name__ == "__main__":
    main()
