"""Layer-2 owned independent verification gate for Phase 0.
Workers MUST NOT modify this file.
"""
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MAGIC = 0x32334752  # "RG32"


def write_rgba32f(path: Path, arr: np.ndarray) -> None:
    assert arr.ndim == 3 and arr.shape[2] == 4
    h, w, _ = arr.shape
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", MAGIC, w, h))
        f.write(f32.tobytes())


def read_rgba32f(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    assert len(raw) >= 12, f"rgba32f too small: {path}"
    magic, w, h = struct.unpack("<III", raw[:12])
    assert magic == MAGIC, f"bad magic {hex(magic)} in {path}"
    expected_bytes = 12 + w * h * 4 * 4
    assert len(raw) == expected_bytes, f"size mismatch {len(raw)} != {expected_bytes}"
    arr = np.frombuffer(raw[12:], dtype=np.float32).reshape((h, w, 4)).copy()
    return arr


def psnr_db(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 120.0
    return 10.0 * math.log10(1.0 / mse)


def check_fixtures() -> None:
    expected = [
        "cel_circle_aa.png",
        "cel_sharp_corners_noaa.png",
        "cel_lineart_only.png",
        "bg_bright_white.png",
        "bg_sunset_orange.png",
        "bg_dark_night.png",
        "cel_full_opaque.png",
    ]
    png_dir = ROOT / "tests" / "fixtures" / "png"
    for name in expected:
        p = png_dir / name
        assert p.is_file(), f"Missing fixture: {p}"
        img = Image.open(p).convert("RGBA")
        assert img.size == (256, 256), f"{name} size {img.size} != (256, 256)"
        arr = np.asarray(img, dtype=np.float32) / 255.0
        if name.startswith("cel_") and name != "cel_full_opaque.png":
            assert np.any(arr[:, :, 3] == 0.0), f"{name} has no transparent pixels"
            assert np.any(arr[:, :, 3] > 0.9), f"{name} has no opaque pixels"
        if name == "cel_full_opaque.png":
            assert np.all(arr[:, :, 3] >= 0.99), f"{name} not fully opaque"
    print("[OK] All 7 synthetic anime cel PNG fixtures validated")


def check_ofx_runner_and_plugin() -> None:
    runner = ROOT / "build" / "Release" / "ofx_host_runner.exe"
    plugin = ROOT / "build" / "ACPassthrough.ofx.bundle" / "Contents" / "Win64" / "ACPassthrough.ofx"
    assert runner.is_file(), f"Missing runner: {runner}"
    assert plugin.is_file(), f"Missing plugin: {plugin}"

    # Build a non-trivial premultiplied test image (64x64) with transparent + semi-transparent + opaque pixels
    H, W = 64, 64
    inp = np.zeros((H, W, 4), dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    # Circle with AA edge
    dist = np.sqrt((xx - 32.0) ** 2 + (yy - 32.0) ** 2)
    alpha = np.clip((20.0 - dist) * 0.5 + 0.5, 0.0, 1.0).astype(np.float32)
    inp[:, :, 0] = (xx / float(W)) * alpha
    inp[:, :, 1] = (yy / float(H)) * alpha
    inp[:, :, 2] = 0.6 * alpha
    inp[:, :, 3] = alpha

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        in_path = td_path / "in.rgba32f"
        out1_path = td_path / "out_op1.rgba32f"
        out05_path = td_path / "out_op05.rgba32f"
        out_byte_path = td_path / "out_byte.rgba32f"
        write_rgba32f(in_path, inp)

        # Test 1: Float opacity=1.0 + 1080p bench
        res1 = subprocess.run(
            [str(runner), "--plugin", str(plugin), "--input", str(in_path), "--output", str(out1_path),
             "--param", "opacity=1.0", "--bit-depth", "float", "--bench-1080p"],
            capture_output=True, text=True, check=False
        )
        assert res1.returncode == 0, f"runner float op=1 failed: {res1.stderr}\n{res1.stdout}"
        meta1 = json.loads(res1.stdout)
        assert meta1.get("ok") is True, f"meta1 ok!=True: {meta1}"
        assert meta1.get("pluginId") == "com.46slv.ac.passthrough", f"bad pluginId: {meta1}"
        assert meta1.get("group") == "AC", f"bad group: {meta1}"
        assert float(meta1.get("bench1080pMs", 0)) > 0.0, f"missing bench1080pMs: {meta1}"
        assert int(meta1.get("nanInfCount", -1)) == 0, f"nanInfCount!=0: {meta1}"
        assert int(meta1.get("fringeViolationCount", -1)) == 0, f"fringe!=0: {meta1}"

        out1 = read_rgba32f(out1_path)
        max_diff1 = float(np.max(np.abs(out1 - inp)))
        assert max_diff1 < 1e-5, f"Float passthrough opacity=1.0 mismatch: max_diff={max_diff1}"

        # Test 2: Float opacity=0.5 (proves param actually affects render!)
        res05 = subprocess.run(
            [str(runner), "--plugin", str(plugin), "--input", str(in_path), "--output", str(out05_path),
             "--param", "opacity=0.5", "--bit-depth", "float"],
            capture_output=True, text=True, check=False
        )
        assert res05.returncode == 0, f"runner float op=0.5 failed: {res05.stderr}\n{res05.stdout}"
        out05 = read_rgba32f(out05_path)
        expected05 = inp * 0.5
        max_diff05 = float(np.max(np.abs(out05 - expected05)))
        assert max_diff05 < 1e-5, f"Float passthrough opacity=0.5 mismatch: max_diff={max_diff05}"

        # Test 3: Byte depth opacity=1.0
        res_b = subprocess.run(
            [str(runner), "--plugin", str(plugin), "--input", str(in_path), "--output", str(out_byte_path),
             "--param", "opacity=1.0", "--bit-depth", "byte"],
            capture_output=True, text=True, check=False
        )
        assert res_b.returncode == 0, f"runner byte failed: {res_b.stderr}\n{res_b.stdout}"
        out_b = read_rgba32f(out_byte_path)
        p_byte = psnr_db(inp, out_b)
        assert p_byte >= 45.0, f"Byte passthrough PSNR too low: {p_byte:.2f} dB"
        zero_alpha = out_b[:, :, 3] == 0.0
        assert np.max(np.abs(out_b[zero_alpha, :3])) <= 1e-5, "Byte output has alpha==0 fringe!"

    print(f"[OK] OFX runner & Passthrough verified (Float exact, op=0.5 exact, Byte PSNR={p_byte:.2f}dB, 1080p={meta1['bench1080pMs']:.2f}ms)")


def check_fuse_and_resolve_smoke() -> None:
    fuse_path = ROOT / "fuse" / "AC_Passthrough.fuse"
    assert fuse_path.is_file(), f"Missing fuse: {fuse_path}"
    txt = fuse_path.read_text(encoding="utf-8")
    for token in ["FuRegisterClass", "AC_", "Process", "DCTL"]:
        assert token in txt, f"Fuse missing required token '{token}'"

    smoke_py = ROOT / "tests" / "harness" / "resolve_smoke.py"
    assert smoke_py.is_file(), f"Missing resolve_smoke.py: {smoke_py}"
    res = subprocess.run([sys.executable, str(smoke_py), "--check-only"], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"resolve_smoke.py --check-only failed: {res.stderr}\n{res.stdout}"
    data = json.loads(res.stdout)
    assert data.get("status") in ("ok", "blocked"), f"Invalid resolve_smoke status: {data}"
    print(f"[OK] Fuse template & resolve_smoke.py validated (resolve status={data.get('status')})")


if __name__ == "__main__":
    check_fixtures()
    check_ofx_runner_and_plugin()
    check_fuse_and_resolve_smoke()
    print("ALL PHASE0 INDEPENDENT GATE CHECKS PASSED")
