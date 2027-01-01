"""Layer-2 owned independent verification gate for P1-11 Outline & CellEmboss.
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
    p_ol = ROOT / "build" / "ACOutline.ofx.bundle" / "Contents" / "Win64" / "ACOutline.ofx"
    p_ce = ROOT / "build" / "ACCellEmboss.ofx.bundle" / "Contents" / "Win64" / "ACCellEmboss.ofx"
    assert runner.is_file() and p_ol.is_file() and p_ce.is_file()

    cel = np.zeros((128, 128, 4), dtype=np.float32)
    cel[32:96, 32:96] = [0.5, 0.5, 0.5, 1.0]
    opaque = np.full((128, 128, 4), [0.5, 0.5, 0.5, 1.0], dtype=np.float32)

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        cel_p = tdp / "cel.rgba32f"
        op_p = tdp / "op.rgba32f"
        write_rgba32f(cel_p, cel)
        write_rgba32f(op_p, opaque)

        # --- Outline ---
        meta_id, out_id = run_ofx(runner, p_ol, cel_p, tdp / "ol_id.rgba32f", ["thickness=0"])
        assert meta_id["pluginId"] == "com.46slv.ac.outline"
        assert meta_id["group"] == "AC"
        check_hygiene(out_id, "ol_id")
        assert float(np.max(np.abs(out_id - cel))) < 1e-5, "Outline thickness=0 must be identity"

        # Outer outline expands alpha at x=30 (2px outside box [32:96]) with red outlineColor
        meta_out, out_ol = run_ofx(runner, p_ol, cel_p, tdp / "ol_outer.rgba32f",
                                   ["thickness=3", "position=0", "outlineColor=1,0,0", "opacity=1.0"],
                                   ["--bench-1080p"])
        check_hygiene(out_ol, "ol_outer")
        assert float(out_ol[64, 30, 3]) > 0.95 and float(out_ol[64, 30, 0]) > 0.9, "Outer outline did not draw at x=30"
        assert float(out_ol[64, 20, 3]) < 0.01, "Outer outline expanded too far"

        # Opaque image produces ZERO false-positive outlineOnly
        _, out_op_ol = run_ofx(runner, p_ol, op_p, tdp / "ol_op.rgba32f",
                               ["thickness=3", "position=0", "outlineOnly=1"])
        check_hygiene(out_op_ol, "ol_op")
        assert float(np.max(np.abs(out_op_ol))) < 1e-5, "Outline false positive on opaque image!"

        _, out_ol8 = run_ofx(runner, p_ol, cel_p, tdp / "ol_b8.rgba32f",
                             ["thickness=3", "position=0", "outlineColor=1,0,0", "opacity=1.0"], ["--bit-depth", "byte"])
        psnr_ol = psnr_db(out_ol, out_ol8)
        assert psnr_ol >= 45.0, f"Outline Byte PSNR too low: {psnr_ol:.2f}"
        bench_ol = float(meta_out.get("bench1080pMs", 0.0))
        assert bench_ol > 0.0

        # --- CellEmboss ---
        meta_cid, out_cid = run_ofx(runner, p_ce, cel_p, tdp / "ce_id.rgba32f", ["distance=0.0"])
        assert meta_cid["pluginId"] == "com.46slv.ac.cellemboss"
        assert meta_cid["group"] == "AC"
        check_hygiene(out_cid, "ce_id")
        assert float(np.max(np.abs(out_cid - cel))) < 1e-5, "CellEmboss distance=0 must be identity"

        # Opaque image produces identity (no false emboss!)
        _, out_op_ce = run_ofx(runner, p_ce, op_p, tdp / "ce_op.rgba32f", ["angle=0.0", "distance=4.0", "strength=1.0"])
        assert float(np.max(np.abs(out_op_ce - opaque))) < 1e-4, "CellEmboss false positive on opaque image!"

        # angle=0: left edge (x=33) brightens (highlight), right edge (x=94) darkens (shadow), zero leak outside alpha
        meta_ce, out_ce = run_ofx(runner, p_ce, cel_p, tdp / "ce_run.rgba32f",
                                  ["angle=0.0", "distance=4.0", "softness=0.0", "strength=0.8"], ["--bench-1080p"])
        check_hygiene(out_ce, "ce_run")
        assert float(np.max(np.abs(out_ce[cel[:, :, 3] == 0.0]))) <= 1e-5, "CellEmboss leaked outside alpha!"
        assert float(out_ce[64, 33, 0]) > 0.65, f"CellEmboss left highlight missing: {out_ce[64, 33, 0]}"
        assert float(out_ce[64, 94, 0]) < 0.35, f"CellEmboss right shadow missing: {out_ce[64, 94, 0]}"

        _, out_ce8 = run_ofx(runner, p_ce, cel_p, tdp / "ce_b8.rgba32f",
                             ["angle=0.0", "distance=4.0", "softness=0.0", "strength=0.8"], ["--bit-depth", "byte"])
        psnr_ce = psnr_db(out_ce, out_ce8)
        assert psnr_ce >= 45.0, f"CellEmboss Byte PSNR too low: {psnr_ce:.2f}"
        bench_ce = float(meta_ce.get("bench1080pMs", 0.0))
        assert bench_ce > 0.0

    fuse_p = ROOT / "fuse" / "AC_Outline.fuse"
    assert fuse_p.is_file(), f"Missing {fuse_p}"
    txt = fuse_p.read_text(encoding="utf-8")
    assert "CT_OptoTool" not in txt, "AC_Outline.fuse must NOT use CT_OptoTool!"
    for tok in ["FuRegisterClass", "CT_Tool", "AC_", "DCTL", "Process"]:
        assert tok in txt, f"AC_Outline.fuse missing '{tok}'"

    print(f"[OK] P1-11 Outline (PSNR={psnr_ol:.2f}dB, 1080p={bench_ol:.2f}ms) & CellEmboss (PSNR={psnr_ce:.2f}dB, 1080p={bench_ce:.2f}ms) verified")
    print("ALL P1-11 OUTLINE & EMBOSS GATE CHECKS PASSED")


if __name__ == "__main__":
    main()
