"""Layer-2 owned independent verification gate for P2-13 ColorTools & P2-14 LineAlphaTools.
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
    p_ct = ROOT / "build" / "ACColorTools.ofx.bundle" / "Contents" / "Win64" / "ACColorTools.ofx"
    p_la = ROOT / "build" / "ACLineAlphaTools.ofx.bundle" / "Contents" / "Win64" / "ACLineAlphaTools.ofx"
    assert runner.is_file() and p_ct.is_file() and p_la.is_file()

    # 128x128 cel: left=blue(0.2,0.4,0.8), right=green(0.2,0.8,0.3), center 3px black line at x=64
    cel = np.zeros((128, 128, 4), dtype=np.float32)
    cel[16:112, 16:63] = [0.2, 0.4, 0.8, 1.0]
    cel[16:112, 66:112] = [0.2, 0.8, 0.3, 1.0]
    cel[16:112, 63:66] = [0.0, 0.0, 0.0, 1.0]

    # White-background scanned lineart (for LineExtraction / WhiteKeying / Thin)
    scan = np.ones((128, 128, 4), dtype=np.float32)
    scan[60:68, 20:108] = [0.0, 0.0, 0.0, 1.0]  # 8px black line on white paper

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        cel_p = tdp / "cel.rgba32f"
        scan_p = tdp / "scan.rgba32f"
        write_rgba32f(cel_p, cel)
        write_rgba32f(scan_p, scan)

        # --- P2-13 ColorTools ---
        # SelectColor: isolate blue left half
        meta_sc, out_sc = run_ofx(runner, p_ct, cel_p, tdp / "sc.rgba32f",
                                  ["toolMode=0", "targetColor=0.2,0.4,0.8", "tolerance=0.08"], ["--bench-1080p"])
        assert meta_sc["pluginId"] == "com.46slv.ac.colortools"
        check_hygiene(out_sc, "SelectColor")
        assert float(out_sc[64, 40, 3]) > 0.95 and float(out_sc[64, 90, 3]) < 0.01, "SelectColor isolation failed"

        # ColorSwitch: blue -> red
        _, out_sw = run_ofx(runner, p_ct, cel_p, tdp / "sw.rgba32f",
                            ["toolMode=1", "targetColor=0.2,0.4,0.8", "replaceColor=1,0,0", "tolerance=0.08"])
        check_hygiene(out_sw, "ColorSwitch")
        assert float(out_sw[64, 40, 0]) > 0.95 and float(out_sw[64, 90, 1]) > 0.75, "ColorSwitch failed"

        # EdgeLine, MainLineRepaint, SelectiveColorBlur hygiene + effect
        for m, name in [(2, "EdgeLine"), (3, "MainLineRepaint"), (4, "SelectiveColorBlur")]:
            _, out_m = run_ofx(runner, p_ct, cel_p, tdp / f"ct_{m}.rgba32f",
                               [f"toolMode={m}", "targetColor=0,0,0", "secondaryColor=0.2,0.4,0.8",
                                "replaceColor=1,1,0", "tolerance=0.08", "blurRadius=4.0"])
            check_hygiene(out_m, name)

        _, out_ct8 = run_ofx(runner, p_ct, cel_p, tdp / "ct_b8.rgba32f",
                             ["toolMode=1", "targetColor=0.2,0.4,0.8", "replaceColor=1,0,0", "tolerance=0.08"],
                             ["--bit-depth", "byte"])
        psnr_ct = psnr_db(out_sw, out_ct8)
        assert psnr_ct >= 45.0, f"ColorTools Byte PSNR too low: {psnr_ct:.2f}"
        bench_ct = float(meta_sc.get("bench1080pMs", 0.0))
        assert bench_ct > 0.0

        # --- P2-14 LineAlphaTools ---
        # WhiteKeying_LineMatte (mode=1): white paper becomes alpha==0, black line becomes opaque alpha==1!
        meta_wk, out_wk = run_ofx(runner, p_la, scan_p, tdp / "wk.rgba32f",
                                  ["toolMode=1", "threshold=0.5", "gamma=1.0"], ["--bench-1080p"])
        assert meta_wk["pluginId"] == "com.46slv.ac.linealphatools"
        check_hygiene(out_wk, "WhiteKeying")
        assert float(out_wk[10, 10, 3]) < 0.02, f"WhiteKeying did not key out white bg: alpha={out_wk[10,10,3]}"
        assert float(out_wk[64, 64, 3]) > 0.95, f"WhiteKeying did not preserve black line: alpha={out_wk[64,64,3]}"

        # LineExtraction (0), Thin (2), AlphaFill (3), PremultiplyColor (4)
        for m, name in [(0, "LineExtraction"), (2, "Thin"), (3, "AlphaFill"), (4, "PremultiplyColor")]:
            src_use = cel_p if m in (3, 4) else scan_p
            _, out_m = run_ofx(runner, p_la, src_use, tdp / f"la_{m}.rgba32f",
                               [f"toolMode={m}", "threshold=0.5", "iterations=2", "fillColor=0.5,0.5,0.5"])
            check_hygiene(out_m, name)

        _, out_la8 = run_ofx(runner, p_la, scan_p, tdp / "la_b8.rgba32f",
                             ["toolMode=1", "threshold=0.5", "gamma=1.0"], ["--bit-depth", "byte"])
        psnr_la = psnr_db(out_wk, out_la8)
        assert psnr_la >= 45.0, f"LineAlphaTools Byte PSNR too low: {psnr_la:.2f}"
        bench_la = float(meta_wk.get("bench1080pMs", 0.0))
        assert bench_la > 0.0

    # Verify all 10 P2-13/14 Fusion DCTL Fuses exist and use CT_Tool (NEVER CT_OptoTool)
    fuses = [
        "AC_SelectColor.fuse", "AC_ColorSwitch.fuse", "AC_EdgeLine.fuse",
        "AC_MainLineRepaint.fuse", "AC_SelectiveColorBlur.fuse",
        "AC_LineExtraction.fuse", "AC_WhiteKeying.fuse", "AC_Thin.fuse",
        "AC_AlphaFill.fuse", "AC_PremultiplyColor.fuse",
    ]
    for fn in fuses:
        fp = ROOT / "fuse" / fn
        assert fp.is_file(), f"Missing Fuse: {fp}"
        txt = fp.read_text(encoding="utf-8")
        assert "CT_OptoTool" not in txt, f"{fn} must NOT use CT_OptoTool!"
        for tok in ["FuRegisterClass", "CT_Tool", "AC_", "DCTL", "Process"]:
            assert tok in txt, f"{fn} missing '{tok}'"

    print(f"[OK] P2-13 ColorTools (PSNR={psnr_ct:.2f}dB, 1080p={bench_ct:.2f}ms) & P2-14 LineAlphaTools (PSNR={psnr_la:.2f}dB, 1080p={bench_la:.2f}ms) + 10 CT_Tool Fuses verified")
    print("ALL P2-13/14 UTILS GATE CHECKS PASSED")


if __name__ == "__main__":
    main()
