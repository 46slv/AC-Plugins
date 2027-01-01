"""Layer-2 owned independent verification gate for P0-2 Light Wrap.
Workers MUST NOT modify this file.
"""
import json
import math
import struct
import subprocess
import sys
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


def run_lw(runner: Path, plugin: Path, fg_p: Path, bg_p: Path, out_p: Path, params: list, extra: list = None):
    cmd = [str(runner), "--plugin", str(plugin), "--input", str(fg_p), "--bg", str(bg_p), "--output", str(out_p)]
    for p in params:
        cmd += ["--param", p]
    if extra:
        cmd += extra
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"ofx_host_runner failed:\nSTDERR: {res.stderr}\nSTDOUT: {res.stdout}"
    return json.loads(res.stdout), read_rgba32f(out_p)


def check_hygiene(arr: np.ndarray, label: str) -> None:
    assert np.all(np.isfinite(arr)), f"{label}: NaN/Inf detected!"
    assert np.min(arr[:, :, 3]) >= -1e-5 and np.max(arr[:, :, 3]) <= 1.0 + 1e-5, f"{label}: alpha out of [0,1]"
    zero_a = arr[:, :, 3] <= 0.0
    if np.any(zero_a):
        max_leak = float(np.max(np.abs(arr[zero_a, :3])))
        assert max_leak <= 1e-5, f"{label}: alpha==0 fringe leak {max_leak}"


def main() -> None:
    runner = ROOT / "build" / "Release" / "ofx_host_runner.exe"
    plugin = ROOT / "build" / "ACLightWrap.ofx.bundle" / "Contents" / "Win64" / "ACLightWrap.ofx"
    png_dir = ROOT / "tests" / "fixtures" / "png"
    assert runner.is_file(), f"Missing {runner}"
    assert plugin.is_file(), f"Missing {plugin}"

    fg = png_to_premul_rgba32f(png_dir / "cel_circle_aa.png")
    bg_white = png_to_premul_rgba32f(png_dir / "bg_bright_white.png")
    bg_sunset = png_to_premul_rgba32f(png_dir / "bg_sunset_orange.png")
    bg_dark = png_to_premul_rgba32f(png_dir / "bg_dark_night.png")

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        fg_p = tdp / "fg.rgba32f"
        bg_w_p = tdp / "bg_w.rgba32f"
        bg_s_p = tdp / "bg_s.rgba32f"
        bg_d_p = tdp / "bg_d.rgba32f"
        write_rgba32f(fg_p, fg)
        write_rgba32f(bg_w_p, bg_white)
        write_rgba32f(bg_s_p, bg_sunset)
        write_rgba32f(bg_d_p, bg_dark)

        # 1. Identity check (wrapWidth=0)
        meta_id, out_id = run_lw(runner, plugin, fg_p, bg_w_p, tdp / "id.rgba32f", ["wrapWidth=0.0", "intensity=1.0"])
        assert meta_id["pluginId"] == "com.46slv.ac.lightwrap", f"bad pluginId: {meta_id}"
        assert meta_id["group"] == "AC", f"bad group: {meta_id}"
        check_hygiene(out_id, "identity")
        assert float(np.max(np.abs(out_id - fg))) < 1e-5, "wrapWidth=0 must be exact identity"

        # 2. Bright White BG vs Dark Night BG + 1080p bench
        common = ["wrapWidth=14.0", "intensity=1.0", "lumaThreshold=0.15", "bgBlur=6.0", "blendMode=0"]
        meta_w, out_w = run_lw(runner, plugin, fg_p, bg_w_p, tdp / "out_w.rgba32f", common, ["--bench-1080p"])
        _, out_s = run_lw(runner, plugin, fg_p, bg_s_p, tdp / "out_s.rgba32f", common)
        _, out_d = run_lw(runner, plugin, fg_p, bg_d_p, tdp / "out_d.rgba32f", common)
        for arr, name in [(out_w, "white"), (out_s, "sunset"), (out_d, "dark")]:
            check_hygiene(arr, name)
            # Alpha must match FG alpha (preserve_base_alpha)
            assert float(np.max(np.abs(arr[:, :, 3] - fg[:, :, 3]))) < 1e-4, f"{name}: alpha altered"

        # Semantic: bright white BG must brighten FG more than dark night BG
        delta_w = float(np.mean(out_w[:, :, :3] - fg[:, :, :3]))
        delta_d = float(np.mean(out_d[:, :, :3] - fg[:, :, :3]))
        assert delta_w > 0.005, f"Bright white BG produced almost no wrap: delta={delta_w}"
        assert delta_w > delta_d * 2.0 + 1e-4, f"White BG ({delta_w}) not significantly stronger than dark BG ({delta_d})"

        # Semantic: sunset orange BG on neutral grey cel must add more Red than Blue under true Screen
        fg_gray = fg.copy()
        fg_gray[:, :, 0] = 0.4 * fg_gray[:, :, 3]
        fg_gray[:, :, 1] = 0.4 * fg_gray[:, :, 3]
        fg_gray[:, :, 2] = 0.4 * fg_gray[:, :, 3]
        fg_gray_p = tdp / "fg_gray.rgba32f"
        write_rgba32f(fg_gray_p, fg_gray)
        _, out_s_gray = run_lw(runner, plugin, fg_gray_p, bg_s_p, tdp / "out_s_gray.rgba32f", common)
        check_hygiene(out_s_gray, "sunset_gray")
        delta_s_r = float(np.mean(out_s_gray[:, :, 0] - fg_gray[:, :, 0]))
        delta_s_b = float(np.mean(out_s_gray[:, :, 2] - fg_gray[:, :, 2]))
        assert delta_s_r > delta_s_b + 0.001, f"Sunset BG did not tint warm (dR={delta_s_r}, dB={delta_s_b})"

        # Semantic: Add (blendMode=1) must be brighter than Screen (blendMode=0) on bright BG
        _, out_w_add = run_lw(runner, plugin, fg_p, bg_w_p, tdp / "out_w_add.rgba32f",
                              ["wrapWidth=14.0", "intensity=1.0", "lumaThreshold=0.15", "bgBlur=6.0", "blendMode=1"])
        check_hygiene(out_w_add, "white_add")
        assert float(np.mean(out_w_add[:, :, :3])) > float(np.mean(out_w[:, :, :3])) + 1e-4, "Add must differ from Screen"

        # 3. WrapOnly check
        _, out_wo = run_lw(runner, plugin, fg_p, bg_w_p, tdp / "out_wo.rgba32f", common + ["wrapOnly=1"])
        check_hygiene(out_wo, "wrapOnly")
        assert np.max(out_wo[:, :, :3]) > 0.05, "wrapOnly produced empty output"
        assert float(np.max(np.abs(out_wo[fg[:, :, 3] == 0.0]))) <= 1e-5, "wrapOnly leaked outside FG!"

        # 4. Byte depth consistency check
        _, out_b = run_lw(runner, plugin, fg_p, bg_w_p, tdp / "out_b.rgba32f", common, ["--bit-depth", "byte"])
        check_hygiene(out_b, "byte")
        p_byte = psnr_db(out_w, out_b)
        assert p_byte >= 45.0, f"Byte vs Float PSNR too low: {p_byte:.2f} dB"

        bench_ms = float(meta_w.get("bench1080pMs", 0.0))
        assert bench_ms > 0.0, f"Missing bench1080pMs: {meta_w}"

    # 5. Fuse check
    fuse_p = ROOT / "fuse" / "AC_LightWrap.fuse"
    assert fuse_p.is_file(), f"Missing {fuse_p}"
    txt = fuse_p.read_text(encoding="utf-8")
    for tok in ["FuRegisterClass", "AC_", "DCTL", "Process", "Background"]:
        assert tok in txt, f"AC_LightWrap.fuse missing '{tok}'"

    print(f"[OK] P0-2 Light Wrap verified: deltaW={delta_w:.4f} > deltaD={delta_d:.4f}, sunset dR={delta_s_r:.4f}>dB={delta_s_b:.4f}, Byte PSNR={p_byte:.2f}dB, 1080p={bench_ms:.2f}ms")
    print("ALL P0-2 LIGHT WRAP GATE CHECKS PASSED")


if __name__ == "__main__":
    main()
