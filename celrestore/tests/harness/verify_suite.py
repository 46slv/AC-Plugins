"""CelRestore OFX verify suite: runs fixtures through ofx_host_runner.

Prints CELRESTORE VERIFY PASSED and exits 0 on success.
"""
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
PNG_DIR = ROOT / "tests" / "fixtures" / "png"
RUNNER = ROOT / "build" / "Release" / "ofx_host_runner.exe"
PLUGIN = ROOT / "build" / "CelRestore.ofx.bundle" / "Contents" / "Win64" / "CelRestore.ofx"
MAGIC = 0x32334752


def write_rgba32f(path: Path, arr: np.ndarray) -> None:
    h, w, _ = arr.shape
    with open(path, "wb") as f:
        f.write(struct.pack("<III", MAGIC, w, h))
        f.write(np.ascontiguousarray(arr, dtype=np.float32).tobytes())


def read_rgba32f(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    magic, w, h = struct.unpack("<III", raw[:12])
    assert magic == MAGIC, f"bad magic in {path}"
    return np.frombuffer(raw[12:], dtype=np.float32).reshape((h, w, 4)).copy()


def load_png(name: str) -> np.ndarray:
    img = Image.open(PNG_DIR / name).convert("RGBA")
    return np.asarray(img, dtype=np.float32) / 255.0


def run(inp: np.ndarray, params, bit_depth="float", premul="premul", bench=False, bench4k=False):
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        ip, op = td / "in.rgba32f", td / "out.rgba32f"
        write_rgba32f(ip, inp)
        cmd = [str(RUNNER), "--plugin", str(PLUGIN), "--input", str(ip),
               "--output", str(op), "--bit-depth", bit_depth, "--premul", premul]
        for k, v in params:
            cmd += ["--param", f"{k}={v}"]
        if bench:
            cmd.append("--bench-1080p")
        if bench4k:
            cmd.append("--bench-4k")
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode == 0, f"runner failed rc={res.returncode}\n{res.stdout}\n{res.stderr}\ncmd={' '.join(cmd)}"
        meta = json.loads(res.stdout)
        assert meta.get("ok") is True, meta
        assert int(meta.get("nanInfCount", -1)) == 0, meta
        assert int(meta.get("alphaOutOfRangeCount", -1)) == 0, meta
        return meta, read_rgba32f(op)


def assert_palette(out: np.ndarray, palette, tol=2e-3, label=""):
    pal = np.array(palette, dtype=np.float32)
    flat = out.reshape(-1, 4)
    for px in flat:
        if not np.any(np.all(np.abs(pal - px) <= tol, axis=1)):
            raise AssertionError(f"{label}: pixel {px.tolist()} not in palette {palette}")
    return True


def auto_colors_tol(arr: np.ndarray, tolerance: float):
    """Replicate ScanAutoColors with tolerance (uniformity + dedupe max(0.0002,tol))."""
    h, w, _ = arr.shape
    dedupe = max(0.0002, tolerance)
    found = []
    for y in range(h):
        for x in range(w):
            c = arr[y, x]
            if c[3] != 1.0:
                continue
            if not (x > 0 and y > 0 and x < w - 1 and y < h - 1):
                continue
            if any(np.all(np.abs(c - e) <= dedupe) for e in found):
                continue
            neigh = arr[y - 1:y + 2, x - 1:x + 2]
            if tolerance <= 0:
                if not np.all(neigh == c):
                    continue
            elif not np.all(np.abs(neigh - c) <= tolerance):
                continue
            found.append(c.copy())
    return found


def auto_colors(arr: np.ndarray):
    """Replicate ScanAutoColors (opaque, uniform 3x3, dedupe 0.0002)."""
    h, w, _ = arr.shape
    found = []
    for y in range(h):
        for x in range(w):
            c = arr[y, x]
            if c[3] != 1.0:
                continue
            if not (x > 0 and y > 0 and x < w - 1 and y < h - 1):
                continue
            if not np.all(arr[y - 1:y + 2, x - 1:x + 2] == c):
                continue
            if any(np.all(np.abs(c - e) <= 0.0002) for e in found):
                continue
            found.append(c.copy())
    return found


def main() -> int:
    if not RUNNER.is_file() or not PLUGIN.is_file():
        print(f"missing artifacts runner={RUNNER} plugin={PLUGIN}")
        return 1

    # 1. circle: palette {black, white, red}
    inp = load_png("cel_aa_circle.png")
    pal = [("numberOfColors", "3"), ("color1", "0,0,0"), ("color2", "1,1,1"), ("color3", "1,0,0")]
    _, out = run(inp, pal, premul="unpremul")
    assert_palette(out, [(0, 0, 0, 1), (1, 1, 1, 1), (1, 0, 0, 1)], label="circle")
    print("[OK] cel_aa_circle palette snap")

    # 2. lineart transparent: unpremul, palette {black, white}
    inp = load_png("cel_aa_lineart_transparent.png")
    pal = [("numberOfColors", "2"), ("color1", "0,0,0"), ("color2", "1,1,1")]
    _, out = run(inp, pal, premul="unpremul")
    alphas = np.unique(out[:, :, 3])
    assert set(np.round(alphas, 4).tolist()) <= {0.0, 1.0}, f"lineart alphas not 0/1: {alphas}"
    opaque = out[out[:, :, 3] == 1.0]
    assert np.allclose(opaque[:, :3], 0.0, atol=1e-4), "lineart opaque must be black"
    print("[OK] cel_aa_lineart_transparent alpha cleanup")

    # 3. 3d render: auto colors only
    inp = load_png("cel_aa_3d_render.png")
    autos = auto_colors(inp)
    assert len(autos) >= 3, f"auto colors too few: {len(autos)}"
    _, out = run(inp, [("numberOfColors", "0"), ("useAutoColors", "1")], premul="unpremul")
    palette = [tuple(c.tolist()) for c in autos]
    assert_palette(out, palette, tol=2e-3, label="3d auto")
    print(f"[OK] cel_aa_3d_render auto colors ({len(autos)} colors)")

    # 4. noaa flat: unchanged with palette {black, white, red}
    inp = load_png("cel_noaa_flat.png")
    pal = [("numberOfColors", "3"), ("color1", "0,0,0"), ("color2", "1,1,1"), ("color3", "1,0,0")]
    _, out = run(inp, pal, premul="unpremul")
    assert np.allclose(out, inp, atol=1e-5), "noaa_flat must be unchanged"
    print("[OK] cel_noaa_flat unchanged")

    # 5. alpha edge: premul, no fringe / nan / alpha range
    inp = load_png("cel_aa_alpha_edge.png")
    pal = [("numberOfColors", "3"), ("color1", "0,0,0"), ("color2", "1,0,0"), ("color3", "0,0,1")]
    meta, out = run(inp, pal, premul="premul", bench=True)
    assert int(meta.get("fringeViolationCount", -1)) == 0, meta
    assert float(meta.get("bench1080pMs", 0.0)) > 0.0, meta
    transparent = out[out[:, :, 3] == 0.0]
    if len(transparent):
        assert np.allclose(transparent[:, :3], 0.0, atol=1e-5), "premul transparent rgb must be 0"
    print(f"[OK] cel_aa_alpha_edge premul (bench1080pMs={meta.get('bench1080pMs')})")

    # 6. palette ramp: intermediate colors removed
    inp = load_png("cel_aa_palette_ramp.png")
    pal = [("numberOfColors", "3"), ("color1", "0,0,0"), ("color2", "1,0,0"), ("color3", "1,1,1")]
    _, out = run(inp, pal, premul="unpremul")
    assert_palette(out, [(0, 0, 0, 1), (1, 0, 0, 1), (1, 1, 1, 1)], label="ramp")
    print("[OK] cel_aa_palette_ramp intermediates removed")

    # 7. thin lines: palette-only output and the 1px line is preserved (black)
    inp = load_png("cel_thin_lines.png")
    pal = [("numberOfColors", "3"), ("color1", "0,0,0"), ("color2", "1,1,1"), ("color3", "1,0,0")]
    _, out = run(inp, pal, premul="unpremul")
    assert_palette(out, [(0, 0, 0, 1), (1, 1, 1, 1), (1, 0, 0, 1)], label="thin_lines")
    row = out[64, 40:201]
    black_frac = float(np.mean(np.all(np.abs(row - np.array([0, 0, 0, 1], dtype=np.float32)) <= 1e-3, axis=1)))
    assert black_frac > 0.8, f"thin 1px horizontal line not preserved: black fraction {black_frac:.2f}"
    col = out[40:201, 64]
    black_frac_v = float(np.mean(np.all(np.abs(col - np.array([0, 0, 0, 1], dtype=np.float32)) <= 1e-3, axis=1)))
    assert black_frac_v > 0.8, f"thin 1px vertical line not preserved: black fraction {black_frac_v:.2f}"
    print(f"[OK] cel_thin_lines preserved (h={black_frac:.2f} v={black_frac_v:.2f})")

    # 8. scan noise: tolerance 0.02 detects auto colors (palette-only output); 0 does not
    inp = load_png("cel_scan_noise.png")
    autos_tol = auto_colors_tol(inp, 0.02)
    autos_zero = auto_colors_tol(inp, 0.0)
    assert len(autos_tol) >= 3, f"scan noise tolerance auto colors too few: {len(autos_tol)}"
    assert len(autos_zero) < len(autos_tol), f"scan noise tol=0 should detect far fewer ({len(autos_zero)} vs {len(autos_tol)})"
    _, out = run(inp, [("numberOfColors", "0"), ("useAutoColors", "1"),
                       ("autoColorTolerance", "0.02")], premul="unpremul")
    assert_palette(out, [tuple(c.tolist()) for c in autos_tol], tol=2e-3, label="scan_noise tol")
    print(f"[OK] cel_scan_noise tolerance (tol colors={len(autos_tol)}, zero colors={len(autos_zero)})")

    # 9. partial alpha: alphaThreshold changes snap; hardenAlpha=0 keeps partial alpha
    inp = load_png("cel_aa_partial_alpha.png")
    pal = [("numberOfColors", "3"), ("color1", "0,0,0"), ("color2", "1,0,0"), ("color3", "0,0,1")]
    _, out_t3 = run(inp, pal + [("alphaThreshold", "0.3")], premul="unpremul")
    _, out_t7 = run(inp, pal + [("alphaThreshold", "0.7")], premul="unpremul")
    ndiff = int(np.sum(np.any(np.abs(out_t3 - out_t7) > 1e-3, axis=2)))
    assert ndiff > 50, f"alphaThreshold 0.3 vs 0.7 should differ widely, diff pixels={ndiff}"
    _, out_nh = run(inp, pal + [("hardenAlpha", "0")], premul="unpremul")
    for (yy, xx, aa) in ((202, 218, 0.2), (209, 218, 0.4), (215, 218, 0.6), (221, 218, 0.8)):
        got_a = float(out_nh[yy, xx, 3])
        assert abs(got_a - aa) <= 1e-3, f"hardenAlpha=0 must keep partial alpha {aa} at ({xx},{yy}), got {got_a}"
    print(f"[OK] cel_aa_partial_alpha (thr diff pixels={ndiff}, hardenAlpha=0 keeps partial alpha)")

    # 9b. Large-image parallel auto scan: 1px AA stripes must NOT become auto colors
    # (512x512 = 262144 px exercises the parallel scanBandExact path; only the
    # flat black/white regions are 3x3-uniform, the 1px stripes are not).
    big = np.ones((512, 512, 4), dtype=np.float32)
    big[:, :256] = (0.0, 0.0, 0.0, 1.0)
    big[:, 256] = (0.25, 0.25, 0.25, 1.0)
    big[:, 257] = (0.5, 0.5, 0.5, 1.0)
    big[:, 258] = (0.75, 0.75, 0.75, 1.0)
    _, out_big = run(big, [("numberOfColors", "0"), ("useAutoColors", "1"),
                           ("autoColorTolerance", "0")], premul="unpremul")
    uniq_big = np.unique(out_big.reshape(-1, 4), axis=0)
    assert len(uniq_big) == 2, f"parallel scan must find only black/white, got {len(uniq_big)} colors: {uniq_big.tolist()}"
    print("[OK] large-image parallel auto scan ignores 1px AA stripes (2 colors)")

    # 10. 4K bench recorded
    meta4, _ = run(inp, pal, premul="unpremul", bench4k=True)
    assert float(meta4.get("bench4kMs", 0.0)) > 0.0, f"bench4kMs missing/zero: {meta4}"
    print(f"[OK] bench4kMs recorded: {meta4.get('bench4kMs')} ms/frame")

    print("CELRESTORE VERIFY PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
