"""AC Suite verification suite: PNG <-> rgba32f, hygiene gates, golden compare, --phase0-smoke."""
import argparse
import json
import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
MAGIC = 0x32334752


def write_rgba32f(path, arr):
    h, w, _ = arr.shape
    with open(path, "wb") as f:
        f.write(struct.pack("<III", MAGIC, w, h))
        f.write(np.ascontiguousarray(arr, dtype=np.float32).tobytes())


def read_rgba32f(path):
    raw = Path(path).read_bytes()
    magic, w, h = struct.unpack("<III", raw[:12])
    assert magic == MAGIC, f"bad magic in {path}"
    return np.frombuffer(raw[12:], dtype=np.float32).reshape((h, w, 4)).copy()


def png_to_float(path):
    return np.asarray(Image.open(path).convert("RGBA"), dtype=np.float32) / 255.0


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 120.0 if mse <= 1e-12 else 10.0 * math.log10(1.0 / mse)


def ssim(a, b):
    # Global SSIM on luminance+alpha mean across channels (deterministic, no skimage dependency).
    a = a.astype(np.float64); b = b.astype(np.float64)
    c1, c2 = (0.01) ** 2, (0.03) ** 2
    vals = []
    for ch in range(4):
        x, y = a[:, :, ch], b[:, :, ch]
        mx, my = x.mean(), y.mean()
        vx, vy = x.var(), y.var()
        cov = float(np.mean((x - mx) * (y - my)))
        vals.append(((2 * mx * my + c1) * (2 * cov + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2)))
    return float(np.mean(vals))


def hygiene(arr):
    nan_inf = int(np.sum(~np.isfinite(arr)))
    alpha_oor = int(np.sum(np.isfinite(arr[:, :, 3]) & ((arr[:, :, 3] < -1e-5) | (arr[:, :, 3] > 1 + 1e-5))))
    fringe_mask = arr[:, :, 3] == 0.0
    fringe = int(np.sum(fringe_mask & (np.max(np.abs(arr[:, :, :3]), axis=2) > 1e-5)))
    return nan_inf, alpha_oor, fringe


def save_diff_png(a, b, path):
    diff = np.clip(np.abs(a.astype(np.float64) - b.astype(np.float64)) * 10.0, 0, 1)
    Image.fromarray((diff * 255).astype(np.uint8), mode="RGBA").save(path)


def phase0_smoke():
    runner = ROOT / "build" / "Release" / "ofx_host_runner.exe"
    plugin = ROOT / "build" / "ACPassthrough.ofx.bundle" / "Contents" / "Win64" / "ACPassthrough.ofx"
    png_dir = ROOT / "tests" / "fixtures" / "png"
    assert runner.is_file(), f"missing runner {runner}"
    assert plugin.is_file(), f"missing plugin {plugin}"
    fixtures = sorted(png_dir.glob("*.png"))
    assert fixtures, f"no fixtures in {png_dir} (run generate_fixtures.py)"
    bench_ms = 0.0
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for png in fixtures:
            inp = png_to_float(png)
            # PNG is straight RGBA; OFX default here is premul: premultiply input for host.
            premul = inp.copy()
            premul[:, :, :3] *= inp[:, :, 3:4]
            in_path = td / "in.rgba32f"; write_rgba32f(in_path, premul)
            for depth, min_psnr in (("float", 60.0), ("byte", 40.0)):
                out_path = td / f"out_{depth}.rgba32f"
                cmd = [str(runner), "--plugin", str(plugin), "--input", str(in_path),
                       "--output", str(out_path), "--bit-depth", depth, "--param", "opacity=1.0"]
                if depth == "float":
                    cmd.append("--bench-1080p")
                res = subprocess.run(cmd, capture_output=True, text=True)
                assert res.returncode == 0, f"{png.name} {depth}: {res.stderr}\n{res.stdout}"
                meta = json.loads(res.stdout)
                assert meta["nanInfCount"] == 0 and meta["fringeViolationCount"] == 0, meta
                if depth == "float" and meta.get("bench1080pMs", 0) > 0:
                    bench_ms = float(meta["bench1080pMs"])
                out = read_rgba32f(out_path)
                p = psnr(premul, out)
                assert p >= min_psnr, f"{png.name} {depth} PSNR {p:.2f} < {min_psnr}"
                if depth == "float":
                    assert np.max(np.abs(out - premul)) < 1e-5, f"{png.name} float not exact"
            print(f"[OK] {png.name} float+byte passthrough")
    print(f"1080p bench: {bench_ms:.3f} ms/frame")
    print(json.dumps({"ok": True, "bench1080pMs": bench_ms}))
    print("PHASE0 HARNESS SMOKE PASSED")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase0-smoke", action="store_true")
    ap.add_argument("--input", help=".rgba32f or PNG input image")
    ap.add_argument("--output", help=".rgba32f output to verify")
    ap.add_argument("--golden-dir")
    ap.add_argument("--update-golden", action="store_true")
    ap.add_argument("--bench-1080p", action="store_true")
    args = ap.parse_args()
    if args.phase0_smoke:
        return phase0_smoke()
    if not args.input or not args.output:
        ap.error("--input and --output required unless --phase0-smoke")
    inp = png_to_float(args.input) if str(args.input).lower().endswith(".png") else read_rgba32f(args.input)
    out = read_rgba32f(args.output)
    nan_inf, alpha_oor, fringe = hygiene(out)
    report = {"ok": True, "nanInfCount": nan_inf, "alphaOutOfRangeCount": alpha_oor,
              "fringeViolationCount": fringe, "psnr": psnr(inp, out), "ssim": ssim(inp, out)}
    if args.golden_dir and not args.update_golden:
        golden = Path(args.golden_dir) / (Path(args.output).stem + ".rgba32f")
        if golden.is_file():
            g = read_rgba32f(golden)
            report["golden_psnr"] = psnr(g, out); report["golden_ssim"] = ssim(g, out)
            if report["golden_psnr"] < 40.0 or report["golden_ssim"] < 0.99:
                diff = Path(str(args.output) + ".diff.png")
                save_diff_png(g, out, diff)
                report["ok"] = False; report["diffPng"] = str(diff)
    if args.update_golden:
        gd = Path(args.golden_dir); gd.mkdir(parents=True, exist_ok=True)
        write_rgba32f(gd / (Path(args.output).stem + ".rgba32f"), out)
        report["goldenUpdated"] = True
    if nan_inf or alpha_oor or fringe:
        report["ok"] = False
    print(json.dumps(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
