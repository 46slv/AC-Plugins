"""Independent verification gate for CelRestore OFX Slice 1.
Workers MUST NOT modify this file.

This gate generates its own test images (independent of the worker's fixtures),
runs the built OFX plugin through the offline host runner, and verifies exact
pixel behavior, metadata, parameters, bit depths and premultiplication handling.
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
MAGIC = 0x32334752  # "RG32"
PLUGIN_ID = "com.46slv.celrestore.antiantialias"
LABEL = "AC AntiAntiAlias"
GROUP = "CelRestore"
EXPECTED_PARAM_COUNT = 106  # numberOfColors + useAutoColors + alphaThreshold + hardenAlpha + autoColorTolerance + thinLineProtection + color1..color100
BENCH_4K_TARGET_MS = 41.67  # 4K 24fps

FIXTURES = [
    "cel_aa_circle.png",
    "cel_aa_lineart_transparent.png",
    "cel_aa_3d_render.png",
    "cel_noaa_flat.png",
    "cel_aa_alpha_edge.png",
    "cel_aa_palette_ramp.png",
    "cel_thin_lines.png",
    "cel_scan_noise.png",
    "cel_aa_partial_alpha.png",
]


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
    expected = 12 + w * h * 4 * 4
    assert len(raw) == expected, f"size mismatch {len(raw)} != {expected}"
    return np.frombuffer(raw[12:], dtype=np.float32).reshape((h, w, 4)).copy()


def run_runner(runner: Path, plugin: Path, inp: np.ndarray, params, bit_depth="float",
               premul="premul", bench=False, bench4k=False):
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        in_path = td_path / "in.rgba32f"
        out_path = td_path / "out.rgba32f"
        write_rgba32f(in_path, inp)
        cmd = [str(runner), "--plugin", str(plugin), "--input", str(in_path),
               "--output", str(out_path), "--bit-depth", bit_depth, "--premul", premul]
        for k, v in params:
            cmd += ["--param", f"{k}={v}"]
        if bench:
            cmd.append("--bench-1080p")
        if bench4k:
            cmd.append("--bench-4k")
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert res.returncode == 0, (
            f"runner failed (rc={res.returncode}): {' '.join(cmd)}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
        try:
            meta = json.loads(res.stdout)
        except Exception as exc:
            raise AssertionError(f"runner stdout is not JSON: {exc}\nSTDOUT:\n{res.stdout}") from exc
        assert meta.get("ok") is True, f"runner ok != True: {meta}"
        out = read_rgba32f(out_path)
        return meta, out


def expect_pixel(out: np.ndarray, x: int, y: int, rgba, label: str, eps: float = 1e-4) -> None:
    got = out[y, x]
    exp = np.array(rgba, dtype=np.float32)
    if not np.allclose(got, exp, atol=eps, rtol=0.0):
        raise AssertionError(f"{label} at ({x},{y}): got {got.tolist()} expected {exp.tolist()}")


def check_sources() -> None:
    required = {
        "core/src/celrestore_core.cpp": (4000, ["Render", "ScanAutoColors", "alphaThreshold",
                                                "hardenAlpha", "autoColorTolerance",
                                                "thinLineProtection", "threads"]),
        "ofx/celrestore_ofx.cpp": (3000, ["com.46slv.celrestore.antiantialias", "AC AntiAntiAlias",
                                          "numberOfColors", "useAutoColors", "alphaThreshold",
                                          "hardenAlpha", "autoColorTolerance", "thinLineProtection",
                                          "color100", "render"]),
        "CMakeLists.txt": (800, ["celrestore_core", "CelRestore", "celrestore_contract_tests",
                                 "ofx_host_runner"]),
        "tests/fixtures/generate_fixtures.py": (800, ["FIXTURES GENERATED", "cel_thin_lines.png",
                                                      "cel_scan_noise.png", "cel_aa_partial_alpha.png"]),
        "tests/harness/ofx_host_runner.cpp": (5000, ["--plugin", "--input", "--output", "--param",
                                                     "--bit-depth", "--premul", "bench1080pMs",
                                                     "--bench-4k", "bench4kMs", "nanInfCount"]),
        "tests/harness/verify_suite.py": (800, ["CELRESTORE VERIFY PASSED", "bench4kMs"]),
    }
    for rel, (min_bytes, tokens) in required.items():
        p = ROOT / rel
        assert p.is_file(), f"Missing required file: {rel}"
        data = p.read_bytes()
        assert len(data) >= min_bytes, f"{rel} is too small ({len(data)} bytes < {min_bytes}); stub?"
        text = data.decode("utf-8", errors="replace")
        for tok in tokens:
            assert tok in text, f"{rel} missing required token '{tok}'"
    # Lead-owned files must still exist.
    for rel in ["docs/contract.md", "core/include/celrestore/celrestore_core.h",
                "tests/contract_tests.cpp", "tests/gate_check.py", ".pi/verify-manifest.json",
                "LICENSE", "NOTICE"]:
        assert (ROOT / rel).is_file(), f"Missing lead-owned file: {rel}"
    print("[OK] Required source files present and non-trivial")


def check_artifacts() -> None:
    for rel in ["build/CelRestore.ofx.bundle/Contents/Win64/CelRestore.ofx",
                "build/Release/ofx_host_runner.exe",
                "build/Release/celrestore_contract_tests.exe"]:
        p = ROOT / rel
        assert p.is_file() and p.stat().st_size > 0, f"Missing build artifact: {rel}"
    print("[OK] Build artifacts present")


def check_fixtures() -> None:
    png_dir = ROOT / "tests" / "fixtures" / "png"
    for name in FIXTURES:
        p = png_dir / name
        assert p.is_file(), f"Missing fixture: {p}"
        img = Image.open(p).convert("RGBA")
        assert img.size == (256, 256), f"{name} size {img.size} != (256, 256)"
        arr = np.asarray(img, dtype=np.uint8)
        unique = len(np.unique(arr.reshape(-1, 4), axis=0))
        if name == "cel_noaa_flat.png":
            assert unique <= 8, f"{name} should be hard-edged flat colors, got {unique} unique colors"
        else:
            assert unique > 8, f"{name} should contain AA intermediate colors, got {unique} unique colors"
    print(f"[OK] {len(FIXTURES)} synthetic fixtures validated")


def make_aa_strip() -> np.ndarray:
    """9x9 opaque image: cols 0-2 black, col3 0.25, col4 0.5, col5 0.75, cols 6-8 white."""
    img = np.zeros((9, 9, 4), dtype=np.float32)
    for y in range(9):
        for x in range(9):
            if x <= 2:
                v = 0.0
            elif x == 3:
                v = 0.25
            elif x == 4:
                v = 0.5
            elif x == 5:
                v = 0.75
            else:
                v = 1.0
            img[y, x] = (v, v, v, 1.0)
    return img


def check_metadata_and_basic(runner: Path, plugin: Path) -> None:
    inp = np.zeros((8, 8, 4), dtype=np.float32)
    inp[:, :, 3] = 1.0
    meta, out = run_runner(runner, plugin, inp,
                           [("numberOfColors", "2"), ("color1", "0,0,0"), ("color2", "1,1,1")])
    assert meta.get("pluginId") == PLUGIN_ID, f"bad pluginId: {meta}"
    assert meta.get("label") == LABEL, f"bad label: {meta}"
    assert meta.get("group") == GROUP, f"bad group: {meta}"
    assert int(meta.get("paramCount", -1)) == EXPECTED_PARAM_COUNT, f"bad paramCount: {meta}"
    assert int(meta.get("width", -1)) == 8 and int(meta.get("height", -1)) == 8, f"bad size: {meta}"
    assert int(meta.get("nanInfCount", -1)) == 0, f"nanInfCount != 0: {meta}"
    assert int(meta.get("alphaOutOfRangeCount", -1)) == 0, f"alphaOutOfRangeCount != 0: {meta}"
    assert int(meta.get("fringeViolationCount", -1)) == 0, f"fringeViolationCount != 0: {meta}"
    assert np.allclose(out, inp, atol=1e-6), "black image with black+white palette must stay black"
    print(f"[OK] Metadata/params verified (pluginId={PLUGIN_ID}, paramCount={EXPECTED_PARAM_COUNT})")


def check_aa_strip(runner: Path, plugin: Path) -> None:
    inp = make_aa_strip()
    palette = [("numberOfColors", "2"), ("color1", "0,0,0"), ("color2", "1,1,1")]

    # Exact match + AA snap (F32, unpremultiplied).
    meta, out = run_runner(runner, plugin, inp, palette, bit_depth="float", premul="unpremul")
    assert int(meta.get("nanInfCount", -1)) == 0, f"nanInfCount != 0: {meta}"
    for y in range(9):
        for x in range(9):
            if x <= 3:
                expect_pixel(out, x, y, (0, 0, 0, 1), "AA strip black")
            else:
                expect_pixel(out, x, y, (1, 1, 1, 1), "AA strip white")
    # No intermediate grey may remain.
    vals = np.unique(out.reshape(-1, 4), axis=0)
    assert len(vals) == 2, f"AA strip output should have exactly 2 colors, got {len(vals)}: {vals}"

    # Empty palette with useAutoColors=0 -> pass-through.
    meta0, out0 = run_runner(runner, plugin, inp,
                             [("numberOfColors", "0"), ("useAutoColors", "0")], premul="unpremul")
    assert np.allclose(out0, inp, atol=1e-6), "empty palette + useAutoColors=0 must pass through"
    # Single black palette with useAutoColors=0 -> pass-through.
    meta1, out1 = run_runner(runner, plugin, inp,
                             [("numberOfColors", "1"), ("color1", "0,0,0"),
                              ("useAutoColors", "0")], premul="unpremul")
    assert np.allclose(out1, inp, atol=1e-6), "single black palette + useAutoColors=0 must pass through"

    # Default useAutoColors=true: numberOfColors=0 with no explicit useAutoColors must
    # auto-detect black/white and snap (zero-config default).
    metaD, outD = run_runner(runner, plugin, inp, [("numberOfColors", "0")], premul="unpremul")
    for y in range(9):
        for x in range(9):
            if x <= 3:
                expect_pixel(outD, x, y, (0, 0, 0, 1), "default auto AA strip black")
            else:
                expect_pixel(outD, x, y, (1, 1, 1, 1), "default auto AA strip white")

    # Auto colors.
    metaA, outA = run_runner(runner, plugin, inp,
                             [("numberOfColors", "0"), ("useAutoColors", "1")], premul="unpremul")
    for y in range(9):
        for x in range(9):
            if x <= 3:
                expect_pixel(outA, x, y, (0, 0, 0, 1), "auto AA strip black")
            else:
                expect_pixel(outA, x, y, (1, 1, 1, 1), "auto AA strip white")

    # Auto colors appended to user colors.
    metaA2, outA2 = run_runner(runner, plugin, inp,
                               [("numberOfColors", "2"), ("color1", "0,0,0"),
                                ("color2", "1,1,1"), ("useAutoColors", "1")], premul="unpremul")
    assert np.allclose(outA2, out, atol=1e-5), "auto+user palette must match user-only result"

    # numberOfColors clamping: 150 -> 100, -5 -> 0 (pass-through with useAutoColors=0).
    metaK, outK = run_runner(runner, plugin, inp,
                             [("numberOfColors", "150"), ("color1", "0,0,0"),
                              ("color2", "1,1,1")], premul="unpremul")
    assert np.allclose(outK, out, atol=1e-5), "numberOfColors=150 should clamp to 100 and match"
    metaN, outN = run_runner(runner, plugin, inp,
                             [("numberOfColors", "-5"), ("color1", "0,0,0"),
                              ("color2", "1,1,1"), ("useAutoColors", "0")], premul="unpremul")
    assert np.allclose(outN, inp, atol=1e-6), "numberOfColors=-5 should clamp to 0 (pass-through)"
    print("[OK] AA strip: exact match, snap, pass-through, default auto, clamping verified")


def check_bit_depths(runner: Path, plugin: Path) -> None:
    # Byte depth: bytes 0, 64, 128, 191, 255.
    img = np.zeros((9, 9, 4), dtype=np.float32)
    for y in range(9):
        for x in range(9):
            if x <= 2:
                b = 0
            elif x == 3:
                b = 64
            elif x == 4:
                b = 128
            elif x == 5:
                b = 191
            else:
                b = 255
            img[y, x] = (b / 255.0, b / 255.0, b / 255.0, 1.0)
    palette = [("numberOfColors", "2"), ("color1", "0,0,0"), ("color2", "1,1,1")]
    meta, out = run_runner(runner, plugin, img, palette, bit_depth="byte", premul="unpremul")
    for y in range(9):
        for x in range(9):
            if x <= 3:
                expect_pixel(out, x, y, (0, 0, 0, 1), "byte black")
            else:
                expect_pixel(out, x, y, (1, 1, 1, 1), "byte white")
    assert np.all((out[:, :, :3] == 0.0) | (out[:, :, :3] == 1.0)), "byte output must be 0 or 1"

    # Short depth: 0.0, 0.5, 0.25, 1.0 with palette {0, 0.5, 1}.
    img16 = np.zeros((9, 9, 4), dtype=np.float32)
    for y in range(9):
        for x in range(9):
            if x <= 2:
                v = 0.0
            elif x == 3:
                v = 0.5
            elif x == 4:
                v = 0.25
            else:
                v = 1.0
            img16[y, x] = (v, v, v, 1.0)
    palette16 = [("numberOfColors", "3"), ("color1", "0,0,0"),
                 ("color2", "0.5,0.5,0.5"), ("color3", "1,1,1")]
    meta16, out16 = run_runner(runner, plugin, img16, palette16, bit_depth="short", premul="unpremul")
    for y in range(9):
        for x in range(9):
            if x <= 2:
                expect_pixel(out16, x, y, (0, 0, 0, 1), "short black")
            elif x in (3, 4):
                expect_pixel(out16, x, y, (0.5, 0.5, 0.5, 1), "short 0.5", eps=2e-4)
            else:
                expect_pixel(out16, x, y, (1, 1, 1, 1), "short white")
    print("[OK] Byte and Short bit-depth behavior verified")


def make_alpha_image(premultiplied: bool) -> np.ndarray:
    img = np.zeros((13, 13, 4), dtype=np.float32)
    for y in range(2, 5):
        for x in range(2, 5):
            img[y, x] = (0, 0, 0, 1)
        for x in range(8, 11):
            img[y, x] = (1, 1, 1, 1)
    img[3, 5] = (0, 0, 0, 0.6)
    img[3, 6] = (1, 1, 1, 0.6)
    img[8, 5] = (0, 0, 0, 0.4)
    img[8, 6] = (0, 0, 0, 0.5)
    img[12, 12] = (0.5, 0.8, 0.8, 0.6)
    img[0, 0] = (0.2, 0.3, 0.4, 0.0)
    if premultiplied:
        img[:, :, :3] *= img[:, :, 3:4]
    return img


def check_alpha(runner: Path, plugin: Path) -> None:
    palette = [("numberOfColors", "2"), ("color1", "0,0,0"), ("color2", "1,1,1")]

    # Unpremultiplied (straight) mode.
    inp = make_alpha_image(premultiplied=False)
    meta, out = run_runner(runner, plugin, inp, palette, bit_depth="float", premul="unpremul")
    assert int(meta.get("nanInfCount", -1)) == 0, f"nanInfCount != 0: {meta}"
    assert int(meta.get("alphaOutOfRangeCount", -1)) == 0, f"alphaOutOfRangeCount != 0: {meta}"
    expect_pixel(out, 3, 3, (0, 0, 0, 1), "unpremul opaque black")
    expect_pixel(out, 9, 3, (1, 1, 1, 1), "unpremul opaque white")
    expect_pixel(out, 5, 3, (0, 0, 0, 1), "unpremul a=0.6 near black -> black")
    expect_pixel(out, 6, 3, (1, 1, 1, 1), "unpremul a=0.6 radius2 to white -> white")
    expect_pixel(out, 5, 8, (1, 1, 1, 0), "unpremul a=0.4 -> transparent white")
    expect_pixel(out, 6, 8, (1, 1, 1, 0), "unpremul a=0.5 -> transparent white")
    expect_pixel(out, 12, 12, (0.5, 0.8, 0.8, 0.6), "unpremul a=0.6 far -> keep original")
    expect_pixel(out, 0, 0, (1, 1, 1, 0), "unpremul a=0 -> transparent white")

    # Premultiplied mode.
    inpP = make_alpha_image(premultiplied=True)
    metaP, outP = run_runner(runner, plugin, inpP, palette, bit_depth="float", premul="premul")
    assert int(metaP.get("nanInfCount", -1)) == 0, f"premul nanInfCount != 0: {metaP}"
    assert int(metaP.get("alphaOutOfRangeCount", -1)) == 0, f"premul alphaOutOfRangeCount != 0: {metaP}"
    assert int(metaP.get("fringeViolationCount", -1)) == 0, f"premul fringeViolationCount != 0: {metaP}"
    expect_pixel(outP, 3, 3, (0, 0, 0, 1), "premul opaque black")
    expect_pixel(outP, 9, 3, (1, 1, 1, 1), "premul opaque white")
    expect_pixel(outP, 5, 3, (0, 0, 0, 1), "premul a=0.6 near black -> black")
    expect_pixel(outP, 6, 3, (1, 1, 1, 1), "premul a=0.6 radius2 to white -> white")
    expect_pixel(outP, 5, 8, (0, 0, 0, 0), "premul a=0.4 -> transparent")
    expect_pixel(outP, 6, 8, (0, 0, 0, 0), "premul a=0.5 -> transparent")
    expect_pixel(outP, 12, 12, (0.3, 0.48, 0.48, 0.6), "premul a=0.6 far -> keep original")
    expect_pixel(outP, 0, 0, (0, 0, 0, 0), "premul a=0 -> transparent")
    print("[OK] Partial alpha and premultiplied/unpremultiplied handling verified")


def check_thin_line_protection(runner: Path, plugin: Path) -> None:
    # 9x9 white with a 1px vertical gray (0.5) line at x=4, y=1..7.
    img = np.ones((9, 9, 4), dtype=np.float32)
    for y in range(1, 8):
        img[y, 4] = (0.5, 0.5, 0.5, 1.0)
    palette = [("numberOfColors", "2"), ("color1", "0,0,0"), ("color2", "1,1,1")]
    meta_on, out_on = run_runner(runner, plugin, img, palette + [("thinLineProtection", "1")],
                                 premul="unpremul")
    for y in range(1, 8):
        expect_pixel(out_on, 4, y, (0, 0, 0, 1), "thin line protected black")
    expect_pixel(out_on, 3, 4, (1, 1, 1, 1), "thin line background white")
    meta_off, out_off = run_runner(runner, plugin, img, palette + [("thinLineProtection", "0")],
                                   premul="unpremul")
    expect_pixel(out_off, 4, 4, (1, 1, 1, 1), "thin line unprotected snaps to white")

    # Light 1px line on black background -> white with protection.
    img2 = np.zeros((9, 9, 4), dtype=np.float32)
    img2[:, :, 3] = 1.0
    for y in range(1, 8):
        img2[y, 4] = (0.5, 0.5, 0.5, 1.0)
    meta_l, out_l = run_runner(runner, plugin, img2, palette + [("thinLineProtection", "1")],
                               premul="unpremul")
    for y in range(1, 8):
        expect_pixel(out_l, 4, y, (1, 1, 1, 1), "light thin line protected white")
    expect_pixel(out_l, 3, 4, (0, 0, 0, 1), "light thin line background black")
    print("[OK] Thin-line protection verified")


def check_auto_tolerance(runner: Path, plugin: Path) -> None:
    # 16x16 non-uniform background with:
    #  A: noisy 3x3 around (3,3) center (0.2,0.2,0.2), neighbors +-0.004
    #  B: exact 3x3 at (6..8,6..8) = 0.5
    #  C: exact 3x3 at (10..12,10..12) = 0.505
    img = np.zeros((16, 16, 4), dtype=np.float32)
    for y in range(16):
        for x in range(16):
            img[y, x] = (0.1 * ((x * 7 + y * 13) % 5), 0.1 * ((x * 3 + y * 5) % 7),
                         0.1 * ((x * 11 + y * 2) % 3), 1.0)
    for y in range(2, 5):
        for x in range(2, 5):
            if x == 3 and y == 3:
                img[y, x] = (0.2, 0.2, 0.2, 1.0)
            else:
                img[y, x] = (0.204 if (x + y) % 2 else 0.196, 0.2, 0.2, 1.0)
    for y in range(6, 9):
        for x in range(6, 9):
            img[y, x] = (0.5, 0.5, 0.5, 1.0)
    for y in range(10, 13):
        for x in range(10, 13):
            img[y, x] = (0.505, 0.505, 0.505, 1.0)

    # tolerance=0: noisy region A is not auto-detected; B and C are distinct.
    meta0, out0 = run_runner(runner, plugin, img,
                             [("numberOfColors", "0"), ("useAutoColors", "1"),
                              ("autoColorTolerance", "0")], premul="unpremul")
    has_02 = np.any(np.all(np.abs(out0 - np.array([0.2, 0.2, 0.2, 1.0], dtype=np.float32)) <= 1e-3, axis=2))
    assert not has_02, "autoColorTolerance=0 must not detect the noisy 0.2 region"
    has_05 = np.any(np.all(np.abs(out0 - np.array([0.5, 0.5, 0.5, 1.0], dtype=np.float32)) <= 1e-3, axis=2))
    has_0505 = np.any(np.all(np.abs(out0 - np.array([0.505, 0.505, 0.505, 1.0], dtype=np.float32)) <= 1e-3, axis=2))
    assert has_05 and has_0505, "autoColorTolerance=0 must detect 0.5 and 0.505 separately"

    # tolerance=0.02: noisy region A is detected; B and C merge to 0.5.
    meta1, out1 = run_runner(runner, plugin, img,
                             [("numberOfColors", "0"), ("useAutoColors", "1"),
                              ("autoColorTolerance", "0.02")], premul="unpremul")
    has_02b = np.any(np.all(np.abs(out1 - np.array([0.2, 0.2, 0.2, 1.0], dtype=np.float32)) <= 1e-3, axis=2))
    assert has_02b, "autoColorTolerance=0.02 must detect the noisy 0.2 region"
    has_0505b = np.any(np.all(np.abs(out1 - np.array([0.505, 0.505, 0.505, 1.0], dtype=np.float32)) <= 1e-3, axis=2))
    assert not has_0505b, "autoColorTolerance=0.02 must merge 0.505 into 0.5"
    print("[OK] Auto-color tolerance verified")


def check_alpha_controls(runner: Path, plugin: Path) -> None:
    palette = [("numberOfColors", "2"), ("color1", "0,0,0"), ("color2", "1,1,1")]
    inp = make_alpha_image(premultiplied=False)

    # alphaThreshold=0.3: a=0.4 and a=0.5 snap to palette.
    meta3, out3 = run_runner(runner, plugin, inp, palette + [("alphaThreshold", "0.3")],
                             premul="unpremul")
    expect_pixel(out3, 5, 3, (0, 0, 0, 1), "thr0.3 a=0.6 near black -> black")
    expect_pixel(out3, 6, 3, (1, 1, 1, 1), "thr0.3 a=0.6 radius2 to white -> white")
    expect_pixel(out3, 5, 8, (0, 0, 0, 1), "thr0.3 a=0.4 -> black")
    expect_pixel(out3, 6, 8, (0, 0, 0, 1), "thr0.3 a=0.5 -> black")
    expect_pixel(out3, 12, 12, (0.5, 0.8, 0.8, 0.6), "thr0.3 far partial -> keep original")
    expect_pixel(out3, 0, 0, (1, 1, 1, 0), "thr0.3 a=0 -> transparent white")

    # alphaThreshold=0.7: a=0.6 becomes transparent white.
    meta7, out7 = run_runner(runner, plugin, inp, palette + [("alphaThreshold", "0.7")],
                             premul="unpremul")
    expect_pixel(out7, 5, 3, (1, 1, 1, 0), "thr0.7 a=0.6 -> transparent white")
    expect_pixel(out7, 6, 3, (1, 1, 1, 0), "thr0.7 a=0.6 -> transparent white")
    expect_pixel(out7, 5, 8, (1, 1, 1, 0), "thr0.7 a=0.4 -> transparent white")
    expect_pixel(out7, 12, 12, (1, 1, 1, 0), "thr0.7 far a=0.6 -> transparent white")

    # hardenAlpha=0: Pass 3 skipped, partial alpha and a==0 keep source.
    metaN, outN = run_runner(runner, plugin, inp, palette + [("hardenAlpha", "0")],
                             premul="unpremul")
    expect_pixel(outN, 5, 3, (0, 0, 0, 0.6), "hardenAlpha=0 keeps a=0.6 black")
    expect_pixel(outN, 6, 3, (1, 1, 1, 0.6), "hardenAlpha=0 keeps a=0.6 white")
    expect_pixel(outN, 5, 8, (0, 0, 0, 0.4), "hardenAlpha=0 keeps a=0.4 black")
    expect_pixel(outN, 12, 12, (0.5, 0.8, 0.8, 0.6), "hardenAlpha=0 keeps far partial")
    expect_pixel(outN, 0, 0, (0.2, 0.3, 0.4, 0.0), "hardenAlpha=0 keeps a==0 source")
    print("[OK] alphaThreshold / hardenAlpha verified")


def check_bench(runner: Path, plugin: Path) -> None:
    inp = make_aa_strip()
    meta, out = run_runner(runner, plugin, inp,
                           [("numberOfColors", "2"), ("color1", "0,0,0"), ("color2", "1,1,1")],
                           premul="unpremul", bench=True, bench4k=True)
    bench_ms = float(meta.get("bench1080pMs", 0.0))
    assert bench_ms > 0.0, f"bench1080pMs missing/zero: {meta}"
    assert bench_ms < 5000.0, f"bench1080pMs too slow: {bench_ms}"
    print(f"[OK] 1080p bench recorded: {bench_ms:.2f} ms/frame")

    # 4K24fps target: 5-color palette and auto colors, median of 3 runs.
    pal5 = [("numberOfColors", "5"), ("color1", "0,0,0"), ("color2", "1,1,1"),
            ("color3", "1,0,0"), ("color4", "0,0,1"), ("color5", "0,1,0")]
    meta4, _ = run_runner(runner, plugin, inp, pal5, premul="unpremul", bench4k=True)
    ms4 = float(meta4.get("bench4kMs", 0.0))
    assert ms4 > 0.0, f"bench4kMs missing/zero: {meta4}"
    print(f"[OK] 4K bench (5 colors): {ms4:.2f} ms/frame (target <= {BENCH_4K_TARGET_MS})")
    assert ms4 <= BENCH_4K_TARGET_MS, (
        f"4K24fps target missed (5 colors): {ms4:.2f} ms > {BENCH_4K_TARGET_MS} ms")

    meta4a, _ = run_runner(runner, plugin, inp,
                           [("numberOfColors", "0"), ("useAutoColors", "1")],
                           premul="unpremul", bench4k=True)
    ms4a = float(meta4a.get("bench4kMs", 0.0))
    assert ms4a > 0.0, f"bench4kMs (auto) missing/zero: {meta4a}"
    print(f"[OK] 4K bench (auto colors): {ms4a:.2f} ms/frame (target <= {BENCH_4K_TARGET_MS})")
    assert ms4a <= BENCH_4K_TARGET_MS, (
        f"4K24fps target missed (auto colors): {ms4a:.2f} ms > {BENCH_4K_TARGET_MS} ms")


def main() -> int:
    check_sources()
    check_artifacts()
    check_fixtures()
    runner = ROOT / "build" / "Release" / "ofx_host_runner.exe"
    plugin = ROOT / "build" / "CelRestore.ofx.bundle" / "Contents" / "Win64" / "CelRestore.ofx"
    check_metadata_and_basic(runner, plugin)
    check_aa_strip(runner, plugin)
    check_bit_depths(runner, plugin)
    check_alpha(runner, plugin)
    check_thin_line_protection(runner, plugin)
    check_auto_tolerance(runner, plugin)
    check_alpha_controls(runner, plugin)
    check_bench(runner, plugin)
    print("ALL CELRESTORE INDEPENDENT GATE CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
