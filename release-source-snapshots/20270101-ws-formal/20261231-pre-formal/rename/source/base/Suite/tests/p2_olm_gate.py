"""Layer-2 owned independent verification gate for P2-12 AnimeSmoother, P2-15a AC AntiAntiAlias (Item 212), P2-15b UVMap.
Workers MUST NOT modify this file.
"""
import json
import math
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
MAGIC = 0x32334752

AAA_PLUGIN_ID = "com.46slv.ac.antiantialias"
AAA_LABEL = "AC AntiAntiAlias"
AAA_GROUP = "AC"
# 111 processing/legacy values plus the Color Selection group and Controls page.
AAA_PARAM_COUNT = 113
AAA_V1 = [(name, "0") for name in ("blendGate", "thinLineAutoColors", "linePreserve")]
# Item 207 baseline: CelRestore 185-302 ms at 1080p AA cel image (must not regress).
BENCH_1080P_BASELINE_MS = 185.0
# Item 209 4K24fps target: <= 41.67 ms/frame at 3840x2160.
BENCH_4K_TARGET_MS = 41.67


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


def run_runner(runner: Path, plugin: Path, inp: np.ndarray, params: list,
               bit_depth: str = "float", premul: str = "unpremul", extra: list = None):
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        in_p = tdp / "in.rgba32f"
        out_p = tdp / "out.rgba32f"
        write_rgba32f(in_p, inp)
        extra_args = ["--bit-depth", bit_depth, "--premul", premul]
        if extra:
            extra_args += extra
        param_strs = [f"{k}={v}" for k, v in params]
        meta, out = run_ofx(runner, plugin, in_p, out_p, param_strs, extra_args)
        return meta, out


def check_hygiene(arr: np.ndarray, label: str, premul: bool = True) -> None:
    assert np.all(np.isfinite(arr)), f"{label}: NaN/Inf!"
    assert np.min(arr[:, :, 3]) >= -1e-5 and np.max(arr[:, :, 3]) <= 1.0 + 1e-5, f"{label}: alpha out of [0,1]"
    if premul:
        zero_a = arr[:, :, 3] <= 0.0
        if np.any(zero_a):
            assert float(np.max(np.abs(arr[zero_a, :3]))) <= 1e-5, f"{label}: alpha==0 fringe!"


def expect_pixel(out: np.ndarray, x: int, y: int, rgba, label: str, eps: float = 1e-4) -> None:
    got = out[y, x]
    exp = np.array(rgba, dtype=np.float32)
    if not np.allclose(got, exp, atol=eps, rtol=0.0):
        raise AssertionError(f"{label} at ({x},{y}): got {got.tolist()} expected {exp.tolist()}")


def unique_colors(arr: np.ndarray) -> int:
    return int(len(np.unique(np.round(arr.reshape(-1, 4), 5), axis=0)))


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


def make_synthetic():
    """Hard-edge ground truth H (5 palette colors) and AA variants (Item 207 harness)."""
    S = 256
    img = Image.new("RGBA", (S, S), (255, 255, 255, 255))
    d = ImageDraw.Draw(img)
    d.ellipse([32, 32, 160, 160], fill=(255, 0, 0, 255))
    d.rectangle([150, 40, 230, 120], fill=(0, 0, 255, 255))
    d.line([(20, 200), (236, 200)], fill=(0, 0, 0, 255), width=6)
    d.polygon([(40, 240), (100, 170), (160, 240)], fill=(0, 180, 0, 255))
    H = np.asarray(img, dtype=np.float32) / 255.0
    palette = [(1, 1, 1, 1), (1, 0, 0, 1), (0, 0, 1, 1), (0, 0, 0, 1), (0, 180 / 255, 0, 1)]

    def box_blur(a, k):
        pad = k // 2
        p = np.pad(a, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
        acc = np.zeros_like(a)
        for dy in range(k):
            for dx in range(k):
                acc += p[dy:dy + a.shape[0], dx:dx + a.shape[1]]
        return acc / (k * k)

    blur3 = box_blur(H, 3)
    edge = np.zeros(H.shape[:2], dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            shifted = np.roll(np.roll(H, dy, axis=0), dx, axis=1)
            edge |= np.any(np.abs(shifted - H) > 1e-6, axis=2)
    aa1 = H.copy()
    aa1[edge] = 0.5 * H[edge] + 0.5 * blur3[edge]
    aa1[:, :, 3] = 1.0
    aa2 = blur3.copy()
    aa2[:, :, 3] = 1.0
    aa3 = box_blur(H, 5)
    aa3[:, :, 3] = 1.0
    return H, palette, {"aa1_1px": aa1, "aa2_3x3": aa2, "aa3_5x5": aa3}


def palette_params(palette) -> list:
    params = [("numberOfColors", str(len(palette)))]
    for i, (r, g, b, _a) in enumerate(palette):
        params.append((f"color{i+1}", f"{r},{g},{b}"))
    return params


def check_aaa_metadata_and_basic(runner: Path, plugin: Path) -> None:
    inp = np.zeros((8, 8, 4), dtype=np.float32)
    inp[:, :, 3] = 1.0
    meta, out = run_runner(runner, plugin, inp,
                           [("numberOfColors", "2"), ("color1", "0,0,0"), ("color2", "1,1,1")])
    assert meta.get("pluginId") == AAA_PLUGIN_ID, f"bad pluginId: {meta}"
    assert meta.get("label") == AAA_LABEL, f"bad label: {meta}"
    assert meta.get("group") == AAA_GROUP, f"bad group: {meta}"
    assert int(meta.get("paramCount", -1)) == AAA_PARAM_COUNT, f"bad paramCount: {meta}"
    assert int(meta.get("width", -1)) == 8 and int(meta.get("height", -1)) == 8, f"bad size: {meta}"
    assert int(meta.get("nanInfCount", -1)) == 0, f"nanInfCount != 0: {meta}"
    assert int(meta.get("alphaOutOfRangeCount", -1)) == 0, f"alphaOutOfRangeCount != 0: {meta}"
    assert int(meta.get("fringeViolationCount", -1)) == 0, f"fringeViolationCount != 0: {meta}"
    assert np.allclose(out, inp, atol=1e-6), "black image with black+white palette must stay black"
    print(f"[OK] AC AntiAntiAlias metadata/params verified (pluginId={AAA_PLUGIN_ID}, paramCount={AAA_PARAM_COUNT})")


def check_aaa_aa_strip(runner: Path, plugin: Path) -> None:
    inp = make_aa_strip()
    palette = [("numberOfColors", "2"), ("color1", "0,0,0"), ("color2", "1,1,1")]

    meta, out = run_runner(runner, plugin, inp, palette, bit_depth="float", premul="unpremul")
    assert int(meta.get("nanInfCount", -1)) == 0, f"nanInfCount != 0: {meta}"
    for y in range(9):
        for x in range(9):
            if x <= 3:
                expect_pixel(out, x, y, (0, 0, 0, 1), "AA strip black")
            else:
                expect_pixel(out, x, y, (1, 1, 1, 1), "AA strip white")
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
    print("[OK] AC AntiAntiAlias AA strip: exact match, snap, pass-through, default auto, clamping verified")


def check_aaa_bit_depths(runner: Path, plugin: Path) -> None:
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
    # Historical 16-bit endpoint choice is a V1 compatibility assertion.
    meta16, out16 = run_runner(runner, plugin, img16, palette16 + AAA_V1, bit_depth="short", premul="unpremul")
    for y in range(9):
        for x in range(9):
            if x <= 2:
                expect_pixel(out16, x, y, (0, 0, 0, 1), "short black")
            elif x in (3, 4):
                expect_pixel(out16, x, y, (0.5, 0.5, 0.5, 1), "short 0.5", eps=2e-4)
            else:
                expect_pixel(out16, x, y, (1, 1, 1, 1), "short white")
    print("[OK] AC AntiAntiAlias Byte and Short bit-depth behavior verified")


def check_aaa_alpha(runner: Path, plugin: Path) -> None:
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
    expect_pixel(out, 6, 8, (0, 0, 0, 1), "unpremul a=0.5 -> keep black line")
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
    expect_pixel(outP, 6, 8, (0, 0, 0, 1), "premul a=0.5 -> keep black line")
    expect_pixel(outP, 12, 12, (0.3, 0.48, 0.48, 0.6), "premul a=0.6 far -> keep original")
    expect_pixel(outP, 0, 0, (0, 0, 0, 0), "premul a=0 -> transparent")
    print("[OK] AC AntiAntiAlias partial alpha and premultiplied/unpremultiplied handling verified")


def check_aaa_thin_line_protection(runner: Path, plugin: Path) -> None:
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

    img2 = np.zeros((9, 9, 4), dtype=np.float32)
    img2[:, :, 3] = 1.0
    for y in range(1, 8):
        img2[y, 4] = (0.5, 0.5, 0.5, 1.0)
    meta_l, out_l = run_runner(runner, plugin, img2, palette + [("thinLineProtection", "1")],
                               premul="unpremul")
    for y in range(1, 8):
        expect_pixel(out_l, 4, y, (1, 1, 1, 1), "light thin line protected white")
    expect_pixel(out_l, 3, 4, (0, 0, 0, 1), "light thin line background black")
    print("[OK] AC AntiAntiAlias thin-line protection verified")


def check_aaa_auto_tolerance(runner: Path, plugin: Path) -> None:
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

    meta0, out0 = run_runner(runner, plugin, img,
                             [("numberOfColors", "0"), ("useAutoColors", "1"),
                              ("autoColorTolerance", "0")], premul="unpremul")
    has_02 = np.any(np.all(np.abs(out0 - np.array([0.2, 0.2, 0.2, 1.0], dtype=np.float32)) <= 1e-3, axis=2))
    assert not has_02, "autoColorTolerance=0 must not detect the noisy 0.2 region"
    has_05 = np.any(np.all(np.abs(out0 - np.array([0.5, 0.5, 0.5, 1.0], dtype=np.float32)) <= 1e-3, axis=2))
    has_0505 = np.any(np.all(np.abs(out0 - np.array([0.505, 0.505, 0.505, 1.0], dtype=np.float32)) <= 1e-3, axis=2))
    assert has_05 and has_0505, "autoColorTolerance=0 must detect 0.5 and 0.505 separately"

    meta1, out1 = run_runner(runner, plugin, img,
                             [("numberOfColors", "0"), ("useAutoColors", "1"),
                              ("autoColorTolerance", "0.02")], premul="unpremul")
    has_02b = np.any(np.all(np.abs(out1 - np.array([0.2, 0.2, 0.2, 1.0], dtype=np.float32)) <= 1e-3, axis=2))
    assert has_02b, "autoColorTolerance=0.02 must detect the noisy 0.2 region"
    has_0505b = np.any(np.all(np.abs(out1 - np.array([0.505, 0.505, 0.505, 1.0], dtype=np.float32)) <= 1e-3, axis=2))
    assert not has_0505b, "autoColorTolerance=0.02 must merge 0.505 into 0.5"
    print("[OK] AC AntiAntiAlias auto-color tolerance verified")


def check_aaa_alpha_controls(runner: Path, plugin: Path) -> None:
    palette = [("numberOfColors", "2"), ("color1", "0,0,0"), ("color2", "1,1,1")]
    inp = make_alpha_image(premultiplied=False)

    meta3, out3 = run_runner(runner, plugin, inp, palette + [("alphaThreshold", "0.3")],
                             premul="unpremul")
    expect_pixel(out3, 5, 3, (0, 0, 0, 1), "thr0.3 a=0.6 near black -> black")
    expect_pixel(out3, 6, 3, (1, 1, 1, 1), "thr0.3 a=0.6 radius2 to white -> white")
    expect_pixel(out3, 5, 8, (0, 0, 0, 1), "thr0.3 a=0.4 -> black")
    expect_pixel(out3, 6, 8, (0, 0, 0, 1), "thr0.3 a=0.5 -> black")
    expect_pixel(out3, 12, 12, (0.5, 0.8, 0.8, 0.6), "thr0.3 far partial -> keep original")
    expect_pixel(out3, 0, 0, (1, 1, 1, 0), "thr0.3 a=0 -> transparent white")

    meta7, out7 = run_runner(runner, plugin, inp, palette + [("alphaThreshold", "0.7")],
                             premul="unpremul")
    expect_pixel(out7, 5, 3, (1, 1, 1, 0), "thr0.7 a=0.6 -> transparent white")
    expect_pixel(out7, 6, 3, (1, 1, 1, 0), "thr0.7 a=0.6 -> transparent white")
    expect_pixel(out7, 5, 8, (1, 1, 1, 0), "thr0.7 a=0.4 -> transparent white")
    expect_pixel(out7, 12, 12, (1, 1, 1, 0), "thr0.7 far a=0.6 -> transparent white")

    metaN, outN = run_runner(runner, plugin, inp, palette + [("hardenAlpha", "0")],
                             premul="unpremul")
    expect_pixel(outN, 5, 3, (0, 0, 0, 0.6), "hardenAlpha=0 keeps a=0.6 black")
    expect_pixel(outN, 6, 3, (1, 1, 1, 0.6), "hardenAlpha=0 keeps a=0.6 white")
    expect_pixel(outN, 5, 8, (0, 0, 0, 0.4), "hardenAlpha=0 keeps a=0.4 black")
    expect_pixel(outN, 12, 12, (0.5, 0.8, 0.8, 0.6), "hardenAlpha=0 keeps far partial")
    expect_pixel(outN, 0, 0, (0.2, 0.3, 0.4, 0.0), "hardenAlpha=0 keeps a==0 source")
    print("[OK] AC AntiAntiAlias alphaThreshold / hardenAlpha verified")


def check_aaa_legacy_compat(runner: Path, plugin: Path) -> None:
    palette = [("numberOfColors", "2"), ("color1", "0,0,0"), ("color2", "1,1,1")]
    inp = make_aa_strip()  # opaque 9x9
    # strength=0 identity: Float/Byte x unpremul/premul (opaque -> exact).
    for bd in ("float", "byte"):
        for pm in ("unpremul", "premul"):
            meta, out = run_runner(runner, plugin, inp, palette + [("strength", "0")],
                                   bit_depth=bd, premul=pm)
            assert int(meta.get("nanInfCount", -1)) == 0, f"strength=0 {bd}/{pm}: nanInfCount {meta}"
            if bd == "float":
                assert np.allclose(out, inp, atol=1e-6), f"strength=0 {bd}/{pm} must be identity"
            else:
                q = np.round(np.clip(inp, 0.0, 1.0) * 255.0) / 255.0
                assert np.allclose(out, q, atol=1e-6), f"strength=0 {bd}/{pm} must be quantized identity"
    # strength=0 premul alpha=0 fringe -> RGB 0.
    fr = np.zeros((4, 4, 4), dtype=np.float32)
    fr[:, :, 3] = 1.0
    fr[1, 1] = (0.2, 0.3, 0.4, 0.0)
    meta, out = run_runner(runner, plugin, fr, palette + [("strength", "0")], premul="premul")
    expect_pixel(out, 1, 1, (0, 0, 0, 0), "strength=0 premul a=0 fringe")
    # strength=1 equals default.
    meta1, out1 = run_runner(runner, plugin, inp, palette + [("strength", "1")], premul="unpremul")
    metaD, outD = run_runner(runner, plugin, inp, palette, premul="unpremul")
    assert np.allclose(out1, outD, atol=1e-6), "strength=1 must equal default"
    # 0<strength<1: premul-space linear blend (opaque -> straight blend).
    metaH, outH = run_runner(runner, plugin, inp, palette + [("strength", "0.5")], premul="unpremul")
    expected = 0.5 * outD + 0.5 * inp
    assert np.allclose(outH, expected, atol=1e-4), "strength=0.5 must be 50/50 blend of core output and source"
    # edgeThreshold inert.
    metaE1, outE1 = run_runner(runner, plugin, inp, palette + [("edgeThreshold", "0.01")], premul="unpremul")
    metaE2, outE2 = run_runner(runner, plugin, inp, palette + [("edgeThreshold", "0.5")], premul="unpremul")
    assert np.allclose(outE1, outE2, atol=1e-6), "edgeThreshold must be inert"
    assert np.allclose(outE1, outD, atol=1e-6), "edgeThreshold must not change default output"
    print("[OK] AC AntiAntiAlias legacy compat: strength=0 identity (Byte/Float, premul/straight), "
          "strength=1 default, 0<strength<1 blend, edgeThreshold inert")


def check_aaa_boundaries(runner: Path, plugin: Path) -> None:
    palette = [("numberOfColors", "2"), ("color1", "0,0,0"), ("color2", "1,1,1")]
    inp = make_aa_strip()
    meta0, out0 = run_runner(runner, plugin, inp, palette, premul="unpremul")
    # Non-finite input: NaN/Inf must never reach the output.
    nf = np.zeros((8, 8, 4), dtype=np.float32)
    nf[:, :, 3] = 1.0
    nf[:, :, 0] = 0.5
    nf[1, 1] = (np.nan, 0.5, 0.5, 1.0)
    nf[2, 2] = (np.inf, 0.2, 0.2, 1.0)
    nf[3, 3] = (0.5, -np.inf, 0.5, 1.0)
    nf[4, 4] = (0.5, 0.5, np.nan, 1.0)
    nf[5, 5] = (0.5, 0.5, 0.5, np.nan)
    for pm in ("unpremul", "premul"):
        meta, out = run_runner(runner, plugin, nf, palette, premul=pm)
        assert int(meta.get("nanInfCount", -1)) == 0, f"non-finite {pm}: nanInfCount {meta}"
        assert np.all(np.isfinite(out)), f"non-finite {pm}: output not finite"
        assert int(meta.get("alphaOutOfRangeCount", -1)) == 0, f"non-finite {pm}: alpha OOR {meta}"
        if pm == "premul":
            assert int(meta.get("fringeViolationCount", -1)) == 0, f"non-finite premul: fringe {meta}"
    # Padded and negative row stride (float bytes).
    for stride in (9 * 16 + 208, -(9 * 16 + 208)):
        meta, out = run_runner(runner, plugin, inp, palette, premul="unpremul",
                               extra=["--row-stride", str(stride)])
        assert int(meta.get("rowStride", 0)) == stride, f"rowStride not echoed: {meta}"
        assert np.allclose(out, out0, atol=1e-6), f"row-stride {stride} changed output"
    # Non-zero image origin.
    meta, out = run_runner(runner, plugin, inp, palette, premul="unpremul",
                           extra=["--origin", "5,7"])
    assert int(meta.get("originX", -1)) == 5 and int(meta.get("originY", -1)) == 7, f"origin not echoed: {meta}"
    assert np.allclose(out, out0, atol=1e-6), "non-zero origin changed output"
    # Different dst size: 9x9 src -> 12x12 dst; outside intersection is 0.
    meta, out = run_runner(runner, plugin, inp, palette, premul="unpremul",
                           extra=["--dst-size", "12,12"])
    assert out.shape == (12, 12, 4), f"dst-size output shape {out.shape}"
    assert np.allclose(out[:9, :9], out0, atol=1e-6), "dst-size top-left 9x9 differs"
    assert np.allclose(out[9:, :], 0.0, atol=1e-6) and np.allclose(out[:, 9:], 0.0, atol=1e-6), "dst-size outside not zero"
    # Partial renderWindow: outside stays sentinel 0.123456, inside matches full result.
    meta, out = run_runner(runner, plugin, inp, palette, premul="unpremul",
                           extra=["--render-window", "2,2,7,7"])
    assert out.shape == (9, 9, 4), f"render-window output shape {out.shape}"
    mask = np.zeros((9, 9), dtype=bool)
    mask[2:7, 2:7] = True
    assert np.allclose(out[~mask], 0.123456, atol=1e-5), "render-window outside sentinel changed"
    assert np.allclose(out[mask], out0[mask], atol=1e-6), "render-window inside differs"
    # Mixed depth (Float src -> Byte dst, Byte src -> Float dst): finite, 2 colors.
    for bd, dbd in (("float", "byte"), ("byte", "float")):
        meta, out = run_runner(runner, plugin, inp, palette, bit_depth=bd, premul="unpremul",
                               extra=["--dst-bit-depth", dbd])
        assert int(meta.get("nanInfCount", -1)) == 0, f"mixed {bd}->{dbd}: nanInfCount {meta}"
        assert int(meta.get("alphaOutOfRangeCount", -1)) == 0, f"mixed {bd}->{dbd}: alpha OOR {meta}"
        assert unique_colors(out) == 2, f"mixed {bd}->{dbd}: expected 2 colors, got {unique_colors(out)}"
    print("[OK] AC AntiAntiAlias boundaries: non-finite, padded/negative stride, origin, dst-size, "
          "partial renderWindow, mixed depth verified")


def check_aaa_source_contract() -> None:
    src = (ROOT / "ofx" / "p2_olm" / "anti_anti_alias_ofx.cpp").read_text(encoding="utf-8", errors="replace")
    for tok in ["com.46slv.ac.antiantialias", "AC AntiAntiAlias", "AC",
                "strength", "edgeThreshold", "getValueAtTime", "color100",
                "setSupportsMultiResolution(false)", "setRenderThreadSafety",
                "eRenderInstanceSafe", "setSupportsCudaRender(false)",
                "setSupportsCudaRender(true)", "setSupportsCudaStream(true)",
                "if (celrestore::gpu::available())", "if (args.isEnabledCudaRender)",
                "celrestore::gpu::device_cpu_fallback", "kOfxStatFailed"]:
        assert tok in src, f"AAA wrapper missing required token: {tok}"
    # Event159 GPU support is conditional. The same CPU route remains required,
    # and device pointers must be dispatched/staged before any CPU pixel reads.
    assert src.index("if (args.isEnabledCudaRender)") < src.index("src->getPixelAddress"), "AAA CUDA dispatch must precede CPU pixel access"
    assert "getValue()" not in src, "AAA wrapper must use getValueAtTime(args.time), not getValue()"
    print(f"[OK] AC AntiAntiAlias wrapper source contract verified ({AAA_PARAM_COUNT} descriptors, getValueAtTime, legacy params)")


def check_aaa_quality(runner: Path, plugin: Path) -> None:
    H, pal5, variants = make_synthetic()
    # The original exact palette oracle remains a V1 test.
    # Item 219 default quality is covered by aaa_item219_gate.py.
    params = palette_params(pal5) + [("useAutoColors", "0")] + AAA_V1
    results = {}
    for name, arr in variants.items():
        meta, out = run_runner(runner, plugin, arr, params, premul="unpremul")
        diff = np.abs(out - H)
        exact = float(np.mean(np.max(diff, axis=2) <= 2.0 / 255.0))
        psnr = psnr_db(out, H)
        colors = unique_colors(out)
        results[name] = (exact, psnr, colors)
        assert exact >= 0.99, f"{name}: exact {exact:.4f} < 0.99 (Item 207 baseline 99.4-100%)"
        assert colors == 5, f"{name}: expected 5 palette colors, got {colors}"
    # Auto colors (zero-config) on the 3x3 AA variant.
    metaA, outA = run_runner(runner, plugin, variants["aa2_3x3"],
                             [("numberOfColors", "0"), ("useAutoColors", "1")] + AAA_V1, premul="unpremul")
    exactA = float(np.mean(np.max(np.abs(outA - H), axis=2) <= 2.0 / 255.0))
    colorsA = unique_colors(outA)
    assert exactA >= 0.99, f"auto colors aa2_3x3: exact {exactA:.4f} < 0.99"
    assert colorsA <= 5, f"auto colors aa2_3x3: expected <=5 colors, got {colorsA}"
    print("[OK] AC AntiAntiAlias quality: " + ", ".join(
        f"{k} exact={v[0]*100:.2f}% PSNR={v[1]:.2f}dB colors={v[2]}" for k, v in results.items())
        + f", auto aa2_3x3 exact={exactA*100:.2f}% colors={colorsA}")


def check_aaa_perf(runner: Path, plugin: Path) -> None:
    _, pal5, variants = make_synthetic()
    aa = variants["aa2_3x3"]
    pal_params = palette_params(pal5) + [("useAutoColors", "0")]
    auto_params = [("numberOfColors", "0"), ("useAutoColors", "1")]

    def median_ms(img, params, runs=3):
        vals = []
        for _ in range(runs):
            meta, _out = run_runner(runner, plugin, img, params, premul="unpremul")
            vals.append(float(meta.get("elapsedMs", 0.0)))
        vals.sort()
        return vals[len(vals) // 2]

    img1080 = np.tile(aa, (5, 8, 1))[:1080, :1920].copy()
    ms1080_pal = median_ms(img1080, pal_params)
    ms1080_auto = median_ms(img1080, auto_params)
    assert ms1080_pal > 0.0 and ms1080_auto > 0.0
    assert ms1080_pal <= BENCH_1080P_BASELINE_MS, (
        f"1080p palette {ms1080_pal:.2f} ms > Item 207 baseline {BENCH_1080P_BASELINE_MS} ms")
    assert ms1080_auto <= BENCH_1080P_BASELINE_MS, (
        f"1080p auto {ms1080_auto:.2f} ms > Item 207 baseline {BENCH_1080P_BASELINE_MS} ms")

    # 4K24fps target: same synthetic 4K cel image as CelRestore Item 209 (--bench-4k, median of 3).
    # The 4K bench image's flat colors are {black, white, red, blue, green(0,1,0)}; use that exact
    # palette so the flat regions hit the exact-match fast path (as in CelRestore's gate).
    pal4k = [("numberOfColors", "5"), ("color1", "0,0,0"), ("color2", "1,1,1"),
             ("color3", "1,0,0"), ("color4", "0,0,1"), ("color5", "0,1,0")]
    # The shared PC can be busy with other agents' builds/tests; retry up to 3 times and take the
    # best median so a transient load spike does not fail a correct implementation. All attempts
    # are printed for transparency.
    def bench4k_attempts(params, attempts=3):
        vals = []
        for _ in range(attempts):
            meta, _ = run_runner(runner, plugin, aa, params, premul="unpremul", extra=["--bench-4k"])
            v = float(meta.get("bench4kMs", 0.0))
            vals.append(v)
            if 0.0 < v <= BENCH_4K_TARGET_MS:
                break
        return vals

    vals4_pal = bench4k_attempts(pal4k)
    vals4_auto = bench4k_attempts(auto_params)
    ms4k_pal = min(vals4_pal)
    ms4k_auto = min(vals4_auto)
    assert ms4k_pal > 0.0 and ms4k_auto > 0.0, f"bench4kMs missing/zero: {vals4_pal} / {vals4_auto}"
    assert ms4k_pal <= BENCH_4K_TARGET_MS, (
        f"4K palette {ms4k_pal:.2f} ms > 4K24fps target {BENCH_4K_TARGET_MS} ms (attempts={vals4_pal})")
    assert ms4k_auto <= BENCH_4K_TARGET_MS, (
        f"4K auto {ms4k_auto:.2f} ms > 4K24fps target {BENCH_4K_TARGET_MS} ms (attempts={vals4_auto})")
    print(f"[OK] AC AntiAntiAlias perf: 1080p palette={ms1080_pal:.2f}ms auto={ms1080_auto:.2f}ms "
          f"(baseline <= {BENCH_1080P_BASELINE_MS}ms); 4K palette={ms4k_pal:.2f}ms auto={ms4k_auto:.2f}ms "
          f"(target <= {BENCH_4K_TARGET_MS}ms; attempts pal={vals4_pal} auto={vals4_auto})")


def main() -> None:
    runner = ROOT / "build" / "Release" / "ofx_host_runner.exe"
    p_sm = ROOT / "build" / "ACAnimeSmoother.ofx.bundle" / "Contents" / "Win64" / "ACAnimeSmoother.ofx"
    p_aaa = ROOT / "build" / "ACAntiAntiAlias.ofx.bundle" / "Contents" / "Win64" / "ACAntiAntiAlias.ofx"
    p_uv = ROOT / "build" / "ACUVMap.ofx.bundle" / "Contents" / "Win64" / "ACUVMap.ofx"
    assert runner.is_file() and p_sm.is_file() and p_aaa.is_file() and p_uv.is_file()

    # Staircase diagonal cel for AnimeSmoother (128x128)
    yy, xx = np.mgrid[0:128, 0:128]
    stair = np.zeros((128, 128, 4), dtype=np.float32)
    mask = (yy > (xx * 0.5 + 32)).astype(np.float32)
    stair[:, :, 0] = 0.9 * mask
    stair[:, :, 1] = 0.2 * mask
    stair[:, :, 2] = 0.2 * mask
    stair[:, :, 3] = mask

    # Texture + Identity UV map for UVMap
    tex = np.zeros((128, 128, 4), dtype=np.float32)
    tex[:, :, 0] = xx / 127.0
    tex[:, :, 1] = yy / 127.0
    tex[:, :, 2] = 0.5
    tex[:, :, 3] = 1.0
    uv_id = np.zeros((128, 128, 4), dtype=np.float32)
    uv_id[:, :, 0] = xx / 127.0
    uv_id[:, :, 1] = yy / 127.0
    uv_id[:, :, 3] = 1.0

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        stair_p = tdp / "stair.rgba32f"
        tex_p = tdp / "tex.rgba32f"
        uv_p = tdp / "uv.rgba32f"
        write_rgba32f(stair_p, stair)
        write_rgba32f(tex_p, tex)
        write_rgba32f(uv_p, uv_id)

        # --- P2-12 AnimeSmoother ---
        meta_sid, out_sid = run_ofx(runner, p_sm, stair_p, tdp / "sm_id.rgba32f", ["strength=0.0"])
        assert meta_sid["pluginId"] == "com.46slv.ac.animesmoother"
        assert meta_sid["group"] == "AC"
        assert float(np.max(np.abs(out_sid - stair))) < 1e-5, "AnimeSmoother strength=0 must be identity"

        meta_sm, out_sm = run_ofx(runner, p_sm, stair_p, tdp / "sm_run.rgba32f",
                                  ["strength=1.0", "edgeThreshold=0.08", "searchLength=8"], ["--bench-1080p"])
        check_hygiene(out_sm, "sm_run")
        assert float(np.mean(np.abs(out_sm - stair))) > 1e-4, "AnimeSmoother did not smooth staircase!"
        assert float(np.max(np.abs(out_sm[110:124, 10:120] - stair[110:124, 10:120]))) < 1e-4, "AnimeSmoother altered flat interior!"
        _, out_sm8 = run_ofx(runner, p_sm, stair_p, tdp / "sm_b8.rgba32f",
                             ["strength=1.0", "edgeThreshold=0.08", "searchLength=8"], ["--bit-depth", "byte"])
        psnr_sm = psnr_db(out_sm, out_sm8)
        assert psnr_sm >= 45.0, f"AnimeSmoother Byte PSNR too low: {psnr_sm:.2f}"
        bench_sm = float(meta_sm.get("bench1080pMs", 0.0))
        assert bench_sm > 0.0

        # --- P2-15a AC AntiAntiAlias (Item 212: CelRestore core/OFX port) ---
        check_aaa_metadata_and_basic(runner, p_aaa)
        check_aaa_aa_strip(runner, p_aaa)
        check_aaa_bit_depths(runner, p_aaa)
        check_aaa_alpha(runner, p_aaa)
        check_aaa_thin_line_protection(runner, p_aaa)
        check_aaa_auto_tolerance(runner, p_aaa)
        check_aaa_alpha_controls(runner, p_aaa)
        check_aaa_legacy_compat(runner, p_aaa)
        check_aaa_boundaries(runner, p_aaa)
        check_aaa_source_contract()
        check_aaa_quality(runner, p_aaa)
        check_aaa_perf(runner, p_aaa)

        # --- P2-15b UVMap ---
        meta_uv, out_uv = run_ofx(runner, p_uv, tex_p, tdp / "uv_id.rgba32f",
                                  ["uOffset=0.0", "vOffset=0.0", "uScale=1.0", "vScale=1.0", "flipV=0", "wrapMode=0"],
                                  ["--bg", str(uv_p), "--bench-1080p"])
        assert meta_uv["pluginId"] == "com.46slv.ac.uvmap"
        check_hygiene(out_uv, "uv_id")
        p_uv_id = psnr_db(tex, out_uv)
        assert p_uv_id >= 50.0, f"UVMap identity PSNR too low: {p_uv_id:.2f}"
        _, out_uvf = run_ofx(runner, p_uv, tex_p, tdp / "uv_flip.rgba32f",
                             ["flipV=1"], ["--bg", str(uv_p)])
        assert float(out_uvf[10, 64, 1]) > float(out_uvf[110, 64, 1]) + 0.5, "UVMap flipV did not flip V!"
        bench_uv = float(meta_uv.get("bench1080pMs", 0.0))
        assert bench_uv > 0.0

    print(f"[OK] P2-12 AnimeSmoother (PSNR={psnr_sm:.2f}dB, 1080p={bench_sm:.2f}ms), "
          f"P2-15a AC AntiAntiAlias (Item 212), P2-15b UVMap (idPSNR={p_uv_id:.2f}dB, 1080p={bench_uv:.2f}ms)")
    print("ALL P2 OLM CORE GATE CHECKS PASSED")


if __name__ == "__main__":
    main()
