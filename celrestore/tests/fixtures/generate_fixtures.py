"""Generate deterministic 256x256 synthetic fixtures for CelRestore tests.

All images are synthetic (no third-party artwork). AA fixtures are drawn at
4x supersampling and box-downscaled so unique colors exceed 8.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parent / "png"
S = 256
SS = 4


def save(img: Image.Image, name: str) -> None:
    img.convert("RGBA").save(OUT / name)


def downscale(img: Image.Image) -> Image.Image:
    return img.resize((S, S), Image.BOX)


def circle() -> None:
    big = Image.new("RGBA", (S * SS, S * SS), (255, 255, 255, 255))
    d = ImageDraw.Draw(big)
    # red filled circle
    d.ellipse([48 * SS, 48 * SS, 208 * SS, 208 * SS], fill=(255, 0, 0, 255))
    # black outline circle
    d.ellipse([48 * SS, 48 * SS, 208 * SS, 208 * SS], outline=(0, 0, 0, 255), width=6 * SS)
    # small black rect line
    d.rectangle([20 * SS, 120 * SS, 236 * SS, 126 * SS], fill=(0, 0, 0, 255))
    save(downscale(big), "cel_aa_circle.png")


def lineart_transparent() -> None:
    big = Image.new("RGBA", (S * SS, S * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(big)
    d.ellipse([40 * SS, 40 * SS, 216 * SS, 216 * SS], outline=(0, 0, 0, 255), width=8 * SS)
    d.line([(20 * SS, 128 * SS), (236 * SS, 128 * SS)], fill=(0, 0, 0, 255), width=6 * SS)
    d.line([(128 * SS, 20 * SS), (128 * SS, 236 * SS)], fill=(0, 0, 0, 255), width=6 * SS)
    img = downscale(big)
    arr = np.asarray(img).copy()
    arr[:, :, 0:3] = 0  # RGB black (straight space)
    save(Image.fromarray(arr, "RGBA"), "cel_aa_lineart_transparent.png")


def render_3d() -> None:
    big = Image.new("RGBA", (S * SS, S * SS), (255, 255, 255, 255))
    d = ImageDraw.Draw(big)
    d.rectangle([16 * SS, 16 * SS, 110 * SS, 110 * SS], fill=(255, 128, 0, 255))   # orange
    d.rectangle([140 * SS, 16 * SS, 240 * SS, 110 * SS], fill=(0, 64, 255, 255))   # blue
    d.polygon([(32 * SS, 240 * SS), (128 * SS, 140 * SS), (224 * SS, 240 * SS)], fill=(0, 200, 120, 255))
    d.ellipse([100 * SS, 90 * SS, 156 * SS, 146 * SS], fill=(255, 220, 0, 255))     # yellow
    save(downscale(big), "cel_aa_3d_render.png")


def noaa_flat() -> None:
    img = Image.new("RGBA", (S, S), (255, 255, 255, 255))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 127, 127], fill=(0, 0, 0, 255))
    d.rectangle([128, 0, 255, 127], fill=(255, 0, 0, 255))
    d.rectangle([0, 128, 127, 255], fill=(255, 0, 0, 255))
    d.ellipse([64, 64, 192, 192], fill=(0, 0, 0, 255))
    d.rectangle([100, 100, 156, 156], fill=(255, 255, 255, 255))
    save(img, "cel_noaa_flat.png")


def alpha_edge() -> None:
    big = Image.new("RGBA", (S * SS, S * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(big)
    d.ellipse([32 * SS, 32 * SS, 224 * SS, 224 * SS], fill=(255, 0, 0, 255))
    d.rectangle([80 * SS, 80 * SS, 176 * SS, 176 * SS], fill=(0, 0, 255, 255))
    save(downscale(big), "cel_aa_alpha_edge.png")


def palette_ramp() -> None:
    arr = np.zeros((S, S, 4), dtype=np.uint8)
    arr[:, :, 3] = 255
    for x in range(S):
        if x < 128:
            t = x / 127.0
            r = int(round(255 * t)); g = 0; b = 0
        else:
            t = (x - 128) / 127.0
            r = 255; g = int(round(255 * t)); b = int(round(255 * t))
        if x == 127:
            r, g, b = 255, 0, 0
        arr[:, x, 0], arr[:, x, 1], arr[:, x, 2] = r, g, b
    # horizontal black line with hard edge for structure
    save(Image.fromarray(arr, "RGBA"), "cel_aa_palette_ramp.png")


def thin_lines() -> None:
    # Opaque white bg, 1px/2px black lines (H/V/diagonal), corner, dots, AA edges (4x supersampled).
    big = Image.new("RGBA", (S * SS, S * SS), (255, 255, 255, 255))
    d = ImageDraw.Draw(big)
    black = (0, 0, 0, 255)
    d.line([(20 * SS, 64 * SS), (236 * SS, 64 * SS)], fill=black, width=1 * SS)      # 1px horizontal
    d.line([(64 * SS, 20 * SS), (64 * SS, 236 * SS)], fill=black, width=1 * SS)      # 1px vertical
    d.line([(20 * SS, 128 * SS), (236 * SS, 128 * SS)], fill=black, width=2 * SS)     # 2px horizontal
    d.line([(128 * SS, 140 * SS), (128 * SS, 236 * SS)], fill=black, width=2 * SS)    # 2px vertical
    d.line([(150 * SS, 20 * SS), (236 * SS, 106 * SS)], fill=black, width=1 * SS)     # diagonal
    d.line([(160 * SS, 180 * SS), (236 * SS, 236 * SS)], fill=black, width=2 * SS)    # diagonal 2px
    d.rectangle([180 * SS, 20 * SS, 220 * SS, 60 * SS], outline=black, width=1 * SS)   # corner/rect
    for cx, cy in ((40, 180), (60, 200), (220, 160), (200, 220)):
        d.ellipse([(cx - 3) * SS, (cy - 3) * SS, (cx + 3) * SS, (cy + 3) * SS], fill=black)  # small dots
    # small red accent so palette checks have a third colour present in the scene
    d.rectangle([20 * SS, 220 * SS, 52 * SS, 236 * SS], fill=(255, 0, 0, 255))
    save(downscale(big), "cel_thin_lines.png")


def scan_noise() -> None:
    # Opaque scan-like image: flat cel regions (supersampled for AA edges) plus
    # deterministic fine paper noise (+/-2 levels per channel). Tolerance 0 finds
    # (almost) no uniform 3x3; tolerance 0.02 (>= 4/255 neighbour spread) finds the bases.
    big = Image.new("RGBA", (S * SS, S * SS), (255, 255, 255, 255))
    d = ImageDraw.Draw(big)
    d.rectangle([16 * SS, 16 * SS, 150 * SS, 150 * SS], fill=(235, 190, 160, 255))   # skin/paper tone
    d.rectangle([150 * SS, 100 * SS, 240 * SS, 240 * SS], fill=(40, 90, 220, 255))   # blue
    d.ellipse([120 * SS, 120 * SS, 230 * SS, 230 * SS], fill=(230, 40, 40, 255))     # red (overlaps blue)
    d.polygon([(20 * SS, 240 * SS), (90 * SS, 160 * SS), (160 * SS, 240 * SS)], fill=(30, 30, 30, 255))
    img = downscale(big)
    arr = np.asarray(img).astype(np.int16)
    rng = np.random.default_rng(209209)
    noise = rng.integers(-2, 3, size=(S, S, 3)).astype(np.int16)
    arr[:, :, 0:3] = np.clip(arr[:, :, 0:3] + noise, 0, 255)
    arr[:, :, 3] = 255
    save(Image.fromarray(arr.astype(np.uint8), "RGBA"), "cel_scan_noise.png")


def aa_partial_alpha() -> None:
    # RGBA: opaque interiors with partial-alpha AA levels (0.2/0.4/0.6/0.8) at edges,
    # produced by supersampling shapes onto transparency and box-downscaling.
    big = Image.new("RGBA", (S * SS, S * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(big)
    d.ellipse([32 * SS, 32 * SS, 180 * SS, 180 * SS], fill=(255, 0, 0, 255))          # red disc
    d.rectangle([120 * SS, 120 * SS, 236 * SS, 236 * SS], fill=(0, 0, 255, 255))      # blue square
    d.rectangle([40 * SS, 190 * SS, 110 * SS, 240 * SS], fill=(0, 0, 0, 255))         # black bar
    img = downscale(big)
    arr = np.asarray(img).copy()
    # Explicit partial-alpha level bands along a test edge staircase (straight space):
    # rows of red with alpha 51/102/153/204 (0.2/0.4/0.6/0.8) next to the opaque disc.
    for i, a in enumerate((51, 102, 153, 204)):
        y = 200 + i * 6
        arr[y:y + 6, 190:246] = (255, 0, 0, a)
    save(Image.fromarray(arr, "RGBA"), "cel_aa_partial_alpha.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    circle()
    lineart_transparent()
    render_3d()
    noaa_flat()
    alpha_edge()
    palette_ramp()
    thin_lines()
    scan_noise()
    aa_partial_alpha()
    print("FIXTURES GENERATED")


if __name__ == "__main__":
    main()
