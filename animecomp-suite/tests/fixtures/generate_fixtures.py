"""Generate deterministic 256x256 RGBA anime cel PNG fixtures."""
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parent / "png"
W = H = 256


def save(name, arr_u8):
    OUT.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr_u8.astype(np.uint8), mode="RGBA").save(OUT / name)
    print(f"generated {name}")


def main():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    # cel_circle_aa: anti-aliased circle, transparent outside
    dist = np.sqrt((xx - 128) ** 2 + (yy - 128) ** 2)
    alpha = np.clip((80.0 - dist) + 0.5, 0.0, 1.0)
    img = np.zeros((H, W, 4))
    img[:, :, 0], img[:, :, 1], img[:, :, 2] = 0.92, 0.35, 0.45
    img[:, :, 3] = alpha
    # premul-ish straight PNG stores straight RGB + alpha; PIL RGBA is straight
    save("cel_circle_aa.png", np.dstack([img[:, :, :3] * 255, alpha * 255]))

    # cel_sharp_corners_noaa: hard-edged rectangle, no AA
    img = np.zeros((H, W, 4))
    alpha = ((xx >= 48) & (xx < 208) & (yy >= 64) & (yy < 192)).astype(float)
    arr = np.zeros((H, W, 4))
    arr[:, :, 0], arr[:, :, 1], arr[:, :, 2] = 0.2, 0.6, 0.95
    arr[:, :, 3] = alpha
    save("cel_sharp_corners_noaa.png", arr * 255)

    # cel_lineart_only: black line art on transparent (colored strokes, alpha = stroke)
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(canvas)
    d.ellipse([40, 40, 216, 216], outline=(10, 10, 20, 255), width=5)
    d.line([(40, 128), (216, 128)], fill=(10, 10, 20, 255), width=4)
    d.line([(128, 40), (128, 216)], fill=(10, 10, 20, 255), width=4)
    d.rectangle([90, 90, 166, 166], outline=(10, 10, 20, 255), width=3)
    save("cel_lineart_only.png", np.asarray(canvas))

    # backgrounds (fully opaque gradients)
    t = yy / (H - 1)
    bg = np.zeros((H, W, 4)); bg[:, :, 3] = 1.0
    bg[:, :, 0], bg[:, :, 1], bg[:, :, 2] = 0.98, 0.98, 0.97
    bg[:, :, 0] *= (1 - 0.1 * t); bg[:, :, 1] *= (1 - 0.08 * t); bg[:, :, 2] *= (1 - 0.05 * t)
    save("bg_bright_white.png", bg * 255)

    bg = np.zeros((H, W, 4)); bg[:, :, 3] = 1.0
    bg[:, :, 0] = 0.95 - 0.25 * t
    bg[:, :, 1] = 0.45 - 0.15 * t
    bg[:, :, 2] = 0.12 + 0.25 * t
    save("bg_sunset_orange.png", bg * 255)

    bg = np.zeros((H, W, 4)); bg[:, :, 3] = 1.0
    bg[:, :, 0] = 0.02 + 0.08 * t
    bg[:, :, 1] = 0.03 + 0.10 * t
    bg[:, :, 2] = 0.10 + 0.25 * t
    # a few stars
    rng = np.random.default_rng(42)
    for _ in range(120):
        sx, sy = int(rng.integers(0, W)), int(rng.integers(0, 180))
        bg[sy, sx, :3] = 0.95
    save("bg_dark_night.png", bg * 255)

    # cel_full_opaque: fully opaque cel character-ish block composition
    img = np.zeros((H, W, 4)); img[:, :, 3] = 1.0
    img[:, :, 0], img[:, :, 1], img[:, :, 2] = 0.55, 0.75, 0.95
    face = (xx - 128) ** 2 / 60.0 ** 2 + (yy - 110) ** 2 / 70.0 ** 2 <= 1.0
    img[face] = [0.98, 0.85, 0.70, 1.0]
    body = (yy >= 170) & (yy < 256) & (xx >= 80) & (xx < 176)
    img[body] = [0.25, 0.35, 0.80, 1.0]
    save("cel_full_opaque.png", img * 255)

    print("FIXTURES GENERATED")


if __name__ == "__main__":
    main()
