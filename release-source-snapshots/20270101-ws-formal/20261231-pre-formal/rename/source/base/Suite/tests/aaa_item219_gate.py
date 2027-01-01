"""Item 219 AC AntiAntiAlias: synthetic/legacy regression and optional private real-plate check.

Default fixture checks require only the Suite mock runner and candidate DLL. The
optional private plates and signed-off baseline binaries are not repository inputs.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

from p2_olm_gate import check_hygiene, run_runner

LEGACY = [(name, "0") for name in ("blendGate", "thinLineAutoColors", "linePreserve")]
MANUAL = [("numberOfColors", "2"), ("color1", "0,0,0"), ("color2", "1,1,1")]
LUMA = np.array((0.299, 0.587, 0.114), dtype=np.float32)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def composite(x, background, is_premul=False):
    a = x[..., 3:]
    rgb = x[..., :3] if is_premul else x[..., :3] * a
    return rgb + np.float32(background) * (1.0 - a)


def as_premul(x):
    out = x.copy()
    out[..., :3] *= out[..., 3:]
    return out


def fixtures():
    white = np.ones((33, 29, 4), dtype=np.float32)
    hard = white.copy()
    hard[2:-2, 14, :3] = (0.15, 0.06, 0.13)
    aa = hard.copy()
    aa[2:-2, 14, :3] = (0.12, 0.22, 0.14)
    aa[2:-2, [13, 15], :3] = 0.65
    partial = np.zeros_like(white)
    partial[..., :3] = 1.0
    partial[2:-2, 14, :3] = (0.10, 0.08, 0.13)
    partial[2:-2, 14, 3] = np.resize(np.array([0.499, 0.5, 0.501, 0.65, 1.0], np.float32),
                                         len(partial[2:-2]))
    return {"hard": hard, "aa": aa, "partial": partial}


def components(mask):
    """8-connected count via run-length scan; no image-analysis dependency."""
    # Pair changes after padding so rows beginning/ending in True are handled.
    boundaries = np.diff(np.pad(mask, ((0, 0), (1, 1))), axis=1)
    parent = []

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    prev = []
    for row in boundaries:
        current = []
        left = 0
        for start, end in np.flatnonzero(row).reshape(-1, 2):
            idx = len(parent)
            parent.append(idx)
            current.append((start, end, idx))
            # [start,end) runs touch across rows when end>=other.start.
            while left < len(prev) and prev[left][1] < start:
                left += 1
            j = left
            while j < len(prev) and prev[j][0] <= end:
                a, b = root(idx), root(prev[j][2])
                if a != b:
                    parent[b] = a
                j += 1
        prev = current
    return sum(i == p for i, p in enumerate(parent))


def loss_metrics(old, new):
    old_y, new_y = old[..., :3] @ LUMA, new[..., :3] @ LUMA
    old_a, new_a = old[..., 3], new[..., 3]
    old_dark = (old_y < 0.3) & (old_a > 0.5)
    new_dark = (new_y < 0.3) & (new_a > 0.5)
    nondark = ((old_y >= 0.5) | (old_a <= 0.5))
    h, w = old_dark.shape
    n_pad = np.pad(nondark, 1)
    close = np.logical_or.reduce(
        [n_pad[y:y+h, x:x+w] for y in range(3) for x in range(3) if (x, y) != (1, 1)]
    )
    thin = old_dark & close
    _, counts = np.unique(np.round(new.reshape(-1, 4), 5), axis=0, return_counts=True)
    purity = float(np.sort(counts)[-16:].sum() / counts.sum())
    thin_total, thin_kept = int(thin.sum()), int((thin & new_dark).sum())
    return {
        "thin_old": thin_total, "thin_kept": thin_kept,
        "thin_retention": thin_kept / max(1, thin_total),
        "components_old": components(old_dark), "components_new": components(new_dark),
        "top16_purity": purity,
        "white_composite_mae": float(np.abs(composite(old, 1.0) - composite(new, 1.0)).mean()),
        "black_composite_mae": float(np.abs(composite(old, 0.0) - composite(new, 0.0)).mean()),
        "alpha_mae": float(np.abs(old_a - new_a).mean()),
    }


def synthetic(args):
    report = {}
    for name, original in fixtures().items():
        results = {}
        for context in ("unpremul", "premul"):
            is_p = context == "premul"
            img = as_premul(original) if is_p else original
            # Test both auto and explicit palettes, with the same RGBA fixture.
            for label, params in (("manual", MANUAL), ("auto", [])):
                meta, out = run_runner(args.runner, args.candidate, img, params, premul=context)
                results[(context, label)] = out
                check_hygiene(out, name, premul=is_p)
                if args.v1:
                    _, legacy = run_runner(args.runner, args.candidate, img, params + LEGACY,
                                           premul=context)
                    _, reference = run_runner(args.runner, args.v1, img, params, premul=context)
                    assert legacy.astype("<f4").tobytes() == reference.astype("<f4").tobytes(), (
                        name, context, label, "V1 differs"
                    )
        max_comp_error = 0.0
        for label in ("manual", "auto"):
            op, os = results[("premul", label)], results[("unpremul", label)]
            for b in (0.0, 1.0):
                p, s = composite(op, b, True), composite(os, b)
                max_comp_error = max(max_comp_error, float(np.abs(p - s).max()))
                assert np.allclose(p, s, atol=2e-6, rtol=0), (name, label, b)
            if name == "partial":
                line_alpha = os[2:-2, 14, 3]
                alpha_in = original[2:-2, 14, 3]
                assert np.all(line_alpha[alpha_in < 0.5] == 0)
                assert np.all(line_alpha[alpha_in >= 0.5] >= 0.5)
                assert np.any(alpha_in == 0.5)
                predict = line_alpha[alpha_in >= 0.5]
                assert np.all(composite(os, 1.0)[2:-2, 14, :][alpha_in >= 0.5] @ LUMA
                              <= (1.0 - predict) + 0.25), (name, label, "bright halo erases line")
            else:
                assert np.all(os[2:-2, 14, :3] @ LUMA < 0.3), (name, label, "line erased")
        report[name] = {"composite_maxabs": max_comp_error, "legacy_cases": 4 if args.v1 else 0}
    return report


def real(args):
    seen = set()
    report = []
    for path in sorted(args.real_dir.glob("*.png")):
        fingerprint = digest(path)
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        source = np.array(Image.open(path).convert("RGBA"), np.float32) / np.float32(255)
        _, reference = run_runner(args.runner, args.old_suite, source, [])
        _, candidate = run_runner(args.runner, args.candidate, source, [])
        m = loss_metrics(reference, candidate)
        m.update({"plate_sha256": fingerprint, "thin_pass": m["thin_retention"] >= 0.95,
                  "fragment_pass": m["components_new"] <= m["components_old"],
                  "purity_pass": m["top16_purity"] >= 0.99})
        report.append(m)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("runner", "candidate"):
        p.add_argument("--" + name, required=True, type=Path)
    for name in ("v1", "real-dir", "old-suite", "report"):
        p.add_argument("--" + name, type=Path)
    args = p.parse_args()
    if bool(args.real_dir) != bool(args.old_suite):
        p.error("--real-dir and --old-suite must be specified together")
    data = {"candidate_sha256": digest(args.candidate), "synthetic": synthetic(args),
            "v1_sha256": digest(args.v1) if args.v1 else None,
            "old_suite_sha256": digest(args.old_suite) if args.old_suite else None,
            "real": real(args) if args.real_dir else None}
    msg = json.dumps(data, indent=2)
    if args.report:
        args.report.write_text(msg + "\n", encoding="utf-8")
    print(msg)
    plates = data["real"]
    if plates is not None and (len(plates) != 10 or not all(
            row["thin_pass"] and row["fragment_pass"] and row["purity_pass"] for row in plates)):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
