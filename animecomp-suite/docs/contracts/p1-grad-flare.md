# P1-7 TargetGrad (Linear/Radial) & P1-8 FsFlare — Contract v1

対象: DaVinci Resolve Studio 21.x (Windows x64) / OpenFX 1.4 (`AnimeCompTargetGrad.ofx.bundle`, `AnimeCompFsFlare.ofx.bundle`) + Fusion DCTL (`fuse/AnimeComp_TargetGrad.fuse`).
正本: 本ファイル、`core/include/animecomp/grad_flare.h`、`tests/p1_grad_flare_gate.py`、`.pi/verify-manifest.json`。

## 1. P1-7 `TargetGrad` (`com.46slv.animecomp.targetgrad`)

- ラベル: `AC TargetGrad`、グループ: `AnimeComp`、コンテキスト: Filter + General
- 出力パス: `build/AnimeCompTargetGrad.ofx.bundle/Contents/Win64/AnimeCompTargetGrad.ofx` + `fuse/AnimeComp_TargetGrad.fuse`
- アルゴリズム:
  1. `opacity <= 0.0f` なら identity（サニタイズした `fg`）。
  2. 対象マスク: `a > 0` かつ (`target_all == true` または straight RGB が `target_color` と `max(|r-tr|,|g-tg|,|b-tb|) <= color_tolerance`) なら `m = a`、それ以外は 0。
  3. 正規化座標 `(u, v) = (x / max(1, w-1), y / max(1, h-1))` に対し:
     - `grad_mode == 0` (Linear): 始点 `S=(start_x, start_y)`、終点 `E=(end_x, end_y)`、`d = E - S`、`len2 = max(1e-6f, dx*dx + dy*dy)`、`t = clamp01(((u - S.x)*dx + (v - S.y)*dy) / len2)`。
     - `grad_mode == 1` (Radial): 中心 `S`、半径 `R = max(1e-4f, hypot(E.x - S.x, E.y - S.y))`、`t = clamp01(hypot(u - S.x, v - S.y) / R)`。
  4. `t = pow(t, max(0.05f, gamma))`、グラデーション色 `gc = lerp(start_color, end_color, t)`。
  5. `blend_over_premul(fg, gc.r, gc.g, gc.b, m, clamp01(opacity), blend_mode, /*preserve_base_alpha=*/true)` + `sanitize_premul_image`。
- パラメータ（13 個）:
  `gradMode` (Choice: Linear=0, Radial=1), `startX` (Double 0..1, default 0.0), `startY` (Double 0..1, default 0.0), `endX` (Double 0..1, default 1.0), `endY` (Double 0..1, default 1.0), `startColor` (RGB, default `(1,0.8,0.2)`), `endColor` (RGB, default `(0.1,0.2,0.8)`), `gamma` (Double 0.1..5.0, default 1.0), `targetAll` (Bool, default true), `targetColor` (RGB, default `(1,1,1)`), `colorTolerance` (Double 0..1, default 0.08), `opacity` (Double 0..1, default 1.0), `blendMode` (Choice: Normal=0, Screen=1, Add=2, Multiply=3)。

## 2. P1-8 `FsFlare` (`com.46slv.animecomp.fsflare`)

- ラベル: `AC FsFlare`、グループ: `AnimeComp`、コンテキスト: Filter + General
- 出力パス: `build/AnimeCompFsFlare.ofx.bundle/Contents/Win64/AnimeCompFsFlare.ofx`
- アルゴリズム（白黒マスク・輝度閾値からのアニメ透過光グロー）:
  1. `(radius <= 0.0f || intensity <= 0.0f) && !flare_only` なら identity（サニタイズした `fg`）。`flare_only` 時は全画素 0。
  2. 輝度マスク抽出: straight RGB の `luma = luma_rec709(r,g,b)` から `hl = clamp01((luma - th) / max(1e-4f, 1.0f - th)) * fg.a`。
  3. 多段ガウシアン拡散: `r = max(0.5f, radius * 0.5f)` に対し `glow = 0.5*B(r) + 0.3*B(2r) + 0.2*B(4r)`。
  4. `clip_to_alpha == true` なら `glow[i] *= fg.a`（FG 外側へ一切漏れない）。
  5. `fr = sanitize_nonneg(flare_r * intensity)`（G, B 同様）。
     - `flare_only == true`: premul `(fr * glow, fg_c * glow, fb * glow, clamp01(glow))`。
     - `flare_only == false`:
       - `clip_to_alpha == true`: `blend_over_premul(fg, fr, fg_c, fb, clamp01(glow), 1.0f, blend_mode, /*preserve_base_alpha=*/true)`。
       - `clip_to_alpha == false`: `out_a = clamp01(fg.a + glow * (1.0f - fg.a))`、premul RGB を `Screen`/`Add`/`Normal` で合成（`out_a == 0 => RGB == 0`）。
  6. `sanitize_premul_image`。
- パラメータ（7 個）:
  `radius` (Double 0..200, default 16.0), `intensity` (Double 0..5.0, default 1.0), `threshold` (Double 0..1.0, default 0.5), `flareColor` (RGB, default `(1.0, 0.95, 0.85)`), `blendMode` (Choice: Screen=0, Add=1, Normal=2), `clipToAlpha` (Bool, default false), `flareOnly` (Bool, default false)。
