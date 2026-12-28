# P1-11 Outline & CellEmboss — Contract v1

対象: DaVinci Resolve Studio 21.x (Windows x64) / OpenFX 1.4 (`AnimeCompOutline.ofx.bundle`, `AnimeCompCellEmboss.ofx.bundle`) + Fusion DCTL (`fuse/AnimeComp_Outline.fuse`).
参照元: `bryful/F-s-PluginsProjects`（MIT、`Outline` / `CellEmboss`）。
正本: 本ファイル、`core/include/animecomp/outline_emboss.h`、`tests/p1_outline_emboss_gate.py`、`.pi/verify-manifest.json`。

## 1. P1-11a `Outline` (`com.46slv.animecomp.outline`)

- ラベル: `AC Outline`、グループ: `AnimeComp`、コンテキスト: Filter + General
- 出力パス: `build/AnimeCompOutline.ofx.bundle/Contents/Win64/AnimeCompOutline.ofx` + `fuse/AnimeComp_Outline.fuse`（**必ず `CT_Tool` を使用、`CT_OptoTool` 禁止**）
- アルゴリズム:
  1. `thickness <= 0 || opacity <= 0` かつ `outline_only == false` なら identity（サニタイズした `fg`）。`outline_only == true` なら全画素 0。
  2. アルファ `a = clamp01(fg.a)` に対し、半径 `r = clamp(thickness, 1, 64)` の円形または分離 Max 膨張 `dilated_a` と Min 収縮 `eroded_a`（replicated border により全面不透明画像では `dilated_a == eroded_a == 1.0` で誤発火しない）を計算:
     - `position == 0` (Outer): `edge = clamp01(dilated_a - a)`
     - `position == 1` (Inner): `edge = clamp01(a - eroded_a)`
     - `position == 2` (Center): `edge = clamp01(dilated_a - eroded_a)`
  3. `softness > 0` なら `gaussian_blur_1ch(edge, edge, sigma = max(0.5f, softness * 0.5f))`（Inner のときは `* a` で外側漏れ防止）。
  4. `m = clamp01(edge * clamp01(opacity))`。
     - `outline_only == true`: premul `(outline_color * m, m)`。
     - `outline_only == false`:
       - Outer: 輪郭を `fg` の後ろ（Under）へ合成: `out_a = clamp01(a + m * (1 - a))`, `out_rgb = fg_premul + outline_color * m * (1 - a)`。
       - Inner / Center: 輪郭を `fg` の上（Over）へ合成: `out_a = clamp01(m + a * (1 - m))`, `out_rgb = outline_color * m + fg_premul * (1 - m)`。
  5. `sanitize_premul_image`。
- パラメータ（6 個）:
  `thickness` (Int 0..64, default 2), `position` (Choice: Outer=0, Inner=1, Center=2, default 0), `softness` (Double 0..32, default 0.0), `outlineColor` (RGB, default `(0,0,0)`), `opacity` (Double 0..1, default 1.0), `outlineOnly` (Bool, default false)。

## 2. P1-11b `CellEmboss` (`com.46slv.animecomp.cellemboss`)

- ラベル: `AC CellEmboss`、グループ: `AnimeComp`、コンテキスト: Filter + General
- 出力パス: `build/AnimeCompCellEmboss.ofx.bundle/Contents/Win64/AnimeCompCellEmboss.ofx`
- アルゴリズム（セル向け立体ハイライト／シャドウエッジ）:
  1. `distance <= 0.0f || strength <= 0.0f` なら identity（サニタイズした `fg`）。
  2. 光源方向 `rad = angle_deg * pi / 180.0`、`dx = cos(rad) * distance`、`dy = sin(rad) * distance`。
  3. Replicated border バイリニアサンプリングで `(x - dx, y - dy)` のアルファ `a_lit` と `(x + dx, y + dy)` のアルファ `a_shd` を取得（全面不透明画像では両方 1.0 なので誤発火しない）。
  4. `hi_mask = clamp01(a * (1.0f - a_lit))`（光源側ハイライトエッジ）、`sh_mask = clamp01(a * (1.0f - a_shd))`（反対側シャドウエッジ）。
  5. `softness > 0` なら両マスクに `gaussian_blur_1ch(..., sigma = softness)` を掛け `* a` で厳密マスク。
  6. `fg` へハイライト（`highlight_color`, `hi_mask * strength`, Screen/Add）とシャドウ（`shadow_color`, `sh_mask * strength`, Multiply/Normal）を `preserve_base_alpha = true` で合成し、`sanitize_premul_image`。
- パラメータ（6 個）:
  `angle` (Double -360..360, default 45.0), `distance` (Double 0..64, default 4.0), `softness` (Double 0..32, default 1.0), `strength` (Double 0..2.0, default 0.7), `highlightColor` (RGB, default `(1,1,1)`), `shadowColor` (RGB, default `(0.1,0.1,0.2)`)。
