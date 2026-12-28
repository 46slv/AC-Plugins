# P1-5 InkingLineBlur & P1-6 CellLineEraser — Contract v1

対象: DaVinci Resolve Studio 21.x (Windows x64) / OpenFX 1.4 (`AnimeCompInkingLineBlur.ofx.bundle` & `AnimeCompCellLineEraser.ofx.bundle`).
参照元: `bryful/F-s-PluginsProjects`（MIT、`InkingLineBlur` / `CellLineEraser`）。
正本: 本ファイル、`core/include/animecomp/line_tools.h`、`tests/p1_line_tools_gate.py`、`.pi/verify-manifest.json`。

## 1. P1-5 `InkingLineBlur` (`com.46slv.animecomp.inkinglineblur`)

- ラベル: `AC InkingLineBlur`、グループ: `AnimeComp`、コンテキスト: Filter + General
- 出力パス: `build/AnimeCompInkingLineBlur.ofx.bundle/Contents/Win64/AnimeCompInkingLineBlur.ofx`
- アルゴリズム:
  1. `blur_radius <= 0.0f && min_max == 0` かつ `blend_with_original == true` なら identity（サニタイズした `fg`）。
  2. 各画素（`a > 0`）の straight RGB と `inking_color` の最大チャンネル差 `max(|r-ir|, |g-ig|, |b-ib|) <= color_tolerance` を主線マスク `line_mask = a` として抽出（それ以外は 0）。
  3. `min_max > 0` なら 8 近傍膨張（`min_max` 回）、`min_max < 0` なら 8 近傍収縮（`-min_max` 回）を `line_mask` に適用。
  4. `blur_radius > 0` なら `gaussian_blur_1ch(line_mask, blurred, sigma = max(0.5f, blur_radius * 0.5f))`。
  5. `hyperbolic != 0` ならべき乗コントラスト（`>0`: `pow(v, 1/(1+h*0.25))`、`<0`: `pow(v, 1+(-h)*0.25)`）。
  6. 厳密な内側マスク: `m = clamp01(blurred) * fg.a`（`fg.a == 0` へ一切漏れない）。
  7. 線色 `lc = use_custom_color ? custom_color : inking_color`。
     - `blend_with_original == true`: `blend_over_premul(fg, lc.r, lc.g, lc.b, m, 1.0f, BlendMode::Normal, /*preserve_base_alpha=*/true)`。
     - `blend_with_original == false`: premul `(lc * m, m)`。
- パラメータ（8 個）:
  `inkingColor` (RGB, default `(0,0,0)`), `colorTolerance` (Double, 0..1, default `0.08`), `minMax` (Int, -10..10, default `0`), `blurRadius` (Double, 0..100, default `4.0`), `hyperbolic` (Double, -10..10, default `0.0`), `useCustomColor` (Bool, default `false`), `customColor` (RGB, default `(0.2,0.2,0.2)`), `blendWithOriginal` (Bool, default `true`)。

## 2. P1-6 `CellLineEraser` (`com.46slv.animecomp.celllineeraser`)

- ラベル: `AC CellLineEraser`、グループ: `AnimeComp`、コンテキスト: Filter + General
- 出力パス: `build/AnimeCompCellLineEraser.ofx.bundle/Contents/Win64/AnimeCompCellLineEraser.ofx`
- アルゴリズム（NF-Plugins `CellLineEraserSub.cpp` 準拠）:
  1. `a > 0` かつ straight RGB が `target_color` と `max(|r-tr|, |g-tg|, |b-tb|) <= color_tolerance` の画素を「除去対象マーカー」とする。
  2. `max_iterations` 回（1..64）まで反復し、各マーカー画素について 8 近傍の「非マーカーかつ `a > 0`（`make_white_transparent` 時は白除外）」画素のうち輝度 `0.30*r + 0.59*g + 0.11*b` が最小（最も暗い）隣接画素の straight 色で塗りつぶし、マーカー解除する。1 反復で変化画素 0 になったら早期終了。
  3. 塗り残ったマーカー画素は、`keep_unfilled == true` なら元画素維持、`false` なら `make_white_transparent ? (0,0,0,0) : (fill_color * a, a)`。
  4. Premultiplied 出力＋`sanitize_premul_image`（`alpha == 0 => RGB == 0`）。
- パラメータ（6 個）:
  `targetColor` (RGB, default `(1,0,0)`), `colorTolerance` (Double, 0..1, default `0.08`), `maxIterations` (Int, 1..64, default `16`), `keepUnfilled` (Bool, default `false`), `fillColor` (RGB, default `(1,1,1)`), `makeWhiteTransparent` (Bool, default `false`)。
