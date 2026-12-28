# P1-9 CelBlur (OLM Blur equiv) & P1-10 MaxBlur (MinMax) — Contract v1

対象: DaVinci Resolve Studio 21.x (Windows x64) / OpenFX 1.4 (`AnimeCompCelBlur.ofx.bundle`, `AnimeCompMaxBlur.ofx.bundle`).
正本: 本ファイル、`core/include/animecomp/blur_morph.h`、`tests/p1_blur_morph_gate.py`、`.pi/verify-manifest.json`。

## 1. P1-9 `CelBlur` (`com.46slv.animecomp.celblur`)

- ラベル: `AC CelBlur`、グループ: `AnimeComp`、コンテキスト: Filter + General
- 出力パス: `build/AnimeCompCelBlur.ofx.bundle/Contents/Win64/AnimeCompCelBlur.ofx`
- アルゴリズム（OLM Blur 相当：セルの透明境界・色境界を守るアニメ向けブラー）:
  1. `radius <= 0.0f` なら identity（サニタイズした `fg`）。
  2. `iterations` 回（1..4）反復:
     - `protect_alpha_boundary == true` かつ `edge_preserve <= 0.0f`:
       Premultiplied RGB と alpha を同じガウシアン（`sigma = max(0.5f, radius * 0.5f)`）でブラーし、各画素で `denom = blurred_a > 1e-6f ? blurred_a : 1.0f` で正規化して straight RGB = `blurred_rgb / denom` を得、元の `fg.a` を再乗算する（透明領域の黒がセル端へ滲まず、かつ `fg.a == 0` への色漏れも厳密に 0）。
     - `edge_preserve > 0.0f`:
       色境界保護バイラテラル重み `w_c = exp(-dist2 / (2 * sigma_c^2))`（`sigma_c = max(0.02f, (1.0f - clamp01(edge_preserve)) * 0.5f)`、`dist2` は straight RGB の二乗距離）× 空間ガウシアン × (`protect_alpha_boundary ? neighbor.a : 1.0f`) で加重平均し、元の `fg.a` を保持。
     - `protect_alpha_boundary == false` かつ `edge_preserve <= 0.0f`:
       通常の Premultiplied RGBA 分離ガウシアンブラー。
  3. `sanitize_premul_image`。
- パラメータ（4 個）:
  `radius` (Double 0..100, default 4.0), `protectAlphaBoundary` (Bool, default true), `edgePreserve` (Double 0..1, default 0.0), `iterations` (Int 1..4, default 1)。

## 2. P1-10 `MaxBlur` (`com.46slv.animecomp.maxblur`)

- ラベル: `AC MaxBlur`、グループ: `AnimeComp`、コンテキスト: Filter + General
- 出力パス: `build/AnimeCompMaxBlur.ofx.bundle/Contents/Win64/AnimeCompMaxBlur.ofx`
- アルゴリズム（NF-Plugins `MaxBlur` / `MinMax` 準拠）:
  1. `radius <= 0` かつ (`mode != 2` または `softness <= 0`) なら identity（サニタイズした `fg`）。
  2. 分離可能な 1D スライディングウィンドウ Max / Min（monotone deque で `O(W*H)`、replicated border）を横→縦に適用:
     - `mode == 0` (Max): 半径 `radius` の膨張（Max）
     - `mode == 1` (Min): 半径 `radius` の収縮（Min）
     - `mode == 2` (MaxBlur): 半径 `radius` の膨張（Max）の後に `softness > 0` のガウシアンブラー（`sigma = max(0.5f, softness * 0.5f)`）を適用
  3. `channels` 選択:
     - `0` (RGBA): 全 4 チャンネルに適用
     - `1` (RGB): RGB のみ適用し `fg.a` を保持（`fg.a == 0` なら RGB=0）
     - `2` (Alpha): Alpha のみ適用し、straight RGB に新 Alpha を再乗算
  4. `sanitize_premul_image`。
- パラメータ（4 個）:
  `mode` (Choice: Max=0, Min=1, MaxBlur=2, default 2), `radius` (Int 0..100, default 4), `softness` (Double 0..100, default 2.0), `channels` (Choice: RGBA=0, RGB=1, Alpha=2, default 0)。
