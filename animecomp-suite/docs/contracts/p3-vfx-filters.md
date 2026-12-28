# P3-18 VFX & P3-19 Utility Filters — Contract v1

対象: DaVinci Resolve Studio 21.x (Windows x64) / OpenFX 1.4 (`AnimeCompVFX.ofx.bundle`, `AnimeCompFilters.ofx.bundle`) + 3 Fusion DCTL Fuses（すべて `CT_Tool` 必須）。
正本: 本ファイル、`core/include/animecomp/p3_vfx_filters.h`、`tests/p3_vfx_filters_gate.py`、`.pi/verify-manifest.json`。

## 1. P3-18 `AnimeCompVFX` (`com.46slv.animecomp.vfx`)

- `vfxMode` Choice:
  - `0` (`Sputtering`): 決定論的 `seed` によるインク飛沫（スパッタリング）パーティクルを `centerX, centerY` 周囲（または全面）へ描画。
  - `1` (`Star`): 決定論的 `seed` による十字・多条キラメキ星エフェクト（`radius`, `density`, `intensity`）。
  - `2` (`Lightning`): 決定論的 `seed` による `(startX, startY)`〜`(endX, endY)` の分岐電撃アーク描画＋グロー。
  - `3` (`MuzzleFlash`): 決定論的 `seed` による `(centerX, centerY)` 中心の放射状マズルフラッシュ。
- パラメータ（9 個）: `vfxMode` (Choice 0..3), `centerX` (Double 0..1, default 0.5), `centerY` (Double 0..1, default 0.5), `radius` (Double 0.01..1.0, default 0.25), `density` (Double 0.1..5.0, default 1.0), `intensity` (Double 0..5.0, default 1.0), `fxColor` (RGB, default `(1,0.9,0.6)`), `seed` (Int 0..99999, default 1), `fxOnly` (Bool, default false)。
- 決定論性: 同一 `seed` で完全一致（max diff == 0）、異なる `seed` で異なる出力、NaN/Inf=0、`alpha in [0,1]`、`alpha == 0 => RGB == 0`。

## 2. P3-19 `AnimeCompFilters` (`com.46slv.animecomp.filters`)

- `filterMode` Choice（全 12 モード）:
  - `0` (`FloodFill`): `(seedX, seedY)` から `tolerance` 以内の連結領域を `fillColor` で塗りつぶし（反復 BFS/スタック）。
  - `1` (`Emboss`): 3x3 方向性エンボス。
  - `2` (`Gradient`): 2色線形グラデーション合成。
  - `3` (`Hyperbolic`): ハイパボリックコントラスト（`amount`）。
  - `4` (`LogicGray`): Rec.709 グレースケール変換（alpha 保持）。
  - `5` (`Mosaic`): `blockSize` px のモザイク（ブロック平均）。
  - `6` (`RandomMosaic`): 決定論的 `seed` によるランダム分割モザイク。
  - `7` (`Mult`): `fillColor * amount` の乗算（または premul/unpremul 調整）。
  - `8` (`Posterization`): `levels`（2..64）階調ポスタリゼーション（alpha 保持）。
  - `9` (`Threshold`): 輝度 `threshold` による二値化（alpha 保持）。
  - `10` (`ColorSampler`): `(seedX, seedY)` の色を取得し全面（または不透明領域）へ出力。
  - `11` (`ColorSpaceInvert`): straight RGB の反転 `1 - rgb`（alpha 保持）。
- パラメータ（9 個）: `filterMode` (Choice 0..11), `seedX` (Double 0..1, default 0.5), `seedY` (Double 0..1, default 0.5), `tolerance` (Double 0..1, default 0.1), `amount` (Double -10..10, default 1.0), `blockSize` (Int 1..128, default 8), `levels` (Int 2..64, default 6), `fillColor` (RGB, default `(1,0,0)`), `seed` (Int 0..99999, default 1)。
- 個別 Fusion DCTL Fuse（3 本・`CT_Tool` 必須）: `fuse/AnimeComp_Posterization.fuse`, `fuse/AnimeComp_Mosaic.fuse`, `fuse/AnimeComp_Threshold.fuse`。
