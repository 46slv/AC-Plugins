# P3-16 FinishFX, P3-17 ActionLines & A1-A3 AnimeMotion — Contract v1

対象: DaVinci Resolve Studio 21.x (Windows x64) / OpenFX 1.4 (`AnimeCompFinishFX.ofx.bundle`, `AnimeCompActionLines.ofx.bundle`, `AnimeCompAnimeMotion.ofx.bundle`) + 6 Fusion DCTL Fuses（すべて `CT_Tool` 必須）。
正本: 本ファイル、`core/include/animecomp/p3_finish_motion.h`、`tests/p3_finish_motion_gate.py`、`.pi/verify-manifest.json`。

## 1. P3-16 `AnimeCompFinishFX` (`com.46slv.animecomp.finishfx`)

- `fxMode` Choice:
  - `0` (`CameraShake`): 決定論的 `seed`＋`frame` による全面平行移動・微小回転（`amplitude` px, `angleDeg`）。
  - `1` (`RGBShifter`): R/G/B チャンネル別オフセット（`shiftX`, `shiftY` px、R=+shift, G=0, B=-shift）。
  - `2` (`Chroma`): 画面中心からの放射状色収差（`amplitude` px、R 外側・B 内側）。
  - `3` (`Grain`): 決定論的 `seed`＋`frame` によるフィルムグレイン（`amount` 0..1、alpha 保持・`alpha==0 => RGB==0`）。
  - `4` (`SimplexNoise`): 決定論的 2D value/simplex 風ノイズ（`scale`, `amount`, `seed`, `frame`、alpha 保持）。
- パラメータ（8 個）: `fxMode` (Choice 0..4), `amplitude` (Double 0..100, default 4.0), `shiftX` (Double -100..100, default 3.0), `shiftY` (Double -100..100, default 0.0), `amount` (Double 0..1, default 0.15), `scale` (Double 1..200, default 16.0), `seed` (Int 0..99999, default 1), `frame` (Int 0..99999, default 0)。
- 決定論性要件: 同一 `(seed, frame)` で **完全一致（max diff == 0）**、異なる `seed` で異なる出力。
- 個別 Fusion DCTL Fuse（3 本・`CT_Tool`）: `fuse/AnimeComp_CameraShake.fuse`, `fuse/AnimeComp_RGBShifter.fuse`, `fuse/AnimeComp_Grain.fuse`。

## 2. P3-17 `AnimeCompActionLines` (`com.46slv.animecomp.actionlines`)

- `lineMode` Choice: `0` (`BurstLines` 集中線), `1` (`RadialLines` 放射線), `2` (`SpeedLines` スピード線), `3` (`TouchLines` タッチ線)。
- 決定論的 `seed`＋`frame` に基づき、中心 `(centerX, centerY)` または角度 `angleDeg` で線を描画し、`lineColor`・`opacity`・`density`・`innerRadius` で `fg` 上へ合成（`linesOnly` 時は線のみ出力）。
- パラメータ（9 個）: `lineMode` (Choice 0..3), `centerX` (Double 0..1, default 0.5), `centerY` (Double 0..1, default 0.5), `angleDeg` (Double -360..360, default 0.0), `density` (Double 0.1..5.0, default 1.0), `innerRadius` (Double 0..1, default 0.25), `lineColor` (RGB, default `(1,1,1)`), `opacity` (Double 0..1, default 0.8), `seed` (Int 0..99999, default 1)。

## 3. A1-A3 `AnimeCompAnimeMotion` (`com.46slv.animecomp.animemotion`)

- `motionMode` Choice:
  - `0` (`LineBoil` / A1): 時間量子化 `q = floor(frame / max(1, holdFrames))` による決定論的値ノイズ変位（`amplitude` px, `frequency`）。`lineMaskProtect == true` のときは暗線画素（luma < `lineThreshold`）を中心に揺らしフラット塗りを保護。
  - `1` (`HeatHaze` / A2a): 縦伸長・上昇する異方性ノイズ変位（`amplitude` px, `frequency`, `speed`）。
  - `2` (`Shockwave` / A2b): 中心 `(centerX, centerY)` からの放射状リング衝撃波変位（`amplitude`, `ringRadius`, `ringWidth`）。
  - `3` (`Jitter` / A3): レイヤー単位のサブピクセル位置ガタ（時間量子化 `holdFrames`・決定論的 `seed`、`amplitude` px）。
- パラメータ（9 個）: `motionMode` (Choice 0..3), `amplitude` (Double 0..50, default 2.0), `frequency` (Double 0.5..100, default 12.0), `holdFrames` (Int 1..24, default 3), `frame` (Int 0..99999, default 0), `seed` (Int 0..99999, default 1), `lineMaskProtect` (Bool, default false), `centerX` (Double 0..1, default 0.5), `centerY` (Double 0..1, default 0.5)。
- 個別 Fusion DCTL Fuse（3 本・`CT_Tool`）: `fuse/AnimeComp_LineBoil.fuse`, `fuse/AnimeComp_HeatHaze.fuse`, `fuse/AnimeComp_Jitter.fuse`。
