# P2-13 ColorTools & P2-14 LineAlphaTools — Contract v1

対象: DaVinci Resolve Studio 21.x (Windows x64) / OpenFX 1.4 (`AnimeCompColorTools.ofx.bundle`, `AnimeCompLineAlphaTools.ofx.bundle`) + Fusion DCTL Fuses（10本・すべて `CT_Tool` 必須）。
正本: 本ファイル、`core/include/animecomp/p2_utils.h`、`tests/p2_utils_gate.py`、`.pi/verify-manifest.json`。

## 1. P2-13 `AnimeCompColorTools` (`com.46slv.animecomp.colortools`)

- 出力: `build/AnimeCompColorTools.ofx.bundle/Contents/Win64/AnimeCompColorTools.ofx`
- `toolMode` Choice:
  - `0` (`SelectColor`): straight RGB が `targetColor` と `tolerance` 以内の画素だけ残し（または `invert` 時は除外）、それ以外は `(0,0,0,0)`。
  - `1` (`ColorSwitch`): `targetColor` (`tolerance` 以内) の画素を `replaceColor` へ置換（alpha 保持）。
  - `2` (`EdgeLine`): `targetColor` と `secondaryColor`（または透明境界）が 4 近傍で隣接する境界画素を `replaceColor` で描画。
  - `3` (`MainLineRepaint`): 主線色 `targetColor` (`tolerance` 以内) を 3x3 近傍の非主線・最暗（または平均）セル色へ塗り直す（色トレス）。
  - `4` (`SelectiveColorBlur`): `targetColor` (`tolerance` 以内) の領域マスク内だけ `blurRadius` のガウシアンブラーを適用（領域外は不変）。
- パラメータ（7 個）:
  `toolMode` (Choice 0..4, default 0), `targetColor` (RGB, default `(0,0,0)`), `secondaryColor` (RGB, default `(1,1,1)`), `replaceColor` (RGB, default `(1,0,0)`), `tolerance` (Double 0..1, default 0.08), `blurRadius` (Double 0..64, default 4.0), `invert` (Bool, default false)。
- 個別 Fusion DCTL Fuse（5 本・すべて `CT_Tool`, `REGS_Category = "AnimeComp"`）:
  `fuse/AnimeComp_SelectColor.fuse`, `fuse/AnimeComp_ColorSwitch.fuse`, `fuse/AnimeComp_EdgeLine.fuse`, `fuse/AnimeComp_MainLineRepaint.fuse`, `fuse/AnimeComp_SelectiveColorBlur.fuse`。

## 2. P2-14 `AnimeCompLineAlphaTools` (`com.46slv.animecomp.linealphatools`)

※ AnimeMotion の A4 `LineMatte`（白背景線画のアルファ化一式）は本 P2-14（`LineExtraction` / `WhiteKeying`）へ統合。

- 出力: `build/AnimeCompLineAlphaTools.ofx.bundle/Contents/Win64/AnimeCompLineAlphaTools.ofx`
- `toolMode` Choice:
  - `0` (`LineExtraction`): 輝度 `luma <= threshold` の暗線画素を抽出し、アルファ = `clamp01((threshold - luma) / max(1e-4, threshold)) * a`、色は元色または `fillColor`（`useFillColor` 時）。
  - `1` (`WhiteKeying_LineMatte`): 白背景を透過化（`alpha_new = clamp01(1.0f - min(r,g,b))` を `threshold`/`gamma` で調整し、白フリンジをデコンタミネートして黒・色線のみ透過レイヤー化）。
  - `2` (`Thin`): 細線化（Zhang-Suen または 3x3 連結保持エロージョンを `iterations` 回適用し線を細くする）。
  - `3` (`AlphaFill`): `alpha < threshold` の透明領域を `fillColor`（不透明 alpha=1）で塗りつぶす（または `invert` で不透明領域を塗る）。
  - `4` (`PremultiplyColor`): Premultiplied / Straight 変換およびマットカラー（`fillColor`）除去。
- パラメータ（6 個）:
  `toolMode` (Choice 0..4, default 0), `threshold` (Double 0..1, default 0.5), `gamma` (Double 0.1..5.0, default 1.0), `iterations` (Int 1..16, default 1), `fillColor` (RGB, default `(0,0,0)`), `useFillColor` (Bool, default false)。
- 個別 Fusion DCTL Fuse（5 本・すべて `CT_Tool`, `REGS_Category = "AnimeComp"`）:
  `fuse/AnimeComp_LineExtraction.fuse`, `fuse/AnimeComp_WhiteKeying.fuse`, `fuse/AnimeComp_Thin.fuse`, `fuse/AnimeComp_AlphaFill.fuse`, `fuse/AnimeComp_PremultiplyColor.fuse`。
