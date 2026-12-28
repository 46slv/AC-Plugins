# P0-3: RimFill — Contract v1

対象: DaVinci Resolve Studio 21.x (Windows x64) / OpenFX 1.4 (`AnimeCompRimFill.ofx.bundle`) + Fusion DCTL (`fuse/AnimeComp_RimFill.fuse`).
正本: 本ファイル、`core/include/animecomp/rim_fill.h`、`tests/p0_rim_fill_gate.py`、`.pi/verify-manifest.json`。
実装者はこれら正本ファイルを変更しないこと。

## 1. アルゴリズム仕様（厳密）

入力: `fg`（Premultiplied RGBA、`width x height x 4`）。

1. **Identity Fast-Path**: `distance <= 0.0f || opacity <= 0.0f` かつ `rim_only == false` なら、サニタイズした `fg` をそのまま出力。`rim_only == true` で `distance <= 0.0f || opacity <= 0.0f` なら全画素 `(0,0,0,0)`。
2. **有効アルファ抽出**:
   - 各画素の `a = clamp01(fg.a)`。
   - `treat_white_as_transparent == true` のとき、straight RGB が `r >= 0.999f && g >= 0.999f && b >= 0.999f` なら検出用アルファ `eff_a = 0.0f`、それ以外は `eff_a = a`。
   - `treat_white_as_transparent == false` なら `eff_a = a`。
3. **方向シフトによる逆光エッジ抽出**:
   - `rad = angle_deg * pi / 180.0`、`dx = cos(rad) * distance`、`dy = sin(rad) * distance`。
   - 画素 `(x, y)` で `(x - dx, y - dy)` の `eff_a` を **replicated border（`clamp(x, 0, w-1)` / `clamp(y, 0, h-1)`）** でバイリニアサンプリングし `shifted_a` を得る。
   - （replicated border により、全面不透明画像 `alpha == 1.0` では全画素 `shifted_a == 1.0` となり誤発火しない。）
   - `raw_rim = clamp01(eff_a * (1.0f - shifted_a))`。
4. **ソフトネス**:
   - `softness > 0.0f` のとき `gaussian_blur_1ch(raw_rim, soft_rim, sigma = softness)` を適用し、`rim_mask = clamp01(soft_rim) * eff_a`（`fg.a == 0` への漏れを厳密に 0 にする）。
   - `softness <= 0.0f` のとき `rim_mask = raw_rim`。
5. **合成**:
   - `rim_only == true`: 出力 Premultiplied RGBA = `(rim_color * m, m)`（`m = clamp01(rim_mask * clamp01(opacity))`）。
   - `rim_only == false`: `blend_over_premul(fg, rim_color.r, rim_color.g, rim_color.b, rim_mask, clamp01(opacity), blend_mode, /*preserve_base_alpha=*/true)`。
   - 最後に `sanitize_premul_image` で NaN/Inf=0、`alpha in [0,1]`、`alpha==0 => RGB==0` を保証。

## 2. OpenFX 1.4 プラグイン仕様

- プラグイン ID: `com.46slv.animecomp.rimfill`
- ラベル: `AC RimFill`
- グループ: `AnimeComp`
- コンテキスト: Filter + General
- クリップ: `Source` (RGBA), `Output` (RGBA)
- 出力パス: `build/AnimeCompRimFill.ofx.bundle/Contents/Win64/AnimeCompRimFill.ofx`

### パラメータ（8 個）

| # | name | type | label | default | range / options |
|---|---|---|---|---|---|
| 1 | `angle` | Double | Angle (deg) | 45.0 | -360.0..360.0 |
| 2 | `distance` | Double | Distance (px) | 6.0 | 0.0..200.0 |
| 3 | `softness` | Double | Softness | 1.5 | 0.0..100.0 |
| 4 | `rimColor` | RGB | Rim Color | (1.0, 0.95, 0.85) | |
| 5 | `opacity` | Double | Opacity | 1.0 | 0.0..1.0 |
| 6 | `blendMode` | Choice | Blend Mode | Screen (0) | Screen, Add, Normal |
| 7 | `rimOnly` | Boolean | Rim Only | false | |
| 8 | `treatWhiteTransparent` | Boolean | Treat White as Transparent | false | |

## 3. Fusion DCTL Fuse 仕様

- ファイル: `fuse/AnimeComp_RimFill.fuse`
- カテゴリ: `AnimeComp`、同等パラメータ、DCTL カーネル内蔵。
