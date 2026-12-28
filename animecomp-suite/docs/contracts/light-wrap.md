# P0-2: Light Wrap — Contract v1

対象: DaVinci Resolve Studio 21.x (Windows x64) / OpenFX 1.4 (`AnimeCompLightWrap.ofx.bundle`) + Fusion DCTL (`fuse/AnimeComp_LightWrap.fuse`).
正本: 本ファイル、`core/include/animecomp/light_wrap.h`、`tests/p0_light_wrap_gate.py`、`.pi/verify-manifest.json`。
実装者はこれら正本ファイルを変更しないこと。

## 1. アルゴリズム仕様（厳密）

入力:
- `fg`: Premultiplied RGBA (`width x height x 4`)
- `bg`: Premultiplied RGBA (`width x height x 4`, 未接続または空の場合は全画素 0)

手順:
1. **Identity Fast-Path**: `wrap_width <= 0.0f || intensity <= 0.0f` かつ `wrap_only == false` なら、サニタイズした `fg` をそのまま出力する。`wrap_only == true` で `wrap_width <= 0.0f || intensity <= 0.0f` なら全画素 `(0,0,0,0)`。
2. **BG ハイライト抽出**:
   - `bg` の各画素を straight RGB へ変換（`a <= 1e-7` なら `0`）し、`luma = luma_rec709(r, g, b)` を計算。
   - `denom = max(1e-4f, 1.0f - clamp01(luma_threshold))`
   - `hl_w = clamp01((luma - clamp01(luma_threshold)) / denom)`
   - `bg_hl_rgb = bg_straight_rgb * hl_w`（premultiplied 影響を避けるため `bg.a` も掛ける: `bg_hl_rgb *= clamp01(bg.a)`）。
3. **BG 多段ガウシアン拡散**:
   - `bg_blur > 0.0f` のとき、`bg_hl_rgb`（R, G, B 各チャンネル）に対して 3 半径 `r = bg_blur`, `2*r`, `4*r` の分離ガウシアンブラー（`gaussian_blur_1ch`）を計算し、加重合成:
     `diffused = 0.5f * B(r) + 0.3f * B(2*r) + 0.2f * B(4*r)`。
   - `bg_blur <= 0.0f` のときは `diffused = bg_hl_rgb`。
4. **内側回り込みマスク生成**:
   - `inv_alpha[i] = 1.0f - clamp01(fg_alpha[i])`
   - `blurred_inv = gaussian_blur_1ch(inv_alpha, sigma = max(0.5f, wrap_width * 0.5f))`
   - `inner_mask[i] = clamp01(blurred_inv[i]) * clamp01(fg_alpha[i])`
   - （`fg_alpha == 0` の画素では厳密に `inner_mask == 0` となり、FG 外側へ一切漏れない。）
5. **合成**:
   - `wrap_rgb = diffused * tint_color * intensity`（非負・有限値にサニタイズ）
   - `wrap_only == true`: 出力 Premultiplied RGBA = `(wrap_rgb * inner_mask, inner_mask)`（`inner_mask <= 0` なら `(0,0,0,0)`）。
   - `wrap_only == false`: `blend_over_premul(fg_pixel, wrap_rgb.r, wrap_rgb.g, wrap_rgb.b, inner_mask, 1.0f, blend_mode, /*preserve_base_alpha=*/true)`。
   - 最後に `sanitize_premul_image` で NaN/Inf=0、`alpha in [0,1]`、`alpha==0 => RGB==0` を保証。

## 2. OpenFX 1.4 プラグイン仕様

- プラグイン ID: `com.46slv.animecomp.lightwrap`
- ラベル: `AC Light Wrap`
- グループ: `AnimeComp`
- コンテキスト: `kOfxImageEffectContextGeneral`（および `kOfxImageEffectContextFilter`）
- クリップ:
  - 入力 1: `Source` (`kOfxImageEffectSimpleSourceClipName`, RGBA, 必須)
  - 入力 2: `BG` (RGBA, optional = true)
  - 出力: `Output` (`kOfxImageEffectOutputClipName`, RGBA)
- ビット深度: Float / UShort / UByte 対応、`SupportsTiles = 0`、`SupportsMultiResolution = 1`。
- 出力パス: `build/AnimeCompLightWrap.ofx.bundle/Contents/Win64/AnimeCompLightWrap.ofx`

### パラメータ（7 個）

| # | name | type | label | default | range / options |
|---|---|---|---|---|---|
| 1 | `wrapWidth` | Double | Wrap Width (px) | 12.0 | 0.0..200.0 |
| 2 | `intensity` | Double | Intensity | 0.75 | 0.0..5.0 |
| 3 | `lumaThreshold` | Double | Luma Threshold | 0.2 | 0.0..1.0 |
| 4 | `bgBlur` | Double | BG Blur (px) | 6.0 | 0.0..100.0 |
| 5 | `tintColor` | RGB | Tint Color | (1, 1, 1) | |
| 6 | `blendMode` | Choice | Blend Mode | Screen (0) | Screen, Add, Normal |
| 7 | `wrapOnly` | Boolean | Wrap Only | false | |

## 3. Fusion DCTL Fuse 仕様

- ファイル: `fuse/AnimeComp_LightWrap.fuse`
- カテゴリ: `AnimeComp`
- 2入力 (`Input` = FG, `Background` = BG)、同等の 7 パラメータ、DCTL カーネル内蔵。
