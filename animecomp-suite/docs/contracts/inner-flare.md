# P0-4: InnerFlare & InnerFlareRot — Contract v1

対象: DaVinci Resolve Studio 21.x (Windows x64) / OpenFX 1.4 (`AnimeCompInnerFlare.ofx.bundle` & `AnimeCompInnerFlareRot.ofx.bundle`).
参照元: `bryful/F-s-PluginsProjects`（MIT、`InnerFlare` / `InnerFlareRot`）。
正本: 本ファイル、`core/include/animecomp/inner_flare.h`、`tests/p0_inner_flare_gate.py`、`.pi/verify-manifest.json`。
実装者はこれら正本ファイルを変更しないこと。

## 1. アルゴリズム仕様（厳密）

入力: `fg`（Premultiplied RGBA、`width x height x 4`）。

### 1.1 `render_inner_flare`（等方性内側フレア）
1. **Identity Fast-Path**: `radius <= 0.0f || intensity <= 0.0f` かつ `flare_only == false` なら、サニタイズした `fg` をそのまま出力。`flare_only == true` で `radius <= 0.0f || intensity <= 0.0f` なら全画素 `(0,0,0,0)`。
2. **外側シード抽出**:
   - `a = clamp01(fg.a)`、`th = clamp01(threshold)`、`denom = max(1e-4f, 1.0f - th)`。
   - `seed[i] = clamp01((1.0f - a - th) / denom)`（外側=1、内側=0）。
3. **内側へのブラー拡散**:
   - `gaussian_blur_1ch(seed, blurred, sigma = max(0.5f, radius * 0.5f))`。
4. **Hyperbolic カーブ**（`hyperbolic != 0.0f` のとき）:
   - `v = clamp01(blurred[i])`
   - `hyperbolic > 0`: `v = pow(v, 1.0f / (1.0f + hyperbolic * 0.25f))`
   - `hyperbolic < 0`: `v = pow(v, 1.0f + (-hyperbolic) * 0.25f)`
5. **厳密な内側マスク**:
   - `flare_mask[i] = clamp01(v) * a`（高輝度 `intensity > 1` でも `a == 0` 領域へ一切はみ出さない）。
6. **合成**:
   - `fr = sanitize_nonneg(flare_r * intensity)`（G, B 同様）。
   - `flare_only == true`: 出力 Premultiplied RGBA = `(fr * flare_mask, fg * flare_mask, fb * flare_mask, flare_mask)`。
   - `flare_only == false`: `blend_over_premul(fg, fr, fg_c, fb, flare_mask, 1.0f, blend_mode, /*preserve_base_alpha=*/true)`。
   - 最後に `sanitize_premul_image`。

### 1.2 `render_inner_flare_rot`（方向性内側フレア）
1. **Identity Fast-Path**: `(radius <= 0.0f && length <= 0.0f) || intensity <= 0.0f` かつ `flare_only == false` ならサニタイズした `fg` をそのまま出力。`flare_only == true` なら全画素 `(0,0,0,0)`。
2. **方向シフト外側シード抽出**:
   - `rad = angle_deg * pi / 180.0`、`dx = cos(rad) * length`、`dy = sin(rad) * length`。
   - `(x - dx, y - dy)` の `a` を **replicated border** でバイリニアサンプリングして `shifted_a` を取得（全面不透明画像で誤発火しない）。
   - `th = clamp01(threshold)`、`denom = max(1e-4f, 1.0f - th)`。
   - `seed[i] = clamp01((1.0f - shifted_a - th) / denom)`。
3. **ブラー拡散**:
   - `radius > 0.0f` のとき `gaussian_blur_1ch(seed, blurred, sigma = max(0.5f, radius * 0.5f))`、それ以外は `blurred = seed`。
4. **Hyperbolic カーブ** → **厳密な内側マスク** (`flare_mask = clamp01(v) * a`) → **合成**（1.1 と同一）。

## 2. OpenFX 1.4 プラグイン仕様

### 2.1 `AnimeCompInnerFlare`
- プラグイン ID: `com.46slv.animecomp.innerflare`
- ラベル: `AC InnerFlare`、グループ: `AnimeComp`、コンテキスト: Filter + General
- 出力パス: `build/AnimeCompInnerFlare.ofx.bundle/Contents/Win64/AnimeCompInnerFlare.ofx`
- パラメータ（7 個）:
  1. `radius` (Double, 0..300, default 16.0)
  2. `intensity` (Double, 0..5.0, default 1.0)
  3. `flareColor` (RGB, default `(1.0, 0.9, 0.7)`)
  4. `threshold` (Double, 0..0.99, default 0.0)
  5. `hyperbolic` (Double, -10.0..50.0, default 0.0)
  6. `blendMode` (Choice, default 0: `Screen`, `Add`, `Normal`)
  7. `flareOnly` (Boolean, default false)

### 2.2 `AnimeCompInnerFlareRot`
- プラグイン ID: `com.46slv.animecomp.innerflarerot`
- ラベル: `AC InnerFlareRot`、グループ: `AnimeComp`、コンテキスト: Filter + General
- 出力パス: `build/AnimeCompInnerFlareRot.ofx.bundle/Contents/Win64/AnimeCompInnerFlareRot.ofx`
- パラメータ（9 個）: 上記 7 個に加え
  8. `angle` (Double, -360..360, default 45.0)
  9. `length` (Double, 0..300, default 12.0)
