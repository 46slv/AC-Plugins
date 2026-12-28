# CelRestore OFX — `AC AntiAntiAlias`

> **Integration note:** this plugin's core/OFX is integrated into AnimeComp-Suite as plugin ID `com.46slv.animecomp.antiantialias` (label `AC AntiAntiAlias`, group `AnimeComp`); the separate plugin ID `com.46slv.celrestore.antiantialias` is retired from the suite and kept as the upstream reference. The standalone bundle remains installed until explicit retirement (preserved per the adoption conditions).

DaVinci Resolve 向けの OpenFX プラグイン（v1.1）。セル画スキャンや 3DCG レンダーに含まれる
アンチエイリアス（AA）を除去し、指定したパレット（＋任意の自動検出色）のみで構成される
ハードエッジ画像へ変換する。OLM Digital R&D の **OLM Anti Anti Alias**（OLM OpenTools,
Apache-2.0）と同等のパイプラインを、独自 C++17 実装として OFX 化し、セル画向けに強化したもの。

- プラグイン ID: `com.46slv.celrestore.antiantialias`（維持）
- 表示名: `AC AntiAntiAlias`、グループ: `CelRestore`、バージョン: 1.1

用途: AA をオフにしてカラーキー等で線画を抽出する。4K24fps（3840×2160 で ≤41.67 ms/frame）を目標に、
行バンド単位のマルチスレッドと最近傍パレットキャッシュで高速化している（実測値は検証ゲートで計測）。

## 構成

- `core/` — ホスト非依存コア（`celrestore::Render` / `ScanAutoColors`）
- `ofx/` — OpenFX 1.4 プラグイン
- `tests/` — コア単体テスト、独立ゲート、合成フィクスチャ（9枚）、オフライン OFX ホストランナー
- `docs/contract.md` — 仕様・契約（正本、§8 が v2）

## ビルド（Windows x64 / VS2019）

```powershell
cmake -S . -B build -G "Visual Studio 16 2019" -A x64
cmake --build build --config Release
```

成果物:
- `build/CelRestore.ofx.bundle/Contents/Win64/CelRestore.ofx`
- `build/Release/celrestore_contract_tests.exe`
- `build/Release/ofx_host_runner.exe`

## 検証

```powershell
build\Release\celrestore_contract_tests.exe
python tests\fixtures\generate_fixtures.py
python tests\harness\verify_suite.py
python tests\gate_check.py
```

## パラメータ（106 個）

- `numberOfColors` (Integer 0..100, 既定 0): パレットに使うユーザー色数
- `useAutoColors` (Boolean, 既定 **true**): 不透明かつ 3x3 近傍が（許容差内で）均一な画素の色を自動検出してパレット末尾へ追加。ゼロ設定でも自動色で動作する
- `alphaThreshold` (Double 0..1, 既定 0.5): 部分アルファのハードニング閾値。`a <= alphaThreshold` は透明に、`alphaThreshold < a < 1` は近傍パレット色へスナップ
- `hardenAlpha` (Boolean, 既定 true): false で部分アルファを維持（パス3をスキップ）
- `autoColorTolerance` (Double 0..0.1, 既定 0.0): 自動色スキャンの許容差。スキャン画の微細ノイズには 0.01〜0.03 を推奨
- `thinLineProtection` (Boolean, 既定 true): 輝度の局所極小/極大である細い線の画素を、距離 0.9 以内の極端なパレット色へスナップして線を保護
- `color1` .. `color100` (RGB, 既定 (0,0,0)): パレット色

対応ビット深度: Float / Short / Byte。premultiplied / unpremultiplied の両方に対応。

## ライセンス・帰属

Apache License 2.0。`LICENSE` と `NOTICE` を参照。
参照仕様: OLM Anti Anti Alias (OLM OpenTools, Apache-2.0) および
festivities/olm-opentools-mac (Apache-2.0)。本実装は独自実装であり、参照コードの丸写しではない。

## 未確認・制限

- 実写セル画スキャンでの検証は**未確認**（作業環境に入手可能なサンプルがなかったため、スキャン風ノイズを含む合成フィクスチャ `cel_scan_noise.png` で代替検証）。
- Resolve 実機でのロード・描画確認は別途実施（本作業はオフライン OFX ホストランナーで実測）。
- AE 版の Initialize / Add / Clear ボタンは OFX では省略し、`useAutoColors` と `numberOfColors` で代替。
- 16-bit は OFX/Resolve の 0..65535 正規化（AE 版の 32768 正規化とは異なる）。
