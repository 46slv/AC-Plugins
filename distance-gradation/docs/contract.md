# AC DistanceGradation OFX — Contract v1

対象: DaVinci Resolve Studio 21.2.1.7 (Windows x64) / OpenFX 1.4。
目的: OLM Digital「OLM Distance Gradation」(AE 用、Apache-2.0) 相当の
「アルファ境界からの距離に応じたグラデーション」を Resolve の OFX プラグインとして実装する。

正本: 本ファイル、`src/distance_gradation_core.h`、`tests/contract_tests.cpp`、`.pi/verify-manifest.json`。
これらは設計で固定した契約であり、実装者は変更しないこと。

## 1. 成果物

| ファイル | 内容 |
|---|---|
| `src/distance_gradation_core.h` | 固定 API（変更禁止） |
| `src/distance_gradation_core.cpp` | 純 C++17 コア実装（OFX/Windows 非依存） |
| `src/distance_gradation_ofx.cpp` | OFX 1.4 プラグイン実装 |
| `CMakeLists.txt` | ビルド設定（下記） |
| `README.md` | 既存を必要に応じ更新 |
| `build/ACDistanceGradation.ofx.bundle/Contents/Win64/ACDistanceGradation.ofx` | ビルド成果物 |
| `build/Release/contract_tests.exe` | 契約テスト実行ファイル |

変更禁止: `src/distance_gradation_core.h`, `tests/contract_tests.cpp`, `.pi/verify-manifest.json`, `docs/contract.md`。

## 2. コア仕様（厳密）

入力: `src_rgba` は premultiplied RGBA（0..1、width*height*4、R,G,B,A 順）。
`alpha` は width*height の 0..1。

### 2.1 マスク

`mask[i] = (alpha[i] > 1.5f / 255.0f) ? 1 : 0`（1 = inside / owned）。

### 2.2 パディング（Use Padding）

`use_padding == true` のとき、マスクの周囲に幅 `pad` の 0（outside）を追加してから
距離変換・ブラーを行い、最後に中央の width×height を切り出す。

`pad = max(inside_threshold, outside_threshold) + (blur_mode != BLUR_NONE ? blur_size : 0) + 1`
（0 未満にならないよう max(0, ...) でよい。上限は 4096 とする）。

`use_padding == false` のときは画像そのまま（境界は画像端）。

### 2.3 距離変換（Meijster 2-pass 厳密ユークリッド EDT）

`mask` が 1 の画素について、最も近い 0 画素までのユークリッド距離（画素単位、float）を求める。
0 画素の距離は 0。実装は Meijster 2-pass（列方向パス→行方向放物線エンベロープ）とし、
OpenCV `distanceTransform(DIST_L2, DIST_MASK_PRECISE)` と同等の厳密値を返すこと。
（近似・チャンファー距離・マンハッタン距離は不可。`tests/contract_tests.cpp` の
`euclidean_2d` が対角距離 sqrt(2) を検証する。）

### 2.4 モード別の距離場

- `IN_OUT_INSIDE`: `mask` をそのまま EDT。
- `IN_OUT_OUTSIDE`: `mask` を反転（1-mask）して EDT。
- `IN_OUT_BOTH`: inside と outside の両方を計算し、各々を正規化した後 `X = max(inside_X, outside_X)`。

### 2.5 閾値・正規化（各モードの距離場 d に対して）

- `interp_mode == INTERP_CONSTANT` のとき:
  `X = (d > threshold) ? 1.0f : 0.0f`（threshold はそのまま。0 の場合 d>0 で 1）。
- それ以外:
  - `T = max((float)threshold, 1.0f)`
  - `d' = min(d, T)`
  - `raw_max = max over pixels of d'`
  - `X = (raw_max > 0) ? d' / raw_max : 0`
  - （閾値で割るのではなく、実際の最大値 raw_max で割る。閾値が小さく全画素が
    clamp される場合は raw_max = T になる。）

### 2.6 ブラー

`blur_mode != BLUR_NONE && blur_size > 0` のとき有効（`blur_size == 0` なら無効）。

- `interp_mode == INTERP_CONSTANT` のときは、ブラー前に `X = (X >= 1.0f) ? 1.0f : 0.0f` で二値化する。
- `bs = max(1, (int)llround((double)blur_size))`、`ksize = 2*bs + 1`。
- `BLUR_NO_SCALE`: 正規化ボックスブラー（ksize×ksize、境界は複製/replicated）。
- `BLUR_SCALE`: ガウシアンブラー（ksize×ksize、分離可能、境界は複製/replicated）。
  `sigma = 0.3 * ((ksize - 1) * 0.5 - 1.0) + 0.8`、カーネルは正規化する。
  （ksize=3 のとき sigma=0.8、重みは [0.23899425, 0.52201150, 0.23899425]。）
- ブラーは距離場 X に対して行い、その後に invert / interpolation を適用する。
- `use_padding` のときはパディング済みの場でブラーしてから中央を切り出す。

### 2.7 Invert と Interpolation（compose 時）

1. `invert == false` なら `X = 1.0f - X`。`invert == true` なら X のまま。
2. Interpolation:
   - `INTERP_CONSTANT`: ブラー無効なら `X = (X > 0.0f) ? 1.0f : 0.0f`。ブラー有効なら X のまま。
   - `INTERP_LINEAR`: そのまま。
   - `INTERP_SPHERE`: `X = sqrt(max(0.0, 1.0 - (1.0 - X)^2))`（double で計算して float へ）。
   - `INTERP_POWER`: `X = pow(X, power)`（float）。

### 2.8 Compose（画素ごと）

`src_a, src_r, src_g, src_b` は premultiplied 入力から取り出す。
straight 色 `sr = (src_a > 0) ? clamp(src_r / src_a, 0, 1) : 0`（G, B 同様）。

`d_alpha`:
- `IN_OUT_INSIDE`: `src_a`
- `IN_OUT_OUTSIDE`: `clamp(1 - src_a, 0, 1)`
- `IN_OUT_BOTH`: `1.0f`

前景色 `fg`:
- `RENDER_RGB`: `grad_color`
- `RENDER_LAYER`: `sr, sg, sb`（straight 色）

出力（premultiplied RGBA）:
- `use_bg_color == true`:
  - `out_a = d_alpha`
  - `out_rgb = ((1 - X) * bg_color + X * fg) * out_a`
- `use_bg_color == false`:
  - `out_a = d_alpha * X`
  - `out_rgb = fg * out_a`

### 2.9 退化マスク（境界なし）

パディング後のマスクに 1 が 1 つも無い、または 0 が 1 つも無い場合（例: 全画素 outside、
または use_padding=false で全画素 inside）は退化とし、全画素を次のようにする:
- `use_bg_color == true`: `out_a = 1.0f`, `out_rgb = bg_color`
- `use_bg_color == false`: `out_a = 0.0f`, `out_rgb = (0,0,0)`

（use_padding=true のときは透明ボーダーがあるため、全画素 inside でも退化にならない。）

### 2.10 API

`src/distance_gradation_core.h` のとおり。
- `compute_distance_field(alpha, w, h, p, out_x)`: 2.1〜2.6 の結果 X（invert/interpolation 前）を返す。
- `render(src_rgba, dst_rgba, w, h, p)`: 2.1〜2.9 の最終 premultiplied RGBA を返す。

## 3. OFX プラグイン仕様

- プラグイン ID: `com.46slv.ac.distancegradation`
- ラベル: `AC DistanceGradation`
- グループ: `AC`
- コンテキスト: `kOfxImageEffectContextFilter` と `kOfxImageEffectContextGeneral`
- クリップ: 入力 `Source`（`kOfxImageEffectSimpleSourceClipName`）、出力 `Output`（`kOfxImageEffectOutputClipName`）。
  コンポーネントは `kOfxImageComponentRGBA`。
- ピクセル深度: Float / Short / Byte に対応（`kOfxBitDepthFloat`, `kOfxBitDepthShort`, `kOfxBitDepthByte`）。
  内部で float に変換してコアを呼び、同じ深度で書き戻す（入力: Byte は /255、Short は /32768、Float はそのまま。
  出力: 0..1 に clamp してから Byte は `round(v*255)`、Short は `round(v*32768)`、Float はそのまま）。
- `kOfxImageEffectPropSupportsTiles` = 0（距離変換は画像全体が必要）。
- `kOfxImageEffectPropSupportsMultiResolution` = 1。
- `kOfxImageEffectPropRenderThreadSafety` = `kOfxImageEffectRenderFullySafe`。
- `kOfxImageEffectPropTemporalClipAccess` = 0。
- `getRegionOfDefinition`: 入力と同じ。
- `isIdentity`: 0 を返す（常にレンダリング）。
- `render`: 入力画像の全領域（入力クリップの RoD / 画像境界）でコアを実行し、
  出力の要求領域（`kOfxImageEffectPropRegionOfInterest` 等）へコピーする。
  入力が premultiplied でないとホストが示す場合（`kOfxImageEffectPropPreMultiplication` が
  `kOfxImageUnPreMultiplied`）は、入力 RGB に alpha を掛けて premultiplied に直してから処理する。
  出力は常に premultiplied。

### 3.1 パラメータ（13 個、この順序・名前・型・既定値）

| # | name | type | label | default | range / options |
|---|---|---|---|---|---|
| 1 | `invert` | Boolean | Invert | false | |
| 2 | `inOut` | Choice | In/Out | Inside (0) | Inside, Outside, Both |
| 3 | `insideThreshold` | Integer | Inside Threshold | 128 | 0..1000 |
| 4 | `outsideThreshold` | Integer | Outside Threshold | 128 | 0..1000 |
| 5 | `renderMode` | Choice | Render Mode | RGB (0) | RGB, Layer |
| 6 | `useBgColor` | Boolean | Use Background Color | false | |
| 7 | `gradColor` | RGB | Gradation Color | (1, 0, 0) | |
| 8 | `bgColor` | RGB | BG Color | (0, 0, 0) | |
| 9 | `interpMode` | Choice | Interpolation Mode | Linear (1) | Constant, Linear, Sphere, Power |
| 10 | `power` | Double | Power | 1.0 | 0.01..5.0 |
| 11 | `blurMode` | Choice | Blur Mode | No Blur (0) | No Blur, Blur No Scale, Blur |
| 12 | `blurSize` | Integer | Blur Size | 0 | 0..4096 |
| 13 | `usePadding` | Boolean | Use Padding | false | |

Choice の値は上記の順（0 始まり）。`gradColor` / `bgColor` は OFX の RGB パラメータ
（`kOfxParamTypeRGB`）を使い、0..1 の float で受け取る。

## 4. ビルド

- CMake >= 3.20、C++17、Visual Studio 16 2019 x64 ジェネレータ。
- OFX SDK: `C:/ProgramData/Blackmagic Design/DaVinci Resolve/Support/Developer/OpenFX`
  （`OpenFX-1.4/include` と `Support/include`、`Support/Library/ofxs*.cpp` をコンパイル。
  `CMakeLists.txt` は標準的な OFX テンプレート構成）。
- ターゲット:
  - `ACDistanceGradation`（MODULE、`src/distance_gradation_ofx.cpp` + `src/distance_gradation_core.cpp` + OFX SDK の `ofxs*.cpp` をリンク、出力 `build/ACDistanceGradation.ofx.bundle/Contents/Win64/ACDistanceGradation.ofx`）
  - `contract_tests`（実行ファイル、`src/distance_gradation_core.cpp` と `tests/contract_tests.cpp` をリンク、
    出力 `build/Release/contract_tests.exe`）
  - `ofx_host_test`（実行ファイル、`tests/ofx_host_test.cpp` のみ。OFX SDK の include ディレクトリは必要だが
    `ofxs*.cpp` はリンクしない。出力 `build/Release/ofx_host_test.exe`）
- `contract_tests.exe` は全テスト成功時に `ALL CONTRACT TESTS PASSED (N/N)` を出力して exit 0、
  失敗時は詳細を出力して exit 1。
- `ofx_host_test.exe` は `build\ACDistanceGradation.ofx.bundle\Contents\Win64\ACDistanceGradation.ofx` を
  動的ロードして検証し、全テスト成功時に `ALL OFX HOST TESTS PASSED (N/N)` を出力して exit 0、失敗時は exit 1。

## 5. 検証と完了条件

`.pi/verify-manifest.json` の必須チェック（configure / build / contract-tests / bundle-exists / ofx-host-test）を
`verify_check` で実行し、全 pass の receipt を得ること。receipt は commit 後の同一 HEAD で取得する。
`verify_status` で `gate.canDone == true` を確認してから `worker_report` で `status: "done"` を報告する。
未実施・失敗がある場合は `status: "partial"` または `"blocked"` と `reason` を報告する。

## 6. 参考（アルゴリズムの出典・ライセンス）

- OLM Digital「OLM Distance Gradation」: https://www.olm.co.jp/post/distance-gradation （Apache-2.0）
- 非公式 Mac 移植（Apache-2.0、アルゴリズム参考）: https://github.com/onmokoworks/OLM-for-mac
- Meijster, Roerdink, Hesselink (2000) "A general algorithm for computing distance transforms in linear time".
- 本プラグインのコードは新規実装であり、Apache License 2.0 で配布する。
