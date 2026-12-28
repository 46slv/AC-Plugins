# CelRestore OFX — Slice 1 Contract

> Integrated into AnimeComp-Suite as `com.46slv.animecomp.antiantialias` (`AC AntiAntiAlias` / `AnimeComp`); this separate plugin ID is retired upstream reference (not deployed).

対象: DaVinci Resolve Studio 21.x (Windows x64) / OpenFX 1.4。
正本: 本ファイル、`core/include/celrestore/celrestore_core.h`、`tests/contract_tests.cpp`、`tests/gate_check.py`、`.pi/verify-manifest.json`、`LICENSE`、`NOTICE`。
これらは設計で固定した契約であり、実装者は変更しないこと。

## 0. 目的と背景

OLM Digital R&D の **OLM Anti Anti Alias**（OLM OpenTools、Apache License 2.0、AE 2022–2026 Windows、2026-11-12公開）と同等の「アンチエイリアス除去＋パレット化」を DaVinci Resolve 向け OFX として実装する。

- 入力: アンチエイリアス（AA）されたエッジを持つセル画スキャン、3DCG レンダー、またはアルファ付きセル画。
- 出力: ユーザー指定パレット（＋任意の自動検出色）のみで構成されるハードエッジ画像。中間色を除去することで、カラーキー等で線画を抽出しやすくする。
- 参照仕様: OLM Anti Anti Alias 1.1.6 の挙動（Apache-2.0 の非公式 macOS ポート `festivities/olm-opentools-mac` の逆解析仕様を参照）。本プロジェクトは契約書に基づく独自 C++17 実装であり、参照コードの丸写しはしない（§7）。

## 1. ディレクトリ構成

- `core/include/celrestore/celrestore_core.h` — ホスト非依存コア API（固定、変更禁止）
- `core/src/celrestore_core.cpp` — コア実装（実装者が実装）
- `ofx/celrestore_ofx.cpp` — OpenFX 1.4 プラグイン（実装者が実装）
- `CMakeLists.txt` — ビルド定義（実装者が実装）
- `tests/contract_tests.cpp` — コア単体テスト（固定、変更禁止）
- `tests/gate_check.py` — 独立検証ゲート（固定、変更禁止）
- `tests/fixtures/generate_fixtures.py` — 合成フィクスチャ生成（実装者が実装）
- `tests/harness/ofx_host_runner.cpp` — オフライン OFX ホストランナー（実装者が実装）
- `tests/harness/verify_suite.py` — フィクスチャ回帰テスト（実装者が実装）
- `.pi/verify-manifest.json` — 検証 manifest（固定、変更禁止）
- `README.md` — 説明（実装者が更新可）
- `LICENSE` / `NOTICE` — Apache-2.0 と帰属（固定、変更禁止）

## 2. コア仕様

### 2.1 API（`core/include/celrestore/celrestore_core.h`）

```cpp
namespace celrestore {
struct Color { float r = 0.0f, g = 0.0f, b = 0.0f, a = 1.0f; };
enum class BitDepth { U8 = 8, U16 = 16, F32 = 32 };
struct Params {
    std::vector<Color> colors;   // ユーザーパレット。a は 1.0 に強制される
    bool useAutoColors = false;  // 自動検出色をパレット末尾へ追加
    int maxAutoColors = 9999;    // 自動検出の上限
};
bool IsActive(const Params& params);
void ScanAutoColors(const float* data, int width, int height, int stride,
                    std::vector<Color>& out, int cap);
void Render(const float* src, int srcStride, float* dst, int dstStride,
            int width, int height, const Params& params, BitDepth depth);
}
```

- 画像は RGBA インターリーブの float、row-major、top-to-bottom。`stride` は float 単位（`>= width*4`）。
- コアは **straight（非乗算）RGBA** を扱う。`src` と `dst` は同一バッファでもよい（エイリアス時はソース値を保持すること）。
- `IsActive(params)`: `params.colors` の各色を `a=1.0` にしたパレットが空、または「1色だけでその RGB が厳密に (0,0,0)」なら `false`。それ以外は `true`（自動検出は考慮しない）。
- `Render` は `dst` に結果を書き出す。`width <= 0 || height <= 0` なら何もしない。`src == nullptr || dst == nullptr` なら何もしない。

### 2.2 量子化・一致判定・書き込み

`Clamp01(v) = (v >= 0) ? min(v, 1) : 0`（NaN は 0）。

量子化（round-half-up）:
- `q8(v) = clamp((int)floor(v * 255.0f + 0.5f), 0, 255)`
- `q16(v) = clamp((int)floor(v * 65535.0f + 0.5f), 0, 65535)`

`Same(a, b, depth)`（4チャネルすべて）:
- `U8`: `q8(a.c) == q8(b.c)`（c = r,g,b,a）
- `U16`: `q16(a.c) == q16(b.c)`
- `F32`: `fabs(a.c - b.c) <= 0.0001f`

`WriteColor(c, depth)`（4チャネル）:
- `U8`: `q8(c.c) / 255.0f`
- `U16`: `q16(c.c) / 65535.0f`
- `F32`: `c.c` をそのまま

注: OLM の AE 版は 16-bit を 32768 正規化・書き込み切り捨てだが、本 OFX は Resolve/OFX の 0..65535 正規化と round-half-up に統一する（契約上の意図的差分）。

### 2.3 パレット構築

1. `palette = params.colors`（各色の `a` を `1.0f` に強制）。
2. `params.useAutoColors` が true なら、`ScanAutoColors(src, width, height, srcStride, autoColors, params.maxAutoColors)` を空の `autoColors` に対して実行し、`palette` の末尾へ追加（ユーザー色との重複除去はしない。OLM と同じ）。
3. `palette.empty()`、または `palette.size() == 1 && palette[0].r == 0 && palette[0].g == 0 && palette[0].b == 0` なら **パススルー**: `dst = src`（4チャネルを float のままコピー）して終了。

`n = palette.size()`。`D[i + n*j] = palette[j] - palette[i]`（RGB）、`D2[i + n*j] = |D|^2` を事前計算してよい。

### 2.4 パス1（完全一致）

`A`、`B` を `W*H` の int 配列、初期値 `-1` とする。全画素 `(x,y)` について:
- `s = src` の画素（RGBA）。
- `s.a == 0.0f` なら `dst = s`（4チャネルコピー）で次へ（A/B は -1 のまま）。
- 最小の `i`（0..n-1）で `Same(s, palette[i], depth)` を満たすものを探す。
  - 見つかった: `out = palette[i]`（`a=1.0f`）を `WriteColor(out, depth)` で `dst` に書く。`A[pos] = i; B[pos] = i`。
  - 見つからない: `WriteColor({a=1, r=0, g=0, b=0}, depth)`（不透明黒のプレースホルダ）を `dst` に書く。A/B は -1 のまま。

### 2.5 パス2（リング探索＋ペアフィット）

ソース画素のコピー `inF[pos]` を用意する（`src` が `dst` とエイリアスしていてもソース値を保持）。全画素 `(x,y)` について:
- `sc = inF[pos]`。
- `sc.a == 0.0f` なら `dst = src`（4チャネルコピー）で次へ。
- `A[pos] >= 0` なら次へ（パス1の出力を維持）。
- `sc.a == 1.0f` なら:
  - `pick = -1`。`r = 1, 2` の順に `pick = RingPick(palette, A, inF, W, H, x, y, r, sc)` を呼び、`pick != -1` になったら打ち切る。
  - `pick != -1` なら `B[pos] = pick`、`out = palette[pick]`（`a=1.0f`）を `WriteColor` で `dst` に書く。
  - `pick == -1` なら `dst = src`（元の画素を復元）。
- それ以外（`0 < sc.a < 1`）: `dst = src`（元の画素を復元。パス3で処理）。

補助関数:
- `Dist(a, b) = sqrt((a.r-b.r)^2 + (a.g-b.g)^2 + (a.b-b.b)^2) + 0.0001f`
- `Nearest(palette, c)`: RGB 二乗距離 `(e.r-c.r)^2+(e.g-c.g)^2+(e.b-c.b)^2` が最小のパレット添字（最初の最小値、`best > s` の厳密比較）。パレットが空なら -1。
- `NearestIn(palette, c, cand)`: `cand` 内で同様に最小の添字（最初の最小値）。空なら -1。
- `PairCost(P, C1, C2, Dv, dd, d1, d2)`:
  ```
  d1 = Dist(P, C1); d2 = Dist(P, C2);
  tt = ((P.g - C1.g)*Dv.g + (P.r - C1.r)*Dv.r + (P.b - C1.b)*Dv.b) / dd;
  if (isnan(tt)) return NaN;
  if (tt < 1.0f) {
      if (tt > 0.0f) {
          A.r = Clamp01(P.r - Dv.r*tt); A.g = Clamp01(P.g - Dv.g*tt); A.b = Clamp01(P.b - Dv.b*tt);
          s = 1.0f - tt;
          B.r = Clamp01((P.r - s*A.r)/tt); B.g = Clamp01((P.g - s*A.g)/tt); B.b = Clamp01((P.b - s*A.b)/tt);
          sa = sqrt((A.r-C1.r)^2 + (A.g-C1.g)^2 + (A.b-C1.b)^2) + 0.0001f;
          sb = sqrt((B.r-C2.r)^2 + (B.g-C2.g)^2 + (B.b-C2.b)^2);
          return (sb + 0.0001f) + sa;
      }
      return d1;
  }
  return d2;
  ```
  ここで `Dv = C2 - C1`（RGB）、`dd = |Dv|^2`。`dd == 0` のとき `tt` は NaN になり、そのペアは採用されない。
- `BestPair(palette, P, cand, first, second)`（`cand.size() >= 2`）:
  ```
  best = 99999.9f; first = -1; second = -1;
  for k in 0..cand.size()-1:
    for m in k+1..cand.size()-1:
      i = cand[k]; j = cand[m];
      cost = PairCost(P, palette[i], palette[j], D[i+n*j], D2[i+n*j], d1, d2);
      if (best > cost) {
          best = cost;
          if (d2 <= d1) { first = j; second = i; } else { first = i; second = j; }
      }
  ```
- `SinglePair(palette, P, i, first, second)`: `j = 0..n-1, j != i` について `PairCost(P, palette[i], palette[j], D[i+n*j], D2[i+n*j], d1, d2)` を評価し、`BestPair` と同じ更新規則。
- `RingPick(palette, A, inF, W, H, x, y, r, P)`:
  ```
  flag = bool[n] (false)
  for dy = -r..r:
    for dx = -r..r:
      nx = x+dx; ny = y+dy; if out of bounds continue;
      npos = ny*W + nx;
      if (A[npos] >= 0) flag[A[npos]] = true;
      else {
          k = Nearest(palette, inF[npos]);
          if (k >= 0 && Dist(P, palette[k]) < 1.0f) flag[k] = true;
      }
  cand = [i for i in 0..n-1 if flag[i]]  // パレット添字順
  if (cand.empty()) return -1;
  if (cand.size() == 1) SinglePair(palette, P, cand[0], first, second);
  else BestPair(palette, P, cand, first, second);
  return first;
  ```

### 2.6 パス3（部分アルファ）

全画素 `(x,y)` について:
- `sc = inF[pos]`。`sc.a == 1.0f` なら次へ。`B[pos] >= 0` なら次へ。
- `sc.a <= 0.5f` なら `WriteColor({r=1, g=1, b=1, a=0}, depth)` を `dst` に書く（straight 空間では透明白。RGBA 順で U8 なら (255,255,255,0)、F32 なら (1,1,1,0)）。**`sc.a == 0.0f` の画素もここでこの値になる**（OLM と同じ挙動）。
- `0.5f < sc.a < 1.0f` なら:
  - `flag = bool[n] (false)`、`found = false`。
  - `r = 1..4` の順に、`found` になるまで半径 `r` の正方形（`dy,dx in -r..r`、画像内のみ）を走査し、`B[npos] >= 0` の画素があれば `flag[B[npos]] = true; found = true`。`found` になった半径の正方形は最後まで走査する。
  - `!found` なら `dst = src`（元の画素を復元）。
  - `cand = [i for i in 0..n-1 if flag[i]]`、`idx = NearestIn(palette, sc, cand)`。`idx < 0` なら `dst = src`、そうでなければ `out = palette[idx]`（`a=1.0f`）を `WriteColor` で `dst` に書く。

### 2.7 自動色検出（`ScanAutoColors`）

`out` へ追記する（呼び出し側は空の vector を渡す）。`out.size() >= cap` になったら終了。
- 走査順: `y = 0..H-1`、`x = 0..W-1`（top-to-bottom, left-to-right）。
- 画素 `c` を読む。`c.a != 1.0f` ならスキップ。
- `uniform = (x > 0 && y > 0 && x < W-1 && y < H-1)`。`uniform` なら 8近傍すべてについて `n.r == c.r && n.g == c.g && n.b == c.b && n.a == c.a`（float の厳密一致）を確認し、1つでも異なれば `uniform = false`。
- `uniform` でないならスキップ。
- `out` 内の既存色 `e` に `NearlyEqual(c, e)`（`|c.r-e.r| <= 0.0002f && |c.g-e.g| <= 0.0002f && |c.b-e.b| <= 0.0002f && |c.a-e.a| <= 0.0002f`）がなければ `out.push_back(c)`（`a=1.0f`）。
- `cap <= 0` なら何もしない。

### 2.8 エッジケース（テスト対象）

- 空パレット／単一黒パレット → パススルー（`dst == src` ビット一致）。
- 単一の非黒パレット → アクティブ。ただし `SinglePair` に相手がいないため、リング探索の `first` は常に -1（完全一致画素と部分アルファ処理のみ効く）。
- 重複パレット色: `dd == 0` のペアは NaN で不採用。完全一致は最初の添字が勝つ。
- パレット色の `a` は 1.0 に強制（入力の `a` と比較される）。
- `0 < a < 1` の画素はパス1で完全一致しない限りパス3で処理される。
- `a == 0` の画素は straight 空間で `(1,1,1,0)` になる（§2.6）。
- `src` と `dst` のエイリアス、および `stride > width*4` のパディング。

## 3. OFX プラグイン仕様

- プラグイン ID: `com.46slv.celrestore.antiantialias`
- ラベル: `Cel Restore Anti Anti Alias`
- グループ: `CelRestore`
- 説明: `Removes anti-aliasing and posterizes to a palette (OLM Anti Anti Alias compatible pipeline).`
- バージョン: 1.0
- コンテキスト: Filter + General（`kOfxImageEffectContextFilter`）
- 入力クリップ: `Source`（`kOfxImageEffectSimpleSourceClipName`）、出力クリップ: `Output`
- コンポーネント: RGBA のみ。対応ビット深度: Float / Short / Byte。
- プロパティ: `SupportsTiles = 0`、`SupportsMultiResolution = 0`、`SupportsMultipleClipDepths = 0`、`SupportsMultipleClipPARs = 0`、`SupportsOpenCL = 0`、`SupportsCUDA = 0`、`RenderThreadSafety = eRenderInstanceSafe`。
- パラメータ（合計 102 個）:
  - `numberOfColors`: Integer、範囲 0..100、既定 0、ラベル `Number of Colors`。パレットに使うユーザー色数（0..100 にクランプ）。
  - `useAutoColors`: Boolean、既定 false、ラベル `Use Automatic Colors`。true なら自動検出色をパレット末尾へ追加。
  - `color1` .. `color100`: RGB（3 doubles）、既定 `(0,0,0)`、ラベル `Color 1` .. `Color 100`。各色のアルファはコアで 1.0 として扱う。
  - AE 版の Initialize / Add / Clear ボタンは OFX では UI 都合のため省略し、`useAutoColors` と `numberOfColors` で同等の操作を提供する（契約上の意図的差分）。
- レンダリング:
  1. `Source` と `Output` の画像を取得。ソースの `bounds` 全体を処理する（`SupportsTiles=0` のためホストはフルフレームを要求する）。`renderWindow` と `dst` bounds の交差部分だけを書き出す。
  2. ソース画素を straight RGBA float に変換する:
     - `kOfxImagePreMultiplied` の場合: `a > 0` なら `rgb /= a`、`a == 0` なら `rgb = 0`。
     - `kOfxImageUnPreMultiplied` または `kOfxImageOpaque` の場合: そのまま。
     - ビット深度変換: Byte は `/255.0f`、Short は `/65535.0f`、Float はそのまま。NaN/Inf は 0 として扱ってよい。
  3. `Params` を構築: `numberOfColors` を 0..100 にクランプし、`color1..colorN` の RGB を取得（`a=1.0f`）。`useAutoColors` を設定。
  4. コアの `Render` を、ソースのビット深度に対応する `BitDepth`（Byte→U8、Short→U16、Float→F32）で呼ぶ。
  5. 出力を書き出す:
     - 出力画像の premultiplication が `kOfxImagePreMultiplied` なら `rgb *= a`（`a == 0` なら `rgb = 0`）。それ以外は straight のまま。
     - ビット深度へ変換: Byte は `lround(clamp(v,0,1)*255)`、Short は `lround(clamp(v,0,1)*65535)`、Float はそのまま。
  6. ソース画像は変更しない。出力の `nanInfCount` は 0 であること（NaN/Inf を書かない）。
- 注: straight 出力（unpremultiplied）では `a == 0` の画素は `(1,1,1,0)` になる（§2.6）。premultiplied 出力では `(0,0,0,0)` になる。Resolve の通常の premultiplied 経路ではフリンジは出ない。

## 4. ビルド仕様

- CMake >= 3.20、C++17、`Visual Studio 16 2019`（`-A x64`）。
- Resolve 同梱 OpenFX SDK: `C:/ProgramData/Blackmagic Design/DaVinci Resolve/Support/Developer/OpenFX`
  （`OpenFX-1.4/include`、`Support/include`、`Support/Library/ofxs*.cpp`）。
- 必須ターゲット:
  1. `celrestore_core`（STATIC、`core/src/celrestore_core.cpp`、include `core/include`）
  2. `CelRestore`（MODULE、`ofx/celrestore_ofx.cpp` + OFX Support の次の8ファイルのみ:
     `ofxsCore.cpp`, `ofxsImageEffect.cpp`, `ofxsInteract.cpp`, `ofxsLog.cpp`, `ofxsMultiThread.cpp`, `ofxsParams.cpp`, `ofxsProperty.cpp`, `ofxsPropertyValidation.cpp`。
     `file(GLOB)` は使わない（`ofxsHWNDInteract.cpp` が Windows で壊れるため）。
     出力: `build/CelRestore.ofx.bundle/Contents/Win64/CelRestore.ofx`）
  3. `celrestore_contract_tests`（EXE、`tests/contract_tests.cpp`、`celrestore_core` をリンク。
     出力: `build/Release/celrestore_contract_tests.exe`）
  4. `ofx_host_runner`（EXE、`tests/harness/ofx_host_runner.cpp`。OFX SDK ヘッダのみ使用し `ofxs*.cpp` はリンクしない。
     出力: `build/Release/ofx_host_runner.exe`）
- コンパイル定義: `NOMINMAX`, `WIN32_LEAN_AND_MEAN`。
- 外部ライブラリ（OpenCV 等）は追加しない。標準 C++17 のみ（ホストランナーは Windows API + OFX ヘッダ）。

## 5. テストハーネス仕様

### 5.1 `.rgba32f` バイナリ形式

- Little-endian header: `uint32_t magic = 0x32334752`（`"RG32"`）、`uint32_t width`、`uint32_t height`。
- Payload: `width * height * 4` 個の IEEE-754 `float`（R, G, B, A 順、row-major top-to-bottom）。

### 5.2 `ofx_host_runner.exe`

CLI:
- `--plugin <path-to-.ofx>`（必須）
- `--input <path.rgba32f>`（必須）
- `--output <path.rgba32f>`（必須）
- `--param <name>=<value>`（複数回指定可）:
  - Boolean: `0|1|true|false`
  - Integer: 整数
  - Double: 浮動小数
  - RGB: `r,g,b`（各 0..1 の浮動小数。3 doubles を設定）
- `--bit-depth <float|byte|short>`（既定 `float`）: 入力の `.rgba32f` の float を当該深度へ量子化してプラグインに渡し、出力を float に戻して `.rgba32f` に書く。
  - Byte: `lround(clamp(v,0,1)*255)` → プラグインへは byte バッファ、出力 byte を `/255.0f`。
  - Short: `lround(clamp(v,0,1)*65535)` → short バッファ、出力 short を `/65535.0f`。
  - Float: そのまま。
- `--premul <premul|unpremul>`（既定 `premul`）: ソース／出力クリップと画像の `kOfxImageEffectPropPreMultiplication` を設定する。
- `--bench-1080p`（任意）: 1920x1080 Float32 の 1 フレーム描画時間 `bench1080pMs` を計測して JSON に含める。
- ホストプロパティ `kOfxParamHostPropMaxParameters` は 256 以上に設定する（102 パラメータを扱うため）。
- 標準出力: JSON 1 行。必須キー: `ok`, `pluginId`, `label`, `group`, `paramCount`, `width`, `height`, `elapsedMs`, `bench1080pMs`, `nanInfCount`, `alphaOutOfRangeCount`, `fringeViolationCount`。成功時 exit 0、失敗時 exit 1。
- 参考実装（読むだけ）: `animecomp-suite/tests/harness/ofx_host_runner.cpp`。ただし RGB パラメータ、102 パラメータ、`--premul`、`--bench-1080p` を本契約に合わせること。

### 5.3 `tests/fixtures/generate_fixtures.py`

- Python 3 + PIL + numpy。`tests/fixtures/png/` に次の 6 個の決定論的 256x256 RGBA PNG を生成し、`FIXTURES GENERATED` を出力して exit 0。
  1. `cel_aa_circle.png` — 不透明。白背景に黒線の円（AA グレーあり）＋赤塗り（AA エッジあり）。
  2. `cel_aa_lineart_transparent.png` — 透明背景に黒線画（アルファの AA グラデーションあり、RGB は黒）。
  3. `cel_aa_3d_render.png` — 不透明。3DCG 風のフラット色（例: 白・オレンジ・青）＋AA エッジ。
  4. `cel_noaa_flat.png` — 不透明。AA なしのハードエッジなフラット色（例: 黒・白・赤の3色のみ）。
  5. `cel_aa_alpha_edge.png` — RGBA。不透明の内部＋半透明の AA エッジ（アルファ 0..1）。
  6. `cel_aa_palette_ramp.png` — 不透明。3色（例: 黒・赤・白）間の AA グラデーション。
- フィクスチャは合成サンプルであり、実写セル画スキャンではない（README に明記）。

### 5.4 `tests/harness/verify_suite.py`

- `tests/fixtures/png/` の 6 フィクスチャを `.rgba32f` に変換し、`ofx_host_runner.exe` で `CelRestore.ofx` を実行して検証する。
- 検証観点（最低限）:
  - `cel_aa_circle.png`: パレット {黒, 白, 赤}（`numberOfColors=3`）で出力に中間色が残らない（全画素がパレット色のいずれか、または透明）。AA エッジがパレット色へスナップされる。
  - `cel_aa_lineart_transparent.png`: `--premul unpremul`、パレット {黒, 白} で、不透明黒線が黒、部分アルファが 0/1 に整理される。
  - `cel_aa_3d_render.png`: `useAutoColors=1` で自動検出された色のみの出力になる。
  - `cel_noaa_flat.png`: パレット {黒, 白, 赤} で入力と一致（ハードエッジは変化しない）。
  - `cel_aa_alpha_edge.png`: `--premul premul` で NaN/Inf なし、アルファが [0,1]、透明画素の RGB が 0。
  - `cel_aa_palette_ramp.png`: パレット {黒, 赤, 白} で中間色が消える。
- すべて成功したら `CELRESTORE VERIFY PASSED` を出力して exit 0。失敗時は詳細を出力して exit 1。

## 6. 完了条件・検証 manifest

`.pi/verify-manifest.json`（`manifestId: celrestore-slice1-v1`）の必須チェックを、コミット後の同一 HEAD で `verify_check` によりすべて pass させ、`verify_status` で `gate.canDone == true` を確認し、`worker_report` を `status: "done"` で成功させること。

必須チェック:
1. `configure` — `cmake -S . -B build -G "Visual Studio 16 2019" -A x64`
2. `build` — `cmake --build build --config Release`
3. `contract-tests` — `build\Release\celrestore_contract_tests.exe`（`ALL CELRESTORE CONTRACT TESTS PASSED`）
4. `generate-fixtures` — `python tests/fixtures/generate_fixtures.py`（`FIXTURES GENERATED`）
5. `ofx-host-test` — `python tests/harness/verify_suite.py`（`CELRESTORE VERIFY PASSED`）
6. `independent-gate` — `python tests/gate_check.py`（`ALL CELRESTORE INDEPENDENT GATE CHECKS PASSED`）
7. `bundle-exists` — `build/CelRestore.ofx.bundle/Contents/Win64/CelRestore.ofx`、`build/Release/ofx_host_runner.exe`、`build/Release/celrestore_contract_tests.exe` の存在（`CELRESTORE ARTIFACTS OK`）

未実施・失敗がある場合は `partial` / `blocked` と明記し、`done` と偽らないこと。

## 7. ライセンス・帰属

- 本プロジェクト: Apache License 2.0（`LICENSE`）。
- 参照・帰属（`NOTICE`）:
  - OLM Digital R&D, "OLM Anti Anti Alias" (OLM OpenTools), Apache License 2.0, https://www.olm.co.jp/post/olm-anti-anti-alias
  - festivities/olm-opentools-mac (Apache License 2.0), https://github.com/festivities/olm-opentools-mac — アルゴリズム仕様の参照。
- 本実装は上記資料を参照した独自実装であり、参照コードの丸写しではない。テスト用フィクスチャはすべて合成画像であり、第三者の著作物を含まない。

## 8. 強化仕様（v2）

本節は §2〜§6 を拡張・上書きする。既存の契約・テスト・ゲートを土台に、セル画向けの品質・性能・UIを強化する。設計判断は設計担当に委任済み。要件: 名前は `AC` プレフィックス（`AC AntiAntiAlias`）、4K24fps 目標（<= 41.67 ms/frame、該当箇所で実測）、設計全体の判断は設計担当が行う。

### 8.1 名前・バージョン・プラグインID

- プラグインのラベル（表示名）を **`AC AntiAntiAlias`** に変更する（2〜3文字プレフィックス規約）。
- プラグインIDは上流参照リポジトリの `com.46slv.celrestore.antiantialias` を維持する（suite 統合時の `com.46slv.animecomp.antiantialias` への移植は別スライス。本節では上流の CelRestore を強化し、Resolve実機で `AC AntiAntiAlias` としてロード・描画確認する）。
- グループは `CelRestore` のまま。プラグインバージョンは 1.1（`OFX::PluginFactoryHelper<...>(kPluginId, 1, 1)`）。
- 説明文（description）は「AA除去＋パレット化（OLM Anti Anti Alias 互換パイプライン）」を維持し、必要ならセル画向け強化の文言を追加してよい。

### 8.2 コア API の追加（`core/include/celrestore/celrestore_core.h` はプロジェクト所有・変更禁止）

`Params` に以下のフィールドを追加（既定値は下記のとおり。既存の契約テストが壊れないよう、コアの既定値は後方互換を保つ）:

- `float alphaThreshold = 0.5f;`（0..1 にクランプ）
- `bool hardenAlpha = true;`
- `float autoColorTolerance = 0.0f;`（0..0.1 にクランプ）
- `bool thinLineProtection = false;`
- `int threads = 0;`（0 = 自動 = `std::thread::hardware_concurrency()`、1 = 単一スレッド）

`ScanAutoColors` のシグネチャに `float tolerance = 0.0f` を追加する（既定引数により既存呼び出しは互換）:

```cpp
void ScanAutoColors(const float* data, int width, int height, int stride,
                    std::vector<Color>& out, int cap, float tolerance = 0.0f);
```

### 8.3 パス3（部分アルファ）の拡張

- `hardenAlpha == false` のとき、**パス3を実行しない**。パス1・パス2の結果のうち、部分アルファ画素（0 < a < 1）と `a == 0` 画素はソース画素のまま（パス1の `a == 0` コピー、パス2の部分アルファ復元のとおり）残る。
- `hardenAlpha == true` のとき、閾値は固定 0.5 ではなく `alphaThreshold`（0..1 にクランプ）を使う:
  - `a <= alphaThreshold` → 透明白 `(r=1,g=1,b=1,a=0)` を書く（`a == 0` も含む）。
  - `alphaThreshold < a < 1` → 従来どおり半径 1..4 で `B >= 0` を探し、`NearestIn(palette, sc, cand)` でパレット色（a=1）を書く。`!found` または `idx < 0` ならソース画素を復元。
- `alphaThreshold` が NaN の場合は 0.5 として扱う。範囲外は [0,1] にクランプ。
- 既存の契約テスト（T8/T14 等）は `hardenAlpha=true`, `alphaThreshold=0.5` の既定値で従来どおり通ること。

### 8.4 パス2（細い線の保護）

`thinLineProtection == true` のとき、パス2の「パス1で不一致だった不透明画素 P（`a == 1`）」に対して、リング探索の前に以下を判定する:

- 輝度 `L(c) = 0.299*r + 0.587*g + 0.114*b` を使う。
- 水平（左右）または垂直（上下）の両隣が画像内にあり、**その両隣のRGBが互いに等しく**（`r,g,b` が一致）、`L(P)` がその共通の輝度より厳密に小さいなら `localMin`、厳密に大きいなら `localMax`（どちらか一方の軸で成立すればよい。両軸が画像外なら不成立）。両隣が異なる色の段差（AAランプの途中など）は細線とみなさない（Short深度ゲートの段差テストと両立させるための設計担当承認済みの精密化）。
- `localMin` のとき、パレット内で `L(palette[k]) < L(P)` を満たす色のうち輝度が最小の色 `k` を探す。`localMax` のときは `L(palette[k]) > L(P)` を満たす色のうち輝度が最大の色 `k` を探す。
- 見つかった `k` について `Dist(P, palette[k]) < 0.9f`（`Dist` は §2.5 の定義、RGBユークリッド距離 + 0.0001）なら、`pick = k` としてリング探索の結果を上書きする。見つからない、または距離が 0.9 以上なら、通常どおり `RingPick` の結果を使う。
- この判定はパス2の不透明不一致画素のみに適用し、パス1の完全一致画素やパス3には影響しない。
- テスト用の例: 白背景 `(1,1,1,1)` に 1px の灰色 `(0.5,0.5,0.5,1)` の縦線、パレット `{黒, 白}`。`thinLineProtection=true` のとき線の画素は `localMin`、黒が最小輝度色、`Dist(灰, 黒) = sqrt(3*0.25) = 0.866 < 0.9` なので黒になる。`thinLineProtection=false` ではこの上書きは行われない。

### 8.5 自動色スキャンの許容差

- `ScanAutoColors(..., tolerance)` は、各近傍画素について全4チャネル（r,g,b,a）の差が `tolerance` 以下なら「均一」とみなす。`tolerance <= 0` のときは従来どおり厳密一致（`==`）。
- 重複排除の閾値は `max(0.0002f, tolerance)` を各チャネルに使う。
- 保存する色は中心画素の色（`a=1` に強制）。
- `Render` は `params.autoColorTolerance` を 0..0.1 にクランプして `ScanAutoColors` に渡す。
- 既存の契約テスト（T9 等）は `autoColorTolerance=0.0` の既定値で従来どおり通ること。

### 8.6 マルチスレッド

- `Render` は `params.threads` に従ってパス1・パス2・パス3を並列化してよい。`threads <= 0` は `std::thread::hardware_concurrency()`（0 の場合は 1）を使う。`threads == 1` は単一スレッド。
- 並列化は行バンド単位で行い、各パスの行は独立に計算できること（パス1は画素独立、パス2はパス1の A/B とソースを読み取り、パス3はパス2の B を読み取る）。**どのスレッド数でも出力は単一スレッドとビット一致**すること（浮動小数点の丸め順を変えない）。
- `src != dst` のときはソースのコピー（`inF`）を省略して `src` を直接読んでよい。`src == dst` のエイリアス時はパス1前にソースをコピーして保持すること。
- パフォーマンス最適化の推奨（必須ではないが 4K24fps 目標のため）:
  - パス1で各画素の「最近傍パレット添字」を同時に計算してキャッシュし、パス2の `RingPick` で `Nearest` を再計算しない。
  - `RingPick` の `Dist(P, palette[k]) < 1.0f` 判定をキャッシュ添字で O(1) にする。
  - パレット距離の事前計算（`D`/`D2`）や、パス1の完全一致探索の早期打ち切り。
  - OFXプラグイン側の straight 変換・出力書き込みも行並列化してよい（結果は同一）。
- スレッド数は OFX パラメータには公開しない（プラグインは自動 = 0 を使う）。ホストランナーのベンチはプラグインの自動スレッドで測る。

### 8.7 OFX パラメータ（合計 106 個）

| 名前 | 型 | 範囲/既定 | 説明 |
|---|---|---|---|
| `numberOfColors` | Integer | 0..100, 既定 0 | ユーザー色数 |
| `useAutoColors` | Boolean | 既定 **true** | 自動検出色をパレット末尾へ追加（ゼロ設定デフォルト） |
| `alphaThreshold` | Double | 0..1, 既定 0.5 | パス3の部分アルファ閾値 |
| `hardenAlpha` | Boolean | 既定 true | false でパス3をスキップ（部分アルファ維持） |
| `autoColorTolerance` | Double | 0..0.1, 既定 0.0 | 自動色スキャンの許容差（スキャン向けには 0.01〜0.03 推奨） |
| `thinLineProtection` | Boolean | 既定 true | 細い線の保護（§8.4） |
| `color1`..`color100` | RGB | 既定 (0,0,0) | パレット色（ラベル `Color 1`..`Color 100`） |

- パラメータ名・型・既定値・範囲を正確に実装すること。`useAutoColors` の既定が true になったため、空パレットのパススルーをテストする場合は明示的に `useAutoColors=0` を指定する。
- プラグインの `render()` は `Params` に上記の値を設定し、`threads=0`（自動）でコア `Render` を呼ぶ。`numberOfColors` は 0..100 にクランプ、`alphaThreshold` は 0..1、`autoColorTolerance` は 0..0.1 にクランプ。NaN/Inf は既定値にフォールバックする。
- 既存の深度（Byte/Short/Float）、premult変換、renderWindow∩dst bounds、NaN/Inf除去、ソース不変の仕様は維持する。

### 8.8 ホストランナーの拡張

- `--bench-4k` を追加する。3840x2160 の float RGBA の合成 AA セル画風画像（平坦色領域＋AAエッジ、決定論的）を生成し、現在のパラメータで 3 回レンダリングして中央値を `bench4kMs` として JSON に出力する。既存の `--bench-1080p` と `bench1080pMs` は維持する。
- JSON 出力に `bench4kMs` を追加する（`--bench-4k` 未指定時は 0.0）。
- 既存の CLI（`--plugin`, `--input`, `--output`, `--param`, `--bit-depth`, `--premul`, `--bench-1080p`）と JSON キー（`ok`, `pluginId`, `label`, `group`, `paramCount`, `width`, `height`, `elapsedMs`, `bench1080pMs`, `nanInfCount`, `alphaOutOfRangeCount`, `fringeViolationCount`）は維持する。
- `kOfxParamHostPropMaxParameters` は 256 以上を維持する。

### 8.9 フィクスチャ（合計 9 枚、256x256 RGBA、`tests/fixtures/png/`）

既存の 6 枚に加えて以下を追加する（すべて合成画像、決定論的）:

7. `cel_thin_lines.png` — 不透明。白背景に 1px/2px の黒線（水平・垂直・斜め）、角、小さな点、AAエッジ。パレット `{黒, 白, 赤}` で検証。
8. `cel_scan_noise.png` — 不透明。スキャン風の微細ノイズ・紙色のばらつき・AAエッジを含むセル画風画像。`useAutoColors=1` + `autoColorTolerance=0.02` で検証（許容差なしでは自動色が取れない/取れにくいこと）。
9. `cel_aa_partial_alpha.png` — RGBA。不透明内部＋複数レベルの部分アルファ（0.2, 0.4, 0.6, 0.8 など）のエッジ。`alphaThreshold` と `hardenAlpha` の検証用。

- AA系フィクスチャはユニーク色が 9 色以上、`cel_noaa_flat.png` は 8 色以下であること（既存ゲートの確認を維持）。
- 実写セル画スキャンは今回の作業環境に入手可能なサンプルがなかったため、`cel_scan_noise.png` で代替する。実写スキャンでの検証は未確認として記録する。

### 8.10 検証スイート（`tests/harness/verify_suite.py`）

既存の 6 フィクスチャの検証に加えて:
- `cel_thin_lines.png`: パレット `{黒, 白, 赤}` で出力がパレットのみ、細線が保存されていること（例: 1px 線の中心が黒のまま、線が消えていないこと）。
- `cel_scan_noise.png`: `useAutoColors=1`, `autoColorTolerance=0.02` で自動色が取得でき、出力がパレットのみになること。`autoColorTolerance=0.0` では自動色が取得できない（または著しく少ない）ことも確認する。
- `cel_aa_partial_alpha.png`: `alphaThreshold=0.3` と `0.7` で部分アルファのスナップ結果が変わること、`hardenAlpha=0` で部分アルファが維持されること。
- `--bench-4k` を実行し、`bench4kMs` が記録されること。
- 成功時は従来どおり `CELRESTORE VERIFY PASSED` を出力する。

### 8.11 独立ゲート（`tests/gate_check.py`、プロジェクト所有・変更禁止）

ゲートは以下を検証する（既存の A〜L に加えて/更新して）:
- メタデータ: `pluginId == com.46slv.celrestore.antiantialias`、`label == AC AntiAntiAlias`、`group == CelRestore`、`paramCount == 106`。
- パラメータ: `useAutoColors` 既定 true（空パレット＋`useAutoColors=0` でパススルー、既定では自動色が有効）、`alphaThreshold`/`hardenAlpha`/`autoColorTolerance`/`thinLineProtection` の存在と動作。
- 既存の AA ストリップ、Byte/Short 深度、部分アルファ、premul/unpremul、自動色、クランプの検証（`useAutoColors` 既定変更に合わせて明示指定を追加）。
- 細線保護: 白背景に 1px の灰色 `(0.5,0.5,0.5)` 縦線、パレット `{黒, 白}`、`thinLineProtection=1` で線が黒になること。
- 自動色許容差: 微細ノイズのある 3x3 領域で `autoColorTolerance=0` では取れず、`0.02` で取れること。
- 部分アルファ制御: `alphaThreshold=0.3` / `0.7` で結果が変わること、`hardenAlpha=0` で部分アルファが維持されること。
- 4K ベンチ: `--bench-4k` を 5色パレット（例: `{黒, 白, 赤, 青, 緑}`）と `useAutoColors=1` で実行し、`bench4kMs > 0` かつ **`bench4kMs <= 41.67`**（4K24fps 目標、中央値）であること。失敗時は計測値を表示する。
- フィクスチャ 9 枚の存在とユニーク色数（AA系 >= 9、`cel_noaa_flat.png` <= 8）。
- ソースファイルの必須トークン（新パラメータ名、`bench4kMs`、`AC AntiAntiAlias` など）と成果物の存在。

### 8.12 完了条件・検証 manifest

- `.pi/verify-manifest.json` の `manifestId` を `celrestore-v1` に更新する。チェックは従来の 7 件（configure / build / contract-tests / generate-fixtures / ofx-host-test / independent-gate / bundle-exists）を維持し、4K ベンチは independent-gate 内で検証する。
- 同一 HEAD で 7 件すべて pass、`verify_status` の `gate.canDone == true`、`worker_report` status=done のときのみ完了とする。未実施・失敗は partial/blocked と明記する。
- 独立に 7 件を再実行し、Resolve 21.2.1.7 実機でのロード・描画確認（`resolve` ロック下、バンドル配置・OFXキャッシュ再スキャン・ロード確認・テストフレームの描画確認）を行う。Resolve 実機確認の結果を記録する。
- 品質数値（パレット純度、一致率、1080p/4K の ms/frame）を記録する。

### 8.13 ライセンス・帰属

変更なし（Apache-2.0、`LICENSE` / `NOTICE` 維持）。参照コードの丸写しはしない。
