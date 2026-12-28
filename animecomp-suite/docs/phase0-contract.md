# AnimeComp Suite — Phase 0 Contract

対象: DaVinci Resolve Studio 21.x (Windows x64) / OpenFX 1.4 / Fusion DCTL Fuse。
正本: 本ファイル、`core/include/animecomp/image.h`、`core/include/animecomp/filters.h`、`tests/phase0_core_tests.cpp`、`.pi/verify-manifest.json`。
これらは設計で固定した契約であり、実装者は変更しないこと。

## 1. ディレクトリ構成

- `core/include/animecomp/` — ホスト非依存の純粋 C++17 ヘッダ（Float32 RGBA、Premultiplied/Straight 明示切替）
- `core/src/` — `animecomp_core` 静的ライブラリ実装
- `ofx/common/` — OpenFX 1.4 共通ヘルパ（BitDepth変換・Premul/Unpremul・RoD/Window・任意CUDA動的ロード基盤）
- `ofx/template_passthrough/` — Phase 0 検証用テンプレート OFX (`com.46slv.animecomp.passthrough`, group `AnimeComp`)
- `fuse/` — Fusion `.fuse` (DCTL カーネル内蔵) プラグイン群（Phase 0: `AnimeComp_Passthrough.fuse`）
- `tests/fixtures/` — 合成アニメセル PNG 素材生成スクリプト (`generate_fixtures.py`)
- `tests/harness/` — 汎用オフライン OFX ホストランナー (`ofx_host_runner.cpp`)・自動回帰テストランナー (`verify_suite.py`)・Resolve 1フレームスモーク (`resolve_smoke.py`)
- `tests/phase0_core_tests.cpp` — コア単体テスト（変更禁止）

## 2. ビルド仕様

- CMake >= 3.20、C++17、`Visual Studio 16 2019` (`-A x64`)
- Resolve 同梱 OpenFX SDK: `C:/ProgramData/Blackmagic Design/DaVinci Resolve/Support/Developer/OpenFX`
  (`OpenFX-1.4/include`, `Support/include`, `Support/Library/ofxs*.cpp`)
- 必須ターゲット:
  1. `animecomp_core` (STATIC, `core/src/filters.cpp`)
  2. `AnimeCompPassthrough` (MODULE, 出力 `build/AnimeCompPassthrough.ofx.bundle/Contents/Win64/AnimeCompPassthrough.ofx`)
  3. `phase0_core_tests` (EXE, 出力 `build/Release/phase0_core_tests.exe`)
  4. `ofx_host_runner` (EXE, 出力 `build/Release/ofx_host_runner.exe` — OFX SDK include のみ使用し `ofxs*.cpp` はリンクしない)

## 3. 汎用オフライン OFX ホストランナー (`ofx_host_runner.exe`) 仕様

- CLI 引数:
  - `--plugin <path-to-.ofx>` (必須)
  - `--input <path.rgba32f>` (必須: `Source` クリップ)
  - `--bg <path.rgba32f>` (任意: 2入力プラグイン用 `BG` クリップ)
  - `--output <path.rgba32f>` (必須)
  - `--param <name>=<value>` (複数回指定可: bool `0|1|true|false`, int, double, choice int, rgb `r,g,b`)
  - `--bit-depth <float|byte|short>` (既定 `float`)
  - `--premul <premul|unpremul>` (既定 `premul`)
  - `--bench-1080p` (任意: 1920x1080 Float32 1フレームの描画時間 ms を計測して JSON に出力)
- `.rgba32f` バイナリ形式:
  - Little-endian header: `uint32_t magic = 0x32334752` (`"RG32"`), `uint32_t width`, `uint32_t height`
  - Payload: `width * height * 4` 個の IEEE-754 `float` (R, G, B, A 順, row-major top-to-bottom)
- 標準出力: 1行または整形済みの JSON を出力し、成功時 exit 0、失敗時 exit 1。
  必須キー: `ok`, `pluginId`, `label`, `group`, `paramCount`, `width`, `height`, `elapsedMs`, `bench1080pMs` (`--bench-1080p` 時), `nanInfCount`, `alphaOutOfRangeCount`, `fringeViolationCount`。

## 4. 自動回帰テストランナー (`tests/harness/verify_suite.py`) 仕様

- Python 3 + `PIL` + `numpy` で動作。
- 共通ゲート（全プラグイン共通）:
  1. `NaN` / `Inf` == 0
  2. `alpha` が `[0.0, 1.0]` に収まる（許容誤差 `1e-5`）
  3. 透明境界フリンジ: `alpha == 0.0` 画素で `max(|R|, |G|, |B|) <= 1e-5`
  4. ゴールデン比較（`--golden-dir` 指定時）: `PSNR >= 40.0 dB` かつ `SSIM >= 0.99`。不一致時は差分 PNG を保存して exit 1。`--update-golden` でゴールデン更新。
  5. 性能ベンチ: `--bench-1080p` の `ms/frame` を JSON レポートへ記録。
- `--phase0-smoke` モード:
  - 生成済み PNG フィクスチャを `.rgba32f` 変換し、`ofx_host_runner.exe` で `AnimeCompPassthrough.ofx` を Float / Byte 両深度で実行、入力との PSNR >= 60dB (Float は完全一致)、NaN=0、フリンジ=0、1080p ベンチ記録を検証し、`PHASE0 HARNESS SMOKE PASSED` を出力して exit 0。

## 5. Resolve 1フレームスモークテスト (`tests/harness/resolve_smoke.py`) 仕様

- `C:\ProgramData\Blackmagic Design\DaVinci Resolve\Support\Developer\Scripting\Modules` から `DaVinciResolveScript` を読み込み、Resolve 接続を試みる。
- `--check-only`: ユーザーの既存プロジェクトを変更せず、Resolve バージョン・接続可否・OFX/Fuse 配置有無を JSON 出力する。
- 接続不可または再起動未実施の場合はクラッシュせず `status: "blocked"` と理由を JSON 出力する（偽の PASS を出さない）。

## 6. 完了条件

`.pi/verify-manifest.json` の必須チェック（`configure` / `build` / `generate-fixtures` / `phase0-core-tests` / `phase0-ofx-smoke` / `bundle-exists`）を同一 HEAD で全 pass し、`verify_status` で `gate.canDone == true` を確認すること。

## 7. 命名規約（2026-12-27 決定）

- 新規に作成するプラグイン／ノードのプレフィックス・表示名には `AnimeComp` を入れず、**2〜3文字**（例: `AC ` / `AC_`）にする。
- 既にデプロイ済みの `AnimeComp*` バンドル ID・ラベルは、保存済みプロジェクト互換のため独断でリネームしない（改名移行が必要な場合はメンテナーへ事前提案する）。
