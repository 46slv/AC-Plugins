# P2-12 AnimeSmoother & P2-15 AntiAntiAlias / UVMap — Contract v1

対象: DaVinci Resolve Studio 21.x (Windows x64) / OpenFX 1.4 (`AnimeCompAnimeSmoother.ofx.bundle`, `AnimeCompAntiAntiAlias.ofx.bundle`, `AnimeCompUVMap.ofx.bundle`).
正本: 本ファイル、`core/include/animecomp/p2_olm.h`、`tests/p2_olm_gate.py`、`.pi/verify-manifest.json`。

## 1. P2-12 `AnimeSmoother` (`com.46slv.animecomp.animesmoother`)

- ラベル: `AC AnimeSmoother`、グループ: `AnimeComp`、コンテキスト: Filter + General
- 出力パス: `build/AnimeCompAnimeSmoother.ofx.bundle/Contents/Win64/AnimeCompAnimeSmoother.ofx`
- アルゴリズム（OLM Smoother / セル塗りジャギー低減相当）:
  1. `strength <= 0.0f` なら identity（サニタイズした `fg`）。
  2. 輝度＋アルファ（`alpha_aware == true` 時）から水平・垂直エッジを検出（隣接差 `>= edge_threshold`）。
  3. 階段状（staircase / L 字）エッジを最大 `search_length` px まで追跡し、段差位置に応じた補間重みで隣接画素と滑らかにブレンドする（エッジのないフラット領域は不変）。
  4. `strength` で元画素とブレンドし、`sanitize_premul_image`（`alpha == 0 => RGB == 0`）。
- パラメータ（4 個）:
  `strength` (Double 0..1, default 0.8), `edgeThreshold` (Double 0.01..0.5, default 0.08), `searchLength` (Int 2..16, default 8), `alphaAware` (Bool, default true)。

## 2. P2-15a `AC AntiAntiAlias` (`com.46slv.animecomp.antiantialias`) — 統合版 v1.1

- ラベル: `AC AntiAntiAlias`、グループ: `AnimeComp`、バージョン: 1.1、コンテキスト: Filter + General
- 出力パス: `build/AnimeCompAntiAntiAlias.ofx.bundle/Contents/Win64/AnimeCompAntiAntiAlias.ofx`
- 正本実装: CelRestore（`celrestore/`）の core/OFX を移植。旧ローカルスナップ実装は退役。旧Suiteプロジェクト/preset互換のため、レガシー `strength`/`edgeThreshold` を保持する（108パラメータ）。
- アルゴリズム（OLM Anti Anti Alias 1.1.6 互換パイプライン＋セル画向け強化）:
  1. コアは straight（非乗算）RGBA float。OFX は premultiplied/unpremultiplied と Float/Short/Byte を変換して処理する。
  2. パレット = ユーザー色（`numberOfColors` 0..100）＋自動検出色（`useAutoColors` 既定 true。不透明かつ 3x3 近傍が許容差内で均一な画素の色をスキャン順に追加、`autoColorTolerance` 0..0.1 既定 0.0、重複排除は `max(0.0002, tolerance)`、上限 9999）。パレットが空、または単一の黒のみならパススルー。
  3. パス1: 深度別の完全一致（`Same`）でパレット色（a=1）へ置換。`a == 0` はソース維持。
  4. パス2: 不透明の不一致画素を半径1..2のリング探索（Aリング）で候補色を集め、`PairCost` に基づく `BestPair`/`SinglePair` でパレット色へスナップ。`thinLineProtection`（既定 true）は、水平/垂直の両隣が互いに等色で中央が輝度の局所極小/極大の細線画素を、距離 0.9 以内の極端なパレット色へスナップする。
  5. パス3（`hardenAlpha` 既定 true）: `a <= alphaThreshold`（既定 0.5）は透明白 `(1,1,1,0)`（straight）、`alphaThreshold < a < 1` は半径1..4の B リングから最近傍パレット色（a=1）へスナップ。`hardenAlpha=false` はパス3をスキップし部分アルファと `a==0` をソース維持。
  6. 行バンド単位のマルチスレッド（`threads=0` 自動）。スレッド数によらず出力はビット一致。最近傍パレットキャッシュで高速化。
- パラメータ（108 個 = donor 106 + レガシー2）:
  `numberOfColors` (Int 0..100, default 0), `useAutoColors` (Bool, default true), `alphaThreshold` (Double 0..1, default 0.5), `hardenAlpha` (Bool, default true), `autoColorTolerance` (Double 0..0.1, default 0.0), `thinLineProtection` (Bool, default true), `color1`..`color100` (RGB, default (0,0,0)), `strength` (Double 0..1, default 1.0, legacy), `edgeThreshold` (Double 0.01..0.5, default 0.05, legacy inert)。
- レガシー互換（旧Suite 4パラメータの保全）:
  - `strength <= 0`: 恒等（coreを呼ばずサニタイズ済みコピー）。Byte/Float・premul/straightで厳密恒等。premulの `a==0` 画素はRGB 0（fringe除去）。
  - `0 < strength < 1`: core出力とソースの premul 空間線形ブレンド（旧来の補間意図の近似）。パレット純度を意図的に崩すため非推奨レガシー。`strength == 1` は core出力。
  - `edgeThreshold`: inert（値は保全・往復保存、描画に影響しない）。UIラベルに `(legacy, no effect)` を付ける。
  - 全パラメータは `getValueAtTime(args.time)` で評価する（キーフレーム対応）。`alphaThreshold` の等号方向は donor と同じ `a <= alphaThreshold` を透明白とする。
- 変換・境界契約: donor の premul/straight・深度・`renderWindow ∩ dst bounds` 書出・NaN/Inf除去・ソース不変を維持。直通 float 経路でも非有限を出力しない（`nanInfCount == 0`）。`SupportsMultipleClipDepths` は混合深度（例 src Float / dst UByte）の実測後に確定する。`SupportsMultiResolution=false`、`SupportsTiles=false`、`RenderThreadSafety=eRenderInstanceSafe`、CUDA/OpenCL false（CPUのみ）。
- ビルド分離: donor のコンパイラ意味論を維持するため `celrestore_core` 専用 static target を作り AAA モジュールのみにリンクする（共有 `animecomp_core` へ混ぜない）。共有 flags/headers/CUDA は変更しない。Apache-2.0 の帰属（移植ファイルの著作権表示＋Suite側 NOTICE/LICENSE）を保持する。
- 品質・性能ゲート（`tests/p2_olm_gate.py`）:
  - AAストリップ（黒/白パレット）で中間色が残らないこと、空パレット＋`useAutoColors=0` でパススルー、既定（`numberOfColors=0`）で自動色が有効なこと。
  - 合成正解画像（5色、1px/3x3/5x5 AA）で exact >= 99.0%（実測 100/99.97/99.41%）、出力5色。
  - 部分アルファ（premul/unpremul）、`alphaThreshold` 0.3/0.7、`hardenAlpha=0`、細線保護、自動色許容差、Byte/Short 深度。
  - レガシー: `strength=0` の Byte/Float・premul/straight 恒等、`strength=1` の既定一致、`0<strength<1` の premul 空間ブレンド、`edgeThreshold` の不動作、`getValueAtTime` 使用。
  - 境界・非有限・stride: 非有限入力（NaN/Inf）で `nanInfCount==0`、padded/負 stride、非ゼロ画像原点、大小異なる src/dst、部分 `renderWindow`（範囲外不変・全体パレット/全フレーム同一結果）、混合深度を最小 fixture で検証する。
  - 性能: 1080p AA画像の中央値 <= 185 ms（基準値。CelRestore 実測 ~15 ms）、4K AA画像の中央値 <= 41.67 ms（4K24fps 目標。CelRestore 実測 ~37 ms）。共有PCの負荷変動に備え、4Kベンチは最大3回試行して最良の中央値を採用し、全試行値を表示する。統合版は CelRestore の 33.89/35.11 ms と同条件で比較し、非パレット最悪ケースも記録する。実4K Deliver と Viewer FPS は別指標として区別する（未確認条件）。
- 独立検証（同一HEAD）: V0 既存2 DLL・OFXキャッシュのバックアップ、V1 donor とのビット一致（全 fixture × 深度 × premul/unpremul）、V2 Suite 全ゲート（phase0 1106、12ゲート、p2、4K）、V3 AAA→Smoother チェーン再測（`strength=0.8, edgeThreshold=0.08, searchLength=8, alphaAware=true`）、V4 Resolve 21.2.1.7 実機（ロード・描画・UI個別変更・4Kタイムライン）、V5 旧Suite/CelRestoreプロジェクト・preset 再読込（固定コピー、旧4param/キーフレーム、保存し直し・再起動・復帰）。既存2repo・導入済み旧ID（Suite旧DLL/CelRestore v1.1）を保全し、CelRestore別IDは明示退役まで併存させる。単一Writer。

## 3. P2-15b `UVMap` (`com.46slv.animecomp.uvmap`)

- ラベル: `AC UVMap`、グループ: `AnimeComp`、コンテキスト: General + Filter
- クリップ: `Source` (RGBA テクスチャ), `BG` (RGBA UV マップ: R=U, G=V, A=マスク, optional=true), `Output` (RGBA)
- 出力パス: `build/AnimeCompUVMap.ofx.bundle/Contents/Win64/AnimeCompUVMap.ofx`
- アルゴリズム（OLM UV Map 相当）:
  1. `BG`（UV マップ）が未接続または空なら identity（サニタイズした `Source`）。
  2. 各画素で UV マップの straight R=u, G=v, A=mask を取得。`mask <= 0` なら `(0,0,0,0)`。
  3. `u = u * u_scale + u_offset`, `v = v * v_scale + v_offset`、`flip_v == true` なら `v = 1.0f - v`。
  4. `wrap_mode`: `0` (Clamp: `[0,1]` クランプ), `1` (Repeat: `u - floor(u)`), `2` (Transparent: 範囲外は `(0,0,0,0)`)。
  5. `Source` を `(u * (w-1), v * (h-1))` でバイリニアサンプリングし、出力 RGBA に `mask` を掛けて `sanitize_premul_image`。
- パラメータ（6 個）:
  `uOffset` (Double -2..2, default 0.0), `vOffset` (Double -2..2, default 0.0), `uScale` (Double 0.01..10, default 1.0), `vScale` (Double 0.01..10, default 1.0), `flipV` (Bool, default false), `wrapMode` (Choice: Clamp=0, Repeat=1, Transparent=2, default 0)。
