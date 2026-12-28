# AC ColorKey & AC Smoother OFX (DaVinci Resolve)

DaVinci Resolve Studio (Windows x64, Color / Fusion) 向けアニメ撮影用 OpenFX 1.4 プラグイン2種:

1. **AC ColorKey** (`com.46slv.ac.colorkey`, Group: `AC`)
   - セル画（RETAS / PaintMan / 3DCG トゥーン等）向けマルチカラーキーヤー（最大8色同時指定・色数不限の連結対応）。
   - `RGB Max (Strict Cel)` / `RGB Euclidean` / `Perceptual (OKLab)` の3種の色距離、`Fill` / `Seam (Between Selected)` / `Edge` の3種の選択モード、透明背景除外＋反転時透明維持、マット膨張・収縮・ソフト化、出力モード（`Keyed RGBA` / `Matte Only` / `Overlay Preview`）、任意ガベージ `Mask` 入力を備える。
2. **AC Smoother** (`com.46slv.ac.smoother`, Group: `AC`)
   - マスク誘導・色数不限（2色・3色・N色境界およびT/Yジャンクション対応）のセル境界スムーサー。
   - **Mode 0 `Staircase AA (OLM)`**: マスクゲート付き方向別ステップ追跡（MLAA/SMAA型サブピクセル台形面積補間）＋鋭角コーナー保護。平坦内部・水平垂直直線・マスク外の線画を完全無変更のまま斜め・曲線ジャギーを除去。
   - **Mode 1 `Boundary Soften`**: マスク=0（線画等）を物理障壁として停止するバリア付き正規化分離平滑化。反転マスク運用で線画の両側に異なる塗り色があっても線画越しの色滲みゼロ。
   - 任意 `Mask` クリップ（RGBA / Alpha、チャンネル選択、ワンクリック反転）＋内蔵ダークライン保護に対応。

## 既存プラグインとの役割分担

| プラグイン | 役割 | 位置づけ |
|---|---|---|
| `CelRestore` / `AC AntiAntiAlias` | AA除去・パレット復元（ハードエッジ化） | 前処理（キーイング前） |
| **AC ColorKey**（本リポ・新規） | セル向けマルチカラーキー＆シーム/マット生成 | マット生成（DaVinci反転マスク・Fusion/Color両対応） |
| **AC Smoother**（本リポ・新規） | マスク誘導・N色境界スムーサー（線画保護・滲みゼロ・CUDA 4K対応） | 仕上げ平滑化（既存 `AnimeComp AnimeSmoother` は後方互換のため無変更で残置） |

## ビルド（Windows x64 / VS2019）

Resolve 同梱の OpenFX SDK と動的 `nvcuda.dll` + Resolve 同梱 `nvrtc64_120_0.dll` を利用するため、ビルド時の CUDA Toolkit は不要です。

```powershell
cmake -S . -B build -G "Visual Studio 16 2019" -A x64
cmake --build build --config Release
```

## 出力

- `build/ACColorKey.ofx.bundle/Contents/Win64/ACColorKey.ofx`
- `build/ACSmoother.ofx.bundle/Contents/Win64/ACSmoother.ofx`
- `build/Release/ac_contract_tests.exe`
- `build/Release/ac_ofx_host_test.exe`
- `build/Release/ac_bench.exe`

## 仕様・契約

正本は [docs/contract.md](docs/contract.md) を参照してください。
