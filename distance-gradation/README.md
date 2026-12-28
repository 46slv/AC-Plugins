# AC DistanceGradation OFX (DaVinci Resolve)

DaVinci Resolve Studio (Windows x64) 向け OpenFX 1.4 プラグイン。
OLM Digital「OLM Distance Gradation」(After Effects 用、Apache-2.0) の機能を
Resolve 向けに再実装したもの。Distance Transform（Meijster 2-pass 厳密ユークリッド
距離変換）でアルファ境界からの距離場を作り、距離に応じたグラデーション（色・アルファ）
を生成する。輪郭透過光（T光）・オーラ・デプスマップ用途。

## Build

Requires CMake >= 3.20 and MSVC (VS2019 x64). Uses the OpenFX SDK bundled with
DaVinci Resolve at
`C:/ProgramData/Blackmagic Design/DaVinci Resolve/Support/Developer/OpenFX`.

```powershell
cmake -S . -B build -G "Visual Studio 16 2019" -A x64
cmake --build build --config Release
```

Outputs:
- `build/ACDistanceGradation.ofx.bundle/Contents/Win64/ACDistanceGradation.ofx`
- `build/Release/contract_tests.exe`

## Install

Copy `build/ACDistanceGradation.ofx.bundle` to
`C:\Program Files\Common Files\OFX\Plugins\` and restart Resolve.

## Parameters

| Param | Type | Default | Meaning |
|---|---|---|---|
| Invert | bool | false | OFF: near contour opaque, fades with distance. ON: near contour transparent, opaque with distance. |
| In/Out | choice | Inside | Inside / Outside / Both |
| Inside Threshold | int 0..1000 | 128 | Max distance (px) for inside gradation. |
| Outside Threshold | int 0..1000 | 128 | Max distance (px) for outside gradation. |
| Render Mode | choice | RGB | RGB (Gradation Color) / Layer (source color) |
| Use Background Color | bool | false | ON: alpha = d_alpha, RGB = lerp(BG Color, foreground, X). OFF: alpha = d_alpha * X. |
| Gradation Color | RGB | (1,0,0) | Color at distance 0 (near boundary). |
| BG Color | RGB | (0,0,0) | Color at max distance (when Use Background Color is ON). |
| Interpolation Mode | choice | Linear | Constant / Linear / Sphere / Power |
| Power | double 0.01..5 | 1.0 | Exponent for Power interpolation. |
| Blur Mode | choice | No Blur | No Blur / Blur No Scale (box) / Blur (Gaussian) |
| Blur Size | int 0..4096 | 0 | Blur radius in pixels. |
| Use Padding | bool | false | Treat outside of frame as transparent (adds transparent border before distance transform). |

## License

Apache License 2.0. See `LICENSE` and `docs/contract.md` for attribution notes.
