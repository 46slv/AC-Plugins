# AnimeComp Suite

DaVinci Resolve / Fusion anime compositing plugin suite (OpenFX 1.4 + Fusion Fuse/DCTL).

## Phase 0 (template & harness)

- `core/` — host-independent C++17 float RGBA core (`animecomp_core`): gaussian/box/directional blur,
  premultiplied-safe blending (`blend_over_premul`), premul sanitization.
- `ofx/template_passthrough/` — `AnimeCompPassthrough.ofx`
  (`com.46slv.animecomp.passthrough`, group `AnimeComp`, Filter+General, Float/UByte/UShort, `opacity` param).
- `ofx/common/` — shared OFX helpers (depth conversion `/255`, `/65535`, premul/straight).
- `fuse/AnimeComp_Passthrough.fuse` — Fusion DCTL Fuse template.
- `tests/harness/ofx_host_runner.exe` — offline OFX host CLI (`.rgba32f`, `--param`, `--bit-depth`,
  `--premul`, `--bg`, `--bench-1080p`, JSON report).
- `tests/harness/verify_suite.py` — hygiene/golden gates + `--phase0-smoke`.
- `tests/harness/resolve_smoke.py` — Resolve `--check-only` smoke (read-only).
- `tests/fixtures/generate_fixtures.py` — 7 deterministic 256x256 PNG fixtures.

## Build (Visual Studio 2019 x64)

```bat
cmake -S . -B build -G "Visual Studio 16 2019" -A x64
cmake --build build --config Release
python tests/fixtures/generate_fixtures.py
build\Release\phase0_core_tests.exe
python tests/harness/verify_suite.py --phase0-smoke
python tests/phase0_gate_check.py
```

Outputs: `build/AnimeCompPassthrough.ofx.bundle/Contents/Win64/AnimeCompPassthrough.ofx`,
`build/Release/phase0_core_tests.exe`, `build/Release/ofx_host_runner.exe`.
OpenFX SDK is taken from Resolve's bundled SDK under
`C:/ProgramData/Blackmagic Design/DaVinci Resolve/Support/Developer/OpenFX`.
