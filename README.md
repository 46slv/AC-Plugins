# AC Plugins

DaVinci Resolve Studio / Fusion anime compositing plugins (OpenFX 1.4 + Fusion Fuse/DCTL).

This repository collects four components used for Japanese anime cel compositing in
DaVinci Resolve Studio (Windows x64): cel restoration / anti-alias removal, distance
gradation, multi-color keying and boundary smoothing, and a broader suite of OFX
plugins and Fusion Fuses.

## Components

| Directory | Component | Plugin IDs / notes | License |
| --- | --- | --- | --- |
| `animecomp-suite/` | AC Suite | 23 OFX plugins including AC AntiAntiAlias (`com.46slv.ac.antiantialias`) plus 24 Fusion Fuse files; OFX group `AC` | Apache-2.0; MIT for bryful-derived parts (see `NOTICE`) |
| `distance-gradation/` | AC DistanceGradation | `com.46slv.ac.distancegradation` | Apache-2.0 |
| `celrestore/` | CelRestore (upstream reference) | `com.46slv.celrestore.antiantialias`; integrated into the AC Suite as AC AntiAntiAlias (`com.46slv.ac.antiantialias`); standalone bundle retired from deployment | Apache-2.0 |
| `ac-colorkey-smoother/` | AC ColorKey & AC Smoother | `com.46slv.ac.colorkey`, `com.46slv.ac.smoother`; group `AC` | Apache-2.0 |

## Build

Requirements: Visual Studio 2019 x64 and CMake. The OpenFX SDK is taken from the SDK
bundled with DaVinci Resolve at
`C:/ProgramData/Blackmagic Design/DaVinci Resolve/Support/Developer/OpenFX`.

Build each component separately (see each component README for details):

```bat
cmake -S animecomp-suite -B animecomp-suite\build -G "Visual Studio 16 2019" -A x64
cmake --build animecomp-suite\build --config Release

cmake -S distance-gradation -B distance-gradation\build -G "Visual Studio 16 2019" -A x64
cmake --build distance-gradation\build --config Release

cmake -S celrestore -B celrestore\build -G "Visual Studio 16 2019" -A x64
cmake --build celrestore\build --config Release

cmake -S ac-colorkey-smoother -B ac-colorkey-smoother\build -G "Visual Studio 16 2019" -A x64
cmake --build ac-colorkey-smoother\build --config Release
```

Equivalently, run CMake from inside each component directory.

## Verification

```bat
python tools/run_manifest.py --all
```

This runs the existing per-component `.pi/verify-manifest.json` gates (33 checks total)
and writes `verify-results.json` at the repository root.

## License

Apache-2.0 for the umbrella repository and original code (see `LICENSE`). Third-party
attributions are collected in `NOTICE`; the MIT license for bryful-derived parts is in
`third_party/bryful-F-s-PluginsProjects/LICENSE`.

## Provenance

This is a fresh snapshot of the component repositories at the source commits recorded in
`PROVENANCE.md`. No git history was imported; internal development paths, task
identifiers, and internal process labels were removed. Plugin IDs, bundle names,
labels, and OFX groups now use the AC naming convention.

## Not included

Kuwahara is not included (license pending); no code for it is included in this repository.
