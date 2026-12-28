# AC ColorKey & AC Smoother OFX — Design Contract (v1.0)

## 0. Background, Scope & Role Division

Designed from first principles for Japanese anime cel compositing in DaVinci Resolve (Color & Fusion pages), per the following design intent:
- Cel boundaries are **not limited to 2 colors** — 3+ colors meeting at seams/junctions (any number of colors) must work cleanly.
- **Proper cel-accurate color keying** is foundational.
- Works natively with **DaVinci Resolve's Invert Mask / Power Window / Fusion Effect Mask** workflows.
- Naming uses the **2-character `AC` prefix** (`AC ColorKey`, `AC Smoother`, grouping `AC`); no `AnimeComp` prefix.
- Target performance: **4K (3840x2160) 24 fps (<= 41.67 ms/frame)** via AVX2+OpenMP CPU core and zero-toolkit dynamic CUDA GPU backend (`nvcuda.dll` + Resolve bundled `nvrtc64_120_0.dll`).

### Role Division vs Existing Assets (No Overlap, No Breaking Changes)
- **`CelRestore` / `AC AntiAntiAlias`** (`celrestore/`): Removes AA and restores hard cel palette edges *before* keying.
- **`AnimeComp AnimeSmoother`** & **`AnimeComp ColorTools`** (`animecomp-suite/`): Legacy CPU-only suite plugins left untouched for full backward compatibility.
- **`AC ColorKey`** (this repo, NEW): Dedicated cel multi-color keyer (1..8 simultaneous slots, strict/perceptual metrics, Fill/Seam/Edge modes, transparent-safe invert, morph refine, Keyed RGBA / Matte Only / Overlay outputs, optional garbage Mask clip).
- **`AC Smoother`** (this repo, NEW): Mask-guided N-color cel boundary smoother (Staircase AA + Barrier-Stopped Boundary Soften, zero bleed across `Mask = 0` ink lines, corner preservation, optional Mask clip + Invert Mask + Dark Line protection).

### Repository Decision
Created as a standalone component (`ac-colorkey-smoother/`) rather than adding to `animecomp-suite/`:
1. Zero risk of regressing `AnimeComp-Suite`'s 22 deployed legacy bundles or 13 existing gates.
2. Enables AVX2 + OpenMP (`/DELAYLOAD:vcomp140.dll`, `OMP_WAIT_POLICY=PASSIVE`) and dynamic CUDA/NVRTC GPU acceleration from day 1.
3. Dedicated `.pi/verify-manifest.json` gate for clean independent verification.

---

## 1. Common Conventions

- **Pixel Format (Core)**: Premultiplied float RGBA (`r, g, b, a` in `[0, 1]`, sanitized: non-finite -> 0, clamped >= 0, `a` clamped `[0, 1]`, if `a <= 0` then `rgb = 0`).
- **Transparent Cutoff**: `kAlphaEps = 1.5f / 255.0f` (`~0.00588235f`). Pixels with `a <= kAlphaEps` are considered transparent.
- **Bit Depths (OFX)**: Float (`1.0`), UShort (`65535.0` — standard OpenFX 1.4 / Resolve 16-bit full range), UByte (`255.0`).
- **Premultiplication (OFX)**: Respects `src->getPreMultiplication()` and `dst->getPreMultiplication()`.
  - Exception: `AC ColorKey` in `Matte Only` mode writes `(m, m, m, m)` directly to output in all alpha modes so RGB luminance, Red, and Alpha all carry `m`.
- **Contexts (OFX)**: `eContextFilter` (Source + Output only) and `eContextGeneral` (Source + Output + optional `Mask` clip with `setOptional(true)` and `setIsMask(true)`, supporting `ePixelComponentRGBA` and `ePixelComponentAlpha`).
- **Optional Mask Clip Semantics**:
  - Disconnected (`mask_data == nullptr`): raw mask = `1.0f` everywhere.
  - Connected 1-channel Alpha (`mask_comps == 1`): raw mask = `clamp01(mask[i])`.
  - Connected 4-channel RGBA (`mask_comps == 4`, premul float):
    - `MASK_CH_ALPHA (0)`: `clamp01(a)`
    - `MASK_CH_LUMA (1)`: `clamp01(0.2126f * r + 0.7152f * g + 0.0722f * b)`
    - `MASK_CH_RED (2)`: `clamp01(r)`
  - Out-of-bounds mask coordinates (when mask bounds are smaller than src bounds): raw mask = `0.0f` (before invert).
  - If `invert_mask` is true: `raw = 1.0f - raw`.
- **Render Window**: Spatial passes compute on full `srcBounds`, output writes ONLY `renderWindow ∩ dstBounds` (pixels outside `renderWindow` untouched).
- **CPU / CUDA Parity**: For identical float RGBA inputs, CPU and CUDA outputs must agree within `max_abs_diff <= 1e-4f` across all test cases.
- **OpenMP Safe Unload**: Plugin DLLs delay-load `vcomp140.dll` and set `OMP_WAIT_POLICY=PASSIVE` at `DLL_PROCESS_ATTACH` so host `FreeLibrary` never hangs/crashes.

---

## 2. Plugin 1: `AC ColorKey`

- **Plugin ID**: `com.46slv.ac.colorkey`
- **Label**: `AC ColorKey`
- **Grouping**: `AC`
- **Bundle**: `ACColorKey.ofx.bundle/Contents/Win64/ACColorKey.ofx`

### 2.1 Parameters
| Script Name | Label | Type | Range / Options | Default |
|---|---|---|---|---|
| `enable1`..`enable8` | `Enable 1`..`Enable 8` | Boolean | true/false | `enable1=true`, `enable2..8=false` |
| `color1`..`color8` | `Color 1`..`Color 8` | RGB | [0,1]^3 | `(0,0,0)`, `(1,0,0)`, `(0,1,0)`, `(0,0,1)`, `(1,1,0)`, `(0,1,1)`, `(1,0,1)`, `(1,1,1)` |
| `matchMode` | `Match Mode` | Choice | `RGB Max (Strict Cel)`, `RGB Euclidean`, `Perceptual (OKLab)` | `0` |
| `tolerance` | `Tolerance` | Double | `0.0 .. 1.0` | `0.02` |
| `softness` | `Softness` | Double | `0.0 .. 1.0` | `0.0` |
| `selectionMode` | `Selection Mode` | Choice | `Fill (Selected Colors)`, `Seam (Between Selected)`, `Edge (Selected vs Unselected)` | `0` |
| `ignoreTransparent` | `Ignore Transparent` | Boolean | true/false | `true` |
| `includeAlphaInInvert` | `Include Transparent on Invert` | Boolean | true/false | `false` |
| `expand` | `Expand / Contract` | Int | `-16 .. 16` | `0` |
| `edgeSoften` | `Edge Soften` | Double | `0.0 .. 16.0` | `0.0` |
| `invertMatte` | `Invert Matte` | Boolean | true/false | `false` |
| `outputMode` | `Output Mode` | Choice | `Keyed RGBA`, `Matte Only`, `Overlay Preview` | `0` |
| `maskChannel` | `Mask Channel` | Choice | `Alpha`, `Luminance`, `Red` | `0` |
| `invertInputMask` | `Invert Input Mask` | Boolean | true/false | `false` |

### 2.2 Mathematical Specification
1. **Per-pixel Straight Color**: For pixel `p` with premul `(r, g, b, a)`:
   - If `ignoreTransparent && a <= kAlphaEps`: pixel is non-matching (`best_score = 0`, `best_slot = -1`).
   - Else straight `(sr, sg, sb) = (a > kAlphaEps) ? (r/a, g/a, b/a) : (r, g, b)`, clamped `[0, 1]`.
2. **Per-slot Distance & Score**: For each enabled slot `k ∈ [0..7]`:
   - `MATCH_RGB_MAX`: `d = max(|sr - kr|, |sg - kg|, |sb - kb|)`
   - `MATCH_RGB_EUCLIDEAN`: `d = sqrt((sr-kr)^2 + (sg-kg)^2 + (sb-kb)^2) * 0.5773502691896258f` (`1/sqrt(3)`)
   - `MATCH_OKLAB`: `d = sqrt((L - kL)^2 + (oa - koa)^2 + (ob - kob)^2)` using standard Ottosson sRGB→linear→LMS→cbrt→OKLab.
   - Score:
     - If `d <= tol`: `s = 1.0f`
     - Else if `soft <= 1e-6f`: `s = 0.0f`
     - Else if `d >= tol + soft`: `s = 0.0f`
     - Else: `s = 1.0f - (d - tol) / soft`
   - Track `best_slot` = index `k` with **smallest `d`** among enabled slots that have `s > 0` (ties broken by smaller `k`), and `best_score = s(best_slot)` (note: since `s` is monotonically non-increasing in `d`, smallest `d` maximizes `s`!).
3. **Selection Mode**:
   - `SELECT_FILL (0)`: `m0(p) = best_score(p)`.
   - `SELECT_SEAM (1)`: If `best_slot(p) < 0` then `m0(p) = 0`. Else inspect 8-neighbors `q ∈ N8(p)`: let `nb_max = max { best_score(q) : best_slot(q) >= 0 && best_slot(q) != best_slot(p) }` (0 if none). `m0(p) = min(best_score(p), nb_max)`.
     - Handles 2, 3, 4, ..., 8 colors simultaneously including T/Y junctions!
   - `SELECT_EDGE (2)`: If `best_slot(p) < 0` then `m0(p) = 0`. Else inspect 8-neighbors `q ∈ N8(p)` (out-of-bounds does NOT count as unselected; interior edge only): let `nb_un = max { 1.0f - best_score(q) }`. `m0(p) = min(best_score(p), nb_un)`.
4. **Matte Refine**:
   - `expand > 0`: separable 1D max filter (square structuring element of radius `R = min(expand, 16)`, clamped at image border).
   - `expand < 0`: separable 1D min filter (radius `R = min(-expand, 16)`, clamped at image border).
   - `edgeSoften > 0`: separable 1D Gaussian blur (`sigma = edgeSoften * 0.5f`, `radius = clamp(ceil(2.5f * sigma), 1, 40)`), clamped at border.
   - `invertMatte`:
     - If `ignoreTransparent && !includeAlphaInInvert && src_a <= kAlphaEps`: `m = 0.0f` (keeps transparent cel BG at 0!).
     - Else: `m = 1.0f - m`.
   - Apply optional garbage `Mask`: `m = clamp01(m * garbage_mask)`.
5. **Output**:
   - `KEY_OUT_RGBA (0)`:
     - If `invertMatte && includeAlphaInInvert && src_a <= kAlphaEps`: `out = (0, 0, 0, m)`.
     - Else: `out = (src_pm.r * m, src_pm.g * m, src_pm.b * m, src_pm.a * m)`.
   - `KEY_OUT_MATTE (1)`: `out = (m, m, m, m)`.
   - `KEY_OUT_OVERLAY (2)`: `t = 0.55f * m`; `out_rgb = src_pm.rgb * (1 - t) + (1.0f, 0.1f, 0.4f) * t`; `out_a = max(src_pm.a, t)`.

---

## 3. Plugin 2: `AC Smoother`

- **Plugin ID**: `com.46slv.ac.smoother`
- **Label**: `AC Smoother`
- **Grouping**: `AC`
- **Bundle**: `ACSmoother.ofx.bundle/Contents/Win64/ACSmoother.ofx`

### 3.1 Parameters
| Script Name | Label | Type | Range / Options | Default |
|---|---|---|---|---|
| `mode` | `Mode` | Choice | `Staircase AA (OLM)`, `Boundary Soften` | `0` |
| `strength` | `Strength` | Double | `0.0 .. 1.0` | `1.0` |
| `edgeThreshold` | `Edge Threshold` | Double | `0.005 .. 0.5` | `0.05` |
| `searchRange` | `Search Range` | Int | `2 .. 64` | `16` |
| `softenRadius` | `Soften Radius` | Double | `0.5 .. 16.0` | `2.0` |
| `iterations` | `Iterations` | Int | `1 .. 4` | `1` |
| `cornerPreserve` | `Corner Preserve` | Double | `0.0 .. 1.0` | `0.75` |
| `alphaAware` | `Alpha Aware` | Boolean | true/false | `true` |
| `maskChannel` | `Mask Channel` | Choice | `Alpha`, `Luminance`, `Red` | `0` |
| `invertMask` | `Invert Mask` | Boolean | true/false | `false` |
| `maskFloor` | `Mask Floor` | Double | `0.0 .. 0.99` | `0.05` |
| `protectDarkLines` | `Protect Dark Lines` | Boolean | true/false | `false` |
| `lineThreshold` | `Line Threshold` | Double | `0.0 .. 0.5` | `0.12` |

### 3.2 Mathematical Specification
1. **Effective Mask `M(x, y) ∈ [0, 1]`**:
   - Extract raw mask `rm` from optional `Mask` clip (`1.0` if disconnected, apply `invertMask`).
   - If `protectDarkLines && src_a > kAlphaEps`: compute straight Rec.709 luma `lum = 0.2126*sr + 0.7152*sg + 0.0722*sb`; if `lum <= lineThreshold`, set `rm = 0.0f`.
   - Apply `maskFloor` (`fl = clamp(mask_floor, 0.0f, 0.99f)`):
     - If `rm <= fl`: `M = 0.0f` (strictly locked: NEVER written, NEVER sampled as neighbor!).
     - Else: `M = (rm - fl) / (1.0f - fl)`.
2. **Strength 0 Fast Path**: If `strength <= 0.0f`, exact sanitized passthrough (`dst == src`).
3. **Edge Metric `edge_diff(a, b, alpha_aware)`**:
   - `da = |a.a - b.a|`.
   - If `!alpha_aware && (a.a <= kAlphaEps || b.a <= kAlphaEps)`: return `0.0f`.
   - `ma = min(a.a, b.a)`. If `ma > kAlphaEps`, compute straight RGB L∞ diff `color_d = max(|ar/aa - br/ba|, |ag/aa - bg/ba|, |ab/aa - bb/ba|) * ma`, else `0`.
   - `pm_d = max(|a.r - b.r|, |a.g - b.g|, |a.b - b.b|)`.
   - `m = max(color_d, pm_d)`; if `alpha_aware`, `m = max(m, da)`. Return `m`.
4. **Mode 0: `Staircase AA (OLM)`** (per iteration `it = 0 .. iterations - 1`):
   - **Pass 1 (Mask-Gated Edges)**: For every `(x, y)`:
     - `H_EDGE` (bit 0): `y > 0 && M(x,y) > 0 && M(x,y-1) > 0 && edge_diff(P(x,y), P(x,y-1)) >= edgeThreshold`.
     - `V_EDGE` (bit 1): `x > 0 && M(x,y) > 0 && M(x-1,y) > 0 && edge_diff(P(x,y), P(x-1,y)) >= edgeThreshold`.
   - **Pass 2 (Span Tracing + Exact Trapezoid Area + SMAA Corner Detection)**:
     - For `H_EDGE(x, y)`:
       - Walk left `d_left ∈ [0, searchRange]` while `H_EDGE(x - d, y)` is set; walk right `d_right ∈ [0, searchRange]` while `H_EDGE(x + d, y)` is set. `L = d_left + d_right + 1`, `lx = x - d_left`, `rx = x + d_right`.
       - Crossing vertical edges at endpoints:
         - `l_up = V_EDGE(lx, y - 1)`, `l_dn = V_EDGE(lx, y)`
         - `r_up = (rx + 1 < W) && V_EDGE(rx + 1, y - 1)`, `r_dn = (rx + 1 < W) && V_EDGE(rx + 1, y)`
       - Endpoint heights `(h0, h1)`:
         - `c_left = (l_up ? 1 : 0) | (l_dn ? 2 : 0)`, `c_right = (r_up ? 1 : 0) | (r_dn ? 2 : 0)`
         - Straight edge (`c_left == 0 && c_right == 0`): `(w_cur, w_up) = (0, 0)` (ZERO blur!).
         - `h0`: `c_left == 1 (UP) -> +0.5f`, `c_left == 2 (DOWN) -> -0.5f`, `c_left == 0 or 3 -> 0.0f`
         - `h1`: `c_right == 1 (UP) -> +0.5f`, `c_right == 2 (DOWN) -> -0.5f`, `c_right == 0 or 3 -> 0.0f`
         - Special case U-shape (`c_left == c_right && (c_left == 1 || c_left == 2)`): linear tent from `±0.5` at ends to `0` at center `L/2`, attenuated by `(1.0f - cornerPreserve)`!
         - Special case Z-shape (`(c_left == 1 && c_right == 2) || (c_left == 2 && c_right == 1)`): exact linear ramp `h(t) = h0 + (h1 - h0) * (t / L)` integrated over `[d_left, d_left + 1]` (`area_pos` -> `w_cur` blending `(x,y)` toward `(x,y-1)`; `area_neg` -> `w_up` blending `(x,y-1)` toward `(x,y)`).
         - Special case L-shape (only one end crosses, e.g. `c_left ∈ {1,2}, c_right == 0`, or vice versa, or T-junction `3` on one side): linear ramp from `h0` to `h1` over `[0, L]`.
       - **SMAA Corner Detection** (attenuate true 90° walls without hurting staircases):
         - Left corner continuation: `l_wall = (l_up && y >= 2 && V_EDGE(lx, y - 2)) || (l_dn && y + 1 < H && V_EDGE(lx, y + 1))`
         - Right corner continuation: `r_wall = (rx + 1 < W) && ((r_up && y >= 2 && V_EDGE(rx + 1, y - 2)) || (r_dn && y + 1 < H && V_EDGE(rx + 1, y + 1)))`
         - If `d_left == 0 && l_wall`: multiply weights by `(1.0f - cornerPreserve)`.
         - If `d_right == 0 && r_wall`: multiply weights by `(1.0f - cornerPreserve)`.
         - For L-shapes where the crossing end has `wall == true` (e.g. long bar hitting a 90° wall): multiply entire span weight by `(1.0f - cornerPreserve)`.
     - Symmetric logic for `V_EDGE(x, y)` (border between `(x, y)` and `(x-1, y)`): walk up/down, check crossing `H_EDGE` at `ty = y - d_up`, `by = y + d_dn`, compute `(w_v_cur, w_v_left)`.
   - **Pass 3 (Mask-Weighted Convex Blend)**:
     - Pixel `(x, y)` gathers `w_up = W_H_CUR(x,y)`, `w_dn = W_H_UP(x,y+1)`, `w_lt = W_V_CUR(x,y)`, `w_rt = W_V_LEFT(x+1,y)`.
     - Multiply each by `strength * min(M(x,y), M(neighbor))`.
     - If `w_sum <= 1e-6f`: `out = P(x, y)` (bit-exact passthrough!).
     - Else if `w_sum > 1.0f`: divide each weight by `w_sum`, `w_sum = 1.0f`.
     - `out = (1 - w_sum) * P(x,y) + w_up * P(x,y-1) + w_dn * P(x,y+1) + w_lt * P(x-1,y) + w_rt * P(x+1,y)`.
5. **Mode 1: `Boundary Soften`** (per iteration `it = 0 .. iterations - 1`):
   - **Pass 1 (Boundary Seed + Corner Factor)**:
     - `E0(x, y) = 1.0f` iff `M(x, y) > 0` and any 4-neighbor `q` has `M(q) > 0 && edge_diff(P(x,y), P(q)) >= edgeThreshold`; else `0.0f`.
     - Corner factor `C(x, y)`: check if `(x, y)` sits at a 90° corner (both a horizontal edge and a vertical edge active at `(x,y)` with a continuing 2px wall). If so `C = 1.0f - cornerPreserve`, else `1.0f`.
   - **Pass 2 & 3 (Barrier-Stopped Separable Normalized Gaussian)**:
     - `sigma = max(0.25f, softenRadius * 0.5f)`, `R = clamp(ceil(2.5f * sigma), 1, 40)`, Gaussian weights `g[k] = exp(-k*k / (2*sigma*sigma))`.
     - **Horizontal pass** (per pixel `(x,y)` with `M(x,y) > 0`):
       - Accumulate `sum_rgba = g[0] * M(x,y) * P(x,y)`, `sum_w = g[0] * M(x,y)`, `sum_e = g[0] * E0(x,y)`, `sum_ew = g[0]`.
       - Walk `dx = +1 .. +R`: if `x + dx >= W || M(x + dx, y) <= 0.0f` **BREAK**! Else accumulate `w = g[dx] * M(x + dx, y)` into `sum_rgba`, `sum_w`, and `g[dx] * E0` into `sum_e`, `sum_ew`.
       - Walk `dx = -1 .. -R`: if `x + dx < 0 || M(x + dx, y) <= 0.0f` **BREAK**! Else accumulate identically.
       - Store normalized intermediate `tmp_rgba = sum_rgba / sum_w`, `tmp_e = sum_e / sum_ew`.
       - If `M(x,y) <= 0.0f`: `tmp_rgba = P(x,y)`, `tmp_e = 0.0f`.
     - **Vertical pass** (identical barrier-stopped walk along `dy = +1..+R` and `dy = -1..-R`, stopping immediately at `M(x, y + dy) <= 0.0f`!):
       - Produces `smooth_rgba` and `band_e`.
     - **Final Blend**:
       - If `M(x, y) <= 0.0f`: `out = P(x, y)` (bit-exact!).
       - Else `B = clamp01(band_e * 2.5f) * M(x, y)`, `t = clamp01(strength * B * C(x, y))`, `out = (1 - t) * P(x, y) + t * smooth_rgba`.
   - **Invariant**: Because BOTH horizontal and vertical walks break immediately on `M <= 0`, a `Mask = 0` ink line (even 1px wide!) acts as an impenetrable barrier — ZERO bleed from the ink line AND ZERO bleed from regions on the other side of the ink line!

---

## 4. Verification & Acceptance Gates

- **Manifest**: `.pi/verify-manifest.json` (5 required checks, all PASS on the same HEAD):
  1. `configure`: CMake VS2019 x64
  2. `build`: Release build of both OFX bundles + tests + benchmark
  3. `contract-tests`: `ac_contract_tests.exe` (`ALL AC CONTRACT TESTS PASSED`)
  4. `bundles-exist`: Both `ACColorKey.ofx` and `ACSmoother.ofx` exist in `build/*.ofx.bundle/Contents/Win64/`
  5. `ofx-host-test`: `ac_ofx_host_test.exe` (`ALL AC OFX HOST TESTS PASSED` — metadata, params, clips, BitDepths, Mask RGBA/Alpha, pipeline, CPU vs CUDA parity)
- **Performance Gate**: Measure 1080p and 4K (3840x2160) CPU and CUDA ms/frame via `ac_bench.exe`, targeting <= 41.67 ms/frame (4K 24fps).
- **Resolve Live QA**: Deploy both bundles, verify `OFXPluginCacheV2.xml` registration (`status=0`, `CudaRenderSupported=true`), verify functional renders and 4K 24fps throughput on DaVinci Resolve Studio 21.2.1.7 under a `resolve` lock, and immediately release lock afterward.
