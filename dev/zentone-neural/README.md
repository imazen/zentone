# `zentone-neural` (`dev/zentone-neural`)

Clean-room pure-Rust (`#![forbid(unsafe_code)]`) neural photofinishing and local
tone-mapping engine implementing the public *Modular Neural Image Signal
Processing* architecture (Afifi et al., `https://arxiv.org/html/2512.08564v4`,
Section 2.3 and Appendix C–D).

## Clean-Room Provenance & IP Separation

This implementation was built under a strict two-wall clean-room protocol to
ensure that **only public ideas, published equations, and black-box output
similarity** were used — never third-party source code or proprietary assets:

1. **Public specification only:** Every operator, network stage, and equation
   was authored from scratch in safe Rust using only the public paper
   (`arXiv:2512.08564v4`, Section 2.3 and Appendix C–D) and standard
   mathematical/Rust documentation.
2. **Strict code isolation (zero reference-code access):** The implementer had
   no access to any external or upstream reference source code and worked
   exclusively inside an isolated implementation workspace.
3. **Blind-evaluator verification:** A separate blind reviewer/evaluator held
   reference code, comparison weights, and held-out images behind a wall. Only
   neutral interface contracts (tensor names, shapes, scalar config keys) and
   aggregate black-box output-similarity results crossed the boundary; no
   implementation code or code snippets flowed from the reference side.
4. **No bundled weights or third-party assets:** This repository contains zero
   trained weights, checkpoints, or held-out evaluation images. At runtime the
   library strictly loads caller-supplied parameters via `ParameterStore`.
5. **Independent architecture & optimizations:** The SIMD kernels, memory
   layouts, `rayon` work-stealing parallelism, zero-retraining `LtmQuality`
   (`Exact` / `Balanced` / `Fast`) execution paths, modular `StyleControls`,
   and `.cube` 3D LUT support are original Rust designs scoped strictly under
   `dev/zentone-neural/` (`publish = false`, zero changes to shipping `zentone`).

## Milestone 1: Local Tone-Mapping (LTM) Renderer

### CLI Contract

```text
zentone-neural render WIDTH HEIGHT GRID_WIDTH GRID_HEIGHT GRID_DEPTH
```

Reads four exact little-endian IEEE 754 `f32` tensors sequentially from `stdin`:

1. `gain_rgb`: `(HEIGHT, WIDTH, 3)` HWC linear RGB (`I_gain`)
2. `gtm_rgb`: `(HEIGHT, WIDTH, 3)` HWC linear RGB (`I_GTM`)
3. `guide`: `(HEIGHT, WIDTH)` HW guidance map (`G_guide`), normalized to `[-1, 1]`
4. `grid`: `(GRID_DEPTH, GRID_HEIGHT, GRID_WIDTH, 5)` coefficient volume (`M_LTM`),
   tuple order `(A, B, C, G, W_pre_sigmoid)`

Writes only `(HEIGHT, WIDTH, 3)` HWC little-endian `f32` linear RGB (`I_LTM`) to
`stdout`. Diagnostics go strictly to `stderr`.

### Equations Implemented (Section 2.3 & Appendix C.5)

1. Trilinear slicing of `M_LTM` using pixel `(x, y)` and guide `G_guide(y, x)` to
   obtain `(A, B, C, G, W')`.
2. Blend weight activation: `W = sigmoid(W') = 1 / (1 + exp(-W'))`.
3. Per-pixel local gain (Eq. 7): `X_LTM^(rho) = I_gain^(rho) * G`.
4. Tone-mapping curve (Eq. 5):
   `f_TM(x; a, b, c) = x^a / (x^a + (c * (1 - x))^b)`.
5. Global/local blend (Eq. 6):
   `I_LTM^(rho) = (1 - W) * I_GTM^(rho) + W * f_TM(X_LTM^(rho); A, B, C)`.

### Ambiguous Boundary Conventions & Chosen Interpretations

The public paper specifies the functional form and `G_guide in [-1, 1]` (via `Tanh`)
but leaves several implementation boundary details underspecified:

1. **Trilinear grid coordinate alignment (`align_corners` & spatial sampling):**
   - *Chosen interpretation:* Endpoint-aligned (`align_corners=True`) with
     `linspace(-1, 1)` spatial coordinates and border clamping:
     - `gx = x * (GRID_WIDTH - 1) / (WIDTH - 1)` (center `0.5 * (GRID_WIDTH - 1)` when `WIDTH == 1`)
     - `gy = y * (GRID_HEIGHT - 1) / (HEIGHT - 1)` (center `0.5 * (GRID_HEIGHT - 1)` when `HEIGHT == 1`)
     - `gd = ((clamp(guide, -1, 1) + 1) * 0.5) * (GRID_DEPTH - 1)`
   - *Rationale:* Maps `G_guide = -1` and `+1` directly to depth slices `0` and
     `GRID_DEPTH - 1` without dead zones or border attenuation, maps image corners
     to grid corners, and preserves exact grid nodes when `WIDTH == GRID_WIDTH`
     and `HEIGHT == GRID_HEIGHT`.

2. **Input domain clamping and numerical stabilization in `f_TM`:**
   - Clamp `X_LTM` to `[0.0, 1.0]` and `C` to `>= 0.0`, evaluate exact Eq. (5) in
     `f64` with exact limits `f_TM(0) = 0` (`a > 0`) and `f_TM(1) = 1` (`b > 0`),
     falling back to the mathematically identical
     `sigmoid(a * ln(x) - b * ln(c * (1 - x)))` if `x^a + (c * (1 - x))^b` underflows
     or overflows.

3. **Order of slicing vs `W` sigmoid:**
   - Trilinearly sample `W'_LTM` from `M_LTM` first, then apply sigmoid to obtain
     `W_LTM`.

4. **Output clamping:**
   - Equation (6) is a convex combination of `I_GTM` and `f_TM(...) in [0, 1]`. No
     post-blend clamp is applied.

## Milestone 2: Learned Local Tone-Mapping Predictor (`D_LTM`)

### CLI Contract

```text
zentone-neural ltm-predict WIDTH HEIGHT WEIGHTS_PATH [--threads N] [--quality exact|balanced|fast]
```

- `WEIGHTS_PATH`: directory containing `manifest.tsv`
  (`name<TAB>shape<TAB>offset_f32<TAB>length_f32`) and `parameters.f32`
  (concatenated little-endian `f32` buffer), plus optional `metadata.tsv` /
  `metadata.json` scalar overrides.
- `stdin`: `gain_rgb (H, W, 3)` followed by `gtm_rgb (H, W, 3)` (LE `f32`).
- `stdout`: `guide (H, W)` then `grid (D, H_g, W_g, 5)` in `(A, B, C, G, W_pre_sigmoid)`
  order, then `ltm_rgb (H, W, 3)` (LE `f32`).
- Diagnostics go strictly to `stderr`.

### Implementation Summary

- Pure-Rust `#![forbid(unsafe_code)]` NN primitives (`src/nn.rs`): planar `CHW`
  tensors, reflect/zero-padded `Conv2d` (1x1, depthwise, dilated, general),
  `GroupNorm`, `MBConv`, Coordinate Attention (`CA`), `LeakyReLU`, `Softplus`,
  `Tanh`, `Sigmoid`, bilinear resize, unpadded floor `AvgPool2d`, and
  `AdaptiveAvgPool2d`.
- Validated caller-supplied checkpoint store (`src/checkpoint.rs`): verifies exact
  shapes, buffer bounds, duplicates, and parameter finiteness; binds reusable
  `LtmModel` once and reuses `LtmWorkspace` buffers across calls with cooperative
  cancellation hooks.
- Preserves the frozen Milestone 1 `render` subcommand and exact-equation tests
  unchanged.

## Milestone 3: Complete Style #0 Photofinishing Pipeline

### CLI Contract

```text
zentone-neural photofinish WIDTH HEIGHT WEIGHTS_PATH [--threads N] [--quality exact|balanced|fast] [--look NAME] [--strength F] [--exposure-ev EV] [--ltm-strength F] [--chroma-strength F] [--saturation F] [--warmth F] [--tint F] [--gamma-scale F] [--gamma-override G] [--cube-lut PATH]
```

- `stdin`: one HWC little-endian `f32` linear-sRGB image `(HEIGHT, WIDTH, 3)`.
- `stdout`: one HWC little-endian `f32` display sRGB image `(HEIGHT, WIDTH, 3)`.
- Pipeline stages (`207,224` total parameters, zero external runtime or accelerator):
  1. `D_gain` (`128x128` -> `d_g in [0.25, 4.0]`)
  2. `D_GTM` (`128x128` -> `(a, b, c)` -> `f_TM`)
  3. `D_LTM` (multi-scale `s4/s2/s1` guidance + `384x384` -> `64x64x18x5` grid + trilinear slicing & blend)
  4. `D_chroma` (BT.709 YCbCr -> `128x128` -> 24x24 Gaussian CbCr histogram + luminance gate -> residual 2D LuT + `base_lut` -> bilinear lookup -> inverse BT.709 clipped `[0, 1]`)
  5. `D_gamma` (`128x128` -> `gamma in [1.2, 3.0]` -> `x^(1/gamma)`)

## Quality & Speed Modes (`LtmQuality`)

All three modes use the caller's exact frozen Style #0 weights with zero
retraining, preserve `#![forbid(unsafe_code)]`, and guarantee **100% bit-exact**
agreement across thread counts (`1T == 4T == 12T`, packed and strided) and
across SIMD tiers (`v4x == v3 == neon == wasm128 == scalar`):

1. **`LtmQuality::Exact` (`--quality exact`, default):**
   - Full-resolution `FP32` multi-scale guidance (`s4`, `s2`, `s1`) with algebraic
     bind-time `conv4 -> fuse_conv0` folding and strip-fused `s1.conv1..3 + fuse_conv0/1 + Tanh`
     in 36-row strips with exact boundary halos.
   - Overlaps independent LTM DAG branches (`s1_prefix || s2 || (s4 -> grid_predictor)`)
     via work-stealing `rayon::in_place_scope` (sequential when built without `rayon`).
2. **`LtmQuality::Balanced` (`--quality balanced`):**
   - Affine bilinear-pullback `fuse_conv0` pre-commutation at native `s4` (`1/4`)
     and `s2` (`1/2`) scales + edge-adaptive `24x128` tiled sparse full-resolution
     `s1` (`T = 0.02`, falling back to `H/2` on smooth tiles) + safe INT8 VNNI
     (`u8 x i8 -> i32`, `_mm512_dpbusd_epi32` with bit-exact scalar fallback) on
     guidance branch tails. `grid_predictor` stays `FP32`.
   - Imperceptible perceptual delta (`butter3norm 0.23–0.53` across natural photos
     and edge stress tests, well below `1.0`) at `~2x` higher speed.
3. **`LtmQuality::Fast` (`--quality fast`):**
   - Native `s4` (`1/4`) and `s2` (`1/2`) branches + half-resolution `s1` with
     INT8 VNNI tails + O(1) separable Fast Guided Filter (`r = 2, eps = 1e-3`)
     edge-preserving upsampling guided by full-resolution luminance.
   - Cuts peak RAM nearly in half (`~422–545 MiB` at 2K) and reaches `~146 ms`
     on 12 threads.
4. **Global-only bypass (`--ltm-strength 0.0`):**
   - Skips `D_LTM` completely and runs `D_gain + D_GTM + D_chroma + D_gamma` in
     `~24.8 ms` at 2K on 12 threads.

Tiny images (`< 8x8`) fall back automatically to `LtmQuality::Exact`.

## Modular Style Controls & `.cube` 3D LUTs (`src/style.rs`)

- `StyleControls` + 8 built-in `LookPreset`s (`style0`, `natural`, `vivid`,
  `warm-film`, `cool-cinema`, `monochrome`, `high-key`, `low-key`) compose
  directly into `D_gain`, `D_LTM` blend, `D_chroma`'s `24x24` CbCr LUT, and
  `D_gamma`.
- `CubeLut3d` parses standard `.cube` 3D LUT files and applies tetrahedral
  interpolation in display sRGB (`1T == NT` bit-exact).
- `StyleControls::default()` is 0-bit identical to frozen Style #0.

## Architecture & Production API

- **SIMD & math stack (`src/nn_kernels.rs`):** Width-generic `define_kernels!`
  (`k4` `f32x4`, `k8` `f32x8`, `k16` `f32x16`) dispatched via `archmage`
  (`#[attune]` / `attuned!`) + `magetypes` + `magemath` (`Portability::BitExact`),
  direct `3x3` convolution with quad-major packing and `IC_BLOCK = 16` channel
  blocking, and zero exposure of SIMD internals in the public API.
- **Validated strided RGB views (`src/image.rs`):** `RgbImageRef` and
  `RgbImageMut` with checked overflow/stride bounds (`ImageError`);
  `PhotofinishModel::run_strided` writes directly to strided outputs without
  reading or modifying row padding.
- **Parallelism (`src/parallel.rs`):** Enabled by default via the `rayon` feature
  (`rayon 1.12`, `rayon::in_place_scope`). Cooperates cleanly inside caller-owned
  `ThreadPool::install(...)` pools (`threads = 0` queries `rayon::current_num_threads()`)
  with zero per-stage OS thread spawning (`512x384` 12T: `87.1 ms` Exact, `68.0 ms`
  Balanced, `55.1 ms` Fast). Disable via `--no-default-features` for single-threaded /
  WASM builds with zero OS-thread dependencies.
- **Configuration, errors & resource guards (`src/config.rs`, `src/image.rs`):**
  - All public enums, configs, and output structs are `#[non_exhaustive]` with
    private fields and getter/setter APIs (`ModelConfig`, `ResourceEstimate`,
    `ResourceLimits`, `RenderDimensions`, `LtmPrediction`/`Ref`,
    `PhotofinishOutput`/`Ref`/`Summary`); internal NN layers (`mod nn`) and
    SIMD crates (`archmage`/`magetypes`/`magemath`) are never exposed publicly.
  - All fallible public APIs return `whereat::At<Error>` with source-location
    traces (`define_at_crate_info!`, typed `ConfigError`, zero trace loss) and
    fallible `bytemuck::allocation` workspace resizing (`OutOfMemory` instead
    of OOM panics).
  - `estimate_resources()` returns `ResourceEstimate` (peak workspace bytes,
    output bytes, MACs), `ResourceLimits` enforces `max_pixels`,
    `max_workspace_bytes`, and `threads`, and execution accepts `&dyn how_far::Pulse`
    with weighted `Stages` reporting (`gain`/`gtm`/`ltm`/`chroma`/`gamma`, with
    `ltm` cleanly skipped when `ltm_strength == 0.0`) and `AsStopReason`
    (`Cancelled` / `TimedOut`).

## Same-Host 2K (`1536x2048`) Measurements (`--release`, 12C/24T)

Perceptual fidelity measured on linear `f32` (`sRGB -> linear`) outputs with
`butteraugli 0.9.3` (`butter3norm` 3-norm, lower is better, `< 1.0` imperceptible)
and `fast-ssim2 0.9.1` (`ssim2`, higher is better) against `LtmQuality::Exact`:

| Mode (`1536x2048` 2K) | Warm `1T / 4T / 12T` (`photo2k`) | Cold CLI `1T / 12T` (RSS) | `butter3norm` / `ssim2` (`real2k_0..2`) |
|---|---:|---:|---|
| **`Exact`** (default) | **2,061 / 662 / 359 ms** | 2.34 s / 0.59 s (`622–1,034 MiB`) | ref (`0.0000` / `100.00`) |
| **`Balanced`** | **804 / 268 / 185 ms** | 1.03 s / 0.40 s (`598–768 MiB`) | **0.344 / 0.240 / 0.372** (`93.71 / 91.56 / 92.37`) |
| **`Fast`** | **574 / 241 / 146 ms** | 0.74 s / 0.31 s (`422–545 MiB`) | **2.095 / 1.111 / 1.391** (`76.34 / 80.32 / 75.05`) |
| **Global-only** (`--ltm-strength 0.0`) | **— / — / 24.8 ms** | — | global `D_GTM + D_chroma + D_gamma` only |

- **Synthetic stress scenes (`smooth2k / photo2k / edge2k`):**
  - `Balanced`: `butter3norm 0.232 / 0.290 / 0.528`, `ssim2 94.70 / 89.64 / 91.12` (`12T 229.5 / 184.9 / 194.7 ms`).
  - `Fast`: `butter3norm 0.724 / 0.985 / 1.960`, `ssim2 90.21 / 83.01 / 76.71` (`12T 147.9 / 145.8 / 146.9 ms`).
- **Cross-tier & cross-thread parity:** `v4x == v3 == scalar` and `1T == 12T`
  (packed and strided) agree **100% bit for bit** in every mode.
- **Cross-implementation 8-bit check (exact mode):** On 18 held-out 512 px
  frames, 293 of 3,545,088 pixels differed by at most 1/255 code level; on the
  2048 px witness, 238 of 3,145,728 pixels differed by 1/255.
