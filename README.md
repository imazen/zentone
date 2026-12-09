# <img src="https://raw.githubusercontent.com/imazen/zentone/main/assets/icon.svg" width="32" height="32" align="absmiddle" alt=""> zentone

<!-- crates.io:skip-start -->
[![crates.io](https://img.shields.io/crates/v/zentone?style=flat-square)](https://crates.io/crates/zentone)
[![docs.rs](https://img.shields.io/docsrs/zentone/latest?style=flat-square)](https://docs.rs/zentone/latest/zentone/)
[![deps.rs](https://deps.rs/crate/zentone/latest/status.svg?style=flat-square)](https://deps.rs/crate/zentone)
[![MSRV](https://img.shields.io/badge/MSRV-1.89-52525b?style=flat-square)](https://github.com/imazen/zentone/blob/main/Cargo.toml)
[![crates.io downloads](https://img.shields.io/crates/d/zentone?style=flat-square)](https://crates.io/crates/zentone)
<!-- crates.io:skip-end -->

<a href="#license--support">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://www.imazen.io/badges/zentone-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://www.imazen.io/badges/zentone-light.svg">
    <img alt="Imazen-Supported zentone spec plate" src="https://www.imazen.io/badges/zentone.svg">
  </picture>
</a>

HDR-to-SDR tone-mapping curves and an ISO 21496-1 / Ultra HDR gain-map splitter for linear-light RGB images.

zentone is a curve library rather than a full color pipeline: it maps linear-light `f32` HDR values to linear SDR and pairs with [`linear-srgb`](https://lib.rs/crates/linear-srgb) and [`zenpixels-convert`](https://lib.rs/crates/zenpixels-convert) for transfer functions, primaries, and ICC handling.

## Quick start

```toml
[dependencies]
zentone = "0.2"
```

Or `cargo add zentone`.

## Upgrading from 0.1

In 0.2.0, `Bt2446A` graduated to [`zenpixels-convert`](https://lib.rs/crates/zenpixels-convert) (where it composes with primary conversion and OKLch soft compression), the bundled `HdrToSdr` wrapper was removed in favor of that pipeline, and the channel-independent Reinhard family was deprecated. APIs under `experimental` remain semver-unstable.

## Examples

A per-pixel curve, no setup:

```rust
use zentone::{AgxLook, ToneMap, ToneMapCurve};

let sdr = ToneMapCurve::Agx(AgxLook::Default).map_rgb([2.5, 1.8, 0.4]);
```

A stateful, display-aware curve constructed once and applied to many rows:

```rust
use zentone::{Bt2408Tonemapper, ToneMap};

let tm = Bt2408Tonemapper::new(4000.0, 1000.0); // content peak, display peak (nits)
let mut row = vec![0.3_f32, 0.5, 0.2, 0.7, 0.1, 0.9];
tm.map_row(&mut row, 3); // 3 = RGB, 4 = RGBA (alpha preserved)
```

`map_row` rewrites interleaved **linear-light** f32 in place to linear SDR. `channels` is a `u8` that must be 3 or 4 (any other value panics), and the row length must be a multiple of it. Output is mostly `[0, 1]`, though some unclamped curves slightly exceed it — the sRGB OETF and 8-bit quantization live in [`linear-srgb`](https://lib.rs/crates/linear-srgb), or use the fused `pipeline` kernels below for direct sRGB-`u8` output.

Fused SIMD strip pipeline — PQ EOTF → tone map → BT.2020→BT.709 → soft clip → sRGB OETF:

```rust
use zentone::{Bt2408Tonemapper, TonemapScratch, pipeline::tonemap_pq_to_srgb8_row_simd};

let tm = Bt2408Tonemapper::new(4000.0, 1000.0);
let mut scratch = TonemapScratch::new();          // amortizes per-thread; default 4096-px chunk
let pq = vec![[0.58_f32, 0.58, 0.58]; 1024];      // PQ-encoded BT.2020 RGB
let mut srgb_out = vec![[0u8; 3]; 1024];
tonemap_pq_to_srgb8_row_simd(&mut scratch, &pq, &mut srgb_out, &tm);
```

`TonemapScratch` owns the per-chunk intermediates, caps working-set memory at `chunk_size` pixels regardless of strip length, and makes the pipelines allocation-free per call. One scratch per worker thread or video stream.

Arbitrary input/output formats, bit depths (`u8`/`u16`/`f16`/`f32`), channel layouts (`RGB`/`RGBA`/`BGRA`), transfers (PQ/HLG/sRGB/ICC), and primaries via the opt-in `zenpixels-convert` feature:

```rust
use std::sync::Arc;
use zenpixels::{DiffuseWhite, Nits, PixelFormat};
use zenpixels_convert::{ConvertPolicy, RowPlan};
use zentone::Bt2408Tonemapper;

let policy = ConvertPolicy::display_sdr(
    DiffuseWhite::BT2408,
    Nits::new_positive_or_panic(203.0),
)
.with_tone_mapper(Arc::new(Bt2408Tonemapper::pipeline_managed()));

let plan = RowPlan::build(
    PixelFormat::RGB16_BT2100_PQ,
    PixelFormat::RGB8_SRGB,
    &policy,
    Some(Nits::new_positive_or_panic(1000.0)),
)?;
```

ISO 21496-1 / Ultra HDR gain-map splitter — round-trippable HDR ↔ (SDR, log2 gain):

```rust
use zentone::{HableFilmic, LumaGainMapSplitter, SplitConfig, SplitStats};

let splitter = LumaGainMapSplitter::new(HableFilmic::new(), SplitConfig::default());
let hdr = vec![0.5_f32, 1.2, 0.3]; // one interleaved RGB pixel, linear light
let mut sdr_out = vec![0.0_f32; 3];
let mut gain_out = vec![0.0_f32; 1];
let mut stats = SplitStats::default();
splitter.split_row(&hdr, &mut sdr_out, &mut gain_out, 3, &mut stats);
```

The splitter emits raw f32 log2 gain; u8 quantization and gamma encoding are the encoder's job. See the `gainmap` module docs for the full contract.

## API tiers

- **Hot path — strip / row SIMD.** `pipeline::tonemap_pq_*_row_simd`, `pipeline::tonemap_hlg_*_row_simd`, `gamut::apply_matrix_row_simd`, `gamut::soft_clip_row_simd`, `hlg::hlg_ootf_row_simd`, and the `ToneMap::map_strip_simd` trait method (with SIMD overrides on `Bt2408Tonemapper`, `Bt2446B`, `Bt2446C`, and `CompiledFilmicSpline`). Use these for any non-trivial workload.
- **Per-pixel reference.** `ToneMap::map_rgb`, the named-curve scalar functions in `curves` (`filmic_narkowicz`, `hable_filmic`, `aces_ap1`, `agx_tonemap`, `bt2390_tonemap`, …), `gamut::apply_matrix`, `gamut::soft_clip`. Suitable for one-off use, doctests, and cross-checks against external implementations. Don't put these in inner loops.
- **Stateful tonemappers.** `Bt2408Tonemapper`, `Bt2446B`, `Bt2446C`, `CompiledFilmicSpline`. Constructed once with `(content_peak_nits, display_peak_nits)` (or a `FilmicSplineConfig`); apply via the `ToneMap` trait. For BT.2446 Method A, use [`zenpixels_convert::hdr::Bt2446A`](https://lib.rs/crates/zenpixels-convert) — it graduated to the convert crate where it composes with CLL measurement and primary conversion.
- **Gain map splitter.** `LumaGainMapSplitter`, `LumaToneMap`, `SplitConfig`, `SplitStats`, plus the curve adapters `Bt2408Yrgb`, `ExtendedReinhardLuma`, `HableFilmic`, and the `LumaFn` closure wrapper.
- **Experimental.** `experimental::Aces2OutputTransform` (ACES 2.0 Output Transform — Hellwig JMh tonescale, chroma and gamut compression, forward + inverse, parity-tested against OpenColorIO's built-ins, with an eight-lane SIMD strip kernel), `experimental::Aces2DisplayTransform` (the `Output.Academy.*` presets: the rendering plus sRGB / BT.1886 / gamma / PQ / HLG / DCDM display encoding, D60-sim white scaling, ACES transform IDs), `experimental::aces` (ACEScct / ACEScc, ASC CDL, ACES 1.3 Reference Gamut Compression), `experimental::AdaptiveTonemapper` (LUT fitter from an HDR/SDR pair), `experimental::StreamingTonemapper` (single-pass spatially-local tonemap), `experimental::ProfileToneCurve` (DNG camera-profile tone curve), `experimental::detect::detect_standard`. Feature-gated, semver-unstable.

## Curves

| Family | Members |
|---|---|
| Stateless `ToneMapCurve` | `Narkowicz`, `HableFilmic`, `AcesAp1`, `Agx(AgxLook::{Default, Punchy, Golden})`, `Bt2390 { source_peak, target_peak }`, `Mobius { source_peak, knee }` (libplacebo's `mobius()`), `Clamp`. (The channel-independent `Reinhard`, `ExtendedReinhard`, `ReinhardJodie`, and `TunedReinhard` variants stay public for one more release but are queued for removal — they dispatch through the `#[deprecated]` + `#[doc(hidden)]` free functions `curves::reinhard_simple` / `reinhard_extended` / `reinhard_jodie`, superseded by `zenpixels_convert::hdr::Bt2446A` per the 2026-06-22 shootout.) |
| ITU broadcast standards | `Bt2408Tonemapper` (BT.2408 Annex 5 PQ-domain Hermite, YRGB, MaxRGB, or ICtCp), `Bt2446B` / `Bt2446C` (BT.2446 Methods B and C). Method A lives in [`zenpixels_convert::hdr::Bt2446A`](https://lib.rs/crates/zenpixels-convert) — the canonical home for the production-best HDR→SDR curve. |
| Filmic spline | `CompiledFilmicSpline` + `FilmicSplineConfig` (darktable/Blender rational spline with toe/linear/shoulder regions and per-pixel highlight desaturation) |
| Luma curves for the splitter | `Bt2408Yrgb`, `ExtendedReinhardLuma`, `HableFilmic` (also re-exported as a stateless `ToneMapCurve` variant), and any `Bt2446{B,C}` / `CompiledFilmicSpline` (they implement `LumaToneMap` directly) |

Curves that need RGB→Y weights take them at construction. Use `LUMA_BT709`, `LUMA_BT2020`, or `LUMA_P3` from the crate root, picking the constant that matches the input primaries.

## Utility modules

| Module | Contents |
|---|---|
| `gamut` | Six gamut conversion matrices (BT.709 ↔ BT.2020 ↔ Display P3), hue-preserving `soft_clip`, SIMD strip forms |
| `hlg` | HLG system gamma, OOTF and inverse OOTF (spec-correct and libultrahdr-compat variants), SIMD strip forms |
| `sdr_hdr` | Reference-white scaling (100 ↔ 203 nits), OOTF gamma adjustments per BT.2408 §5.1 |
| `pipeline` | Fused PQ/HLG → tone-map → BT.709 → soft-clip strip kernels, with optional sRGB-u8 output |
| `gainmap` | `LumaGainMapSplitter`, `LumaToneMap`, `SplitConfig`, `SplitStats`, plus adapters and PQ/HLG row helpers |

The six `gamut` matrices are public consts in the `gamut` module — `gamut::BT2020_TO_BT709`, `BT709_TO_BT2020`, `P3_TO_BT709`, `BT709_TO_P3`, `BT2020_TO_P3`, `P3_TO_BT2020` — applied with `gamut::apply_matrix` (one `[f32; 3]`), `gamut::apply_matrix_row` (interleaved, `channels: u8`), or `gamut::apply_matrix_row_simd` / `apply_matrix_row_simd_rgba` (a `&mut [[f32; 3]]` / `&mut [[f32; 4]]` strip). The common HDR step is `BT2020_TO_BT709`.

## Architecture

SIMD dispatch goes through [`archmage`](https://docs.rs/archmage) and [`magetypes`](https://docs.rs/magetypes). The `#[archmage::magetypes(...)]` macro generates per-tier kernels (AVX-512 → AVX2 → SSE4.2 → NEON → WASM-SIMD → scalar) from a single source body and dispatches at runtime via CPU capability tokens. Coverage varies per kernel — the simpler curves cover all six tiers; transcendental-using kernels (AgX log2/pow, BT.2390 Hermite) ship V3+NEON+WASM128+scalar.

`#![forbid(unsafe_code)]`. `no_std + alloc` is the default-supported configuration; `std` is opt-in for ergonomics in downstream consumers. Tested on `thumbv7em-none-eabihf` for `no_std` integrity.

## Features

- `std` (default) — passes through to `linear-srgb`, `archmage`, and `magetypes`.
- `avx512` (default) — gates the AVX-512 (`v4`) magetypes tier in `archmage` and `magetypes`. Disable to fall back to AVX2 as the top tier.
- `zenpixels` — opt-in. Adds `gainmap::normalized_linear_to_hlg_buffer`, streaming a `zenpixels::PixelView` row-by-row into a `BT.2100 HLG` `zenpixels::PixelBuf` (requires `zenpixels 0.6`).
- `zenpixels-convert` — opt-in (implies `zenpixels`). Implements `zenpixels_convert::ToneMapper` on `Bt2408Tonemapper`, `Bt2446B`, `Bt2446C`, `CompiledFilmicSpline`, `ToneMapCurve`, and pipeline-managed descriptors (`Bt2408PipelineManaged`, `Bt2446BPipelineManaged`, `Bt2446CPipelineManaged`) for full format/bit-depth/transfer/ICC composition via `RowPlan` / `PixelPlan`.
- `experimental` — opt-in. Adds `Aces2OutputTransform`, `Aces2DisplayTransform`, `aces` (ACEScct/ACEScc, ASC CDL, ACES 1.3 RGC), `AdaptiveTonemapper`, `StreamingTonemapper`, `ProfileToneCurve`, and `detect_standard`. Light test coverage; APIs may change without semver bumps until stabilized.

## Compatibility

- **MSRV:** Rust 1.89, 2024 edition.
- **CI:** Linux x86_64, Windows ARM64 (`windows-11-arm`), macOS Apple Silicon, i686-unknown-linux-gnu (via `cross`), `wasm32-wasip1` (unit tests under wasmtime), `wasm32-unknown-unknown` (build check), `thumbv7em-none-eabihf` (no_std build check).

## Reference parity

Curves that claim a standard name are validated against their reference implementation. Golden CSVs from standalone C++ extractions live under `reference-checks/golden/`; property tests in `tests/exhaustive_properties.rs` verify monotonicity, finite output, alpha preservation, and channel-count consistency across a 14×14×14 grid for all stateless curve configurations.

## Limitations

- **No transfer-function support beyond what the pipelines need.** sRGB / PQ / HLG decode and encode live in [`linear-srgb`](https://lib.rs/crates/linear-srgb). zentone's `pipeline` module composes them for the PQ→sRGB and HLG→sRGB cases; for other combinations, do the linearization yourself and feed linear-light f32 in.
- **No perceptual gamut mapping in the fused pipeline.** `pipeline` applies a hue-preserving `soft_clip` after the BT.2020→BT.709 matrix, which preserves channel ratios for out-of-gamut highlights. For OKLch perceptual gamut compression, plug any zentone curve into `zenpixels-convert` via the `zenpixels-convert` feature (and note `experimental::Aces2OutputTransform` expects AP0 input, not raw BT.2020).
- **Gain map encode/decode container handling.** zentone produces and consumes raw f32 log2 gain; ISO 21496-1 / Ultra HDR container math (MPF, XMP, gamma encoding, u8 quantization) lives in [`zenpixels-convert`](https://lib.rs/crates/zenpixels-convert) / [`ultrahdr-core`](https://lib.rs/crates/ultrahdr-core).
- **Pixel-format conversion lives in `zenpixels-convert`.** Core `zentone` operates on linear `&mut [f32]` / `&[[f32; 3]]`. Enable `features = ["zenpixels-convert"]` to plug any zentone curve into `RowPlan` / `PixelPlan` for `u8`/`u16`/`f16`/`f32`, `RGB`/`RGBA`/`BGRA`, ICC, PQ, and HLG buffers.

## Links

- Documentation: <https://docs.rs/zentone>
- Changelog: [`CHANGELOG.md`](https://github.com/imazen/zentone/blob/main/CHANGELOG.md)
- Repository: <https://github.com/imazen/zentone>

<!-- crates.io:skip-start -->
## Benchmarks

Microbenchmarks live in [`benches/`](https://github.com/imazen/zentone/tree/main/benches) (zenbench, criterion-compatible harness). Run them **without** `-C target-cpu=native` so the numbers reflect the runtime SIMD dispatch that ships:

```sh
cargo bench --bench tonemap_bench
cargo bench --bench pipeline_bench --features experimental
```

The curve set is empirically grounded. The 2026-06-22 audited HDR→SDR shootout — 76 gain-mapped imazen-26 samples × 20 curves × 4 peak-measurement methods, scored with ΔE2000 mean + per-image percentiles + OKLab Euclidean ΔE against the producer SDR base — is what crowned BT.2446 Method A as the production-best curve and drove the 0.2.0 Reinhard deprecation. Methodology and results are committed and reproducible from the file:

- [`shootout_2026-06-22_findings_v2.md`](https://github.com/imazen/zentone/blob/main/benchmarks/shootout_2026-06-22_findings_v2.md) — tail-aware HDR→SDR curve comparison
- [`softcompress_knee_findings_2026-06-23.md`](https://github.com/imazen/zentone/blob/main/benchmarks/softcompress_knee_findings_2026-06-23.md) — SoftCompress knee-default calibration sweep
- [`bt2446a_throughput_2026-06-20.md`](https://github.com/imazen/zentone/blob/main/benchmarks/bt2446a_throughput_2026-06-20.md) — SIMD strip-kernel throughput pass
<!-- crates.io:skip-end -->

## License & Support
**Imazen-Supported:** Tier 2 — Active Development · **API (Semver):** Evolving

Sustainably maintained by [Imazen](https://www.imazen.io). Our business, for the last 15 years, has been entirely focused on providing reliable OSS libraries, tools, and imaging servers to developers. Your support, through commercial licenses and support plans, enables this.

Dual-licensed under a [commercial permissive license](https://github.com/imazen/zentone/blob/main/LICENSE-COMMERCIAL) or [AGPL-3.0](https://github.com/imazen/zentone/blob/main/LICENSE-AGPL3):

- **Commercial permissive — All Products Pack ($1+):** For as little as $1 (startup/OSS tiers, sliding scale by org size, 40% off for charities), buy a permissive-style (Apache-ish) license to use **ALL** of our products — every `zen*` crate, [Imageflow](https://github.com/imazen/imageflow), and [ImageResizer](https://github.com/imazen/resizer) — in closed-source and SaaS projects with no source-sharing requirement. [Pricing & 60-day free trial →](https://www.imazen.io/pricing)
- **AGPL-3.0:** Free for open use; requires sharing source if you distribute or serve over a network/SaaS.

`AGPL-3.0-only OR LicenseRef-Imazen-Commercial`. Use under AGPL-3.0 (see [`LICENSE-AGPL3`](https://github.com/imazen/zentone/blob/main/LICENSE-AGPL3)) or a commercial license from Imazen (see [`LICENSE-COMMERCIAL`](https://github.com/imazen/zentone/blob/main/LICENSE-COMMERCIAL)).

## Part of the Imazen Ecosystem

| | |
|:--|:--|
| **Codecs** ¹ | [zenjpeg] · [zenpng] · [zenwebp] · [zengif] · [zenavif] · [zenjxl] · [zenjxl-decoder] · [jxl-encoder] · [zenbitmaps] · [zentiff] · [ultrahdr] |
| Internals & compression | [rav1d-safe] · [zenavif-parse] · [zenavif-serialize] · [zenav1-svt] · [zenflate] · [zenzstd] · [zenhash] |
| Processing & color | [zenresize] · [zenquant] · [zenblend] · [zenfilters] · [zensally] · **zentone** · [zenpixels] · [zenpixels-convert] · [linear-srgb] · [garb] · [zenyuv] · [lcms] |
| Pipeline, metrics & ML | [zenpipe] · [zencodec] · [zencodecs] · [zenlayout] · [zennode] · [zenwasm] · [zensim] · [zensim-regress] · [fast-ssim2] · [butteraugli] · [zenanalyze] · [zenpredict] · [zenpicker] · [zenanalyze-api] · [imazen-26] |
| Rust foundations | [archmage] · [magetypes] · [magemath] · [enough] · [how-far] · [how-far-really] · [whereat] · [zenbench] · [winarm-cpufeatures] · [cargo-copter] · [cargo-read] |
| Products & catalog | [Imageflow] ([.NET][imageflow-dotnet] · [Node][imageflow-node] · [Go][imageflow-go]) · [Imageflow Server] · [ImageResizer] (C#) · [All 80+ crates & support tiers](https://www.imazen.io/open-source) · [All Products Pack](https://www.imazen.io/pricing) |

<sub>¹ 100% safe, pure-Rust codecs</sub>

[Imazen Open Source](https://www.imazen.io/open-source) · [All Products Pack ($1+)](https://www.imazen.io/pricing) · [@imazen](https://github.com/imazen) · [@lilith](https://github.com/lilith) · [lib.rs/~lilith](https://lib.rs/~lilith)

[zenjpeg]: https://github.com/imazen/zenjpeg
[zenpng]: https://github.com/imazen/zenpng
[zenwebp]: https://github.com/imazen/zenwebp
[zengif]: https://github.com/imazen/zengif
[zenavif]: https://github.com/imazen/zenavif
[zenjxl]: https://github.com/imazen/zenjxl
[zenjxl-decoder]: https://github.com/imazen/zenjxl-decoder
[jxl-encoder]: https://github.com/imazen/jxl-encoder
[zenbitmaps]: https://github.com/imazen/zenbitmaps
[zentiff]: https://github.com/imazen/zenextras
[ultrahdr]: https://github.com/imazen/ultrahdr
[rav1d-safe]: https://github.com/imazen/rav1d-safe
[zenavif-parse]: https://github.com/imazen/zenavif
[zenavif-serialize]: https://github.com/imazen/zenavif
[zenav1-svt]: https://github.com/imazen/zenav1-svt
[zenflate]: https://github.com/imazen/zenflate
[zenzstd]: https://github.com/imazen/zenzstd
[zenhash]: https://github.com/imazen/zenhash
[zenresize]: https://github.com/imazen/zenresize
[zenquant]: https://github.com/imazen/zenquant
[zenblend]: https://github.com/imazen/zenblend
[zenfilters]: https://github.com/imazen/zenpipe
[zensally]: https://github.com/imazen/zensally
[zenpixels]: https://github.com/imazen/zenpixels
[zenpixels-convert]: https://github.com/imazen/zenpixels
[linear-srgb]: https://github.com/imazen/linear-srgb
[garb]: https://github.com/imazen/garb
[zenyuv]: https://github.com/imazen/zenjpeg
[lcms]: https://github.com/imazen/lcms
[zenpipe]: https://github.com/imazen/zenpipe
[zencodec]: https://github.com/imazen/zencodec
[zencodecs]: https://github.com/imazen/zenpipe
[zenlayout]: https://github.com/imazen/zenpipe
[zennode]: https://github.com/imazen/zennode
[zenwasm]: https://github.com/imazen/zenwasm
[zensim]: https://github.com/imazen/zensim
[zensim-regress]: https://github.com/imazen/zensim
[fast-ssim2]: https://github.com/imazen/fast-ssim2
[butteraugli]: https://github.com/imazen/butteraugli
[zenanalyze]: https://github.com/imazen/zenanalyze
[zenpredict]: https://github.com/imazen/zenanalyze
[zenpicker]: https://github.com/imazen/zenanalyze
[zenanalyze-api]: https://github.com/imazen/zenanalyze
[imazen-26]: https://github.com/imazen/imazen-26
[archmage]: https://github.com/imazen/archmage
[magetypes]: https://github.com/imazen/archmage
[magemath]: https://github.com/imazen/archmage
[enough]: https://github.com/imazen/enough
[how-far]: https://github.com/imazen/how-far
[how-far-really]: https://github.com/imazen/how-far
[whereat]: https://github.com/lilith/whereat
[zenbench]: https://github.com/imazen/zenbench
[winarm-cpufeatures]: https://github.com/imazen/winarm-cpufeatures
[cargo-copter]: https://github.com/imazen/cargo-copter
[cargo-read]: https://github.com/imazen/cargo-read
[Imageflow]: https://github.com/imazen/imageflow
[Imageflow Server]: https://github.com/imazen/imageflow-dotnet-server
[ImageResizer]: https://github.com/imazen/resizer
[imageflow-dotnet]: https://github.com/imazen/imageflow-dotnet
[imageflow-node]: https://github.com/imazen/imageflow-node
[imageflow-go]: https://github.com/imazen/imageflow-go
