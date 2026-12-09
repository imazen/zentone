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

HDR-to-SDR tone-mapping curves and a linear-light ISO 21496-1 / Ultra HDR gain-map splitter for safe Rust.

zentone is a minimal curve library: it provides SIMD-accelerated HDR→SDR tone-mapping curves and plugs directly into [`zenpixels-convert`](https://lib.rs/crates/zenpixels-convert) (`ToneMapper` DI) for pixel formats, bit depths (`u8`/`u16`/`f16`/`f32`), channel layouts (`RGB`/`RGBA`/`BGRA`), transfer functions (PQ/HLG/sRGB/ICC), primary conversion, and OKLch gamut compression.

## Quick start

```toml
[dependencies]
zentone = "0.3"
```

Or `cargo add zentone`.

## Upgrading from 0.2

In 0.3.0, zentone unconditionally implements `zenpixels_convert::ToneMapper` on all core curves and drops everything that duplicated [`zenpixels-convert`](https://lib.rs/crates/zenpixels-convert) and [`linear-srgb`](https://lib.rs/crates/linear-srgb): the `pipeline`, `gamut`, `hlg`, and `sdr_hdr` modules, `TonemapScratch`, the `gainmap` PQ/HLG row/buffer wrappers, the opt-in `zenpixels`/`zenpixels-convert` feature flags, and the deprecated Reinhard curve family. APIs under `experimental` remain semver-unstable.

## Examples

Full-format composition via `zenpixels-convert` (`u8`/`u16`/`f16`/`f32`, `RGB`/`RGBA`/`BGRA`, PQ/HLG/sRGB/ICC, BT.2020/P3/BT.709):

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

A per-pixel curve, no setup:

```rust
use zentone::{AgxLook, ToneMap, ToneMapCurve};

let sdr = ToneMapCurve::Agx(AgxLook::Default).map_rgb([2.5, 1.8, 0.4]);
```

A stateful, display-aware curve constructed once and applied to linear-light rows:

```rust
use zentone::{Bt2408Tonemapper, ToneMap};

let tm = Bt2408Tonemapper::new(4000.0, 1000.0); // content peak, display peak (nits)
let mut row = vec![0.3_f32, 0.5, 0.2, 0.7, 0.1, 0.9];
tm.map_row(&mut row, 3); // 3 = RGB, 4 = RGBA (alpha preserved)
```

`map_row` rewrites interleaved **linear-light** `f32` in place to linear SDR (`channels` must be `3` or `4`, and row length a multiple of `channels`).

ISO 21496-1 / Ultra HDR linear-light gain-map splitter — round-trippable HDR ↔ (SDR, `log2` gain):

```rust
use zentone::{HableFilmic, LumaGainMapSplitter, SplitConfig, SplitStats};

let splitter = LumaGainMapSplitter::new(HableFilmic::new(), SplitConfig::default());
let hdr = vec![0.5_f32, 1.2, 0.3]; // one interleaved RGB pixel, linear light
let mut sdr_out = vec![0.0_f32; 3];
let mut gain_out = vec![0.0_f32; 1];
let mut stats = SplitStats::default();
splitter.split_row(&hdr, &mut sdr_out, &mut gain_out, 3, &mut stats);
```

The splitter emits raw `f32` `log2` gain; transfer decoding, primary conversion, and container/`u8` quantization live in [`zenpixels-convert`](https://lib.rs/crates/zenpixels-convert) and [`linear-srgb`](https://lib.rs/crates/linear-srgb).

## API tiers

- **`zenpixels-convert` DI (recommended for images).** Every core curve (`Bt2408Tonemapper`, `Bt2446B`, `Bt2446C`, `CompiledFilmicSpline`, `ToneMapCurve`) plus pipeline-managed descriptors (`Bt2408PipelineManaged`, `Bt2446BPipelineManaged`, `Bt2446CPipelineManaged`) implements `zenpixels_convert::ToneMapper` and plugs into `ConvertPolicy::with_tone_mapper(...)` / `RowPlan` / `PixelPlan`.
- **Direct strip / row SIMD.** `ToneMap::map_strip_simd` and `ToneMap::map_row` operate directly on linear-light `&mut [[f32; 3]]` / `&mut [f32]` with SIMD overrides on `Bt2408Tonemapper`, `Bt2446B`, `Bt2446C`, `CompiledFilmicSpline`, and `ToneMapCurve`.
- **Per-pixel reference.** `ToneMap::map_rgb` and the scalar curve functions in `curves` (`filmic_narkowicz`, `hable_filmic`, `aces_ap1`, `agx_tonemap`, `bt2390_tonemap`, `mobius_tonemap`). Suitable for one-off use and cross-checks.
- **Gain-map splitter (`gainmap`).** `LumaGainMapSplitter`, `LumaToneMap`, `SplitConfig`, `SplitStats`, plus `Bt2408Yrgb`, `HableFilmic`, `LumaFn`, and direct `LumaToneMap` impls on `Bt2446B`, `Bt2446C`, and `CompiledFilmicSpline`.
- **Experimental (`experimental` feature).** `experimental::Aces2OutputTransform` (ACES 2.0 Output Transform — Hellwig JMh tonescale, chroma and gamut compression, forward + inverse, parity-tested against OpenColorIO's built-ins, with an eight-lane SIMD strip kernel), `experimental::Aces2DisplayTransform`, `experimental::aces` (ACEScct / ACEScc, ASC CDL, ACES 1.3 Reference Gamut Compression), `experimental::AdaptiveTonemapper`, `experimental::StreamingTonemapper`, `experimental::ProfileToneCurve`, `experimental::detect::detect_standard`. Feature-gated, semver-unstable.

## Curves

| Family | Members |
|---|---|
| Stateless `ToneMapCurve` | `Narkowicz`, `HableFilmic`, `AcesAp1`, `Agx(AgxLook::{Default, Punchy, Golden})`, `Bt2390 { source_peak, target_peak }`, `Mobius { source_peak, knee }` (libplacebo's `mobius()`), `Clamp` |
| ITU broadcast standards | `Bt2408Tonemapper` (ITU-R BT.2390-12 §5.4.1 / BT.2408-8 Annex 5 PQ-domain Hermite EETF in `Ictcp`, `MaxRgb`, `Yrgb`, or `Rgb`), `Bt2446B`, `Bt2446C`, plus `::pipeline_managed()` descriptors. Method A lives in [`zenpixels_convert::hdr::Bt2446A`](https://lib.rs/crates/zenpixels-convert) — the canonical production-best HDR→SDR curve. |
| Filmic spline | `CompiledFilmicSpline` + `FilmicSplineConfig` (darktable/Blender rational spline with toe/linear/shoulder regions and per-pixel highlight desaturation) |
| Luma curves for the splitter | `Bt2408Yrgb`, `HableFilmic`, `LumaFn`, and `Bt2446B` / `Bt2446C` / `CompiledFilmicSpline` (direct `LumaToneMap` impls) |

Curves that need RGB→Y weights take them at construction. Use `LUMA_BT709`, `LUMA_BT2020`, or `LUMA_P3` from the crate root, picking the constant that matches the input primaries.

## Architecture

SIMD dispatch goes through [`archmage`](https://docs.rs/archmage) and [`magetypes`](https://docs.rs/magetypes). The `#[archmage::magetypes(...)]` macro generates per-tier kernels (AVX-512 → AVX2 → SSE4.2 → NEON → WASM-SIMD → scalar) from a single source body and dispatches at runtime via CPU capability tokens.

`#![forbid(unsafe_code)]`. `no_std + alloc` is supported by default; `std` is opt-in for ergonomics. Tested on `thumbv7em-none-eabihf` for `no_std` integrity.

## Features

- `std` (default) — passes through to `linear-srgb`, `zenpixels-convert`, `archmage`, and `magetypes`.
- `avx512` (default) — gates the AVX-512 (`v4`) magetypes tier in `archmage` and `magetypes`. Disable to fall back to AVX2 as the top tier.
- `experimental` — opt-in. Adds `Aces2OutputTransform`, `Aces2DisplayTransform`, `aces` (ACEScct/ACEScc, ASC CDL, ACES 1.3 RGC), `AdaptiveTonemapper`, `StreamingTonemapper`, `ProfileToneCurve`, and `detect_standard`. APIs may change without semver bumps until stabilized.

## Compatibility

- **MSRV:** Rust 1.89, 2024 edition.
- **CI:** Linux x86_64, Windows ARM64 (`windows-11-arm`), macOS Apple Silicon, i686-unknown-linux-gnu (via `cross`), `wasm32-wasip1` (unit tests under wasmtime), `wasm32-unknown-unknown` (build check), `thumbv7em-none-eabihf` (no_std build check).

## Reference parity

Curves that claim a standard name are validated against their reference implementation. Golden CSVs from standalone C++ extractions live under `reference-checks/golden/`; property tests in `tests/exhaustive_properties.rs` verify monotonicity, finite output, alpha preservation, and channel-count consistency across a 14×14×14 grid for all stateless curve configurations.

## Scope

- **Pixel formats, transfers, primaries, and gamut mapping live in [`zenpixels-convert`](https://lib.rs/crates/zenpixels-convert) and [`linear-srgb`](https://lib.rs/crates/linear-srgb).** Plug any zentone curve into `RowPlan` / `PixelPlan` for `u8`/`u16`/`f16`/`f32`, `RGB`/`RGBA`/`BGRA`, PQ/HLG/sRGB/ICC, and OKLch gamut compression.
- **Gain-map container handling.** zentone produces and consumes raw `f32` `log2` gain; ISO 21496-1 / Ultra HDR container math (MPF, XMP, gamma encoding, `u8` quantization) lives in [`zenpixels-convert`](https://lib.rs/crates/zenpixels-convert) / [`ultrahdr-core`](https://lib.rs/crates/ultrahdr-core).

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
