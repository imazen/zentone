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

zentone is a minimal curve library: it provides SIMD-accelerated HDR→SDR tone-mapping curves with typed `Nits`, `Primaries`, and `DiffuseWhite` APIs, and plugs directly into [`zenpixels-convert`](https://lib.rs/crates/zenpixels-convert) (`ToneMapper` DI) for pixel formats, bit depths (`u8`/`u10`/`u16`/`f16`/`f32`), channel layouts (`RGB`/`RGBA`/`BGRA`), CICP / ICC color spaces, transfer functions (PQ/HLG/sRGB/Gamma), primary conversion, custom diffuse white, and OKLch gamut compression.

For HDR output, `AgxDisplay` adds highlight headroom for a specified display peak and diffuse white. Its BT.709 output is linear and reference-white relative. The output pipeline can then convert primaries and apply PQ or HLG.

**Included curves & features:** ITU-R BT.2390-12 / BT.2408-8 PQ-domain EETF (`Bt2408` / `Bt2390` in `ICtCp`, `MaxRgb`, `Yrgb`, and `Rgb` spaces, with optional black-level lift and `Bt2408::for_headroom`), ITU-R BT.2446 Method B (`Bt2446B`) and Method C (`Bt2446C`, invertible in nits), Möbius (`Mobius`, libplacebo parity), darktable/Blender filmic spline (`FilmicSpline`), Blender AgX (`Agx` with `Default`, `Punchy`, and `Golden` looks), ACES AP1 (`AcesAp1`), Hable filmic (`HableFilmic`), Narkowicz (`Narkowicz`), `Clamp`, and ISO 21496-1 / Ultra HDR luma gain-map splitting (`gainmap::LumaGainMapSplitter`). ITU-R BT.2446 Method A lives in `zenpixels-convert` (`bt2446a` feature). Enabling the opt-in `hagc` feature (default off) adds SMPTE ST 2094-50:2026 / ICC `'HAGC'` headroom-adaptive gain curves (`hagc::Metadata`, `hagc::HagcToneMap`) and the ISO 22028-5 Reference White Tone Mapping Operator (`hagc::Rwtmo`), all implementing both `ToneMap` and `zenpixels_convert::ToneMapper`. Enabling the opt-in `experimental` feature adds ACES 2.0 Output & Display Transforms (`Aces2OutputTransform`, `Aces2DisplayTransform`), ACEScct / ACEScc, ASC CDL, ACES 1.3 Reference Gamut Compression (`aces`), adaptive LUT fitting (`AdaptiveTonemapper`), single-pass streaming local tonemapping (`StreamingTonemapper`), DNG `ProfileToneCurve`, and curve detection (`detect`).

## Quick start

```toml
[dependencies]
zentone = "0.3"
# When composing full PQ/HLG + OKLch pipelines via zenpixels-convert::RowPlan:
# zenpixels-convert = { version = "0.6", features = ["hdr-transfers", "oklab"] }
```

Or `cargo add zentone`.

## Upgrading from 0.2

In 0.3.0, zentone unconditionally implements `zenpixels_convert::ToneMapper` on all core curves, switches peak/primary/diffuse-white APIs to typed `Nits`, `Primaries`, and `DiffuseWhite` (re-exported from `zenpixels`), unifies `Bt2408` (alias `Bt2390`), `Mobius`, and `FilmicSpline` as typed structs, moves `Error`/`Result` into `experimental` (with `whereat::At<Error>`), namespaces `gainmap::*` cleanly under `zentone::gainmap`, guarantees 0-bit-diff parity across `map_rgb` / `map_strip` / `map_rgba_strip` / `map_row` / `map_into`, and drops everything that duplicated [`zenpixels-convert`](https://lib.rs/crates/zenpixels-convert) and [`linear-srgb`](https://lib.rs/crates/linear-srgb): the `pipeline`, `gamut`, `hlg`, and `sdr_hdr` modules, `TonemapScratch`, the `gainmap` PQ/HLG row/buffer wrappers, the opt-in `zenpixels`/`zenpixels-convert` feature flags, and the deprecated Reinhard curve family. APIs under `experimental` remain semver-unstable.

## Common workflows

### 1. Whole-image HDR `PixelView` → SDR `PixelBuf` (recommended)

Use [`zenpixels-convert`](https://lib.rs/crates/zenpixels-convert)'s `PixelPlan::convert` (or `convert_into` for a caller-owned `PixelViewMut`). `zenpixels-convert` handles PQ/HLG/sRGB/ICC transfers, bit depths (`u8`/`u10`/`u16`/`f16`/`f32`), layouts (`RGB`/`RGBA`/`BGRA`), CICP primary conversion, peak handling, and OKLch gamut compression:

```rust
use std::sync::Arc;
use zenpixels::{DiffuseWhite, Nits, PeakSource, PixelBuf, PixelFormat};
use zenpixels_convert::{ConvertPolicy, PixelPlan};
use zentone::{Bt2408, EetfSpace};

let policy = ConvertPolicy::display_sdr(
    DiffuseWhite::BT2408,
    Nits::new_positive_or_panic(203.0),
)
.with_tone_mapper(Arc::new(
    Bt2408::pipeline_managed().with_space(EetfSpace::Ictcp),
));

// Explicit peak (or use `PixelPlan::convert` / `PeakSource::Measured` / `PeakSource::Declared`,
// or `PixelPlan::convert_into_with_peak` to write into a caller-owned `PixelViewMut`):
let sdr: PixelBuf = PixelPlan::convert_with_peak(
    &hdr_view, // borrowed zenpixels::PixelView<'_> (PQ, HLG, Display P3, BT.2020, …)
    PixelFormat::RGB8_SRGB,
    &policy,
    PeakSource::Fixed(Nits::new_positive_or_panic(1000.0)),
)?;
```

### 2. Streaming row-by-row HDR → SDR (`RowPlan`)

For codecs, servers, and low-RAM pipelines, build a `RowPlan` once and stream scanlines (use `RowPlan::build_with_pulse` for cooperative `how_far::Pulse` cancellation):

```rust
use std::sync::Arc;
use zenpixels::{DiffuseWhite, Nits, PixelFormat};
use zenpixels_convert::{ConvertPolicy, RowPlan};
use zentone::{DEFAULT_MOBIUS_KNEE, Mobius};

let policy = ConvertPolicy::display_sdr(
    DiffuseWhite::BT2408,
    Nits::new_positive_or_panic(203.0),
)
.with_tone_mapper(Arc::new(Mobius::pipeline_managed(DEFAULT_MOBIUS_KNEE)));

let plan = RowPlan::build(
    PixelFormat::RGB16_BT2100_PQ,
    PixelFormat::RGB8_SRGB,
    &policy,
    Some(Nits::new_positive_or_panic(1000.0)),
)?;
plan.convert_row(&pq_row_bytes, &mut srgb_row_bytes, width)?;
```

### 3. Custom `DiffuseWhite` (80 / 100 / 203 cd/m²)

Physical curves (`Bt2408`, `Bt2446B`, `Bt2446C`, `Mobius`) read the target peak directly from `ConvertPolicy::display_sdr(dw, target)`. Scene-referred curves (`ToneMapCurve`, `FilmicSpline`) anchor `1.0` to any custom `DiffuseWhite` via `.with_diffuse_white(dw)`:

```rust
use std::sync::Arc;
use zenpixels::{DiffuseWhite, Nits};
use zenpixels_convert::ConvertPolicy;
use zentone::{AgxLook, ToneMapCurve};

let dw = DiffuseWhite::new_or_panic(100.0);
let policy = ConvertPolicy::display_sdr(dw, Nits::new_positive_or_panic(100.0))
    .with_tone_mapper(Arc::new(
        ToneMapCurve::Agx(AgxLook::Default).with_diffuse_white(dw),
    ));
```

### 4. ISO 21496-1 / Ultra HDR gain-map splitting on `zenpixels` views

`LumaGainMapSplitter::split_view` reads primaries and row strides directly from `PixelView` / `PixelViewMut` / `PlaneViewMut` (`PlaneFormat::new(PlaneRole::Y, SampleType::F32)`), emits ISO 21496-1 `log2` gains + `SplitStats` bounds, and `apply_view_weighted` reconstructs HDR at any display headroom `weight ∈ [-1, 1]`:

```rust
use zenpixels::{PlaneFormat, PlaneRole, PlaneViewMut, Primaries, SampleType};
use zentone::gainmap::{LumaGainMapSplitter, SplitConfig, SplitStats};
use zentone::{Bt2408, Nits};

let splitter = LumaGainMapSplitter::new(
    Bt2408::new(
        Nits::new_positive_or_panic(1000.0),
        Nits::new_positive_or_panic(203.0),
    ),
    SplitConfig::new().with_primaries(Primaries::Bt2020),
);

let mut stats = SplitStats::default();
splitter.split_view(&hdr_view, &mut sdr_view_mut, &mut gain_plane_mut, &mut stats)?;
// Reconstruct for a display with 50% HDR headroom (or 1.0 for full HDR):
splitter.apply_view_weighted(&sdr_view, &gain_plane, &mut hdr_out_mut, 0.5)?;
```

The splitter emits raw `f32` `log2` gain; transfer decoding, primary conversion, and container/`u8` quantization live in [`zenpixels-convert`](https://lib.rs/crates/zenpixels-convert) and [`linear-srgb`](https://lib.rs/crates/linear-srgb).

### 5. Direct in-place linear-light `PixelViewMut` or typed strips

For custom renderers or pipelines that already hold decoded linear-light `f32` pixels (non-premultiplied RGB/RGBA), call `ToneMap::map_view_mut` on strided/cropped `PixelViewMut`s, or `ToneMap::map_strip(&mut [[f32; 3]])` / `map_rgba_strip(&mut [[f32; 4]])` directly:

```rust
use zentone::{Bt2408, EetfSpace, Nits, ToneMap};

let tm = Bt2408::new(
    Nits::new_positive_or_panic(4000.0),
    Nits::new_positive_or_panic(203.0),
)
.with_space(EetfSpace::Ictcp);

tm.map_view_mut(&mut linear_f32_view_mut)?;
// Or on a flat typed strip:
let mut strip = [[0.3_f32, 0.5, 0.2], [0.7, 0.1, 0.9]];
tm.map_strip(&mut strip);
```

## Choosing a curve

| Goal | Recommended curve |
|---|---|
| Match camera / phone ISP SDR | `zenpixels_convert::Bt2446A` (`bt2446a` feature) |
| Broadcast / reference HDR → SDR | `Bt2408` / `Bt2390` with `EetfSpace::Ictcp` (or `MaxRgb`) |
| Video player parity (mpv / libplacebo) | `Mobius::pipeline_managed(DEFAULT_MOBIUS_KNEE)` |
| Creative filmic roll-off | `ToneMapCurve::Agx(AgxLook::Default)` or `FilmicSpline::pipeline_managed()` |
| Exact invertible luminance curve | `Bt2446C` (`map_nits` / `unmap_nits`) |
| ISO 21496-1 / Ultra HDR gain map | `gainmap::LumaGainMapSplitter` over any `LumaToneMap` curve |

## API tiers

- **`zenpixels-convert` DI (recommended for images).** Every core curve (`Bt2408` / `Bt2390`, `Bt2446B`, `Bt2446C`, `Mobius`, `FilmicSpline`, `ToneMapCurve`, `AnchoredCurve`) plus pipeline-managed descriptors (`Bt2408PipelineManaged`, `Bt2446BPipelineManaged`, `Bt2446CPipelineManaged`, `MobiusPipelineManaged`, `FilmicSplinePipelineManaged`) implements `zenpixels_convert::ToneMapper` (whose prepared executor implements `StripMapper`) and plugs into `ConvertPolicy::with_tone_mapper(...)` / `PixelPlan` / `RowPlan`.
- **Direct linear-light `PixelViewMut` & strip SIMD.** `ToneMap::map_view_mut` validates linear `f32` RGB/RGBA views across arbitrary row strides; `ToneMap::map_strip`, `ToneMap::map_rgba_strip`, `ToneMap::map_row`, `ToneMap::map_into`, and `ToneMap::map_rgb` operate directly on linear-light `f32` pixels with bit-exact parity across all paths (`0` ULP difference between single-pixel, tail, full-strip, RGBA, and view calls).
- **Scalar reference functions (`curves`).** `filmic_narkowicz`, `hable_filmic`, `aces_ap1`, `agx_tonemap`, `bt2390_tonemap`, and `bt2390_tonemap_ext` for direct scalar use and cross-checks.
- **Gain-map splitter (`gainmap`).** `LumaGainMapSplitter` (`split_view`, `apply_view`, `apply_view_weighted`, `split_strip`, `apply_strip_weighted`, `split_row`, `apply_row`, `apply_row_weighted`), `LumaToneMap`, `SplitConfig`, `SplitStats`, and `LumaFn`, with direct `LumaToneMap` impls on `Bt2408`, `Bt2446B`, `Bt2446C`, `Mobius`, `FilmicSpline`, and `ToneMapCurve`.
- **Experimental (`experimental` feature).** `experimental::Aces2OutputTransform`, `experimental::Aces2DisplayTransform`, `experimental::aces` (ACEScct / ACEScc, ASC CDL, ACES 1.3 RGC), `experimental::AdaptiveTonemapper`, `experimental::StreamingTonemapper`, `experimental::ProfileToneCurve`, `experimental::detect::detect_standard`, and `experimental::{Error, Result}`. Feature-gated, semver-unstable.

## Curves

| Family | Members |
|---|---|
| ITU broadcast standards | `Bt2408` (alias `Bt2390`: ITU-R BT.2390-12 §5.4.1 / BT.2408-8 Annex 5 PQ-domain Hermite EETF in `Ictcp`, `MaxRgb`, `Yrgb`, or `Rgb` with optional `display_min`), `Bt2446B`, `Bt2446C`, plus `::pipeline_managed()` descriptors. Method A lives in [`zenpixels_convert::Bt2446A`](https://lib.rs/crates/zenpixels-convert) (`bt2446a` feature) — the canonical production-best HDR→SDR curve. |
| Display-referred Möbius | `Mobius` (libplacebo's `mobius()`, `DEFAULT_MOBIUS_KNEE = 0.30`) and `Mobius::pipeline_managed(knee)` |
| Filmic spline | `FilmicSpline` + `FilmicSplineConfig` + `FilmicSpline::pipeline_managed()` (darktable/Blender rational spline with toe/linear/shoulder regions, highlight desaturation, and custom `Primaries` + `DiffuseWhite`) |
| Scene-referred `ToneMapCurve` | `Narkowicz`, `HableFilmic`, `AcesAp1`, `Agx(AgxLook::{Default, Punchy, Golden})`, `Clamp`, plus `.with_diffuse_white(DiffuseWhite)` → `AnchoredCurve` |
| Gain-map splitter (`gainmap`) | `LumaGainMapSplitter` over any `LumaToneMap` (`Bt2408`, `Bt2446B`, `Bt2446C`, `Mobius`, `FilmicSpline`, `ToneMapCurve`, or `LumaFn`) |

Curves that use luminance weights take typed [`Primaries`] (`Primaries::Bt709`, `Primaries::DisplayP3`, `Primaries::Bt2020`, `Primaries::AdobeRgb`, etc. — re-exported from `zenpixels`).

## Architecture & Supply Chain

SIMD dispatch goes through [`archmage`](https://docs.rs/archmage) and [`magetypes`](https://docs.rs/magetypes). The `#[archmage::magetypes(...)]` macro generates per-tier kernels (AVX-512 → AVX2 → NEON → WASM-SIMD → scalar) from a single source body and dispatches at runtime via CPU capability tokens.

AgX uses Magemath for its logarithm and fixed powers.

Production dependencies: `zenpixels`, `zenpixels-convert`, `linear-srgb`, `archmage`, `magetypes`, `magemath`, `libm`, `how-far`, `whereat`.

`#![forbid(unsafe_code)]`. `no_std + alloc` is supported by default; `std` is opt-in for ergonomics. Tested on `thumbv7em-none-eabihf` for `no_std` integrity.

## Features

- `std` (default) — passes through to `linear-srgb`, `zenpixels`, `zenpixels-convert`, `archmage`, `magetypes`, `magemath`, and `whereat`.
- `avx512` (default) — enables the AVX-512 (`v4`) tier in the SIMD dependencies. Disable to fall back to AVX2 as the top tier.
- `custom-agx` — adds `AgxLook::Custom(AgxCustomLook)` with per-channel slope, offset, power, and saturation for SDR AgX and `AgxDisplay`.
- `tone-map-spaces` — adds RGB and Yrg selection for `RowPlan` and `PixelPlan`. Pass `ToneMapSpace::Yrg.with_mapper(mapper)` to `ConvertPolicy::with_tone_mapper` to map luminance while preserving chromaticity. Select RGB for the curve's built-in color rendering.
- `jzazbz` — adds JzAzBz to `ToneMapSpace`, using the perceptual conversions in `zenpixels-convert`.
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
