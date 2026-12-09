//! HDR → SDR tone mapping curves in safe Rust.
//!
//! zentone is a library of tone-mapping **curves** — the math that compresses
//! HDR luminance into an SDR display range. It is **not** a full color
//! management pipeline: linearization, primary conversion, OETF encoding, and
//! ICC handling live in [`linear-srgb`](https://docs.rs/linear-srgb) and
//! [`zenpixels-convert`](https://docs.rs/zenpixels-convert). Use zentone
//! when you have linear-light HDR samples and need to choose a curve.
//!
//! `no_std + alloc`, zero allocation in hot paths, SIMD-accelerated on
//! x86-64 (AVX2+FMA) with scalar fallback everywhere else.
//!
//! # API tiers
//!
//! The public surface splits into three tiers; pick by workload, not by
//! name recognition.
//!
//! - **Hot path — strip / row SIMD.** Use these for any non-trivial
//!   workload (a row, a strip, a whole image). Inputs are packed
//!   `&[[f32; 3]]` / `&[[f32; 4]]` / `&[[u8; 3]]` slices; kernels dispatch
//!   through [`archmage`](https://docs.rs/archmage) at runtime.
//!   Examples: [`pipeline::tonemap_pq_row_simd`],
//!   [`pipeline::tonemap_pq_rgba_row_simd`],
//!   [`pipeline::tonemap_hlg_row_simd`],
//!   [`pipeline::tonemap_pq_to_srgb8_row_simd`],
//!   [`gamut::apply_matrix_row_simd`], [`gamut::soft_clip_row_simd`],
//!   [`hlg::hlg_ootf_row_simd`], and the
//!   [`ToneMap::map_strip_simd`]
//!   trait method (with SIMD overrides on `Bt2408Tonemapper`,
//!   `Bt2446B`, `Bt2446C`, and [`CompiledFilmicSpline`]).
//! - **Reference / per-pixel.** [`ToneMap::map_rgb`], [`gamut::apply_matrix`],
//!   [`gamut::soft_clip`], [`hlg::hlg_ootf`], and the named-curve scalar
//!   functions in [`curves`] (`reinhard_simple`, `bt2390_tonemap`,
//!   `narkowicz_aces`, etc.). These are the parity surface — suitable for
//!   one-off use, doctests, and cross-checks against external reference
//!   implementations. Calls inside an inner loop should usually go through
//!   the row form instead.
//! - **Experimental.** Behind the `experimental` feature, semver-unstable.
//!   Covers the ACES 2.0 Output Transform, the streaming tonemapper, the
//!   adaptive LUT fitter, and the DNG `ProfileToneCurve`. APIs may change
//!   without semver bumps until stabilized.
//!
//! As of 0.2.0, the pipeline ships SIMD strip-form APIs only — the old
//! `&[f32]` + `channels: u8` forms are not present. See `CHANGELOG.md`
//! for the removal record.
//!
//! # What's in the box
//!
//! Curves come in four families. Each implements the [`ToneMap`] trait;
//! pick by use case, not by name.
//!
//! - **Classical, stateless** — [`ToneMapCurve`]: simple Reinhard
//!   (`x/(1+x)`), extended Reinhard with white point, Reinhard-Jodie,
//!   tuned Reinhard (display-aware nits), Narkowicz, Hable, ACES AP1,
//!   AgX (Blender) with [`Default`/`Punchy`/`Golden`](AgxLook) looks,
//!   BT.2390 EETF, and `Clamp`. No state, no allocation, SIMD-accelerated
//!   row paths.
//! - **ITU broadcast standards** — [`Bt2408Tonemapper`] (BT.2408 Annex 5
//!   PQ-domain Hermite spline, YRGB or MaxRGB), [`Bt2446B`] / [`Bt2446C`]
//!   (BT.2446 Methods B and C). Constructed once with
//!   `(content_max_nits, display_max_nits)`. BT.2446 Method A used to live
//!   here too; it moved to
//!   [`zenpixels_convert::hdr::Bt2446A`](https://docs.rs/zenpixels-convert)
//!   (gated on `hdr-experimental`) where it composes into a one-call
//!   `HdrToSdr` pipeline with primary-converted output and gamut soft-clip.
//! - **Filmic spline** — [`CompiledFilmicSpline`] / [`FilmicSplineConfig`]:
//!   darktable / Blender-style rational spline with toe / linear / shoulder
//!   regions and per-pixel highlight desaturation. Heavy parameter surface
//!   for calibrated workflows.
//! - **Gain map splitter** ([`gainmap`]) — round-trippable HDR ↔ (SDR, log2
//!   gain) splitter for ISO 21496-1 / Apple Ultra HDR encoders, plus
//!   companion [`LumaToneMap`] curve impls (`Bt2408Yrgb`,
//!   `ExtendedReinhardLuma`, [`HableFilmic`]) and PQ/HLG row helpers.
//! - **Experimental** (behind the `experimental` feature) — ACES 2.0 Output
//!   Transform (Hellwig JMh tonescale + chroma + gamut compression), adaptive
//!   LUT fitting, single-pass streaming tonemap with local adaptation, DNG
//!   ProfileToneCurve.
//!
//! # Quick start
//!
//! Every tonemapper takes a linear-light RGB triple and returns linear SDR
//! RGB. Wire format decoding (PQ / HLG / sRGB) and primary conversion
//! happen before / after.
//!
//! ```
//! use zentone::{Bt2446C, ToneMap};
//!
//! // 1000 cd/m² HDR content → 100 cd/m² SDR (BT.2446-1 §6.1.4 calibration).
//! // Input scale: 1.0 = hdr_peak_nits; output scale: 1.0 = sdr_peak_nits.
//! let curve = Bt2446C::new(1000.0, 100.0);
//! let sdr = curve.map_rgb([2.0, 1.0, 0.5]);
//! assert!(sdr.iter().all(|&c| c.is_finite() && c >= 0.0));
//! ```
//!
//! For an entire row, use [`map_row`](ToneMap::map_row) (in place) or
//! [`map_into`](ToneMap::map_into) (separate dst). Both dispatch on
//! `channels` (3 = RGB, 4 = RGBA, alpha preserved):
//!
//! ```
//! use zentone::{ToneMap, ToneMapCurve};
//! let mut row = [0.5_f32, 1.2, 0.3, 0.8, 2.0, 0.1];
//! ToneMapCurve::Narkowicz.map_row(&mut row, 3);
//! ```
//!
//! For a fused PQ→tone-map→sRGB-gamut pipeline on a packed strip
//! (the canonical hot-path shape):
//!
//! ```
//! use zentone::{Bt2446C, TonemapScratch, pipeline::tonemap_pq_row_simd};
//!
//! // 1024 PQ-encoded BT.2020 RGB pixels — 0.58 ≈ HDR Reference White.
//! let pq = vec![[0.58_f32, 0.58, 0.58]; 1024];
//! let mut out = vec![[0.0_f32; 3]; 1024];
//! let curve = Bt2446C::new(1000.0, 203.0);
//! let mut scratch = TonemapScratch::new();
//! tonemap_pq_row_simd(&mut scratch, &pq, &mut out, &curve);
//! ```
//!
//! # Choosing a curve
//!
//! | Need | Pick |
//! |---|---|
//! | "Just give me something cheap and decent" | [`ToneMapCurve::Narkowicz`] or [`HableFilmic`](ToneMapCurve::HableFilmic) |
//! | Game engine / shader port | [`ToneMapCurve::AcesAp1`] or [`Agx`](ToneMapCurve::Agx) |
//! | Broadcast-grade HDR10 / HLG → SDR with display peak nits | [`Bt2408Tonemapper`] (PQ-domain) or `zenpixels_convert::hdr::Bt2446A` |
//! | Live HLG → SDR, conservative on clipped highlights | [`Bt2446B`] |
//! | HDR → SDR with **mathematical inverse** (round-trip / detection) | [`Bt2446C`] |
//! | Calibrated photo workflow with toe / shoulder control | [`CompiledFilmicSpline`] |
//! | ISO 21496-1 / Ultra HDR gain map encoder | [`LumaGainMapSplitter`] |
//! | Re-derive a curve from an HDR/SDR reference pair | `experimental::AdaptiveTonemapper` |
//!
//! Curves that need RGB→Y weights take them at construction time via
//! [`LUMA_BT709`], [`LUMA_BT2020`], or [`LUMA_P3`]. Pick the one that
//! matches the input primaries — passing BT.709 weights for BT.2020 input
//! over-desaturates greens.
//!
//! # Tone mapping vs gain map splitting
//!
//! Two adjacent but distinct contracts live in this crate.
//!
//! - **Tone mapping** ([`ToneMap`] trait, [`pipeline`] strip kernels):
//!   one-way, lossy. Takes linear-light HDR RGB and returns linear-light
//!   SDR RGB. Information above SDR peak is compressed and not
//!   recoverable. Used to render HDR content on SDR displays. See
//!   [`pipeline::tonemap_pq_row_simd`], [`pipeline::tonemap_hlg_row_simd`],
//!   [`ToneMap::map_strip_simd`].
//! - **Gain map splitting** ([`LumaToneMap`] trait,
//!   [`LumaGainMapSplitter`] in [`gainmap`]): two-way, reversible. Takes
//!   linear-light HDR RGB and returns `(SDR RGB, log2 gain)` per pixel
//!   per the ISO 21496-1 / Adobe Gain Map / Apple Ultra HDR contract.
//!   Apply the gain map back to the SDR base to recover the HDR within
//!   float precision (modulo SDR clipping; tracked in
//!   [`SplitStats::clipped_sdr_pixels`]).
//!
//! Most curves implement both traits — `Bt2408Yrgb`, `Bt2446B/C`,
//! `ExtendedReinhardLuma`, [`CompiledFilmicSpline`], and [`HableFilmic`]
//! all derive [`LumaToneMap`] from their luma response. The splitter's
//! [`LumaToneMap`] is luma-only because chromaticity preservation
//! requires applying a scalar curve to luma and then rescaling the RGB
//! triple — per-channel and matrix-based [`ToneMap`] curves do not have a
//! coherent luma-only interpretation, so they are intentionally not
//! adapted.
//!
//! See [`src/gainmap.rs`](gainmap) for the splitter; see
//! [`src/pipeline.rs`](pipeline) for the tone-map row kernels.
//!
//! # Utility modules
//!
//! - [`gamut`] — 6 gamut conversion matrices (BT.709 ↔ BT.2020 ↔ Display P3)
//!   plus a hue-preserving [`soft_clip`](gamut::soft_clip).
//! - [`hlg`] — HLG system gamma, OOTF, inverse OOTF, full HLG → display.
//! - [`sdr_hdr`] — reference-white scaling (100 ↔ 203 nits), OOTF gamma
//!   adjustments per BT.2408 §5.1.
//! - [`pipeline`] — fused linearization + tone map + gamut conversion +
//!   soft clip via SIMD strip-form entry points
//!   [`tonemap_pq_row_simd`](pipeline::tonemap_pq_row_simd) /
//!   [`tonemap_pq_to_srgb8_row_simd`](pipeline::tonemap_pq_to_srgb8_row_simd) /
//!   [`tonemap_hlg_row_simd`](pipeline::tonemap_hlg_row_simd) (plus RGBA
//!   variants).
//!
//! # Experimental (`experimental` feature)
//!
//! Behind a feature flag because the APIs are still in flux:
//!
//! - `experimental::Aces2OutputTransform` — the ACES 2.0 Output Transform:
//!   ACES2065-1 in, display-linear RGB in a chosen limiting gamut out, with
//!   tonescale, chroma compression, and gamut compression in Hellwig 2022
//!   JMh. Forward and inverse, held to OpenColorIO's built-in ACES 2.0
//!   fixed functions. `map_strip_simd` runs an eight-lane kernel (AVX2 /
//!   NEON / WASM SIMD), ~16× the per-pixel scalar path.
//! - `experimental::Aces2DisplayTransform` — an `Output.Academy.*` preset:
//!   the rendering plus the display encoding (peak clamp, D60-sim white
//!   scaling, encoding primaries, sRGB / gamma 2.2 / 2.6 / BT.1886 / ST
//!   2084 / HLG inverse EOTF), forward and inverse, with the preset's ACES
//!   transform ID.
//! - `experimental::aces` — ACEScct / ACEScc log encodings, the ASC CDL, and
//!   ACES 1.3 Reference Gamut Compression.
//! - `experimental::AdaptiveTonemapper` — fits a LUT from an HDR/SDR pair.
//! - `experimental::StreamingTonemapper` — single-pass spatially-local
//!   tonemap with bounded-memory pull API.
//! - `experimental::ProfileToneCurve` — DNG camera-profile tone curve;
//!   per-channel or luminance-preserving views via [`ToneMap`].
//! - `experimental::detect::detect_standard` — identifies which standard
//!   curve was applied to a fitted LUT.
//!
//! Lightly tested; API may change without semver bumps until stabilized.
//! See the `experimental` module docs when the feature is enabled.

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![warn(clippy::all)]
#![allow(clippy::excessive_precision)]
// Rust 1.98 clippy asks for `as_chunks::<N>()` at ~54 `chunks_exact(N)` sites,
// most of them SIMD row kernels that also consume `into_remainder()`. Both forms
// iterate identically; the rewrite is a real refactor of hot loops (tuple
// destructure + explicit remainder handling) tracked as follow-up work rather
// than done blind under `-D warnings`.
#![allow(clippy::chunks_exact_to_as_chunks)]

extern crate alloc;

#[cfg(feature = "zenpixels-convert")]
whereat::define_at_crate_info!();

mod bt2408;
mod bt2446b;
mod bt2446c;
pub mod curves;
mod error;
mod filmic_spline;
pub mod gainmap;
pub mod gamut;
pub mod hlg;
mod math;
pub mod pipeline;
mod scratch;
pub mod sdr_hdr;
mod simd;
mod tone_map;

#[cfg(feature = "experimental")]
pub mod experimental;

#[cfg(feature = "zenpixels-convert")]
mod zenpixels_convert;

pub use bt2408::{Bt2408Tonemapper, EetfSpace};
pub use bt2446b::Bt2446B;
pub use bt2446c::Bt2446C;
pub use curves::{AgxLook, ToneMapCurve};
pub use error::{Error, Result};
pub use filmic_spline::{CompiledFilmicSpline, FilmicSplineConfig};
pub use gainmap::{
    Bt2408Yrgb, ExtendedReinhardLuma, HableFilmic, LumaFn, LumaGainMapSplitter, LumaToneMap,
    SplitConfig, SplitStats,
};
pub use scratch::TonemapScratch;
pub use tone_map::ToneMap;
#[cfg(feature = "zenpixels-convert")]
pub use zenpixels_convert::{
    Bt2408PipelineManaged, Bt2446BPipelineManaged, Bt2446CPipelineManaged,
};

/// BT.709 / sRGB luminance coefficients `[0.2126, 0.7152, 0.0722]`.
pub const LUMA_BT709: [f32; 3] = [0.2126, 0.7152, 0.0722];

/// BT.2020 luminance coefficients `[0.2627, 0.6780, 0.0593]`.
pub const LUMA_BT2020: [f32; 3] = [0.2627, 0.6780, 0.0593];

/// Display-P3 / DCI-P3 luminance coefficients `[0.2289746, 0.6917385, 0.0792869]`.
///
/// Use when input primaries are P3 (e.g. an Apple Ultra HDR base image
/// where the SDR rendition is tagged Display-P3). Matches the weights
/// exposed in `ultrahdr-core` (`color/gamut.rs`).
pub const LUMA_P3: [f32; 3] = [0.2289746, 0.6917385, 0.0792869];
