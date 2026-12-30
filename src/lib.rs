//! HDR → SDR tone mapping curves in safe Rust.
//!
//! zentone is a minimal library of tone-mapping **curves** — the math that
//! compresses HDR luminance into an SDR display range. Pixel format
//! conversion, bit-depth scaling, CICP / ICC color management, transfer
//! functions (PQ, HLG, sRGB, Gamma), primary conversion, and OKLch gamut
//! compression live in
//! [`zenpixels-convert`](https://docs.rs/zenpixels-convert) and
//! [`linear-srgb`](https://docs.rs/linear-srgb).
//!
//! Every zentone curve implements both:
//! - [`ToneMap`] — direct linear-light `f32` RGB/RGBA strip & row mapping (`no_std + alloc`, SIMD-accelerated, bit-exact across single-pixel, strip, row, and RGBA paths).
//! - [`zenpixels_convert::ToneMapper`] — plugs directly into
//!   `zenpixels_convert::{ConvertPolicy, RowPlan, PixelPlan}` for arbitrary
//!   input/output pixel formats (`u8`/`u10`/`u16`/`f16`/`f32`, `RGB`/`RGBA`/`BGRA`,
//!   PQ/HLG/sRGB/ICC, BT.2020/P3/BT.709/AdobeRGB, custom [`DiffuseWhite`],
//!   and automatic CLL peak measurement).
//!
//! # What's in the box
//!
//! - **ITU broadcast standards** — [`Bt2408`] (alias [`Bt2390`]: ITU-R
//!   BT.2390-12 §5.4.1 / BT.2408 Annex 5 PQ-domain Hermite EETF in `Yrgb`,
//!   `MaxRgb`, `Ictcp`, or `Rgb`), [`Bt2446A`] (re-exported from
//!   `zenpixels-convert` behind the default-on `bt2446a` feature, with unified
//!   [`ToneMap`] and [`gainmap::LumaToneMap`] impls), [`Bt2446B`], and
//!   [`Bt2446C`], each with typed [`Nits`] / [`Primaries`] builders and
//!   pipeline-managed descriptors ([`Bt2408PipelineManaged`],
//!   [`Bt2446APipelineManaged`], [`Bt2446BPipelineManaged`],
//!   [`Bt2446CPipelineManaged`]).
//! - **Display-referred Möbius** — [`Mobius`] (libplacebo's `mobius()`) and
//!   [`MobiusPipelineManaged`].
//! - **Filmic spline** — [`FilmicSpline`] / [`FilmicSplineConfig`] /
//!   [`FilmicSplinePipelineManaged`]: darktable / Blender-style rational
//!   spline with toe / linear / shoulder regions, highlight desaturation, and
//!   custom [`DiffuseWhite`] & [`Primaries`].
//! - **Stateless scene-referred curves** — [`ToneMapCurve`]:
//!   [`Narkowicz`](ToneMapCurve::Narkowicz),
//!   [`HableFilmic`](ToneMapCurve::HableFilmic),
//!   [`AcesAp1`](ToneMapCurve::AcesAp1),
//!   [`Agx`](ToneMapCurve::Agx) ([`Default`/`Punchy`/`Golden`](AgxLook)), and
//!   [`Clamp`](ToneMapCurve::Clamp), plus [`AnchoredCurve`] via
//!   [`ToneMapCurve::with_diffuse_white`] for custom [`DiffuseWhite`].
//! - **Gain-map splitter** ([`gainmap`]) — ISO 21496-1 round-trippable
//!   linear-light HDR ↔ (SDR, `log2` gain) splitter
//!   ([`gainmap::LumaGainMapSplitter`], [`gainmap::LumaToneMap`],
//!   [`gainmap::SplitConfig`], [`gainmap::SplitStats`], [`gainmap::LumaFn`]).
//! - **Experimental** (`experimental` feature, semver-unstable) — ACES 2.0
//!   Output & Display Transforms, ACEScct/ACEScc/CDL/RGC, adaptive LUT fitter,
//!   single-pass streaming local tonemapper, DNG `ProfileToneCurve`, curve
//!   detection, and [`experimental::Error`] / [`experimental::Result`].
//!
//! # Common workflows
//!
//! ## 1. Whole-image HDR `PixelView` → SDR `PixelBuf` (recommended for images)
//!
//! Plug any zentone curve into [`zenpixels_convert::PixelPlan::convert`] (or
//! `convert_into` to write into a caller-owned `PixelViewMut`). `zenpixels-convert`
//! decodes PQ/HLG/sRGB/ICC, handles bit depths (`u8`/`u10`/`u16`/`f16`/`f32`)
//! and layouts (`RGB`/`RGBA`/`BGRA`), converts CICP primaries, measures or
//! reads HDR peak luminance, runs your zentone curve, and applies OKLch gamut
//! compression:
//!
//! ```
//! # #[cfg(feature = "std")]
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use std::sync::Arc;
//! use zenpixels::{DiffuseWhite, Nits, PeakSource, PixelBuf, PixelFormat};
//! use zenpixels_convert::{ConvertPolicy, PixelPlan};
//! use zentone::{Bt2408, EetfSpace};
//!
//! // Any decoded HDR buffer or borrowed PixelView (PQ, HLG, Display P3, BT.2020, etc.):
//! let hdr = PixelBuf::new_raw_zeroed(4, 2, PixelFormat::RGB16_BT2100_PQ)?;
//!
//! let policy = ConvertPolicy::display_sdr(
//!     DiffuseWhite::BT2408,
//!     Nits::new_positive_or_panic(203.0),
//! )
//! .with_tone_mapper(Arc::new(
//!     Bt2408::pipeline_managed().with_space(EetfSpace::Ictcp),
//! ));
//!
//! // Full-image conversion with explicit peak (or `PixelPlan::convert` to measure automatically,
//! // or `PixelPlan::convert_into_with_peak` to write into a caller-owned `PixelViewMut`):
//! let sdr: PixelBuf = PixelPlan::convert_with_peak(
//!     &hdr.as_view(),
//!     PixelFormat::RGB8_SRGB,
//!     &policy,
//!     PeakSource::Fixed(Nits::new_positive_or_panic(1000.0)),
//! )?;
//! assert_eq!((sdr.width(), sdr.height()), (4, 2));
//! # Ok(())
//! # }
//! # #[cfg(not(feature = "std"))]
//! # fn main() {}
//! ```
//!
//! ## 2. Streaming row-by-row HDR → SDR (`RowPlan`)
//!
//! For codecs, image servers, and low-RAM pipelines, build a [`zenpixels_convert::RowPlan`]
//! once per image and convert scanlines one row at a time (pass `Some(&pulse)`
//! to `RowPlan::build_with_pulse` for cooperative `how_far::Pulse` cancellation):
//!
//! ```
//! # #[cfg(feature = "std")]
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use std::sync::Arc;
//! use zenpixels::{DiffuseWhite, Nits, PixelFormat};
//! use zenpixels_convert::{ConvertPolicy, RowPlan};
//! use zentone::{DEFAULT_MOBIUS_KNEE, Mobius};
//!
//! let policy = ConvertPolicy::display_sdr(
//!     DiffuseWhite::BT2408,
//!     Nits::new_positive_or_panic(203.0),
//! )
//! .with_tone_mapper(Arc::new(Mobius::pipeline_managed(DEFAULT_MOBIUS_KNEE)));
//!
//! let plan = RowPlan::build(
//!     PixelFormat::RGB16_BT2100_PQ,
//!     PixelFormat::RGB8_SRGB,
//!     &policy,
//!     Some(Nits::new_positive_or_panic(1000.0)),
//! )?;
//!
//! let pq_row = vec![0u8; 4 * 6]; // 4 RGB16 pixels
//! let mut srgb_row = vec![0u8; 4 * 3];
//! plan.convert_row(&pq_row, &mut srgb_row, 4)?;
//! # Ok(())
//! # }
//! # #[cfg(not(feature = "std"))]
//! # fn main() {}
//! ```
//!
//! ## 3. Custom `DiffuseWhite` (80 cd/m² sRGB, 100 cd/m² broadcast, 203 cd/m² BT.2408)
//!
//! Physical-nit curves ([`Bt2408`], [`Bt2446B`], [`Bt2446C`], [`Mobius`]) pick up
//! any target display white from `ConvertPolicy::display_sdr(dw, target)`.
//! Scene-referred curves ([`ToneMapCurve`], [`FilmicSpline`]) anchor `1.0` to a
//! custom [`DiffuseWhite`] via [`.with_diffuse_white(dw)`](ToneMapCurve::with_diffuse_white):
//!
//! ```
//! # #[cfg(feature = "std")]
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use std::sync::Arc;
//! use zenpixels::{DiffuseWhite, Nits, PixelFormat};
//! use zenpixels_convert::{ConvertPolicy, RowPlan};
//! use zentone::{AgxLook, ToneMapCurve};
//!
//! let dw = DiffuseWhite::new_or_panic(100.0);
//! let policy = ConvertPolicy::display_sdr(dw, Nits::new_positive_or_panic(100.0))
//!     .with_tone_mapper(Arc::new(
//!         ToneMapCurve::Agx(AgxLook::Default).with_diffuse_white(dw),
//!     ));
//!
//! let _plan = RowPlan::build(
//!     PixelFormat::RGB16_BT2100_PQ,
//!     PixelFormat::RGB8_SRGB,
//!     &policy,
//!     Some(Nits::new_positive_or_panic(1000.0)),
//! )?;
//! # Ok(())
//! # }
//! # #[cfg(not(feature = "std"))]
//! # fn main() {}
//! ```
//!
//! ## 4. ISO 21496-1 / Ultra HDR gain-map splitting on `zenpixels` views
//!
//! Split a strided linear-light HDR [`zenpixels::PixelView`] into an SDR base
//! [`zenpixels::PixelViewMut`] plus a `log2` gain [`zenpixels::PlaneViewMut`]
//! (`PlaneRole::Y`), then reconstruct at any partial display headroom
//! `weight ∈ [-1, 1]`. See [`gainmap`] for full details.
//!
//! ## 5. Direct in-place linear-light `PixelViewMut` or typed RGB/RGBA strips
//!
//! When your pipeline already holds decoded linear-light `f32` pixels (e.g.
//! custom renderers, shaders, or LUT generators), call [`ToneMap::map_view_mut`]
//! on a strided `PixelViewMut` or [`ToneMap::map_strip`] / [`ToneMap::map_rgba_strip`]
//! directly — zero heap allocation, bit-exact across all paths:
//!
//! ```
//! # fn main() -> Result<(), Box<dyn core::error::Error>> {
//! use zenpixels::{PixelBuf, PixelFormat};
//! use zentone::{Bt2408, EetfSpace, Nits, ToneMap, ToneMapCurve};
//!
//! // Strided linear-f32 PixelViewMut (validates Transfer::Linear + non-premul alpha):
//! let mut buf = PixelBuf::new_raw_zeroed(4, 2, PixelFormat::RGBF32_LINEAR)?;
//! let curve = Bt2408::new(
//!     Nits::new_positive_or_panic(1000.0),
//!     Nits::new_positive_or_panic(203.0),
//! )
//! .with_space(EetfSpace::Ictcp);
//! curve.map_view_mut(&mut buf.as_view_mut())?;
//!
//! // Or direct zero-overhead RGB / RGBA strips:
//! let mut strip = [[0.5_f32, 1.2, 0.3], [0.8, 2.0, 0.1]];
//! ToneMapCurve::Narkowicz.map_strip(&mut strip);
//! # Ok(())
//! # }
//! ```
//!
//! # Choosing a curve
//!
//! | Goal | Recommended curve |
//! |---|---|
//! | Match phone / camera ISP SDR | [`Bt2446A`] (`bt2446a` feature, default-on) |
//! | Broadcast / reference HDR → SDR | [`Bt2408`] / [`Bt2390`] with [`EetfSpace::Ictcp`] (or `MaxRgb`) |
//! | Video player parity (mpv / libplacebo) | [`Mobius::pipeline_managed`] (`DEFAULT_MOBIUS_KNEE = 0.30`) |
//! | Creative filmic roll-off | [`ToneMapCurve::Agx`] (`AgxLook::Default`) or [`FilmicSpline::pipeline_managed`] |
//! | Exact mathematical inverse in nits | [`Bt2446C`] (`map_nits` / `unmap_nits`) |
//! | ISO 21496-1 / Ultra HDR gain map | [`gainmap::LumaGainMapSplitter`] over [`Bt2408`], [`Bt2446B`], [`Bt2446C`], [`Mobius`], [`FilmicSpline`], or [`ToneMapCurve`] |

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![warn(clippy::all)]
#![allow(clippy::excessive_precision)]
#![allow(clippy::chunks_exact_to_as_chunks)]

extern crate alloc;

whereat::define_at_crate_info!();

mod agx_display;
#[cfg(feature = "custom-agx")]
mod agx_look;
mod bt2408;
mod bt2446b;
mod bt2446c;
mod convert_di;
pub mod curves;
mod filmic_spline;
pub mod gainmap;
pub mod hagc;
mod math;
mod mobius;
mod simd;
mod tone_map;
#[cfg(feature = "tone-map-spaces")]
mod tone_map_space;

#[cfg(feature = "experimental")]
pub mod experimental;

pub use zenpixels::{DiffuseWhite, Nits, Primaries};

pub use agx_display::{AgxDisplay, AgxDisplayError};
#[cfg(feature = "custom-agx")]
pub use agx_look::{AgxCustomLook, AgxLookError};
pub use bt2408::{Bt2408, EetfSpace};
/// Spec alias for [`Bt2408`] (ITU-R BT.2390-12 §5.4.1 / BT.2408 Annex 5).
pub type Bt2390 = Bt2408;

pub use bt2446b::Bt2446B;
pub use bt2446c::Bt2446C;
pub use convert_di::{
    AnchoredCurve, Bt2408PipelineManaged, Bt2446BPipelineManaged, Bt2446CPipelineManaged,
    FilmicSplinePipelineManaged, MobiusPipelineManaged,
};
pub use curves::{AgxLook, ToneMapCurve};
pub use filmic_spline::{FilmicSpline, FilmicSplineConfig};
pub use hagc::{
    HagcAlternate, HagcChromaticities, HagcComponentMixing, HagcControlPoint, HagcError,
    HagcGainCurve, HagcMetadata, HagcTonemapper, Rwtmo,
};
pub use mobius::{DEFAULT_MOBIUS_KNEE, Mobius};
pub use tone_map::ToneMap;
#[cfg(feature = "tone-map-spaces")]
pub use tone_map_space::ToneMapSpace;
#[cfg(feature = "bt2446a")]
pub use zenpixels_convert::tonemap::{Bt2446A, Bt2446APipelineManaged};
