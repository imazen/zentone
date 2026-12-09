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
//!   `MaxRgb`, `Ictcp`, or `Rgb`), [`Bt2446B`], and [`Bt2446C`], each with
//!   typed [`Nits`] / [`Primaries`] builders and pipeline-managed descriptors
//!   ([`Bt2408PipelineManaged`], [`Bt2446BPipelineManaged`],
//!   [`Bt2446CPipelineManaged`]). BT.2446 Method A lives in
//!   `zenpixels_convert::Bt2446A` (behind the `bt2446a` feature).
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
//! # Quick start
//!
//! Direct linear-light curve evaluation with typed [`Nits`]:
//!
//! ```
//! use zentone::{Bt2408, EetfSpace, Nits, ToneMap};
//!
//! let curve = Bt2408::new(
//!     Nits::new_positive_or_panic(1000.0),
//!     Nits::new_positive_or_panic(203.0),
//! )
//! .with_space(EetfSpace::Ictcp);
//! let sdr = curve.map_rgb([0.5, 0.5, 0.5]);
//! assert!(sdr.iter().all(|&c| c.is_finite() && (0.0..=1.0).contains(&c)));
//! ```
//!
//! Typed strip evaluation (zero-allocation, SIMD-accelerated):
//!
//! ```
//! use zentone::{ToneMap, ToneMapCurve};
//!
//! let mut strip = [[0.5_f32, 1.2, 0.3], [0.8, 2.0, 0.1]];
//! ToneMapCurve::Narkowicz.map_strip(&mut strip);
//! ```
//!
//! Full-format composition via `zenpixels-convert` (`u8`/`u16`/`f16`/`f32`,
//! PQ/HLG/sRGB/ICC, CICP primaries, custom [`DiffuseWhite`]):
//!
//! ```
//! # #[cfg(feature = "std")]
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use std::sync::Arc;
//! use zenpixels::{DiffuseWhite, Nits, PixelFormat};
//! use zenpixels_convert::{ConvertPolicy, RowPlan};
//! use zentone::{Bt2408, EetfSpace};
//!
//! let policy = ConvertPolicy::display_sdr(
//!     DiffuseWhite::BT2408,
//!     Nits::new_positive_or_panic(203.0),
//! )
//! .with_tone_mapper(Arc::new(
//!     Bt2408::pipeline_managed().with_space(EetfSpace::Ictcp),
//! ));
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

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![warn(clippy::all)]
#![allow(clippy::excessive_precision)]
#![allow(clippy::chunks_exact_to_as_chunks)]

extern crate alloc;

whereat::define_at_crate_info!();

mod bt2408;
mod bt2446b;
mod bt2446c;
mod convert_di;
pub mod curves;
mod filmic_spline;
pub mod gainmap;
mod math;
mod mobius;
mod simd;
mod tone_map;

#[cfg(feature = "experimental")]
pub mod experimental;

pub use zenpixels::{DiffuseWhite, Nits, Primaries};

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
pub use mobius::{DEFAULT_MOBIUS_KNEE, Mobius};
pub use tone_map::ToneMap;
