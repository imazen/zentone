//! HDR → SDR tone mapping curves in safe Rust.
//!
//! zentone is a minimal library of tone-mapping **curves** — the math that
//! compresses HDR luminance into an SDR display range. Pixel format
//! conversion, bit-depth scaling, transfer functions (PQ, HLG, sRGB, ICC),
//! primary conversion, and OKLch gamut compression live in
//! [`zenpixels-convert`](https://docs.rs/zenpixels-convert) and
//! [`linear-srgb`](https://docs.rs/linear-srgb).
//!
//! Every zentone curve implements both:
//! - [`ToneMap`] — direct linear-light `f32` RGB/RGBA row & strip mapping (`no_std + alloc`, SIMD-accelerated).
//! - [`zenpixels_convert::ToneMapper`] — plugs directly into
//!   `zenpixels_convert::{ConvertPolicy, RowPlan, PixelPlan}` for arbitrary
//!   input/output pixel formats (`u8`/`u10`/`u16`/`f16`/`f32`, `RGB`/`RGBA`/`BGRA`,
//!   PQ/HLG/sRGB/ICC, BT.2020/P3/BT.709, automatic CLL peak measurement).
//!
//! # What's in the box
//!
//! - **Stateless curves** — [`ToneMapCurve`]: [`Narkowicz`](ToneMapCurve::Narkowicz),
//!   [`HableFilmic`](ToneMapCurve::HableFilmic), [`AcesAp1`](ToneMapCurve::AcesAp1),
//!   [`Agx`](ToneMapCurve::Agx) ([`Default`/`Punchy`/`Golden`](AgxLook)),
//!   [`Bt2390`](ToneMapCurve::Bt2390), [`Mobius`](ToneMapCurve::Mobius), and
//!   [`Clamp`](ToneMapCurve::Clamp).
//! - **ITU broadcast standards** — [`Bt2408Tonemapper`] (BT.2408 Annex 5
//!   PQ-domain Hermite in `Yrgb`, `MaxRgb`, or `Ictcp`), [`Bt2446B`], and
//!   [`Bt2446C`], each with baked peaks or pipeline-managed descriptors
//!   ([`Bt2408PipelineManaged`], [`Bt2446BPipelineManaged`],
//!   [`Bt2446CPipelineManaged`]). BT.2446 Method A lives in
//!   `zenpixels_convert::hdr::Bt2446A`.
//! - **Filmic spline** — [`CompiledFilmicSpline`] / [`FilmicSplineConfig`]:
//!   darktable / Blender-style rational spline with toe / linear / shoulder
//!   regions and highlight desaturation.
//! - **Gain-map splitter** ([`gainmap`]) — round-trippable linear-light
//!   HDR ↔ (SDR, `log2` gain) splitter ([`LumaGainMapSplitter`], [`LumaToneMap`],
//!   [`Bt2408Yrgb`], [`HableFilmic`], [`LumaFn`]).
//! - **Experimental** (`experimental` feature, semver-unstable) — ACES 2.0
//!   Output & Display Transforms, ACEScct/ACEScc/CDL/RGC, adaptive LUT fitter,
//!   single-pass streaming local tonemapper, DNG `ProfileToneCurve`, and curve
//!   detection.
//!
//! # Quick start
//!
//! Direct linear-light curve evaluation:
//!
//! ```
//! use zentone::{Bt2446C, ToneMap};
//!
//! // 1000 cd/m² HDR content → 100 cd/m² SDR (BT.2446-1 §6.1.4 calibration).
//! let curve = Bt2446C::new(1000.0, 100.0);
//! let sdr = curve.map_rgb([0.5, 0.5, 0.5]);
//! assert!(sdr.iter().all(|&c| c.is_finite() && c >= 0.0));
//! ```
//!
//! Row-level SIMD evaluation (channels = 3 RGB or 4 RGBA, alpha preserved):
//!
//! ```
//! use zentone::{ToneMap, ToneMapCurve};
//!
//! let mut row = [0.5_f32, 1.2, 0.3, 0.8, 2.0, 0.1];
//! ToneMapCurve::Narkowicz.map_row(&mut row, 3);
//! ```
//!
//! Full-format composition via `zenpixels-convert` (`u8`/`u16`/`f16`/`f32`,
//! PQ/HLG/sRGB/ICC, BT.2020/P3/BT.709):
//!
//! ```
//! # #[cfg(feature = "std")]
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use std::sync::Arc;
//! use zenpixels::{DiffuseWhite, Nits, PixelFormat};
//! use zenpixels_convert::{ConvertPolicy, RowPlan};
//! use zentone::Bt2408Tonemapper;
//!
//! let policy = ConvertPolicy::display_sdr(
//!     DiffuseWhite::BT2408,
//!     Nits::new_positive_or_panic(203.0),
//! )
//! .with_tone_mapper(Arc::new(Bt2408Tonemapper::pipeline_managed()));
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
mod error;
mod filmic_spline;
pub mod gainmap;
mod math;
mod simd;
mod tone_map;

#[cfg(feature = "experimental")]
pub mod experimental;

pub use bt2408::{Bt2408Tonemapper, EetfSpace};
pub use bt2446b::Bt2446B;
pub use bt2446c::Bt2446C;
pub use convert_di::{Bt2408PipelineManaged, Bt2446BPipelineManaged, Bt2446CPipelineManaged};
pub use curves::{AgxLook, ToneMapCurve};
pub use error::{Error, Result};
pub use filmic_spline::{CompiledFilmicSpline, FilmicSplineConfig};
pub use gainmap::{
    Bt2408Yrgb, HableFilmic, LumaFn, LumaGainMapSplitter, LumaToneMap, SplitConfig, SplitStats,
};
pub use tone_map::ToneMap;

/// BT.709 / sRGB luminance coefficients `[0.2126, 0.7152, 0.0722]`.
pub const LUMA_BT709: [f32; 3] = [0.2126, 0.7152, 0.0722];

/// BT.2020 luminance coefficients `[0.2627, 0.6780, 0.0593]`.
pub const LUMA_BT2020: [f32; 3] = [0.2627, 0.6780, 0.0593];

/// Display-P3 / DCI-P3 luminance coefficients `[0.2289746, 0.6917385, 0.0792869]`.
pub const LUMA_P3: [f32; 3] = [0.2289746, 0.6917385, 0.0792869];
