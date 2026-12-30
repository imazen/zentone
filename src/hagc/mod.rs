//! SMPTE ST 2094-50:2026 / ICC `'HAGC'` Headroom Adaptive Gain Curve and
//! ISO 22028-5 Reference White Tone Mapping Operator (RWTMO).
//!
//! Enabled via the opt-in `hagc` Cargo feature (default off).
//!
//! Implements:
//! - Binary parsing and serialization for both raw SMPTE ST 2094-50:2026
//!   metadata payloads and ICC.1 `headroomAdaptiveGainCurveType` (`'hagc'`) tags
//!   (ICC.1 Amendment approved 2026-10-19).
//! - PCHIP monotone cubic Hermite slope derivation (SMPTE ST 2094-50 Clause C.3.9,
//!   Formulas C.7–C.10).
//! - Reference White Tone Mapping Operator (RWTMO) curve synthesis
//!   (ISO 22028-5 Annex G / SMPTE ST 2094-50 Clause C.3.8, Formulas C.1–C.6).
//! - [`HagcToneMap`] and [`Rwtmo`] implementing [`ToneMap`](crate::ToneMap) and
//!   [`zenpixels_convert::ToneMapper`].
//!
//! # Luminance scaling
//!
//! Unlike the ITU curves ([`Bt2408`](crate::Bt2408), [`Bt2446B`](crate::Bt2446B),
//! [`Bt2446C`](crate::Bt2446C)), direct [`ToneMap::map_rgb`](crate::ToneMap::map_rgb)
//! calls on [`HagcToneMap`] and [`Rwtmo`] take and return **HDR-reference-white-normalized
//! display-linear RGB** (`1.0` = HDR Reference White, default [`DiffuseWhite::BT2408`](zenpixels::DiffuseWhite::BT2408)
//! = `203 cd/m²`) in the gain-application color space. When `target_headroom > 0.0`,
//! outputs may exceed `1.0` (up to `2^target_headroom`, or higher when input exceeds
//! baseline without clamping); callers targeting a display should clamp to the display
//! ceiling if required.
//!
//! When plugged into `zenpixels-convert` via
//! [`ConvertPolicy::with_tone_mapper`](zenpixels_convert::ConvertPolicy::with_tone_mapper),
//! [`Metadata`], [`HagcToneMap`], [`Rwtmo`], and [`RwtmoPipelineManaged`] automatically
//! convert between `zenpixels-convert`'s source-peak-normalized input (`1.0 = source_peak`),
//! HDR-reference-white space, and target-peak-normalized output (`1.0 = target_peak`).
//!
//! All arithmetic is pure safe Rust (`no_std + alloc`, `#![forbid(unsafe_code)]`).

mod curve;
mod error;
mod metadata;
mod mixing;
mod rwtmo;
mod tonemap;
mod wire;

#[cfg(test)]
mod tests;

pub use curve::{ControlPoint, GainCurve};
pub use error::Error;
pub use metadata::{Alternate, Chromaticities, Metadata};
pub use mixing::ComponentMixing;
pub use rwtmo::{Rwtmo, RwtmoPipelineManaged};
pub use tonemap::HagcToneMap;

/// Maximum representable headroom in SMPTE ST 2094-50:2026 (`6.0` stops = 64×).
pub const MAX_HDR_HEADROOM_STOPS: f32 = 6.0;

/// Maximum number of alternate images in an HAGC payload.
pub const MAX_ALTERNATE_IMAGES: usize = 4;

/// Maximum number of control points per gain curve (`N + 1` with 5-bit `N`).
pub const MAX_CONTROL_POINTS: usize = 32;

/// Maximum control point input coordinate `x` (`64.0` = `2^6`).
pub const MAX_CONTROL_POINT_X: f32 = 64.0;

/// Maximum absolute control point log2 gain `|y|` (`6.0` stops).
pub const MAX_CONTROL_POINT_Y: f32 = 6.0;

/// ICC tag signature `'HAGC'` (`0x48414743`).
pub const ICC_HAGC_TAG_SIGNATURE: [u8; 4] = *b"HAGC";

/// ICC tag type signature `'hagc'` (`0x68616763`).
pub const ICC_HAGC_TYPE_SIGNATURE: [u8; 4] = *b"hagc";

/// Sanitize a target headroom value in log2 stops:
/// - `NaN` → `0.0` (SDR)
/// - `+inf` → [`MAX_HDR_HEADROOM_STOPS`] (`6.0`)
/// - `-inf` → `0.0`
/// - finite → clamped to `[0.0, MAX_HDR_HEADROOM_STOPS]`
#[inline]
pub(crate) fn sanitize_target_headroom(stops: f32) -> f32 {
    if stops.is_nan() {
        0.0
    } else {
        stops.clamp(0.0, MAX_HDR_HEADROOM_STOPS)
    }
}
