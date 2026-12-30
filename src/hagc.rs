//! SMPTE ST 2094-50:2026 / ICC `'HAGC'` Headroom Adaptive Gain Curve and
//! ISO 22028-5 Reference White Tone Mapping Operator (RWTMO).
//!
//! Implements:
//! - Binary parsing and serialization for both raw SMPTE ST 2094-50:2026
//!   metadata payloads and ICC.1 `headroomAdaptiveGainCurveType` (`'hagc'`) tags
//!   (ICC.1 Amendment approved 2026-10-19).
//! - PCHIP monotone cubic Hermite slope derivation (SMPTE ST 2094-50 Clause C.3.9,
//!   Formulas C.7–C.10).
//! - Reference White Tone Mapping Operator (RWTMO) curve synthesis
//!   (ISO 22028-5 Annex G / SMPTE ST 2094-50 Clause C.3.8, Formulas C.1–C.6).
//! - [`HagcTonemapper`] and [`Rwtmo`] implementing [`ToneMap`] in
//!   reference-white-normalized display-linear RGB (`1.0` = HDR Reference White,
//!   default `203 cd/m²`).
//!
//! All arithmetic is pure safe Rust (`no_std + alloc`, `#![forbid(unsafe_code)]`).

use alloc::vec::Vec;
use core::fmt;
use whereat::{At, at};
use zenpixels::{DiffuseWhite, Nits};

use crate::ToneMap;
use crate::math::{exp2f, log2f};

/// Default HDR Reference White luminance (203 cd/m², ITU-R BT.2408 / ISO 22028-5).
pub const DEFAULT_HDR_REFERENCE_WHITE_NITS: f32 = 203.0;

/// Maximum representable headroom in SMPTE ST 2094-50:2026 (`6.0` stops = 64×).
pub const MAX_HDR_HEADROOM_STOPS: f32 = 6.0;

/// Maximum number of alternate images in an HAGC payload.
pub const MAX_ALTERNATE_IMAGES: usize = 4;

/// Maximum number of control points per gain curve (`N + 1` with 5-bit `N`).
pub const MAX_CONTROL_POINTS: usize = 32;

/// ICC tag signature `'HAGC'` (`0x48414743`).
pub const ICC_HAGC_TAG_SIGNATURE: [u8; 4] = *b"HAGC";

/// ICC tag type signature `'hagc'` (`0x68616763`).
pub const ICC_HAGC_TYPE_SIGNATURE: [u8; 4] = *b"hagc";

/// Errors returned when parsing, validating, or constructing HAGC metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum HagcError {
    /// Input buffer ended before the declared structure finished.
    UnexpectedEof,
    /// Invalid ICC `'hagc'` tag header signature, reserved bytes, or size field.
    InvalidHeader,
    /// Unsupported SMPTE ST 2094-50 minimum application version.
    UnsupportedVersion(u8),
    /// Non-zero reserved bits where the specification requires zero.
    NonZeroReservedBits,
    /// Alternate image count exceeds the spec maximum of 4.
    TooManyAlternates(u8),
    /// Gain curve has 0 or more than 32 control points.
    InvalidControlPointCount(usize),
    /// Control point X coordinates are not finite or not monotonically non-decreasing.
    NonMonotonicControlPoints,
    /// Custom component mixing weights are invalid (negative, non-finite, or sum to zero).
    InvalidComponentMixing,
    /// Headroom value is non-finite or outside `[0.0, 6.0]`, or alternate headrooms
    /// are not strictly increasing or collide with the baseline headroom.
    InvalidHeadroom,
    /// Reference white luminance is not finite or not positive.
    InvalidReferenceWhite,
    /// Custom chromaticity coordinates contain non-finite values.
    InvalidChromaticities,
}

impl fmt::Display for HagcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedEof => f.write_str("unexpected end of HAGC metadata"),
            Self::InvalidHeader => f.write_str("invalid ICC 'hagc' header"),
            Self::UnsupportedVersion(v) => {
                write!(f, "unsupported SMPTE ST 2094-50 minimum version {v}")
            }
            Self::NonZeroReservedBits => f.write_str("non-zero reserved bits in HAGC metadata"),
            Self::TooManyAlternates(n) => {
                write!(f, "HAGC alternate image count {n} exceeds maximum 4")
            }
            Self::InvalidControlPointCount(n) => {
                write!(f, "HAGC control point count {n} must be in 1..=32")
            }
            Self::NonMonotonicControlPoints => {
                f.write_str("HAGC control point X coordinates must be finite and non-decreasing")
            }
            Self::InvalidComponentMixing => f.write_str(
                "HAGC component mixing weights must be finite, non-negative, and sum > 0",
            ),
            Self::InvalidHeadroom => {
                f.write_str("HAGC headroom values must be finite in [0, 6] and distinct/sorted")
            }
            Self::InvalidReferenceWhite => {
                f.write_str("HDR reference white luminance must be finite and positive")
            }
            Self::InvalidChromaticities => {
                f.write_str("HAGC custom chromaticity coordinates must be finite")
            }
        }
    }
}

impl core::error::Error for HagcError {}

/// Chromaticity space in which an HAGC gain curve is applied
/// (ICC `'HAGC'` Gain Curve Chromaticities Mode 0..=3).
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum HagcChromaticities {
    /// Mode 0: ITU-R BT.709 / sRGB primaries (`[0.64, 0.33, 0.30, 0.60, 0.15, 0.06, 0.3127, 0.3290]`).
    Bt709,
    /// Mode 1: SMPTE EG 432-1 Display P3 primaries (`[0.68, 0.32, 0.265, 0.69, 0.15, 0.06, 0.3127, 0.3290]`).
    DisplayP3,
    /// Mode 2: ITU-R BT.2020 primaries (`[0.708, 0.292, 0.170, 0.797, 0.131, 0.046, 0.3127, 0.3290]`).
    Bt2020,
    /// Mode 3: Custom CIE 1931 `(x, y)` coordinates `[xR, yR, xG, yG, xB, yB, xw, yw]`.
    Custom([f32; 8]),
}

impl HagcChromaticities {
    /// Resolve to CIE 1931 `(x, y)` coordinates `[xR, yR, xG, yG, xB, yB, xw, yw]`.
    #[must_use]
    pub const fn xy_coords(self) -> [f32; 8] {
        match self {
            Self::Bt709 => [0.64, 0.33, 0.30, 0.60, 0.15, 0.06, 0.3127, 0.3290],
            Self::DisplayP3 => [0.68, 0.32, 0.265, 0.69, 0.15, 0.06, 0.3127, 0.3290],
            Self::Bt2020 => [0.708, 0.292, 0.170, 0.797, 0.131, 0.046, 0.3127, 0.3290],
            Self::Custom(c) => c,
        }
    }

    const fn mode_bits(self) -> u8 {
        match self {
            Self::Bt709 => 0,
            Self::DisplayP3 => 1,
            Self::Bt2020 => 2,
            Self::Custom(_) => 3,
        }
    }
}

/// Input component mixing mode for HAGC (Component Mixing Type 0..=3).
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum HagcComponentMixing {
    /// Type 0: `max(R, G, B)` applied uniformly to all three channels (preserves chromaticity).
    MaxRgb,
    /// Type 1: per-component `[R, G, B]` evaluated independently.
    PerComponent,
    /// Type 2: `(R + G + B) / 6 + max(R, G, B) / 2` applied uniformly.
    MaxAndMean,
    /// Type 3: weighted combination `(kR*R + kG*G + kB*B + kMax*max + kMin*min + kComp*C) / sum`.
    Custom {
        /// Weight for red channel (`k_Red` in `[0, 1]`).
        red: f32,
        /// Weight for green channel (`k_Green` in `[0, 1]`).
        green: f32,
        /// Weight for blue channel (`k_Blue` in `[0, 1]`).
        blue: f32,
        /// Weight for `max(R, G, B)` (`k_Max` in `[0, 1]`).
        max: f32,
        /// Weight for `min(R, G, B)` (`k_Min` in `[0, 1]`).
        min: f32,
        /// Weight for each channel independently (`k_Component` in `[0, 1]`).
        component: f32,
    },
}

impl HagcComponentMixing {
    /// Normalize weights into `[red, green, blue, max, min, component]` summing to `1.0`.
    fn normalized_weights(self) -> Result<[f32; 6], At<HagcError>> {
        let raw = match self {
            Self::MaxRgb => [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            Self::PerComponent => [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            Self::MaxAndMean => [1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 0.5, 0.0, 0.0],
            Self::Custom {
                red,
                green,
                blue,
                max,
                min,
                component,
            } => {
                let w = [red, green, blue, max, min, component];
                if w.iter().any(|&v| !v.is_finite() || v < 0.0) {
                    return Err(at!(HagcError::InvalidComponentMixing));
                }
                let sum: f32 = w.iter().sum();
                if sum <= 0.0 || !sum.is_finite() {
                    return Err(at!(HagcError::InvalidComponentMixing));
                }
                let inv = 1.0 / sum;
                [
                    w[0] * inv,
                    w[1] * inv,
                    w[2] * inv,
                    w[3] * inv,
                    w[4] * inv,
                    w[5] * inv,
                ]
            }
        };
        Ok(raw)
    }

    #[inline]
    fn mix_rgb(weights: [f32; 6], rgb: [f32; 3]) -> [f32; 3] {
        let [kr, kg, kb, kmax, kmin, kcomp] = weights;
        let max_c = rgb[0].max(rgb[1]).max(rgb[2]);
        let min_c = rgb[0].min(rgb[1]).min(rgb[2]);
        let common = kr * rgb[0] + kg * rgb[1] + kb * rgb[2] + kmax * max_c + kmin * min_c;
        if kcomp == 0.0 {
            [common, common, common]
        } else {
            [
                common + kcomp * rgb[0],
                common + kcomp * rgb[1],
                common + kcomp * rgb[2],
            ]
        }
    }
}

/// A single control point `(x, y, m)` on an HAGC log2-gain curve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HagcControlPoint {
    /// Input linear value `x` (reference-white-normalized, `>= 0.0`).
    pub x: f32,
    /// Log2 gain `y` (`output = input * 2^y`).
    pub y: f32,
    /// Tangent slope `m = dy/dx` at `x`.
    pub m: f32,
}

/// Piecewise cubic Hermite log2-gain curve (1..=32 control points).
#[derive(Clone, Debug, PartialEq)]
pub struct HagcGainCurve {
    points: Vec<HagcControlPoint>,
}

impl HagcGainCurve {
    /// Construct a gain curve from explicit `(x, y, m)` control points.
    pub fn new(points: Vec<HagcControlPoint>) -> Result<Self, At<HagcError>> {
        if points.is_empty() || points.len() > MAX_CONTROL_POINTS {
            return Err(at!(HagcError::InvalidControlPointCount(points.len())));
        }
        for i in 0..points.len() {
            let p = points[i];
            if !p.x.is_finite() || p.x < 0.0 || !p.y.is_finite() || !p.m.is_finite() {
                return Err(at!(HagcError::NonMonotonicControlPoints));
            }
            if i > 0 && p.x < points[i - 1].x {
                return Err(at!(HagcError::NonMonotonicControlPoints));
            }
        }
        Ok(Self { points })
    }

    /// Construct a gain curve from `(x, y)` pairs, computing slopes with PCHIP
    /// (SMPTE ST 2094-50 Clause C.3.9, Formulas C.7–C.10).
    pub fn from_pchip_points(xy: &[(f32, f32)]) -> Result<Self, At<HagcError>> {
        if xy.is_empty() || xy.len() > MAX_CONTROL_POINTS {
            return Err(at!(HagcError::InvalidControlPointCount(xy.len())));
        }
        let mut pts: Vec<HagcControlPoint> = xy
            .iter()
            .map(|&(x, y)| HagcControlPoint { x, y, m: 0.0 })
            .collect();
        for i in 0..pts.len() {
            if !pts[i].x.is_finite() || pts[i].x < 0.0 || !pts[i].y.is_finite() {
                return Err(at!(HagcError::NonMonotonicControlPoints));
            }
            if i > 0 && pts[i].x < pts[i - 1].x {
                return Err(at!(HagcError::NonMonotonicControlPoints));
            }
        }
        populate_pchip_slopes(&mut pts);
        Ok(Self { points: pts })
    }

    /// Control points of this gain curve.
    #[must_use]
    pub fn points(&self) -> &[HagcControlPoint] {
        &self.points
    }

    /// Evaluate the log2 gain `G(x)` at input `x` (ICC HAGC Annex 1).
    ///
    /// - `x <= x_0` → `y_0`
    /// - `x_i <= x <= x_{i+1}` → cubic Hermite segment
    /// - `x > x_{N-1}` → `y_{N-1} + log2(x_{N-1} / x)` (caps output at `x_{N-1} * 2^{y_{N-1}}`)
    #[inline]
    #[must_use]
    pub fn eval(&self, x: f32) -> f32 {
        let pts = &self.points;
        let first = pts[0];
        if x <= first.x {
            return first.y;
        }
        let last = pts[pts.len() - 1];
        if x >= last.x {
            if x > last.x && last.x > 0.0 {
                return last.y + log2f(last.x / x);
            }
            return last.y;
        }
        // Binary search for segment [i, i+1] with pts[i].x <= x < pts[i+1].x.
        let mut lo = 0usize;
        let mut hi = pts.len() - 1;
        while lo + 1 < hi {
            let mid = (lo + hi) / 2;
            if pts[mid].x <= x {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let p0 = pts[lo];
        let p1 = pts[lo + 1];
        let h = p1.x - p0.x;
        if h <= 0.0 {
            return p0.y;
        }
        let t = (x - p0.x) / h;
        let m0 = h * p0.m;
        let m1 = h * p1.m;
        let c3 = 2.0 * p0.y + m0 - 2.0 * p1.y + m1;
        let c2 = -3.0 * p0.y + 3.0 * p1.y - 2.0 * m0 - m1;
        let c1 = m0;
        let c0 = p0.y;
        ((c3 * t + c2) * t + c1) * t + c0
    }
}

/// SMPTE ST 2094-50 Clause C.3.9 (Formulas C.7–C.10) PCHIP slope computation.
fn populate_pchip_slopes(pts: &mut [HagcControlPoint]) {
    let n = pts.len();
    if n <= 1 {
        if n == 1 {
            pts[0].m = 0.0;
        }
        return;
    }
    let mut h = [0.0f32; MAX_CONTROL_POINTS];
    let mut s = [0.0f32; MAX_CONTROL_POINTS];
    for i in 0..n - 1 {
        h[i] = pts[i + 1].x - pts[i].x;
        s[i] = if h[i] != 0.0 {
            (pts[i + 1].y - pts[i].y) / h[i]
        } else {
            0.0
        };
    }

    let endpoint_slope = |h0: f32, h1: f32, s0: f32, s1: f32| -> f32 {
        let mut m = ((2.0 * h0 + h1) * s0 - h0 * s1) / (h0 + h1);
        if m.is_sign_negative() != s0.is_sign_negative() {
            m = 0.0;
        } else if m.is_sign_negative() != s1.is_sign_negative() && m.abs() > 3.0 * s0.abs() {
            m = 3.0 * s0;
        }
        m
    };

    for i in 0..n {
        if i > 0 && i + 1 < n && pts[i - 1].x < pts[i].x && pts[i].x < pts[i + 1].x {
            // Interior point (Formula C.8).
            if s[i - 1].is_sign_negative() != s[i].is_sign_negative()
                || (s[i - 1] == 0.0 && s[i] == 0.0)
            {
                pts[i].m = 0.0;
            } else {
                let num = 3.0 * (h[i - 1] + h[i]) * s[i - 1] * s[i];
                let den = (2.0 * h[i - 1] + h[i]) * s[i - 1] + (h[i - 1] + 2.0 * h[i]) * s[i];
                pts[i].m = if den != 0.0 { num / den } else { 0.0 };
            }
        } else if i + 1 < n && pts[i].x < pts[i + 1].x {
            // Left endpoint (Formula C.9).
            if i + 2 < n && pts[i + 1].x < pts[i + 2].x {
                pts[i].m = endpoint_slope(h[i], h[i + 1], s[i], s[i + 1]);
            } else {
                pts[i].m = s[i];
            }
        } else if i > 0 && pts[i - 1].x < pts[i].x {
            // Right endpoint (Formula C.10).
            if i >= 2 && pts[i - 2].x < pts[i - 1].x {
                pts[i].m = endpoint_slope(h[i - 1], h[i - 2], s[i - 1], s[i - 2]);
            } else {
                pts[i].m = s[i - 1];
            }
        } else {
            pts[i].m = 0.0;
        }
    }
}

/// A single alternate image gain function in HAGC metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct HagcAlternate {
    /// Target headroom for this alternate image, in log2 stops (`0.0..=6.0`).
    pub hdr_headroom: f32,
    /// Input component mixing function.
    pub mixing: HagcComponentMixing,
    /// Piecewise cubic Hermite log2-gain curve.
    pub curve: HagcGainCurve,
}

/// Complete SMPTE ST 2094-50:2026 / ICC `'HAGC'` Headroom Adaptive Gain Curve metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct HagcMetadata {
    hdr_reference_white: f32,
    has_custom_reference_white: bool,
    tone_map_enabled: bool,
    baseline_hdr_headroom: f32,
    use_reference_white_tone_mapping: bool,
    chromaticities: HagcChromaticities,
    alternates: Vec<HagcAlternate>,
}

impl HagcMetadata {
    /// Construct HAGC metadata using the SMPTE ST 2094-50 Clause C.3.8 /
    /// ISO 22028-5 Reference White Tone Mapping Operator (RWTMO).
    ///
    /// `baseline_hdr_headroom` is in log2 stops (`0.0..=6.0`, e.g.,
    /// `log2(1000.0 / 203.0) ≈ 2.3004` for a 1000-nit master at 203-nit white).
    pub fn reference_white_tone_map(baseline_hdr_headroom: f32) -> Result<Self, At<HagcError>> {
        if !baseline_hdr_headroom.is_finite()
            || !(0.0..=MAX_HDR_HEADROOM_STOPS).contains(&baseline_hdr_headroom)
        {
            return Err(at!(HagcError::InvalidHeadroom));
        }
        let alternates = build_rwtmo_alternates(baseline_hdr_headroom);
        Ok(Self {
            hdr_reference_white: DEFAULT_HDR_REFERENCE_WHITE_NITS,
            has_custom_reference_white: false,
            tone_map_enabled: true,
            baseline_hdr_headroom,
            use_reference_white_tone_mapping: true,
            chromaticities: HagcChromaticities::Bt2020,
            alternates,
        })
    }

    /// Construct explicit HAGC metadata with custom alternate images.
    pub fn new(
        baseline_hdr_headroom: f32,
        chromaticities: HagcChromaticities,
        alternates: Vec<HagcAlternate>,
    ) -> Result<Self, At<HagcError>> {
        if !baseline_hdr_headroom.is_finite()
            || !(0.0..=MAX_HDR_HEADROOM_STOPS).contains(&baseline_hdr_headroom)
        {
            return Err(at!(HagcError::InvalidHeadroom));
        }
        if alternates.len() > MAX_ALTERNATE_IMAGES {
            return Err(at!(HagcError::TooManyAlternates(alternates.len() as u8)));
        }
        if let HagcChromaticities::Custom(c) = chromaticities
            && c.iter().any(|v| !v.is_finite())
        {
            return Err(at!(HagcError::InvalidChromaticities));
        }
        for (i, alt) in alternates.iter().enumerate() {
            if !alt.hdr_headroom.is_finite()
                || !(0.0..=MAX_HDR_HEADROOM_STOPS).contains(&alt.hdr_headroom)
                || alt.hdr_headroom == baseline_hdr_headroom
            {
                return Err(at!(HagcError::InvalidHeadroom));
            }
            if i > 0 && alt.hdr_headroom <= alternates[i - 1].hdr_headroom {
                return Err(at!(HagcError::InvalidHeadroom));
            }
            let _ = alt.mixing.normalized_weights()?;
        }
        Ok(Self {
            hdr_reference_white: DEFAULT_HDR_REFERENCE_WHITE_NITS,
            has_custom_reference_white: false,
            tone_map_enabled: true,
            baseline_hdr_headroom,
            use_reference_white_tone_mapping: false,
            chromaticities,
            alternates,
        })
    }

    /// Override the HDR Reference White luminance (in cd/m², default `203.0`).
    pub fn with_hdr_reference_white(mut self, nits: f32) -> Result<Self, At<HagcError>> {
        if !nits.is_finite() || nits <= 0.0 || nits > 10_000.0 {
            return Err(at!(HagcError::InvalidReferenceWhite));
        }
        self.hdr_reference_white = nits;
        self.has_custom_reference_white = true;
        Ok(self)
    }

    /// HDR Reference White luminance in cd/m² (default `203.0`).
    #[must_use]
    pub const fn hdr_reference_white(&self) -> f32 {
        self.hdr_reference_white
    }

    /// Whether the metadata carries headroom-adaptive tone mapping parameters.
    #[must_use]
    pub const fn tone_map_enabled(&self) -> bool {
        self.tone_map_enabled
    }

    /// Baseline HDR headroom in log2 stops (`0.0..=6.0`).
    #[must_use]
    pub const fn baseline_hdr_headroom(&self) -> f32 {
        self.baseline_hdr_headroom
    }

    /// Whether the Reference White Tone Mapping flag (Clause C.3.8) was set.
    #[must_use]
    pub const fn uses_reference_white_tone_mapping(&self) -> bool {
        self.use_reference_white_tone_mapping
    }

    /// Gain application color space chromaticities.
    #[must_use]
    pub const fn chromaticities(&self) -> HagcChromaticities {
        self.chromaticities
    }

    /// Alternate image gain functions (sorted by `hdr_headroom`, up to 4 entries).
    #[must_use]
    pub fn alternates(&self) -> &[HagcAlternate] {
        &self.alternates
    }

    /// Compile a [`HagcTonemapper`] targeting `target_headroom_stops` (log2 stops,
    /// `0.0` = SDR, `2.3004` ≈ 1000 nits at 203-nit white).
    #[must_use]
    pub fn compile(&self, target_headroom_stops: f32) -> HagcTonemapper {
        HagcTonemapper::from_metadata(self, target_headroom_stops)
    }

    /// Parse raw SMPTE ST 2094-50:2026 metadata bytes (starting at the General
    /// Information byte, i.e., byte 12 of an ICC `'hagc'` tag).
    pub fn from_st2094_50_bytes(bytes: &[u8]) -> Result<Self, At<HagcError>> {
        let mut r = Reader::new(bytes);
        let gen_info = r.u8()?;
        let _app_version = (gen_info >> 5) & 0x07;
        let min_app_version = (gen_info >> 2) & 0x07;
        let gen_reserved = gen_info & 0x03;
        if min_app_version > 0 {
            return Err(at!(HagcError::UnsupportedVersion(min_app_version)));
        }
        if gen_reserved != 0 {
            return Err(at!(HagcError::NonZeroReservedBits));
        }

        let flags = r.u8()?;
        let custom_ref_white = (flags >> 7) & 1 != 0;
        let tone_map_enabled = (flags >> 6) & 1 != 0;
        if (flags & 0x3F) != 0 {
            return Err(at!(HagcError::NonZeroReservedBits));
        }

        let hdr_reference_white = if custom_ref_white {
            let raw = r.u16()?;
            raw.clamp(1, 50_000) as f32 / 5.0
        } else {
            DEFAULT_HDR_REFERENCE_WHITE_NITS
        };

        if !tone_map_enabled {
            return Ok(Self {
                hdr_reference_white,
                has_custom_reference_white: custom_ref_white,
                tone_map_enabled: false,
                baseline_hdr_headroom: 0.0,
                use_reference_white_tone_mapping: false,
                chromaticities: HagcChromaticities::Bt2020,
                alternates: Vec::new(),
            });
        }

        let baseline_raw = r.u16()?;
        let baseline_hdr_headroom = baseline_raw.min(60_000) as f32 / 10_000.0;

        let hdr_flags = r.u8()?;
        let rwtm_flag = (hdr_flags >> 7) & 1 != 0;
        let num_alts = (hdr_flags >> 4) & 0x07;
        let chrom_mode = (hdr_flags >> 2) & 0x03;
        let common_mixing = (hdr_flags >> 1) & 1 != 0;
        let common_curve = hdr_flags & 1 != 0;

        if rwtm_flag {
            if (hdr_flags & 0x7F) != 0 {
                return Err(at!(HagcError::NonZeroReservedBits));
            }
            let alternates = build_rwtmo_alternates(baseline_hdr_headroom);
            return Ok(Self {
                hdr_reference_white,
                has_custom_reference_white: custom_ref_white,
                tone_map_enabled: true,
                baseline_hdr_headroom,
                use_reference_white_tone_mapping: true,
                chromaticities: HagcChromaticities::Bt2020,
                alternates,
            });
        }

        if num_alts > MAX_ALTERNATE_IMAGES as u8 {
            return Err(at!(HagcError::TooManyAlternates(num_alts)));
        }

        let chromaticities = match chrom_mode {
            0 => HagcChromaticities::Bt709,
            1 => HagcChromaticities::DisplayP3,
            2 => HagcChromaticities::Bt2020,
            3 => {
                let mut coords = [0.0f32; 8];
                for c in &mut coords {
                    *c = r.u16()?.min(50_000) as f32 / 50_000.0;
                }
                HagcChromaticities::Custom(coords)
            }
            _ => unreachable!(),
        };

        let mut alternates: Vec<HagcAlternate> = Vec::with_capacity(num_alts as usize);
        let mut first_mixing: Option<HagcComponentMixing> = None;
        let mut first_xs: Option<Vec<f32>> = None;
        let mut first_pchip = false;

        for a in 0..num_alts as usize {
            let alt_headroom = r.u16()?.min(60_000) as f32 / 10_000.0;
            if alt_headroom == baseline_hdr_headroom {
                return Err(at!(HagcError::InvalidHeadroom));
            }
            if a > 0 && alt_headroom <= alternates[a - 1].hdr_headroom {
                return Err(at!(HagcError::InvalidHeadroom));
            }

            let mixing = if a == 0 || !common_mixing {
                let mix_byte = r.u8()?;
                let mix_type = (mix_byte >> 6) & 0x03;
                let coeff_flags = mix_byte & 0x3F;
                let m = match mix_type {
                    0 => HagcComponentMixing::MaxRgb,
                    1 => HagcComponentMixing::PerComponent,
                    2 => HagcComponentMixing::MaxAndMean,
                    3 => {
                        let mut coeffs = [0.0f32; 6];
                        for (idx, c) in coeffs.iter_mut().enumerate() {
                            let bit = 5 - idx;
                            if (coeff_flags >> bit) & 1 != 0 {
                                *c = r.u16()?.min(50_000) as f32 / 50_000.0;
                            }
                        }
                        HagcComponentMixing::Custom {
                            red: coeffs[0],
                            green: coeffs[1],
                            blue: coeffs[2],
                            max: coeffs[3],
                            min: coeffs[4],
                            component: coeffs[5],
                        }
                    }
                    _ => unreachable!(),
                };
                let _ = m.normalized_weights()?;
                if a == 0 {
                    first_mixing = Some(m);
                }
                m
            } else {
                first_mixing.ok_or_else(|| at!(HagcError::InvalidComponentMixing))?
            };

            let (xs, pchip) = if a == 0 || !common_curve {
                let curve_byte = r.u8()?;
                let last_idx = ((curve_byte >> 3) & 0x1F) as usize;
                let pchip_flag = (curve_byte >> 2) & 1 != 0;
                if (curve_byte & 0x03) != 0 {
                    return Err(at!(HagcError::NonZeroReservedBits));
                }
                let count = last_idx + 1;
                let mut xs = Vec::with_capacity(count);
                for _ in 0..count {
                    xs.push(r.u16()?.min(64_000) as f32 / 1_000.0);
                }
                if a == 0 {
                    first_xs = Some(xs.clone());
                    first_pchip = pchip_flag;
                }
                (xs, pchip_flag)
            } else {
                (
                    first_xs
                        .clone()
                        .ok_or_else(|| at!(HagcError::InvalidControlPointCount(0)))?,
                    first_pchip,
                )
            };

            let sign = if baseline_hdr_headroom < alt_headroom {
                1.0f32
            } else {
                -1.0f32
            };
            let count = xs.len();
            let mut ys = Vec::with_capacity(count);
            for _ in 0..count {
                ys.push(sign * (r.u16()?.min(60_000) as f32 / 10_000.0));
            }

            let curve = if pchip {
                let pairs: Vec<(f32, f32)> = xs.into_iter().zip(ys).collect();
                HagcGainCurve::from_pchip_points(&pairs)?
            } else {
                let mut pts = Vec::with_capacity(count);
                for (x, y) in xs.into_iter().zip(ys) {
                    let theta = r.u16()?.clamp(1, 35_999) as f32;
                    let angle = (theta - 18_000.0) * (core::f32::consts::PI / 36_000.0);
                    let m = libm::tanf(angle);
                    pts.push(HagcControlPoint { x, y, m });
                }
                HagcGainCurve::new(pts)?
            };

            alternates.push(HagcAlternate {
                hdr_headroom: alt_headroom,
                mixing,
                curve,
            });
        }

        Ok(Self {
            hdr_reference_white,
            has_custom_reference_white: custom_ref_white,
            tone_map_enabled: true,
            baseline_hdr_headroom,
            use_reference_white_tone_mapping: false,
            chromaticities,
            alternates,
        })
    }

    /// Serialize to raw SMPTE ST 2094-50:2026 metadata bytes.
    #[must_use]
    pub fn to_st2094_50_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        // Byte 0: app_version=0, min_app_version=0, reserved=0.
        out.push(0u8);
        // Byte 1: custom_ref_white | tone_map_enabled.
        let mut flags = 0u8;
        if self.has_custom_reference_white {
            flags |= 1 << 7;
        }
        if self.tone_map_enabled {
            flags |= 1 << 6;
        }
        out.push(flags);

        if self.has_custom_reference_white {
            let raw = libm::roundf(self.hdr_reference_white * 5.0).clamp(1.0, 50_000.0) as u16;
            out.extend_from_slice(&raw.to_be_bytes());
        }

        if !self.tone_map_enabled {
            return out;
        }

        let base_raw =
            libm::roundf(self.baseline_hdr_headroom * 10_000.0).clamp(0.0, 60_000.0) as u16;
        out.extend_from_slice(&base_raw.to_be_bytes());

        if self.use_reference_white_tone_mapping {
            out.push(1u8 << 7);
            return out;
        }

        let num_alts = self.alternates.len().min(MAX_ALTERNATE_IMAGES) as u8;
        let hdr_flags = (num_alts << 4) | (self.chromaticities.mode_bits() << 2);
        out.push(hdr_flags);

        if let HagcChromaticities::Custom(coords) = self.chromaticities {
            for c in coords {
                let raw = libm::roundf(c * 50_000.0).clamp(0.0, 50_000.0) as u16;
                out.extend_from_slice(&raw.to_be_bytes());
            }
        }

        for alt in self.alternates.iter().take(MAX_ALTERNATE_IMAGES) {
            let alt_raw = libm::roundf(alt.hdr_headroom * 10_000.0).clamp(0.0, 60_000.0) as u16;
            out.extend_from_slice(&alt_raw.to_be_bytes());

            match alt.mixing {
                HagcComponentMixing::MaxRgb => out.push(0u8 << 6),
                HagcComponentMixing::PerComponent => out.push(1u8 << 6),
                HagcComponentMixing::MaxAndMean => out.push(2u8 << 6),
                HagcComponentMixing::Custom {
                    red,
                    green,
                    blue,
                    max,
                    min,
                    component,
                } => {
                    let coeffs = [red, green, blue, max, min, component];
                    let mut raw_coeffs = [0u16; 6];
                    let mut mask = 0u8;
                    for (idx, &v) in coeffs.iter().enumerate() {
                        let q = libm::roundf(v * 50_000.0).clamp(0.0, 50_000.0) as u16;
                        if q > 0 {
                            mask |= 1u8 << (5 - idx);
                            raw_coeffs[idx] = q;
                        }
                    }
                    out.push((3u8 << 6) | mask);
                    for (idx, &q) in raw_coeffs.iter().enumerate() {
                        if (mask >> (5 - idx)) & 1 != 0 {
                            out.extend_from_slice(&q.to_be_bytes());
                        }
                    }
                }
            }

            let pts = alt.curve.points();
            let last_idx = (pts.len() - 1).min(31) as u8;
            // Always write explicit slope angles (pchip = 0) so round-trip is exact.
            out.push(last_idx << 3);

            for p in pts {
                let raw_x = libm::roundf(p.x * 1_000.0).clamp(0.0, 64_000.0) as u16;
                out.extend_from_slice(&raw_x.to_be_bytes());
            }
            for p in pts {
                let raw_y = libm::roundf(p.y.abs() * 10_000.0).clamp(0.0, 60_000.0) as u16;
                out.extend_from_slice(&raw_y.to_be_bytes());
            }
            for p in pts {
                let theta =
                    libm::roundf(libm::atanf(p.m) * (36_000.0 / core::f32::consts::PI) + 18_000.0)
                        .clamp(1.0, 35_999.0) as u16;
                out.extend_from_slice(&theta.to_be_bytes());
            }
        }

        out
    }

    /// Parse a full ICC `headroomAdaptiveGainCurveType` (`'hagc'`) tag payload
    /// (starting with `'hagc'`, 4 zero bytes, 4-byte ST 2094-50 length).
    pub fn from_icc_hagc_tag(bytes: &[u8]) -> Result<Self, At<HagcError>> {
        if bytes.len() < 12 {
            return Err(at!(HagcError::UnexpectedEof));
        }
        if bytes[0..4] != ICC_HAGC_TYPE_SIGNATURE || bytes[4..8] != [0, 0, 0, 0] {
            return Err(at!(HagcError::InvalidHeader));
        }
        let payload_len = u32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        let payload = bytes
            .get(12..12usize.saturating_add(payload_len))
            .ok_or_else(|| at!(HagcError::UnexpectedEof))?;
        Self::from_st2094_50_bytes(payload)
    }

    /// Serialize to a full 4-byte-padded ICC `headroomAdaptiveGainCurveType`
    /// (`'hagc'`) tag payload (ICC.1 §7.1.2 / HAGC Amendment Table 1).
    #[must_use]
    pub fn to_icc_hagc_tag(&self) -> Vec<u8> {
        let payload = self.to_st2094_50_bytes();
        let mut out = Vec::with_capacity(12 + ((payload.len() + 3) & !3));
        out.extend_from_slice(&ICC_HAGC_TYPE_SIGNATURE);
        out.extend_from_slice(&[0u8; 4]);
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        out.extend_from_slice(&payload);
        while out.len() % 4 != 0 {
            out.push(0);
        }
        out
    }
}

/// SMPTE ST 2094-50 Clause C.3.8 (Formulas C.1–C.6) Reference White Tone Mapping
/// Operator alternate-image derivation.
fn build_rwtmo_alternates(baseline_hdr_headroom: f32) -> Vec<HagcAlternate> {
    if baseline_hdr_headroom <= 0.0 {
        return Vec::new();
    }
    let scale = (baseline_hdr_headroom / log2f(1000.0 / DEFAULT_HDR_REFERENCE_WHITE_NITS)).min(1.0);
    let alt_headrooms = [0.0f32, log2f(8.0 / 3.0) * scale];
    let kappa = 0.65f32;
    let x_knee = 1.0f32;
    let x_max = exp2f(baseline_hdr_headroom);
    let ln2 = core::f32::consts::LN_2;

    let mut out = Vec::with_capacity(2);
    for (a, &h_alt) in alt_headrooms.iter().enumerate() {
        // Guard against numerical collision when baseline_hdr_headroom is tiny.
        if (h_alt - baseline_hdr_headroom).abs() < 1e-6 {
            continue;
        }
        let y_white = if a == 1 { 1.0 } else { 1.0 - 0.5 * scale };
        let y_knee = y_white;
        let y_max = exp2f(h_alt);

        let x_mid = (1.0 - kappa) * x_knee + kappa * (x_knee * y_max / y_knee);
        let y_mid = (1.0 - kappa) * y_knee + kappa * y_max;

        let x_a = x_knee - 2.0 * x_mid + x_max;
        let y_a = y_knee - 2.0 * y_mid + y_max;
        let x_b = 2.0 * x_mid - 2.0 * x_knee;
        let y_b = 2.0 * y_mid - 2.0 * y_knee;
        let x_c = x_knee;
        let y_c = y_knee;

        let mut pts = Vec::with_capacity(8);
        for c in 0..8usize {
            let t = c as f32 / 7.0;
            let x = x_c + t * (x_b + t * x_a);
            let y = y_c + t * (y_b + t * y_a);
            let dx = 2.0 * x_a * t + x_b;
            let dy = 2.0 * y_a * t + y_b;
            let m = if dx != 0.0 { dy / dx } else { 0.0 };
            let log_y = log2f(y / x);
            let log_m = (x * m - y) / (ln2 * x * y);
            pts.push(HagcControlPoint {
                x,
                y: log_y,
                m: log_m,
            });
        }
        out.push(HagcAlternate {
            hdr_headroom: h_alt,
            mixing: HagcComponentMixing::MaxRgb,
            curve: HagcGainCurve { points: pts },
        });
    }
    out
}

#[derive(Clone, Debug)]
enum CompiledMode {
    /// No gain applied (target equals baseline or tone mapping disabled).
    Identity,
    /// Zero alternates present: clamp to `[0, 2^target_headroom]` (HAGC §0.1.2.6).
    Clamp(f32),
    /// Single active alternate with weight `w` (in `(0, 1]`).
    Single {
        weight: f32,
        weights: [f32; 6],
        curve: HagcGainCurve,
    },
    /// Linearly interpolated pair of alternates (`w0 + w1 == 1.0`).
    Blend {
        w0: f32,
        weights0: [f32; 6],
        curve0: HagcGainCurve,
        w1: f32,
        weights1: [f32; 6],
        curve1: HagcGainCurve,
    },
}

/// Compiled SMPTE ST 2094-50:2026 / ICC `'HAGC'` tone mapper for a specific
/// target headroom (in log2 stops).
///
/// Operates on **reference-white-normalized display-linear RGB** (`1.0` = HDR
/// Reference White, typically `203 cd/m²`) in the gain application color space.
/// Implements [`ToneMap`].
#[derive(Clone, Debug)]
pub struct HagcTonemapper {
    target_headroom: f32,
    mode: CompiledMode,
}

impl HagcTonemapper {
    /// Compile an HAGC evaluator for `target_headroom_stops` (`0.0` = SDR).
    #[must_use]
    pub fn from_metadata(meta: &HagcMetadata, target_headroom_stops: f32) -> Self {
        let target = if target_headroom_stops.is_finite() {
            target_headroom_stops.clamp(0.0, MAX_HDR_HEADROOM_STOPS)
        } else {
            0.0
        };

        if !meta.tone_map_enabled {
            return Self {
                target_headroom: target,
                mode: CompiledMode::Identity,
            };
        }

        if meta.alternates.is_empty() {
            // HAGC §0.1.2.6: count == 0 → clamp to target color volume.
            // (If RWTMO with baseline == 0, clamp to target ceiling as well.)
            return Self {
                target_headroom: target,
                mode: CompiledMode::Clamp(exp2f(target)),
            };
        }

        // Build sorted union H of baseline (None) and alternates (Some(idx)).
        let mut h_vals = [0.0f32; MAX_ALTERNATE_IMAGES + 1];
        let mut h_idx: [Option<usize>; MAX_ALTERNATE_IMAGES + 1] = [None; MAX_ALTERNATE_IMAGES + 1];
        let mut n = 0usize;
        let mut inserted_base = false;
        for (i, alt) in meta.alternates.iter().enumerate() {
            if !inserted_base && meta.baseline_hdr_headroom < alt.hdr_headroom {
                h_vals[n] = meta.baseline_hdr_headroom;
                h_idx[n] = None;
                n += 1;
                inserted_base = true;
            }
            h_vals[n] = alt.hdr_headroom;
            h_idx[n] = Some(i);
            n += 1;
        }
        if !inserted_base {
            h_vals[n] = meta.baseline_hdr_headroom;
            h_idx[n] = None;
            n += 1;
        }

        let make_single = |idx: usize, w: f32| -> CompiledMode {
            let alt = &meta.alternates[idx];
            let weights = alt
                .mixing
                .normalized_weights()
                .unwrap_or([0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
            CompiledMode::Single {
                weight: w,
                weights,
                curve: alt.curve.clone(),
            }
        };

        let mode = if target <= h_vals[0] {
            match h_idx[0] {
                Some(idx) => make_single(idx, 1.0),
                None => CompiledMode::Identity,
            }
        } else if target >= h_vals[n - 1] {
            match h_idx[n - 1] {
                Some(idx) => make_single(idx, 1.0),
                None => CompiledMode::Identity,
            }
        } else {
            let mut seg = 0usize;
            for i in 0..n - 1 {
                if h_vals[i] <= target && target <= h_vals[i + 1] {
                    seg = i;
                    break;
                }
            }
            let denom = h_vals[seg + 1] - h_vals[seg];
            let w0 = if denom > 0.0 {
                (h_vals[seg + 1] - target) / denom
            } else {
                1.0
            };
            let w1 = 1.0 - w0;
            match (h_idx[seg], h_idx[seg + 1]) {
                (None, None) => CompiledMode::Identity,
                (Some(i0), None) => {
                    if w0 > 0.0 {
                        make_single(i0, w0)
                    } else {
                        CompiledMode::Identity
                    }
                }
                (None, Some(i1)) => {
                    if w1 > 0.0 {
                        make_single(i1, w1)
                    } else {
                        CompiledMode::Identity
                    }
                }
                (Some(i0), Some(i1)) => {
                    if w0 <= 0.0 {
                        make_single(i1, w1)
                    } else if w1 <= 0.0 {
                        make_single(i0, w0)
                    } else {
                        let a0 = &meta.alternates[i0];
                        let a1 = &meta.alternates[i1];
                        CompiledMode::Blend {
                            w0,
                            weights0: a0
                                .mixing
                                .normalized_weights()
                                .unwrap_or([0.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
                            curve0: a0.curve.clone(),
                            w1,
                            weights1: a1
                                .mixing
                                .normalized_weights()
                                .unwrap_or([0.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
                            curve1: a1.curve.clone(),
                        }
                    }
                }
            }
        };

        Self {
            target_headroom: target,
            mode,
        }
    }

    /// Configured target headroom in log2 stops.
    #[must_use]
    pub const fn target_headroom(&self) -> f32 {
        self.target_headroom
    }

    #[inline]
    fn eval_curve_rgb(weights: [f32; 6], curve: &HagcGainCurve, rgb: [f32; 3]) -> [f32; 3] {
        let mixed = HagcComponentMixing::mix_rgb(weights, rgb);
        if weights[5] == 0.0 {
            let g = curve.eval(mixed[0]);
            [g, g, g]
        } else {
            [
                curve.eval(mixed[0]),
                curve.eval(mixed[1]),
                curve.eval(mixed[2]),
            ]
        }
    }
}

impl ToneMap for HagcTonemapper {
    #[inline]
    fn map_rgb(&self, rgb: [f32; 3]) -> [f32; 3] {
        match &self.mode {
            CompiledMode::Identity => rgb,
            CompiledMode::Clamp(peak) => [
                rgb[0].clamp(0.0, *peak),
                rgb[1].clamp(0.0, *peak),
                rgb[2].clamp(0.0, *peak),
            ],
            CompiledMode::Single {
                weight,
                weights,
                curve,
            } => {
                let g = Self::eval_curve_rgb(*weights, curve, rgb);
                if weights[5] == 0.0 {
                    let gain = exp2f(*weight * g[0]);
                    [rgb[0] * gain, rgb[1] * gain, rgb[2] * gain]
                } else {
                    [
                        rgb[0] * exp2f(*weight * g[0]),
                        rgb[1] * exp2f(*weight * g[1]),
                        rgb[2] * exp2f(*weight * g[2]),
                    ]
                }
            }
            CompiledMode::Blend {
                w0,
                weights0,
                curve0,
                w1,
                weights1,
                curve1,
            } => {
                let g0 = Self::eval_curve_rgb(*weights0, curve0, rgb);
                let g1 = Self::eval_curve_rgb(*weights1, curve1, rgb);
                if weights0[5] == 0.0 && weights1[5] == 0.0 {
                    let gain = exp2f(*w0 * g0[0] + *w1 * g1[0]);
                    [rgb[0] * gain, rgb[1] * gain, rgb[2] * gain]
                } else {
                    [
                        rgb[0] * exp2f(*w0 * g0[0] + *w1 * g1[0]),
                        rgb[1] * exp2f(*w0 * g0[1] + *w1 * g1[1]),
                        rgb[2] * exp2f(*w0 * g0[2] + *w1 * g1[2]),
                    ]
                }
            }
        }
    }
}

/// ISO 22028-5 Annex G / SMPTE ST 2094-50 Clause C.3.8 Reference White Tone
/// Mapping Operator (RWTMO).
///
/// Maps reference-white-normalized display-linear RGB (`1.0` = HDR Reference
/// White, default `203 cd/m²`) from `content_headroom_stops` to
/// `target_headroom_stops` (`0.0` = SDR). Preserves chromaticity via `maxRGB`
/// scaling and adapts smoothly across intermediate display headrooms.
#[derive(Clone, Debug)]
pub struct Rwtmo {
    inner: HagcTonemapper,
    content_headroom: f32,
}

impl Rwtmo {
    /// Create an RWTMO tonemapper from headroom values in log2 stops.
    pub fn from_headroom(
        content_headroom_stops: f32,
        target_headroom_stops: f32,
    ) -> Result<Self, At<HagcError>> {
        let meta = HagcMetadata::reference_white_tone_map(content_headroom_stops)?;
        let inner = meta.compile(target_headroom_stops);
        Ok(Self {
            inner,
            content_headroom: content_headroom_stops,
        })
    }

    /// Create an RWTMO tonemapper from content peak luminance ([`Nits`]),
    /// [`DiffuseWhite`] anchor (default `203 cd/m²`), and target headroom in
    /// log2 stops (`0.0` = SDR).
    pub fn from_nits(
        content_peak: Nits,
        diffuse_white: DiffuseWhite,
        target_headroom_stops: f32,
    ) -> Result<Self, At<HagcError>> {
        let ratio = (content_peak.nits() / diffuse_white.nits()).max(1.0);
        let content_headroom = log2f(ratio).clamp(0.0, MAX_HDR_HEADROOM_STOPS);
        Self::from_headroom(content_headroom, target_headroom_stops)
    }

    /// Configured content headroom in log2 stops.
    #[must_use]
    pub const fn content_headroom(&self) -> f32 {
        self.content_headroom
    }

    /// Configured target headroom in log2 stops.
    #[must_use]
    pub const fn target_headroom(&self) -> f32 {
        self.inner.target_headroom()
    }
}

impl ToneMap for Rwtmo {
    #[inline]
    fn map_rgb(&self, rgb: [f32; 3]) -> [f32; 3] {
        self.inner.map_rgb(rgb)
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn u8(&mut self) -> Result<u8, At<HagcError>> {
        let b = *self
            .buf
            .get(self.pos)
            .ok_or_else(|| at!(HagcError::UnexpectedEof))?;
        self.pos += 1;
        Ok(b)
    }

    fn u16(&mut self) -> Result<u16, At<HagcError>> {
        let slice = self
            .buf
            .get(self.pos..self.pos + 2)
            .ok_or_else(|| at!(HagcError::UnexpectedEof))?;
        self.pos += 2;
        Ok(u16::from_be_bytes([slice[0], slice[1]]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn rwtmo_1000_nits_to_sdr_is_bounded_and_monotonic() {
        let rwtmo = Rwtmo::from_nits(
            Nits::new_positive_or_panic(1000.0),
            DiffuseWhite::BT2408,
            0.0,
        )
        .unwrap();

        let mut prev = -1.0f32;
        for i in 0..=100 {
            let x = i as f32 * 0.1; // 0.0 ..= 10.0 (up to ~2030 nits)
            let out = rwtmo.map_rgb([x, x, x]);
            assert!(
                out[0] >= prev - 1e-5,
                "non-monotonic at x={x}: {prev} -> {}",
                out[0]
            );
            assert!(out[0] <= 1.001, "exceeds SDR ceiling at x={x}: {}", out[0]);
            prev = out[0];
        }
        // Baseline 1000/203 = 4.926 should map tightly to 1.0.
        let peak = 1000.0 / 203.0;
        let mapped_peak = rwtmo.map_rgb([peak, peak, peak]);
        assert!((mapped_peak[0] - 1.0).abs() < 1e-3, "peak={mapped_peak:?}");
        // Preserves black.
        assert_eq!(rwtmo.map_rgb([0.0, 0.0, 0.0]), [0.0, 0.0, 0.0]);
    }

    #[test]
    fn rwtmo_preserves_chromaticity_and_baseline_identity() {
        let h_base = log2f(1000.0 / 203.0);
        // At target == baseline, output must be identity.
        let id = Rwtmo::from_headroom(h_base, h_base).unwrap();
        let px = [2.5, 1.0, 0.5];
        let out_id = id.map_rgb(px);
        for c in 0..3 {
            assert!((out_id[c] - px[c]).abs() < 1e-5);
        }

        // At target == 0 (SDR), maxRGB preserves exact channel ratios.
        let sdr = Rwtmo::from_headroom(h_base, 0.0).unwrap();
        let out_sdr = sdr.map_rgb(px);
        let r0 = out_sdr[0] / px[0];
        let r1 = out_sdr[1] / px[1];
        let r2 = out_sdr[2] / px[2];
        assert!((r0 - r1).abs() < 1e-5 && (r1 - r2).abs() < 1e-5);
    }

    #[test]
    fn icc_hagc_tag_roundtrip_rwtmo_and_custom() {
        // RWTMO compact tag (flag = 1)
        let rwtm = HagcMetadata::reference_white_tone_map(2.3)
            .unwrap()
            .with_hdr_reference_white(203.0)
            .unwrap();
        let tag = rwtm.to_icc_hagc_tag();
        assert_eq!(&tag[0..4], b"hagc");
        assert_eq!(tag.len() % 4, 0);
        let decoded = HagcMetadata::from_icc_hagc_tag(&tag).unwrap();
        assert!(decoded.uses_reference_white_tone_mapping());
        assert!((decoded.baseline_hdr_headroom() - 2.3).abs() < 1e-4);
        assert!((decoded.hdr_reference_white() - 203.0).abs() < 1e-3);
        assert_eq!(decoded.alternates().len(), 2);

        // Custom multi-alternate tag with custom chromaticities and custom mixing
        let curve0 =
            HagcGainCurve::from_pchip_points(&[(0.0, 0.0), (1.0, -0.4), (4.0, -2.0)]).unwrap();
        let alt0 = HagcAlternate {
            hdr_headroom: 0.0,
            mixing: HagcComponentMixing::Custom {
                red: 0.25,
                green: 0.5,
                blue: 0.0,
                max: 0.25,
                min: 0.0,
                component: 0.0,
            },
            curve: curve0,
        };
        let custom = HagcMetadata::new(
            2.0,
            HagcChromaticities::Custom([0.64, 0.33, 0.30, 0.60, 0.15, 0.06, 0.3127, 0.3290]),
            vec![alt0],
        )
        .unwrap();
        let bytes = custom.to_icc_hagc_tag();
        assert_eq!(bytes.len() % 4, 0);
        let parsed = HagcMetadata::from_icc_hagc_tag(&bytes).unwrap();
        assert_eq!(parsed.alternates().len(), 1);
        let t1 = custom.compile(0.0);
        let t2 = parsed.compile(0.0);
        for &rgb in &[[0.5, 0.5, 0.5], [3.0, 1.5, 0.2], [6.0, 2.0, 1.0]] {
            let a = t1.map_rgb(rgb);
            let b = t2.map_rgb(rgb);
            for c in 0..3 {
                assert!(
                    (a[c] - b[c]).abs() < 2e-3,
                    "roundtrip mismatch on {rgb:?}: {a:?} vs {b:?}"
                );
            }
        }
    }

    #[test]
    fn pchip_slopes_monotone_and_flat_at_extrema() {
        let curve =
            HagcGainCurve::from_pchip_points(&[(0.0, 0.0), (1.0, -0.5), (2.0, -0.2), (4.0, -1.5)])
                .unwrap();
        let pts = curve.points();
        // Local minimum at x=1.0 and local maximum at x=2.0 must have zero slope.
        assert_eq!(pts[1].m, 0.0);
        assert_eq!(pts[2].m, 0.0);
    }

    #[test]
    fn zero_alternates_clamps_to_target_volume() {
        let meta = HagcMetadata::new(2.0, HagcChromaticities::Bt2020, Vec::new()).unwrap();
        let tm = meta.compile(1.0); // 2^1 = 2.0 ceiling
        assert_eq!(tm.map_rgb([-0.5, 1.2, 5.0]), [0.0, 1.2, 2.0]);
    }
}
