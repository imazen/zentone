//! HAGC metadata, alternate images, and gain-application chromaticities.

use alloc::vec::Vec;
use whereat::{At, at};
use zenpixels::{DiffuseWhite, Primaries};

use super::rwtmo::build_rwtmo_alternates;
use super::{
    ComponentMixing, Error, GainCurve, HagcToneMap, MAX_ALTERNATE_IMAGES, MAX_HDR_HEADROOM_STOPS,
};

/// Chromaticity space in which an HAGC gain curve is applied
/// (SMPTE ST 2094-50 §6.5 / ICC `'HAGC'` Gain Curve Chromaticities Mode 0..=3).
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Chromaticities {
    /// Mode 0: ITU-R BT.709 / sRGB primaries (`[0.64, 0.33, 0.30, 0.60, 0.15, 0.06, 0.3127, 0.3290]`).
    Bt709,
    /// Mode 1: SMPTE EG 432-1 Display P3 primaries (`[0.68, 0.32, 0.265, 0.69, 0.15, 0.06, 0.3127, 0.3290]`).
    DisplayP3,
    /// Mode 2: ITU-R BT.2020 primaries (`[0.708, 0.292, 0.170, 0.797, 0.131, 0.046, 0.3127, 0.3290]`).
    Bt2020,
    /// Mode 3: Custom CIE 1931 `(x, y)` coordinates `[xR, yR, xG, yG, xB, yB, xw, yw]`.
    Custom([f32; 8]),
}

impl Chromaticities {
    /// Resolve to CIE 1931 `(x, y)` coordinates `[xR, yR, xG, yG, xB, yB, xw, yw]`.
    #[inline]
    #[must_use]
    pub const fn xy_coords(self) -> [f32; 8] {
        match self {
            Self::Bt709 => [0.64, 0.33, 0.30, 0.60, 0.15, 0.06, 0.3127, 0.3290],
            Self::DisplayP3 => [0.68, 0.32, 0.265, 0.69, 0.15, 0.06, 0.3127, 0.3290],
            Self::Bt2020 => [0.708, 0.292, 0.170, 0.797, 0.131, 0.046, 0.3127, 0.3290],
            Self::Custom(c) => c,
        }
    }

    /// Map standard chromaticity presets to [`zenpixels::Primaries`].
    ///
    /// Returns `None` for [`Self::Custom`] because [`Primaries`] only represents
    /// named standard primary sets.
    #[inline]
    #[must_use]
    pub const fn to_primaries(self) -> Option<Primaries> {
        match self {
            Self::Bt709 => Some(Primaries::Bt709),
            Self::DisplayP3 => Some(Primaries::DisplayP3),
            Self::Bt2020 => Some(Primaries::Bt2020),
            Self::Custom(_) => None,
        }
    }

    /// Validate per SMPTE ST 2094-50 §6.5.2:
    /// - all 8 coordinates finite in `[0, 1]`
    /// - non-degenerate primary triangle (`|area| > 1e-6`)
    /// - white point strictly inside the primary triangle
    pub(crate) fn validate(self) -> Result<(), At<Error>> {
        let Self::Custom(c) = self else {
            return Ok(());
        };
        if c.iter()
            .any(|&v| !v.is_finite() || !(0.0..=1.0).contains(&v))
        {
            return Err(at!(Error::InvalidChromaticities));
        }
        let [xr, yr, xg, yg, xb, yb, xw, yw] = c;
        let v0x = (xg - xr) as f64;
        let v0y = (yg - yr) as f64;
        let v1x = (xb - xr) as f64;
        let v1y = (yb - yr) as f64;
        let det = v0x * v1y - v0y * v1x;
        if det.abs() <= 1e-6 {
            return Err(at!(Error::InvalidChromaticities));
        }
        let dx = (xw - xr) as f64;
        let dy = (yw - yr) as f64;
        let u = (dx * v1y - dy * v1x) / det;
        let v = (v0x * dy - v0y * dx) / det;
        let w = 1.0 - u - v;
        if u <= 0.0 || v <= 0.0 || w <= 0.0 {
            return Err(at!(Error::InvalidChromaticities));
        }
        Ok(())
    }

    #[inline]
    pub(crate) const fn mode_bits(self) -> u8 {
        match self {
            Self::Bt709 => 0,
            Self::DisplayP3 => 1,
            Self::Bt2020 => 2,
            Self::Custom(_) => 3,
        }
    }
}

/// A single alternate image gain function in HAGC metadata.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Alternate {
    /// Target headroom for this alternate image, in log2 stops (`0.0..=6.0`).
    pub hdr_headroom: f32,
    /// Input component mixing function.
    pub mixing: ComponentMixing,
    /// Piecewise cubic Hermite log2-gain curve.
    pub curve: GainCurve,
}

impl Alternate {
    /// Construct an alternate image gain function.
    #[inline]
    #[must_use]
    pub const fn new(hdr_headroom: f32, mixing: ComponentMixing, curve: GainCurve) -> Self {
        Self {
            hdr_headroom,
            mixing,
            curve,
        }
    }
}

/// Complete SMPTE ST 2094-50:2026 / ICC `'HAGC'` Headroom Adaptive Gain Curve metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct Metadata {
    pub(crate) hdr_reference_white: DiffuseWhite,
    pub(crate) has_custom_reference_white: bool,
    pub(crate) tone_map_enabled: bool,
    pub(crate) baseline_hdr_headroom: f32,
    pub(crate) use_reference_white_tone_mapping: bool,
    pub(crate) chromaticities: Chromaticities,
    pub(crate) alternates: Vec<Alternate>,
}

impl Metadata {
    /// Construct HAGC metadata using the SMPTE ST 2094-50 Clause C.3.8 /
    /// ISO 22028-5 Reference White Tone Mapping Operator (RWTMO).
    ///
    /// `baseline_hdr_headroom` is in log2 stops (`0.0..=6.0`, e.g.,
    /// `log2(1000.0 / 203.0) ≈ 2.3004` for a 1000-nit master at 203-nit white).
    pub fn reference_white_tone_map(baseline_hdr_headroom: f32) -> Result<Self, At<Error>> {
        if !baseline_hdr_headroom.is_finite()
            || !(0.0..=MAX_HDR_HEADROOM_STOPS).contains(&baseline_hdr_headroom)
        {
            return Err(at!(Error::InvalidHeadroom));
        }
        let alternates = build_rwtmo_alternates(baseline_hdr_headroom);
        Ok(Self {
            hdr_reference_white: DiffuseWhite::BT2408,
            has_custom_reference_white: false,
            tone_map_enabled: true,
            baseline_hdr_headroom,
            use_reference_white_tone_mapping: true,
            chromaticities: Chromaticities::Bt2020,
            alternates,
        })
    }

    /// Construct explicit HAGC metadata with custom alternate images.
    ///
    /// Validates `baseline_hdr_headroom`, `chromaticities`, alternate count (`<= 4`),
    /// and strictly increasing distinct alternate headrooms in `[0.0, 6.0]`.
    pub fn new(
        baseline_hdr_headroom: f32,
        chromaticities: Chromaticities,
        alternates: Vec<Alternate>,
    ) -> Result<Self, At<Error>> {
        Self::validate_parts(baseline_hdr_headroom, chromaticities, &alternates)?;
        Ok(Self {
            hdr_reference_white: DiffuseWhite::BT2408,
            has_custom_reference_white: false,
            tone_map_enabled: true,
            baseline_hdr_headroom,
            use_reference_white_tone_mapping: false,
            chromaticities,
            alternates,
        })
    }

    /// Shared normative validation called by both [`Metadata::new`] and binary parsing.
    pub(crate) fn validate_parts(
        baseline_hdr_headroom: f32,
        chromaticities: Chromaticities,
        alternates: &[Alternate],
    ) -> Result<(), At<Error>> {
        if !baseline_hdr_headroom.is_finite()
            || !(0.0..=MAX_HDR_HEADROOM_STOPS).contains(&baseline_hdr_headroom)
        {
            return Err(at!(Error::InvalidHeadroom));
        }
        if alternates.len() > MAX_ALTERNATE_IMAGES {
            return Err(at!(Error::TooManyAlternates(alternates.len())));
        }
        chromaticities.validate()?;
        for (i, alt) in alternates.iter().enumerate() {
            if !alt.hdr_headroom.is_finite()
                || !(0.0..=MAX_HDR_HEADROOM_STOPS).contains(&alt.hdr_headroom)
                || alt.hdr_headroom == baseline_hdr_headroom
            {
                return Err(at!(Error::InvalidHeadroom));
            }
            if i > 0 && alt.hdr_headroom <= alternates[i - 1].hdr_headroom {
                return Err(at!(Error::InvalidHeadroom));
            }
        }
        Ok(())
    }

    /// Override the HDR Reference White luminance (default [`DiffuseWhite::BT2408`] = `203 cd/m²`).
    ///
    /// Rejects values above `10_000 cd/m²` (the SMPTE ST 2094-50 wire ceiling).
    pub fn with_hdr_reference_white(mut self, white: DiffuseWhite) -> Result<Self, At<Error>> {
        let nits = white.nits();
        if !nits.is_finite() || nits <= 0.0 || nits > 10_000.0 {
            return Err(at!(Error::InvalidReferenceWhite));
        }
        self.hdr_reference_white = white;
        self.has_custom_reference_white = true;
        Ok(self)
    }

    /// HDR Reference White luminance (default [`DiffuseWhite::BT2408`] = `203 cd/m²`).
    #[inline]
    #[must_use]
    pub const fn hdr_reference_white(&self) -> DiffuseWhite {
        self.hdr_reference_white
    }

    /// Whether the metadata carries headroom-adaptive tone mapping parameters.
    #[inline]
    #[must_use]
    pub const fn tone_map_enabled(&self) -> bool {
        self.tone_map_enabled
    }

    /// Baseline HDR headroom in log2 stops (`0.0..=6.0`).
    #[inline]
    #[must_use]
    pub const fn baseline_hdr_headroom(&self) -> f32 {
        self.baseline_hdr_headroom
    }

    /// Whether the Reference White Tone Mapping flag (Clause C.3.8) was set.
    #[inline]
    #[must_use]
    pub const fn uses_reference_white_tone_mapping(&self) -> bool {
        self.use_reference_white_tone_mapping
    }

    /// Gain application color space chromaticities.
    #[inline]
    #[must_use]
    pub const fn chromaticities(&self) -> Chromaticities {
        self.chromaticities
    }

    /// Alternate image gain functions (sorted by `hdr_headroom`, up to 4 entries).
    #[inline]
    #[must_use]
    pub fn alternates(&self) -> &[Alternate] {
        &self.alternates
    }

    /// Compile an [`HagcToneMap`] targeting `target_headroom_stops` (log2 stops,
    /// `0.0` = SDR, `2.3004` ≈ 1000 nits at 203-nit white) per **SMPTE ST 2094-50:2026**.
    ///
    /// Per SMPTE ST 2094-50 Clause 6.2.5, a payload with zero alternates evaluates
    /// as the zero-gain baseline (identity, without clamping). For ICC `'HAGC'`
    /// profile rendering where §0.1.2.6 specifies clamping zero-alternate payloads
    /// to `[0, 2^target_headroom]`, use [`Metadata::compile_icc`].
    #[must_use]
    pub fn compile(&self, target_headroom_stops: f32) -> HagcToneMap {
        HagcToneMap::from_metadata(self, target_headroom_stops, false)
    }

    /// Compile an [`HagcToneMap`] using **ICC `'HAGC'` §0.1.2.6** zero-alternate
    /// semantics: when `alternates().is_empty()` and tone mapping is enabled,
    /// clamps each channel to `[0.0, 2^target_headroom]` instead of identity.
    #[must_use]
    pub fn compile_icc(&self, target_headroom_stops: f32) -> HagcToneMap {
        HagcToneMap::from_metadata(self, target_headroom_stops, true)
    }
}
