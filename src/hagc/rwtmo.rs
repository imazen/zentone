//! ISO 22028-5 Annex G / SMPTE ST 2094-50 Clause C.3.8 Reference White Tone
//! Mapping Operator (RWTMO).

use alloc::vec::Vec;
use whereat::At;
use zenpixels::{DiffuseWhite, Nits};

use crate::ToneMap;
use crate::math::log2f;

use super::{
    Alternate, ComponentMixing, ControlPoint, Error, GainCurve, HagcToneMap,
    MAX_HDR_HEADROOM_STOPS, Metadata,
};

/// SMPTE ST 2094-50 Clause C.3.8 (Formulas C.1–C.6) Reference White Tone Mapping
/// Operator alternate-image derivation.
pub(crate) fn build_rwtmo_alternates(baseline_hdr_headroom: f32) -> Vec<Alternate> {
    // Headrooms below one ST 2094-50 wire step (1e-4 stops) collapse all synthesized
    // knots onto x = 1.0 in f32 and carry negligible headroom above SDR.
    if baseline_hdr_headroom < 1e-4 {
        return Vec::new();
    }
    let h_base = baseline_hdr_headroom as f64;
    let scale = (h_base / libm::log2(1000.0 / DiffuseWhite::BT2408.nits() as f64)).min(1.0);
    let alt_headrooms = [0.0f64, libm::log2(8.0 / 3.0) * scale];
    let kappa = 0.65f64;
    let x_knee = 1.0f64;
    let x_max = libm::exp2(h_base);
    let ln2 = core::f64::consts::LN_2;

    let mut out = Vec::with_capacity(2);
    for (a, &h_alt) in alt_headrooms.iter().enumerate() {
        // Guard against numerical collision when baseline_hdr_headroom is tiny.
        if (h_alt - h_base).abs() < 1e-6 {
            continue;
        }
        let y_white = if a == 1 { 1.0 } else { 1.0 - 0.5 * scale };
        let y_knee = y_white;
        let y_max = libm::exp2(h_alt);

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
            let t = c as f64 / 7.0;
            let x = x_c + t * (x_b + t * x_a);
            let y = y_c + t * (y_b + t * y_a);
            let dx = 2.0 * x_a * t + x_b;
            let dy = 2.0 * y_a * t + y_b;
            let m = if dx != 0.0 { dy / dx } else { 0.0 };
            let log_y = libm::log2(y / x);
            let log_m = (x * m - y) / (ln2 * x * y);
            pts.push(ControlPoint {
                x: x as f32,
                y: log_y as f32,
                m: log_m as f32,
            });
        }
        out.push(Alternate {
            hdr_headroom: h_alt as f32,
            mixing: ComponentMixing::max_rgb(),
            curve: GainCurve::from_synthesized(pts),
        });
    }
    out
}

/// ISO 22028-5 Annex G / SMPTE ST 2094-50 Clause C.3.8 Reference White Tone
/// Mapping Operator (RWTMO).
///
/// Maps **HDR-reference-white-normalized display-linear RGB**
/// (`1.0` = [`reference_white()`](Self::reference_white), default `203 cd/m²`)
/// from `content_headroom_stops` to `target_headroom_stops` (`0.0` = SDR).
/// Preserves chromaticity via `maxRGB` scaling and adapts smoothly across
/// intermediate display headrooms.
///
/// Per SMPTE ST 2094-50 Clause 6.2.5, when `target_headroom >= content_headroom`
/// (including `content_headroom == 0.0`), RWTMO evaluates as identity and does
/// **not** clamp out-of-range values — callers must clamp to the display ceiling
/// if required.
///
/// Implements both [`ToneMap`] and [`zenpixels_convert::ToneMapper`].
#[derive(Clone, Debug)]
pub struct Rwtmo {
    inner: HagcToneMap,
    content_headroom: f32,
}

impl Rwtmo {
    /// Create an RWTMO tonemapper from headroom values in log2 stops, using
    /// [`DiffuseWhite::BT2408`] (`203 cd/m²`).
    pub fn from_headroom(
        content_headroom_stops: f32,
        target_headroom_stops: f32,
    ) -> Result<Self, At<Error>> {
        let meta = Metadata::reference_white_tone_map(content_headroom_stops)?;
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
    ) -> Result<Self, At<Error>> {
        let ratio = (content_peak.nits() / diffuse_white.nits()).max(1.0);
        let content_headroom = log2f(ratio).clamp(0.0, MAX_HDR_HEADROOM_STOPS);
        let meta = Metadata::reference_white_tone_map(content_headroom)?
            .with_hdr_reference_white(diffuse_white)?;
        let inner = meta.compile(target_headroom_stops);
        Ok(Self {
            inner,
            content_headroom,
        })
    }

    /// Construct a pipeline-managed [`RwtmoPipelineManaged`] descriptor whose
    /// content and target headrooms are derived from `zenpixels-convert`'s
    /// [`ToneMapContext`](zenpixels_convert::ToneMapContext) at
    /// [`ToneMapper::prepare`](zenpixels_convert::ToneMapper::prepare) time.
    #[inline]
    #[must_use]
    pub const fn pipeline_managed() -> RwtmoPipelineManaged {
        RwtmoPipelineManaged {
            diffuse_white: DiffuseWhite::BT2408,
        }
    }

    /// Configured HDR Reference White luminance (`1.0` in linear input/output units).
    #[inline]
    #[must_use]
    pub const fn reference_white(&self) -> DiffuseWhite {
        self.inner.reference_white()
    }

    /// Configured content headroom in log2 stops.
    #[inline]
    #[must_use]
    pub const fn content_headroom(&self) -> f32 {
        self.content_headroom
    }

    /// Configured target headroom in log2 stops.
    #[inline]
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

/// Pipeline-managed [`Rwtmo`] descriptor whose content and target headrooms are
/// derived from [`ToneMapContext`](zenpixels_convert::ToneMapContext) at
/// [`ToneMapper::prepare`](zenpixels_convert::ToneMapper::prepare) time.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct RwtmoPipelineManaged {
    diffuse_white: DiffuseWhite,
}

impl Default for RwtmoPipelineManaged {
    #[inline]
    fn default() -> Self {
        Self {
            diffuse_white: DiffuseWhite::BT2408,
        }
    }
}

impl RwtmoPipelineManaged {
    /// Override the [`DiffuseWhite`] anchor (default [`DiffuseWhite::BT2408`] = `203 cd/m²`).
    #[inline]
    #[must_use]
    pub const fn with_diffuse_white(mut self, diffuse_white: DiffuseWhite) -> Self {
        self.diffuse_white = diffuse_white;
        self
    }

    /// Configured HDR Reference White anchor.
    #[inline]
    #[must_use]
    pub const fn diffuse_white(&self) -> DiffuseWhite {
        self.diffuse_white
    }
}
