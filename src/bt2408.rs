//! ITU-R BT.2390-12 §5.4.1 / BT.2408-8 Annex 5 PQ-domain tonemapper.
//!
//! Operates in the perceptual ST.2084 PQ domain with the reference
//! Hermite-spline EETF parameterized by typed source and target peak luminance
//! ([`zenpixels::Nits`]) and color primaries ([`zenpixels::Primaries`]).
//! Supports four ITU application spaces: `Yrgb`, `MaxRgb`, `Ictcp`, and
//! per-channel `Rgb`.

use linear_srgb::default::linear_to_pq as pq_oetf;
use zenpixels::{DiffuseWhite, Nits, Primaries};

use crate::ToneMap;
use crate::math::exp2f;

/// Color space in which the ITU-R BT.2390 / BT.2408 PQ-domain EETF is applied.
///
/// BT.2408-8 Annex 5 §A5.1 and BT.2390-12 §5.4.1 document the following
/// application spaces:
///
/// | Space | Desaturation | Gamut-safe? | Use case |
/// |---|---|---|---|
/// | `Ictcp` | Smooth `min(I_out/I_in, I_in/I_out)` | Yes | ITU-R BT.2390-12 §5.4.1 reference |
/// | `MaxRgb` | None (preserves chromaticity) | Yes | Saturated highlights without blowup |
/// | `Yrgb` | Uniform luma scaling | May exceed 1 on pure blues | Default, fast |
/// | `Rgb` | Per-channel PQ compression | Yes | Simple channel-independent PQ EETF |
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum EetfSpace {
    /// YRGB: compute luminance `Y` from configured [`Primaries`], apply EETF,
    /// scale all channels by luma ratio. Default.
    #[default]
    Yrgb,
    /// maxRGB: compute `max(R, G, B)`, apply EETF, scale all channels
    /// by max ratio. Preserves chromaticity; avoids YRGB blow-up on
    /// saturated colors with low luminance weight.
    MaxRgb,
    /// ICtCp (ITU-R BT.2100-3 Table 6 + BT.2390-12 §5.4.1 / BT.2408 Annex 5):
    /// converts BT.2020 linear RGB to `ICtCp`, applies the EETF to intensity
    /// `I`, and scales chroma `(Ct, Cp)` by `min(E2 / E1, E1 / E2)` to
    /// preserve hue while smoothly desaturating clipped highlights.
    Ictcp,
    /// Per-channel `R'G'B'` PQ EETF (BT.2408-8 Annex 5 §A5.1): applies the
    /// PQ-domain Hermite EETF independently to each channel.
    Rgb,
}

/// ITU-R BT.2390-12 §5.4.1 / BT.2408-8 Annex 5 PQ-domain tone mapper.
///
/// Also re-exported under the type alias [`Bt2390`](crate::Bt2390).
///
/// Precomputes PQ-domain constants from typed [`Nits`] source/target peaks.
/// Construct once and reuse across strips, or pass to `zenpixels-convert` via
/// [`ConvertPolicy::with_tone_mapper`](zenpixels_convert::ConvertPolicy::with_tone_mapper).
/// For pipeline-managed peak resolution, use [`Bt2408::pipeline_managed`].
///
/// # Examples
///
/// ```
/// use zenpixels::Nits;
/// use zentone::{Bt2408, ToneMap};
///
/// let src = Nits::new_positive_or_panic(4000.0);
/// let dst = Nits::new_positive_or_panic(1000.0);
/// let curve = Bt2408::ictcp(src, dst);
/// let out = curve.map_rgb([1.0, 1.0, 1.0]);
/// assert!(out.iter().all(|&c| (0.0..=1.0).contains(&c)));
/// ```
#[derive(Debug, Clone, Copy)]
pub struct Bt2408 {
    source_peak: Nits,
    target_peak: Nits,
    display_min: Option<Nits>,
    primaries: Primaries,
    space: EetfSpace,
    content_min_pq: f32,
    content_range_pq: f32,
    inv_content_range_pq: f32,
    min_lum: f32,
    max_lum: f32,
    ks: f32,
    inv_one_minus_ks: f32,
    one_minus_ks: f32,
    normalizer: f32,
    luma: [f32; 3],
}

impl Bt2408 {
    /// Create a new BT.2390 / BT.2408 tonemapper with default `Yrgb` space
    /// and [`Primaries::Bt2020`] luminance weights.
    #[must_use]
    pub fn new(source_peak: Nits, target_peak: Nits) -> Self {
        Self::build(
            source_peak,
            target_peak,
            None,
            Primaries::Bt2020,
            EetfSpace::Yrgb,
        )
    }

    /// Create with [`EetfSpace::MaxRgb`] (preserves chromaticity on saturated
    /// highlights).
    #[must_use]
    pub fn max_rgb(source_peak: Nits, target_peak: Nits) -> Self {
        Self::build(
            source_peak,
            target_peak,
            None,
            Primaries::Bt2020,
            EetfSpace::MaxRgb,
        )
    }

    /// Create with [`EetfSpace::Ictcp`] (ITU-R BT.2390-12 §5.4.1 / BT.2100-3
    /// Table 6 `ICtCp` with `min(E2/E1, E1/E2)` chroma scaling). Expects
    /// BT.2020 linear RGB input (`1.0 = source_peak`).
    #[must_use]
    pub fn ictcp(source_peak: Nits, target_peak: Nits) -> Self {
        Self::build(
            source_peak,
            target_peak,
            None,
            Primaries::Bt2020,
            EetfSpace::Ictcp,
        )
    }

    /// Create with per-channel [`EetfSpace::Rgb`] PQ-domain EETF
    /// (ITU-R BT.2408-8 Annex 5 §A5.1).
    #[must_use]
    pub fn rgb(source_peak: Nits, target_peak: Nits) -> Self {
        Self::build(
            source_peak,
            target_peak,
            None,
            Primaries::Bt2020,
            EetfSpace::Rgb,
        )
    }

    /// Create a BT.2390 / BT.2408 tonemapper parameterized by a [`DiffuseWhite`]
    /// anchor (e.g. `203 cd/m²`) and a target display headroom in log2 stops
    /// (`0.0` = SDR, `2.3004` ≈ 1000 nits at 203-nit white).
    ///
    /// Computes `target_peak = (reference_white * 2^target_headroom_stops).min(10_000)`
    /// (with `NaN` / `-inf` stops treated as `0.0` and `+inf` clamped to `6.0`)
    /// and delegates to [`Bt2408::max_rgb`] (preserving chromaticity; use
    /// [`.with_primaries()`](Self::with_primaries) if switching spaces later).
    ///
    /// # Luminance scale
    ///
    /// Matches [`Bt2408::new`] / [`Bt2408::max_rgb`]: input `1.0 = source_peak`
    /// and output `1.0 = target_peak` (`reference_white` sets `target_peak`; it
    /// does not rescale input or output pixels).
    #[must_use]
    pub fn for_headroom(
        source_peak: Nits,
        reference_white: DiffuseWhite,
        target_headroom_stops: f32,
    ) -> Self {
        let stops = if target_headroom_stops.is_nan() {
            0.0
        } else {
            target_headroom_stops.clamp(0.0, 6.0)
        };
        let white_nits = reference_white.nits();
        let dst_nits = (white_nits * exp2f(stops)).clamp(1e-3, 10_000.0);
        let target_peak = Nits::new_positive_or_panic(dst_nits);
        Self::max_rgb(source_peak, target_peak)
    }

    /// Select the [`EetfSpace`] (`Yrgb`, `MaxRgb`, `Ictcp`, or `Rgb`).
    #[inline]
    #[must_use]
    pub fn with_space(mut self, space: EetfSpace) -> Self {
        self.space = space;
        self
    }

    /// Set the working color [`Primaries`] (updates RGB→luminance weights via
    /// [`Primaries::luma_weights`] and tells `zenpixels-convert` which working
    /// primaries to deliver for `Yrgb` / `MaxRgb` / `Rgb`; `Ictcp` always uses
    /// BT.2020 per BT.2100-3 Table 6).
    #[inline]
    #[must_use]
    pub fn with_primaries(mut self, primaries: Primaries) -> Self {
        self.primaries = primaries;
        self.luma = primaries.luma_weights();
        self
    }

    /// Configure a non-zero target display black level `L_min` (ITU-R BT.2390-12
    /// §5.4.1 `E3 = E2 + minLum · (1 - E2)^4`).
    #[inline]
    #[must_use]
    pub fn with_display_min(self, display_min: Nits) -> Self {
        Self::build(
            self.source_peak,
            self.target_peak,
            Some(display_min),
            self.primaries,
            self.space,
        )
    }

    fn build(
        source_peak: Nits,
        target_peak: Nits,
        display_min: Option<Nits>,
        primaries: Primaries,
        space: EetfSpace,
    ) -> Self {
        let src_nits = source_peak.nits();
        let dst_nits = target_peak.nits();

        // BT.2390-12 §5.4.1 / BT.2408-8 Annex 5 Steps 1–2:
        // E1 = (PQ(L) - PQ(LB)) / (PQ(LW) - PQ(LB)), LB = 0.
        let content_min_pq = pq_oetf(0.0);
        let content_max_pq = pq_oetf((src_nits / 10000.0).clamp(0.0, 1.0));
        let content_range_pq = content_max_pq - content_min_pq;
        let inv_content_range_pq = if content_range_pq > 0.0 {
            1.0 / content_range_pq
        } else {
            1.0
        };
        let max_lum = ((pq_oetf((dst_nits / 10000.0).clamp(0.0, 1.0)) - content_min_pq)
            * inv_content_range_pq)
            .clamp(0.0, 1.0);
        let min_lum = match display_min {
            Some(dm) => ((pq_oetf((dm.nits() / 10000.0).clamp(0.0, 1.0)) - content_min_pq)
                * inv_content_range_pq)
                .clamp(0.0, max_lum),
            None => 0.0,
        };
        let ks = (1.5 * max_lum - 0.5).clamp(0.0, 1.0);
        let one_minus_ks = (1.0 - ks).max(0.0);
        Self {
            source_peak,
            target_peak,
            display_min,
            primaries,
            space,
            content_min_pq,
            content_range_pq,
            inv_content_range_pq,
            min_lum,
            max_lum,
            ks,
            inv_one_minus_ks: if one_minus_ks > 1e-6 {
                1.0 / one_minus_ks
            } else {
                0.0
            },
            one_minus_ks,
            normalizer: src_nits / dst_nits,
            luma: primaries.luma_weights(),
        }
    }

    /// Configured EETF application space.
    #[inline]
    #[must_use]
    pub const fn space(&self) -> EetfSpace {
        self.space
    }

    /// Configured source content peak luminance.
    #[inline]
    #[must_use]
    pub const fn source_peak(&self) -> Nits {
        self.source_peak
    }

    /// Configured target display peak luminance.
    #[inline]
    #[must_use]
    pub const fn target_peak(&self) -> Nits {
        self.target_peak
    }

    /// Configured working color primaries.
    #[inline]
    #[must_use]
    pub const fn primaries(&self) -> Primaries {
        self.primaries
    }

    /// Configured target display black level, if any.
    #[inline]
    #[must_use]
    pub const fn display_min(&self) -> Option<Nits> {
        self.display_min
    }

    /// Tone map a single luminance value in cd/m² (nits in → nits out) using
    /// ITU-R BT.2390-12 §5.4.1 Steps 1–5.
    #[inline]
    #[must_use]
    pub fn map_nits(&self, nits: f32) -> f32 {
        if nits.is_nan() {
            return 0.0;
        }
        let dst_nits = self.target_peak.nits();
        if nits <= 0.0 && self.min_lum == 0.0 {
            return 0.0;
        }
        if self.source_peak.nits() <= dst_nits && self.min_lum == 0.0 {
            return nits.clamp(0.0, dst_nits);
        }
        let mut pq = [nits.clamp(0.0, 10000.0) * (1.0 / 10000.0)];
        linear_srgb::default::linear_to_pq_slice(&mut pq);
        let params = self.simd_params();
        crate::simd::curves::bt2408_pq_eetf_slice(&mut pq, &params);
        linear_srgb::default::pq_to_linear_slice(&mut pq);
        (pq[0] * 10000.0).clamp(0.0, dst_nits)
    }

    /// Pack precomputed coefficients for the SIMD strip kernels.
    #[inline]
    pub(crate) fn simd_params(&self) -> crate::simd::curves::Bt2408Params {
        crate::simd::curves::Bt2408Params {
            luma: self.luma,
            content_max_nits: self.source_peak.nits(),
            display_max_nits: self.target_peak.nits(),
            content_min_pq: self.content_min_pq,
            content_range_pq: self.content_range_pq,
            inv_content_range_pq: self.inv_content_range_pq,
            min_lum: self.min_lum,
            max_lum: self.max_lum,
            ks: self.ks,
            one_minus_ks: self.one_minus_ks,
            inv_one_minus_ks: self.inv_one_minus_ks,
            normalizer: self.normalizer,
        }
    }
}

impl ToneMap for Bt2408 {
    #[inline]
    fn map_rgb(&self, rgb: [f32; 3]) -> [f32; 3] {
        let mut px = [rgb];
        self.map_strip(&mut px);
        px[0]
    }

    fn map_strip(&self, strip: &mut [[f32; 3]]) {
        let params = self.simd_params();
        match self.space {
            EetfSpace::Yrgb => crate::simd::curves::bt2408_yrgb_strip(strip, &params),
            EetfSpace::MaxRgb => crate::simd::curves::bt2408_maxrgb_strip(strip, &params),
            EetfSpace::Ictcp => crate::simd::curves::bt2408_ictcp_strip(strip, &params),
            EetfSpace::Rgb => crate::simd::curves::bt2408_rgb_strip(strip, &params),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nits(v: f32) -> Nits {
        Nits::new_positive_or_panic(v)
    }

    #[test]
    fn black_to_black() {
        let tm = Bt2408::new(nits(4000.0), nits(1000.0));
        assert_eq!(tm.map_nits(0.0), 0.0);
        assert_eq!(tm.map_rgb([0.0, 0.0, 0.0]), [0.0, 0.0, 0.0]);
    }

    #[test]
    fn content_peak_maps_near_display_peak() {
        let tm = Bt2408::new(nits(4000.0), nits(1000.0));
        let out = tm.map_nits(4000.0);
        assert!(
            (990.0..=1000.0).contains(&out),
            "content peak {out} should be near display peak"
        );
    }

    #[test]
    fn below_knee_near_identity_nits() {
        let tm = Bt2408::new(nits(4000.0), nits(1000.0));
        let low = 50.0;
        let out = tm.map_nits(low);
        assert!(
            (out - low).abs() / low < 1e-3,
            "low luma nits {out} should match {low}"
        );
    }

    #[test]
    fn with_display_min_lifts_black_and_preserves_peak() {
        let tm = Bt2408::new(nits(1000.0), nits(100.0)).with_display_min(nits(0.1));
        assert_eq!(tm.display_min(), Some(nits(0.1)));
        let black = tm.map_nits(0.0);
        assert!(
            (black - 0.1).abs() < 1e-3,
            "black lift should map 0 -> 0.1 nits: {black}"
        );
        let peak = tm.map_nits(1000.0);
        assert!(
            (peak - 100.0).abs() < 0.5,
            "peak should still map near 100 nits: {peak}"
        );
    }

    #[test]
    fn primaries_affect_yrgb_output() {
        let tm_709 = Bt2408::new(nits(4000.0), nits(1000.0)).with_primaries(Primaries::Bt709);
        let tm_2020 = Bt2408::new(nits(4000.0), nits(1000.0));
        assert_eq!(tm_2020.primaries(), Primaries::Bt2020);
        assert_eq!(tm_709.primaries(), Primaries::Bt709);

        let rgb = [0.1_f32, 0.9, 0.05];
        let out_709 = tm_709.map_rgb(rgb);
        let out_2020 = tm_2020.map_rgb(rgb);
        assert!((0..3).any(|i| (out_709[i] - out_2020[i]).abs() > 1e-5));
    }

    #[test]
    fn ictcp_space_bounds_saturated_and_preserves_neutral() {
        let tm = Bt2408::ictcp(nits(4000.0), nits(1000.0));
        assert_eq!(tm.space(), EetfSpace::Ictcp);
        assert_eq!(tm.map_rgb([0.0, 0.0, 0.0]), [0.0, 0.0, 0.0]);
        let peak = tm.map_rgb([1.0, 1.0, 1.0]);
        for c in peak {
            assert!((0.95..=1.0).contains(&c), "ICtCp peak white: {peak:?}");
        }
        let blue = tm.map_rgb([0.0, 0.0, 0.8]);
        assert!(
            blue.iter()
                .all(|c| c.is_finite() && (0.0..=1.0).contains(c)),
            "ICtCp blue out of bounds: {blue:?}"
        );
    }

    #[test]
    fn passthrough_preserves_physical_nits() {
        for space in [
            EetfSpace::Yrgb,
            EetfSpace::MaxRgb,
            EetfSpace::Ictcp,
            EetfSpace::Rgb,
        ] {
            let tm = Bt2408::new(nits(500.0), nits(1000.0)).with_space(space);
            let out = tm.map_rgb([0.5, 0.5, 0.5]);
            for c in out {
                assert!((c - 0.25).abs() < 1e-6, "{space:?}: expected 0.25, got {c}");
            }
        }
    }

    #[test]
    fn max_rgb_preserves_chromaticity_and_bounds_blue() {
        let max_rgb = Bt2408::max_rgb(nits(4000.0), nits(1000.0));
        let pure_blue = [0.0_f32, 0.0, 0.5];
        let out = max_rgb.map_rgb(pure_blue);
        assert!(out.iter().all(|c| (0.0..=1.001).contains(c)));

        let rgb = [0.3_f32, 0.6, 0.15];
        let out = max_rgb.map_rgb(rgb);
        assert!(((rgb[0] / rgb[1]) - (out[0] / out[1])).abs() < 1e-5);
    }

    #[test]
    fn near_black_is_continuous_and_extreme_ratios_stay_finite() {
        let tm = Bt2408::new(nits(4000.0), nits(100.0));
        let below = tm.map_rgb([0.9e-6 / 4000.0; 3]);
        let above = tm.map_rgb([1.1e-6 / 4000.0; 3]);
        assert!(above[0] > below[0] && above[0] / below[0] < 2.0);
        let extreme = Bt2408::new(nits(10000.0), nits(1.0));
        assert!(extreme.ks >= 0.0);
        let out = extreme.map_rgb([0.5; 3]);
        assert!(out.iter().all(|c| c.is_finite() && *c >= 0.0));
    }

    #[test]
    fn for_headroom_computes_target_peak_and_uses_max_rgb() {
        let sdr = Bt2408::for_headroom(nits(1000.0), DiffuseWhite::BT2408, 0.0);
        assert_eq!(sdr.space(), EetfSpace::MaxRgb);
        assert!((sdr.target_peak().nits() - 203.0).abs() < 1e-3);

        let two_stops = Bt2408::for_headroom(nits(4000.0), DiffuseWhite::BT2408, 2.0);
        assert!((two_stops.target_peak().nits() - 812.0).abs() < 1e-2);

        // High DiffuseWhite (> 10_000 nits) and +inf / NaN headroom must never panic.
        let high_white = DiffuseWhite::new_or_panic(20_000.0);
        let clamped = Bt2408::for_headroom(nits(10_000.0), high_white, 1.0);
        assert!((clamped.target_peak().nits() - 10_000.0).abs() < 1e-3);

        let inf_stops = Bt2408::for_headroom(nits(10_000.0), DiffuseWhite::BT2408, f32::INFINITY);
        assert!((inf_stops.target_peak().nits() - 10_000.0).abs() < 1e-3);

        let nan_stops = Bt2408::for_headroom(nits(1000.0), DiffuseWhite::BT2408, f32::NAN);
        assert!((nan_stops.target_peak().nits() - 203.0).abs() < 1e-3);
    }
}
