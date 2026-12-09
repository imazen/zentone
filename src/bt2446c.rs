//! BT.2446 Method C — parametric tone mapper with exact mathematical inverse.
//!
//! ITU-R BT.2446-1 §6. Designed for skin-tone preservation with a piecewise
//! linear+log curve parameterized by `(k1, k3)` (with `k2`, `k4`, and `Y_ip`
//! derived from §6.1.4 equations 6–8).
//!
//! Reference: ITU-R BT.2446-1 (03/2021) §6.

use zenpixels::Nits;

use crate::ToneMap;

/// PQ peak luminance (10 000 nits) — input ceiling so `f32::MAX` inputs cannot
/// drive the log branch to infinity.
const NITS_CEIL: f32 = 10_000.0;

/// ITU-R BT.2446-1 §6.1.4 reference SDR display peak (100 cd/m²) that the
/// spec's `k1..k4` constants are calibrated against.
const SPEC_SDR_REF_NITS: f32 = 100.0;

/// Maximum linear SDR output per ITU-R BT.2446-1 Table 1: `109%` non-linear
/// BT.1886 signal corresponds to `1.09^2.4 ≈ 1.22971` linear (`~123 cd/m²` on
/// a 100-nit SDR display), preserving full `561..1000 cd/m²` highlight
/// gradation without flat-clipping.
pub(crate) const BT2446C_MAX_LINEAR: f32 = 1.229_71;

/// BT.2446 Method C tonemapper.
///
/// Operates on linear-light BT.2020 RGB.
/// - Input: content-normalized (`1.0 = source_peak`).
/// - Output: SDR display-normalized (`1.0 = target_peak`, allowing BT.2446-1
///   Table 1 super-whites up to `1.09^2.4 ≈ 1.23` linear).
///
/// The tone curve (ITU-R BT.2446-1 §6.1.4 eq. 5) operates in absolute nits on
/// the 100-nit SDR reference scale, and output is normalized by that 100-nit
/// reference (`Y_SDR / 100.0`) so any configured target display peak (e.g.
/// 100 nits broadcast or 203 nits modern SDR) reaches full SDR white rather
/// than dimming.
///
/// # Examples
///
/// ```
/// use zenpixels::Nits;
/// use zentone::{Bt2446C, ToneMap};
///
/// let curve = Bt2446C::new(
///     Nits::new_positive_or_panic(1000.0),
///     Nits::new_positive_or_panic(100.0),
/// );
/// let sdr = curve.map_rgb([0.5, 0.5, 0.5]);
/// assert!(sdr.iter().all(|&c| c.is_finite() && c >= 0.0));
///
/// // Exact luminance round-trip in nits:
/// let y_sdr = curve.map_nits(600.0);
/// let back = curve.unmap_nits(y_sdr);
/// assert!((back - 600.0).abs() < 1e-2);
/// ```
#[derive(Debug, Clone, Copy)]
pub struct Bt2446C {
    k1: f32,
    k2: f32,
    k3: f32,
    k4: f32,
    y_ip: f32,
    source_peak: Nits,
    target_peak: Nits,
    alpha: f32,
}

impl Bt2446C {
    /// Create with the ITU-R BT.2446-1 §6.1.4 eq. (10) skin-tone default
    /// parameters (`k1 = 0.83802`, `k3 = 0.74204`, crosstalk `alpha = 0.0`).
    #[must_use]
    pub fn new(source_peak: Nits, target_peak: Nits) -> Self {
        Self {
            k1: 0.83802,
            k2: 15.09968,
            k3: 0.74204,
            k4: 78.99439,
            y_ip: 58.5 / 0.83802,
            source_peak,
            target_peak,
            alpha: 0.0,
        }
    }

    /// Customize `(k1, k3)` per ITU-R BT.2446-1 §6.1.4 equations (6)–(8),
    /// deriving `Y_ip = 58.5 / k1`, `k2 = k1 * (1 - k3) * Y_ip`, and
    /// `k4 = k1 * Y_ip - k2 * ln(1 - k3)` for exact `C¹` continuity.
    ///
    /// `k1` is clamped to `[0.1, 10.0]` and `k3` to `[0.0, 0.99]`.
    #[must_use]
    pub fn with_k1_k3(mut self, k1: f32, k3: f32) -> Self {
        let k1 = if k1.is_finite() {
            k1.clamp(0.1, 10.0)
        } else {
            0.83802
        };
        let k3 = if k3.is_finite() {
            k3.clamp(0.0, 0.99)
        } else {
            0.74204
        };
        let y_ip = 58.5 / k1;
        let one_minus_k3 = 1.0 - k3;
        let k2 = k1 * one_minus_k3 * y_ip;
        let k4 = k1 * y_ip - k2 * libm::logf(one_minus_k3);
        self.k1 = k1;
        self.k2 = k2;
        self.k3 = k3;
        self.k4 = k4;
        self.y_ip = y_ip;
        self
    }

    /// Set pre-desaturation crosstalk parameter `alpha` in `[0.0, 0.33]`
    /// (clamped safely below the `1/3` singularity).
    #[inline]
    #[must_use]
    pub fn with_crosstalk(mut self, alpha: f32) -> Self {
        self.alpha = if alpha.is_finite() {
            alpha.clamp(0.0, 0.33)
        } else {
            0.0
        };
        self
    }

    /// Configured source HDR peak luminance (`1.0` in input coordinates).
    #[inline]
    #[must_use]
    pub const fn source_peak(&self) -> Nits {
        self.source_peak
    }

    /// Configured target SDR peak luminance (`1.0` in output coordinates).
    #[inline]
    #[must_use]
    pub const fn target_peak(&self) -> Nits {
        self.target_peak
    }

    /// Configured crosstalk parameter `alpha`.
    #[inline]
    #[must_use]
    pub const fn crosstalk_alpha(&self) -> f32 {
        self.alpha
    }

    /// Forward luminance tone curve: `Y_HDR` (nits) → `Y_SDR` (nits on the
    /// 100-nit ITU-R BT.2446-1 reference scale).
    #[inline]
    #[must_use]
    pub fn map_nits(&self, y_hdr_nits: f32) -> f32 {
        if y_hdr_nits.is_nan() || y_hdr_nits <= 0.0 {
            return 0.0;
        }
        let y_clamped = y_hdr_nits.min(NITS_CEIL);
        if y_clamped < self.y_ip {
            self.k1 * y_clamped
        } else {
            let arg = (y_clamped / self.y_ip - self.k3).max(1e-10);
            self.k2 * libm::logf(arg) + self.k4
        }
    }

    /// Exact algebraic inverse of [`map_nits`](Self::map_nits):
    /// `Y_SDR` (100-nit reference nits) → `Y_HDR` (nits).
    #[inline]
    #[must_use]
    pub fn unmap_nits(&self, y_sdr_nits: f32) -> f32 {
        if y_sdr_nits.is_nan() || y_sdr_nits <= 0.0 {
            return 0.0;
        }
        let y_sdr_ip = self.k1 * self.y_ip;
        if y_sdr_nits < y_sdr_ip {
            y_sdr_nits / self.k1
        } else {
            let exp_val = libm::expf((y_sdr_nits - self.k4) / self.k2);
            self.y_ip * (exp_val + self.k3)
        }
    }
}

impl ToneMap for Bt2446C {
    #[inline]
    fn map_rgb(&self, rgb: [f32; 3]) -> [f32; 3] {
        let mut px = [rgb];
        self.map_strip(&mut px);
        px[0]
    }

    fn map_strip(&self, strip: &mut [[f32; 3]]) {
        archmage::incant!(
            crate::simd::curves::bt2446c_tier(
                strip,
                self.source_peak.nits(),
                SPEC_SDR_REF_NITS,
                self.k1,
                self.k2,
                self.k3,
                self.k4,
                self.y_ip,
                self.alpha,
            ),
            [v3, neon, wasm128, scalar]
        );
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
        let tm = Bt2446C::new(nits(1000.0), nits(100.0));
        assert_eq!(tm.map_nits(0.0), 0.0);
        assert_eq!(tm.unmap_nits(0.0), 0.0);
        assert_eq!(tm.map_rgb([0.0, 0.0, 0.0]), [0.0, 0.0, 0.0]);
    }

    #[test]
    fn nits_roundtrip_is_exact() {
        let tm = Bt2446C::new(nits(1000.0), nits(100.0));
        for &y in &[1.0_f32, 10.0, 50.0, 69.8, 100.0, 203.0, 500.0, 1000.0] {
            let sdr = tm.map_nits(y);
            let back = tm.unmap_nits(sdr);
            assert!(
                (back - y).abs() / y < 1e-4,
                "roundtrip failed at {y} nits: sdr={sdr}, back={back}"
            );
        }
    }

    #[test]
    fn inflection_point_and_derived_k1_k3_are_c1() {
        let tm = Bt2446C::new(nits(1000.0), nits(100.0)).with_k1_k3(0.83802, 0.74204);
        assert!((tm.k2 - 15.09968).abs() < 0.05, "k2={}", tm.k2);
        assert!((tm.k4 - 78.99439).abs() < 0.06, "k4={}", tm.k4);
        let below = tm.map_nits(tm.y_ip - 1e-3);
        let at = tm.map_nits(tm.y_ip);
        let above = tm.map_nits(tm.y_ip + 1e-3);
        assert!((above - below).abs() < 0.01, "C0 jump: {below} vs {above}");
        let slope_left = (at - below) / 1e-3;
        let slope_right = (above - at) / 1e-3;
        assert!(
            (slope_left - slope_right).abs() < 0.05,
            "C1 kink: left={slope_left}, right={slope_right}"
        );
    }

    #[test]
    fn output_does_not_dim_at_203_nit_target() {
        // Regression test for Opus B1: Method C's k1..k4 are 100-nit-reference;
        // targeting 203 nits must reach full SDR white (~1.18 super-white), not 0.58.
        let tm_100 = Bt2446C::new(nits(1000.0), nits(100.0));
        let tm_203 = Bt2446C::new(nits(1000.0), nits(203.0));
        let peak_100 = tm_100.map_rgb([1.0, 1.0, 1.0])[0];
        let peak_203 = tm_203.map_rgb([1.0, 1.0, 1.0])[0];
        assert!((peak_100 - 1.184).abs() < 0.01, "100n peak={peak_100}");
        assert!(
            (peak_203 - peak_100).abs() < 1e-5,
            "203n target dimmed to {peak_203} vs {peak_100}"
        );
    }

    #[test]
    fn crosstalk_builder_clamps_singularity() {
        let tm = Bt2446C::new(nits(1000.0), nits(100.0)).with_crosstalk(1.0 / 3.0);
        assert!(tm.crosstalk_alpha() <= 0.33);
        let out = tm.map_rgb([0.8, 0.3, 0.1]);
        assert!(out.iter().all(|c| c.is_finite() && *c >= 0.0));
    }
}
