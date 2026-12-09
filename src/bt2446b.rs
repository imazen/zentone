//! BT.2446 Method B — simplified HLG tone mapper for live broadcast.
//!
//! ITU-R BT.2446-1 §5. Conservative SDR↔HDR conversion with a 291 cd/m²
//! ceiling, designed for live broadcast content that may contain large
//! over-exposed/clipped areas. Uses a simplified HLG path where setting
//! `L_W = 291 cd/m²` with system gamma ≈ 1.0 gives a near-1:1 SDR→HLG
//! mapping over most of the signal range.
//!
//! Key feature: 90% SDR maps to 75% HLG (HDR Reference White), so the
//! SDR→HDR expansion is conservative and doesn't amplify clipped areas.
//!
//! Reference: ITU-R BT.2446-1 (03/2021) §5 (Method B).

use crate::ToneMap;

/// BT.2446 Method B simplified HLG tonemapper.
///
/// Operates on linear-light BT.2020 RGB. Input: `1.0 = hdr_peak_nits`.
/// Output: SDR linear in `[0, 1]`.
///
/// The key idea: by setting HLG EOTF display peak to 291 cd/m², the
/// HLG → linear → SDR path is near-identity for most of the signal range.
/// Above the breakpoint (~78% SDR), highlights are logarithmically
/// compressed rather than clipped.
///
/// # When to pick this
///
/// Live HLG broadcast → SDR. Conservative on clipped highlights (90% SDR
/// maps to 75% HLG = HDR Reference White), so over-exposed regions in the
/// source don't get amplified the way a Hunt-correcting curve like
/// `zenpixels_convert::hdr::Bt2446A` might.
/// Cheap (single log call per pixel above the breakpoint, no perceptual
/// log domain). For graded HDR10 content, prefer
/// [`Bt2408Tonemapper`](crate::Bt2408Tonemapper) or
/// `zenpixels_convert::hdr::Bt2446A` instead.
///
/// Reference: ITU-R BT.2446-1 §5 (03/2021, BBC Method B).
///
/// # Examples
///
/// ```
/// use zentone::{Bt2446B, ToneMap};
///
/// let curve = Bt2446B::new(1000.0, 100.0);
/// let sdr = curve.map_rgb([0.5, 0.5, 0.5]);
/// assert!(sdr.iter().all(|&c| (0.0..=1.0).contains(&c)));
/// ```
#[derive(Debug, Clone)]
pub struct Bt2446B {
    /// Breakpoint luminance (normalized to input peak).
    breakpoint: f32,
    /// Linear gain below breakpoint (`hdr_peak / sdr_peak`, 1:1 in nits).
    gain: f32,
    /// Log compression parameters above breakpoint:
    /// `y_sdr = log_scale * (ln(y + log_shift) - ln_ref) + log_offset`
    /// solved for exact `C^1` continuity (`y_sdr'(breakpoint) == gain`) and
    /// `y_sdr(1.0) == 1.0`.
    log_scale: f32,
    log_offset: f32,
    log_shift: f32,
    /// `ln(breakpoint + log_shift) = ln(log_scale / gain)`, using a difference
    /// of logs so huge finite inputs (`f32::MAX`) never overflow `arg / ref`
    /// to `+Inf` (zentone#25/#26).
    ln_ref: f32,
    /// Configured HDR peak luminance in nits (`1.0` in input coordinates).
    hdr_peak_nits: f32,
    /// Configured SDR target peak luminance in nits (`1.0` in output coordinates).
    sdr_peak_nits: f32,
}

impl Bt2446B {
    /// Create a Method B tonemapper.
    ///
    /// `hdr_peak_nits`: peak luminance of HLG content (typically 1000 or 291).
    /// `sdr_peak_nits`: SDR target (typically 100).
    ///
    /// When `hdr_peak_nits <= sdr_peak_nits`, falls back cleanly to 1:1
    /// passthrough clipped to `[0, 1]`.
    pub fn new(hdr_peak_nits: f32, sdr_peak_nits: f32) -> Self {
        if !hdr_peak_nits.is_finite()
            || !sdr_peak_nits.is_finite()
            || hdr_peak_nits <= 0.0
            || sdr_peak_nits <= 0.0
            || hdr_peak_nits <= sdr_peak_nits
        {
            let valid_peak = if hdr_peak_nits.is_finite() && hdr_peak_nits > 0.0 {
                hdr_peak_nits
            } else {
                100.0
            };
            let valid_sdr = if sdr_peak_nits.is_finite() && sdr_peak_nits > 0.0 {
                sdr_peak_nits
            } else {
                valid_peak
            };
            return Self {
                breakpoint: 1.0,
                gain: 1.0,
                log_scale: 0.0,
                log_offset: 1.0,
                log_shift: 0.0,
                ln_ref: 0.0,
                hdr_peak_nits: valid_peak,
                sdr_peak_nits: valid_sdr,
            };
        }

        // Per ITU-R BT.2446-1 §5.2: linear 1:1 up to 78% non-linear BT.1886
        // SDR = 0.78^2.4 ≈ 0.55088 linear (~55.09 cd/m² on a 100 cd/m² display).
        let sdr_bp: f64 = libm::pow(0.78, 2.4);
        let gain: f64 = f64::from(hdr_peak_nits) / f64::from(sdr_peak_nits);
        let breakpoint: f64 = sdr_bp / gain;

        // Solve `k * ln(1 + gain * (1 - bp) / k) = 1 - sdr_bp` for `k > 0`
        // so the log shoulder has exact C^1 continuity (`slope == gain` at `bp`)
        // and reaches `1.0` at `y == 1.0`.
        let target = 1.0 - sdr_bp;
        let span = gain * (1.0 - breakpoint);
        let mut lo = 1e-7_f64;
        let mut hi = span.max(1.0) * 4.0;
        for _ in 0..64 {
            let mid = 0.5 * (lo + hi);
            let val = mid * libm::log(1.0 + span / mid);
            if val < target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let k = 0.5 * (lo + hi);
        let ref_val = k / gain;
        let shift = ref_val - breakpoint;

        Self {
            breakpoint: breakpoint as f32,
            gain: gain as f32,
            log_scale: k as f32,
            log_offset: sdr_bp as f32,
            log_shift: shift as f32,
            ln_ref: libm::log(ref_val) as f32,
            hdr_peak_nits,
            sdr_peak_nits,
        }
    }

    /// Configured HDR peak luminance in nits (`1.0` in input coordinates).
    #[inline]
    pub fn hdr_peak_nits(&self) -> f32 {
        self.hdr_peak_nits
    }

    /// Configured SDR target peak luminance in nits (`1.0` in output coordinates).
    #[inline]
    pub fn sdr_peak_nits(&self) -> f32 {
        self.sdr_peak_nits
    }
}

/// One pixel of Method B; the scalar reference shared by `map_rgb` and the
/// SIMD kernel's remainder loop. Total for every finite input.
#[inline]
pub(crate) fn bt2446b_scalar(
    rgb: [f32; 3],
    breakpoint: f32,
    gain: f32,
    log_scale: f32,
    log_offset: f32,
    log_shift: f32,
    ln_ref: f32,
) -> [f32; 3] {
    // BT.2020 luminance. `min(f32::MAX)` keeps three huge finite channels
    // from summing to +Inf, which would make the ratio below Inf/Inf = NaN.
    let y = (0.2627 * rgb[0] + 0.6780 * rgb[1] + 0.0593 * rgb[2]).min(f32::MAX);
    if y.is_nan() || y <= 0.0 {
        return [0.0, 0.0, 0.0];
    }

    // Tone map luminance. Difference of logs avoids `y / ref` overflow on
    // `f32::MAX` inputs (zentone#25/#26).
    let y_sdr = if y < breakpoint {
        gain * y
    } else if log_scale <= 0.0 {
        log_offset
    } else {
        let arg = (y + log_shift).max(f32::MIN_POSITIVE);
        log_scale * (libm::logf(arg) - ln_ref) + log_offset
    };

    // Scale all channels by the luminance ratio.
    let ratio = y_sdr / y;
    [
        (rgb[0] * ratio).clamp(0.0, 1.0),
        (rgb[1] * ratio).clamp(0.0, 1.0),
        (rgb[2] * ratio).clamp(0.0, 1.0),
    ]
}

impl ToneMap for Bt2446B {
    fn map_rgb(&self, rgb: [f32; 3]) -> [f32; 3] {
        bt2446b_scalar(
            rgb,
            self.breakpoint,
            self.gain,
            self.log_scale,
            self.log_offset,
            self.log_shift,
            self.ln_ref,
        )
    }

    fn map_row(&self, row: &mut [f32], channels: u8) {
        crate::tone_map::map_row_via_strip_simd(self, row, channels);
    }

    fn map_strip_simd(&self, strip: &mut [[f32; 3]]) {
        archmage::incant!(
            crate::simd::curves::bt2446b_tier(
                strip,
                self.breakpoint,
                self.gain,
                self.log_scale,
                self.log_offset,
                self.log_shift,
                self.ln_ref,
            ),
            [v3, neon, wasm128, scalar]
        );
    }

    #[inline]
    fn input_peak_nits(&self) -> Option<f32> {
        Some(self.hdr_peak_nits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    /// zentone#25 (`map_rgb`) / #26 (`map_row`): the farm's inputs. Before
    /// the `ln(y) - ln(breakpoint)` rewrite, `y / breakpoint` overflowed to
    /// +Inf, `ln` passed it through, the ratio became Inf and `0 * Inf` NaN.
    #[test]
    fn huge_finite_input_stays_finite_scalar_and_simd() {
        let tm = Bt2446B::new(4000.0, 100.0);
        let cases: [[f32; 3]; 6] = [
            [0.0, 4.254141e37, 1.677935e-38],
            [0.0, 4.28676e37, 8.4570174e37],
            [f32::MAX, f32::MAX, f32::MAX],
            [f32::MAX, 0.0, 0.0],
            [1e30, -1e30, 1e-30],
            [3.0e38, -2.9e38, 0.0],
        ];
        for rgb in cases {
            let out = tm.map_rgb(rgb);
            assert!(
                out.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
                "map_rgb {rgb:?} -> {out:?}"
            );
        }
        // A strip long enough to cover the eight-lane SIMD body AND the
        // scalar remainder, all pixels extreme.
        let mut strip: Vec<f32> = cases.iter().cycle().take(19).flatten().copied().collect();
        let reference: Vec<f32> = cases
            .iter()
            .cycle()
            .take(19)
            .flat_map(|rgb| tm.map_rgb(*rgb))
            .collect();
        tm.map_row(&mut strip, 3);
        for (i, (&got, &want)) in strip.iter().zip(&reference).enumerate() {
            assert!(
                got.is_finite() && (0.0..=1.0).contains(&got),
                "map_row index {i}: {got}"
            );
            assert!(
                (got - want).abs() <= 2e-3,
                "map_row index {i}: simd {got} vs scalar {want}"
            );
        }
    }

    #[test]
    fn black_to_black() {
        let tm = Bt2446B::new(1000.0, 100.0);
        assert_eq!(tm.map_rgb([0.0, 0.0, 0.0]), [0.0, 0.0, 0.0]);
    }

    #[test]
    fn monotonic_neutral_ramp() {
        let tm = Bt2446B::new(1000.0, 100.0);
        let mut last = -1.0_f32;
        for i in 0..=100 {
            let v = i as f32 / 100.0;
            let out = tm.map_rgb([v, v, v]);
            assert!(out[0] >= last - 1e-5, "mono at {v}: {} < {last}", out[0]);
            last = out[0];
        }
    }

    #[test]
    fn peak_maps_near_one() {
        let tm = Bt2446B::new(1000.0, 100.0);
        let out = tm.map_rgb([1.0, 1.0, 1.0]);
        assert!(
            out[0] > 0.99 && out[0] <= 1.0,
            "peak should map to 1.0, got {}",
            out[0]
        );

        // Issue #37: C^1 continuity at breakpoint (78% BT.1886 = 0.55088 linear)
        // and no singularity/inversion when hdr_peak <= sdr_peak.
        let bp = tm.breakpoint;
        let eps = 1e-4_f32;
        let y_l = tm.map_rgb([bp - eps; 3])[0];
        let y_m = tm.map_rgb([bp; 3])[0];
        let y_r = tm.map_rgb([bp + eps; 3])[0];
        let slope_l = (y_m - y_l) / eps;
        let slope_r = (y_r - y_m) / eps;
        assert!(
            (slope_l - slope_r).abs() / slope_l < 0.05,
            "Bt2446B C^1 kink at bp={bp}: left={slope_l}, right={slope_r}"
        );
        for (hdr, sdr) in [(78.0, 100.0), (100.0, 203.0), (100.0, 100.0)] {
            let p = Bt2446B::new(hdr, sdr);
            let a = p.map_rgb([0.5; 3])[0];
            let b = p.map_rgb([1.0; 3])[0];
            assert!(
                a.is_finite() && b.is_finite() && b >= a,
                "Bt2446B({hdr}, {sdr}) non-monotonic/non-finite: {a} -> {b}"
            );
        }
    }

    #[test]
    fn below_breakpoint_is_linear() {
        let tm = Bt2446B::new(1000.0, 100.0);
        // Low-luminance inputs should be linearly scaled
        let a = tm.map_rgb([0.01, 0.01, 0.01]);
        let b = tm.map_rgb([0.02, 0.02, 0.02]);
        let ratio = b[0] / a[0];
        assert!(
            (ratio - 2.0).abs() < 0.01,
            "below breakpoint should be linear: ratio {}",
            ratio
        );
    }
}
