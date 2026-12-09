//! BT.2446 Method B — simplified HLG tone mapper for live broadcast.
//!
//! ITU-R BT.2446-1 §5. Conservative SDR↔HDR conversion with a 291 cd/m²
//! ceiling, designed for live broadcast content that may contain large
//! over-exposed/clipped areas.
//!
//! Reference: ITU-R BT.2446-1 (03/2021) §5 (Method B).

use zenpixels::Nits;

use crate::ToneMap;

/// BT.2446 Method B simplified HLG tonemapper.
///
/// Operates on linear-light BT.2020 RGB. Input: `1.0 = source_peak`.
/// Output: SDR linear in `[0, 1]` (`1.0 = target_peak`).
///
/// Above the breakpoint (`0.78^2.4 ≈ 0.55088` linear SDR per ITU-R BT.2446-1
/// §5.2), highlights are logarithmically compressed with exact `C¹` continuity.
/// When `source_peak <= target_peak`, preserves physical luminance via
/// `source_peak / target_peak` scaling clamped to `[0, 1]`.
///
/// # Examples
///
/// ```
/// use zenpixels::Nits;
/// use zentone::{Bt2446B, ToneMap};
///
/// let curve = Bt2446B::new(
///     Nits::new_positive_or_panic(1000.0),
///     Nits::new_positive_or_panic(100.0),
/// );
/// let sdr = curve.map_rgb([0.5, 0.5, 0.5]);
/// assert!(sdr.iter().all(|&c| (0.0..=1.0).contains(&c)));
/// ```
#[derive(Debug, Clone, Copy)]
pub struct Bt2446B {
    breakpoint: f32,
    gain: f32,
    log_scale: f32,
    log_offset: f32,
    log_shift: f32,
    ln_ref: f32,
    source_peak: Nits,
    target_peak: Nits,
}

impl Bt2446B {
    /// Create a Method B tonemapper from typed source and target peak
    /// luminances.
    ///
    /// When `source_peak <= target_peak`, preserves physical luminance
    /// (`gain = source_peak / target_peak`) clamped to `[0, 1]`.
    #[must_use]
    pub fn new(source_peak: Nits, target_peak: Nits) -> Self {
        let src_nits = source_peak.nits();
        let dst_nits = target_peak.nits();
        if src_nits <= dst_nits {
            let ratio = src_nits / dst_nits;
            return Self {
                breakpoint: f32::INFINITY,
                gain: ratio,
                log_scale: 0.0,
                log_offset: 1.0,
                log_shift: 0.0,
                ln_ref: 0.0,
                source_peak,
                target_peak,
            };
        }

        // Per ITU-R BT.2446-1 §5.2: linear 1:1 up to 78% non-linear BT.1886
        // SDR = 0.78^2.4 ≈ 0.55088 linear (~55.09 cd/m² on a 100 cd/m² display).
        let sdr_bp: f64 = libm::pow(0.78, 2.4);
        let gain: f64 = f64::from(src_nits) / f64::from(dst_nits);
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
            source_peak,
            target_peak,
        }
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
}

impl ToneMap for Bt2446B {
    #[inline]
    fn map_rgb(&self, rgb: [f32; 3]) -> [f32; 3] {
        let mut px = [rgb];
        self.map_strip(&mut px);
        px[0]
    }

    fn map_strip(&self, strip: &mut [[f32; 3]]) {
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
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nits(v: f32) -> Nits {
        Nits::new_positive_or_panic(v)
    }

    #[test]
    fn black_to_black() {
        let tm = Bt2446B::new(nits(1000.0), nits(100.0));
        assert_eq!(tm.map_rgb([0.0, 0.0, 0.0]), [0.0, 0.0, 0.0]);
    }

    #[test]
    fn below_breakpoint_is_linear() {
        let tm = Bt2446B::new(nits(1000.0), nits(100.0));
        // 10 nits = 0.01 in 1000-nit space → 0.1 in 100-nit SDR space.
        let out = tm.map_rgb([0.01, 0.01, 0.01]);
        assert!(
            (out[0] - 0.1).abs() < 0.005,
            "expected ~0.1, got {}",
            out[0]
        );
    }

    #[test]
    fn peak_maps_near_one() {
        let tm = Bt2446B::new(nits(1000.0), nits(100.0));
        let out = tm.map_rgb([1.0, 1.0, 1.0]);
        assert!(
            (out[0] - 1.0).abs() < 1e-4,
            "peak should map to ~1.0, got {}",
            out[0]
        );
    }

    #[test]
    fn passthrough_preserves_physical_nits() {
        // 50-nit content on 100-nit display: 0.5 (= 25 nits) -> 0.25 (= 25 nits).
        let tm = Bt2446B::new(nits(50.0), nits(100.0));
        let out = tm.map_rgb([0.5, 0.5, 0.5]);
        assert!(
            (out[0] - 0.25).abs() < 1e-6,
            "expected physical 0.25, got {:?}",
            out
        );
    }

    #[test]
    fn monotonic_neutral_ramp() {
        let tm = Bt2446B::new(nits(1000.0), nits(100.0));
        let mut prev = 0.0_f32;
        for i in 1..=100 {
            let v = i as f32 / 100.0;
            let out = tm.map_rgb([v, v, v])[0];
            assert!(out >= prev - 1e-5, "non-monotonic at {v}: {out} < {prev}");
            prev = out;
        }
    }

    #[test]
    fn huge_finite_input_stays_finite() {
        let tm = Bt2446B::new(nits(1000.0), nits(100.0));
        let px = [f32::MAX, 1.0e38_f32, 0.5_f32];
        let out = tm.map_rgb(px);
        assert!(out.iter().all(|c| c.is_finite() && (0.0..=1.0).contains(c)));
    }
}
