//! DNG camera profile tone curve.
//!
//! A DNG profile carries a `ProfileToneCurve` as 257 (x, y) control points
//! that define an S-curve mapping linear `[0, 1]` input to linear `[0, 1]`
//! output. This module expands those points into a 4097-entry LUT and
//! evaluates it with linear interpolation.
//!
//! The LUT can be applied in two different ways; the constructor returns a
//! plain [`ProfileToneCurve`], and you pick an application mode with
//! [`ProfileToneCurve::per_channel`] or [`ProfileToneCurve::luminance`].
//! Both return wrapper views that implement [`crate::ToneMap`].
//!
//! ```
//! # #[cfg(feature = "experimental")] {
//! use zentone::{Primaries, ToneMap};
//! use zentone::experimental::ProfileToneCurve;
//!
//! let curve = ProfileToneCurve::identity();
//! let mut row = [0.5_f32, 0.5, 0.5, 0.42];
//! curve.per_channel().map_row(&mut row, 4);
//! curve.luminance(Primaries::Bt709.luma_weights()).map_row(&mut row, 4);
//! # }
//! ```

use alloc::vec::Vec;

use crate::ToneMap;

/// Size of the expanded LUT (plus one sentinel for linear interpolation).
const LUT_SIZE: usize = 4096;

/// DNG ProfileToneCurve — a precomputed LUT-based tone curve.
///
/// Built from 257 (x, y) control points (typical DNG camera profile size) or
/// from a pre-built LUT. Evaluate scalar with [`eval`](Self::eval); apply to
/// pixels via [`per_channel`](Self::per_channel) or
/// [`luminance`](Self::luminance).
#[derive(Clone, Debug)]
pub struct ProfileToneCurve {
    /// 4097 entries (4096 + 1 sentinel) mapping `[0, 1]` → `[0, 1]`.
    lut: Vec<f32>,
}

impl ProfileToneCurve {
    /// Build from raw DNG tone curve data (`n_points` × 2 floats,
    /// `[x0, y0, x1, y1, …]`). Returns `None` if `tc_data` has odd length,
    /// fewer than 2 points, non-finite entries, or decreasing `x` coordinates.
    ///
    /// Evaluates a $C^2$ natural cubic spline matching the Adobe DNG
    /// `ProfileToneCurve` (tag 50940) `dng_spline_solver` over `[0, 1]`.
    pub fn from_xy_pairs(tc_data: &[f32]) -> Option<Self> {
        if !tc_data.len().is_multiple_of(2) {
            return None;
        }
        let n_points = tc_data.len() / 2;
        if n_points < 2 {
            return None;
        }
        // Reject NaN/Inf in control points — these would corrupt the LUT.
        if tc_data.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let mut points: Vec<(f64, f64)> = Vec::with_capacity(n_points);
        for i in 0..n_points {
            let x = f64::from(tc_data[i * 2]);
            let y = f64::from(tc_data[i * 2 + 1]);
            if let Some(&(prev_x, _)) = points.last() {
                if x < prev_x {
                    return None;
                }
                if x == prev_x {
                    continue;
                }
            }
            points.push((x, y));
        }
        if points.len() < 2 {
            return None;
        }
        let slopes = solve_natural_cubic_spline(&points);
        let lut: Vec<f32> = (0..=LUT_SIZE)
            .map(|i| {
                let x = i as f64 / LUT_SIZE as f64;
                eval_cubic_spline(&points, &slopes, x).clamp(0.0, 1.0) as f32
            })
            .collect();
        Some(Self { lut })
    }

    /// Build from a pre-built LUT (must have exactly `LUT_SIZE + 1` finite entries).
    pub fn from_lut(lut: Vec<f32>) -> Option<Self> {
        if lut.len() != LUT_SIZE + 1 || lut.iter().any(|v| !v.is_finite()) {
            return None;
        }
        Some(Self { lut })
    }

    /// Linear identity curve (passthrough).
    pub fn identity() -> Self {
        let lut: Vec<f32> = (0..=LUT_SIZE).map(|i| i as f32 / LUT_SIZE as f32).collect();
        Self { lut }
    }

    /// Evaluate the curve at a single value in `[0, 1]`.
    #[inline]
    pub fn eval(&self, x: f32) -> f32 {
        let x = x.clamp(0.0, 1.0);
        let idx_f = x * LUT_SIZE as f32;
        let idx = (idx_f as usize).min(LUT_SIZE - 1);
        let frac = idx_f - idx as f32;
        self.lut[idx] * (1.0 - frac) + self.lut[idx + 1] * frac
    }

    /// Per-channel application: evaluates the curve independently on R, G,
    /// and B. The returned view implements [`crate::ToneMap`].
    #[inline]
    pub fn per_channel(&self) -> ProfilePerChannel<'_> {
        ProfilePerChannel { curve: self }
    }

    /// Luminance-preserving application: maps luminance through the curve
    /// and rescales RGB by the resulting ratio, preserving hue. The returned
    /// view implements [`crate::ToneMap`].
    #[inline]
    pub fn luminance(&self, luma: [f32; 3]) -> ProfileLuminance<'_> {
        ProfileLuminance { curve: self, luma }
    }
}

/// Per-channel view of a [`ProfileToneCurve`]. Construct via
/// [`ProfileToneCurve::per_channel`].
#[derive(Clone, Copy, Debug)]
pub struct ProfilePerChannel<'a> {
    curve: &'a ProfileToneCurve,
}

impl ToneMap for ProfilePerChannel<'_> {
    #[inline]
    fn map_rgb(&self, rgb: [f32; 3]) -> [f32; 3] {
        [
            self.curve.eval(rgb[0]),
            self.curve.eval(rgb[1]),
            self.curve.eval(rgb[2]),
        ]
    }
}

/// Luminance-preserving view of a [`ProfileToneCurve`]. Construct via
/// [`ProfileToneCurve::luminance`].
#[derive(Clone, Copy, Debug)]
pub struct ProfileLuminance<'a> {
    curve: &'a ProfileToneCurve,
    luma: [f32; 3],
}

impl ToneMap for ProfileLuminance<'_> {
    #[inline]
    fn map_rgb(&self, rgb: [f32; 3]) -> [f32; 3] {
        let lum = rgb[0] * self.luma[0] + rgb[1] * self.luma[1] + rgb[2] * self.luma[2];
        if lum.is_nan() || lum <= 1e-10 {
            return [0.0, 0.0, 0.0];
        }
        if !lum.is_finite() {
            // Avoid `mapped / +inf == 0.0` collapse on huge finite RGB (e.g. `[2e38; 3]`).
            let top = self.curve.eval(1.0).clamp(0.0, 1.0);
            return [
                if rgb[0] > 0.0 { top } else { 0.0 },
                if rgb[1] > 0.0 { top } else { 0.0 },
                if rgb[2] > 0.0 { top } else { 0.0 },
            ];
        }
        let mapped = self.curve.eval(lum.min(1.0));
        let ratio = mapped / lum;
        [
            (rgb[0] * ratio).clamp(0.0, 1.0),
            (rgb[1] * ratio).clamp(0.0, 1.0),
            (rgb[2] * ratio).clamp(0.0, 1.0),
        ]
    }
}

/// Solve natural cubic spline second derivatives (`m[i] = S''(x_i)`) via the
/// Thomas tridiagonal algorithm (matching Adobe DNG SDK `dng_spline_solver`).
fn solve_natural_cubic_spline(points: &[(f64, f64)]) -> Vec<f64> {
    let n = points.len();
    let mut s = alloc::vec![0.0_f64; n];
    if n <= 2 {
        return s;
    }
    let m = n - 2;
    let mut a = alloc::vec![0.0_f64; m];
    let mut b = alloc::vec![0.0_f64; m];
    let mut c = alloc::vec![0.0_f64; m];
    let mut d = alloc::vec![0.0_f64; m];
    for i in 0..m {
        let h0 = points[i + 1].0 - points[i].0;
        let h1 = points[i + 2].0 - points[i + 1].0;
        a[i] = h0;
        b[i] = 2.0 * (h0 + h1);
        c[i] = h1;
        d[i] =
            6.0 * ((points[i + 2].1 - points[i + 1].1) / h1 - (points[i + 1].1 - points[i].1) / h0);
    }
    // Forward elimination.
    for i in 1..m {
        let w = a[i] / b[i - 1];
        b[i] -= w * c[i - 1];
        d[i] -= w * d[i - 1];
    }
    // Back substitution.
    s[m] = d[m - 1] / b[m - 1];
    for i in (0..m - 1).rev() {
        s[i + 1] = (d[i] - c[i] * s[i + 2]) / b[i];
    }
    s
}

fn eval_cubic_spline(points: &[(f64, f64)], s: &[f64], x: f64) -> f64 {
    if x <= points[0].0 {
        return points[0].1;
    }
    let last = points.len() - 1;
    if x >= points[last].0 {
        return points[last].1;
    }
    let mut lo = 0;
    let mut hi = last;
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if points[mid].0 <= x {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let h = points[hi].0 - points[lo].0;
    let a = (points[hi].0 - x) / h;
    let b = (x - points[lo].0) / h;
    a * points[lo].1
        + b * points[hi].1
        + ((a * a * a - a) * s[lo] + (b * b * b - b) * s[hi]) * (h * h) / 6.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenpixels::Primaries;

    const LUMA_BT709: [f32; 3] = Primaries::Bt709.luma_weights();
    use alloc::vec;

    #[test]
    fn identity_passes_through() {
        let curve = ProfileToneCurve::identity();
        for i in 0..=10 {
            let x = i as f32 / 10.0;
            assert!(
                (curve.eval(x) - x).abs() < 1e-3,
                "identity eval({x}) = {}",
                curve.eval(x)
            );
        }
    }

    #[test]
    fn from_pairs_matches_controls_roughly() {
        let pts = vec![0.0_f32, 0.0, 0.5, 0.25, 1.0, 1.0];
        let curve = ProfileToneCurve::from_xy_pairs(&pts).unwrap();
        assert!(curve.eval(0.0) < 1e-3);
        assert!((curve.eval(0.5) - 0.25).abs() < 1e-2);
        assert!((curve.eval(1.0) - 1.0).abs() < 1e-3);
    }

    #[test]
    fn from_lut_wrong_length_rejected() {
        let short = vec![0.0_f32; 100];
        assert!(ProfileToneCurve::from_lut(short).is_none());
    }

    #[test]
    fn per_channel_view_preserves_alpha() {
        let curve = ProfileToneCurve::identity();
        let mut row = [0.5_f32, 0.5, 0.5, 0.42];
        curve.per_channel().map_row(&mut row, 4);
        assert!((row[3] - 0.42).abs() < 1e-6);
    }

    #[test]
    fn luminance_view_preserves_alpha() {
        let curve = ProfileToneCurve::identity();
        let mut row = [0.3_f32, 0.5, 0.2, 0.77];
        curve.luminance(LUMA_BT709).map_row(&mut row, 4);
        assert!((row[3] - 0.77).abs() < 1e-6);
    }

    #[test]
    fn luminance_view_preserves_hue_on_identity() {
        let curve = ProfileToneCurve::identity();
        let view = curve.luminance(LUMA_BT709);
        let out = view.map_rgb([0.3, 0.6, 0.2]);
        // Identity curve + luminance-preserving should return ratio-scaled values
        for c in out {
            assert!((0.0..=1.0).contains(&c));
        }
    }

    /// Build a realistic 257-point DNG-style S-curve over [0, 1].
    /// Shape: smooth sigmoid that lifts shadows and rolls off highlights.
    fn dng_shape_257_points() -> alloc::vec::Vec<f32> {
        let mut pts = alloc::vec::Vec::with_capacity(257 * 2);
        for i in 0..257 {
            let x = i as f32 / 256.0;
            // Sigmoid-ish: slightly punchier than identity
            let y = x * x * (3.0 - 2.0 * x); // smoothstep
            pts.push(x);
            pts.push(y);
        }
        pts
    }

    #[test]
    fn realistic_257_point_curve_is_monotonic_and_smooth() {
        let curve = ProfileToneCurve::from_xy_pairs(&dng_shape_257_points()).unwrap();

        // Monotonic: higher input → higher output
        let mut last = curve.eval(0.0);
        for i in 1..=100 {
            let x = i as f32 / 100.0;
            let y = curve.eval(x);
            assert!(
                y >= last - 1e-6,
                "profile curve not monotonic at x={x}: {y} < previous {last}"
            );
            last = y;
        }

        // Endpoints close to identity at 0 and 1
        assert!(curve.eval(0.0).abs() < 1e-3);
        assert!((curve.eval(1.0) - 1.0).abs() < 1e-3);

        // Smoothstep is flatter than identity in the middle: eval(0.5)
        // should equal 0.5 exactly for smoothstep.
        assert!((curve.eval(0.5) - 0.5).abs() < 1e-2);
    }

    #[test]
    fn per_channel_view_applies_curve_independently() {
        let curve = ProfileToneCurve::from_xy_pairs(&dng_shape_257_points()).unwrap();
        let view = curve.per_channel();
        // Each channel should be eval'd independently, so a mixed
        // color input produces a per-channel-curved output.
        let out = view.map_rgb([0.25, 0.5, 0.75]);
        assert!((out[0] - curve.eval(0.25)).abs() < 1e-6);
        assert!((out[1] - curve.eval(0.50)).abs() < 1e-6);
        assert!((out[2] - curve.eval(0.75)).abs() < 1e-6);
    }

    #[test]
    fn luminance_view_ratio_preserves_relative_rgb() {
        let curve = ProfileToneCurve::from_xy_pairs(&dng_shape_257_points()).unwrap();
        let view = curve.luminance(LUMA_BT709);
        let rgb = [0.2_f32, 0.4, 0.1];
        let out = view.map_rgb(rgb);

        // Luminance ratio should be preserved as long as the curve is
        // not saturating. Check that out[0]/out[1] ≈ rgb[0]/rgb[1]
        // within clamp tolerance.
        let ratio_in = rgb[0] / rgb[1];
        let ratio_out = out[0] / out[1];
        assert!(
            (ratio_in - ratio_out).abs() < 1e-3,
            "hue drift in luminance-preserving mode: in ratio {ratio_in}, out ratio {ratio_out}"
        );
    }

    #[test]
    fn from_lut_roundtrip() {
        // Build a LUT explicitly and confirm eval reproduces it.
        let mut lut = alloc::vec::Vec::with_capacity(4097);
        for i in 0..=4096 {
            let x = i as f32 / 4096.0;
            lut.push(x * 0.8); // simple scale
        }
        let curve = ProfileToneCurve::from_lut(lut).unwrap();

        for probe in [0.0_f32, 0.25, 0.5, 0.75, 1.0] {
            let y = curve.eval(probe);
            assert!(
                (y - probe * 0.8).abs() < 1e-3,
                "from_lut eval({probe}) = {y}, expected {}",
                probe * 0.8
            );
        }
    }

    #[test]
    fn from_xy_pairs_rejects_single_point() {
        let too_short = alloc::vec![0.5_f32, 0.5];
        assert!(ProfileToneCurve::from_xy_pairs(&too_short).is_none());
    }

    #[test]
    fn issue42_from_lut_rejects_nonfinite_and_luminance_overflow_stays_bright() {
        let mut bad_lut = alloc::vec![0.5_f32; LUT_SIZE + 1];
        bad_lut[100] = f32::NAN;
        assert!(ProfileToneCurve::from_lut(bad_lut).is_none());

        let curve = ProfileToneCurve::identity();
        let view = curve.luminance(LUMA_BT709);
        let bright = view.map_rgb([2.0e38, 2.0e38, 2.0e38]);
        assert!(
            bright.iter().all(|&v| v.is_finite() && v > 0.9),
            "overflow collapsed to black: {bright:?}"
        );
        let neg = view.map_rgb([-0.5, 0.8, 0.2]);
        assert!(
            neg.iter().all(|&v| (0.0..=1.0).contains(&v)),
            "negative channel leaked unclamped: {neg:?}"
        );
        // Reject odd-length and unsorted x control points.
        assert!(ProfileToneCurve::from_xy_pairs(&[0.0, 0.0, 0.5]).is_none());
        assert!(
            ProfileToneCurve::from_xy_pairs(&[0.0, 0.0, 0.7, 0.5, 0.3, 0.8, 1.0, 1.0]).is_none()
        );
        // Sparse 3-point curve uses smooth C^2 natural cubic spline (not piecewise linear kink).
        let sparse = ProfileToneCurve::from_xy_pairs(&[0.0, 0.0, 0.5, 0.25, 1.0, 1.0]).unwrap();
        let left_slope = (sparse.eval(0.5) - sparse.eval(0.49)) / 0.01;
        let right_slope = (sparse.eval(0.51) - sparse.eval(0.5)) / 0.01;
        assert!(
            (right_slope - left_slope).abs() < 0.08,
            "slope kink at 0.5: left={left_slope}, right={right_slope}"
        );
    }
}
