//! darktable / Blender-style Filmic spline tone mapping.
//!
//! Parameterized curve with independent toe, linear, and shoulder regions.
//! A log-encoded shaper brings scene-linear input into `[0, 1]`, a rational
//! spline rolls off the toe and shoulder, and a per-pixel desaturation term
//! pulls highlights toward white.

use zenpixels::{DiffuseWhite, Nits, Primaries};

use crate::ToneMap;
use crate::math::{log2f, powf, sqrtf};

/// Magnitude cap on per-channel chrominance ratios `rgb / norm` so huge finite
/// channels over the floored `norm` cannot overflow to `±Inf` and produce `NaN`
/// during negative-ratio shifting.
pub(crate) const FILMIC_RATIO_LIMIT: f32 = f32::MAX / 4.0;

/// Filmic spline configuration parameters.
///
/// The rational spline math follows darktable's `filmicrgb.c` (V3 path), with
/// zentone defaults tuned for linear-light output (`output_power = 1.0`,
/// `white_point_source = 3.0`, `latitude = 33.0`, `contrast = 1.18`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct FilmicSplineConfig {
    /// Spline shaping exponent (darktable `output_power`; keep `1.0` for linear
    /// output when display transfer is handled by `zenpixels-convert`). Default: `1.0`.
    pub output_power: f32,
    /// Latitude percentage (`0..=100`). Default: `33.0`.
    pub latitude: f32,
    /// White point in EV (stops above middle gray). Default: `3.0`.
    pub white_point_source: f32,
    /// Black point in EV (stops below middle gray). Default: `-8.0`.
    pub black_point_source: f32,
    /// Contrast at middle gray. Default: `1.18`.
    pub contrast: f32,
    /// Target black luminance (`%`). Default: `0.01517634`.
    pub black_point_target: f32,
    /// Target middle gray (`%`). Default: `18.45`.
    pub grey_point_target: f32,
    /// Target white luminance (`%`). Default: `100.0`.
    pub white_point_target: f32,
    /// Balance (`-50..=50`). Default: `0.0`.
    pub balance: f32,
    /// Extreme luminance saturation. Default: `0.0`.
    pub saturation: f32,
}

impl Default for FilmicSplineConfig {
    fn default() -> Self {
        Self {
            output_power: 1.0,
            latitude: 33.0,
            white_point_source: 3.0,
            black_point_source: -8.0,
            contrast: 1.18,
            black_point_target: 0.01517634,
            grey_point_target: 18.45,
            white_point_target: 100.0,
            balance: 0.0,
            saturation: 0.0,
        }
    }
}

impl FilmicSplineConfig {
    /// Set spline shaping power (`output_power`).
    #[inline]
    #[must_use]
    pub const fn with_output_power(mut self, output_power: f32) -> Self {
        self.output_power = output_power;
        self
    }

    /// Set latitude percentage (`0..=100`).
    #[inline]
    #[must_use]
    pub const fn with_latitude(mut self, latitude: f32) -> Self {
        self.latitude = latitude;
        self
    }

    /// Set white point in EV (stops above middle gray).
    #[inline]
    #[must_use]
    pub const fn with_white_point_source(mut self, white_point_source: f32) -> Self {
        self.white_point_source = white_point_source;
        self
    }

    /// Set black point in EV (stops below middle gray).
    #[inline]
    #[must_use]
    pub const fn with_black_point_source(mut self, black_point_source: f32) -> Self {
        self.black_point_source = black_point_source;
        self
    }

    /// Set contrast at middle gray.
    #[inline]
    #[must_use]
    pub const fn with_contrast(mut self, contrast: f32) -> Self {
        self.contrast = contrast;
        self
    }

    /// Set target black luminance percentage.
    #[inline]
    #[must_use]
    pub const fn with_black_point_target(mut self, black_point_target: f32) -> Self {
        self.black_point_target = black_point_target;
        self
    }

    /// Set target middle gray luminance percentage (default `18.45`).
    #[inline]
    #[must_use]
    pub const fn with_grey_point_target(mut self, grey_point_target: f32) -> Self {
        self.grey_point_target = grey_point_target;
        self
    }

    /// Set target white luminance percentage (default `100.0`).
    #[inline]
    #[must_use]
    pub const fn with_white_point_target(mut self, white_point_target: f32) -> Self {
        self.white_point_target = white_point_target;
        self
    }

    /// Set shadow/highlight latitude balance (`-50..=50`).
    #[inline]
    #[must_use]
    pub const fn with_balance(mut self, balance: f32) -> Self {
        self.balance = balance;
        self
    }

    /// Set extreme luminance highlight desaturation.
    #[inline]
    #[must_use]
    pub const fn with_saturation(mut self, saturation: f32) -> Self {
        self.saturation = saturation;
        self
    }
}

/// Precomputed darktable / Blender-style Filmic rational spline tonemapper.
///
/// Supports typed [`Primaries`] (default [`Primaries::Bt709`]) and custom
/// [`DiffuseWhite`] anchors (default [`DiffuseWhite::BT2408`] = 203 cd/m²).
/// For pipeline-managed dynamic `white_point_source` scaling in
/// `zenpixels-convert::RowPlan`, use [`FilmicSpline::pipeline_managed`].
///
/// # Examples
///
/// ```
/// use zenpixels::Nits;
/// use zentone::{FilmicSpline, FilmicSplineConfig, ToneMap};
///
/// let spline = FilmicSpline::new(&FilmicSplineConfig::default());
/// let sdr = spline.map_rgb([2.5, 1.5, 0.8]);
/// assert!(sdr.iter().all(|&c| (0.0..=1.0).contains(&c)));
///
/// let hdr_spline = FilmicSpline::for_hdr_peak(Nits::new_positive_or_panic(1000.0));
/// let _ = hdr_spline.map_rgb([4.0, 2.0, 1.0]);
/// ```
#[derive(Debug, Clone, Copy)]
pub struct FilmicSpline {
    m1: [f32; 3],
    m2: [f32; 3],
    m3: [f32; 3],
    m4: [f32; 3],
    latitude_min: f32,
    latitude_max: f32,
    grey_source: f32,
    black_source: f32,
    dynamic_range: f32,
    sigma_toe: f32,
    sigma_shoulder: f32,
    saturation: f32,
    primaries: Primaries,
    diffuse_white: DiffuseWhite,
    luma: [f32; 3],
}

impl FilmicSpline {
    /// Build a filmic spline from parameters with [`Primaries::Bt709`] and
    /// [`DiffuseWhite::BT2408`] (203 cd/m²).
    #[must_use]
    pub fn new(p: &FilmicSplineConfig) -> Self {
        Self::build(p, Primaries::Bt709, DiffuseWhite::BT2408)
    }

    /// Build a spline auto-configured for an HDR source peak using
    /// [`DiffuseWhite::BT2408`] (203 cd/m²).
    #[must_use]
    pub fn for_hdr_peak(source_peak: Nits) -> Self {
        Self::for_peaks(source_peak, DiffuseWhite::BT2408)
    }

    /// Build a spline auto-configured for an HDR source peak relative to a
    /// custom [`DiffuseWhite`] anchor.
    #[must_use]
    pub fn for_peaks(source_peak: Nits, diffuse_white: DiffuseWhite) -> Self {
        let peak_linear = source_peak.nits() / diffuse_white.nits();
        let ev = log2f((peak_linear / 0.18).max(1.0)).max(1.0);
        let cfg = FilmicSplineConfig::default().with_white_point_source(ev);
        Self::build(&cfg, Primaries::Bt709, diffuse_white)
    }

    /// Set the working color [`Primaries`] (updates RGB→luminance weights via
    /// [`Primaries::luma_weights`] and tells `zenpixels-convert` which working
    /// space to deliver).
    #[inline]
    #[must_use]
    pub fn with_primaries(mut self, primaries: Primaries) -> Self {
        self.primaries = primaries;
        self.luma = primaries.luma_weights();
        self
    }

    /// Set the [`DiffuseWhite`] anchor used when scaling strips inside
    /// `zenpixels-convert::RowPlan` / `PixelPlan`.
    #[inline]
    #[must_use]
    pub const fn with_diffuse_white(mut self, diffuse_white: DiffuseWhite) -> Self {
        self.diffuse_white = diffuse_white;
        self
    }

    /// Configured working color primaries.
    #[inline]
    #[must_use]
    pub const fn primaries(&self) -> Primaries {
        self.primaries
    }

    /// Configured diffuse-white anchor.
    #[inline]
    #[must_use]
    pub const fn diffuse_white(&self) -> DiffuseWhite {
        self.diffuse_white
    }

    /// Configured RGB→luminance weights.
    #[inline]
    #[must_use]
    pub const fn luma(&self) -> [f32; 3] {
        self.luma
    }

    pub(crate) fn build(
        p: &FilmicSplineConfig,
        primaries: Primaries,
        diffuse_white: DiffuseWhite,
    ) -> Self {
        let hardness = if p.output_power.is_finite() {
            p.output_power.clamp(0.1, 16.0)
        } else {
            1.0
        };
        let grey_pct = if p.grey_point_target.is_finite() {
            p.grey_point_target.clamp(0.05, 99.0)
        } else {
            18.45
        };
        let black_pct = if p.black_point_target.is_finite() {
            p.black_point_target.clamp(0.0, grey_pct * 0.99)
        } else {
            0.01517634
        };
        let white_pct = if p.white_point_target.is_finite() {
            p.white_point_target.max(grey_pct * 1.01)
        } else {
            100.0
        };
        let grey_display = powf(grey_pct / 100.0, 1.0 / hardness);
        let latitude = if p.latitude.is_finite() {
            p.latitude.clamp(0.0, 100.0) / 100.0
        } else {
            0.33
        };
        let white_source = if p.white_point_source.is_finite() {
            p.white_point_source.max(0.1)
        } else {
            3.0
        };
        let black_source = if p.black_point_source.is_finite() {
            p.black_point_source.min(-0.1)
        } else {
            -8.0
        };
        let dynamic_range = (white_source - black_source).max(0.2);
        let grey_log = black_source.abs() / dynamic_range;
        let white_log = 1.0_f32;
        let black_log = 0.0_f32;
        let black_display = powf(black_pct / 100.0, 1.0 / hardness);
        let white_display = powf(white_pct / 100.0, 1.0 / hardness);
        let balance = if p.balance.is_finite() {
            p.balance.clamp(-50.0, 50.0) / 100.0
        } else {
            0.0
        };
        let p_contrast = if p.contrast.is_finite() {
            p.contrast.clamp(0.01, 100.0)
        } else {
            1.18
        };
        let slope = p_contrast * dynamic_range / 8.0;
        let mut min_contrast = 1.0_f32;
        let mc_white = (white_display - grey_display) / (white_log - grey_log);
        if mc_white.is_finite() {
            min_contrast = min_contrast.max(mc_white);
        }
        let mc_black = (grey_display - black_display) / (grey_log - black_log);
        if mc_black.is_finite() {
            min_contrast = min_contrast.max(mc_black);
        }
        const SAFETY_MARGIN: f32 = 0.01;
        min_contrast += SAFETY_MARGIN;
        let mut contrast = slope / (hardness * powf(grey_display, hardness - 1.0));
        contrast = contrast.clamp(min_contrast, 100.0);
        let linear_intercept = grey_display - contrast * grey_log;
        let xmin = (black_display + SAFETY_MARGIN * (white_display - black_display)
            - linear_intercept)
            / contrast;
        let xmax =
            (white_display - SAFETY_MARGIN * (white_display - black_display) - linear_intercept)
                / contrast;
        let mut toe_log = (1.0 - latitude) * grey_log + latitude * xmin;
        let mut shoulder_log = (1.0 - latitude) * grey_log + latitude * xmax;
        let balance_correction = if balance > 0.0 {
            2.0 * balance * (shoulder_log - grey_log)
        } else {
            2.0 * balance * (grey_log - toe_log)
        };
        toe_log -= balance_correction;
        shoulder_log -= balance_correction;
        toe_log = toe_log.max(xmin);
        shoulder_log = shoulder_log.min(xmax);
        let toe_display = toe_log * contrast + linear_intercept;
        let shoulder_display = shoulder_log * contrast + linear_intercept;
        let latitude_min = toe_log;
        let latitude_max = shoulder_log;
        let sat_param = if p.saturation.is_finite() {
            p.saturation
        } else {
            0.0
        };
        let saturation = 2.0 * sat_param / 100.0 + 1.0;
        let sigma_toe = {
            let v = (latitude_min / 3.0).max(1e-4);
            v * v
        };
        let sigma_shoulder = {
            let v = ((1.0 - latitude_max) / 3.0).max(1e-4);
            v * v
        };
        let m2_2 = contrast;
        let m1_2 = toe_display - m2_2 * toe_log;
        let (m1_0, m2_0, m3_0, m4_0) =
            Self::compute_rational([black_log, black_display], [toe_log, toe_display], contrast);
        let (m1_1, m2_1, m3_1, m4_1) = Self::compute_rational(
            [white_log, white_display],
            [shoulder_log, shoulder_display],
            contrast,
        );
        Self {
            m1: [m1_0, m1_1, m1_2],
            m2: [m2_0, m2_1, m2_2],
            m3: [m3_0, m3_1, 0.0],
            m4: [m4_0, m4_1, 0.0],
            latitude_min,
            latitude_max,
            grey_source: 0.1845,
            black_source,
            dynamic_range,
            sigma_toe,
            sigma_shoulder,
            saturation,
            primaries,
            diffuse_white,
            luma: primaries.luma_weights(),
        }
    }

    fn compute_rational(p1: [f32; 2], p0: [f32; 2], g: f32) -> (f32, f32, f32, f32) {
        let x = (p0[0] - p1[0]).abs();
        let y = (p0[1] - p1[1]).abs();
        let jx_pre = x * g / y + 1.0;
        let jx = (jx_pre * jx_pre).max(4.0);
        let b = g / (2.0 * y) + (sqrtf(jx - 4.0) - 1.0) / (2.0 * x);
        let c = y / g * (b * x * x + x) / (b * x * x + x - y / g);
        let a = c * g;
        (a, b, c, p0[1])
    }

    /// Evaluate the piecewise rational spline directly in the log-encoded
    /// domain (hidden internal helper for reference parity tests).
    #[doc(hidden)]
    #[inline]
    #[must_use]
    pub fn apply_spline(&self, x: f32) -> f32 {
        if x < self.latitude_min {
            let xi = self.latitude_min - x;
            let rat = xi * (xi * self.m2[0] + 1.0);
            self.m4[0] - self.m1[0] * rat / (rat + self.m3[0])
        } else if x > self.latitude_max {
            let xi = x - self.latitude_max;
            let rat = xi * (xi * self.m2[1] + 1.0);
            self.m4[1] + self.m1[1] * rat / (rat + self.m3[1])
        } else {
            self.m1[2] + x * self.m2[2]
        }
    }

    #[inline]
    fn simd_params(&self) -> crate::simd::curves::FilmicSimdParams {
        crate::simd::curves::FilmicSimdParams {
            m1_toe: self.m1[0],
            m1_shoulder: self.m1[1],
            m2_toe: self.m2[0],
            m2_shoulder: self.m2[1],
            m2_lin: self.m2[2],
            m3_toe: self.m3[0],
            m3_shoulder: self.m3[1],
            m4_toe: self.m4[0],
            m4_shoulder: self.m4[1],
            m1_lin: self.m1[2],
            latitude_min: self.latitude_min,
            latitude_max: self.latitude_max,
            grey_source: self.grey_source,
            black_source: self.black_source,
            dynamic_range: self.dynamic_range,
            sigma_toe: self.sigma_toe,
            sigma_shoulder: self.sigma_shoulder,
            saturation: self.saturation,
            luma: self.luma,
        }
    }
}

impl ToneMap for FilmicSpline {
    #[inline]
    fn map_rgb(&self, rgb: [f32; 3]) -> [f32; 3] {
        let mut px = [rgb];
        self.map_strip(&mut px);
        px[0]
    }

    fn map_strip(&self, strip: &mut [[f32; 3]]) {
        let params = self.simd_params();
        archmage::incant!(
            crate::simd::curves::filmic_spline_tier(strip, &params),
            [v3, neon, wasm128, scalar]
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extreme_ratio_input_is_finite_and_bit_exact() {
        let spline = FilmicSpline::new(&FilmicSplineConfig::default());
        let inputs: [[f32; 3]; 6] = [
            [-1.714_704e38, 0.0, 6.646_139_6e35],
            [6.646_139_6e35, 0.0, -1.714_704e38],
            [f32::MAX, -f32::MAX, 0.0],
            [-f32::MAX, f32::MAX, f32::MAX],
            [0.0, 0.0, -f32::MAX],
            [1.0e-30, -1.0e30, 1.0e30],
        ];
        let mut strip = [[0.0f32; 3]; 9];
        let mut expected = [[0.0f32; 3]; 9];
        for i in 0..9 {
            strip[i] = inputs[i % inputs.len()];
            expected[i] = spline.map_rgb(strip[i]);
            assert!(
                expected[i]
                    .iter()
                    .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
            );
        }
        spline.map_strip(&mut strip);
        for (i, (got, want)) in strip.iter().zip(&expected).enumerate() {
            for c in 0..3 {
                assert_eq!(got[c].to_bits(), want[c].to_bits(), "mismatch at {i}[{c}]");
            }
        }
    }

    #[test]
    fn grey_point_target_actually_shifts_middle_gray() {
        // Regression test for Opus B2 / Sol P1: grey_point_target must control
        // the compiled mid-gray target instead of being ignored.
        let s_default = FilmicSpline::new(&FilmicSplineConfig::default());
        let s_bright =
            FilmicSpline::new(&FilmicSplineConfig::default().with_grey_point_target(40.0));
        let s_neg = FilmicSpline::new(&FilmicSplineConfig::default().with_grey_point_target(-10.0));

        let mid_default = s_default.map_rgb([0.1845; 3])[0];
        let mid_bright = s_bright.map_rgb([0.1845; 3])[0];
        let mid_neg = s_neg.map_rgb([0.1845; 3])[0];

        assert!(
            (mid_default - 0.1845).abs() < 0.01,
            "default mid={mid_default}"
        );
        assert!(
            mid_bright > 0.35 && mid_bright < 0.45,
            "grey_point_target=40 should map 0.1845 near 0.40, got {mid_bright}"
        );
        assert!(mid_neg.is_finite() && mid_neg >= 0.0);
    }

    #[test]
    fn with_primaries_updates_luma_and_output() {
        let s709 = FilmicSpline::new(&FilmicSplineConfig::default());
        let s2020 =
            FilmicSpline::new(&FilmicSplineConfig::default()).with_primaries(Primaries::Bt2020);
        assert_eq!(s709.primaries(), Primaries::Bt709);
        assert_eq!(s2020.primaries(), Primaries::Bt2020);
        assert_eq!(s2020.luma(), Primaries::Bt2020.luma_weights());

        let out709 = s709.map_rgb([0.1, 0.9, 0.05]);
        let out2020 = s2020.map_rgb([0.1, 0.9, 0.05]);
        assert!((0..3).any(|i| (out709[i] - out2020[i]).abs() > 1e-4));
    }

    #[test]
    fn saturation_zero_and_negative_stay_finite() {
        for sat in [-50.0_f32, -100.0, 0.0, 50.0] {
            let s = FilmicSpline::new(&FilmicSplineConfig::default().with_saturation(sat));
            let out = s.map_rgb([2.0, 0.5, 0.1]);
            assert!(out.iter().all(|c| c.is_finite() && (0.0..=1.0).contains(c)));
        }
    }
}
