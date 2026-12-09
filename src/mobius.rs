//! Möbius tone-mapping curve (libplacebo's `mobius()`).
//!
//! `M(x) = scale · (x + a) / (x + b)` for `x > knee`, identity `M(x) = x` for
//! `x <= knee`. Coefficients solve `M(knee) = knee`, `M(peak_ratio) = 1.0`,
//! `M'(knee) = 1.0` — continuous and `C¹`-smooth at the knee.
//!
//! Input and output are **target-peak-normalized** linear RGB (`1.0 = target_peak`).
//! When plugged into `zenpixels-convert::RowPlan`, `Mobius` and
//! [`MobiusPipelineManaged`] automatically scale strips from source-peak-normalized
//! (`1.0 = source_peak`) into target-peak-normalized coordinates.

use zenpixels::Nits;

use crate::ToneMap;

/// Default Möbius linear knee (per libplacebo `src/tone_mapping.c`).
pub const DEFAULT_MOBIUS_KNEE: f32 = 0.30;

/// Möbius tone mapper with fixed `(peak_ratio, knee)`.
///
/// - `peak_ratio`: `source_peak_nits / target_peak_nits` (e.g. `1000 / 203 ≈ 4.93`).
///   When `peak_ratio <= 1.0`, acts as identity (`x.max(0.0)`).
/// - `knee`: linear passthrough knee in `(0, 1)` (default `0.30`).
///
/// For dynamic peak resolution through `zenpixels-convert::RowPlan` / `PixelPlan`,
/// use [`Mobius::pipeline_managed`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mobius {
    peak_ratio: f32,
    knee: f32,
    peaks: Option<(Nits, Nits)>,
    j: f32,
    a: f32,
    b: f32,
    scale: f32,
    identity: bool,
}

impl Mobius {
    /// Create a Möbius tone mapper from a `source_peak / target_peak` ratio and
    /// linear knee (in `(0, 1)`, libplacebo default `0.30`).
    #[must_use]
    pub fn new(peak_ratio: f32, knee: f32) -> Self {
        Self::new_inner(peak_ratio, knee, None)
    }

    /// Create a Möbius tone mapper from typed `(source_peak, target_peak)` nits
    /// and a linear knee (in `(0, 1)`, default `0.30`).
    #[inline]
    #[must_use]
    pub fn from_peaks(source_peak: Nits, target_peak: Nits, knee: f32) -> Self {
        Self::new_inner(
            source_peak.nits() / target_peak.nits(),
            knee,
            Some((source_peak, target_peak)),
        )
    }

    fn new_inner(peak_ratio: f32, knee: f32, peaks: Option<(Nits, Nits)>) -> Self {
        const EPS: f32 = 1.0e-6;
        let knee_clamped = if knee.is_finite() {
            knee.clamp(EPS, 1.0 - EPS)
        } else {
            DEFAULT_MOBIUS_KNEE
        };
        if !peak_ratio.is_finite() || peak_ratio <= 1.0 {
            return Self {
                peak_ratio: if peak_ratio.is_finite() && peak_ratio > 0.0 {
                    peak_ratio
                } else {
                    1.0
                },
                knee: knee_clamped,
                peaks,
                j: knee_clamped,
                a: 0.0,
                b: 1.0,
                scale: 1.0,
                identity: true,
            };
        }
        let j = knee_clamped as f64;
        let p = (peak_ratio as f64).min(1.0e38);
        let j2 = j * j;
        let denom_a = j2 - 2.0 * j + p;
        let a = -j2 * (p - 1.0) / denom_a;
        let b = (j2 - 2.0 * j * p + p) / (p - 1.0).max(EPS as f64);
        let scale = (b * b + 2.0 * b * j + j2) / (b - a);
        Self {
            peak_ratio,
            knee: knee_clamped,
            peaks,
            j: j as f32,
            a: a as f32,
            b: b as f32,
            scale: scale as f32,
            identity: false,
        }
    }

    /// Baked `(source_peak, target_peak)` when constructed via [`Mobius::from_peaks`].
    #[inline]
    #[must_use]
    pub(crate) const fn baked_nits_peaks(&self) -> Option<(Nits, Nits)> {
        self.peaks
    }

    /// Configured `source_peak / target_peak` ratio.
    #[inline]
    #[must_use]
    pub const fn peak_ratio(&self) -> f32 {
        self.peak_ratio
    }

    /// Configured linear knee in `(0, 1)`.
    #[inline]
    #[must_use]
    pub const fn knee(&self) -> f32 {
        self.knee
    }

    /// Map a single target-normalized linear channel value.
    #[inline]
    #[must_use]
    pub fn map_channel(&self, x: f32) -> f32 {
        if x.is_nan() || x <= 0.0 {
            return 0.0;
        }
        if self.identity || x <= self.j {
            return x;
        }
        // Algebraically equivalent to `scale * (x + a) / (x + b)` without
        // `f32::MAX` overflow: `(x + a) / (x + b) = 1 + (a - b) / (x + b)`.
        self.scale * (1.0 + (self.a - self.b) / (x + self.b))
    }
}

impl ToneMap for Mobius {
    #[inline]
    fn map_rgb(&self, rgb: [f32; 3]) -> [f32; 3] {
        [
            self.map_channel(rgb[0]),
            self.map_channel(rgb[1]),
            self.map_channel(rgb[2]),
        ]
    }

    #[inline]
    fn map_strip(&self, strip: &mut [[f32; 3]]) {
        for px in strip.iter_mut() {
            px[0] = self.map_channel(px[0]);
            px[1] = self.map_channel(px[1]);
            px[2] = self.map_channel(px[2]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn below_knee_is_identity_and_peak_maps_to_one() {
        let m = Mobius::new(10.0, 0.30);
        assert_eq!(m.map_channel(0.0), 0.0);
        assert_eq!(m.map_channel(-0.5), 0.0);
        assert_eq!(m.map_channel(0.15), 0.15);
        assert_eq!(m.map_channel(0.30), 0.30);
        assert!((m.map_channel(10.0) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn identity_when_peak_ratio_le_one() {
        let m = Mobius::new(0.8, 0.30);
        assert_eq!(m.map_channel(0.5), 0.5);
        assert_eq!(m.map_channel(-0.1), 0.0);
    }

    #[test]
    fn extreme_values_stay_finite() {
        let m = Mobius::new(10.0, 0.30);
        for x in [f32::MAX, 1e38, 1e20, 0.0, -1e38, f32::NAN] {
            let y = m.map_channel(x);
            assert!(y.is_finite() && y >= 0.0, "x={x} -> y={y}");
        }
    }
}
