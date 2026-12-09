//! Luma gain-map splitter — round-trippable linear-light HDR ↔ (SDR, `log2` gain).
//!
//! Splits a linear-light HDR frame into an SDR base frame plus a per-pixel
//! `log2` gain map, using the ISO 21496-1 / Adobe Gain Map / Apple Ultra HDR
//! decode form:
//!
//! ```text
//! HDR_i = (SDR_i + base_offset_i) · 2^(weight · g) − alternate_offset_i
//! ```
//!
//! Transfer-function decoding (PQ, HLG, sRGB) and primary conversion live in
//! [`zenpixels_convert`] and [`linear_srgb`]. This module focuses on
//! splitting linear-light HDR rows around any monotonic [`LumaToneMap`] curve.
//!
//! ## Required input descriptor
//!
//! Inputs are interleaved `&[f32]` rows with `channels = 3` (RGB) or `4` (RGBA,
//! alpha passed through unchanged).
//!
//! - **Transfer**: linear light (decode PQ/HLG/sRGB beforehand via
//!   `zenpixels-convert` or `linear-srgb`).
//! - **Signal range**: full range.
//! - **Primaries**: arbitrary, but [`SplitConfig::luma_weights`] must match
//!   ([`LUMA_BT709`](crate::LUMA_BT709), [`LUMA_BT2020`](crate::LUMA_BT2020), or
//!   [`LUMA_P3`](crate::LUMA_P3)).

use crate::math::{exp2f, log2f};
use crate::{Bt2408Tonemapper, Bt2446B, Bt2446C, CompiledFilmicSpline, ToneMap};

/// A scalar luma tone curve: `Y_HDR` (linear, ≥ 0) → `Y_SDR` (linear).
///
/// # Contract
///
/// - **Input**: linear-light luminance, normalized so `1.0` matches the curve's
///   configured HDR peak (`hdr_peak_nits` for ITU curves; SDR white for
///   scene-referred curves). Always non-negative.
/// - **Output**: linear-light SDR luminance (clamped to `[0, 1]` by the
///   splitter before computing gain).
/// - **Strictly monotonic** on the operating range.
///
/// To wrap an ad-hoc closure, use [`LumaFn`].
pub trait LumaToneMap {
    /// Map a single linear-light luminance sample.
    fn map_luma(&self, y_hdr: f32) -> f32;

    /// Linear HDR-to-SDR peak headroom (`hdr_peak_nits / sdr_peak_nits`) for
    /// curves whose input `1.0` equals `hdr_peak_nits` rather than SDR diffuse
    /// white.
    ///
    /// ISO 21496-1 anchors both the base (SDR) and alternate (HDR) images on a
    /// **shared SDR white** (`1.0` = SDR diffuse white), so HDR highlights
    /// carry positive `log2` gains in `[0, log2(hdr_peak / sdr_peak)]`.
    /// Peak-normalized ITU curves ([`Bt2446B`], [`Bt2446C`], [`Bt2408Yrgb`])
    /// override this so [`LumaGainMapSplitter`] rescales HDR samples into
    /// SDR-white-anchored units before computing gain and divides back on
    /// decode.
    #[inline]
    fn hdr_headroom_linear(&self) -> f32 {
        1.0
    }
}

/// Adapt a closure as a [`LumaToneMap`]. Caller is responsible for
/// monotonicity and `[0, 1]` output range.
pub struct LumaFn<F: Fn(f32) -> f32>(pub F);

impl<F: Fn(f32) -> f32> LumaToneMap for LumaFn<F> {
    #[inline]
    fn map_luma(&self, y: f32) -> f32 {
        (self.0)(y)
    }
}

impl<T: LumaToneMap + ?Sized> LumaToneMap for &T {
    #[inline]
    fn map_luma(&self, y: f32) -> f32 {
        (**self).map_luma(y)
    }

    #[inline]
    fn hdr_headroom_linear(&self) -> f32 {
        (**self).hdr_headroom_linear()
    }
}

impl<T: LumaToneMap + ?Sized> LumaToneMap for alloc::boxed::Box<T> {
    #[inline]
    fn map_luma(&self, y: f32) -> f32 {
        (**self).map_luma(y)
    }

    #[inline]
    fn hdr_headroom_linear(&self) -> f32 {
        (**self).hdr_headroom_linear()
    }
}

/// Newtype guaranteeing a [`Bt2408Tonemapper`] is in `Yrgb` (luma) mode.
pub struct Bt2408Yrgb(Bt2408Tonemapper);

impl Bt2408Yrgb {
    /// Construct from `content_max_nits` and `display_max_nits`. Always uses
    /// `Yrgb` with BT.2020 luminance weights.
    pub fn new(content_max_nits: f32, display_max_nits: f32) -> Self {
        Self(Bt2408Tonemapper::new(content_max_nits, display_max_nits))
    }

    /// Construct with explicit luma weights. Always uses `Yrgb`.
    pub fn with_luma(content_max_nits: f32, display_max_nits: f32, luma: [f32; 3]) -> Self {
        Self(Bt2408Tonemapper::with_luma(
            content_max_nits,
            display_max_nits,
            luma,
        ))
    }
}

impl LumaToneMap for Bt2408Yrgb {
    #[inline]
    fn map_luma(&self, y: f32) -> f32 {
        self.0.map_rgb([y, y, y])[0]
    }

    #[inline]
    fn hdr_headroom_linear(&self) -> f32 {
        let h = self.0.content_max_nits();
        let d = self.0.display_max_nits();
        if h.is_finite() && d.is_finite() && h > 0.0 && d > 0.0 {
            (h / d).max(1.0)
        } else {
            1.0
        }
    }
}

impl LumaToneMap for Bt2446C {
    #[inline]
    fn map_luma(&self, y: f32) -> f32 {
        self.map_rgb([y, y, y])[0]
    }

    #[inline]
    fn hdr_headroom_linear(&self) -> f32 {
        let h = self.hdr_peak_nits();
        let d = self.sdr_peak_nits();
        if h.is_finite() && d.is_finite() && h > 0.0 && d > 0.0 {
            (h / d).max(1.0)
        } else {
            1.0
        }
    }
}

impl LumaToneMap for Bt2446B {
    #[inline]
    fn map_luma(&self, y: f32) -> f32 {
        self.map_rgb([y, y, y])[0]
    }

    #[inline]
    fn hdr_headroom_linear(&self) -> f32 {
        let h = self.hdr_peak_nits();
        let d = self.sdr_peak_nits();
        if h.is_finite() && d.is_finite() && h > d && d > 0.0 {
            h / d
        } else {
            1.0
        }
    }
}

/// John Hable's filmic curve from GDC 2010 ("Uncharted 2") as a [`LumaToneMap`].
///
/// Parameter-free, monotonic on `[0, ∞)`, gentle shoulder, no luminance
/// calibration required. Output is clamped to `[0, 1]`.
#[derive(Debug, Clone, Copy, Default)]
pub struct HableFilmic;

impl HableFilmic {
    /// Construct a new instance. Equivalent to `HableFilmic::default()`.
    pub const fn new() -> Self {
        Self
    }
}

#[inline(always)]
const fn hable_partial(x: f32) -> f32 {
    const A: f32 = 0.15;
    const B: f32 = 0.50;
    const C: f32 = 0.10;
    const D: f32 = 0.20;
    const E: f32 = 0.02;
    const F: f32 = 0.30;
    ((x * (A * x + C * B) + D * E) / (x * (A * x + B) + D * F)) - E / F
}

impl LumaToneMap for HableFilmic {
    #[inline]
    fn map_luma(&self, y: f32) -> f32 {
        const EXPOSURE_BIAS: f32 = 2.0;
        const W: f32 = 11.2;
        const W_SCALE: f32 = 1.0 / hable_partial(W);
        let y = y.max(0.0);
        (hable_partial(y * EXPOSURE_BIAS) * W_SCALE).min(1.0)
    }
}

impl LumaToneMap for CompiledFilmicSpline {
    #[inline]
    fn map_luma(&self, y: f32) -> f32 {
        self.map_rgb([y, y, y])[0]
    }
}

// ----- Splitter -------------------------------------------------------------

/// Splitter configuration.
#[derive(Debug, Clone, Copy)]
pub struct SplitConfig {
    /// RGB → Y weights. Must match the input primaries.
    /// Default: [`LUMA_BT2020`](crate::LUMA_BT2020).
    pub luma_weights: [f32; 3],
    /// Offset on the base (SDR) image (`GainMapChannel.base_offset`, default `1/64`).
    pub base_offset: f32,
    /// Offset on the alternate (HDR) image (`GainMapChannel.alternate_offset`, default `1/64`).
    pub alternate_offset: f32,
    /// Sanity floor on `log2` gain (default `-4.0`).
    pub min_log2: f32,
    /// Sanity ceiling on `log2` gain (default `6.0`).
    pub max_log2: f32,
    /// Pre-desaturation (crosstalk) parameter in `[0.0, 0.33)`.
    ///
    /// Blends each channel toward the pixel mean in the SDR base to keep
    /// saturated primaries inside `[0, 1]`. [`LumaGainMapSplitter::apply_row`]
    /// and [`LumaGainMapSplitter::apply_row_weighted`] apply the inverse
    /// crosstalk matrix when reconstructing HDR.
    pub pre_desaturate: f32,
}

impl Default for SplitConfig {
    fn default() -> Self {
        Self {
            luma_weights: crate::LUMA_BT2020,
            base_offset: 1.0 / 64.0,
            alternate_offset: 1.0 / 64.0,
            min_log2: -4.0,
            max_log2: 6.0,
            pre_desaturate: 0.0,
        }
    }
}

/// Per-row statistics. Accumulate across rows; feed into gain-map metadata.
#[derive(Debug, Clone, Copy)]
pub struct SplitStats {
    /// Smallest pre-clamp `log2` gain seen. Initialize to `f32::INFINITY`.
    pub observed_min_log2: f32,
    /// Largest pre-clamp `log2` gain seen. Initialize to `f32::NEG_INFINITY`.
    pub observed_max_log2: f32,
    /// Pixels where any SDR channel had to be clamped to `[0, 1]`.
    pub clipped_sdr_pixels: u32,
}

impl Default for SplitStats {
    fn default() -> Self {
        Self {
            observed_min_log2: f32::INFINITY,
            observed_max_log2: f32::NEG_INFINITY,
            clipped_sdr_pixels: 0,
        }
    }
}

/// Splits linear-light HDR rows into `(SDR, log2 gain)` pairs around a [`LumaToneMap`].
///
/// Stateless after construction. Safe to share across threads (`Sync`) when the
/// inner curve is `Sync`.
pub struct LumaGainMapSplitter<T: LumaToneMap> {
    curve: T,
    cfg: SplitConfig,
}

impl<T: LumaToneMap> LumaGainMapSplitter<T> {
    /// Construct from a curve and config.
    pub fn new(curve: T, cfg: SplitConfig) -> Self {
        Self { curve, cfg }
    }

    /// Borrow the configuration.
    pub fn config(&self) -> &SplitConfig {
        &self.cfg
    }

    /// Borrow the curve.
    pub fn curve(&self) -> &T {
        &self.curve
    }

    /// Encode one linear-light HDR row into linear SDR + per-pixel `log2` gain.
    ///
    /// Panics if `channels` is not 3 or 4, or if slice lengths mismatch.
    pub fn split_row(
        &self,
        hdr: &[f32],
        sdr_out: &mut [f32],
        gain_out: &mut [f32],
        channels: u8,
        stats: &mut SplitStats,
    ) {
        match channels {
            3 => self.split_cn::<3>(hdr, sdr_out, gain_out, stats),
            4 => self.split_cn::<4>(hdr, sdr_out, gain_out, stats),
            _ => panic!("channels must be 3 or 4, got {channels}"),
        }
    }

    /// Decode one row: linear SDR + `log2` gain → HDR at full gain (`weight = 1.0`).
    pub fn apply_row(&self, sdr: &[f32], gain: &[f32], hdr_out: &mut [f32], channels: u8) {
        self.apply_row_weighted(sdr, gain, hdr_out, channels, 1.0);
    }

    /// Decode one row with an ISO 21496-1 display headroom `weight` in `[-1.0, 1.0]`.
    pub fn apply_row_weighted(
        &self,
        sdr: &[f32],
        gain: &[f32],
        hdr_out: &mut [f32],
        channels: u8,
        weight: f32,
    ) {
        match channels {
            3 => self.apply_cn::<3>(sdr, gain, hdr_out, weight),
            4 => self.apply_cn::<4>(sdr, gain, hdr_out, weight),
            _ => panic!("channels must be 3 or 4, got {channels}"),
        }
    }

    #[inline]
    fn split_cn<const CN: usize>(
        &self,
        hdr: &[f32],
        sdr: &mut [f32],
        gain: &mut [f32],
        st: &mut SplitStats,
    ) {
        debug_assert!(CN == 3 || CN == 4);
        assert_eq!(hdr.len(), sdr.len());
        assert_eq!(hdr.len() / CN, gain.len());
        let [wr, wg, wb] = self.cfg.luma_weights;
        let (b, a) = (self.cfg.base_offset, self.cfg.alternate_offset);
        let (lo, hi) = (self.cfg.min_log2, self.cfg.max_log2);
        let alpha = self.cfg.pre_desaturate;
        let has_ct = alpha > 0.0;
        let boost = self.curve.hdr_headroom_linear().max(1e-6);

        for ((h, s), gp) in hdr
            .chunks_exact(CN)
            .zip(sdr.chunks_exact_mut(CN))
            .zip(gain.iter_mut())
        {
            let r = h[0].max(0.0);
            let gc = h[1].max(0.0);
            let bl = h[2].max(0.0);

            let (cr, cg, cb) = if has_ct {
                let d = 1.0 - 2.0 * alpha;
                (
                    d * r + alpha * gc + alpha * bl,
                    alpha * r + d * gc + alpha * bl,
                    alpha * r + alpha * gc + d * bl,
                )
            } else {
                (r, gc, bl)
            };

            let y_curve = wr * cr + wg * cg + wb * cb;
            let y_sdr = self.curve.map_luma(y_curve).clamp(0.0, 1.0);

            let cr_iso = cr * boost;
            let cg_iso = cg * boost;
            let cb_iso = cb * boost;
            let y_hdr_iso = y_curve * boost;

            let num = y_hdr_iso + a;
            let den = y_sdr + b;
            let raw_log2 = if num <= 0.0 && den <= 0.0 {
                0.0
            } else {
                log2f(num.max(f32::MIN_POSITIVE) / den.max(f32::MIN_POSITIVE))
            };
            if raw_log2 < st.observed_min_log2 {
                st.observed_min_log2 = raw_log2;
            }
            if raw_log2 > st.observed_max_log2 {
                st.observed_max_log2 = raw_log2;
            }
            let g_log2 = raw_log2.clamp(lo, hi);
            let m = exp2f(g_log2);

            let s0 = (cr_iso + a) / m - b;
            let s1 = (cg_iso + a) / m - b;
            let s2 = (cb_iso + a) / m - b;

            const CLIP_EPS: f32 = 1.0e-4;
            let clipped = s0 < -CLIP_EPS
                || s1 < -CLIP_EPS
                || s2 < -CLIP_EPS
                || s0 > 1.0 + CLIP_EPS
                || s1 > 1.0 + CLIP_EPS
                || s2 > 1.0 + CLIP_EPS;
            if clipped {
                st.clipped_sdr_pixels = st.clipped_sdr_pixels.saturating_add(1);
            }
            s[0] = s0.clamp(0.0, 1.0);
            s[1] = s1.clamp(0.0, 1.0);
            s[2] = s2.clamp(0.0, 1.0);
            if CN == 4 {
                s[3] = h[3];
            }
            *gp = g_log2;
        }
    }

    #[inline]
    fn apply_cn<const CN: usize>(&self, sdr: &[f32], gain: &[f32], hdr: &mut [f32], weight: f32) {
        debug_assert!(CN == 3 || CN == 4);
        assert_eq!(sdr.len(), hdr.len());
        assert_eq!(sdr.len() / CN, gain.len());
        let (b, a) = (self.cfg.base_offset, self.cfg.alternate_offset);
        let w = if weight.is_finite() {
            weight.clamp(-1.0, 1.0)
        } else {
            1.0
        };
        let alpha = self.cfg.pre_desaturate;
        let has_inv_ct = alpha > 0.0 && (1.0 - 3.0 * alpha).abs() >= 1e-6;
        let inv_a = if has_inv_ct {
            -alpha / (1.0 - 3.0 * alpha)
        } else {
            0.0
        };
        let id = 1.0 - 2.0 * inv_a;
        let inv_boost = 1.0 / self.curve.hdr_headroom_linear().max(1e-6);

        for ((s, &g), h) in sdr
            .chunks_exact(CN)
            .zip(gain.iter())
            .zip(hdr.chunks_exact_mut(CN))
        {
            let m = exp2f(g * w);
            let d0 = (s[0] + b) * m - a;
            let d1 = (s[1] + b) * m - a;
            let d2 = (s[2] + b) * m - a;
            let (r_iso, g_iso, b_iso) = if has_inv_ct {
                (
                    id * d0 + inv_a * d1 + inv_a * d2,
                    inv_a * d0 + id * d1 + inv_a * d2,
                    inv_a * d0 + inv_a * d1 + id * d2,
                )
            } else {
                (d0, d1, d2)
            };
            h[0] = (r_iso * inv_boost).max(0.0);
            h[1] = (g_iso * inv_boost).max(0.0);
            h[2] = (b_iso * inv_boost).max(0.0);
            if CN == 4 {
                h[3] = s[3];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FilmicSplineConfig, LUMA_BT709, LUMA_BT2020};
    use alloc::vec;
    use alloc::vec::Vec;

    fn assert_luma_curve_well_behaved(curve: &dyn LumaToneMap, max_y: f32, name: &str) {
        let y0 = curve.map_luma(0.0);
        assert!(
            y0.is_finite() && (0.0..0.05).contains(&y0),
            "{name}: T(0)={y0}"
        );
        let mut prev = y0;
        for i in 1..=200 {
            let y = max_y * (i as f32 / 200.0);
            let out = curve.map_luma(y);
            assert!(out.is_finite() && out >= 0.0, "{name}: T({y})={out}");
            assert!(
                out >= prev - 1e-5,
                "{name}: non-monotonic at y={y}: {out} < {prev}"
            );
            prev = out;
        }
    }

    #[test]
    fn all_luma_curves_well_behaved() {
        assert_luma_curve_well_behaved(&Bt2446C::new(1000.0, 100.0), 1.0, "Bt2446C");
        assert_luma_curve_well_behaved(&Bt2446B::new(1000.0, 100.0), 1.0, "Bt2446B");
        assert_luma_curve_well_behaved(&Bt2408Yrgb::new(4000.0, 1000.0), 1.0, "Bt2408Yrgb");
        assert_luma_curve_well_behaved(&HableFilmic::new(), 10.0, "HableFilmic");
        assert_luma_curve_well_behaved(
            &CompiledFilmicSpline::new(&FilmicSplineConfig::default()),
            10.0,
            "CompiledFilmicSpline",
        );
    }

    fn synth_grayscale_hdr_row(pixels: usize, channels: u8, max_y: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(pixels * channels as usize);
        for i in 0..pixels {
            let y = max_y * (i as f32 / (pixels - 1).max(1) as f32);
            out.push(y);
            out.push(y);
            out.push(y);
            if channels == 4 {
                out.push(0.25 + 0.5 * (i as f32 / pixels as f32));
            }
        }
        out
    }

    #[test]
    fn round_trip_qualifying_curves_grayscale_exact() {
        let cfg = SplitConfig {
            luma_weights: LUMA_BT2020,
            max_log2: 10.0,
            ..Default::default()
        };
        let hdr = synth_grayscale_hdr_row(16, 3, 1.5);
        let curves: Vec<(alloc::boxed::Box<dyn LumaToneMap>, &'static str)> = vec![
            (
                alloc::boxed::Box::new(Bt2446C::new(1000.0, 100.0)),
                "Bt2446C",
            ),
            (
                alloc::boxed::Box::new(Bt2446B::new(1000.0, 100.0)),
                "Bt2446B",
            ),
            (
                alloc::boxed::Box::new(Bt2408Yrgb::with_luma(4000.0, 1000.0, LUMA_BT2020)),
                "Bt2408Yrgb",
            ),
            (alloc::boxed::Box::new(HableFilmic::new()), "HableFilmic"),
            (
                alloc::boxed::Box::new(CompiledFilmicSpline::with_luma(
                    &FilmicSplineConfig::default(),
                    LUMA_BT2020,
                )),
                "CompiledFilmicSpline",
            ),
        ];
        for (curve, name) in curves {
            let split = LumaGainMapSplitter::new(curve, cfg);
            let mut sdr = vec![0.0; hdr.len()];
            let mut gain = vec![0.0; hdr.len() / 3];
            let mut rec = vec![0.0; hdr.len()];
            let mut stats = SplitStats::default();
            split.split_row(&hdr, &mut sdr, &mut gain, 3, &mut stats);
            split.apply_row(&sdr, &gain, &mut rec, 3);
            assert_eq!(stats.clipped_sdr_pixels, 0, "{name}: clipped grayscale");
            for (i, (a, b)) in hdr.iter().zip(&rec).enumerate() {
                assert!((a - b).abs() < 1e-4, "{name}: drift at [{i}]: {a} vs {b}");
            }
        }
    }

    #[test]
    fn bt2446c_emits_positive_iso21496_gains() {
        let split = LumaGainMapSplitter::new(Bt2446C::new(1000.0, 100.0), SplitConfig::default());
        let hdr = vec![0.05, 0.05, 0.05, 0.203, 0.203, 0.203, 1.0, 1.0, 1.0];
        let mut sdr = vec![0.0; hdr.len()];
        let mut gain = vec![0.0; 3];
        let mut stats = SplitStats::default();
        split.split_row(&hdr, &mut sdr, &mut gain, 3, &mut stats);
        assert!(gain[0] > 0.1 && gain[0] < 0.5, "50 nits: {}", gain[0]);
        assert!(gain[1] > 1.0 && gain[1] < 1.3, "203 nits: {}", gain[1]);
        assert!((gain[2] - 3.30).abs() < 0.05, "1000 nits: {}", gain[2]);
    }

    #[test]
    fn pre_desaturation_prevents_clipping_and_round_trips_chromatic() {
        let hdr = vec![0.05_f32, 0.25, 0.05];
        let no_desat = LumaGainMapSplitter::new(
            Bt2446C::new(1000.0, 100.0),
            SplitConfig {
                pre_desaturate: 0.0,
                ..Default::default()
            },
        );
        let with_desat = LumaGainMapSplitter::new(
            Bt2446C::new(1000.0, 100.0),
            SplitConfig {
                pre_desaturate: 0.20,
                ..Default::default()
            },
        );
        let mut sdr_a = [0.0; 3];
        let mut gain_a = [0.0; 1];
        let mut stats_a = SplitStats::default();
        no_desat.split_row(&hdr, &mut sdr_a, &mut gain_a, 3, &mut stats_a);

        let mut sdr_b = [0.0; 3];
        let mut gain_b = [0.0; 1];
        let mut stats_b = SplitStats::default();
        with_desat.split_row(&hdr, &mut sdr_b, &mut gain_b, 3, &mut stats_b);

        assert_eq!(stats_a.clipped_sdr_pixels, 1);
        assert_eq!(stats_b.clipped_sdr_pixels, 0);

        let mut rec = [0.0; 3];
        with_desat.apply_row(&sdr_b, &gain_b, &mut rec, 3);
        for c in 0..3 {
            assert!((rec[c] - hdr[c]).abs() < 1e-4);
        }
    }

    #[test]
    fn apply_row_weighted_interpolates_headroom() {
        let split = LumaGainMapSplitter::new(Bt2446C::new(1000.0, 100.0), SplitConfig::default());
        let hdr = vec![1.0_f32, 1.0, 1.0];
        let mut sdr = [0.0; 3];
        let mut gain = [0.0; 1];
        let mut stats = SplitStats::default();
        split.split_row(&hdr, &mut sdr, &mut gain, 3, &mut stats);

        let mut at_0 = [0.0; 3];
        let mut at_half = [0.0; 3];
        let mut at_1 = [0.0; 3];
        split.apply_row_weighted(&sdr, &gain, &mut at_0, 3, 0.0);
        split.apply_row_weighted(&sdr, &gain, &mut at_half, 3, 0.5);
        split.apply_row_weighted(&sdr, &gain, &mut at_1, 3, 1.0);

        assert!((at_0[0] - 0.1).abs() < 1e-4);
        assert!(at_half[0] > at_0[0] && at_half[0] < at_1[0]);
        assert!((at_1[0] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn rgba_alpha_passthrough_and_zero_offset_safe() {
        let split = LumaGainMapSplitter::new(
            Bt2446C::new(1000.0, 100.0),
            SplitConfig {
                luma_weights: LUMA_BT709,
                base_offset: 0.0,
                alternate_offset: 0.0,
                ..Default::default()
            },
        );
        let hdr = synth_grayscale_hdr_row(4, 4, 0.6);
        let mut sdr = vec![0.0; hdr.len()];
        let mut gain = vec![0.0; hdr.len() / 4];
        let mut rec = vec![0.0; hdr.len()];
        let mut stats = SplitStats::default();
        split.split_row(&hdr, &mut sdr, &mut gain, 4, &mut stats);
        split.apply_row(&sdr, &gain, &mut rec, 4);
        assert!(gain.iter().all(|g| g.is_finite()));
        for (i, src) in hdr.chunks_exact(4).enumerate() {
            assert_eq!(sdr[i * 4 + 3], src[3]);
            assert_eq!(rec[i * 4 + 3], src[3]);
        }
    }

    #[test]
    #[should_panic(expected = "channels must be 3 or 4")]
    fn bad_channel_count_panics() {
        let split = LumaGainMapSplitter::new(Bt2446C::new(1000.0, 100.0), SplitConfig::default());
        let mut sdr = [0.0_f32; 12];
        let mut gain = [0.0_f32; 6];
        let mut stats = SplitStats::default();
        split.split_row(&[0.0_f32; 12], &mut sdr, &mut gain, 2, &mut stats);
    }
}
