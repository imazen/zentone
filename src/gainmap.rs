//! Luma gain map splitter — round-trippable HDR ↔ (SDR, log2 gain).
//!
//! Splits a linear-light HDR frame into an SDR base frame plus a per-pixel
//! `log2` gain map, using the ISO 21496-1 / Adobe Gain Map / Apple Ultra
//! HDR decode form:
//!
//! ```text
//! HDR_i = (SDR_i + base_offset_i) · 2^g − alternate_offset_i      (per channel i)
//! ```
//!
//! That is the exact formula implemented by `ultrahdr-core`
//! (`gainmap/apply.rs`, `apply_gain`) and consumed by
//! `zencodec::GainMapParams`. Round-trip is exact within float precision
//! when (a) the curve is strictly monotonic, (b) the observed gain fits
//! in `[min_log2, max_log2]`, and (c) the SDR rescale stays in `[0, 1]`.
//! Out-of-gamut highlights clamp on the SDR side and become lossy — the
//! splitter reports the count via [`SplitStats`].
//!
//! ## Required input descriptor
//!
//! Inputs are interleaved `&[f32]` rows with channels = 3 or 4.
//!
//! - **Transfer**: linear light. Linearize PQ/HLG/sRGB beforehand using
//!   `crate::pipeline` or `linear-srgb`.
//! - **Signal range**: full range. Expand narrow-range first.
//! - **Primaries**: arbitrary, but `SplitConfig::luma_weights` MUST match.
//!   Use [`LUMA_BT709`](crate::LUMA_BT709), [`LUMA_BT2020`](crate::LUMA_BT2020),
//!   or [`LUMA_P3`](crate::LUMA_P3).
//! - **Alpha**: passed through unchanged on RGBA rows.
//!
//! ## Wire-format alignment with `zencodec::GainMapParams`
//!
//! After splitting, build the gain map metadata as:
//!
//! | `GainMapChannel` field | source |
//! |---|---|
//! | `base_offset` | [`SplitConfig::base_offset`] (typ. `1.0/64.0`) |
//! | `alternate_offset` | [`SplitConfig::alternate_offset`] (typ. `1.0/64.0`) |
//! | `min` | `SplitConfig::min_log2` (or `stats.observed_min_log2` if tighter) |
//! | `max` | `SplitConfig::max_log2` (or `stats.observed_max_log2` if tighter) |
//! | `gamma` | encoder choice (typ. `1.0`); the splitter emits raw `log2` |
//!
//! The splitter intentionally emits **raw f32 log2 gain**. u8 quantization
//! and gamma encoding are zencodec's responsibility.
//!
//! ## Multi-channel gain maps
//!
//! Out of scope here — this module produces a single scalar gain per
//! pixel (luminance gain map). For per-channel RGB gain maps, see
//! `ultrahdr-core::compute_multichannel_gainmap`.

use crate::math::{exp2f, log2f};
use crate::{Bt2408Tonemapper, Bt2446B, Bt2446C, CompiledFilmicSpline, ToneMap, ToneMapCurve};
use alloc::vec;

/// A scalar luma tone curve: `Y_HDR` (linear, ≥0) → `Y_SDR` (linear).
///
/// # Contract
///
/// - **Input**: linear-light luminance, normalized so `1.0` matches the
///   curve's configured HDR peak. For the ITU curves this is
///   `hdr_peak_nits`; for [`ExtendedReinhardLuma`] it's `l_max`. Always
///   non-negative.
/// - **Output**: linear-light SDR luminance. Most implementors stay in
///   `[0, 1]`; some (e.g. [`Bt2446C`] past its inflection
///   point) may slightly exceed. The [`LumaGainMapSplitter`] clamps before
///   computing gain.
/// - **Strictly monotonic** on the operating range. The splitter relies on
///   monotonicity to invert the curve via per-pixel gain.
///
/// The trait is intentionally distinct from [`ToneMap`] — only curves
/// whose natural mode of use is luma-only should implement it. Per-channel
/// and matrix-based curves do not.
///
/// To wrap an ad-hoc closure, use [`LumaFn`].
pub trait LumaToneMap {
    /// Map a single linear-light luminance sample.
    fn map_luma(&self, y_hdr: f32) -> f32;

    /// Linear HDR-to-SDR peak headroom (`hdr_peak_nits / sdr_peak_nits`) for
    /// curves whose input `1.0` equals `hdr_peak_nits` rather than SDR diffuse
    /// white.
    ///
    /// ISO 21496-1 / Adobe Gain Map / Ultra HDR anchors both the base (SDR) and
    /// alternate (HDR) images on a **shared SDR white** (`1.0` = SDR diffuse
    /// white), so HDR highlights carry positive `log2` gains in `[0,
    /// log2(hdr_peak / sdr_peak)]`. Peak-normalized ITU curves
    /// ([`Bt2446B`], [`Bt2446C`], [`Bt2408Yrgb`]) override this method so
    /// [`LumaGainMapSplitter`] rescales HDR samples into SDR-white-anchored
    /// units before computing gain and divides back on decode.
    ///
    /// Scene-referred curves whose input `1.0` is already SDR white
    /// ([`HableFilmic`], [`ExtendedReinhardLuma`], [`CompiledFilmicSpline`],
    /// [`LumaFn`]) inherit the default `1.0`.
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

// Reference & boxed dispatch so the splitter can hold trait objects.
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
///
/// `MaxRgb` mode is also chromaticity-preserving, but the splitter
/// applies the curve as a Y function — wrapping the `MaxRgb` configuration
/// would silently change its meaning. Use this newtype to make the choice
/// explicit and unmistakable.
pub struct Bt2408Yrgb(Bt2408Tonemapper);

impl Bt2408Yrgb {
    /// Construct from `content_max_nits` and `display_max_nits`. Always uses
    /// `Yrgb` with BT.2020 luminance weights.
    pub fn new(content_max_nits: f32, display_max_nits: f32) -> Self {
        // Bt2408Tonemapper::new defaults to Yrgb + LUMA_BT2020.
        Self(Bt2408Tonemapper::new(content_max_nits, display_max_nits))
    }

    /// Construct with explicit luma weights. Always uses `Yrgb`.
    pub fn with_luma(content_max_nits: f32, display_max_nits: f32, luma: [f32; 3]) -> Self {
        // Bt2408Tonemapper::with_luma defaults to Yrgb.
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
        // Yrgb mode: scalar = luma·rgb; for grayscale [y,y,y] this is y.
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

/// Wraps a [`ToneMapCurve::ExtendedReinhard`] for use as a luma curve.
///
/// Other `ToneMapCurve` variants are intentionally not wrapped: they are
/// per-channel or matrix-based and would silently misbehave as luma curves.
pub struct ExtendedReinhardLuma {
    curve: ToneMapCurve,
}

impl ExtendedReinhardLuma {
    /// `l_max` is the white point in linear light; `luma` weights must
    /// match the input primaries.
    pub fn new(l_max: f32, luma: [f32; 3]) -> Self {
        Self {
            curve: ToneMapCurve::ExtendedReinhard { l_max, luma },
        }
    }
}

impl LumaToneMap for ExtendedReinhardLuma {
    #[inline]
    fn map_luma(&self, y: f32) -> f32 {
        self.curve.map_rgb([y, y, y])[0]
    }
}

/// John Hable's filmic curve from GDC 2010 ("Uncharted 2"). Identical math
/// to libultrahdr's reference implementation and the original GDC 2010 paper.
///
/// Parameter-free, monotonic on `[0, ∞)`, gentle shoulder, no luminance
/// calibration required. A reasonable zero-config default for HDR encoding
/// when no scene metadata (PQ peak, HLG peak) is available to pick a more
/// principled curve like [`Bt2408Yrgb`] or [`Bt2446C`].
///
/// Output is clamped to `[0, 1]`.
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

/// [`CompiledFilmicSpline`] as a luma curve.
///
/// Grayscale-invariant: for `[y,y,y]` input, `ratios = [1,1,1]` so the
/// desaturation term has no effect and all three output channels are equal.
/// On chromatic input the desaturation DOES remix chrominance — but that
/// only affects `map_rgb`, not `map_luma` which always feeds grayscale.
impl LumaToneMap for CompiledFilmicSpline {
    #[inline]
    fn map_luma(&self, y: f32) -> f32 {
        self.map_rgb([y, y, y])[0]
    }
}

// ----- Splitter -------------------------------------------------------------

/// Splitter configuration.
///
/// Defaults are chosen so the splitter "just works" with any qualifying
/// curve, including shadow-lifters like BT.2446 Method A. The `min_log2`
/// and `max_log2` fields are **safety clamps** that prevent infinite gain
/// at black or unreasonable values from numerical edge cases — they are
/// not quality knobs. The actual gain range to store in
/// `zencodec::GainMapChannel.{min,max}` should come from the
/// [`SplitStats::observed_min_log2`] / [`SplitStats::observed_max_log2`]
/// after a pass over the image.
#[derive(Debug, Clone, Copy)]
pub struct SplitConfig {
    /// RGB → Y weights. Must match the input primaries.
    /// Default: [`LUMA_BT2020`](crate::LUMA_BT2020).
    pub luma_weights: [f32; 3],
    /// Offset on the base (SDR) image. Maps to `GainMapChannel.base_offset`.
    /// Default `1/64` matches `ultrahdr-core::GainMapConfig`.
    pub base_offset: f32,
    /// Offset on the alternate (HDR) image. Maps to `GainMapChannel.alternate_offset`.
    /// Default `1/64` matches `ultrahdr-core::GainMapConfig`.
    pub alternate_offset: f32,
    /// Sanity floor on `log2` gain. Default `-4.0` (1/16×) tolerates
    /// shadow-lifting curves like BT.2446 Method A.
    pub min_log2: f32,
    /// Sanity ceiling on `log2` gain. Default `6.0` (64×) covers Apple
    /// Ultra HDR's ~9-stop headroom plus margin.
    pub max_log2: f32,
    /// Pre-desaturation (crosstalk) parameter in `[0.0, 0.33)`.
    ///
    /// Before the chromaticity-preserving RGB rescale, each HDR channel
    /// is blended toward the pixel's mean:
    /// ```text
    /// R' = (1 − 2α)·R + α·G + α·B
    /// ```
    /// This pulls saturated primaries toward gray in the SDR base, reducing
    /// the chance that the SDR rescale pushes a channel above `1.0`
    /// (out-of-gamut). [`LumaGainMapSplitter::apply_row`] and
    /// [`LumaGainMapSplitter::apply_row_weighted`] apply the inverse crosstalk
    /// matrix when reconstructing HDR, so round-trips through the splitter
    /// recover the original saturation on unclipped pixels. Note that an
    /// external ISO 21496-1 decoder that does not apply inverse crosstalk will
    /// render the slightly desaturated highlights directly.
    ///
    /// `0.0` = disabled (default). `0.10` is a conservative starting
    /// point; BT.2446-C uses up to `0.33` (but `0.33` is degenerate —
    /// collapses to grayscale).
    pub pre_desaturate: f32,
    /// HLG OOTF formula used when linearizing HLG inputs.
    ///
    /// Default: [`crate::pipeline::HlgOotfMode::Exact`] — spec-correct,
    /// luminance-preserving.
    ///
    /// Set to [`crate::pipeline::HlgOotfMode::LibultrahdrCompat`] for bit-parity with
    /// libultrahdr's encode path, which uses per-channel `pow(c, γ)`. Only
    /// affects [`LumaGainMapSplitter::split_hlg_row`] /
    /// [`LumaGainMapSplitter::apply_hlg_row`] (and the public
    /// [`crate::gainmap::hlg_to_normalized_linear_row_with_mode`]
    /// helper); PQ paths are unaffected.
    pub hlg_ootf_mode: crate::pipeline::HlgOotfMode,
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
            hlg_ootf_mode: crate::pipeline::HlgOotfMode::Exact,
        }
    }
}

/// Per-row statistics. Accumulate across rows; pass into `GainMapParams`
/// metadata or use to tighten `min_log2`/`max_log2` on a second pass.
#[derive(Debug, Clone, Copy)]
pub struct SplitStats {
    /// Smallest pre-clamp `log2` gain seen. Initialize to `f32::INFINITY`.
    pub observed_min_log2: f32,
    /// Largest pre-clamp `log2` gain seen. Initialize to `f32::NEG_INFINITY`.
    pub observed_max_log2: f32,
    /// Pixels where any SDR channel had to be clamped to `[0, 1]`. These
    /// pixels are NOT exactly invertible (HDR roundtrip will differ).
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

/// Splits HDR rows into (SDR, log2-gain) pairs around a [`LumaToneMap`].
///
/// Stateless after construction. Safe to share across threads (`Sync`)
/// when the inner curve is `Sync`.
pub struct LumaGainMapSplitter<T: LumaToneMap> {
    curve: T,
    cfg: SplitConfig,
}

impl<T: LumaToneMap> LumaGainMapSplitter<T> {
    /// Construct from a curve and config.
    pub fn new(curve: T, cfg: SplitConfig) -> Self {
        Self { curve, cfg }
    }

    /// Borrow the configuration (e.g. to feed into `GainMapParams`).
    pub fn config(&self) -> &SplitConfig {
        &self.cfg
    }

    /// Borrow the curve.
    pub fn curve(&self) -> &T {
        &self.curve
    }

    /// Encode one row.
    ///
    /// `hdr`: linear-light HDR (length = pixels · `channels`).
    /// `sdr_out`: receives linear SDR; must match `hdr.len()`.
    /// `gain_out`: receives one `log2` gain per pixel; length = pixels.
    /// `stats`: accumulator; updated in place.
    ///
    /// Panics if `channels` is not 3 or 4, or if lengths mismatch.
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

    /// Decode one row: SDR + log2 gain → HDR at full gain (`weight = 1.0`).
    ///
    /// Inverse of [`Self::split_row`] (modulo SDR clipping recorded in
    /// [`SplitStats::clipped_sdr_pixels`] and any external u8 quantization
    /// of the gain map).
    pub fn apply_row(&self, sdr: &[f32], gain: &[f32], hdr_out: &mut [f32], channels: u8) {
        self.apply_row_weighted(sdr, gain, hdr_out, channels, 1.0);
    }

    /// Decode one row with an ISO 21496-1 display headroom `weight` in
    /// `[-1.0, 1.0]` (`0.0` = SDR base rendition, `1.0` = full HDR alternate
    /// rendition, intermediate values smoothly adapt to partial-HDR displays):
    ///
    /// ```text
    /// HDR_iso = (SDR + base_offset) · 2^(weight · g) − alternate_offset
    /// ```
    ///
    /// Output is rescaled back into the curve's HDR input domain (dividing by
    /// [`LumaToneMap::hdr_headroom_linear`]), and inverse crosstalk is applied
    /// when [`SplitConfig::pre_desaturate`] is non-zero.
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
        // Convert peak-normalized HDR curves (where 1.0 = hdr_peak_nits) into
        // ISO 21496-1's shared SDR-white coordinate system (1.0 = sdr_peak_nits)
        // so emitted log2 gains are positive across HDR highlights instead of
        // negative.
        let boost = self.curve.hdr_headroom_linear().max(1e-6);

        for ((h, s), gp) in hdr
            .chunks_exact(CN)
            .zip(sdr.chunks_exact_mut(CN))
            .zip(gain.iter_mut())
        {
            let r = h[0].max(0.0);
            let gc = h[1].max(0.0);
            let bl = h[2].max(0.0);

            // Optional pre-desaturation (crosstalk matrix).
            // Blends each channel toward the pixel mean to keep the
            // chromaticity-preserving SDR base inside [0, 1]. Inverse crosstalk
            // is applied in `apply_cn` on decode so the desaturation actually
            // prevents SDR clipping instead of cancelling before the clamp.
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

            // Anchor HDR and SDR to the same SDR white per ISO 21496-1.
            let cr_iso = cr * boost;
            let cg_iso = cg * boost;
            let cb_iso = cb * boost;
            let y_hdr_iso = y_curve * boost;

            // Choose gain from the luma ratio. Guard 0/0 when both offsets are 0.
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

            // Per-channel SDR from the (possibly desaturated) SDR-white-anchored
            // HDR channels:
            //   HDR_iso = (SDR + b) · 2^g − a   ⇒   SDR = (HDR_iso + a) / 2^g − b
            let s0 = (cr_iso + a) / m - b;
            let s1 = (cg_iso + a) / m - b;
            let s2 = (cb_iso + a) / m - b;

            // Clip detection uses a small tolerance so float roundoff in the
            // log2/exp2 round of `m` doesn't get flagged as a real out-of-gamut
            // event. Real out-of-gamut highlights overshoot 1.0 by far more.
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

    /// Encode one PQ-encoded HDR row (BT.2020 or BT.709 wire), normalizing
    /// internally so `1.0 = content_peak_nits` before applying the curve.
    ///
    /// PQ samples range `[0, 1]` mapping to `[0, 10000 nits]` (ST.2084).
    /// This method linearizes, rescales to `1.0 = content_peak_nits`, runs
    /// [`Self::split_row`], and emits **linear-light SDR** in `[0, 1]`.
    /// Caller may then sRGB-encode for storage. Allocates a transient
    /// linear buffer; for hot paths, call [`pq_to_normalized_linear_row`]
    /// + [`Self::split_row`] directly with reused buffers.
    pub fn split_pq_row(
        &self,
        pq: &[f32],
        sdr_linear: &mut [f32],
        gain: &mut [f32],
        channels: u8,
        content_peak_nits: f32,
        stats: &mut SplitStats,
    ) {
        let mut linear = vec![0.0_f32; pq.len()];
        linear.copy_from_slice(pq);
        pq_to_normalized_linear_row(&mut linear, channels, content_peak_nits);
        self.split_row(&linear, sdr_linear, gain, channels, stats);
    }

    /// Encode one HLG-encoded HDR row. Linearizes via the HLG inverse OETF +
    /// OOTF, rescales so `1.0 = content_peak_nits`, then splits.
    ///
    /// Allocates a transient linear buffer; for hot paths, call
    /// [`hlg_to_normalized_linear_row`] + [`Self::split_row`] with reused
    /// buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn split_hlg_row(
        &self,
        hlg: &[f32],
        sdr_linear: &mut [f32],
        gain: &mut [f32],
        channels: u8,
        display_peak_nits: f32,
        content_peak_nits: f32,
        stats: &mut SplitStats,
    ) {
        let mut linear = vec![0.0_f32; hlg.len()];
        linear.copy_from_slice(hlg);
        hlg_to_normalized_linear_row_with_mode(
            &mut linear,
            channels,
            display_peak_nits,
            content_peak_nits,
            self.cfg.hlg_ootf_mode,
        );
        self.split_row(&linear, sdr_linear, gain, channels, stats);
    }

    /// Decode a linear-light SDR row + log2 gain row back to HLG-encoded HDR.
    /// Inverse of [`Self::split_hlg_row`].
    pub fn apply_hlg_row(
        &self,
        sdr_linear: &[f32],
        gain: &[f32],
        hlg_out: &mut [f32],
        channels: u8,
        display_peak_nits: f32,
        content_peak_nits: f32,
    ) {
        self.apply_row(sdr_linear, gain, hlg_out, channels);
        normalized_linear_to_hlg_row_with_mode(
            hlg_out,
            channels,
            display_peak_nits,
            content_peak_nits,
            self.cfg.hlg_ootf_mode,
        );
    }

    /// Decode a linear-light SDR row + log2 gain row back to PQ-encoded HDR.
    /// Inverse of [`Self::split_pq_row`].
    pub fn apply_pq_row(
        &self,
        sdr_linear: &[f32],
        gain: &[f32],
        pq_out: &mut [f32],
        channels: u8,
        content_peak_nits: f32,
    ) {
        self.apply_row(sdr_linear, gain, pq_out, channels);
        normalized_linear_to_pq_row(pq_out, channels, content_peak_nits);
    }
}

// ----- PQ helpers -----------------------------------------------------------

/// Linearize a PQ row in place and rescale so `1.0 = content_peak_nits`.
///
/// Use as a preprocessing step before [`LumaGainMapSplitter::split_row`]
/// when your HDR source is PQ (ST.2084) wire format. RGBA alpha in
/// channel 3 is passed through unchanged.
///
/// `content_peak_nits` is the source content peak (e.g. 1000 for an
/// HDR10 1000-nit master). Curves like [`Bt2446B`] expect `1.0` to mean
/// their constructor's `hdr_peak_nits`.
pub fn pq_to_normalized_linear_row(in_out: &mut [f32], channels: u8, content_peak_nits: f32) {
    assert!(channels == 3 || channels == 4, "channels must be 3 or 4");
    assert!(
        content_peak_nits > 0.0,
        "content_peak_nits must be positive"
    );
    let scale = 10000.0 / content_peak_nits;
    match channels {
        3 => {
            let len = in_out.len() - (in_out.len() % 3);
            let slice = &mut in_out[..len];
            linear_srgb::default::pq_to_linear_slice(slice);
            for v in slice.iter_mut() {
                *v *= scale;
            }
        }
        4 => {
            let mut buf = [[0.0_f32; 3]; 256];
            for chunk in in_out.chunks_mut(256 * 4) {
                let (rgba, _) = chunk.as_chunks_mut::<4>();
                let n = rgba.len();
                for (dst, src) in buf[..n].iter_mut().zip(rgba.iter()) {
                    *dst = [src[0], src[1], src[2]];
                }
                let rgb = &mut buf[..n];
                linear_srgb::default::pq_to_linear_slice(rgb.as_flattened_mut());
                for (dst, src) in rgba.iter_mut().zip(rgb.iter()) {
                    dst[0] = src[0] * scale;
                    dst[1] = src[1] * scale;
                    dst[2] = src[2] * scale;
                }
            }
        }
        _ => unreachable!(),
    }
}

/// Inverse of [`pq_to_normalized_linear_row`]. Encodes a linear-light
/// row (where `1.0 = content_peak_nits`) into PQ wire format in place.
pub fn normalized_linear_to_pq_row(in_out: &mut [f32], channels: u8, content_peak_nits: f32) {
    assert!(channels == 3 || channels == 4, "channels must be 3 or 4");
    assert!(
        content_peak_nits > 0.0,
        "content_peak_nits must be positive"
    );
    let inv_scale = content_peak_nits / 10000.0;
    match channels {
        3 => {
            let len = in_out.len() - (in_out.len() % 3);
            let slice = &mut in_out[..len];
            for v in slice.iter_mut() {
                *v *= inv_scale;
            }
            linear_srgb::default::linear_to_pq_slice(slice);
        }
        4 => {
            let mut buf = [[0.0_f32; 3]; 256];
            for chunk in in_out.chunks_mut(256 * 4) {
                let (rgba, _) = chunk.as_chunks_mut::<4>();
                let n = rgba.len();
                for (dst, src) in buf[..n].iter_mut().zip(rgba.iter()) {
                    *dst = [src[0] * inv_scale, src[1] * inv_scale, src[2] * inv_scale];
                }
                let rgb = &mut buf[..n];
                linear_srgb::default::linear_to_pq_slice(rgb.as_flattened_mut());
                for (dst, src) in rgba.iter_mut().zip(rgb.iter()) {
                    dst[0] = src[0];
                    dst[1] = src[1];
                    dst[2] = src[2];
                }
            }
        }
        _ => unreachable!(),
    }
}

// ----- HLG helpers ----------------------------------------------------------

/// Linearize an HLG-encoded row in place, apply the OOTF, and rescale
/// so `1.0 = content_peak_nits`.
///
/// HLG wire values in `[0, 1]` are decoded via the HLG inverse OETF
/// (from `linear-srgb`) to scene-linear, then the BT.2100 OOTF is
/// applied with [`hlg_system_gamma`](crate::hlg::hlg_system_gamma) for
/// `display_peak_nits`. The result is display-linear, normalized so
/// `1.0 = content_peak_nits`.
///
/// RGBA alpha in channel 3 is passed through unchanged.
pub fn hlg_to_normalized_linear_row(
    in_out: &mut [f32],
    channels: u8,
    display_peak_nits: f32,
    content_peak_nits: f32,
) {
    hlg_to_normalized_linear_row_with_mode(
        in_out,
        channels,
        display_peak_nits,
        content_peak_nits,
        crate::pipeline::HlgOotfMode::Exact,
    );
}

/// Like [`hlg_to_normalized_linear_row`] but lets the caller choose the
/// HLG OOTF formula.
///
/// Use [`HlgOotfMode::LibultrahdrCompat`](crate::pipeline::HlgOotfMode::LibultrahdrCompat)
/// to bit-match libultrahdr's encode path (per-channel `pow(c, γ)`).
pub fn hlg_to_normalized_linear_row_with_mode(
    in_out: &mut [f32],
    channels: u8,
    display_peak_nits: f32,
    content_peak_nits: f32,
    mode: crate::pipeline::HlgOotfMode,
) {
    assert!(channels == 3 || channels == 4, "channels must be 3 or 4");
    assert!(
        content_peak_nits > 0.0,
        "content_peak_nits must be positive"
    );
    let gamma = crate::hlg::hlg_system_gamma(display_peak_nits);
    // After OOTF, output is display-linear in [0, 1] where 1.0 = display_peak_nits.
    // Rescale so 1.0 = content_peak_nits.
    let scale = display_peak_nits / content_peak_nits;
    let apply_rgb = |rgb: &mut [[f32; 3]]| {
        linear_srgb::default::hlg_to_linear_slice(rgb.as_flattened_mut());
        match mode {
            crate::pipeline::HlgOotfMode::Exact => crate::hlg::hlg_ootf_row_simd(rgb, gamma),
            crate::pipeline::HlgOotfMode::LibultrahdrCompat => {
                crate::hlg::hlg_ootf_approx_row_simd(rgb, gamma)
            }
        }
        for v in rgb.as_flattened_mut() {
            *v *= scale;
        }
    };
    match channels {
        3 => {
            let (rgb, _) = in_out.as_chunks_mut::<3>();
            apply_rgb(rgb);
        }
        4 => {
            let mut buf = [[0.0_f32; 3]; 256];
            for chunk in in_out.chunks_mut(256 * 4) {
                let (rgba, _) = chunk.as_chunks_mut::<4>();
                let n = rgba.len();
                for (dst, src) in buf[..n].iter_mut().zip(rgba.iter()) {
                    *dst = [src[0], src[1], src[2]];
                }
                apply_rgb(&mut buf[..n]);
                for (dst, src) in rgba.iter_mut().zip(buf[..n].iter()) {
                    dst[0] = src[0];
                    dst[1] = src[1];
                    dst[2] = src[2];
                }
            }
        }
        _ => unreachable!(),
    }
}

/// Inverse of [`hlg_to_normalized_linear_row`]. Encodes a display-linear
/// row (where `1.0 = content_peak_nits`) back to HLG wire format in place.
pub fn normalized_linear_to_hlg_row(
    in_out: &mut [f32],
    channels: u8,
    display_peak_nits: f32,
    content_peak_nits: f32,
) {
    normalized_linear_to_hlg_row_with_mode(
        in_out,
        channels,
        display_peak_nits,
        content_peak_nits,
        crate::pipeline::HlgOotfMode::Exact,
    );
}

/// Like [`normalized_linear_to_hlg_row`] but lets the caller choose the
/// inverse OOTF formula. Must match the mode used on the forward path.
pub fn normalized_linear_to_hlg_row_with_mode(
    in_out: &mut [f32],
    channels: u8,
    display_peak_nits: f32,
    content_peak_nits: f32,
    mode: crate::pipeline::HlgOotfMode,
) {
    assert!(channels == 3 || channels == 4, "channels must be 3 or 4");
    assert!(
        content_peak_nits > 0.0,
        "content_peak_nits must be positive"
    );
    let gamma = crate::hlg::hlg_system_gamma(display_peak_nits);
    let inv_scale = content_peak_nits / display_peak_nits;
    let apply_rgb = |rgb: &mut [[f32; 3]]| {
        for v in rgb.as_flattened_mut() {
            *v *= inv_scale;
        }
        match mode {
            crate::pipeline::HlgOotfMode::Exact => {
                crate::hlg::hlg_inverse_ootf_row_simd(rgb, gamma)
            }
            crate::pipeline::HlgOotfMode::LibultrahdrCompat => {
                crate::hlg::hlg_inverse_ootf_approx_row_simd(rgb, gamma)
            }
        }
        linear_srgb::default::linear_to_hlg_slice(rgb.as_flattened_mut());
    };
    match channels {
        3 => {
            let (rgb, _) = in_out.as_chunks_mut::<3>();
            apply_rgb(rgb);
        }
        4 => {
            let mut buf = [[0.0_f32; 3]; 256];
            for chunk in in_out.chunks_mut(256 * 4) {
                let (rgba, _) = chunk.as_chunks_mut::<4>();
                let n = rgba.len();
                for (dst, src) in buf[..n].iter_mut().zip(rgba.iter()) {
                    *dst = [src[0], src[1], src[2]];
                }
                apply_rgb(&mut buf[..n]);
                for (dst, src) in rgba.iter_mut().zip(buf[..n].iter()) {
                    dst[0] = src[0];
                    dst[1] = src[1];
                    dst[2] = src[2];
                }
            }
        }
        _ => unreachable!(),
    }
}

/// Encode a display-linear HDR [`PixelView`](zenpixels::PixelView)
/// (`RGBF32`/`RGBAF32`, `1.0 = content_peak_nits`) to an HLG `RGB16`
/// [`PixelBuf`](zenpixels::PixelBuf) in one call — the `PixelBuf`-level
/// companion to [`normalized_linear_to_hlg_row`].
///
/// Inspects input [`Primaries`](zenpixels::Primaries): BT.2020 passes straight
/// through, BT.709 and Display P3 are converted to BT.2020 in linear light
/// before the BT.2100 inverse OOTF + HLG OETF, and unsupported/unknown
/// primaries return `None`. Quantizes to native-endian `u16` (round-to-nearest,
/// clamped) and drops alpha. Returns `None` for non-`{RGB,RGBA}F32`-Linear
/// input.
///
/// The output format is [`PixelFormat::RGB16_BT2100_HLG_SCENE`](zenpixels::PixelFormat::RGB16_BT2100_HLG_SCENE)
/// (BT.2020 primaries, HLG transfer, full-range CICP 9/18/0). For full
/// container/transfer/gain-map pipelines, use `zenpixels-convert`.
#[cfg(feature = "zenpixels")]
pub fn normalized_linear_to_hlg_buffer(
    src: zenpixels::PixelView<'_>,
    display_peak_nits: f32,
    content_peak_nits: f32,
) -> Option<zenpixels::PixelBuf> {
    use zenpixels::{PixelFormat, Primaries, SampleLayout, Transfer};
    let fmt = src.format();
    let channels: usize = if fmt.layout() == SampleLayout::RGBF32 {
        3
    } else if fmt.layout() == SampleLayout::RGBAF32 {
        4
    } else {
        return None;
    };
    if fmt.transfer() != Some(Transfer::Linear) {
        return None;
    }
    let to_bt2020: Option<&[[f32; 3]; 3]> = match fmt.primaries() {
        Some(Primaries::Bt2020) => None,
        Some(Primaries::Bt709) => Some(&crate::gamut::BT709_TO_BT2020),
        Some(Primaries::DisplayP3) => Some(&crate::gamut::P3_TO_BT2020),
        _ => return None,
    };
    let (w, h) = (src.width(), src.height());
    let mut rgb_row = alloc::vec::Vec::with_capacity(w as usize);
    let mut samples = alloc::vec::Vec::with_capacity(w as usize * h as usize * 3);
    let px_bytes = channels * 4;
    for row_bytes in src.rows() {
        rgb_row.clear();
        for px in row_bytes.chunks_exact(px_bytes) {
            let r = f32::from_ne_bytes([px[0], px[1], px[2], px[3]]);
            let g = f32::from_ne_bytes([px[4], px[5], px[6], px[7]]);
            let b = f32::from_ne_bytes([px[8], px[9], px[10], px[11]]);
            rgb_row.push([r, g, b]);
        }
        if let Some(m) = to_bt2020 {
            crate::gamut::apply_matrix_row_simd(m, &mut rgb_row);
        }
        normalized_linear_to_hlg_row(
            rgb_row.as_flattened_mut(),
            3,
            display_peak_nits,
            content_peak_nits,
        );
        for px in &rgb_row {
            for &c in px {
                samples.push((c.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16);
            }
        }
    }
    zenpixels::PixelBuf::from_samples(samples, w, h, PixelFormat::RGB16_BT2100_HLG_SCENE).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FilmicSplineConfig, LUMA_BT709, LUMA_BT2020};
    use alloc::vec;
    use alloc::vec::Vec;

    /// Contract every `LumaToneMap` impl must satisfy:
    ///   - `T(0)` is near zero (some curves like filmic lift blacks slightly)
    ///   - strictly monotonic on the operating range
    ///   - finite output
    ///
    /// Output is **not** required to stay within `[0, 1]` — some curves
    /// (e.g. `Bt2446C` past its inflection point) overshoot slightly. The
    /// splitter clamps before computing gain.
    fn assert_luma_curve_well_behaved<T: LumaToneMap>(curve: &T, max_input: f32, name: &str) {
        let zero = curve.map_luma(0.0);
        // Filmic curves lift black to a small target (e.g. 0.015% of SDR peak).
        assert!(zero.abs() < 2e-3, "{name}: T(0) = {zero}, expected near 0");

        let mut prev = curve.map_luma(0.0);
        let steps = 256;
        for i in 1..=steps {
            let y = (i as f32 / steps as f32) * max_input;
            let s = curve.map_luma(y);
            assert!(s.is_finite(), "{name}: T({y}) = {s} not finite");
            assert!(
                s >= prev - 1.0e-5,
                "{name}: not monotonic at y={y}: {prev} -> {s}"
            );
            prev = s;
        }
    }

    #[test]
    fn bt2446c_well_behaved() {
        let c = Bt2446C::new(1000.0, 100.0);
        assert_luma_curve_well_behaved(&c, 10.0, "Bt2446C");
    }

    #[test]
    fn bt2446b_well_behaved() {
        let c = Bt2446B::new(1000.0, 100.0);
        assert_luma_curve_well_behaved(&c, 10.0, "Bt2446B");
    }

    #[test]
    fn bt2408_yrgb_well_behaved() {
        let c = Bt2408Yrgb::new(4000.0, 1000.0);
        assert_luma_curve_well_behaved(&c, 10.0, "Bt2408Yrgb");
    }

    #[test]
    fn extended_reinhard_well_behaved() {
        let c = ExtendedReinhardLuma::new(4.0, LUMA_BT709);
        assert_luma_curve_well_behaved(&c, 10.0, "ExtendedReinhardLuma");
    }

    #[test]
    fn filmic_spline_well_behaved() {
        let c = CompiledFilmicSpline::new(&FilmicSplineConfig::default());
        assert_luma_curve_well_behaved(&c, 10.0, "CompiledFilmicSpline");
    }

    #[test]
    fn hable_filmic_well_behaved() {
        let c = HableFilmic::new();
        assert_luma_curve_well_behaved(&c, 10.0, "HableFilmic");
    }

    #[test]
    fn hable_filmic_clamps_high_input() {
        let c = HableFilmic::new();
        // Above the W=11.2 normalization point, Hable saturates to ~1.0.
        let s = c.map_luma(100.0);
        assert!((0.0..=1.0).contains(&s), "HableFilmic out of range: {s}");
        assert!(s > 0.95, "HableFilmic expected near 1.0 at high input: {s}");
    }

    #[test]
    fn round_trip_hable_filmic_grayscale_exact() {
        let split = LumaGainMapSplitter::new(
            HableFilmic::new(),
            SplitConfig {
                luma_weights: LUMA_BT709,
                max_log2: 10.0,
                ..Default::default()
            },
        );
        let hdr = synth_grayscale_hdr_row(16, 3, 4.0);
        let mut sdr = vec![0.0; hdr.len()];
        let mut gain = vec![0.0; hdr.len() / 3];
        let mut rec = vec![0.0; hdr.len()];
        let mut stats = SplitStats::default();
        split.split_row(&hdr, &mut sdr, &mut gain, 3, &mut stats);
        split.apply_row(&sdr, &gain, &mut rec, 3);
        assert_eq!(stats.clipped_sdr_pixels, 0, "grayscale should never clip");
        for (a, b) in hdr.iter().zip(&rec) {
            assert!((a - b).abs() < 1e-4, "round-trip drift: {a} vs {b}");
        }
    }

    /// Build a grayscale HDR row in `[0, max]`. Grayscale is the exact
    /// round-trip case: no SDR channel is pushed out of `[0, 1]` by the
    /// chromaticity-preserving rescale.
    fn synth_grayscale_hdr_row(pixels: usize, channels: u8, max: f32) -> Vec<f32> {
        let mut row = Vec::with_capacity(pixels * channels as usize);
        for i in 0..pixels {
            let y = (i as f32 / pixels.max(1) as f32) * max;
            row.push(y);
            row.push(y);
            row.push(y);
            if channels == 4 {
                row.push(0.25 + (i as f32 / pixels.max(1) as f32) * 0.5);
            }
        }
        row
    }

    /// End-to-end exact round-trip on grayscale HDR with Bt2446C.
    /// Grayscale + wide gain range = no clamping anywhere.
    #[test]
    fn round_trip_bt2446c_grayscale_exact() {
        let split = LumaGainMapSplitter::new(
            Bt2446C::new(1000.0, 100.0),
            SplitConfig {
                luma_weights: LUMA_BT709,
                max_log2: 10.0,
                ..Default::default()
            },
        );
        let hdr = synth_grayscale_hdr_row(16, 3, 4.0);
        let mut sdr = vec![0.0; hdr.len()];
        let mut gain = vec![0.0; hdr.len() / 3];
        let mut rec = vec![0.0; hdr.len()];
        let mut stats = SplitStats::default();
        split.split_row(&hdr, &mut sdr, &mut gain, 3, &mut stats);
        split.apply_row(&sdr, &gain, &mut rec, 3);
        assert_eq!(stats.clipped_sdr_pixels, 0, "grayscale should never clip");
        for (a, b) in hdr.iter().zip(&rec) {
            assert!((a - b).abs() < 1e-4, "round-trip drift: {a} vs {b}");
        }
    }

    /// Same exact-round-trip property for all other qualifying curves.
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
                alloc::boxed::Box::new(Bt2446B::new(1000.0, 100.0)),
                "Bt2446B",
            ),
            (
                alloc::boxed::Box::new(Bt2408Yrgb::with_luma(4000.0, 1000.0, LUMA_BT2020)),
                "Bt2408Yrgb",
            ),
            (
                alloc::boxed::Box::new(ExtendedReinhardLuma::new(4.0, LUMA_BT2020)),
                "ExtendedReinhardLuma",
            ),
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
            assert_eq!(
                stats.clipped_sdr_pixels, 0,
                "{name}: grayscale should never clip"
            );
            for (i, (a, b)) in hdr.iter().zip(&rec).enumerate() {
                assert!((a - b).abs() < 1e-4, "{name}: drift at [{i}]: {a} vs {b}");
            }
        }
    }

    /// Exercise the clipping path: chromatic HDR with a narrow gain range
    /// is allowed to drift on clipped pixels, but un-clipped pixels still
    /// round-trip exactly.
    #[test]
    fn chromatic_hdr_clipped_pixels_isolated() {
        let split = LumaGainMapSplitter::new(
            Bt2446C::new(1000.0, 100.0),
            SplitConfig {
                luma_weights: LUMA_BT709,
                max_log2: 10.0,
                ..Default::default()
            },
        );
        // Mix of grayscale (round-trippable) and saturated (will clip).
        let hdr: Vec<f32> = vec![
            0.5, 0.5, 0.5, // grayscale, exact
            0.1, 0.1, 0.1, // grayscale, exact
            4.0, 0.05, 0.05, // saturated red highlight: SDR rescale will clip
        ];
        let mut sdr = vec![0.0; hdr.len()];
        let mut gain = vec![0.0; hdr.len() / 3];
        let mut rec = vec![0.0; hdr.len()];
        let mut stats = SplitStats::default();
        split.split_row(&hdr, &mut sdr, &mut gain, 3, &mut stats);
        split.apply_row(&sdr, &gain, &mut rec, 3);
        assert!(
            stats.clipped_sdr_pixels >= 1,
            "expected the saturated pixel to clip, stats: {stats:?}"
        );
        // First two grayscale pixels MUST be exact even though pixel 2 clipped.
        for i in 0..6 {
            assert!(
                (hdr[i] - rec[i]).abs() < 1e-4,
                "grayscale drift at [{i}]: {} vs {}",
                hdr[i],
                rec[i]
            );
        }
        // Third pixel: SDR was clamped, so HDR doesn't round-trip — but the
        // recovered values must still be finite and non-negative.
        for v in &rec[6..9] {
            assert!(v.is_finite() && *v >= 0.0, "pixel 2 invalid: {v}");
        }
    }

    /// Alpha is preserved through encode and decode on RGBA rows.
    #[test]
    fn rgba_alpha_passthrough() {
        let split = LumaGainMapSplitter::new(Bt2446C::new(1000.0, 100.0), SplitConfig::default());
        let hdr = synth_grayscale_hdr_row(4, 4, 0.6);
        let mut sdr = vec![0.0; hdr.len()];
        let mut gain = vec![0.0; hdr.len() / 4];
        let mut rec = vec![0.0; hdr.len()];
        let mut stats = SplitStats::default();
        split.split_row(&hdr, &mut sdr, &mut gain, 4, &mut stats);
        split.apply_row(&sdr, &gain, &mut rec, 4);
        for (i, src) in hdr.chunks_exact(4).enumerate() {
            assert_eq!(sdr[i * 4 + 3], src[3], "sdr alpha drift at pixel {i}");
            assert_eq!(rec[i * 4 + 3], src[3], "rec alpha drift at pixel {i}");
        }
    }

    /// Pixels above the `max_log2` clamp must still produce valid output
    /// and bump `clipped_sdr_pixels` rather than panic.
    #[test]
    fn extreme_highlights_clamp_gracefully() {
        let cfg = SplitConfig {
            max_log2: 3.0, // 8× cap; HDR with luma 100 will exceed
            ..Default::default()
        };
        let lo = cfg.min_log2;
        let hi = cfg.max_log2;
        let split = LumaGainMapSplitter::new(Bt2446C::new(1000.0, 100.0), cfg);
        // 100.0 is way above the spec's [0,1] normalized HDR range and
        // exercises the max_log2 clip. 0.05 sits in BT.2446-C's linear
        // branch (50 nits < Y_ip ≈ 69.81 nits) where HDR > SDR holds and
        // the gain stays in the conventional positive band.
        let hdr = vec![100.0_f32, 100.0, 100.0, 0.05, 0.05, 0.05];
        let mut sdr = vec![0.0; hdr.len()];
        let mut gain = vec![0.0; hdr.len() / 3];
        let mut stats = SplitStats::default();
        split.split_row(&hdr, &mut sdr, &mut gain, 3, &mut stats);
        for v in &sdr {
            assert!((0.0..=1.0).contains(v), "SDR out of range: {v}");
        }
        for v in &gain {
            assert!((lo..=hi).contains(v), "gain out of clamp: {v}");
        }
        assert!(
            stats.observed_max_log2 > 3.0,
            "observed_max_log2 should report pre-clamp value, got {}",
            stats.observed_max_log2
        );
    }

    /// PQ HDR → split → apply → PQ HDR round-trips on grayscale within
    /// PQ wire-format precision (~3e-6 per linear-srgb's `linear_to_pq`).
    #[test]
    fn pq_round_trip_grayscale() {
        let split = LumaGainMapSplitter::new(
            Bt2446C::new(1000.0, 100.0),
            SplitConfig {
                luma_weights: LUMA_BT2020,
                ..Default::default()
            },
        );
        // Eight grayscale PQ samples spanning shadows to highlights.
        // PQ 0.58 ≈ 203 nits (HDR Reference White); PQ 0.75 ≈ 1000 nits.
        let pq: Vec<f32> = (0..8)
            .flat_map(|i| {
                let v = i as f32 / 7.0 * 0.75; // up to 1000 nits @ peak=1000
                [v, v, v]
            })
            .collect();
        let mut sdr = vec![0.0; pq.len()];
        let mut gain = vec![0.0; pq.len() / 3];
        let mut rec = vec![0.0; pq.len()];
        let mut stats = SplitStats::default();
        split.split_pq_row(&pq, &mut sdr, &mut gain, 3, 1000.0, &mut stats);
        split.apply_pq_row(&sdr, &gain, &mut rec, 3, 1000.0);
        for (i, (a, b)) in pq.iter().zip(&rec).enumerate() {
            // PQ encode/decode itself is ~3e-6 accurate — round-trip is
            // dominated by that, not the splitter.
            assert!(
                (a - b).abs() < 1e-3,
                "PQ round-trip drift at [{i}]: {a} vs {b}"
            );
        }
    }

    /// Standalone PQ helper round-trip.
    #[test]
    fn pq_helpers_round_trip() {
        let data: Vec<f32> = (0..15).map(|i| i as f32 / 14.0).collect();
        let mut roundtrip = data.clone();
        pq_to_normalized_linear_row(&mut roundtrip, 3, 1000.0);
        normalized_linear_to_pq_row(&mut roundtrip, 3, 1000.0);
        for (i, (a, b)) in data.iter().zip(&roundtrip).enumerate() {
            assert!((a - b).abs() < 1e-3, "PQ helper drift at [{i}]: {a} vs {b}");
        }
    }

    /// PQ helper preserves alpha untouched on RGBA rows.
    #[test]
    fn pq_helper_alpha_untouched() {
        let mut row: Vec<f32> = vec![0.5, 0.5, 0.5, 0.42, 0.7, 0.7, 0.7, 0.99];
        pq_to_normalized_linear_row(&mut row, 4, 1000.0);
        assert!((row[3] - 0.42).abs() < 1e-9);
        assert!((row[7] - 0.99).abs() < 1e-9);
    }

    /// HLG HDR → split → apply → HLG HDR round-trips on grayscale.
    #[test]
    fn hlg_round_trip_grayscale() {
        let split = LumaGainMapSplitter::new(
            Bt2446B::new(1000.0, 100.0),
            SplitConfig {
                luma_weights: LUMA_BT2020,
                ..Default::default()
            },
        );
        // HLG samples: 0.75 = reference white; up to 0.9.
        let hlg: Vec<f32> = (0..8)
            .flat_map(|i| {
                let v = 0.1 + i as f32 / 7.0 * 0.8;
                [v, v, v]
            })
            .collect();
        let mut sdr = vec![0.0; hlg.len()];
        let mut gain = vec![0.0; hlg.len() / 3];
        let mut rec = vec![0.0; hlg.len()];
        let mut stats = SplitStats::default();
        split.split_hlg_row(&hlg, &mut sdr, &mut gain, 3, 1000.0, 1000.0, &mut stats);
        split.apply_hlg_row(&sdr, &gain, &mut rec, 3, 1000.0, 1000.0);
        for (i, (a, b)) in hlg.iter().zip(&rec).enumerate() {
            assert!(
                (a - b).abs() < 5e-3,
                "HLG round-trip drift at [{i}]: {a} vs {b}"
            );
        }
    }

    /// HLG helpers round-trip.
    #[test]
    fn hlg_helpers_round_trip() {
        let data: Vec<f32> = (0..15).map(|i| 0.05 + i as f32 / 14.0 * 0.9).collect();
        let mut roundtrip = data.clone();
        hlg_to_normalized_linear_row(&mut roundtrip, 3, 1000.0, 1000.0);
        normalized_linear_to_hlg_row(&mut roundtrip, 3, 1000.0, 1000.0);
        for (i, (a, b)) in data.iter().zip(&roundtrip).enumerate() {
            assert!(
                (a - b).abs() < 5e-3,
                "HLG helper drift at [{i}]: {a} vs {b}"
            );
        }
    }

    /// Pre-desaturation reduces clipping on saturated highlights.
    #[test]
    fn pre_desaturation_reduces_clipping() {
        let hdr: Vec<f32> = vec![
            4.0, 0.05, 0.05, // saturated red — will clip without desaturation
            0.05, 4.0, 0.05, // saturated green
            0.05, 0.05, 4.0, // saturated blue
        ];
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
                pre_desaturate: 0.10,
                ..Default::default()
            },
        );
        let mut sdr_a = vec![0.0; hdr.len()];
        let mut sdr_b = vec![0.0; hdr.len()];
        let mut gain_a = vec![0.0; hdr.len() / 3];
        let mut gain_b = vec![0.0; hdr.len() / 3];
        let mut stats_a = SplitStats::default();
        let mut stats_b = SplitStats::default();
        no_desat.split_row(&hdr, &mut sdr_a, &mut gain_a, 3, &mut stats_a);
        with_desat.split_row(&hdr, &mut sdr_b, &mut gain_b, 3, &mut stats_b);
        assert!(
            stats_a.clipped_sdr_pixels > 0,
            "saturated pixels should clip without desaturation"
        );
        assert!(
            stats_b.clipped_sdr_pixels <= stats_a.clipped_sdr_pixels,
            "desaturation should reduce or equal clipping: {} vs {}",
            stats_b.clipped_sdr_pixels,
            stats_a.clipped_sdr_pixels
        );
    }

    /// Pre-desaturation preserves exact grayscale round-trip.
    #[test]
    fn pre_desaturation_grayscale_exact() {
        let split = LumaGainMapSplitter::new(
            Bt2446C::new(1000.0, 100.0),
            SplitConfig {
                pre_desaturate: 0.15,
                ..Default::default()
            },
        );
        let hdr = synth_grayscale_hdr_row(16, 3, 2.0);
        let mut sdr = vec![0.0; hdr.len()];
        let mut gain = vec![0.0; hdr.len() / 3];
        let mut rec = vec![0.0; hdr.len()];
        let mut stats = SplitStats::default();
        split.split_row(&hdr, &mut sdr, &mut gain, 3, &mut stats);
        split.apply_row(&sdr, &gain, &mut rec, 3);
        assert_eq!(stats.clipped_sdr_pixels, 0);
        for (a, b) in hdr.iter().zip(&rec) {
            assert!(
                (a - b).abs() < 1e-4,
                "grayscale drift with desaturation: {a} vs {b}"
            );
        }
    }

    /// zentone#34: peak-normalized ITU curves must emit positive ISO 21496-1
    /// log2 gains anchored to SDR white rather than negative gains caused by
    /// dividing peak-normalized HDR (`1.0 = 1000 nits`) by SDR (`1.0 = 100 nits`).
    #[test]
    fn bt2446c_emits_positive_iso21496_gains() {
        let split = LumaGainMapSplitter::new(Bt2446C::new(1000.0, 100.0), SplitConfig::default());
        // 50 nits (0.05), 203 nits (0.203), 1000 nits (1.0)
        let hdr = vec![0.05, 0.05, 0.05, 0.203, 0.203, 0.203, 1.0, 1.0, 1.0];
        let mut sdr = vec![0.0; hdr.len()];
        let mut gain = vec![0.0; 3];
        let mut stats = SplitStats::default();
        split.split_row(&hdr, &mut sdr, &mut gain, 3, &mut stats);

        assert!(
            gain[0] > 0.1 && gain[0] < 0.5,
            "50 nits gain should be ~+0.25 stops, got {}",
            gain[0]
        );
        assert!(
            gain[1] > 1.0 && gain[1] < 1.3,
            "203 nits gain should be ~+1.15 stops, got {}",
            gain[1]
        );
        assert!(
            (gain[2] - 3.30).abs() < 0.05,
            "1000 nits gain should be ~+3.30 stops, got {}",
            gain[2]
        );
    }

    /// zentone#34: `pre_desaturate` must actually prevent SDR clipping on
    /// saturated highlights (not cancel via immediate `C^-1` before clamping)
    /// and still round-trip chromatic pixels through `apply_row`.
    #[test]
    fn pre_desaturation_prevents_clipping_and_round_trips_chromatic() {
        let hdr = vec![0.05_f32, 0.25, 0.05]; // saturated mid-bright green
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

        assert_eq!(stats_a.clipped_sdr_pixels, 1, "without desat should clip");
        assert_eq!(
            stats_b.clipped_sdr_pixels, 0,
            "with desat should avoid clip"
        );

        let mut rec = [0.0; 3];
        with_desat.apply_row(&sdr_b, &gain_b, &mut rec, 3);
        for c in 0..3 {
            assert!(
                (rec[c] - hdr[c]).abs() < 1e-4,
                "chromatic pre_desaturate round-trip drift ch {c}: {} vs {}",
                rec[c],
                hdr[c]
            );
        }
    }

    /// zentone#34: `apply_row_weighted` interpolates monotonically with
    /// display headroom weight `w ∈ [0, 1]`.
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

        // At w=0, 100-nit SDR white = 0.1 in 1000-nit coordinates.
        assert!((at_0[0] - 0.1).abs() < 1e-4, "w=0 got {}", at_0[0]);
        assert!(at_half[0] > at_0[0] && at_half[0] < at_1[0]);
        assert!((at_1[0] - 1.0).abs() < 1e-4, "w=1 got {}", at_1[0]);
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

#[cfg(all(test, feature = "zenpixels"))]
mod hlg_buffer_tests {
    use super::normalized_linear_to_hlg_buffer;
    use super::normalized_linear_to_hlg_row;
    use alloc::vec::Vec;
    use zenpixels::{PixelBuf, PixelFormat, SampleLayout};

    /// The `PixelBuf` encoder is byte-identical to the row kernel + the
    /// documented quantize (clamp, round-to-nearest, drop alpha → RGB16).
    #[test]
    fn buffer_encoder_matches_row_kernel() {
        let (w, h) = (2u32, 1u32);
        let px = [0.25f32, 0.25, 0.25, 1.0, 4.0, 4.0, 4.0, 1.0];
        let src = PixelBuf::from_samples(px.to_vec(), w, h, PixelFormat::RGBAF32_LINEAR).unwrap();

        let out = normalized_linear_to_hlg_buffer(src.as_view(), 1000.0, 203.0).unwrap();
        assert_eq!(out.format().layout(), SampleLayout::RGB16);
        assert_eq!(out.format(), &PixelFormat::RGB16_BT2100_HLG_SCENE);
        assert_eq!((out.width(), out.height()), (w, h));

        let mut f = px.to_vec();
        normalized_linear_to_hlg_row(&mut f, 4, 1000.0, 203.0);
        let mut want = Vec::new();
        for p in f.chunks_exact(4) {
            for &c in &p[..3] {
                want.extend_from_slice(&((c.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16).to_ne_bytes());
            }
        }
        let got: Vec<u8> = out.rows().flat_map(|r| r.iter().copied()).collect();
        assert_eq!(got.as_slice(), want.as_slice());
    }

    /// Non-`{RGB,RGBA}F32`-Linear input and unknown primaries are rejected;
    /// BT.709 input is converted to BT.2020 before BT.2100 HLG encoding.
    #[test]
    fn buffer_encoder_rejects_non_linear_f32() {
        let buf = PixelBuf::from_bytes(alloc::vec![0u8; 4], 2, 2, PixelFormat::GRAY8_SRGB).unwrap();
        assert!(normalized_linear_to_hlg_buffer(buf.as_view(), 1000.0, 203.0).is_none());

        let unknown_fmt = PixelFormat::RGBF32_LINEAR
            .with_primaries(zenpixels::Primaries::Unknown)
            .unwrap();
        let unknown = PixelBuf::from_samples(alloc::vec![0.5f32; 3], 1, 1, unknown_fmt).unwrap();
        assert!(normalized_linear_to_hlg_buffer(unknown.as_view(), 1000.0, 203.0).is_none());

        // Saturated BT.709 red must differ from raw BT.2020 red after gamut conversion.
        let red_709 = PixelBuf::from_samples(
            alloc::vec![1.0f32, 0.0, 0.0],
            1,
            1,
            PixelFormat::RGBF32_LINEAR,
        )
        .unwrap();
        let bt2020_fmt = PixelFormat::RGBF32_LINEAR
            .with_primaries(zenpixels::Primaries::Bt2020)
            .unwrap();
        let red_2020 =
            PixelBuf::from_samples(alloc::vec![1.0f32, 0.0, 0.0], 1, 1, bt2020_fmt).unwrap();
        let out_709 = normalized_linear_to_hlg_buffer(red_709.as_view(), 1000.0, 1000.0).unwrap();
        let out_2020 = normalized_linear_to_hlg_buffer(red_2020.as_view(), 1000.0, 1000.0).unwrap();
        let b709: Vec<u8> = out_709.rows().flat_map(|r| r.iter().copied()).collect();
        let b2020: Vec<u8> = out_2020.rows().flat_map(|r| r.iter().copied()).collect();
        assert_ne!(b709, b2020, "BT.709 red must convert to BT.2020 primaries");
    }
}
