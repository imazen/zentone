//! Luma gain-map splitter — round-trippable linear-light HDR ↔ (SDR, `log2` gain).
//!
//! Splits a linear-light HDR frame into an SDR base frame plus a per-pixel
//! `log2` gain map, using the standard ISO 21496-1 / Adobe Gain Map / Apple
//! Ultra HDR decode equation:
//!
//! ```text
//! HDR_i = (SDR_i + base_offset) · 2^(weight · g) − alternate_offset
//! ```
//!
//! Transfer-function decoding (PQ, HLG, sRGB) and primary conversion live in
//! [`zenpixels_convert`] and [`linear_srgb`]. This module focuses on
//! splitting linear-light HDR strips/rows around any monotonic [`LumaToneMap`]
//! curve so the output decodes identically under any ISO 21496-1 decoder.
//!
//! ## Input coordinates
//!
//! - **Transfer**: linear light (decode PQ/HLG/sRGB beforehand via
//!   `zenpixels-convert` or `linear-srgb`).
//! - **Signal range**: full range, non-negative.
//! - **Primaries**: read automatically from [`PixelView`] in
//!   [`LumaGainMapSplitter::split_view`], or declared via
//!   [`SplitConfig::with_primaries`] (default [`Primaries::Bt2020`]) for raw
//!   strip/row calls.
//!
//! # Real-world workflow (`zenpixels` views)
//!
//! ```
//! # fn main() -> Result<(), Box<dyn core::error::Error>> {
//! use zenpixels::{
//!     PixelBuf, PixelFormat, PlaneFormat, PlaneRole, PlaneViewMut, Primaries, SampleType,
//! };
//! use zentone::gainmap::{LumaGainMapSplitter, SplitConfig, SplitStats};
//! use zentone::{Bt2408, Nits};
//!
//! let fmt = PixelFormat::RGBF32_LINEAR.with_primaries(Primaries::Bt2020)?;
//! let mut hdr = PixelBuf::new_raw_zeroed(4, 2, fmt.clone())?;
//! for y in 0..2 {
//!     hdr.as_view_mut().row_as_mut::<[f32; 3]>(y)?.fill([0.5, 0.5, 0.5]);
//! }
//! let mut sdr = PixelBuf::new_raw_zeroed(4, 2, fmt.clone())?;
//! let mut gain_samples = [0.0_f32; 8];
//! let gain_fmt = PlaneFormat::new(PlaneRole::Y, SampleType::F32);
//! let mut gain_plane = PlaneViewMut::from_samples(&mut gain_samples, 4, 2, gain_fmt)?;
//!
//! let splitter = LumaGainMapSplitter::new(
//!     Bt2408::new(
//!         Nits::new_positive_or_panic(1000.0),
//!         Nits::new_positive_or_panic(203.0),
//!     ),
//!     SplitConfig::new().with_primaries(Primaries::Bt2020),
//! );
//!
//! // Split HDR → (SDR base, log2 gain map) + frame gain bounds for ISO 21496-1 metadata:
//! let mut stats = SplitStats::default();
//! splitter.split_view(&hdr.as_view(), &mut sdr.as_view_mut(), &mut gain_plane, &mut stats)?;
//! assert!(stats.observed_max_log2() >= stats.observed_min_log2());
//!
//! // Reconstruct at 50% HDR display headroom (weight = 0.5) or full HDR (weight = 1.0):
//! let mut reconstructed = PixelBuf::new_raw_zeroed(4, 2, fmt)?;
//! splitter.apply_view_weighted(
//!     &sdr.as_view(),
//!     &gain_plane.as_view(),
//!     &mut reconstructed.as_view_mut(),
//!     1.0,
//! )?;
//! # Ok(())
//! # }
//! ```

use alloc::vec::Vec;
use whereat::{At, ResultAtExt};
use zenpixels::{
    AlphaMode, BitPacking, ChannelOrder, PixelBuf, PixelFormat, PixelView, PixelViewMut,
    PlaneFormat, PlaneView, PlaneViewMut, Primaries, SampleType, Transfer,
};
use zenpixels_convert::ConvertError;

use crate::math::{exp2f, log2f};
use crate::{Bt2408, Bt2446B, Bt2446C, FilmicSpline, Mobius, ToneMap, ToneMapCurve};

/// A scalar luma tone curve: `Y_HDR` (linear, ≥ 0) → `Y_SDR` (linear).
///
/// # Contract
///
/// - **Input**: linear-light luminance, normalized so `1.0` matches the curve's
///   configured HDR peak (`source_peak` for ITU curves; SDR white for
///   scene-referred curves). Always non-negative.
/// - **Output**: linear-light SDR luminance (clamped to `[0, 1]` by the
///   splitter before computing gain).
/// - **Strictly monotonic** on the operating range.
///
/// To wrap an ad-hoc closure, use [`LumaFn`].
pub trait LumaToneMap {
    /// Map a single linear-light luminance sample.
    fn map_luma(&self, y_hdr: f32) -> f32;

    /// Linear HDR-to-SDR peak headroom (`source_peak / target_peak`) for curves
    /// whose input `1.0` equals `source_peak` rather than SDR diffuse white.
    ///
    /// ISO 21496-1 anchors both the base (SDR) and alternate (HDR) images on a
    /// **shared SDR white** (`1.0` = SDR diffuse white), so HDR highlights
    /// carry positive `log2` gains in `[0, log2(source_peak / target_peak)]`.
    /// Peak-normalized ITU curves ([`Bt2408`], [`Bt2446B`], [`Bt2446C`])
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

impl LumaToneMap for Bt2408 {
    #[inline]
    fn map_luma(&self, y: f32) -> f32 {
        let nits = y.max(0.0) * self.source_peak().nits();
        (self.map_nits(nits) / self.target_peak().nits()).clamp(0.0, 1.0)
    }

    #[inline]
    fn hdr_headroom_linear(&self) -> f32 {
        (self.source_peak().nits() / self.target_peak().nits()).max(1.0)
    }
}

impl LumaToneMap for Bt2446C {
    #[inline]
    fn map_luma(&self, y: f32) -> f32 {
        self.map_rgb([y, y, y])[0]
    }

    #[inline]
    fn hdr_headroom_linear(&self) -> f32 {
        (self.source_peak().nits() / self.target_peak().nits()).max(1.0)
    }
}

impl LumaToneMap for Bt2446B {
    #[inline]
    fn map_luma(&self, y: f32) -> f32 {
        self.map_rgb([y, y, y])[0]
    }

    #[inline]
    fn hdr_headroom_linear(&self) -> f32 {
        (self.source_peak().nits() / self.target_peak().nits()).max(1.0)
    }
}

#[cfg(feature = "bt2446a")]
impl LumaToneMap for crate::Bt2446A {
    #[inline]
    fn map_luma(&self, y: f32) -> f32 {
        self.map_rgb_bt2020_peak_normalized([y, y, y])[0]
    }

    #[inline]
    fn hdr_headroom_linear(&self) -> f32 {
        (self.source_peak().nits() / self.target_peak().nits()).max(1.0)
    }
}

impl LumaToneMap for FilmicSpline {
    #[inline]
    fn map_luma(&self, y: f32) -> f32 {
        self.map_rgb([y, y, y])[0]
    }
}

impl LumaToneMap for Mobius {
    #[inline]
    fn map_luma(&self, y: f32) -> f32 {
        self.map_channel(y)
    }
}

impl LumaToneMap for ToneMapCurve {
    #[inline]
    fn map_luma(&self, y: f32) -> f32 {
        self.map_rgb([y, y, y])[0]
    }
}

// ----- Splitter -------------------------------------------------------------

/// Validated configuration for [`LumaGainMapSplitter`].
///
/// Every split emitted by [`LumaGainMapSplitter`] conforms directly to the
/// ISO 21496-1 decode equation with no private crosstalk transforms.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct SplitConfig {
    primaries: Primaries,
    luma_weights: [f32; 3],
    base_offset: f32,
    alternate_offset: f32,
    min_log2: f32,
    max_log2: f32,
}

impl Default for SplitConfig {
    #[inline]
    fn default() -> Self {
        let primaries = Primaries::Bt2020;
        Self {
            primaries,
            luma_weights: primaries.luma_weights(),
            base_offset: 1.0 / 64.0,
            alternate_offset: 1.0 / 64.0,
            min_log2: -4.0,
            max_log2: 6.0,
        }
    }
}

impl SplitConfig {
    /// Create a default configuration ([`Primaries::Bt2020`], offsets `1/64`,
    /// `log2` gain range `[-4.0, 6.0]`).
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the working RGB [`Primaries`] (determines RGB → Y luminance weights).
    ///
    /// If `primaries` has unknown luminance weights, falls back to BT.709.
    #[inline]
    #[must_use]
    pub fn with_primaries(mut self, primaries: Primaries) -> Self {
        self.primaries = primaries;
        self.luma_weights = primaries.luma_weights();
        self
    }

    /// Set the ISO 21496-1 `base_offset` (SDR) and `alternate_offset` (HDR).
    ///
    /// Non-finite or negative values are clamped to `0.0`.
    #[inline]
    #[must_use]
    pub fn with_offsets(mut self, base_offset: f32, alternate_offset: f32) -> Self {
        self.base_offset = if base_offset.is_finite() {
            base_offset.max(0.0)
        } else {
            0.0
        };
        self.alternate_offset = if alternate_offset.is_finite() {
            alternate_offset.max(0.0)
        } else {
            0.0
        };
        self
    }

    /// Set the `[min_log2, max_log2]` clamp range on the emitted `log2` gain.
    ///
    /// If `min_log2 > max_log2`, the pair is swapped so clamping never panics.
    /// Non-finite bounds fall back to the defaults `(-4.0, 6.0)`.
    #[inline]
    #[must_use]
    pub fn with_gain_bounds(mut self, min_log2: f32, max_log2: f32) -> Self {
        let lo = if min_log2.is_finite() { min_log2 } else { -4.0 };
        let hi = if max_log2.is_finite() { max_log2 } else { 6.0 };
        if lo <= hi {
            self.min_log2 = lo;
            self.max_log2 = hi;
        } else {
            self.min_log2 = hi;
            self.max_log2 = lo;
        }
        self
    }

    /// Configured working [`Primaries`].
    #[inline]
    #[must_use]
    pub const fn primaries(&self) -> Primaries {
        self.primaries
    }

    /// RGB → Y luminance weights derived from [`primaries()`](Self::primaries).
    #[inline]
    #[must_use]
    pub const fn luma_weights(&self) -> [f32; 3] {
        self.luma_weights
    }

    /// Base (SDR) offset (`GainMapChannel.base_offset`).
    #[inline]
    #[must_use]
    pub const fn base_offset(&self) -> f32 {
        self.base_offset
    }

    /// Alternate (HDR) offset (`GainMapChannel.alternate_offset`).
    #[inline]
    #[must_use]
    pub const fn alternate_offset(&self) -> f32 {
        self.alternate_offset
    }

    /// Lower bound on emitted `log2` gain.
    #[inline]
    #[must_use]
    pub const fn min_log2(&self) -> f32 {
        self.min_log2
    }

    /// Upper bound on emitted `log2` gain.
    #[inline]
    #[must_use]
    pub const fn max_log2(&self) -> f32 {
        self.max_log2
    }
}

/// Per-frame / per-row gain statistics accumulated across calls to
/// [`LumaGainMapSplitter::split_strip`] or [`LumaGainMapSplitter::split_row`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct SplitStats {
    observed_min_log2: f32,
    observed_max_log2: f32,
    clipped_sdr_pixels: u32,
}

impl Default for SplitStats {
    #[inline]
    fn default() -> Self {
        Self {
            observed_min_log2: f32::INFINITY,
            observed_max_log2: f32::NEG_INFINITY,
            clipped_sdr_pixels: 0,
        }
    }
}

impl SplitStats {
    /// Smallest pre-clamp `log2` gain observed (`f32::INFINITY` before any pixels).
    #[inline]
    #[must_use]
    pub const fn observed_min_log2(&self) -> f32 {
        self.observed_min_log2
    }

    /// Largest pre-clamp `log2` gain observed (`f32::NEG_INFINITY` before any pixels).
    #[inline]
    #[must_use]
    pub const fn observed_max_log2(&self) -> f32 {
        self.observed_max_log2
    }

    /// Number of pixels where any SDR channel had to be clamped to `[0, 1]`.
    #[inline]
    #[must_use]
    pub const fn clipped_sdr_pixels(&self) -> u32 {
        self.clipped_sdr_pixels
    }
}

/// Splits linear-light HDR strips/rows into `(SDR, log2 gain)` pairs around a
/// [`LumaToneMap`].
///
/// Stateless after construction. Safe to share across threads (`Sync`) when the
/// inner curve is `Sync`.
pub struct LumaGainMapSplitter<T: LumaToneMap> {
    curve: T,
    cfg: SplitConfig,
}

impl<T: LumaToneMap> LumaGainMapSplitter<T> {
    /// Construct from a curve and validated [`SplitConfig`].
    #[must_use]
    pub fn new(curve: T, cfg: SplitConfig) -> Self {
        Self { curve, cfg }
    }

    /// Borrow the configuration.
    #[inline]
    #[must_use]
    pub fn config(&self) -> &SplitConfig {
        &self.cfg
    }

    /// Borrow the curve.
    #[inline]
    #[must_use]
    pub fn curve(&self) -> &T {
        &self.curve
    }

    /// Encode a typed RGB strip of linear-light HDR pixels into linear SDR +
    /// per-pixel `log2` gain.
    ///
    /// # Panics
    ///
    /// Panics if `hdr.len() != sdr_out.len()` or `hdr.len() != gain_out.len()`.
    pub fn split_strip(
        &self,
        hdr: &[[f32; 3]],
        sdr_out: &mut [[f32; 3]],
        gain_out: &mut [f32],
        stats: &mut SplitStats,
    ) {
        assert_eq!(hdr.len(), sdr_out.len(), "hdr and sdr_out length mismatch");
        assert_eq!(
            hdr.len(),
            gain_out.len(),
            "hdr and gain_out length mismatch"
        );
        self.split_cn::<3>(
            hdr.as_flattened(),
            sdr_out.as_flattened_mut(),
            gain_out,
            stats,
        );
    }

    /// Decode a typed RGB strip of linear SDR + `log2` gain → linear HDR at
    /// display headroom `weight` in `[-1.0, 1.0]` (`1.0` = full HDR).
    ///
    /// # Panics
    ///
    /// Panics if `sdr.len() != hdr_out.len()` or `sdr.len() != gain.len()`.
    pub fn apply_strip_weighted(
        &self,
        sdr: &[[f32; 3]],
        gain: &[f32],
        hdr_out: &mut [[f32; 3]],
        weight: f32,
    ) {
        assert_eq!(sdr.len(), hdr_out.len(), "sdr and hdr_out length mismatch");
        assert_eq!(sdr.len(), gain.len(), "sdr and gain length mismatch");
        self.apply_cn::<3>(sdr.as_flattened(), gain, hdr_out.as_flattened_mut(), weight);
    }

    /// Encode one linear-light HDR row into linear SDR + per-pixel `log2` gain.
    ///
    /// # Panics
    ///
    /// Panics if `channels` is not 3 or 4, if `hdr.len()` is not a multiple of
    /// `channels`, or if slice lengths mismatch.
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

    /// Encode a strided linear-light `f32` HDR [`PixelView`] into a linear SDR
    /// [`PixelViewMut`] plus a single-channel `f32` `log2` gain [`PlaneViewMut`].
    ///
    /// Validates matching dimensions, linear-light `f32` `Rgb`/`Rgba` layout
    /// (non-premultiplied alpha), matching primaries between `hdr` and
    /// `sdr_out`, and a single-component `f32` gain plane. Luminance weights
    /// are derived automatically from `hdr.format()`'s primaries (falling back
    /// to [`SplitConfig::luma_weights`] if primaries are `Unknown`).
    ///
    /// Operates row-by-row zero-copy across arbitrary row strides and cropped
    /// sub-views.
    ///
    /// # Errors
    ///
    /// Returns [`ConvertError::DimensionMismatch`] if view dimensions disagree,
    /// [`ConvertError::UnsupportedRoute`] if formats/transfers/primaries/alpha
    /// modes are unsupported or mismatched, or [`ConvertError::Buffer`] if row
    /// alignment fails.
    pub fn split_view(
        &self,
        hdr: &PixelView<'_>,
        sdr_out: &mut PixelViewMut<'_>,
        gain_out: &mut PlaneViewMut<'_>,
        stats: &mut SplitStats,
    ) -> Result<(), At<ConvertError>> {
        if hdr.width() != sdr_out.width()
            || hdr.height() != sdr_out.height()
            || hdr.width() != gain_out.width()
            || hdr.height() != gain_out.height()
        {
            return Err(whereat::at!(ConvertError::DimensionMismatch));
        }
        let (order, primaries) = validate_linear_rgb_pair(hdr.format(), sdr_out.format())?;
        validate_f32_gain_plane(gain_out.format())?;

        let luma = primaries
            .and_then(Primaries::try_luma_weights)
            .unwrap_or(self.cfg.luma_weights);
        let height = hdr.height();
        match order {
            ChannelOrder::Rgb => {
                for y in 0..height {
                    let h_row = hdr.row_samples::<f32>(y).map_err_at(ConvertError::from)?;
                    let s_row = sdr_out
                        .row_samples_mut::<f32>(y)
                        .map_err_at(ConvertError::from)?;
                    let g_row = gain_out
                        .row_as_mut::<f32>(y)
                        .map_err_at(ConvertError::from)?;
                    self.split_cn_with_luma::<3>(h_row, s_row, g_row, luma, stats);
                }
            }
            ChannelOrder::Rgba => {
                for y in 0..height {
                    let h_row = hdr.row_samples::<f32>(y).map_err_at(ConvertError::from)?;
                    let s_row = sdr_out
                        .row_samples_mut::<f32>(y)
                        .map_err_at(ConvertError::from)?;
                    let g_row = gain_out
                        .row_as_mut::<f32>(y)
                        .map_err_at(ConvertError::from)?;
                    self.split_cn_with_luma::<4>(h_row, s_row, g_row, luma, stats);
                }
            }
            _ => return Err(whereat::at!(ConvertError::UnsupportedRoute)),
        }
        Ok(())
    }

    /// Decode a strided linear-light `f32` SDR [`PixelView`] + `log2` gain
    /// [`PlaneView`] into linear HDR [`PixelViewMut`] at full gain (`weight = 1.0`).
    ///
    /// # Errors
    ///
    /// See [`apply_view_weighted`](Self::apply_view_weighted).
    pub fn apply_view(
        &self,
        sdr: &PixelView<'_>,
        gain: &PlaneView<'_>,
        hdr_out: &mut PixelViewMut<'_>,
    ) -> Result<(), At<ConvertError>> {
        self.apply_view_weighted(sdr, gain, hdr_out, 1.0)
    }

    /// Decode a strided linear-light `f32` SDR [`PixelView`] + `log2` gain
    /// [`PlaneView`] into linear HDR [`PixelViewMut`] with an ISO 21496-1
    /// display headroom `weight` in `[-1.0, 1.0]`.
    ///
    /// # Errors
    ///
    /// Returns [`ConvertError::DimensionMismatch`] if view dimensions disagree,
    /// [`ConvertError::UnsupportedRoute`] if formats/transfers/primaries/alpha
    /// modes are unsupported or mismatched, or [`ConvertError::Buffer`] if row
    /// alignment fails.
    pub fn apply_view_weighted(
        &self,
        sdr: &PixelView<'_>,
        gain: &PlaneView<'_>,
        hdr_out: &mut PixelViewMut<'_>,
        weight: f32,
    ) -> Result<(), At<ConvertError>> {
        if sdr.width() != hdr_out.width()
            || sdr.height() != hdr_out.height()
            || sdr.width() != gain.width()
            || sdr.height() != gain.height()
        {
            return Err(whereat::at!(ConvertError::DimensionMismatch));
        }
        let (order, _primaries) = validate_linear_rgb_pair(sdr.format(), hdr_out.format())?;
        validate_f32_gain_plane(gain.format())?;

        let height = sdr.height();
        match order {
            ChannelOrder::Rgb => {
                for y in 0..height {
                    let s_row = sdr.row_samples::<f32>(y).map_err_at(ConvertError::from)?;
                    let g_row = gain.row_as::<f32>(y).map_err_at(ConvertError::from)?;
                    let h_row = hdr_out
                        .row_samples_mut::<f32>(y)
                        .map_err_at(ConvertError::from)?;
                    self.apply_cn::<3>(s_row, g_row, h_row, weight);
                }
            }
            ChannelOrder::Rgba => {
                for y in 0..height {
                    let s_row = sdr.row_samples::<f32>(y).map_err_at(ConvertError::from)?;
                    let g_row = gain.row_as::<f32>(y).map_err_at(ConvertError::from)?;
                    let h_row = hdr_out
                        .row_samples_mut::<f32>(y)
                        .map_err_at(ConvertError::from)?;
                    self.apply_cn::<4>(s_row, g_row, h_row, weight);
                }
            }
            _ => return Err(whereat::at!(ConvertError::UnsupportedRoute)),
        }
        Ok(())
    }

    /// Split a strided linear-light `f32` HDR [`PixelView`] into an 8-bit sRGB
    /// SDR [`PixelBuf`] plus a single-channel 8-bit quantized `log2` gain map.
    ///
    /// Convenience method delegating to [`split_view_to_sdr_and_u8_gainmap`].
    ///
    /// # Errors
    ///
    /// See [`split_view_to_sdr_and_u8_gainmap`].
    pub fn split_view_to_sdr_and_u8_gainmap(
        &self,
        hdr: &PixelView<'_>,
    ) -> Result<U8GainMapSplit, At<ConvertError>> {
        split_view_to_sdr_and_u8_gainmap(self, hdr)
    }

    #[inline]
    fn split_cn<const CN: usize>(
        &self,
        hdr: &[f32],
        sdr: &mut [f32],
        gain: &mut [f32],
        st: &mut SplitStats,
    ) {
        self.split_cn_with_luma::<CN>(hdr, sdr, gain, self.cfg.luma_weights, st);
    }

    #[inline]
    fn split_cn_with_luma<const CN: usize>(
        &self,
        hdr: &[f32],
        sdr: &mut [f32],
        gain: &mut [f32],
        luma_weights: [f32; 3],
        st: &mut SplitStats,
    ) {
        debug_assert!(CN == 3 || CN == 4);
        assert!(
            hdr.len().is_multiple_of(CN),
            "hdr length {} is not a multiple of {CN}",
            hdr.len()
        );
        assert_eq!(hdr.len(), sdr.len());
        assert_eq!(hdr.len() / CN, gain.len());

        let [wr, wg, wb] = luma_weights;
        let (b, a) = (self.cfg.base_offset, self.cfg.alternate_offset);
        let (lo, hi) = (self.cfg.min_log2, self.cfg.max_log2);
        let boost = self.curve.hdr_headroom_linear().max(1e-6);

        for ((h, s), gp) in hdr
            .chunks_exact(CN)
            .zip(sdr.chunks_exact_mut(CN))
            .zip(gain.iter_mut())
        {
            let r = h[0].max(0.0);
            let gc = h[1].max(0.0);
            let bl = h[2].max(0.0);

            let y_curve = wr * r + wg * gc + wb * bl;
            let y_sdr = self.curve.map_luma(y_curve).clamp(0.0, 1.0);

            let r_iso = r * boost;
            let g_iso = gc * boost;
            let b_iso = bl * boost;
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

            let s0 = (r_iso + a) / m - b;
            let s1 = (g_iso + a) / m - b;
            let s2 = (b_iso + a) / m - b;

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
        assert!(
            sdr.len().is_multiple_of(CN),
            "sdr length {} is not a multiple of {CN}",
            sdr.len()
        );
        assert_eq!(sdr.len(), hdr.len());
        assert_eq!(sdr.len() / CN, gain.len());

        let (b, a) = (self.cfg.base_offset, self.cfg.alternate_offset);
        let w = if weight.is_finite() {
            weight.clamp(-1.0, 1.0)
        } else {
            1.0
        };
        let inv_boost = 1.0 / self.curve.hdr_headroom_linear().max(1e-6);

        for ((s, &g), h) in sdr
            .chunks_exact(CN)
            .zip(gain.iter())
            .zip(hdr.chunks_exact_mut(CN))
        {
            let m = exp2f(g * w);
            let r_iso = (s[0] + b) * m - a;
            let g_iso = (s[1] + b) * m - a;
            let b_iso = (s[2] + b) * m - a;
            h[0] = (r_iso * inv_boost).max(0.0);
            h[1] = (g_iso * inv_boost).max(0.0);
            h[2] = (b_iso * inv_boost).max(0.0);
            if CN == 4 {
                h[3] = s[3];
            }
        }
    }
}

/// Result of [`split_view_to_sdr_and_u8_gainmap`]: an 8-bit sRGB SDR base
/// image, a single-channel 8-bit quantized `log2` gain map, and the gain
/// bounds needed to emit ISO 21496-1 / Ultra HDR metadata.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct U8GainMapSplit {
    sdr: PixelBuf,
    gain_u8: Vec<u8>,
    width: u32,
    height: u32,
    min_log2: f32,
    max_log2: f32,
    stats: SplitStats,
}

impl U8GainMapSplit {
    /// Borrow the 8-bit sRGB SDR base buffer (`RGB8_SRGB` or `RGBA8_SRGB`).
    #[inline]
    #[must_use]
    pub fn sdr(&self) -> &PixelBuf {
        &self.sdr
    }

    /// Borrow the tightly packed single-channel 8-bit quantized `log2` gain
    /// map (`width * height` bytes, row-major).
    #[inline]
    #[must_use]
    pub fn gain_u8(&self) -> &[u8] {
        &self.gain_u8
    }

    /// Consume the split result, returning `(sdr, gain_u8)` with zero copies.
    #[inline]
    #[must_use]
    pub fn into_parts(self) -> (PixelBuf, Vec<u8>) {
        (self.sdr, self.gain_u8)
    }

    /// Image width in pixels.
    #[inline]
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Image height in pixels.
    #[inline]
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Lower `log2` gain bound corresponding to quantized code `0`.
    #[inline]
    #[must_use]
    pub const fn min_log2(&self) -> f32 {
        self.min_log2
    }

    /// Upper `log2` gain bound corresponding to quantized code `255`.
    #[inline]
    #[must_use]
    pub const fn max_log2(&self) -> f32 {
        self.max_log2
    }

    /// Raw pre-quantization frame statistics from the splitter.
    #[inline]
    #[must_use]
    pub const fn stats(&self) -> SplitStats {
        self.stats
    }
}

/// Split a strided linear-light `f32` HDR [`PixelView`] into an 8-bit sRGB SDR
/// [`PixelBuf`] plus a single-channel 8-bit quantized `log2` gain map.
///
/// Validates that `hdr` is linear-light `f32` `Rgb` or `Rgba`
/// (non-premultiplied), derives luminance weights from `hdr`'s primaries
/// (falling back to [`SplitConfig::luma_weights`] when primaries are unknown),
/// encodes SDR rows directly into `RGB8_SRGB` or `RGBA8_SRGB` (preserving
/// primaries and straight/opaque alpha), and linearly quantizes per-pixel
/// `log2` gains into `[0, 255]` over `[min_log2, max_log2]`.
///
/// # Errors
///
/// Returns [`ConvertError::UnsupportedRoute`] if `hdr` is not linear-light
/// `f32` `Rgb`/`Rgba` (non-premultiplied), [`ConvertError::AllocationFailed`]
/// if output allocation fails, or [`ConvertError::Buffer`] if row alignment
/// fails.
pub fn split_view_to_sdr_and_u8_gainmap<T: LumaToneMap>(
    splitter: &LumaGainMapSplitter<T>,
    hdr: &PixelView<'_>,
) -> Result<U8GainMapSplit, At<ConvertError>> {
    let (order, primaries, alpha) = validate_linear_rgb_view(hdr.format())?;
    let width = hdr.width();
    let height = hdr.height();
    let w_usize = width as usize;
    let h_usize = height as usize;
    let pixel_count = w_usize
        .checked_mul(h_usize)
        .ok_or_else(|| whereat::at!(ConvertError::AllocationFailed))?;

    let mut sdr_fmt = match order {
        ChannelOrder::Rgb => PixelFormat::RGB8_SRGB,
        ChannelOrder::Rgba => PixelFormat::RGBA8_SRGB
            .with_alpha(alpha)
            .map_err_at(ConvertError::from)?,
        _ => return Err(whereat::at!(ConvertError::UnsupportedRoute)),
    };
    if let Some(p) = primaries {
        sdr_fmt = sdr_fmt.with_primaries(p).map_err_at(ConvertError::from)?;
    }

    let mut sdr_buf =
        PixelBuf::new_raw_zeroed(width, height, sdr_fmt).map_err_at(ConvertError::from)?;
    let cn: usize = match order {
        ChannelOrder::Rgb => 3,
        ChannelOrder::Rgba => 4,
        _ => unreachable!(),
    };
    let row_floats = w_usize
        .checked_mul(cn)
        .ok_or_else(|| whereat::at!(ConvertError::AllocationFailed))?;

    let mut sdr_row_f32 = Vec::new();
    sdr_row_f32
        .try_reserve_exact(row_floats)
        .map_err(|_| whereat::at!(ConvertError::AllocationFailed))?;
    sdr_row_f32.resize(row_floats, 0.0_f32);

    let mut gain_f32 = Vec::new();
    gain_f32
        .try_reserve_exact(pixel_count)
        .map_err(|_| whereat::at!(ConvertError::AllocationFailed))?;
    gain_f32.resize(pixel_count, 0.0_f32);

    let mut gain_u8 = Vec::new();
    gain_u8
        .try_reserve_exact(pixel_count)
        .map_err(|_| whereat::at!(ConvertError::AllocationFailed))?;

    let luma = primaries
        .and_then(Primaries::try_luma_weights)
        .unwrap_or(splitter.cfg.luma_weights);
    let mut stats = SplitStats::default();

    {
        let mut sdr_view = sdr_buf.as_view_mut();
        for y in 0..height {
            let h_row = hdr.row_samples::<f32>(y).map_err_at(ConvertError::from)?;
            let g_start = (y as usize) * w_usize;
            let g_row = &mut gain_f32[g_start..g_start + w_usize];
            match order {
                ChannelOrder::Rgb => {
                    splitter.split_cn_with_luma::<3>(
                        h_row,
                        &mut sdr_row_f32,
                        g_row,
                        luma,
                        &mut stats,
                    );
                    let dst = sdr_view
                        .row_as_mut::<[u8; 3]>(y)
                        .map_err_at(ConvertError::from)?;
                    let (src_px, _) = sdr_row_f32.as_chunks::<3>();
                    for (out_px, &[r, g, b]) in dst.iter_mut().zip(src_px.iter()) {
                        out_px[0] = linear_srgb::default::linear_to_srgb_u8(r);
                        out_px[1] = linear_srgb::default::linear_to_srgb_u8(g);
                        out_px[2] = linear_srgb::default::linear_to_srgb_u8(b);
                    }
                }
                ChannelOrder::Rgba => {
                    splitter.split_cn_with_luma::<4>(
                        h_row,
                        &mut sdr_row_f32,
                        g_row,
                        luma,
                        &mut stats,
                    );
                    let dst = sdr_view
                        .row_as_mut::<[u8; 4]>(y)
                        .map_err_at(ConvertError::from)?;
                    let (src_px, _) = sdr_row_f32.as_chunks::<4>();
                    for (out_px, &[r, g, b, a]) in dst.iter_mut().zip(src_px.iter()) {
                        out_px[0] = linear_srgb::default::linear_to_srgb_u8(r);
                        out_px[1] = linear_srgb::default::linear_to_srgb_u8(g);
                        out_px[2] = linear_srgb::default::linear_to_srgb_u8(b);
                        out_px[3] = (a.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    }
                }
                _ => unreachable!(),
            }
        }
    }

    let (min_log2, max_log2) =
        if stats.observed_min_log2.is_finite() && stats.observed_max_log2.is_finite() {
            let lo = splitter.cfg.min_log2;
            let hi = splitter.cfg.max_log2;
            let min_g = stats.observed_min_log2.clamp(lo, hi);
            let max_g = stats.observed_max_log2.clamp(lo, hi).max(min_g);
            (min_g, max_g)
        } else {
            (0.0, 0.0)
        };

    let span = max_log2 - min_log2;
    if span > 1e-6 {
        let inv_span = 1.0 / span;
        for &g in &gain_f32 {
            let norm = ((g - min_log2) * inv_span).clamp(0.0, 1.0);
            gain_u8.push((norm * 255.0 + 0.5) as u8);
        }
    } else {
        gain_u8.resize(pixel_count, 0u8);
    }

    Ok(U8GainMapSplit {
        sdr: sdr_buf,
        gain_u8,
        width,
        height,
        min_log2,
        max_log2,
        stats,
    })
}

fn validate_linear_rgb_view(
    fmt: &PixelFormat,
) -> Result<(ChannelOrder, Option<Primaries>, AlphaMode), At<ConvertError>> {
    let layout = fmt.layout();
    let color = fmt.color();
    if !color.is_rgb()
        || color.transfer() != Some(Transfer::Linear)
        || color.alpha() == AlphaMode::Premultiplied
        || layout.sample() != SampleType::F32
        || layout.packing() != BitPacking::Full
    {
        return Err(whereat::at!(ConvertError::UnsupportedRoute));
    }
    let order = layout.order();
    if !matches!(order, ChannelOrder::Rgb | ChannelOrder::Rgba) {
        return Err(whereat::at!(ConvertError::UnsupportedRoute));
    }
    Ok((order, color.primaries(), color.alpha()))
}

fn validate_linear_rgb_pair(
    a: &PixelFormat,
    b: &PixelFormat,
) -> Result<(ChannelOrder, Option<Primaries>), At<ConvertError>> {
    let la = a.layout();
    let lb = b.layout();
    let ca = a.color();
    let cb = b.color();
    if !ca.is_rgb()
        || !cb.is_rgb()
        || ca.transfer() != Some(Transfer::Linear)
        || cb.transfer() != Some(Transfer::Linear)
        || ca.alpha() == AlphaMode::Premultiplied
        || cb.alpha() == AlphaMode::Premultiplied
        || la.sample() != SampleType::F32
        || lb.sample() != SampleType::F32
        || la.packing() != BitPacking::Full
        || lb.packing() != BitPacking::Full
        || la.order() != lb.order()
    {
        return Err(whereat::at!(ConvertError::UnsupportedRoute));
    }
    let order = la.order();
    if !matches!(order, ChannelOrder::Rgb | ChannelOrder::Rgba) {
        return Err(whereat::at!(ConvertError::UnsupportedRoute));
    }
    let pa = ca.primaries();
    let pb = cb.primaries();
    if pa != pb {
        return Err(whereat::at!(ConvertError::UnsupportedRoute));
    }
    Ok((order, pa))
}

fn validate_f32_gain_plane(fmt: PlaneFormat) -> Result<(), At<ConvertError>> {
    if fmt.sample() != SampleType::F32 || fmt.components() != 1 || fmt.packing().is_packed_word() {
        return Err(whereat::at!(ConvertError::UnsupportedRoute));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FilmicSplineConfig;
    use alloc::vec;
    use alloc::vec::Vec;
    use zenpixels::Nits;

    fn nits(v: f32) -> Nits {
        Nits::new_positive_or_panic(v)
    }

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
        assert_luma_curve_well_behaved(&Bt2446C::new(nits(1000.0), nits(100.0)), 1.0, "Bt2446C");
        assert_luma_curve_well_behaved(&Bt2446B::new(nits(1000.0), nits(100.0)), 1.0, "Bt2446B");
        assert_luma_curve_well_behaved(&Bt2408::new(nits(4000.0), nits(1000.0)), 1.0, "Bt2408");
        assert_luma_curve_well_behaved(&ToneMapCurve::HableFilmic, 10.0, "HableFilmic");
        assert_luma_curve_well_behaved(&Mobius::new(10.0, 0.30), 10.0, "Mobius");
        assert_luma_curve_well_behaved(
            &FilmicSpline::new(&FilmicSplineConfig::default()),
            10.0,
            "FilmicSpline",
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
        let cfg = SplitConfig::new()
            .with_primaries(Primaries::Bt2020)
            .with_gain_bounds(-4.0, 10.0);
        let hdr = synth_grayscale_hdr_row(16, 3, 1.5);
        let curves: Vec<(alloc::boxed::Box<dyn LumaToneMap>, &'static str)> = vec![
            (
                alloc::boxed::Box::new(Bt2446C::new(nits(1000.0), nits(100.0))),
                "Bt2446C",
            ),
            (
                alloc::boxed::Box::new(Bt2446B::new(nits(1000.0), nits(100.0))),
                "Bt2446B",
            ),
            (
                alloc::boxed::Box::new(
                    Bt2408::new(nits(4000.0), nits(1000.0)).with_primaries(Primaries::Bt2020),
                ),
                "Bt2408",
            ),
            (alloc::boxed::Box::new(ToneMapCurve::HableFilmic), "Hable"),
            (alloc::boxed::Box::new(Mobius::new(10.0, 0.30)), "Mobius"),
            (
                alloc::boxed::Box::new(
                    FilmicSpline::new(&FilmicSplineConfig::default())
                        .with_primaries(Primaries::Bt2020),
                ),
                "FilmicSpline",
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
            assert_eq!(stats.clipped_sdr_pixels(), 0, "{name}: clipped grayscale");
            for (i, (a, b)) in hdr.iter().zip(&rec).enumerate() {
                assert!((a - b).abs() < 1e-4, "{name}: drift at [{i}]: {a} vs {b}");
            }
        }
    }

    #[test]
    fn split_strip_matches_split_row_bit_exact() {
        let split = LumaGainMapSplitter::new(
            Bt2408::new(nits(1000.0), nits(203.0)),
            SplitConfig::default(),
        );
        let hdr_strip = [[0.05_f32, 0.1, 0.12], [0.35, 0.4, 0.35], [1.0, 1.0, 1.0]];
        let mut sdr_strip = [[0.0_f32; 3]; 3];
        let mut gain_strip = [0.0_f32; 3];
        let mut st_strip = SplitStats::default();
        split.split_strip(&hdr_strip, &mut sdr_strip, &mut gain_strip, &mut st_strip);

        let mut sdr_row = [0.0_f32; 9];
        let mut gain_row = [0.0_f32; 3];
        let mut st_row = SplitStats::default();
        split.split_row(
            hdr_strip.as_flattened(),
            &mut sdr_row,
            &mut gain_row,
            3,
            &mut st_row,
        );

        assert_eq!(sdr_strip.as_flattened(), &sdr_row);
        assert_eq!(gain_strip, gain_row);
        assert_eq!(st_strip, st_row);

        let mut rec = [[0.0_f32; 3]; 3];
        split.apply_strip_weighted(&sdr_strip, &gain_strip, &mut rec, 1.0);
        for (a, b) in hdr_strip.as_flattened().iter().zip(rec.as_flattened()) {
            assert!((a - b).abs() < 1e-4);
        }
    }

    #[test]
    fn bt2446c_emits_positive_iso21496_gains() {
        let split = LumaGainMapSplitter::new(
            Bt2446C::new(nits(1000.0), nits(100.0)),
            SplitConfig::default(),
        );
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
    fn inverted_gain_bounds_sanitized_no_panic() {
        let cfg = SplitConfig::new().with_gain_bounds(6.0, -4.0);
        assert_eq!(cfg.min_log2(), -4.0);
        assert_eq!(cfg.max_log2(), 6.0);
        let split = LumaGainMapSplitter::new(Bt2446C::new(nits(1000.0), nits(100.0)), cfg);
        let mut sdr = [[0.0_f32; 3]; 1];
        let mut gain = [0.0_f32; 1];
        let mut stats = SplitStats::default();
        split.split_strip(&[[0.5, 0.5, 0.5]], &mut sdr, &mut gain, &mut stats);
        assert!(gain[0].is_finite());
    }

    #[test]
    fn apply_row_weighted_interpolates_headroom() {
        let split = LumaGainMapSplitter::new(
            Bt2446C::new(nits(1000.0), nits(100.0)),
            SplitConfig::default(),
        );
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
            Bt2446C::new(nits(1000.0), nits(100.0)),
            SplitConfig::new()
                .with_primaries(Primaries::Bt709)
                .with_offsets(0.0, 0.0),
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
        let split = LumaGainMapSplitter::new(
            Bt2446C::new(nits(1000.0), nits(100.0)),
            SplitConfig::default(),
        );
        let mut sdr = [0.0_f32; 12];
        let mut gain = [0.0_f32; 6];
        let mut stats = SplitStats::default();
        split.split_row(&[0.0_f32; 12], &mut sdr, &mut gain, 2, &mut stats);
    }

    #[test]
    fn split_view_and_apply_view_weighted_strided_roundtrip_and_auto_primaries() {
        use zenpixels::{PixelBuf, PixelFormat, PixelRect, PlaneFormat, PlaneRole};

        // BT.709 linear RGBA view inside a 6×4 buffer, cropped to 4×2 (padded stride).
        let fmt_709 = PixelFormat::RGBAF32_LINEAR
            .with_primaries(Primaries::Bt709)
            .unwrap();
        let mut hdr_buf = PixelBuf::new_raw_zeroed(6, 4, fmt_709.clone()).unwrap();
        {
            let mut v = hdr_buf.as_view_mut();
            for y in 0..4 {
                let row = v.row_as_mut::<[f32; 4]>(y).unwrap();
                for (x, px) in row.iter_mut().enumerate() {
                    let val = 0.05 + (x as f32 + y as f32) * 0.08;
                    *px = [val * 0.96, val, val * 0.92, 0.3 + x as f32 * 0.1];
                }
            }
        }
        let mut sdr_buf = PixelBuf::new_raw_zeroed(4, 2, fmt_709.clone()).unwrap();
        let mut rec_buf = PixelBuf::new_raw_zeroed(4, 2, fmt_709.clone()).unwrap();
        let mut gain_samples = [0.0_f32; 8];
        let gain_fmt = PlaneFormat::new(PlaneRole::Y, SampleType::F32);
        let mut gain_plane = PlaneViewMut::from_samples(&mut gain_samples, 4, 2, gain_fmt).unwrap();

        // SplitConfig intentionally defaults to Bt2020 — split_view should read Bt709 from view!
        let splitter = LumaGainMapSplitter::new(
            Bt2408::new(nits(1000.0), nits(203.0)),
            SplitConfig::default(),
        );
        let hdr_crop = hdr_buf.crop_view(PixelRect::new(1, 1, 4, 2)).unwrap();
        let mut stats = SplitStats::default();
        splitter
            .split_view(
                &hdr_crop,
                &mut sdr_buf.as_view_mut(),
                &mut gain_plane,
                &mut stats,
            )
            .unwrap();
        assert_eq!(stats.clipped_sdr_pixels(), 0);
        assert!(stats.observed_max_log2() >= stats.observed_min_log2());

        // Compare row 0 gain against explicit Bt709 split_row — must be bit-exact!
        let mut ref_sdr = [0.0_f32; 16];
        let mut ref_gain = [0.0_f32; 4];
        let mut ref_stats = SplitStats::default();
        let ref_splitter = LumaGainMapSplitter::new(
            Bt2408::new(nits(1000.0), nits(203.0)),
            SplitConfig::new().with_primaries(Primaries::Bt709),
        );
        ref_splitter.split_row(
            hdr_crop.row_samples::<f32>(0).unwrap(),
            &mut ref_sdr,
            &mut ref_gain,
            4,
            &mut ref_stats,
        );
        assert_eq!(gain_plane.as_view().row_as::<f32>(0).unwrap(), &ref_gain);

        // Full reconstruction matches cropped HDR and preserves alpha bit-exact.
        splitter
            .apply_view(
                &sdr_buf.as_view(),
                &gain_plane.as_view(),
                &mut rec_buf.as_view_mut(),
            )
            .unwrap();
        for y in 0..2 {
            let orig = hdr_crop.row_as::<[f32; 4]>(y).unwrap();
            let rec = rec_buf.as_view().row_as::<[f32; 4]>(y).unwrap();
            for (a, b) in orig.iter().zip(rec) {
                for c in 0..3 {
                    assert!((a[c] - b[c]).abs() < 1e-4, "drift: {a:?} vs {b:?}");
                }
                assert_eq!(a[3].to_bits(), b[3].to_bits());
            }
        }
    }

    #[test]
    fn split_view_rejects_mismatched_dimensions_primaries_and_formats() {
        use zenpixels::{PixelBuf, PixelFormat, PlaneFormat, PlaneRole};

        let splitter = LumaGainMapSplitter::new(
            Bt2408::new(nits(1000.0), nits(203.0)),
            SplitConfig::default(),
        );
        let fmt_2020 = PixelFormat::RGBF32_LINEAR
            .with_primaries(Primaries::Bt2020)
            .unwrap();
        let fmt_709 = PixelFormat::RGBF32_LINEAR
            .with_primaries(Primaries::Bt709)
            .unwrap();
        let hdr = PixelBuf::new_raw_zeroed(4, 2, fmt_2020.clone()).unwrap();
        let mut sdr_ok = PixelBuf::new_raw_zeroed(4, 2, fmt_2020).unwrap();
        let mut sdr_bad_dim = PixelBuf::new_raw_zeroed(2, 2, fmt_709.clone()).unwrap();
        let mut sdr_bad_prim = PixelBuf::new_raw_zeroed(4, 2, fmt_709).unwrap();
        let mut gain_f32 = [0.0_f32; 8];
        let mut gain_plane = PlaneViewMut::from_samples(
            &mut gain_f32,
            4,
            2,
            PlaneFormat::new(PlaneRole::Y, SampleType::F32),
        )
        .unwrap();
        let mut stats = SplitStats::default();

        // Dimension mismatch:
        assert_eq!(
            *splitter
                .split_view(
                    &hdr.as_view(),
                    &mut sdr_bad_dim.as_view_mut(),
                    &mut gain_plane,
                    &mut stats,
                )
                .unwrap_err()
                .error(),
            ConvertError::DimensionMismatch
        );

        // Primaries mismatch:
        assert_eq!(
            *splitter
                .split_view(
                    &hdr.as_view(),
                    &mut sdr_bad_prim.as_view_mut(),
                    &mut gain_plane,
                    &mut stats,
                )
                .unwrap_err()
                .error(),
            ConvertError::UnsupportedRoute
        );

        // Non-F32 gain plane (U8):
        let mut gain_u8 = [0u8; 8];
        let mut bad_gain = PlaneViewMut::from_samples(
            &mut gain_u8,
            4,
            2,
            PlaneFormat::new(PlaneRole::Y, SampleType::U8),
        )
        .unwrap();
        assert_eq!(
            *splitter
                .split_view(
                    &hdr.as_view(),
                    &mut sdr_ok.as_view_mut(),
                    &mut bad_gain,
                    &mut stats,
                )
                .unwrap_err()
                .error(),
            ConvertError::UnsupportedRoute
        );

        // Non-linear PQ input:
        let pq = PixelBuf::new_raw_zeroed(4, 2, PixelFormat::RGB16_BT2100_PQ).unwrap();
        assert_eq!(
            *splitter
                .split_view(
                    &pq.as_view(),
                    &mut sdr_ok.as_view_mut(),
                    &mut gain_plane,
                    &mut stats,
                )
                .unwrap_err()
                .error(),
            ConvertError::UnsupportedRoute
        );
    }

    #[test]
    fn split_view_to_sdr_and_u8_gainmap_roundtrip_and_rgba() {
        use zenpixels::{PixelBuf, PixelFormat, PixelRect};

        let fmt_709 = PixelFormat::RGBAF32_LINEAR
            .with_primaries(Primaries::Bt709)
            .unwrap();
        let mut hdr_buf = PixelBuf::new_raw_zeroed(6, 4, fmt_709).unwrap();
        {
            let mut v = hdr_buf.as_view_mut();
            for y in 0..4 {
                let row = v.row_as_mut::<[f32; 4]>(y).unwrap();
                for (x, px) in row.iter_mut().enumerate() {
                    let val = 0.05 + (x as f32 + y as f32) * 0.12;
                    *px = [val, val, val, 0.2 + x as f32 * 0.15];
                }
            }
        }
        let crop = hdr_buf.crop_view(PixelRect::new(1, 1, 4, 2)).unwrap();
        let splitter = LumaGainMapSplitter::new(
            Bt2408::new(nits(1000.0), nits(203.0)),
            SplitConfig::default(),
        );
        let split = split_view_to_sdr_and_u8_gainmap(&splitter, &crop).unwrap();
        assert_eq!(split.width(), 4);
        assert_eq!(split.height(), 2);
        assert_eq!(split.gain_u8().len(), 8);
        assert_eq!(
            split.sdr().format().color().primaries(),
            Some(Primaries::Bt709)
        );
        assert_eq!(split.sdr().format().layout().order(), ChannelOrder::Rgba);
        assert!(split.max_log2() > split.min_log2());

        // Dequantize gain_u8 and sRGB SDR and verify HDR reconstruction within 8-bit tolerance.
        let cfg = splitter.config();
        let inv_boost = 1.0 / splitter.curve().hdr_headroom_linear();
        let span = split.max_log2() - split.min_log2();
        for y in 0..2 {
            let orig_row = crop.row_as::<[f32; 4]>(y).unwrap();
            let sdr_row = split.sdr().as_view().row_as::<[u8; 4]>(y).unwrap();
            for x in 0..4 {
                let g_u8 = split.gain_u8()[(y as usize) * 4 + x];
                let g_log2 = split.min_log2() + (g_u8 as f32 / 255.0) * span;
                let m = exp2f(g_log2);
                let sdr_lin = linear_srgb::default::srgb_u8_to_linear(sdr_row[x][0]);
                let rec = ((sdr_lin + cfg.base_offset()) * m - cfg.alternate_offset()) * inv_boost;
                assert!(
                    (rec - orig_row[x][0]).abs() < 0.02,
                    "u8 gainmap drift at ({x},{y}): rec={rec}, orig={}",
                    orig_row[x][0]
                );
                let expected_a = (orig_row[x][3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                assert_eq!(sdr_row[x][3], expected_a);
            }
        }

        // Uniform image handles zero span without NaN/panic and consumes cleanly via into_parts.
        let uniform = PixelBuf::new_raw_zeroed(2, 2, PixelFormat::RGBF32_LINEAR).unwrap();
        let uni_split = splitter
            .split_view_to_sdr_and_u8_gainmap(&uniform.as_view())
            .unwrap();
        assert_eq!(uni_split.min_log2(), uni_split.max_log2());
        let (sdr_buf, gm_bytes) = uni_split.into_parts();
        assert_eq!(sdr_buf.format().layout().order(), ChannelOrder::Rgb);
        assert_eq!(gm_bytes, vec![0u8; 4]);

        // Rejects non-linear PQ input.
        let pq = PixelBuf::new_raw_zeroed(2, 2, PixelFormat::RGB16_BT2100_PQ).unwrap();
        assert_eq!(
            *split_view_to_sdr_and_u8_gainmap(&splitter, &pq.as_view())
                .unwrap_err()
                .error(),
            ConvertError::UnsupportedRoute
        );
    }

    #[cfg(feature = "bt2446a")]
    #[test]
    fn bt2446a_luma_tonemap_gainmap_roundtrip() {
        let curve = crate::Bt2446A::with_peaks(nits(1000.0), nits(100.0));
        assert_luma_curve_well_behaved(&curve, 1.0, "Bt2446A");
        let splitter = LumaGainMapSplitter::new(curve, SplitConfig::default());
        let hdr = synth_grayscale_hdr_row(16, 3, 1.0);
        let mut sdr = vec![0.0; hdr.len()];
        let mut gain = vec![0.0; 16];
        let mut rec = vec![0.0; hdr.len()];
        let mut stats = SplitStats::default();
        splitter.split_row(&hdr, &mut sdr, &mut gain, 3, &mut stats);
        splitter.apply_row(&sdr, &gain, &mut rec, 3);
        assert_eq!(stats.clipped_sdr_pixels(), 0);
        for (a, b) in hdr.iter().zip(&rec) {
            assert!((a - b).abs() < 1e-4, "Bt2446A roundtrip drift: {a} vs {b}");
        }
    }
}
