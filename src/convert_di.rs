//! [`zenpixels_convert::ToneMapper`] and [`StripMapper`] implementations for
//! zentone's tone-mapping curves.
//!
//! Plug any zentone curve directly into
//! [`zenpixels_convert::ConvertPolicy::with_tone_mapper`] so
//! [`RowPlan`](zenpixels_convert::RowPlan) and
//! [`PixelPlan`](zenpixels_convert::PixelPlan) handle arbitrary pixel formats,
//! bit depths (`u8`, `u10`/`u12`/`u16`, `f16`, `f32`), channel layouts,
//! alpha modes, transfer functions (PQ, HLG, sRGB, Gamma, ICC), CICP color
//! descriptions, primary conversions, peak measurement, custom
//! [`DiffuseWhite`], and gamut compression automatically.
//!
//! # Examples
//!
//! ```
//! # #[cfg(feature = "std")]
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use std::sync::Arc;
//! use zenpixels::{DiffuseWhite, Nits, PixelFormat};
//! use zenpixels_convert::{ConvertPolicy, RowPlan};
//! use zentone::{AgxLook, Bt2408, EetfSpace, ToneMapCurve};
//!
//! // Pipeline-managed ITU-R BT.2390 / BT.2408 (ICtCp, Yrgb, MaxRgb, or Rgb):
//! let policy = ConvertPolicy::display_sdr(
//!     DiffuseWhite::BT2408,
//!     Nits::new_positive_or_panic(203.0),
//! )
//! .with_tone_mapper(Arc::new(
//!     Bt2408::pipeline_managed().with_space(EetfSpace::Ictcp),
//! ));
//! let _plan = RowPlan::build(
//!     PixelFormat::RGB16_BT2100_PQ,
//!     PixelFormat::RGB8_SRGB,
//!     &policy,
//!     Some(Nits::new_positive_or_panic(1000.0)),
//! )?;
//!
//! // Scene-referred curve anchored to a custom DiffuseWhite (e.g. 100 cd/m²):
//! let custom_dw = DiffuseWhite::new_or_panic(100.0);
//! let _agx_policy = ConvertPolicy::display_sdr(
//!     custom_dw,
//!     Nits::new_positive_or_panic(100.0),
//! )
//! .with_tone_mapper(Arc::new(
//!     ToneMapCurve::Agx(AgxLook::Default).with_diffuse_white(custom_dw),
//! ));
//! # Ok(())
//! # }
//! # #[cfg(not(feature = "std"))]
//! # fn main() {}
//! ```

use alloc::boxed::Box;
use core::fmt::Debug;
use core::panic::{RefUnwindSafe, UnwindSafe};

use how_far::Pulse;
use whereat::At;
use zenpixels::{DiffuseWhite, Nits, Primaries};
use zenpixels_convert::{
    ConvertError, PreparedMapper, Requirements, StripMapper, ToneMapContext, ToneMapper,
};

use crate::math::log2f;
use crate::{
    AgxLook, Bt2408, Bt2446B, Bt2446C, DEFAULT_MOBIUS_KNEE, EetfSpace, FilmicSpline,
    FilmicSplineConfig, Mobius, ToneMap, ToneMapCurve,
};

#[inline]
fn check_pulse(pulse: Option<&dyn Pulse>) -> Result<(), At<ConvertError>> {
    if let Some(p) = pulse
        && let Err(reason) = p.check()
    {
        return Err(whereat::at!(ConvertError::Cancelled(reason)));
    }
    Ok(())
}

#[inline]
fn parse_peaks(
    src_peak_nits: f32,
    target_peak_nits: f32,
) -> Result<(Nits, Nits), At<ConvertError>> {
    if !src_peak_nits.is_finite()
        || !target_peak_nits.is_finite()
        || src_peak_nits < 1e-3
        || target_peak_nits < 1e-3
    {
        return Err(whereat::at!(ConvertError::ToneMapperFailed));
    }
    let src = Nits::new_positive(src_peak_nits)
        .ok_or_else(|| whereat::at!(ConvertError::ToneMapperFailed))?;
    let dst = Nits::new_positive(target_peak_nits)
        .ok_or_else(|| whereat::at!(ConvertError::ToneMapperFailed))?;
    Ok((src, dst))
}

/// Generic `StripMapper` executor wrapping any concrete [`ToneMap`] with
/// optional pre-curve (`in_scale`) and post-curve (`out_scale`) scale factors:
/// - ITU curves: `in_scale = 1.0`, `out_scale = 1.0`
/// - [`Mobius`]: `in_scale = source_peak / target_peak`, `out_scale = 1.0`
/// - Scene-referred curves: `in_scale = source_peak / diffuse_white`, `out_scale = 1.0`
/// - HAGC / RWTMO: `in_scale = source_peak / white`, `out_scale = white / target_peak`
#[derive(Debug)]
struct ToneMapStripExecutor<T> {
    curve: T,
    in_scale: f32,
    out_scale: f32,
}

impl<T> ToneMapStripExecutor<T> {
    #[inline]
    const fn in_only(curve: T, in_scale: f32) -> Self {
        Self {
            curve,
            in_scale,
            out_scale: 1.0,
        }
    }

    #[cfg(feature = "hagc")]
    #[inline]
    const fn scaled(curve: T, in_scale: f32, out_scale: f32) -> Self {
        Self {
            curve,
            in_scale,
            out_scale,
        }
    }
}

impl<T: ToneMap + Debug + Send + Sync + UnwindSafe + RefUnwindSafe> StripMapper
    for ToneMapStripExecutor<T>
{
    fn map_strip(&self, input: &[f32], output: &mut [f32]) {
        debug_assert_eq!(
            input.len(),
            output.len(),
            "StripMapper::map_strip: slice length mismatch"
        );
        debug_assert!(
            input.len().is_multiple_of(3),
            "StripMapper::map_strip: input not RGB-triple-aligned"
        );
        let scale = self.in_scale;
        let needs_scale = (scale - 1.0).abs() > 1e-6;
        if core::ptr::eq(input.as_ptr(), output.as_ptr()) {
            if needs_scale {
                for v in output.iter_mut() {
                    *v *= scale;
                }
            }
        } else if needs_scale {
            for (dst, &src) in output.iter_mut().zip(input.iter()) {
                *dst = src * scale;
            }
        } else {
            output.copy_from_slice(input);
        }
        let (strip, _) = output.as_chunks_mut::<3>();
        self.curve.map_strip(strip);
        let out_scale = self.out_scale;
        if (out_scale - 1.0).abs() > 1e-6 {
            for v in output.iter_mut() {
                *v *= out_scale;
            }
        }
    }
}

// ============================================================================
// Bt2408 / Bt2390 (baked & pipeline-managed)
// ============================================================================

/// Pipeline-managed [`Bt2408`] descriptor whose HDR/SDR peak luminances are
/// supplied by [`zenpixels_convert::RowPlan`] or [`zenpixels_convert::PixelPlan`]
/// at [`ToneMapper::prepare`] time.
///
/// Construct via [`Bt2408::pipeline_managed`] and configure with
/// [`.with_space()`](Self::with_space), [`.with_primaries()`](Self::with_primaries),
/// and [`.with_display_min()`](Self::with_display_min).
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Bt2408PipelineManaged {
    space: EetfSpace,
    primaries: Option<Primaries>,
    display_min: Option<Nits>,
}

impl Default for Bt2408PipelineManaged {
    #[inline]
    fn default() -> Self {
        Self {
            space: EetfSpace::Yrgb,
            primaries: None,
            display_min: None,
        }
    }
}

impl Bt2408PipelineManaged {
    /// Select the EETF application space (`Yrgb`, `MaxRgb`, `Ictcp`, or `Rgb`).
    #[inline]
    #[must_use]
    pub const fn with_space(mut self, space: EetfSpace) -> Self {
        self.space = space;
        self
    }

    /// Pin the working [`Primaries`] used for `Yrgb` luminance weights (ignored
    /// for `Ictcp`, which always operates in [`Primaries::Bt2020`] per BT.2100).
    #[inline]
    #[must_use]
    pub const fn with_primaries(mut self, primaries: Primaries) -> Self {
        self.primaries = Some(primaries);
        self
    }

    /// Set the target display minimum black level (BT.2390-12 §5.4.1 Step 4).
    #[inline]
    #[must_use]
    pub const fn with_display_min(mut self, display_min: Nits) -> Self {
        self.display_min = Some(display_min);
        self
    }

    /// Selected EETF application space.
    #[inline]
    #[must_use]
    pub const fn space(&self) -> EetfSpace {
        self.space
    }

    /// Explicit working primaries override, if configured.
    #[inline]
    #[must_use]
    pub const fn primaries(&self) -> Option<Primaries> {
        self.primaries
    }

    /// Configured target display black level, if any.
    #[inline]
    #[must_use]
    pub const fn display_min(&self) -> Option<Nits> {
        self.display_min
    }
}

impl Bt2408 {
    /// Construct a pipeline-managed BT.2408 / BT.2390 descriptor
    /// ([`Bt2408PipelineManaged`]) in `Yrgb` space whose peaks are supplied by
    /// `zenpixels-convert` at [`ToneMapper::prepare`] time.
    #[inline]
    #[must_use]
    pub const fn pipeline_managed() -> Bt2408PipelineManaged {
        Bt2408PipelineManaged {
            space: EetfSpace::Yrgb,
            primaries: None,
            display_min: None,
        }
    }
}

impl ToneMapper for Bt2408 {
    fn requirements(&self) -> Requirements {
        Requirements::NONE
    }

    fn prepare(
        &self,
        _ctx: &ToneMapContext,
        pulse: Option<&dyn Pulse>,
    ) -> Result<PreparedMapper, At<ConvertError>> {
        check_pulse(pulse)?;
        let _ = parse_peaks(self.source_peak().nits(), self.target_peak().nits())?;
        Ok(PreparedMapper::Streaming(Box::new(
            ToneMapStripExecutor::in_only(*self, 1.0),
        )))
    }

    fn name(&self) -> &'static str {
        match self.space() {
            EetfSpace::Yrgb => "bt2408-yrgb",
            EetfSpace::MaxRgb => "bt2408-maxrgb",
            EetfSpace::Ictcp => "bt2408-ictcp",
            EetfSpace::Rgb => "bt2408-rgb",
        }
    }

    fn working_primaries_for(&self, _target: Primaries) -> Primaries {
        match self.space() {
            EetfSpace::Ictcp => Primaries::Bt2020,
            EetfSpace::Yrgb | EetfSpace::MaxRgb | EetfSpace::Rgb => self.primaries(),
        }
    }

    fn baked_peaks(&self) -> Option<(f32, f32)> {
        Some((self.source_peak().nits(), self.target_peak().nits()))
    }
}

impl ToneMapper for Bt2408PipelineManaged {
    fn requirements(&self) -> Requirements {
        Requirements::SOURCE_PEAK_ONLY
    }

    fn prepare(
        &self,
        ctx: &ToneMapContext,
        pulse: Option<&dyn Pulse>,
    ) -> Result<PreparedMapper, At<ConvertError>> {
        check_pulse(pulse)?;
        let (src, dst) = parse_peaks(ctx.source_peak_nits, ctx.target_peak_nits)?;
        let primaries = match self.space {
            EetfSpace::Ictcp => Primaries::Bt2020,
            _ => self.primaries.unwrap_or(ctx.working_primaries),
        };
        let mut curve = Bt2408::new(src, dst)
            .with_space(self.space)
            .with_primaries(primaries);
        if let Some(min_nits) = self.display_min {
            curve = curve.with_display_min(min_nits);
        }
        Ok(PreparedMapper::Streaming(Box::new(
            ToneMapStripExecutor::in_only(curve, 1.0),
        )))
    }

    fn name(&self) -> &'static str {
        match self.space {
            EetfSpace::Yrgb => "bt2408-yrgb",
            EetfSpace::MaxRgb => "bt2408-maxrgb",
            EetfSpace::Ictcp => "bt2408-ictcp",
            EetfSpace::Rgb => "bt2408-rgb",
        }
    }

    fn working_primaries_for(&self, _target: Primaries) -> Primaries {
        match self.space {
            EetfSpace::Ictcp => Primaries::Bt2020,
            _ => self.primaries.unwrap_or(Primaries::Bt2020),
        }
    }

    fn baked_peaks(&self) -> Option<(f32, f32)> {
        None
    }
}

// ============================================================================
// Bt2446B (baked & pipeline-managed)
// ============================================================================

/// Pipeline-managed [`Bt2446B`] descriptor whose HDR/SDR peak luminances are
/// supplied by [`zenpixels_convert::RowPlan`] or [`zenpixels_convert::PixelPlan`]
/// at [`ToneMapper::prepare`] time.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Bt2446BPipelineManaged {}

impl Bt2446B {
    /// Construct a pipeline-managed BT.2446 Method B descriptor
    /// ([`Bt2446BPipelineManaged`]) whose peaks are supplied at
    /// [`ToneMapper::prepare`] time.
    #[inline]
    #[must_use]
    pub const fn pipeline_managed() -> Bt2446BPipelineManaged {
        Bt2446BPipelineManaged {}
    }
}

impl ToneMapper for Bt2446B {
    fn requirements(&self) -> Requirements {
        Requirements::NONE
    }

    fn prepare(
        &self,
        _ctx: &ToneMapContext,
        pulse: Option<&dyn Pulse>,
    ) -> Result<PreparedMapper, At<ConvertError>> {
        check_pulse(pulse)?;
        let _ = parse_peaks(self.source_peak().nits(), self.target_peak().nits())?;
        Ok(PreparedMapper::Streaming(Box::new(
            ToneMapStripExecutor::in_only(*self, 1.0),
        )))
    }

    fn name(&self) -> &'static str {
        "bt2446b"
    }

    fn working_primaries_for(&self, _target: Primaries) -> Primaries {
        Primaries::Bt2020
    }

    fn baked_peaks(&self) -> Option<(f32, f32)> {
        Some((self.source_peak().nits(), self.target_peak().nits()))
    }
}

impl ToneMapper for Bt2446BPipelineManaged {
    fn requirements(&self) -> Requirements {
        Requirements::SOURCE_PEAK_ONLY
    }

    fn prepare(
        &self,
        ctx: &ToneMapContext,
        pulse: Option<&dyn Pulse>,
    ) -> Result<PreparedMapper, At<ConvertError>> {
        check_pulse(pulse)?;
        let (src, dst) = parse_peaks(ctx.source_peak_nits, ctx.target_peak_nits)?;
        Ok(PreparedMapper::Streaming(Box::new(
            ToneMapStripExecutor::in_only(Bt2446B::new(src, dst), 1.0),
        )))
    }

    fn name(&self) -> &'static str {
        "bt2446b"
    }

    fn working_primaries_for(&self, _target: Primaries) -> Primaries {
        Primaries::Bt2020
    }

    fn baked_peaks(&self) -> Option<(f32, f32)> {
        None
    }
}

// ============================================================================
// Bt2446C (baked & pipeline-managed)
// ============================================================================

/// Pipeline-managed [`Bt2446C`] descriptor whose HDR/SDR peak luminances are
/// supplied by [`zenpixels_convert::RowPlan`] or [`zenpixels_convert::PixelPlan`]
/// at [`ToneMapper::prepare`] time.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[non_exhaustive]
pub struct Bt2446CPipelineManaged {
    k1_k3: Option<(f32, f32)>,
    crosstalk: Option<f32>,
}

impl Bt2446CPipelineManaged {
    /// Override the linear gain `k1` and inflection-point luminance `k3` per
    /// BT.2446-1 eq. 6–8.
    #[inline]
    #[must_use]
    pub const fn with_k1_k3(mut self, k1: f32, k3: f32) -> Self {
        self.k1_k3 = Some((k1, k3));
        self
    }

    /// Override the pre-compression RGB crosstalk parameter `alpha` (`[0.0, 0.33]`).
    #[inline]
    #[must_use]
    pub const fn with_crosstalk(mut self, alpha: f32) -> Self {
        self.crosstalk = Some(alpha);
        self
    }
}

impl Bt2446C {
    /// Construct a pipeline-managed BT.2446 Method C descriptor
    /// ([`Bt2446CPipelineManaged`]) whose peaks are supplied at
    /// [`ToneMapper::prepare`] time.
    #[inline]
    #[must_use]
    pub const fn pipeline_managed() -> Bt2446CPipelineManaged {
        Bt2446CPipelineManaged {
            k1_k3: None,
            crosstalk: None,
        }
    }
}

impl ToneMapper for Bt2446C {
    fn requirements(&self) -> Requirements {
        Requirements::NONE
    }

    fn prepare(
        &self,
        _ctx: &ToneMapContext,
        pulse: Option<&dyn Pulse>,
    ) -> Result<PreparedMapper, At<ConvertError>> {
        check_pulse(pulse)?;
        let _ = parse_peaks(self.source_peak().nits(), self.target_peak().nits())?;
        Ok(PreparedMapper::Streaming(Box::new(
            ToneMapStripExecutor::in_only(*self, 1.0),
        )))
    }

    fn name(&self) -> &'static str {
        "bt2446c"
    }

    fn working_primaries_for(&self, _target: Primaries) -> Primaries {
        Primaries::Bt2020
    }

    fn baked_peaks(&self) -> Option<(f32, f32)> {
        Some((self.source_peak().nits(), self.target_peak().nits()))
    }
}

impl ToneMapper for Bt2446CPipelineManaged {
    fn requirements(&self) -> Requirements {
        Requirements::SOURCE_PEAK_ONLY
    }

    fn prepare(
        &self,
        ctx: &ToneMapContext,
        pulse: Option<&dyn Pulse>,
    ) -> Result<PreparedMapper, At<ConvertError>> {
        check_pulse(pulse)?;
        let (src, dst) = parse_peaks(ctx.source_peak_nits, ctx.target_peak_nits)?;
        let mut curve = Bt2446C::new(src, dst);
        if let Some((k1, k3)) = self.k1_k3 {
            curve = curve.with_k1_k3(k1, k3);
        }
        if let Some(alpha) = self.crosstalk {
            curve = curve.with_crosstalk(alpha);
        }
        Ok(PreparedMapper::Streaming(Box::new(
            ToneMapStripExecutor::in_only(curve, 1.0),
        )))
    }

    fn name(&self) -> &'static str {
        "bt2446c"
    }

    fn working_primaries_for(&self, _target: Primaries) -> Primaries {
        Primaries::Bt2020
    }

    fn baked_peaks(&self) -> Option<(f32, f32)> {
        None
    }
}

// ============================================================================
// Mobius (fixed & pipeline-managed, target-peak-normalized)
// ============================================================================

/// Pipeline-managed [`Mobius`] descriptor whose `source_peak / target_peak`
/// ratio is computed from [`ToneMapContext`] at [`ToneMapper::prepare`] time.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct MobiusPipelineManaged {
    knee: f32,
}

impl Default for MobiusPipelineManaged {
    #[inline]
    fn default() -> Self {
        Self {
            knee: DEFAULT_MOBIUS_KNEE,
        }
    }
}

impl MobiusPipelineManaged {
    /// Configured linear knee in `(0, 1)`.
    #[inline]
    #[must_use]
    pub const fn knee(&self) -> f32 {
        self.knee
    }
}

impl Mobius {
    /// Construct a pipeline-managed Möbius descriptor ([`MobiusPipelineManaged`])
    /// whose peak ratio is derived from `ctx.source_peak_nits / ctx.target_peak_nits`
    /// at [`ToneMapper::prepare`] time.
    #[inline]
    #[must_use]
    pub const fn pipeline_managed(knee: f32) -> MobiusPipelineManaged {
        MobiusPipelineManaged { knee }
    }
}

impl ToneMapper for Mobius {
    fn requirements(&self) -> Requirements {
        Requirements::NONE
    }

    fn prepare(
        &self,
        ctx: &ToneMapContext,
        pulse: Option<&dyn Pulse>,
    ) -> Result<PreparedMapper, At<ConvertError>> {
        check_pulse(pulse)?;
        let (src, dst) = parse_peaks(ctx.source_peak_nits, ctx.target_peak_nits)?;
        // `zenpixels-convert` delivers strips normalized to `1.0 = src`.
        // Rescale to `1.0 = dst` (target-peak-normalized) expected by `Mobius`.
        let in_scale = src.nits() / dst.nits();
        Ok(PreparedMapper::Streaming(Box::new(
            ToneMapStripExecutor::in_only(*self, in_scale),
        )))
    }

    fn name(&self) -> &'static str {
        "mobius"
    }

    fn working_primaries_for(&self, _target: Primaries) -> Primaries {
        Primaries::Bt2020
    }

    fn baked_peaks(&self) -> Option<(f32, f32)> {
        self.baked_nits_peaks().map(|(s, d)| (s.nits(), d.nits()))
    }
}

impl ToneMapper for MobiusPipelineManaged {
    fn requirements(&self) -> Requirements {
        Requirements::SOURCE_PEAK_ONLY
    }

    fn prepare(
        &self,
        ctx: &ToneMapContext,
        pulse: Option<&dyn Pulse>,
    ) -> Result<PreparedMapper, At<ConvertError>> {
        check_pulse(pulse)?;
        let (src, dst) = parse_peaks(ctx.source_peak_nits, ctx.target_peak_nits)?;
        let in_scale = src.nits() / dst.nits();
        Ok(PreparedMapper::Streaming(Box::new(
            ToneMapStripExecutor::in_only(Mobius::from_peaks(src, dst, self.knee), in_scale),
        )))
    }

    fn name(&self) -> &'static str {
        "mobius"
    }

    fn working_primaries_for(&self, _target: Primaries) -> Primaries {
        Primaries::Bt2020
    }

    fn baked_peaks(&self) -> Option<(f32, f32)> {
        None
    }
}

// ============================================================================
// FilmicSpline (baked & pipeline-managed, custom DiffuseWhite + Primaries)
// ============================================================================

/// Pipeline-managed [`FilmicSpline`] descriptor whose `white_point_source` EV
/// is computed dynamically from `ctx.source_peak_nits` and `diffuse_white` at
/// [`ToneMapper::prepare`] time.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct FilmicSplinePipelineManaged {
    config: FilmicSplineConfig,
    primaries: Primaries,
    diffuse_white: DiffuseWhite,
}

impl Default for FilmicSplinePipelineManaged {
    #[inline]
    fn default() -> Self {
        Self {
            config: FilmicSplineConfig::default(),
            primaries: Primaries::Bt709,
            diffuse_white: DiffuseWhite::BT2408,
        }
    }
}

impl FilmicSplinePipelineManaged {
    /// Override the base spline shape configuration (`contrast`, `black_point_source`,
    /// `grey_point_target`, `latitude`, `saturation`, etc.).
    /// `white_point_source` is recomputed from `ctx.source_peak_nits` at prepare time.
    #[inline]
    #[must_use]
    pub const fn with_config(mut self, config: FilmicSplineConfig) -> Self {
        self.config = config;
        self
    }

    /// Set the working [`Primaries`] used for highlight desaturation luminance.
    #[inline]
    #[must_use]
    pub const fn with_primaries(mut self, primaries: Primaries) -> Self {
        self.primaries = primaries;
        self
    }

    /// Set the scene-referred [`DiffuseWhite`] anchor (default [`DiffuseWhite::BT2408`]).
    #[inline]
    #[must_use]
    pub const fn with_diffuse_white(mut self, diffuse_white: DiffuseWhite) -> Self {
        self.diffuse_white = diffuse_white;
        self
    }

    /// Configured working primaries.
    #[inline]
    #[must_use]
    pub const fn primaries(&self) -> Primaries {
        self.primaries
    }

    /// Configured scene-referred diffuse white.
    #[inline]
    #[must_use]
    pub const fn diffuse_white(&self) -> DiffuseWhite {
        self.diffuse_white
    }
}

impl FilmicSpline {
    /// Construct a pipeline-managed [`FilmicSplinePipelineManaged`] descriptor
    /// that derives `white_point_source` dynamically from `ctx.source_peak_nits`
    /// and `diffuse_white` at [`ToneMapper::prepare`] time.
    #[inline]
    #[must_use]
    pub fn pipeline_managed() -> FilmicSplinePipelineManaged {
        FilmicSplinePipelineManaged::default()
    }
}

impl ToneMapper for FilmicSpline {
    fn requirements(&self) -> Requirements {
        Requirements::NONE
    }

    fn prepare(
        &self,
        ctx: &ToneMapContext,
        pulse: Option<&dyn Pulse>,
    ) -> Result<PreparedMapper, At<ConvertError>> {
        check_pulse(pulse)?;
        let (src, _dst) = parse_peaks(ctx.source_peak_nits, ctx.target_peak_nits)?;
        let in_scale = src.nits() / self.diffuse_white().nits();
        Ok(PreparedMapper::Streaming(Box::new(
            ToneMapStripExecutor::in_only(*self, in_scale),
        )))
    }

    fn name(&self) -> &'static str {
        "filmic-spline"
    }

    fn working_primaries_for(&self, _target: Primaries) -> Primaries {
        self.primaries()
    }

    fn baked_peaks(&self) -> Option<(f32, f32)> {
        None
    }
}

impl ToneMapper for FilmicSplinePipelineManaged {
    fn requirements(&self) -> Requirements {
        Requirements::SOURCE_PEAK_ONLY
    }

    fn prepare(
        &self,
        ctx: &ToneMapContext,
        pulse: Option<&dyn Pulse>,
    ) -> Result<PreparedMapper, At<ConvertError>> {
        check_pulse(pulse)?;
        let (src, _dst) = parse_peaks(ctx.source_peak_nits, ctx.target_peak_nits)?;
        let dw = self.diffuse_white.nits();
        let peak_ratio = (src.nits() / dw / 0.1845).max(1.0);
        let white_ev = log2f(peak_ratio).max(1.0);
        let cfg = self.config.with_white_point_source(white_ev);
        let curve = FilmicSpline::new(&cfg)
            .with_primaries(self.primaries)
            .with_diffuse_white(self.diffuse_white);
        let in_scale = src.nits() / dw;
        Ok(PreparedMapper::Streaming(Box::new(
            ToneMapStripExecutor::in_only(curve, in_scale),
        )))
    }

    fn name(&self) -> &'static str {
        "filmic-spline"
    }

    fn working_primaries_for(&self, _target: Primaries) -> Primaries {
        self.primaries
    }

    fn baked_peaks(&self) -> Option<(f32, f32)> {
        None
    }
}

// ============================================================================
// ToneMapCurve & AnchoredCurve (scene-referred, custom DiffuseWhite)
// ============================================================================

/// A [`ToneMapCurve`] anchored to an explicit [`DiffuseWhite`] for
/// [`zenpixels_convert::ToneMapper`] composition.
///
/// Construct via [`ToneMapCurve::with_diffuse_white`] or [`AnchoredCurve::new`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnchoredCurve {
    curve: ToneMapCurve,
    diffuse_white: DiffuseWhite,
}

impl AnchoredCurve {
    /// Pair a scene-referred [`ToneMapCurve`] with a [`DiffuseWhite`] anchor.
    #[inline]
    #[must_use]
    pub const fn new(curve: ToneMapCurve, diffuse_white: DiffuseWhite) -> Self {
        Self {
            curve,
            diffuse_white,
        }
    }

    /// The underlying scene-referred [`ToneMapCurve`].
    #[inline]
    #[must_use]
    pub const fn curve(&self) -> ToneMapCurve {
        self.curve
    }

    /// The scene-referred [`DiffuseWhite`] anchor (`1.0` in curve coordinates).
    #[inline]
    #[must_use]
    pub const fn diffuse_white(&self) -> DiffuseWhite {
        self.diffuse_white
    }
}

impl ToneMap for AnchoredCurve {
    #[inline]
    fn map_rgb(&self, rgb: [f32; 3]) -> [f32; 3] {
        self.curve.map_rgb(rgb)
    }

    #[inline]
    fn map_strip(&self, strip: &mut [[f32; 3]]) {
        self.curve.map_strip(strip);
    }
}

#[inline]
fn curve_name(curve: ToneMapCurve) -> &'static str {
    match curve {
        ToneMapCurve::Narkowicz => "narkowicz",
        ToneMapCurve::HableFilmic => "hable-filmic",
        ToneMapCurve::AcesAp1 => "aces-ap1",
        ToneMapCurve::Agx(AgxLook::Default) => "agx-default",
        ToneMapCurve::Agx(AgxLook::Punchy) => "agx-punchy",
        ToneMapCurve::Agx(AgxLook::Golden) => "agx-golden",
        #[cfg(feature = "custom-agx")]
        ToneMapCurve::Agx(AgxLook::Custom(_)) => "agx-custom",
        ToneMapCurve::Clamp => "clamp",
    }
}

#[inline]
fn curve_working_primaries(curve: ToneMapCurve) -> Primaries {
    match curve {
        ToneMapCurve::AcesAp1 | ToneMapCurve::Agx(_) => Primaries::Bt709,
        _ => Primaries::Bt2020,
    }
}

impl ToneMapper for ToneMapCurve {
    fn requirements(&self) -> Requirements {
        Requirements::NONE
    }

    fn prepare(
        &self,
        ctx: &ToneMapContext,
        pulse: Option<&dyn Pulse>,
    ) -> Result<PreparedMapper, At<ConvertError>> {
        self.with_diffuse_white(DiffuseWhite::BT2408)
            .prepare(ctx, pulse)
    }

    fn name(&self) -> &'static str {
        curve_name(*self)
    }

    fn working_primaries_for(&self, _target: Primaries) -> Primaries {
        curve_working_primaries(*self)
    }

    fn baked_peaks(&self) -> Option<(f32, f32)> {
        None
    }
}

impl ToneMapper for AnchoredCurve {
    fn requirements(&self) -> Requirements {
        Requirements::NONE
    }

    fn prepare(
        &self,
        ctx: &ToneMapContext,
        pulse: Option<&dyn Pulse>,
    ) -> Result<PreparedMapper, At<ConvertError>> {
        check_pulse(pulse)?;
        let (src, _dst) = parse_peaks(ctx.source_peak_nits, ctx.target_peak_nits)?;
        let in_scale = src.nits() / self.diffuse_white.nits();
        Ok(PreparedMapper::Streaming(Box::new(
            ToneMapStripExecutor::in_only(self.curve, in_scale),
        )))
    }

    fn name(&self) -> &'static str {
        curve_name(self.curve)
    }

    fn working_primaries_for(&self, _target: Primaries) -> Primaries {
        curve_working_primaries(self.curve)
    }

    fn baked_peaks(&self) -> Option<(f32, f32)> {
        None
    }
}

// ============================================================================
// HAGC & RWTMO (`hagc` feature, HDR-reference-white-normalized)
// ============================================================================

#[cfg(feature = "hagc")]
impl ToneMapper for crate::hagc::Rwtmo {
    fn requirements(&self) -> Requirements {
        Requirements::NONE
    }

    fn prepare(
        &self,
        ctx: &ToneMapContext,
        pulse: Option<&dyn Pulse>,
    ) -> Result<PreparedMapper, At<ConvertError>> {
        check_pulse(pulse)?;
        let (src, _dst) = parse_peaks(ctx.source_peak_nits, ctx.target_peak_nits)?;
        let white = self.reference_white().nits();
        let in_scale = src.nits() / white;
        let out_scale = 1.0 / crate::math::exp2f(self.target_headroom());
        Ok(PreparedMapper::Streaming(Box::new(
            ToneMapStripExecutor::scaled(self.clone(), in_scale, out_scale),
        )))
    }

    fn name(&self) -> &'static str {
        "rwtmo"
    }

    fn working_primaries_for(&self, _target: Primaries) -> Primaries {
        Primaries::Bt2020
    }

    fn baked_peaks(&self) -> Option<(f32, f32)> {
        let white = self.reference_white().nits();
        Some((
            white * crate::math::exp2f(self.content_headroom()),
            white * crate::math::exp2f(self.target_headroom()),
        ))
    }
}

#[cfg(feature = "hagc")]
impl ToneMapper for crate::hagc::RwtmoPipelineManaged {
    fn requirements(&self) -> Requirements {
        Requirements::SOURCE_PEAK_ONLY
    }

    fn prepare(
        &self,
        ctx: &ToneMapContext,
        pulse: Option<&dyn Pulse>,
    ) -> Result<PreparedMapper, At<ConvertError>> {
        check_pulse(pulse)?;
        let (src, dst) = parse_peaks(ctx.source_peak_nits, ctx.target_peak_nits)?;
        let white = self.diffuse_white().nits();
        let target_stops = log2f((dst.nits() / white).max(1.0)).clamp(0.0, 6.0);
        let curve = crate::hagc::Rwtmo::from_nits(src, self.diffuse_white(), target_stops)
            .map_err(|_| whereat::at!(ConvertError::ToneMapperFailed))?;
        let in_scale = src.nits() / white;
        let out_scale = 1.0 / crate::math::exp2f(target_stops);
        Ok(PreparedMapper::Streaming(Box::new(
            ToneMapStripExecutor::scaled(curve, in_scale, out_scale),
        )))
    }

    fn name(&self) -> &'static str {
        "rwtmo"
    }

    fn working_primaries_for(&self, _target: Primaries) -> Primaries {
        Primaries::Bt2020
    }

    fn baked_peaks(&self) -> Option<(f32, f32)> {
        None
    }
}

#[cfg(feature = "hagc")]
impl ToneMapper for crate::hagc::Metadata {
    fn requirements(&self) -> Requirements {
        Requirements::SOURCE_PEAK_ONLY
    }

    fn prepare(
        &self,
        ctx: &ToneMapContext,
        pulse: Option<&dyn Pulse>,
    ) -> Result<PreparedMapper, At<ConvertError>> {
        check_pulse(pulse)?;
        if self.chromaticities().to_primaries().is_none() {
            return Err(whereat::at!(ConvertError::ToneMapperFailed));
        }
        let (src, dst) = parse_peaks(ctx.source_peak_nits, ctx.target_peak_nits)?;
        let white = self.hdr_reference_white().nits();
        let target_stops = log2f((dst.nits() / white).max(1.0)).clamp(0.0, 6.0);
        let in_scale = src.nits() / white;
        let out_scale = 1.0 / crate::math::exp2f(target_stops);
        // When an HAGC tag carries only a reference white (tone_map_enabled == false),
        // fall back to RWTMO using its reference white rather than emitting unmapped HDR.
        if !self.tone_map_enabled() {
            let curve =
                crate::hagc::Rwtmo::from_nits(src, self.hdr_reference_white(), target_stops)
                    .map_err(|_| whereat::at!(ConvertError::ToneMapperFailed))?;
            return Ok(PreparedMapper::Streaming(Box::new(
                ToneMapStripExecutor::scaled(curve, in_scale, out_scale),
            )));
        }
        let compiled = self.compile(target_stops);
        Ok(PreparedMapper::Streaming(Box::new(
            ToneMapStripExecutor::scaled(compiled, in_scale, out_scale),
        )))
    }

    fn name(&self) -> &'static str {
        "hagc"
    }

    fn working_primaries_for(&self, _target: Primaries) -> Primaries {
        self.chromaticities()
            .to_primaries()
            .unwrap_or(Primaries::Bt2020)
    }

    fn baked_peaks(&self) -> Option<(f32, f32)> {
        None
    }
}

#[cfg(feature = "hagc")]
impl ToneMapper for crate::hagc::HagcToneMap {
    fn requirements(&self) -> Requirements {
        Requirements::NONE
    }

    fn prepare(
        &self,
        ctx: &ToneMapContext,
        pulse: Option<&dyn Pulse>,
    ) -> Result<PreparedMapper, At<ConvertError>> {
        check_pulse(pulse)?;
        if self.chromaticities().to_primaries().is_none() {
            return Err(whereat::at!(ConvertError::ToneMapperFailed));
        }
        let (src, _dst) = parse_peaks(ctx.source_peak_nits, ctx.target_peak_nits)?;
        let white = self.reference_white().nits();
        let in_scale = src.nits() / white;
        let out_scale = 1.0 / crate::math::exp2f(self.target_headroom());
        Ok(PreparedMapper::Streaming(Box::new(
            ToneMapStripExecutor::scaled(self.clone(), in_scale, out_scale),
        )))
    }

    fn name(&self) -> &'static str {
        "hagc"
    }

    fn working_primaries_for(&self, _target: Primaries) -> Primaries {
        self.chromaticities()
            .to_primaries()
            .unwrap_or(Primaries::Bt2020)
    }

    fn baked_peaks(&self) -> Option<(f32, f32)> {
        let white = self.reference_white().nits();
        Some((
            white * crate::math::exp2f(self.baseline_headroom()),
            white * crate::math::exp2f(self.target_headroom()),
        ))
    }
}
