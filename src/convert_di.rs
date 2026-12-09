//! [`zenpixels_convert::ToneMapper`] and [`StripMapper`] implementations for
//! zentone's tone-mapping curves.
//!
//! Enables plugging any zentone curve directly into
//! [`zenpixels_convert::ConvertPolicy::with_tone_mapper`] so
//! [`RowPlan`](zenpixels_convert::RowPlan) and
//! [`PixelPlan`](zenpixels_convert::PixelPlan) handle arbitrary pixel formats,
//! bit depths (`u8`, `u10`/`u12`/`u16`, `f16`, `f32`), channel layouts,
//! alpha modes, transfer functions (PQ, HLG, sRGB, Gamma, ICC), primary
//! conversions, peak measurement, and gamut compression automatically.
//!
//! # Examples
//!
//! ```
//! # #[cfg(feature = "std")]
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use std::sync::Arc;
//! use zenpixels::{DiffuseWhite, Nits, PixelFormat};
//! use zenpixels_convert::{ConvertPolicy, RowPlan};
//! use zentone::{AgxLook, Bt2408Tonemapper, ToneMapCurve};
//!
//! // Pipeline-managed peak luminance (measured or declared via PixelPlan / RowPlan):
//! let policy = ConvertPolicy::display_sdr(
//!     DiffuseWhite::BT2408,
//!     Nits::new_positive_or_panic(203.0),
//! )
//! .with_tone_mapper(Arc::new(Bt2408Tonemapper::pipeline_managed()));
//! let _plan = RowPlan::build(
//!     PixelFormat::RGB16_BT2100_PQ,
//!     PixelFormat::RGB8_SRGB,
//!     &policy,
//!     Some(Nits::new_positive_or_panic(1000.0)),
//! )?;
//!
//! // Or any scene-referred curve (AgX, ACES AP1, Hable, Narkowicz, FilmicSpline):
//! let _agx_policy = ConvertPolicy::display_sdr(
//!     DiffuseWhite::BT2408,
//!     Nits::new_positive_or_panic(203.0),
//! )
//! .with_tone_mapper(Arc::new(ToneMapCurve::Agx(AgxLook::Default)));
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
use zenpixels::Primaries;
use zenpixels_convert::{
    ConvertError, PreparedMapper, Requirements, StripMapper, ToneMapContext, ToneMapper,
};

use crate::{
    AgxLook, Bt2408Tonemapper, Bt2446B, Bt2446C, CompiledFilmicSpline, EetfSpace, LUMA_BT709,
    LUMA_BT2020, LUMA_P3, ToneMap, ToneMapCurve,
};

/// Reference SDR diffuse white in cd/m² per ITU-R BT.2408 (used to convert
/// peak-normalized `zenpixels-convert` strips into scene-referred curve units).
const HDR_REF_WHITE_NITS: f32 = 203.0;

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
fn validate_peaks(src_peak_nits: f32, target_peak_nits: f32) -> Result<(), At<ConvertError>> {
    if !src_peak_nits.is_finite()
        || !target_peak_nits.is_finite()
        || src_peak_nits < 1e-3
        || target_peak_nits < 1e-3
    {
        return Err(whereat::at!(ConvertError::ToneMapperFailed));
    }
    Ok(())
}

#[inline]
fn primaries_for_luma(luma: [f32; 3]) -> Primaries {
    if luma == LUMA_BT709 {
        Primaries::Bt709
    } else if luma == LUMA_P3 {
        Primaries::DisplayP3
    } else {
        Primaries::Bt2020
    }
}

#[inline]
fn luma_for_primaries(primaries: Primaries) -> [f32; 3] {
    match primaries {
        Primaries::Bt709 => LUMA_BT709,
        Primaries::DisplayP3 => LUMA_P3,
        _ => LUMA_BT2020,
    }
}

/// Generic `StripMapper` executor wrapping any concrete [`ToneMap`] with an
/// optional pre-curve scale factor (`1.0` for peak-normalized ITU curves;
/// `ctx.source_peak_nits / 203.0` for scene-referred curves).
#[derive(Debug)]
struct ToneMapStripExecutor<T> {
    curve: T,
    in_scale: f32,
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
        if !core::ptr::eq(input.as_ptr(), output.as_ptr()) {
            output.copy_from_slice(input);
        }
        if (self.in_scale - 1.0).abs() > 1e-6 {
            for v in output.iter_mut() {
                *v *= self.in_scale;
            }
        }
        let (strip, _) = output.as_chunks_mut::<3>();
        self.curve.map_strip_simd(strip);
    }
}

// ============================================================================
// Bt2408Tonemapper (baked & pipeline-managed)
// ============================================================================

/// Pipeline-managed [`Bt2408Tonemapper`] descriptor whose HDR/SDR peak
/// luminances are supplied by [`zenpixels_convert::RowPlan`] or
/// [`zenpixels_convert::PixelPlan`] at [`ToneMapper::prepare`] time.
///
/// Construct via [`Bt2408Tonemapper::pipeline_managed`] (default `Yrgb`) or
/// [`Bt2408Tonemapper::pipeline_managed_with_space`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Bt2408PipelineManaged {
    space: EetfSpace,
}

impl Bt2408PipelineManaged {
    /// Selected EETF application space (`Yrgb`, `MaxRgb`, or `Ictcp`).
    #[inline]
    #[must_use]
    pub const fn space(&self) -> EetfSpace {
        self.space
    }
}

impl Bt2408Tonemapper {
    /// Construct a pipeline-managed BT.2408 descriptor ([`Bt2408PipelineManaged`])
    /// in `Yrgb` space whose peaks are supplied by `zenpixels-convert` at
    /// [`ToneMapper::prepare`] time.
    #[inline]
    #[must_use]
    pub const fn pipeline_managed() -> Bt2408PipelineManaged {
        Bt2408PipelineManaged {
            space: EetfSpace::Yrgb,
        }
    }

    /// Construct a pipeline-managed BT.2408 descriptor with an explicit
    /// [`EetfSpace`] (`Yrgb`, `MaxRgb`, or `Ictcp`).
    #[inline]
    #[must_use]
    pub const fn pipeline_managed_with_space(space: EetfSpace) -> Bt2408PipelineManaged {
        Bt2408PipelineManaged { space }
    }
}

impl ToneMapper for Bt2408Tonemapper {
    fn requirements(&self) -> Requirements {
        Requirements::NONE
    }

    fn prepare(
        &self,
        _ctx: &ToneMapContext,
        pulse: Option<&dyn Pulse>,
    ) -> Result<PreparedMapper, At<ConvertError>> {
        check_pulse(pulse)?;
        validate_peaks(self.content_max_nits(), self.display_max_nits())?;
        Ok(PreparedMapper::Streaming(Box::new(ToneMapStripExecutor {
            curve: self.clone(),
            in_scale: 1.0,
        })))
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
            EetfSpace::Yrgb => primaries_for_luma(self.luma()),
            EetfSpace::MaxRgb | EetfSpace::Ictcp | EetfSpace::Rgb => Primaries::Bt2020,
        }
    }

    fn baked_peaks(&self) -> Option<(f32, f32)> {
        Some((self.content_max_nits(), self.display_max_nits()))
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
        validate_peaks(ctx.source_peak_nits, ctx.target_peak_nits)?;
        let curve = match self.space {
            EetfSpace::Yrgb => Bt2408Tonemapper::with_luma(
                ctx.source_peak_nits,
                ctx.target_peak_nits,
                luma_for_primaries(ctx.working_primaries),
            ),
            EetfSpace::MaxRgb => {
                Bt2408Tonemapper::max_rgb(ctx.source_peak_nits, ctx.target_peak_nits)
            }
            EetfSpace::Ictcp => Bt2408Tonemapper::ictcp(ctx.source_peak_nits, ctx.target_peak_nits),
            EetfSpace::Rgb => Bt2408Tonemapper::rgb(ctx.source_peak_nits, ctx.target_peak_nits),
        };
        Ok(PreparedMapper::Streaming(Box::new(ToneMapStripExecutor {
            curve,
            in_scale: 1.0,
        })))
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
        Primaries::Bt2020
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
pub struct Bt2446BPipelineManaged;

impl Bt2446B {
    /// Construct a pipeline-managed BT.2446 Method B descriptor
    /// ([`Bt2446BPipelineManaged`]) whose peaks are supplied at
    /// [`ToneMapper::prepare`] time.
    #[inline]
    #[must_use]
    pub const fn pipeline_managed() -> Bt2446BPipelineManaged {
        Bt2446BPipelineManaged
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
        validate_peaks(self.hdr_peak_nits(), self.sdr_peak_nits())?;
        Ok(PreparedMapper::Streaming(Box::new(ToneMapStripExecutor {
            curve: self.clone(),
            in_scale: 1.0,
        })))
    }

    fn name(&self) -> &'static str {
        "bt2446b"
    }

    fn working_primaries_for(&self, _target: Primaries) -> Primaries {
        Primaries::Bt2020
    }

    fn baked_peaks(&self) -> Option<(f32, f32)> {
        Some((self.hdr_peak_nits(), self.sdr_peak_nits()))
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
        validate_peaks(ctx.source_peak_nits, ctx.target_peak_nits)?;
        Ok(PreparedMapper::Streaming(Box::new(ToneMapStripExecutor {
            curve: Bt2446B::new(ctx.source_peak_nits, ctx.target_peak_nits),
            in_scale: 1.0,
        })))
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
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Bt2446CPipelineManaged;

impl Bt2446C {
    /// Construct a pipeline-managed BT.2446 Method C descriptor
    /// ([`Bt2446CPipelineManaged`]) whose peaks are supplied at
    /// [`ToneMapper::prepare`] time.
    #[inline]
    #[must_use]
    pub const fn pipeline_managed() -> Bt2446CPipelineManaged {
        Bt2446CPipelineManaged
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
        validate_peaks(self.hdr_peak_nits(), self.sdr_peak_nits())?;
        Ok(PreparedMapper::Streaming(Box::new(ToneMapStripExecutor {
            curve: self.clone(),
            in_scale: 1.0,
        })))
    }

    fn name(&self) -> &'static str {
        "bt2446c"
    }

    fn working_primaries_for(&self, _target: Primaries) -> Primaries {
        Primaries::Bt2020
    }

    fn baked_peaks(&self) -> Option<(f32, f32)> {
        Some((self.hdr_peak_nits(), self.sdr_peak_nits()))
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
        validate_peaks(ctx.source_peak_nits, ctx.target_peak_nits)?;
        Ok(PreparedMapper::Streaming(Box::new(ToneMapStripExecutor {
            curve: Bt2446C::new(ctx.source_peak_nits, ctx.target_peak_nits),
            in_scale: 1.0,
        })))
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
// CompiledFilmicSpline (scene-referred, 1.0 = 203 nits)
// ============================================================================

impl ToneMapper for CompiledFilmicSpline {
    fn requirements(&self) -> Requirements {
        Requirements::NONE
    }

    fn prepare(
        &self,
        ctx: &ToneMapContext,
        pulse: Option<&dyn Pulse>,
    ) -> Result<PreparedMapper, At<ConvertError>> {
        check_pulse(pulse)?;
        validate_peaks(ctx.source_peak_nits, ctx.target_peak_nits)?;
        // `zenpixels-convert` delivers strips normalized so `1.0 = ctx.source_peak_nits`.
        // Rescale to scene-referred HDR Reference White (`1.0 = 203 nits`).
        let in_scale = ctx.source_peak_nits / HDR_REF_WHITE_NITS;
        Ok(PreparedMapper::Streaming(Box::new(ToneMapStripExecutor {
            curve: self.clone(),
            in_scale,
        })))
    }

    fn name(&self) -> &'static str {
        "filmic-spline"
    }

    fn working_primaries_for(&self, _target: Primaries) -> Primaries {
        primaries_for_luma(self.luma())
    }

    fn baked_peaks(&self) -> Option<(f32, f32)> {
        None
    }
}

// ============================================================================
// ToneMapCurve (stateless curves)
// ============================================================================

impl ToneMapper for ToneMapCurve {
    fn requirements(&self) -> Requirements {
        Requirements::NONE
    }

    fn prepare(
        &self,
        ctx: &ToneMapContext,
        pulse: Option<&dyn Pulse>,
    ) -> Result<PreparedMapper, At<ConvertError>> {
        check_pulse(pulse)?;
        validate_peaks(ctx.source_peak_nits, ctx.target_peak_nits)?;
        let in_scale = match *self {
            // `Bt2390 { source_peak, target_peak }` takes content-normalized
            // `[0, 1]` input (`1.0 = source_peak` nits), matching `baked_peaks()`.
            ToneMapCurve::Bt2390 { .. } => 1.0,
            _ => ctx.source_peak_nits / HDR_REF_WHITE_NITS,
        };
        Ok(PreparedMapper::Streaming(Box::new(ToneMapStripExecutor {
            curve: *self,
            in_scale,
        })))
    }

    fn name(&self) -> &'static str {
        match *self {
            ToneMapCurve::Narkowicz => "narkowicz",
            ToneMapCurve::HableFilmic => "hable-filmic",
            ToneMapCurve::AcesAp1 => "aces-ap1",
            ToneMapCurve::Bt2390 { .. } => "bt2390",
            ToneMapCurve::Agx(AgxLook::Default) => "agx-default",
            ToneMapCurve::Agx(AgxLook::Punchy) => "agx-punchy",
            ToneMapCurve::Agx(AgxLook::Golden) => "agx-golden",
            ToneMapCurve::Mobius { .. } => "mobius",
            ToneMapCurve::Clamp => "clamp",
        }
    }

    fn working_primaries_for(&self, _target: Primaries) -> Primaries {
        match *self {
            ToneMapCurve::AcesAp1 | ToneMapCurve::Agx(_) => Primaries::Bt709,
            _ => Primaries::Bt2020,
        }
    }

    fn baked_peaks(&self) -> Option<(f32, f32)> {
        match *self {
            ToneMapCurve::Bt2390 {
                source_peak,
                target_peak,
            } => Some((source_peak, target_peak)),
            _ => None,
        }
    }
}
