//! Scene-referred tone mapping curves and [`ToneMapCurve`] dispatch.
//!
//! All [`ToneMapCurve`] variants operate in **scene-linear** light anchored to
//! diffuse white (`1.0 = diffuse white`, `0.18 = 18% mid-grey`) and output
//! display-linear RGB in `[0, 1]`. Apply an OETF (sRGB, BT.709, …) afterwards
//! for display-encoded output, or plug into `zenpixels-convert` via
//! [`ToneMapCurve`] (default [`DiffuseWhite::BT2408`]) or
//! [`ToneMapCurve::with_diffuse_white`] for custom diffuse white.
//!
//! Peak-normalized broadcast and display curves live on their own typed structs:
//! [`Bt2408`] (alias [`Bt2390`](crate::Bt2390)),
//! [`Bt2446B`](crate::Bt2446B), [`Bt2446C`](crate::Bt2446C),
//! [`Mobius`](crate::Mobius), and [`FilmicSpline`](crate::FilmicSpline).

use zenpixels::{DiffuseWhite, Nits};

use crate::{AnchoredCurve, Bt2408, ToneMap};

/// Clamp tone map: clamps to `[0, 1]`.
#[inline]
pub(crate) fn clamp_tonemap(x: f32) -> f32 {
    if x.is_nan() { 0.0 } else { x.clamp(0.0, 1.0) }
}

// ============================================================================
// Filmic curves
// ============================================================================

/// Narkowicz ACES-inspired filmic S-curve.
///
/// Cheap scene-linear approximation of ACES RRT+ODT. Verified bit-exact
/// against Krzysztof Narkowicz's published formula (see
/// `tests/cross_reference.rs::narkowicz_matches_reference`).
///
/// # Input domain
///
/// **The curve expects pre-exposed scene-linear input** where:
/// - Scene mid-grey (18% grey) sits at `x ≈ 0.18` → SDR output `≈ 0.267`
/// - Scene white sits at `x ≈ 1.0` → output `≈ 0.804`
/// - Specular highlights at `x ≈ 2.0` → output `≈ 0.915`
/// - `x ≥ ~10` saturates to `1.0`
///
/// For an HDR buffer anchored `1.0 = diffuse_white` (e.g. 203 nits per
/// BT.2408 / Ultra HDR / HEIC, or a custom [`DiffuseWhite`]), pass the buffer
/// directly unscaled. Prefer [`Bt2408`] or
/// [`Bt2446B`](crate::Bt2446B) when targeting broadcast / camera-ISP-graded SDR.
///
/// Reference: Krzysztof Narkowicz, "ACES Filmic Tone Mapping Curve"
/// <https://knarkowicz.wordpress.com/2016/01/06/aces-filmic-tone-mapping-curve/>
#[inline]
pub fn filmic_narkowicz(x: f32) -> f32 {
    if x.is_nan() || x <= 0.0 {
        return 0.0;
    }
    if x > 65536.0 {
        return 1.0;
    }
    let a = 2.51_f32;
    let b = 0.03_f32;
    let c = 2.43_f32;
    let d = 0.59_f32;
    let e = 0.14_f32;
    let num = x * (a * x + b);
    let den = x * (c * x + d) + e;
    (num / den).clamp(0.0, 1.0)
}

/// Hable filmic tone mapping (John Hable, GDC 2010).
///
/// Clamps negative wide-gamut inputs to `0.0` (avoiding the rational
/// denominator poles at `v ≈ -0.0623` and `-1.604`) and caps extreme inputs
/// so `x²` cannot overflow to `NaN`.
pub fn hable_filmic(v: f32) -> f32 {
    #[inline(always)]
    const fn partial(x: f32) -> f32 {
        const A: f32 = 0.15;
        const B: f32 = 0.50;
        const C: f32 = 0.10;
        const D: f32 = 0.20;
        const E: f32 = 0.02;
        const F: f32 = 0.30;
        ((x * (A * x + C * B) + D * E) / (x * (A * x + B) + D * F)) - E / F
    }
    const EXPOSURE_BIAS: f32 = 2.0;
    const W: f32 = 11.2;
    const W_SCALE: f32 = 1.0 / partial(W);
    const HABLE_X_MAX: f32 = 65536.0;
    if v.is_nan() || v <= 0.0 {
        return 0.0;
    }
    let vc = v.min(HABLE_X_MAX);
    (partial(vc * EXPOSURE_BIAS) * W_SCALE).min(1.0)
}

/// Magnitude cap on the ACES AP1 intermediates inside [`aces_ap1`] (2⁶⁰).
const ACES_AP1_LIMIT: f32 = 1_152_921_504_606_846_976.0;

/// ACES AP1 filmic tone mapping (Krzysztof Narkowicz fit, RRT+ODT).
///
/// Expects linear BT.709 / sRGB primaries.
///
/// **Near-black negativity:** The RRT's `−0.000090537` offset causes
/// output to go slightly negative (≈ −2.7e-4) at very low input (< 0.002).
/// Clamp to 0 if your pipeline requires strictly non-negative output.
#[allow(clippy::excessive_precision)]
pub fn aces_ap1(rgb: [f32; 3]) -> [f32; 3] {
    let a = (0.59719 * rgb[0] + 0.35458 * rgb[1] + 0.04823 * rgb[2])
        .clamp(-ACES_AP1_LIMIT, ACES_AP1_LIMIT);
    let b = (0.07600 * rgb[0] + 0.90834 * rgb[1] + 0.01566 * rgb[2])
        .clamp(-ACES_AP1_LIMIT, ACES_AP1_LIMIT);
    let c = (0.02840 * rgb[0] + 0.13383 * rgb[1] + 0.83777 * rgb[2])
        .clamp(-ACES_AP1_LIMIT, ACES_AP1_LIMIT);
    let ra = a * (a + 0.0245786) - 0.000090537;
    let rb = a * (a * 0.983729 + 0.4329510) + 0.238081;
    let ga = b * (b + 0.0245786) - 0.000090537;
    let gb = b * (b * 0.983729 + 0.4329510) + 0.238081;
    let ba = c * (c + 0.0245786) - 0.000090537;
    let bb = c * (c * 0.983729 + 0.4329510) + 0.238081;
    let mr = ra / rb;
    let mg = ga / gb;
    let mb = ba / bb;
    [
        (1.60475 * mr - 0.53108 * mg - 0.07367 * mb).min(1.0),
        (-0.10208 * mr + 1.10813 * mg - 0.00605 * mb).min(1.0),
        (-0.00327 * mr - 0.07276 * mg + 1.07602 * mb).min(1.0),
    ]
}

// ============================================================================
// AgX
// ============================================================================

/// AgX look applied between the contrast curve and display encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum AgxLook {
    /// Default AgX (no look applied).
    Default,
    /// Punchy: increased saturation (1.4x).
    Punchy,
    /// Golden: warm tone with reduced blue.
    Golden,
    /// User-defined slope, offset, power, and saturation per RGB channel.
    #[cfg(feature = "custom-agx")]
    Custom(crate::AgxCustomLook),
}

/// AgX tone mapping (Blender).
///
/// Expects linear BT.709 / sRGB primaries. Operates in a log2 domain with a
/// polynomial contrast curve and an inset/outset matrix pair, then applies the
/// `2.2` display EOTF so the output is **display-linear** RGB in `[0, 1]`
/// matching [`ToneMap`]. Negative channels clamp to `0.0`.
///
/// Delegates to [`ToneMapCurve::Agx`] so scalar and SIMD strip evaluation stay
/// bit-exact.
#[inline]
pub fn agx_tonemap(rgb: [f32; 3], look: AgxLook) -> [f32; 3] {
    ToneMapCurve::Agx(look).map_rgb(rgb)
}

// ============================================================================
// BT.2390-12 §5.4.1 PQ-domain EETF (scalar luminance helper)
// ============================================================================

/// ITU-R BT.2390-12 §5.4.1 PQ-domain EETF (linear cd/m² in → linear cd/m² out).
///
/// Maps linear luminance `nits` from `[0, source_peak]` to `[0, target_peak]`
/// using the reference ST.2084 PQ-domain Hermite spline EETF.
///
/// Delegates to [`Bt2408::map_nits`] so scalar and strip evaluation stay
/// bit-exact. For RGB pixels with chromaticity-preserving `ICtCp`, `MaxRgb`,
/// `Yrgb`, or `Rgb` application spaces, use [`Bt2408`].
#[inline]
pub fn bt2390_tonemap(nits: f32, source_peak: Nits, target_peak: Nits) -> f32 {
    Bt2408::new(source_peak, target_peak).map_nits(nits)
}

/// ITU-R BT.2390-12 §5.4.1 PQ-domain EETF with optional target display black
/// level (`display_min` in cd/m²).
///
/// Delegates to [`Bt2408::map_nits`] so scalar and strip evaluation stay
/// bit-exact.
#[inline]
pub fn bt2390_tonemap_ext(
    nits: f32,
    source_peak: Nits,
    target_peak: Nits,
    display_min: Option<Nits>,
) -> f32 {
    let mut tm = Bt2408::new(source_peak, target_peak);
    if let Some(min_nits) = display_min {
        tm = tm.with_display_min(min_nits);
    }
    tm.map_nits(nits)
}

// ============================================================================
// Unified scene-referred dispatch enum
// ============================================================================

/// Stateless scene-referred tone mapping curves.
///
/// Every variant expects **scene-linear** RGB anchored to diffuse white
/// (`1.0 = diffuse white`, `0.18 = 18% mid-grey`) and outputs display-linear
/// RGB in `[0, 1]`.
///
/// When plugged directly into `zenpixels-convert::ConvertPolicy::with_tone_mapper`,
/// `ToneMapCurve` defaults to [`DiffuseWhite::BT2408`] (`203 cd/m²`). Call
/// [`ToneMapCurve::with_diffuse_white`] to anchor to any custom [`DiffuseWhite`]
/// (e.g. `80 cd/m²` sRGB or `100 cd/m²`).
///
/// Peak-normalized display/broadcast curves live on their own typed structs:
/// [`Bt2408`] (alias [`Bt2390`](crate::Bt2390)), [`Bt2446B`](crate::Bt2446B),
/// [`Bt2446C`](crate::Bt2446C), [`Mobius`](crate::Mobius), and
/// [`FilmicSpline`](crate::FilmicSpline).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ToneMapCurve {
    /// Narkowicz filmic (ACES-inspired S-curve).
    Narkowicz,
    /// Hable filmic (GDC 2010).
    HableFilmic,
    /// ACES AP1 RRT+ODT fit (linear BT.709 primaries).
    AcesAp1,
    /// AgX (Blender, linear BT.709 primaries) with a look.
    Agx(AgxLook),
    /// Clamp to `[0, 1]`.
    Clamp,
}

impl ToneMapCurve {
    /// Anchor this scene-referred curve to a custom [`DiffuseWhite`] when used
    /// as a [`zenpixels_convert::ToneMapper`].
    ///
    /// By default `ToneMapCurve` uses [`DiffuseWhite::BT2408`] (`203 cd/m²`).
    #[inline]
    #[must_use]
    pub const fn with_diffuse_white(self, diffuse_white: DiffuseWhite) -> AnchoredCurve {
        AnchoredCurve::new(self, diffuse_white)
    }
}

impl ToneMap for ToneMapCurve {
    #[inline]
    fn map_rgb(&self, rgb: [f32; 3]) -> [f32; 3] {
        let mut px = [rgb];
        self.map_strip(&mut px);
        px[0]
    }

    #[inline]
    fn map_strip(&self, strip: &mut [[f32; 3]]) {
        match *self {
            ToneMapCurve::Narkowicz => crate::simd::narkowicz_strip(strip),
            ToneMapCurve::HableFilmic => crate::simd::hable_strip(strip),
            ToneMapCurve::AcesAp1 => crate::simd::aces_ap1_strip(strip),
            ToneMapCurve::Agx(look) => crate::simd::agx_strip(strip, look),
            ToneMapCurve::Clamp => {
                for px in strip.iter_mut() {
                    px[0] = clamp_tonemap(px[0]);
                    px[1] = clamp_tonemap(px[1]);
                    px[2] = clamp_tonemap(px[2]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nits(v: f32) -> Nits {
        Nits::new_positive_or_panic(v)
    }

    #[test]
    fn clamp_fixed_points() {
        assert_eq!(clamp_tonemap(-1.0), 0.0);
        assert_eq!(clamp_tonemap(0.5), 0.5);
        assert_eq!(clamp_tonemap(2.0), 1.0);
        assert_eq!(clamp_tonemap(f32::NAN), 0.0);
    }

    #[test]
    fn narkowicz_black_and_saturation() {
        assert!(filmic_narkowicz(0.0).abs() < 1e-6);
        assert!((filmic_narkowicz(100.0) - 1.0).abs() < 0.01);
        assert_eq!(filmic_narkowicz(f32::NAN), 0.0);
    }

    #[test]
    fn narkowicz_input_domain_pins() {
        let y_grey = filmic_narkowicz(0.18);
        assert!((y_grey - 0.2669).abs() < 0.001, "x=0.18 -> {y_grey}");
        let y_white = filmic_narkowicz(1.0);
        assert!((y_white - 0.8038).abs() < 0.001, "x=1.0 -> {y_white}");
        let y_highlight = filmic_narkowicz(2.0);
        assert!(
            (y_highlight - 0.9148).abs() < 0.001,
            "x=2.0 -> {y_highlight}"
        );
        assert!(filmic_narkowicz(0.05) < 0.10);
        assert!(filmic_narkowicz(0.50) > 0.55);
    }

    #[test]
    fn aces_ap1_extreme_input_is_finite() {
        let inputs: [[f32; 3]; 6] = [
            [-3.110_601e19, -7.670_192_6e15, -7.664_949_5e15],
            [-3.112_891_8e19, 5.822_56e-39, 4.035_7e-41],
            [f32::MAX, f32::MAX, f32::MAX],
            [-f32::MAX, -f32::MAX, -f32::MAX],
            [f32::MAX, -f32::MAX, 0.0],
            [0.0, 1.0e20, -1.0e20],
        ];
        for &rgb in &inputs {
            let out = aces_ap1(rgb);
            assert!(
                out.iter().all(|v| v.is_finite()),
                "aces_ap1({rgb:?}) = {out:?}"
            );
        }
        let hi = aces_ap1([1.0e6, 1.0e6, 1.0e6]);
        let hi2 = aces_ap1([1.0e12, 1.0e12, 1.0e12]);
        assert_eq!(hi, hi2, "saturated tail must be flat: {hi:?} vs {hi2:?}");
    }

    #[test]
    fn aces_ap1_zero_to_zero() {
        let out = aces_ap1([0.0, 0.0, 0.0]);
        for c in out {
            assert!(c.abs() < 1e-3, "aces_ap1 of black should be ~0, got {c}");
        }
    }

    #[test]
    fn agx_default_clamps_to_unit_and_linear_midgrey() {
        for &look in &[AgxLook::Default, AgxLook::Punchy, AgxLook::Golden] {
            let out = agx_tonemap([4.0, 2.0, 0.5], look);
            for c in out {
                assert!((0.0..=1.0).contains(&c), "agx out of range: {c}");
            }
        }
        let mid = agx_tonemap([0.18, 0.18, 0.18], AgxLook::Default);
        assert!(
            (mid[0] - 0.2145).abs() < 0.02,
            "AgX 18% grey should be linear ~0.215, got {mid:?}"
        );
        let neg = agx_tonemap([-4.0, 0.0, 0.0], AgxLook::Default);
        assert!(neg[0] < 1e-5, "AgX negative channel folded bright: {neg:?}");
    }

    #[test]
    fn bt2390_passthrough_peak_and_min_lum() {
        let y = bt2390_tonemap(50.0, nits(100.0), nits(1000.0));
        assert!((y - 50.0).abs() < 1e-6);

        let peak = bt2390_tonemap(1000.0, nits(1000.0), nits(100.0));
        assert!((peak - 100.0).abs() < 0.5, "peak={peak}");

        let low = bt2390_tonemap(10.0, nits(1000.0), nits(100.0));
        assert!((low - 10.0).abs() < 0.05, "low={low}");

        let plain = bt2390_tonemap(0.05, nits(1000.0), nits(100.0));
        let lifted = bt2390_tonemap_ext(0.05, nits(1000.0), nits(100.0), Some(nits(0.5)));
        assert!(lifted > plain, "plain={plain}, lifted={lifted}");

        let hi_plain = bt2390_tonemap(990.0, nits(1000.0), nits(100.0));
        let hi_lifted = bt2390_tonemap_ext(990.0, nits(1000.0), nits(100.0), Some(nits(0.05)));
        assert!((hi_plain - hi_lifted).abs() / hi_plain < 0.02);
    }

    #[test]
    fn map_row_and_map_into_preserve_alpha() {
        let mut row = [0.5_f32, 0.5, 0.5, 0.42, 1.0, 2.0, 3.0, 0.77];
        ToneMapCurve::Narkowicz.map_row(&mut row, 4);
        assert_eq!(row[3].to_bits(), 0.42_f32.to_bits());
        assert_eq!(row[7].to_bits(), 0.77_f32.to_bits());

        let src = [0.5_f32, 0.5, 0.5, 0.42];
        let mut dst = [0.0_f32; 4];
        ToneMapCurve::Narkowicz.map_into(&src, &mut dst, 4);
        assert_eq!(dst[3].to_bits(), 0.42_f32.to_bits());
        assert!(dst[0] > 0.0 && dst[0] < 1.0);
    }

    #[test]
    fn all_variants_dispatch() {
        let rgb = [1.5_f32, 2.5, 0.8];
        let curves = [
            ToneMapCurve::Narkowicz,
            ToneMapCurve::HableFilmic,
            ToneMapCurve::AcesAp1,
            ToneMapCurve::Agx(AgxLook::Punchy),
            ToneMapCurve::Clamp,
        ];
        for c in curves {
            let out = c.map_rgb(rgb);
            for v in out {
                assert!(v.is_finite(), "curve {c:?} produced non-finite {v}");
                assert!((0.0..=1.0).contains(&v), "curve {c:?} out of [0,1]: {v}");
            }
        }
    }

    #[test]
    fn hable_negative_poles_stay_finite() {
        for v in [-2.0_f32, -1.6043356, -0.062331103, -0.0623, 0.0, 1e20] {
            let y = hable_filmic(v);
            assert!(y.is_finite() && (0.0..=1.0).contains(&y), "hable({v})={y}");
        }
        let mut hable_strip = [[-0.062331103_f32, -2.0, 1e20]; 9];
        ToneMapCurve::HableFilmic.map_strip(&mut hable_strip);
        for px in &hable_strip {
            assert_eq!(px[0], 0.0);
            assert_eq!(px[1], 0.0);
            assert!((px[2] - 1.0).abs() < 1e-6);
        }
    }
}
