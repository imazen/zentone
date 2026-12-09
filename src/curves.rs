//! Classical tone mapping curves and unified [`ToneMapCurve`] dispatch.
//!
//! All functions here operate in scene-linear light. Output is clamped to
//! `[0, 1]` or `[0, ~1]` depending on the curve; apply an OETF (sRGB, BT.709,
//! …) afterwards for display-encoded output.

use crate::ToneMap;
use crate::math::{log2f, powf};

/// Clamp tone map: clamps to `[0, 1]`.
#[inline]
pub(crate) fn clamp_tonemap(x: f32) -> f32 {
    x.clamp(0.0, 1.0)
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
/// - Scene mid-grey (18 % grey) sits at `x ≈ 0.18` → SDR output `≈ 0.267`
/// - Scene white sits at `x ≈ 1.0` → output `≈ 0.804`
/// - Specular highlights at `x ≈ 2.0` → output `≈ 0.915`
/// - `x ≥ ~10` saturates to 1.0
///
/// The curve has saturation asymptote `a/c = 2.51/2.43 ≈ 1.033` (clamped
/// to 1.0). Inputs above ~10 are mapped near 1.0 with vanishing
/// distinction.
///
/// **For HDR→SDR rendering**, the caller MUST apply an exposure scale
/// that places scene mid-grey at `x ≈ 0.18`. Two common mistakes:
///
/// - Passing `hdr / source_peak_nits` (e.g. nits / 1000): under-exposes
///   the curve. A 50-nit mid-grey lands at `x = 0.05`, output `≈ 0.044`
///   — too dark.
/// - Passing `hdr * (diffuse_white_nits / target_peak_nits)` (e.g.
///   `* 2.03`): over-exposes the curve. A 50-nit mid-grey lands at
///   `x = 0.50`, output `≈ 0.62` — washed out.
///
/// For an HDR buffer anchored `1.0 = diffuse_white_nits` (203 nits per
/// ultrahdr / heic convention), the buffer can be passed **directly,
/// unscaled** — scene mid-grey is already at 0.18 (=36.5 nits / 203
/// nits) and diffuse white is at 1.0. The shootout in
/// `examples/hdr_tone_map_shootout_full.rs` multiplies by
/// `diffuse_white_nits / target_peak_nits = 2.03` before invoking
/// Narkowicz; this places scene mid-grey at `x ≈ 0.366` (output ≈
/// 0.51), which is too bright and is the over-exposed frame above.
///
/// # Look character
///
/// Narkowicz has a strong "filmic" shape: deep shadow toe + saturated
/// highlight shoulder + S-curve through the midtones. It does NOT match
/// producer-graded SDR (camera ISP / colorist-graded output), which is
/// typically more linear through the midtones. A 76-sample HDR→SDR
/// shootout against producer-graded SDR scored Narkowicz at ΔE2000 ≈
/// 22.4, well behind BT.2390 and BT.2446B. The curve is implemented
/// correctly; it just isn't a faithful target for ISP-graded content.
/// Prefer [`bt2390_tonemap`] or [`Bt2446B`](crate::Bt2446B) when the
/// SDR target is producer-graded camera output.
///
/// # Stability
///
/// At extreme values (`x > ~1e18`), `x²` overflows `f32` → `Inf/Inf =
/// NaN`. The early return for `x > 65536` (well past the 1.0 clamp
/// threshold) keeps the curve panic- and NaN-free across all inputs.
///
/// Reference: Krzysztof Narkowicz, "ACES Filmic Tone Mapping Curve"
/// <https://knarkowicz.wordpress.com/2016/01/06/aces-filmic-tone-mapping-curve/>
#[inline]
pub fn filmic_narkowicz(x: f32) -> f32 {
    // Asymptote: a/c = 2.51/2.43 ≈ 1.033 → clamped to 1.0.
    // At extreme values (>1e18), x² overflows f32 → Inf/Inf = NaN.
    // Early return for x > 65536 (well past the 1.0 clamp threshold).
    if x > 65536.0 {
        return 1.0;
    }
    if x <= 0.0 {
        return 0.0;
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
/// See the comment in the function body.
const ACES_AP1_LIMIT: f32 = 1_152_921_504_606_846_976.0;

/// ACES AP1 filmic tone mapping (Krzysztof Narkowicz fit, RRT+ODT).
///
/// **Near-black negativity:** The RRT's `−0.000090537` offset causes
/// output to go slightly negative (≈ −2.7e-4) at very low input (< 0.002).
/// This is inherent to the Narkowicz approximation. Clamp to 0 if your
/// pipeline requires non-negative output.
#[allow(clippy::excessive_precision)]
pub fn aces_ap1(rgb: [f32; 3]) -> [f32; 3] {
    // Cap the AP1 intermediates so the rational fit's `x²` terms cannot
    // overflow f32 (|x| ≳ 1.84e19 → +Inf, and the odd-signed output matrix
    // then emits -Inf; fuzz_curves crash zentone#24, input ≈ [-3.1e19, …]).
    // The fit converges to 1/0.983729 as |x| → ∞ with relative deviation
    // ~0.44/|x|, so at 2⁶⁰ the cap is below f32 resolution — bit-identical
    // output for every input that did not overflow before.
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

/// AgX look preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum AgxLook {
    /// Default AgX (no look applied).
    Default,
    /// Punchy: increased saturation (1.4x).
    Punchy,
    /// Golden: warm tone with reduced blue.
    Golden,
}

/// AgX tone mapping (Blender).
///
/// Operates in a log2 domain with a polynomial contrast curve and an
/// inset/outset matrix pair, then applies the `2.2` display EOTF so the
/// output is **display-linear** RGB in `[0, 1]` matching [`ToneMap`].
/// Negative channels clamp to `0.0`.
#[allow(clippy::excessive_precision)]
pub fn agx_tonemap(rgb: [f32; 3], look: AgxLook) -> [f32; 3] {
    const AGX_MIN_EV: f32 = -12.47393;
    const AGX_MAX_EV: f32 = 4.026069;
    const RECIP_EV: f32 = 1.0 / (AGX_MAX_EV - AGX_MIN_EV);

    let z = [rgb[0].max(0.0), rgb[1].max(0.0), rgb[2].max(0.0)];
    // Inset matrix (Blender AgX, OCIO row-major — rows sum to 1.0).
    // Previous version was transposed, causing non-neutral gray output.
    let z0 = [
        0.856627153315983 * z[0] + 0.0951212405381588 * z[1] + 0.0482516061458583 * z[2],
        0.137318972929847 * z[0] + 0.761241990602591 * z[1] + 0.101439036467562 * z[2],
        0.11189821299995 * z[0] + 0.0767994186031903 * z[1] + 0.811302368396859 * z[2],
    ];
    let z1 = [
        log2f(z0[0].max(1e-10)).clamp(AGX_MIN_EV, AGX_MAX_EV),
        log2f(z0[1].max(1e-10)).clamp(AGX_MIN_EV, AGX_MAX_EV),
        log2f(z0[2].max(1e-10)).clamp(AGX_MIN_EV, AGX_MAX_EV),
    ];
    let z2 = [
        (z1[0] - AGX_MIN_EV) * RECIP_EV,
        (z1[1] - AGX_MIN_EV) * RECIP_EV,
        (z1[2] - AGX_MIN_EV) * RECIP_EV,
    ];
    let z3 = [
        agx_contrast(z2[0]),
        agx_contrast(z2[1]),
        agx_contrast(z2[2]),
    ];
    let z4 = agx_apply_look(z3, look);
    // Outset matrix (analytical inverse of inset, rows sum to 1.0), followed by
    // the 2.2 display EOTF to return display-linear light in [0, 1].
    let out_r = (1.19744107688770 * z4[0] - 0.144261512698001 * z4[1] - 0.0531795641897042 * z4[2])
        .clamp(0.0, 1.0);
    let out_g = (-0.196474626321346 * z4[0] + 1.35409513146973 * z4[1] - 0.157620505148385 * z4[2])
        .clamp(0.0, 1.0);
    let out_b = (-0.146557417106601 * z4[0] - 0.108284058788469 * z4[1] + 1.25484147589507 * z4[2])
        .clamp(0.0, 1.0);
    [powf(out_r, 2.2), powf(out_g, 2.2), powf(out_b, 2.2)]
}

#[inline]
fn agx_contrast(x: f32) -> f32 {
    // Degree-7 polynomial fitted to the Blender AgX sigmoid, normalized to
    // map 0→0, 1→1 and algebraically re-centered around `u = x - 0.5` so all
    // partial terms stay < 0.8 (eliminating ~38x f32 cancellation noise near x=1).
    let u = x - 0.5;
    let u2 = u * u;
    let u4 = u2 * u2;
    let u6 = u4 * u2;
    let w0 = 0.294_219_17 + 1.796_245_8 * u;
    let w1 = 2.460_932_5 - 5.508_311_7 * u;
    let w2 = -10.508_557 + 13.853_117 * u;
    let w3 = 15.829_216 - 18.239_342 * u;
    (w0 + w1 * u2 + w2 * u4 + w3 * u6).max(0.0)
}

fn agx_apply_look(rgb: [f32; 3], look: AgxLook) -> [f32; 3] {
    let (slope, power, saturation) = match look {
        AgxLook::Default => return rgb,
        AgxLook::Punchy => ([1.0, 1.0, 1.0], [1.35, 1.35, 1.35], [1.4, 1.4, 1.4]),
        AgxLook::Golden => ([1.0, 0.9, 0.5], [0.8, 0.8, 0.8], [1.3, 1.3, 1.3]),
    };
    let dot = [
        (slope[0] * rgb[0]).max(0.0),
        (slope[1] * rgb[1]).max(0.0),
        (slope[2] * rgb[2]).max(0.0),
    ];
    let z = [
        powf(dot[0], power[0]),
        powf(dot[1], power[1]),
        powf(dot[2], power[2]),
    ];
    let luma = 0.2126 * z[0] + 0.7152 * z[1] + 0.0722 * z[2];
    [
        saturation[0] * (z[0] - luma) + luma,
        saturation[1] * (z[1] - luma) + luma,
        saturation[2] * (z[2] - luma) + luma,
    ]
}

// ============================================================================
// BT.2390-12 §5.4.1 PQ-domain EETF
// ============================================================================

/// ITU-R BT.2390-12 §5.4.1 PQ-domain EETF (linear cd/m² in → linear cd/m² out).
///
/// Maps linear luminance `nits` from `[0, source_peak_nits]` to
/// `[0, target_peak_nits]` using the reference ST.2084 PQ-domain Hermite
/// spline EETF from ITU-R BT.2390-12 §5.4.1.
///
/// For RGB pixels with chromaticity-preserving `ICtCp`, `MaxRgb`, or `Yrgb`
/// application spaces, use [`Bt2408Tonemapper`](crate::Bt2408Tonemapper).
#[inline]
pub fn bt2390_tonemap(nits: f32, source_peak_nits: f32, target_peak_nits: f32) -> f32 {
    bt2390_tonemap_ext(nits, source_peak_nits, target_peak_nits, None)
}

/// ITU-R BT.2390-12 §5.4.1 PQ-domain EETF with optional target display black
/// level (`display_min_nits` in cd/m²).
///
/// Implements Steps 1–5 of ITU-R BT.2390-12 §5.4.1:
/// 1. Convert linear cd/m² (`nits / 10_000`) via ST.2084 PQ OETF and normalize
///    to `E1 ∈ [0, 1]` over `[0, PQ(source_peak_nits)]`.
/// 2. Compute `maxLum = PQ(target_peak_nits) / PQ(source_peak_nits)` and
///    `KS = max(0, 1.5 * maxLum - 0.5)`.
/// 3. Apply identity for `E1 < KS` and the `C¹` Hermite roll-off to `maxLum`
///    for `KS ≤ E1 ≤ 1`.
/// 4. If `display_min_nits` is `Some(l_min)`, apply `E3 = E2 + minLum · (1 - E2)^4`.
/// 5. Denormalize back to PQ and decode via ST.2084 PQ EOTF to cd/m².
#[inline]
pub fn bt2390_tonemap_ext(
    nits: f32,
    source_peak_nits: f32,
    target_peak_nits: f32,
    display_min_nits: Option<f32>,
) -> f32 {
    if nits.is_nan()
        || !source_peak_nits.is_finite()
        || !target_peak_nits.is_finite()
        || source_peak_nits <= 0.0
        || target_peak_nits <= 0.0
    {
        return 0.0;
    }
    let l_min = display_min_nits
        .filter(|m| m.is_finite() && *m > 0.0)
        .unwrap_or(0.0);
    if nits <= 0.0 && l_min == 0.0 {
        return 0.0;
    }
    if source_peak_nits <= target_peak_nits && l_min == 0.0 {
        return nits.clamp(0.0, target_peak_nits);
    }

    let pq_src = linear_srgb::default::linear_to_pq((source_peak_nits / 10000.0).clamp(0.0, 1.0));
    if pq_src <= 0.0 {
        return 0.0;
    }
    let inv_pq_src = 1.0 / pq_src;
    let e1 = (linear_srgb::default::linear_to_pq((nits.max(0.0) / 10000.0).min(1.0)) * inv_pq_src)
        .clamp(0.0, 1.0);
    let max_lum =
        (linear_srgb::default::linear_to_pq((target_peak_nits / 10000.0).clamp(0.0, 1.0))
            * inv_pq_src)
            .clamp(0.0, 1.0);
    let min_lum = if l_min > 0.0 {
        (linear_srgb::default::linear_to_pq((l_min / 10000.0).clamp(0.0, 1.0)) * inv_pq_src)
            .clamp(0.0, max_lum)
    } else {
        0.0
    };

    let ks = (1.5 * max_lum - 0.5).clamp(0.0, 1.0);
    let e2 = if e1 < ks || ks >= 1.0 {
        e1
    } else {
        let one_minus_ks = 1.0 - ks;
        let t = ((e1 - ks) / one_minus_ks).clamp(0.0, 1.0);
        let t2 = t * t;
        let t3 = t2 * t;
        let a = 2.0 * t3 - 3.0 * t2 + 1.0;
        let b = t3 - 2.0 * t2 + t;
        let c = -2.0 * t3 + 3.0 * t2;
        a * ks + b * one_minus_ks + c * max_lum
    };

    let e3 = if min_lum > 0.0 {
        let om = 1.0 - e2;
        let om2 = om * om;
        e2 + min_lum * (om2 * om2)
    } else {
        e2
    };

    let e4 = (e3 * pq_src).clamp(0.0, 1.0);
    (linear_srgb::default::pq_to_linear(e4) * 10000.0).clamp(0.0, target_peak_nits)
}

// ============================================================================
// Möbius (libplacebo)
// ============================================================================

/// Coefficients for the Möbius tone-map. Depend only on
/// `(source_peak, knee)`; per-pixel work is one branch + one add + one
/// divide + one multiply once these are precomputed.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MobiusCoeffs {
    /// Knee point (clamped to `(eps, 1 - eps)`).
    pub j: f32,
    /// Numerator offset `a`.
    pub a: f32,
    /// Denominator offset `b`.
    pub b: f32,
    /// Output scale.
    pub scale: f32,
    /// `true` if the input already fits the target (`source_peak <= 1.0`)
    /// — in that case [`mobius_apply`] is identity.
    pub identity: bool,
}

/// Compute Möbius coefficients per libplacebo
/// (`src/tone_mapping.c:638-665`).
///
/// `source_peak` is the normalized source peak — `source_peak_nits /
/// target_peak_nits`. `knee` is the linear knee in the normalized output
/// range `[0, 1]` (libplacebo default `0.30`).
///
/// Edge cases:
/// - `source_peak <= 1.0` returns `identity = true`; no tone mapping
///   needed.
/// - `knee` outside `(eps, 1 - eps)` is silently clamped to that range.
/// - The denominator `peak - 1` is floored at `1e-6` (matches the
///   `fmaxf` in the libplacebo source) to avoid divide-by-zero when the
///   source peak is very close to (but above) the target peak.
#[inline]
pub(crate) fn mobius_coefficients(source_peak: f32, knee: f32) -> MobiusCoeffs {
    const EPS: f32 = 1.0e-6;
    // Identity guard: source already fits the target, or input is NaN.
    // Written as `is_nan() || <= 1.0` to keep clippy happy and make the
    // NaN branch explicit (the original `!(source_peak > 1.0)` is correct
    // for both but trips `neg_cmp_op_on_partial_ord`).
    if source_peak.is_nan() || source_peak <= 1.0 {
        return MobiusCoeffs {
            j: knee.clamp(EPS, 1.0 - EPS),
            a: 0.0,
            b: 1.0,
            scale: 1.0,
            identity: true,
        };
    }
    let j = knee.clamp(EPS, 1.0 - EPS) as f64;
    let p = (source_peak as f64).min(1.0e38);
    let j2 = j * j;
    let denom_a = j2 - 2.0 * j + p;
    let a = -j2 * (p - 1.0) / denom_a;
    let b = (j2 - 2.0 * j * p + p) / (p - 1.0).max(EPS as f64);
    let scale = (b * b + 2.0 * b * j + j2) / (b - a);
    MobiusCoeffs {
        j: j as f32,
        a: a as f32,
        b: b as f32,
        scale: scale as f32,
        identity: false,
    }
}

/// Apply a precomputed Möbius curve to a single channel.
///
/// `M(x) = x` for `x <= j`, `scale * (x + a) / (x + b)` for `x > j`.
/// Negative input is clamped to 0 (linear light is non-negative).
///
/// **Algebraic reform for f32 safety:** the published form
/// `scale * (x + a) / (x + b)` overflows for `x` near `f32::MAX`
/// (`x + a ≈ x ≈ 3.4e38`, then `scale * x` exceeds the f32 range and
/// returns `+Inf`). We use the algebraically identical
/// `scale * (1 + (a - b) / (x + b))`, which evaluates the divide first
/// (bounded for `x > 0` since `b` is finite and small), so the result
/// stays finite for every finite input. As `x → ∞`, the divide → 0 and
/// the output asymptotes to `scale` — the true mathematical limit.
#[inline]
pub(crate) fn mobius_apply(x: f32, c: MobiusCoeffs) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    if c.identity || x <= c.j {
        return x;
    }
    // Equivalent to `scale * (x + a) / (x + b)` but stays finite at
    // f32::MAX. Algebra:
    //   (x + a) / (x + b) = 1 + (a - b) / (x + b)
    // which approaches 1 as x → ∞.
    c.scale * (1.0 + (c.a - c.b) / (x + c.b))
}

// ============================================================================
// Unified dispatch enum
// ============================================================================

/// Enumeration of all supported tone mapping curves.
///
/// Variants that need per-pixel luminance carry luma coefficients inline so
/// the curve is self-contained — a caller constructs it once with the desired
/// RGB→Y weights ([`LUMA_BT709`](crate::LUMA_BT709) or
/// [`LUMA_BT2020`](crate::LUMA_BT2020)) and applies it without threading luma
/// through every call.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum ToneMapCurve {
    /// Narkowicz filmic (ACES-inspired S-curve).
    ///
    /// **Input must be pre-exposed scene-linear** with scene mid-grey
    /// (~18 % grey) at `x ≈ 0.18` and scene white at `x ≈ 1.0`. See
    /// [`filmic_narkowicz`] for the full input-domain contract and the
    /// reason this curve is a poor match for producer-graded SDR
    /// targets. For HDR→SDR pipelines targeting camera-ISP-graded SDR,
    /// prefer [`Bt2390`](Self::Bt2390) or
    /// [`Bt2446B`](crate::Bt2446B).
    Narkowicz,
    /// Hable filmic (GDC 2010).
    HableFilmic,
    /// ACES AP1 RRT+ODT fit.
    AcesAp1,
    /// ITU-R BT.2390-12 §5.4.1 per-channel PQ-domain EETF.
    ///
    /// `source_peak` and `target_peak` are peak luminances in cd/m² (nits),
    /// e.g. `1000.0` and `203.0`. Input is content-normalized linear RGB
    /// (`1.0 = source_peak` nits); output is display-normalized linear RGB
    /// (`1.0 = target_peak` nits, in `[0, 1]`).
    ///
    /// For `ICtCp` (ITU-R BT.2390-12 §5.4.1 recommended), `MaxRgb`, or `Yrgb`
    /// application spaces, use [`Bt2408Tonemapper`](crate::Bt2408Tonemapper).
    Bt2390 {
        /// Source content peak luminance in cd/m² (nits), e.g. `1000.0`.
        source_peak: f32,
        /// Target display peak luminance in cd/m² (nits), e.g. `203.0`.
        target_peak: f32,
    },
    /// AgX (Blender) with a named look.
    Agx(AgxLook),
    /// Möbius tone-mapping curve (libplacebo's `mobius`).
    ///
    /// `M(x) = scale · (x + a) / (x + b)` for `x > knee`, identity below.
    /// Coefficients solve `M(knee) = knee`, `M(source_peak) = 1.0`,
    /// `M'(knee) = 1.0` — continuous and `C¹`-smooth at the knee.
    ///
    /// **Input must be normalized** to `[0, source_peak]` where `1.0` is
    /// the SDR / target peak. Pass `source_peak = source_peak_nits /
    /// target_peak_nits` (e.g. `1000 / 100 = 10.0`); `knee` is in the
    /// normalized output range (default `0.30` per libplacebo).
    ///
    /// Operates per-channel; compose with `zenpixels-convert`'s OKLch
    /// gamut compression for hue preservation at the gamut boundary.
    ///
    /// Default in production HDR playback (mpv, VLC, FFmpeg, Plex via
    /// libplacebo).
    Mobius {
        /// Normalized source peak (`source_peak_nits / target_peak_nits`).
        source_peak: f32,
        /// Linear knee in `[eps, 1.0 - eps]` (libplacebo default `0.30`).
        knee: f32,
    },
    /// Clamp to `[0, 1]`.
    Clamp,
}

impl ToneMap for ToneMapCurve {
    fn map_rgb(&self, rgb: [f32; 3]) -> [f32; 3] {
        match *self {
            ToneMapCurve::Narkowicz => [
                filmic_narkowicz(rgb[0]),
                filmic_narkowicz(rgb[1]),
                filmic_narkowicz(rgb[2]),
            ],
            ToneMapCurve::HableFilmic => [
                hable_filmic(rgb[0]),
                hable_filmic(rgb[1]),
                hable_filmic(rgb[2]),
            ],
            ToneMapCurve::AcesAp1 => aces_ap1(rgb),
            ToneMapCurve::Bt2390 {
                source_peak,
                target_peak,
            } => {
                if !source_peak.is_finite()
                    || !target_peak.is_finite()
                    || source_peak <= 0.0
                    || target_peak <= 0.0
                {
                    return [0.0, 0.0, 0.0];
                }
                if source_peak <= target_peak {
                    let norm = source_peak / target_peak;
                    return [
                        (rgb[0].max(0.0) * norm).min(1.0),
                        (rgb[1].max(0.0) * norm).min(1.0),
                        (rgb[2].max(0.0) * norm).min(1.0),
                    ];
                }
                let inv_target = 1.0 / target_peak;
                [
                    (bt2390_tonemap(rgb[0].max(0.0) * source_peak, source_peak, target_peak)
                        * inv_target)
                        .clamp(0.0, 1.0),
                    (bt2390_tonemap(rgb[1].max(0.0) * source_peak, source_peak, target_peak)
                        * inv_target)
                        .clamp(0.0, 1.0),
                    (bt2390_tonemap(rgb[2].max(0.0) * source_peak, source_peak, target_peak)
                        * inv_target)
                        .clamp(0.0, 1.0),
                ]
            }
            ToneMapCurve::Agx(look) => agx_tonemap(rgb, look),
            ToneMapCurve::Mobius { source_peak, knee } => {
                let c = mobius_coefficients(source_peak, knee);
                [
                    mobius_apply(rgb[0], c),
                    mobius_apply(rgb[1], c),
                    mobius_apply(rgb[2], c),
                ]
            }
            ToneMapCurve::Clamp => [
                clamp_tonemap(rgb[0]),
                clamp_tonemap(rgb[1]),
                clamp_tonemap(rgb[2]),
            ],
        }
    }

    fn map_row(&self, row: &mut [f32], channels: u8) {
        assert!(
            channels == 3 || channels == 4,
            "channels must be 3 or 4, got {channels}"
        );
        let ch = channels as usize;
        match self {
            // SIMD-accelerated per-channel curves
            ToneMapCurve::Narkowicz => {
                crate::simd::narkowicz_row(row, ch);
                return;
            }
            ToneMapCurve::HableFilmic => {
                crate::simd::hable_row(row, ch);
                return;
            }
            ToneMapCurve::AcesAp1 => {
                crate::simd::aces_ap1_row(row, ch);
                return;
            }
            ToneMapCurve::Bt2390 {
                source_peak,
                target_peak,
            } => {
                crate::simd::bt2390_row(row, ch, *source_peak, *target_peak);
                return;
            }
            ToneMapCurve::Agx(look) => {
                crate::simd::agx_row(row, ch, *look);
                return;
            }
            // All other variants use the default trait impl (per-pixel map_rgb)
            _ => {}
        }
        // Fallback to default trait implementation
        match channels {
            3 => crate::tone_map::map_row_cn::<3, Self>(self, row),
            4 => crate::tone_map::map_row_cn::<4, Self>(self, row),
            _ => panic!("channels must be 3 or 4, got {channels}"),
        }
    }

    #[inline]
    fn map_strip_simd(&self, strip: &mut [[f32; 3]]) {
        self.map_row(strip.as_flattened_mut(), 3);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamp_fixed_points() {
        assert_eq!(clamp_tonemap(-1.0), 0.0);
        assert_eq!(clamp_tonemap(0.5), 0.5);
        assert_eq!(clamp_tonemap(2.0), 1.0);
    }

    #[test]
    fn narkowicz_black_and_saturation() {
        assert!(filmic_narkowicz(0.0).abs() < 1e-6);
        assert!((filmic_narkowicz(100.0) - 1.0).abs() < 0.01);
    }

    /// Pins the input-domain contract documented on [`filmic_narkowicz`].
    ///
    /// Locks the "correct" frame (pre-exposed scene-linear, mid-grey at
    /// 0.18 in, ~0.27 out) and the two common "wrong" frames so future
    /// investigators don't re-derive these by hand. If any of these
    /// numbers shift, the curve's published formula changed (highly
    /// unlikely) OR the input-domain doc on `filmic_narkowicz` needs an
    /// update.
    #[test]
    fn narkowicz_input_domain_pins() {
        // Pre-exposed scene-linear ("correct frame"):
        // Scene mid-grey (18% of scene white) at x = 0.18 → ~0.267 SDR.
        let y_grey = filmic_narkowicz(0.18);
        assert!(
            (y_grey - 0.2669).abs() < 0.001,
            "scene-grey at x=0.18 should map to ~0.267, got {y_grey}"
        );
        // Scene white at x = 1.0 → ~0.804 SDR.
        let y_white = filmic_narkowicz(1.0);
        assert!(
            (y_white - 0.8038).abs() < 0.001,
            "scene-white at x=1.0 should map to ~0.804, got {y_white}"
        );
        // Specular highlight at x = 2.0 → near saturation (~0.915).
        let y_highlight = filmic_narkowicz(2.0);
        assert!(
            (y_highlight - 0.9148).abs() < 0.001,
            "highlight at x=2.0 should map to ~0.915, got {y_highlight}"
        );

        // "Under-exposed" frame (raw HDR / source_peak, e.g. 1000-nit
        // peak buffer normalized to [0, 1]): a 50-nit mid-grey lands at
        // x = 0.05 → output ~0.044 (looks like deep shadow). This is the
        // input-domain MISUSE we warn about in the doc.
        let y_underexposed = filmic_narkowicz(0.05);
        assert!(
            y_underexposed < 0.10,
            "x=0.05 under-exposes to deep shadow (<0.10), got {y_underexposed}"
        );

        // "Over-exposed" frame (HDR anchored 1.0 = diffuse_white_nits=
        // 203 then scaled by 203/100=2.03 to "target-norm"): a 50-nit
        // mid-grey lands at x = 0.50 → output ~0.616 (washed out). This
        // is the frame the shootout_full example uses; documented as
        // misuse because mid-grey should be ~0.27, not ~0.62.
        let y_overexposed = filmic_narkowicz(0.50);
        assert!(
            y_overexposed > 0.55,
            "x=0.50 over-exposes mid-grey (>0.55), got {y_overexposed}"
        );
    }

    /// zentone#24: the rational fit's x² terms overflowed for |AP1| ≳ 1.84e19
    /// and the output matrix turned +Inf into -Inf.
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
        // The cap is invisible for ordinary HDR input: 1e6 is far below 2⁶⁰
        // yet already deep in the fit's saturated tail.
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
    fn agx_default_clamps_to_unit() {
        for &look in &[AgxLook::Default, AgxLook::Punchy, AgxLook::Golden] {
            let out = agx_tonemap([4.0, 2.0, 0.5], look);
            for c in out {
                assert!((0.0..=1.0).contains(&c), "agx out of range: {c}");
            }
        }
    }

    #[test]
    fn bt2390_passthrough_when_source_below_target() {
        let y = bt2390_tonemap(50.0, 100.0, 1000.0);
        assert!((y - 50.0).abs() < 1e-6);
    }

    #[test]
    fn bt2390_reduces_peak() {
        // Input = source_peak_nits (1000 nits) → maps to target_peak_nits (100 nits).
        let y = bt2390_tonemap(1000.0, 1000.0, 100.0);
        assert!(
            (y - 100.0).abs() < 0.5,
            "BT.2390 should map source_peak to target_peak: {y}"
        );
        // Below knee (10 nits << KS), PQ-domain BT.2390 preserves physical luminance 1:1.
        let low = bt2390_tonemap(10.0, 1000.0, 100.0);
        assert!(
            (low - 10.0).abs() < 0.05,
            "BT.2390 below-knee 10 nits should pass through 1:1: {low}"
        );
    }

    #[test]
    fn bt2390_min_lum_lifts_shadows() {
        // display_min_nits lifts dark tones near black.
        let dark_nits = 0.05_f32;
        let plain = bt2390_tonemap(dark_nits, 1000.0, 100.0);
        let lifted = bt2390_tonemap_ext(dark_nits, 1000.0, 100.0, Some(0.5));

        assert!(
            lifted > plain,
            "min_lum should lift near-black: plain={plain}, lifted={lifted}"
        );
    }

    #[test]
    fn bt2390_min_lum_does_not_affect_highlights() {
        // Near content peak (990 nits), (1 - e2)^4 is small so display_min_nits
        // barely moves the highlight output.
        let plain = bt2390_tonemap(990.0, 1000.0, 100.0);
        let lifted = bt2390_tonemap_ext(990.0, 1000.0, 100.0, Some(0.05));
        assert!(
            (plain - lifted).abs() / plain < 0.02,
            "min_lum should leave highlights ~unchanged: plain={plain}, lifted={lifted}"
        );
    }

    #[test]
    fn map_row_rgb_in_place() {
        let mut row = [0.1_f32, 0.5, 2.0, 0.3, 0.8, 4.0];
        ToneMapCurve::Narkowicz.map_row(&mut row, 3);
        for v in row {
            assert!((0.0..=1.0).contains(&v));
        }
    }

    #[test]
    fn map_row_rgba_preserves_alpha() {
        let mut row = [0.5_f32, 0.5, 0.5, 0.42, 1.0, 2.0, 3.0, 0.77];
        ToneMapCurve::Narkowicz.map_row(&mut row, 4);
        assert!((row[3] - 0.42).abs() < 1e-6);
        assert!((row[7] - 0.77).abs() < 1e-6);
    }

    #[test]
    fn map_into_copies_and_preserves_alpha() {
        let src = [0.5_f32, 0.5, 0.5, 0.42];
        let mut dst = [0.0_f32; 4];
        ToneMapCurve::Narkowicz.map_into(&src, &mut dst, 4);
        assert!((dst[3] - 0.42).abs() < 1e-6);
        assert!(dst[0] > 0.0 && dst[0] < 1.0);
    }

    #[test]
    fn all_variants_dispatch() {
        // Scene-linear in [0, ~3]. BT.2390 wants input normalized to
        // source_peak, so excluded here and tested separately.
        let rgb = [1.5_f32, 2.5, 0.8];
        let curves = [
            ToneMapCurve::Narkowicz,
            ToneMapCurve::HableFilmic,
            ToneMapCurve::AcesAp1,
            ToneMapCurve::Agx(AgxLook::Punchy),
            ToneMapCurve::Mobius {
                source_peak: 4.0,
                knee: 0.30,
            },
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

    // ------------------------------------------------------------------
    // Möbius (libplacebo port)
    // ------------------------------------------------------------------

    #[test]
    fn mobius_identity_when_source_below_target() {
        // source_peak <= 1.0 → input already fits target. The curve must
        // be a pure identity (no scaling, no knee).
        let c = mobius_coefficients(0.5, 0.30);
        assert!(c.identity, "source_peak <= 1.0 should set identity flag");
        for x in [0.0_f32, 0.1, 0.5, 0.8, 1.0] {
            assert!(
                (mobius_apply(x, c) - x).abs() < 1e-7,
                "mobius identity failed at x={x}"
            );
        }
    }

    #[test]
    fn mobius_continuity_at_knee() {
        // The libplacebo formula solves M(j) = j; the output must equal
        // the input at the knee point.
        for peak in [2.0_f32, 4.0, 10.0, 20.0] {
            for knee in [0.05_f32, 0.30, 0.7] {
                let c = mobius_coefficients(peak, knee);
                let y = mobius_apply(knee, c);
                assert!(
                    (y - knee).abs() < 1e-5,
                    "discontinuity at knee={knee} (peak={peak}): M({knee})={y}"
                );
            }
        }
    }

    #[test]
    fn mobius_maps_peak_to_unit() {
        // M(peak) = 1.0 by construction.
        for peak in [2.0_f32, 4.0, 10.0, 20.0, 100.0] {
            let c = mobius_coefficients(peak, 0.30);
            let y = mobius_apply(peak, c);
            assert!(
                (y - 1.0).abs() < 1e-4,
                "M(peak={peak}) should be 1.0, got {y}"
            );
        }
    }

    #[test]
    fn mobius_below_knee_is_identity() {
        // Below the knee, the curve is literally `x`.
        let c = mobius_coefficients(10.0, 0.30);
        for x in [0.0_f32, 0.05, 0.1, 0.2, 0.29] {
            assert!(
                (mobius_apply(x, c) - x).abs() < 1e-7,
                "below-knee identity failed at x={x}"
            );
        }
    }

    #[test]
    fn mobius_monotonic() {
        // Strictly non-decreasing on [0, peak].
        let c = mobius_coefficients(10.0, 0.30);
        let mut last = 0.0_f32;
        for i in 0..=200 {
            let x = (i as f32) / 20.0; // 0 .. 10
            let y = mobius_apply(x, c);
            assert!(
                y >= last - 1e-6,
                "mobius not monotonic at x={x}: y={y} < last={last}"
            );
            assert!(y.is_finite(), "mobius non-finite at x={x}: y={y}");
            last = y;
        }
    }

    #[test]
    fn mobius_negative_input_clamped_to_zero() {
        let c = mobius_coefficients(10.0, 0.30);
        assert_eq!(mobius_apply(-1.0, c), 0.0);
        assert_eq!(mobius_apply(-1e20, c), 0.0);
    }

    #[test]
    fn mobius_knee_outside_range_clamped() {
        // knee should be silently clamped to (eps, 1 - eps).
        let c_lo = mobius_coefficients(10.0, -0.5);
        let c_hi = mobius_coefficients(10.0, 1.5);
        assert!(c_lo.j > 0.0 && c_lo.j < 1.0);
        assert!(c_hi.j > 0.0 && c_hi.j < 1.0);
        // Both should still produce finite output everywhere.
        for x in [0.0_f32, 0.5, 1.0, 5.0, 10.0] {
            assert!(mobius_apply(x, c_lo).is_finite());
            assert!(mobius_apply(x, c_hi).is_finite());
        }
    }

    #[test]
    fn mobius_dispatch_via_curve() {
        // Variant in the ToneMapCurve enum dispatch.
        let curve = ToneMapCurve::Mobius {
            source_peak: 10.0,
            knee: 0.30,
        };
        let out = curve.map_rgb([5.0, 8.0, 0.1]);
        for v in out {
            assert!(v.is_finite() && v >= 0.0);
        }
        // 0.1 is below the knee → identity passthrough.
        assert!((out[2] - 0.1).abs() < 1e-6);
    }

    #[test]
    fn mobius_dispatch_identity_when_no_compression_needed() {
        // source_peak == target_peak → identity.
        let curve = ToneMapCurve::Mobius {
            source_peak: 1.0,
            knee: 0.30,
        };
        let rgb = [0.4_f32, 0.7, 0.9];
        let out = curve.map_rgb(rgb);
        for i in 0..3 {
            assert!((out[i] - rgb[i]).abs() < 1e-7);
        }
    }

    #[test]
    fn mobius_dispatch_extreme_peak_finite() {
        // Stress: very high peak, normal input — should remain finite.
        let curve = ToneMapCurve::Mobius {
            source_peak: 100.0,
            knee: 0.30,
        };
        for x in [0.0_f32, 0.5, 5.0, 50.0, 100.0] {
            let out = curve.map_rgb([x; 3]);
            for v in out {
                assert!(v.is_finite(), "non-finite at x={x}");
            }
        }
    }

    #[test]
    fn mobius_dispatch_peak_just_above_target_finite() {
        // peak - 1 close to zero — the `max(1e-6, ...)` floor keeps
        // coefficients finite.
        let curve = ToneMapCurve::Mobius {
            source_peak: 1.0 + 1e-7,
            knee: 0.30,
        };
        for x in [0.0_f32, 0.5, 1.0] {
            let out = curve.map_rgb([x; 3]);
            for v in out {
                assert!(v.is_finite());
            }
        }
    }

    #[test]
    fn bt2390_dispatch_in_range_input() {
        let rgb = [0.5_f32, 0.7, 0.2];
        let curve = ToneMapCurve::Bt2390 {
            source_peak: 1000.0,
            target_peak: 203.0,
        };
        let out = curve.map_rgb(rgb);
        for v in out {
            assert!(v.is_finite(), "bt2390 non-finite {v}");
            assert!((0.0..=1.0).contains(&v), "bt2390 out of [0, 1]: {v}");
        }

        // Peak input (1.0 = source_peak) maps to 1.0 (= target_peak), and
        // source_peak <= target_peak has exact scalar/SIMD parity.
        let peak = curve.map_rgb([1.0, 1.0, 1.0]);
        assert!(
            (peak[0] - 1.0).abs() < 1e-4,
            "peak should map to 1.0: {peak:?}"
        );
        assert_eq!(curve.map_rgb([-1.0, 0.0, -0.5]), [0.0, 0.0, 0.0]);

        let passthrough = ToneMapCurve::Bt2390 {
            source_peak: 500.0,
            target_peak: 1000.0,
        };
        let s = passthrough.map_rgb([0.5, -0.5, 0.2]);
        let mut row = [0.5_f32, -0.5, 0.2];
        passthrough.map_row(&mut row, 3);
        assert_eq!(s, [0.25, 0.0, 0.1]);
        assert_eq!(row, s);

        // Issue #39: AgX outputs display-linear light (~0.215 at 0.18 grey)
        // and clamps negatives to 0 instead of folding via .abs().
        let mid = agx_tonemap([0.18, 0.18, 0.18], AgxLook::Default);
        assert!(
            (mid[0] - 0.2145).abs() < 0.02,
            "AgX 18% grey should be linear ~0.215, got {mid:?}"
        );
        let neg = agx_tonemap([-4.0, 0.0, 0.0], AgxLook::Default);
        assert!(neg[0] < 1e-5, "AgX negative channel folded bright: {neg:?}");
    }

    #[test]
    fn hable_negative_poles_and_mobius_extreme_inputs_stay_finite() {
        // Regression test for #39: Hable negative wide-gamut poles and Mobius f32::MAX.
        for v in [-2.0_f32, -1.6043356, -0.062331103, -0.0623, 0.0, 1e20] {
            let y = hable_filmic(v);
            assert!(y.is_finite() && (0.0..=1.0).contains(&y), "hable({v})={y}");
        }
        let mut hable_strip = [[-0.062331103_f32, -2.0, 1e20]; 9];
        ToneMapCurve::HableFilmic.map_strip_simd(&mut hable_strip);
        for px in &hable_strip {
            assert_eq!(px[0], 0.0);
            assert_eq!(px[1], 0.0);
            assert!((px[2] - 1.0).abs() < 1e-6);
        }

        let mob = ToneMapCurve::Mobius {
            source_peak: f32::MAX,
            knee: 0.8,
        };
        let mout = mob.map_rgb([10.0, 100.0, 1e20]);
        assert!(mout.iter().all(|v| v.is_finite() && *v >= 0.0));
    }
}
