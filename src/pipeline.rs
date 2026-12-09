//! HDR → SDR pipeline helpers.
//!
//! Convenience functions that compose transfer-function decoding,
//! tone mapping, BT.2020 → BT.709 gamut conversion, and (optionally) sRGB
//! u8 encoding into single calls. The tone curve is plugged in as
//! `&dyn ToneMap` so any zentone tonemapper works.
//!
//! All entry points apply the tone curve in RGB (per-channel) space and
//! handle any out-of-gamut pixels after the matrix with a hue-preserving
//! soft clip. That combination is the right "just works" default; more
//! control (luma-preserving application space, different clip policy) is
//! an internal concern today and not yet part of the public surface. If
//! you need it, open an issue.
//!
//! # SIMD strip form
//!
//! Inputs are packed `&[[f32; 3]]` / `&[[f32; 4]]` / `&[[u8; 3]]` slices.
//! Each entry point takes a `&mut TonemapScratch` first — construct one
//! per worker thread (or per video stream) and pass it on every call.
//! The scratch caps the working-set memory regardless of input length.
//!
//! - [`tonemap_pq_row_simd`]          — PQ → linear sRGB f32 RGB
//! - [`tonemap_pq_rgba_row_simd`]     — PQ → linear sRGB f32 RGBA (alpha preserved)
//! - [`tonemap_pq_to_srgb8_row_simd`] — PQ → sRGB-encoded `u8` RGB
//! - [`tonemap_pq_to_srgb8_rgba_row_simd`] — PQ → sRGB-encoded `u8` RGBA
//! - [`tonemap_hlg_row_simd`]         — HLG → linear sRGB f32 RGB
//! - [`tonemap_hlg_rgba_row_simd`]    — HLG → linear sRGB f32 RGBA
//!
//! ```
//! use zentone::{Bt2408Tonemapper, TonemapScratch, pipeline::tonemap_pq_to_srgb8_row_simd};
//!
//! // PQ-encoded BT.2020 RGB strip, 4000 cd/m² master, target sRGB display.
//! let pq = vec![[0.58_f32, 0.58, 0.58]; 1024]; // ~203 nits, mid-gray
//! let curve = Bt2408Tonemapper::new(4000.0, 1000.0);
//! let mut scratch = TonemapScratch::new();
//! let mut srgb_out = vec![[0u8; 3]; 1024];
//! tonemap_pq_to_srgb8_row_simd(&mut scratch, &pq, &mut srgb_out, &curve);
//! ```

use crate::ToneMap;
use crate::TonemapScratch;
use crate::gamut::{BT2020_TO_BT709, apply_matrix_row_simd, soft_clip_row_simd};

/// Selects which HLG OOTF formula the HLG-input pipelines apply.
///
/// `Exact` (default) follows ITU-R BT.2100-2 Table 5 — luminance-preserving,
/// matches the spec.
///
/// `LibultrahdrCompat` mirrors libultrahdr's `hlgOotfApprox`: per-channel
/// `pow(c, γ)`. Bends chromaticity in saturated highlights but matches
/// libultrahdr's encoder output bit-for-bit at the OOTF stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HlgOotfMode {
    /// Spec-correct, luminance-preserving HLG OOTF (default).
    #[default]
    Exact,
    /// Per-channel `pow(c, γ)` approximation — for bit-parity with libultrahdr.
    LibultrahdrCompat,
}

// ============================================================================
// SIMD strip-form fused pipelines.
//
// Compose the building blocks (`apply_matrix_row_simd`, `soft_clip_row_simd`,
// `hlg_ootf_row_simd`) plus `linear-srgb`'s `pq_to_linear_slice` /
// `hlg_to_linear_slice` / `linear_to_srgb_u8_slice` SIMD slice forms with
// `ToneMap::map_strip_simd` for the curve step.
//
// Each public entry point is just the chunk loop wrapping one closure of
// per-pixel-pure stage math. Because every stage is per-pixel pure (no
// cross-pixel state), splitting the strip into chunks of `scratch.chunk_size()`
// is mathematically equivalent to running the whole strip at once — agreement
// to within FMA-ordering tolerance, since each SIMD stage's body/tail split
// shifts when chunk boundaries move. See `pipeline_chunk_size_invariance` in
// `tests/simd_parity.rs`.
// ============================================================================

/// Run a per-chunk closure across the strip in chunks of `scratch.chunk_size()`.
///
/// All zentone pipelines are per-pixel pure (no neighbor dependencies, no
/// cross-pixel state), so splitting a strip into N chunks produces output
/// equivalent — to within FMA-ordering tolerance — to running it as one strip.
fn chunked_in_out<I, O>(
    scratch: &mut TonemapScratch,
    input: &[I],
    output: &mut [O],
    mut process: impl FnMut(&mut TonemapScratch, &[I], &mut [O]),
) {
    assert_eq!(
        input.len(),
        output.len(),
        "pipeline: input and output strip must have equal length"
    );
    if input.is_empty() {
        return;
    }
    let chunk = scratch.chunk_size();
    let mut start = 0;
    while start < input.len() {
        let end = (start + chunk).min(input.len());
        process(scratch, &input[start..end], &mut output[start..end]);
        start = end;
    }
}

/// Tonemap a PQ-encoded BT.2020 RGB strip to linear sRGB f32 (SIMD).
///
/// Pipeline:
/// PQ EOTF (via `linear-srgb`, `1.0 = 10 000 nits`) → rescale to
/// `tm.input_peak_nits()` (when reported) → `tm.map_strip_simd` and
/// BT.2020→BT.709 matrix (matrix runs before the curve when
/// [`ToneMap::expects_bt709_primaries`] is `true`) → hue-preserving soft clip
/// applied unconditionally (identity on in-gamut pixels).
///
/// `pq_row` and `out` must have equal length. The strip is processed in
/// chunks of `scratch.chunk_size()` pixels, capping working-set memory
/// regardless of input length.
///
/// # Examples
///
/// ```
/// use zentone::{Bt2408Tonemapper, TonemapScratch, pipeline::tonemap_pq_row_simd};
/// let tm = Bt2408Tonemapper::new(4000.0, 1000.0);
/// let mut scratch = TonemapScratch::new();
/// let pq = [[0.58_f32, 0.58, 0.58]; 4];
/// let mut out = [[0.0_f32; 3]; 4];
/// tonemap_pq_row_simd(&mut scratch, &pq, &mut out, &tm);
/// ```
#[inline]
pub fn tonemap_pq_row_simd(
    scratch: &mut TonemapScratch,
    pq_row: &[[f32; 3]],
    out: &mut [[f32; 3]],
    tm: &dyn ToneMap,
) {
    let scale = pq_input_scale(tm);
    chunked_in_out(scratch, pq_row, out, |_, in_chunk, out_chunk| {
        // Stage 1: PQ EOTF — operates on the destination as a flat buffer.
        out_chunk.copy_from_slice(in_chunk);
        linear_srgb::default::pq_to_linear_slice(out_chunk.as_flattened_mut());
        // Stages 2–3: rescale, tone curve, gamut convert, and soft-clip.
        apply_curve_and_gamut(out_chunk, tm, scale);
    });
}

/// Tonemap a PQ-encoded BT.2020 RGBA strip to linear sRGB f32 (SIMD).
///
/// Same pipeline as [`tonemap_pq_row_simd`]; alpha is preserved.
#[inline]
pub fn tonemap_pq_rgba_row_simd(
    scratch: &mut TonemapScratch,
    pq_row: &[[f32; 4]],
    out: &mut [[f32; 4]],
    tm: &dyn ToneMap,
) {
    let scale = pq_input_scale(tm);
    chunked_in_out(scratch, pq_row, out, |scratch, in_chunk, out_chunk| {
        // Stage 1: copy through PQ EOTF using the alpha-preserving slice form.
        out_chunk.copy_from_slice(in_chunk);
        linear_srgb::default::pq_to_linear_rgba_slice(out_chunk.as_flattened_mut());

        // Stages 2–3: tone-map RGB only — gather/scatter through reusable scratch.
        let rgb = scratch.linear_rgb(in_chunk.len());
        for (dst, src) in rgb.iter_mut().zip(out_chunk.iter()) {
            *dst = [src[0], src[1], src[2]];
        }
        apply_curve_and_gamut(rgb, tm, scale);

        // Scatter back, preserving alpha.
        for (dst, mapped) in out_chunk.iter_mut().zip(rgb.iter()) {
            dst[0] = mapped[0];
            dst[1] = mapped[1];
            dst[2] = mapped[2];
        }
    });
}

/// Tonemap an HLG-encoded BT.2020 RGB strip to linear sRGB f32 (SIMD).
///
/// Pipeline:
/// HLG EOTF → spec-correct `hlg_ootf_row_simd` (computed for the system gamma
/// of `display_peak_nits`, `1.0 = display_peak_nits`) → rescale to
/// `tm.input_peak_nits()` (when reported) → `tm.map_strip_simd` and
/// BT.2020→BT.709 matrix (matrix runs before the curve when
/// [`ToneMap::expects_bt709_primaries`] is `true`) → soft-clip OOG.
///
/// `display_peak_nits` is the target display peak; system gamma is derived via
/// [`crate::hlg::hlg_system_gamma`]. The OOTF formula is the spec-correct
/// chromaticity-preserving variant (matches [`HlgOotfMode::Exact`]).
#[inline]
pub fn tonemap_hlg_row_simd(
    scratch: &mut TonemapScratch,
    hlg_row: &[[f32; 3]],
    out: &mut [[f32; 3]],
    tm: &dyn ToneMap,
    display_peak_nits: f32,
) {
    let gamma = crate::hlg::hlg_system_gamma(display_peak_nits);
    let scale = hlg_input_scale(tm, display_peak_nits);
    chunked_in_out(scratch, hlg_row, out, |_, in_chunk, out_chunk| {
        // Stage 1: HLG EOTF (scene-linear).
        out_chunk.copy_from_slice(in_chunk);
        linear_srgb::default::hlg_to_linear_slice(out_chunk.as_flattened_mut());
        // Stage 2: HLG OOTF (display-linear) with spec-correct chromaticity-
        // preserving formula.
        crate::hlg::hlg_ootf_row_simd(out_chunk, gamma);
        // Stages 3–4: rescale, tone curve, gamut convert, and soft-clip.
        apply_curve_and_gamut(out_chunk, tm, scale);
    });
}

/// Tonemap an HLG-encoded BT.2020 RGBA strip to linear sRGB f32 (SIMD).
///
/// Same pipeline as [`tonemap_hlg_row_simd`]; alpha is preserved.
#[inline]
pub fn tonemap_hlg_rgba_row_simd(
    scratch: &mut TonemapScratch,
    hlg_row: &[[f32; 4]],
    out: &mut [[f32; 4]],
    tm: &dyn ToneMap,
    display_peak_nits: f32,
) {
    let gamma = crate::hlg::hlg_system_gamma(display_peak_nits);
    let scale = hlg_input_scale(tm, display_peak_nits);
    chunked_in_out(scratch, hlg_row, out, |scratch, in_chunk, out_chunk| {
        out_chunk.copy_from_slice(in_chunk);
        linear_srgb::default::hlg_to_linear_rgba_slice(out_chunk.as_flattened_mut());

        let rgb = scratch.linear_rgb(in_chunk.len());
        for (dst, src) in rgb.iter_mut().zip(out_chunk.iter()) {
            *dst = [src[0], src[1], src[2]];
        }
        crate::hlg::hlg_ootf_row_simd(rgb, gamma);
        apply_curve_and_gamut(rgb, tm, scale);

        for (dst, mapped) in out_chunk.iter_mut().zip(rgb.iter()) {
            dst[0] = mapped[0];
            dst[1] = mapped[1];
            dst[2] = mapped[2];
        }
    });
}

/// Tonemap a PQ-encoded BT.2020 RGB strip to sRGB-encoded `u8` (SIMD).
///
/// Same pipeline as [`tonemap_pq_row_simd`] up through the soft clip, then a
/// final `linear_to_srgb_u8_slice` (`linear-srgb`) emits sRGB-encoded bytes.
///
/// `pq_row` and `out` must have equal length.
#[inline]
pub fn tonemap_pq_to_srgb8_row_simd(
    scratch: &mut TonemapScratch,
    pq_row: &[[f32; 3]],
    out: &mut [[u8; 3]],
    tm: &dyn ToneMap,
) {
    let scale = pq_input_scale(tm);
    chunked_in_out(scratch, pq_row, out, |scratch, in_chunk, out_chunk| {
        // Stage 1: PQ EOTF on a reusable f32 scratch.
        let linear = scratch.linear_rgb(in_chunk.len());
        linear.copy_from_slice(in_chunk);
        linear_srgb::default::pq_to_linear_slice(linear.as_flattened_mut());
        apply_curve_and_gamut(linear, tm, scale);
        // Stage 2: OETF + u8 quantize. Soft clip leaves every channel in [0, 1].
        linear_srgb::default::linear_to_srgb_u8_slice(
            linear.as_flattened(),
            out_chunk.as_flattened_mut(),
        );
    });
}

/// Tonemap a PQ-encoded BT.2020 RGBA strip to sRGB-encoded `u8` (SIMD).
///
/// Same pipeline as [`tonemap_pq_to_srgb8_row_simd`]; alpha is preserved as
/// a straight `(a * 255).round().clamp(0, 255)` quantization.
#[inline]
pub fn tonemap_pq_to_srgb8_rgba_row_simd(
    scratch: &mut TonemapScratch,
    pq_row: &[[f32; 4]],
    out: &mut [[u8; 4]],
    tm: &dyn ToneMap,
) {
    let scale = pq_input_scale(tm);
    chunked_in_out(scratch, pq_row, out, |scratch, in_chunk, out_chunk| {
        // Hold both scratch buffers simultaneously: linear-RGB f32 for the
        // tone-map stages, u8 staging for the OETF output. Alpha stays on the
        // input pixels — never went through PQ, so it doesn't need scratch.
        let (rgb, rgb_u8) = scratch.linear_and_u8(in_chunk.len());

        // PQ-decode the RGB channels into the linear-RGB scratch.
        // `pq_to_linear_rgba_slice` would force a 4-wide intermediate, but we
        // only need the 3-wide form; gather RGB, decode in place.
        for (dst, src) in rgb.iter_mut().zip(in_chunk.iter()) {
            *dst = [src[0], src[1], src[2]];
        }
        linear_srgb::default::pq_to_linear_slice(rgb.as_flattened_mut());

        apply_curve_and_gamut(rgb, tm, scale);

        // Bulk OETF on RGB into the u8 staging buffer, then scatter+alpha.
        linear_srgb::default::linear_to_srgb_u8_slice(
            rgb.as_flattened(),
            rgb_u8.as_flattened_mut(),
        );
        for ((dst, rgb_byte), src_alpha) in
            out_chunk.iter_mut().zip(rgb_u8.iter()).zip(in_chunk.iter())
        {
            dst[0] = rgb_byte[0];
            dst[1] = rgb_byte[1];
            dst[2] = rgb_byte[2];
            // Alpha never went through PQ — quantize the input alpha directly.
            dst[3] = (src_alpha[3] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        }
    });
}

/// Scale factor converting PQ-decoded linear light (`1.0 = 10 000 nits`) to the
/// tonemapper's expected input domain (`1.0 = tm.input_peak_nits()`).
#[inline]
fn pq_input_scale(tm: &dyn ToneMap) -> f32 {
    match tm.input_peak_nits() {
        Some(peak) if peak.is_finite() && peak > 0.0 => 10_000.0 / peak,
        _ => 1.0,
    }
}

/// Scale factor converting HLG display-linear light (`1.0 = display_peak_nits`)
/// to the tonemapper's expected input domain (`1.0 = tm.input_peak_nits()`).
#[inline]
fn hlg_input_scale(tm: &dyn ToneMap, display_peak_nits: f32) -> f32 {
    if !display_peak_nits.is_finite() || display_peak_nits <= 0.0 {
        return 1.0;
    }
    match tm.input_peak_nits() {
        Some(peak) if peak.is_finite() && peak > 0.0 => display_peak_nits / peak,
        _ => 1.0,
    }
}

/// Rescale linear BT.2020 strip into the tonemapper's unit system, run
/// `tm.map_strip_simd` and `BT2020_TO_BT709` in the curve's expected primary
/// order, and soft-clip out-of-gamut BT.709 pixels.
///
/// `soft_clip_row_simd` is identity-equivalent on in-gamut pixels (verified by
/// the dense `[0, 1]^3` sweep in `tests/gamut_hardening.rs`), so applying it
/// unconditionally avoids the per-call mask buffer + gather/scatter dance and
/// keeps the kernel branch-free on the hot path.
#[inline]
fn apply_curve_and_gamut(strip: &mut [[f32; 3]], tm: &dyn ToneMap, input_scale: f32) {
    if (input_scale - 1.0).abs() > 1e-6 {
        for v in strip.as_flattened_mut() {
            *v *= input_scale;
        }
    }
    if tm.expects_bt709_primaries() {
        apply_matrix_row_simd(&BT2020_TO_BT709, strip);
        tm.map_strip_simd(strip);
        soft_clip_row_simd(strip);
    } else {
        tm.map_strip_simd(strip);
        apply_matrix_row_simd(&BT2020_TO_BT709, strip);
        soft_clip_row_simd(strip);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Bt2408Tonemapper;
    use alloc::vec;

    #[test]
    fn pq_to_linear_srgb_black() {
        let tm = Bt2408Tonemapper::new(4000.0, 1000.0);
        let mut scratch = TonemapScratch::new();
        let pq = [[0.0_f32; 3]];
        let mut out = [[0.0_f32; 3]];
        tonemap_pq_row_simd(&mut scratch, &pq, &mut out, &tm);
        for c in out[0] {
            assert!(c.abs() < 1e-3, "black should stay black: {c}");
        }
    }

    #[test]
    fn pq_to_srgb8_produces_valid_bytes() {
        let tm = Bt2408Tonemapper::new(4000.0, 1000.0);
        let mut scratch = TonemapScratch::new();
        // SDR reference white in PQ: ~0.58
        let pq = [[0.58_f32, 0.58, 0.58]];
        let mut out = [[0u8; 3]];
        tonemap_pq_to_srgb8_row_simd(&mut scratch, &pq, &mut out, &tm);
        // 203 nits in a 4000-nit content range → modest gray after EETF
        assert!(
            out[0][0] > 30 && out[0][0] < 255,
            "SDR white byte: {}",
            out[0][0]
        );
    }

    #[test]
    fn hlg_to_linear_srgb_at_reference_white() {
        let tm = Bt2408Tonemapper::new(4000.0, 1000.0);
        let mut scratch = TonemapScratch::new();
        // HLG 75% = reference white
        let hlg = [[0.75_f32, 0.75, 0.75]];
        let mut out = [[0.0_f32; 3]];
        tonemap_hlg_row_simd(&mut scratch, &hlg, &mut out, &tm, 1000.0);
        for c in out[0] {
            assert!(c.is_finite() && c > 0.0, "HLG ref white: {c}");
        }
    }

    #[test]
    fn rgba_alpha_preserved() {
        let tm = Bt2408Tonemapper::new(4000.0, 1000.0);
        let mut scratch = TonemapScratch::new();
        let pq = [[0.5_f32, 0.5, 0.5, 0.42]];
        let mut out = [[0.0_f32; 4]];
        tonemap_pq_rgba_row_simd(&mut scratch, &pq, &mut out, &tm);
        assert!((out[0][3] - 0.42).abs() < 1e-6);
    }

    #[test]
    fn soft_clip_pipeline_output_in_range() {
        let tm = Bt2408Tonemapper::new(4000.0, 1000.0);
        let mut scratch = TonemapScratch::new();
        let pq = [[0.6_f32, 0.6, 0.6]];
        let mut out = [[0.0_f32; 3]];
        tonemap_pq_row_simd(&mut scratch, &pq, &mut out, &tm);
        for (i, &v) in out[0].iter().enumerate() {
            assert!(
                (0.0..=1.0).contains(&v),
                "soft clip: ch {i} = {v} out of [0,1]"
            );
        }
    }

    #[test]
    fn empty_input_is_noop() {
        let tm = Bt2408Tonemapper::new(4000.0, 1000.0);
        let mut scratch = TonemapScratch::new();
        let pq: [[f32; 3]; 0] = [];
        let mut out: [[f32; 3]; 0] = [];
        tonemap_pq_row_simd(&mut scratch, &pq, &mut out, &tm);
    }

    #[test]
    fn pq_to_srgb8_bt2408_1000_to_203_matches_physical_nits() {
        // zentone#31: PQ-decoded linear light (`1.0 = 10 000 nits`) must be
        // rescaled to `tm.input_peak_nits()` (`1.0 = 1000 nits`) before
        // `Bt2408Tonemapper::new(1000.0, 203.0)`, otherwise 1000-nit HDR peak
        // is treated as 100 nits (severe ~10× underexposure).
        let tm = Bt2408Tonemapper::new(1000.0, 203.0);
        let mut scratch = TonemapScratch::new();
        let pq_203 = linear_srgb::default::linear_to_pq(203.0 / 10_000.0);
        let pq_1000 = linear_srgb::default::linear_to_pq(1000.0 / 10_000.0);
        let pq = [[pq_203; 3], [pq_1000; 3]];
        let mut out = [[0u8; 3]; 2];
        tonemap_pq_to_srgb8_row_simd(&mut scratch, &pq, &mut out, &tm);
        // 203 nits (SDR reference white) should land near sRGB ~229 (not ~106).
        assert!(
            (220..=238).contains(&out[0][0]),
            "203 nits in 1000->203 BT.2408 should map near ~229, got {}",
            out[0][0]
        );
        // 1000 nits (content peak) should land at sRGB 255 (display peak).
        assert!(
            out[1][0] >= 253,
            "1000 nits content peak should map to display peak (~255), got {}",
            out[1][0]
        );
    }

    #[test]
    fn hlg_pipeline_rescales_display_peak_to_curve_domain() {
        // zentone#40: HLG at 1000-nit display peak fed to a 4000->1000 BT.2408
        // curve must scale `1000 / 4000 = 0.25` (so 1000-nit HLG peak stays
        // well below 4000-nit content peak), and scene-referred AgX must get
        // `1000 / 203 ≈ 4.93` at peak (`~1.0` at 75% HLG reference white).
        let tm_bt2408 = Bt2408Tonemapper::new(4000.0, 1000.0);
        let mut scratch = TonemapScratch::new();
        let hlg = [[0.75_f32; 3], [1.0_f32; 3]];
        let mut out = [[0.0_f32; 3]; 2];
        tonemap_hlg_row_simd(&mut scratch, &hlg, &mut out, &tm_bt2408, 1000.0);
        // 75% HLG on a 1000-nit display is ~203 nits -> ~0.203 of 1000-nit output
        // (well below 1.0, and well above 0.05).
        assert!(
            (0.15..=0.30).contains(&out[0][0]),
            "75% HLG (~203 nits) in 4000->1000 BT.2408 got {}",
            out[0][0]
        );
        // 100% HLG = 1000 nits -> in 4000->1000 BT.2408, 1000 nits is below
        // content peak (4000 nits), so output < 0.90 (not pegged at 1.0!).
        assert!(
            out[1][0] > 0.55 && out[1][0] < 0.90,
            "100% HLG (1000 nits) in 4000->1000 BT.2408 got {}",
            out[1][0]
        );

        // AgX expects BT.709 primaries (`expects_bt709_primaries() == true`)
        // and `1.0 = 203 nits`.
        let agx = crate::ToneMapCurve::Agx(crate::AgxLook::Default);
        assert!(agx.expects_bt709_primaries());
        let mut out_agx = [[0.0_f32; 3]; 2];
        tonemap_hlg_row_simd(&mut scratch, &hlg, &mut out_agx, &agx, 1000.0);
        assert!(
            (0.45..=0.80).contains(&out_agx[0][0]),
            "75% HLG (~203 nits = 1.0 diffuse white) through AgX got {}",
            out_agx[0][0]
        );
    }

    #[test]
    fn bt709_curve_converts_primaries_before_tonemap() {
        // zentone#40: `ToneMapCurve::AcesAp1` hardcodes sRGB/BT.709 -> AP1
        // matrices; feeding BT.2020 red through `tonemap_pq_row_simd` must
        // apply `BT2020_TO_BT709` BEFORE `AcesAp1`, matching manual
        // `BT2020 -> BT709 -> AcesAp1 -> soft_clip`.
        let tm = crate::ToneMapCurve::AcesAp1;
        assert!(tm.expects_bt709_primaries());
        let pq_203 = linear_srgb::default::linear_to_pq(203.0 / 10_000.0);
        let src = [[pq_203, 0.0, 0.0]];
        let mut out = [[0.0_f32; 3]];
        let mut scratch = TonemapScratch::new();
        tonemap_pq_row_simd(&mut scratch, &src, &mut out, &tm);

        let lin = linear_srgb::default::pq_to_linear(pq_203) * (10_000.0 / 203.0);
        let expected = crate::gamut::soft_clip(tm.map_rgb(crate::gamut::apply_matrix(
            &BT2020_TO_BT709,
            [lin, 0.0, 0.0],
        )));
        for c in 0..3 {
            assert!(
                (out[0][c] - expected[c]).abs() < 1e-4,
                "AcesAp1 primary order ch {c}: got {} expected {}",
                out[0][c],
                expected[c]
            );
        }
    }

    #[test]
    fn small_chunk_handles_long_strip() {
        let tm = Bt2408Tonemapper::new(4000.0, 1000.0);
        let mut scratch = TonemapScratch::with_chunk_size(8);
        let pq = vec![[0.58_f32, 0.58, 0.58]; 100];
        let mut out = vec![[0.0_f32; 3]; 100];
        tonemap_pq_row_simd(&mut scratch, &pq, &mut out, &tm);
        // Every pixel should be the same neutral gray to within FMA-ordering
        // tolerance — the SIMD body vs scalar tail in `map_strip_simd` can
        // diverge by a few ULP, so chunk boundaries can re-shuffle which
        // pixels land in the body. Bit-equality across chunks isn't required;
        // the chunk-size invariance test in `tests/simd_parity.rs` codifies
        // the actual guarantee (output stays within FMA tolerance regardless
        // of chunk size).
        let first = out[0];
        for (i, p) in out.iter().enumerate() {
            for c in 0..3 {
                let err = (p[c] - first[c]).abs();
                assert!(
                    err < 1e-5,
                    "chunk-boundary divergence at pixel {i}, ch {c}: {} vs {}",
                    p[c],
                    first[c]
                );
            }
        }
    }
}
