//! Color gamut conversion and soft clipping.
//!
//! 3×3 linear-light RGB-to-RGB matrices for BT.709, Display P3, and
//! BT.2020, plus a hue-preserving [`soft_clip`] for out-of-gamut colors.
//!
//! When converting from a wider gamut to a narrower one (e.g., BT.2020 →
//! BT.709), some colors land outside `[0, 1]`. A hard per-channel clamp
//! shifts hue; [`soft_clip`] preserves the channel ratio so hue stays
//! constant. Compose [`apply_matrix`] with [`soft_clip`] for gamut conversion.
//!
//! All matrices are row-major: `out[i] = sum(M[i][j] * in[j])`.
//! Derived from the CIE 1931 xy chromaticities of each primaries set
//! through the standard D65 white point.

// ============================================================================
// Gamut conversion matrices
// ============================================================================

/// Convert linear BT.2020 RGB to linear BT.709 RGB.
///
/// Exact `f32` matrix derived from ITU-T H.273 Table 2 primaries and D65
/// `(0.3127, 0.3290)` white point. Clipping may be needed after conversion —
/// BT.2020 gamut is wider than BT.709, so some colors produce negative BT.709
/// values.
#[allow(clippy::excessive_precision)]
pub const BT2020_TO_BT709: [[f32; 3]; 3] = [
    [1.660491, -0.58764112, -0.072849862],
    [-0.12455048, 1.1328999, -0.0083494224],
    [-0.018150764, -0.1005789, 1.1187297],
];

/// Convert linear BT.709 RGB to linear BT.2020 RGB.
#[allow(clippy::excessive_precision)]
pub const BT709_TO_BT2020: [[f32; 3]; 3] = [
    [0.62740391, 0.32928303, 0.043313067],
    [0.069097288, 0.91954041, 0.011362315],
    [0.016391439, 0.088013306, 0.89559525],
];

/// Convert linear Display P3 RGB to linear BT.709 RGB.
#[allow(clippy::excessive_precision)]
pub const P3_TO_BT709: [[f32; 3]; 3] = [
    [1.2249402, -0.22494018, 0.0],
    [-0.042056955, 1.0420569, 0.0],
    [-0.019637555, -0.078636043, 1.0982736],
];

/// Convert linear BT.709 RGB to linear Display P3 RGB.
#[allow(clippy::excessive_precision)]
pub const BT709_TO_P3: [[f32; 3]; 3] = [
    [0.82246196, 0.17753804, 0.0],
    [0.033194199, 0.96680582, 0.0],
    [0.017082632, 0.072397441, 0.91051996],
];

/// Convert linear BT.2020 RGB to linear Display P3 RGB.
#[allow(clippy::excessive_precision)]
pub const BT2020_TO_P3: [[f32; 3]; 3] = [
    [1.3435782, -0.28217968, -0.061398581],
    [-0.065297455, 1.0757879, -0.010490463],
    [0.0028217873, -0.019598495, 1.0167767],
];

/// Convert linear Display P3 RGB to linear BT.2020 RGB.
#[allow(clippy::excessive_precision)]
pub const P3_TO_BT2020: [[f32; 3]; 3] = [
    [0.75383306, 0.19859737, 0.047569595],
    [0.045743849, 0.94177723, 0.012478931],
    [-0.0012103403, 0.017601717, 0.9836086],
];

/// Apply a 3×3 matrix to an RGB triple (row-major).
#[inline]
pub fn apply_matrix(m: &[[f32; 3]; 3], rgb: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * rgb[0] + m[0][1] * rgb[1] + m[0][2] * rgb[2],
        m[1][0] * rgb[0] + m[1][1] * rgb[1] + m[1][2] * rgb[2],
        m[2][0] * rgb[0] + m[2][1] * rgb[1] + m[2][2] * rgb[2],
    ]
}

/// Apply a 3×3 matrix to a row of interleaved RGB f32 pixels in place.
///
/// `channels` must be 3 (RGB) or 4 (RGBA); row length must be a multiple of
/// it. Alpha (index 3 when `channels == 4`) is left untouched. The `u8` type
/// matches the [`ToneMap`](crate::ToneMap) trait's `channels` parameter so a
/// single `let channels = 3u8;` chains through the gamut → tone-map seam
/// without a cast.
pub fn apply_matrix_row(m: &[[f32; 3]; 3], row: &mut [f32], channels: u8) {
    debug_assert!(channels == 3 || channels == 4);
    for chunk in row.chunks_exact_mut(channels as usize) {
        let rgb = [chunk[0], chunk[1], chunk[2]];
        let out = apply_matrix(m, rgb);
        chunk[0] = out[0];
        chunk[1] = out[1];
        chunk[2] = out[2];
    }
}

// ============================================================================
// Out-of-gamut detection + soft clip
// ============================================================================

/// Returns `true` if any channel is outside `[0, 1]`.
///
/// NaN is treated as in-gamut (NaN comparisons are always false). If you
/// need NaN to be flagged, check separately with `is_nan()` first.
#[inline]
pub fn is_out_of_gamut(rgb: [f32; 3]) -> bool {
    rgb[0] < 0.0 || rgb[0] > 1.0 || rgb[1] < 0.0 || rgb[1] > 1.0 || rgb[2] < 0.0 || rgb[2] > 1.0
}

/// Hue-preserving soft clip for out-of-gamut highlights.
///
/// Sorts channels by magnitude, clamps the max to 1.0, then linearly
/// interpolates the mid channel to preserve the ratio
/// `(mid - min) / (max - min)`. This keeps hue constant while pulling
/// over-range values back into `[0, 1]`.
///
/// # Behaviour at boundaries
///
/// - **Negatives**: under-range values (typical of BT.2020 → BT.709 on
///   saturated colors) are clamped to 0 *before* the hue-preserving step.
///   Negatives do not propagate to the output.
/// - **All-channels-over-range** (`min(r,g,b) > 1`): both `hi` and `lo`
///   are clamped to 1, so the output is `[1, 1, 1]`. This loses chroma
///   but is the only sensible result — the input is "whiter than white"
///   and there is no in-gamut hue ratio to preserve.
/// - **NaN inputs**: `f32::max(NaN, 0.0)` returns 0 in Rust, so any NaN
///   channel becomes 0 after the negative-clamp step. The output is
///   guaranteed finite for any finite-or-NaN input.
/// - **+∞ inputs**: behave like a very large positive — the channel is
///   clamped to 1 and the others rescale to 0 (since `(c - lo) / (hi - lo)`
///   tends to 0 as `hi → ∞`).
/// - **All-equal channels**: the hue ratio is undefined (`(mid-lo)/(hi-lo) = 0/0`);
///   every channel is mapped to `min(hi, 1)`.
///
/// The output is always within `[0, 1]` for any non-NaN input and within
/// `[0, 1] ∪ {NaN}` only if a NaN survives `f32::max` (it does not on
/// stable Rust). [`is_out_of_gamut`] is therefore guaranteed `false` after
/// `soft_clip` on any finite input.
#[inline]
pub fn soft_clip(rgb: [f32; 3]) -> [f32; 3] {
    let [mut r, mut g, mut b] = rgb;

    // Handle negatives first (under-range from gamut matrix).
    r = r.max(0.0);
    g = g.max(0.0);
    b = b.max(0.0);

    // If nothing exceeds 1.0, we're done.
    if r <= 1.0 && g <= 1.0 && b <= 1.0 {
        return [r, g, b];
    }

    // Sort into (max, mid, min) and apply hue-preserving clip.
    // The clip scales max to 1.0 and interpolates mid to keep the
    // ratio (mid - min) / (max - min) constant.
    if r >= g {
        if g > b {
            // r >= g > b
            clip_sorted(&mut r, &mut g, &mut b);
        } else if b > r {
            // b > r >= g
            clip_sorted(&mut b, &mut r, &mut g);
        } else if b > g {
            // r >= b > g
            clip_sorted(&mut r, &mut b, &mut g);
        } else {
            // r >= g == b. Treat as r = hi, g = mid, b = lo (with mid == lo).
            // clip_sorted handles `mid - lo == 0` correctly: the mid lane
            // moves to `new_lo + (new_hi - new_lo) * 0 = new_lo`, so
            // g and b end at min(lo, 1.0) and r ends at min(r, 1.0). This
            // matches the SIMD `soft_clip_tier` formula for the same input.
            // The earlier path mapped all three channels to `min(r, 1)` —
            // wrong for HDR-saturated primaries like `[2.5, 0, 0]` (which
            // should clip to `[1, 0, 0]`, not `[1, 1, 1]`). Fixed here.
            clip_sorted(&mut r, &mut g, &mut b);
        }
    } else if r >= b {
        // g > r >= b
        clip_sorted(&mut g, &mut r, &mut b);
    } else if b > g {
        // b > g > r
        clip_sorted(&mut b, &mut g, &mut r);
    } else {
        // g >= b > r
        clip_sorted(&mut g, &mut b, &mut r);
    }

    [r, g, b]
}

/// Hue-preserving soft-clip with a knee — identity below `knee`, smooth
/// rational rolloff above.
///
/// For values below `knee` on every channel, this is identity (no change
/// to in-gamut colors near the gamut centre). When `max(r, g, b) > knee`,
/// a rational knee compression maps the max channel toward `1.0`:
///
/// ```text
/// range      = 1.0 - knee
/// excess     = max - knee
/// compressed = knee + range · excess / (excess + range)
/// scale      = compressed / max
/// out        = rgb · scale         // all channels share the same scale → hue preserved
/// ```
///
/// The curve is `C¹`-smooth at the knee (slope = 1) and asymptotically
/// approaches `1.0`; output is guaranteed in `[0, 1]` for any
/// non-negative input.
///
/// **Negatives first:** any negative channel is clamped to 0 before the
/// rolloff (same convention as [`soft_clip`]).
///
/// `knee = 0.0` reduces to immediate hue-preserving compression at the
/// boundary (very close to [`soft_clip`] but via max-channel scale, not
/// sort-based interpolation). `knee = 1.0` is identity (no rolloff;
/// out-of-gamut values pass through). Default in
/// [`zenpixels_convert::hdr::HdrToSdr`](https://docs.rs/zenpixels-convert)
/// is `0.95`.
///
/// # Examples
///
/// ```
/// use zentone::gamut::soft_clip_knee;
/// // In-gamut interior (max < knee) → identity.
/// assert_eq!(soft_clip_knee([0.5, 0.5, 0.5], 0.95), [0.5, 0.5, 0.5]);
/// // Above the gamut → hue-preserving rolloff into [0, 1].
/// let out = soft_clip_knee([1.2, 0.6, 0.0], 0.95);
/// for c in out { assert!((0.0..=1.0).contains(&c)); }
/// ```
#[inline]
pub fn soft_clip_knee(rgb: [f32; 3], knee: f32) -> [f32; 3] {
    // Negatives first — same convention as `soft_clip`.
    let r = rgb[0].max(0.0);
    let g = rgb[1].max(0.0);
    let b = rgb[2].max(0.0);
    let knee = knee.clamp(0.0, 1.0);

    let max = r.max(g).max(b);
    // Below the knee on every channel → identity (covers NaN-via-max as
    // well, since the max is the largest of three non-negative values).
    if max <= knee {
        return [r, g, b];
    }
    // knee == 1.0 → no rolloff. Pass through (negatives already clamped).
    let range = 1.0 - knee;
    if range <= 0.0 {
        return [r, g, b];
    }

    let excess = max - knee;
    let compressed = knee + range * excess / (excess + range);
    // `max > knee >= 0` so `max > 0`; the divide is safe.
    let scale = compressed / max;
    [r * scale, g * scale, b * scale]
}

/// Strip variant of [`soft_clip_knee`] — applies the per-pixel rational
/// rolloff to every RGB triple in `rgb` in place.
///
/// The inner loop auto-vectorises under default codegen; no `archmage` /
/// `magetypes` dispatch is needed for the rational rolloff. If a future
/// profile shows the scalar path regressing materially, lift this to a
/// SIMD tier — but for the single-`max` + one-rational per pixel, scalar
/// LLVM output is already tight.
///
/// **RGB-only:** this is `&mut [[f32; 3]]`; for RGBA, drop alpha to the
/// 4-tuple yourself before/after the call (alpha is not luminance-bearing
/// and gamut-clipping it is meaningless).
#[inline]
pub fn soft_clip_knee_strip(rgb: &mut [[f32; 3]], knee: f32) {
    for px in rgb.iter_mut() {
        *px = soft_clip_knee(*px, knee);
    }
}

/// Clip sorted channels (hi >= mid >= lo) to [0, 1] preserving hue.
#[inline(always)]
fn clip_sorted(hi: &mut f32, mid: &mut f32, lo: &mut f32) {
    let new_hi = hi.min(1.0);
    let new_lo = lo.min(1.0);
    if *hi != *lo {
        *mid = new_lo + (new_hi - new_lo) * (*mid - *lo) / (*hi - *lo);
    } else {
        *mid = new_hi;
    }
    *hi = new_hi;
    *lo = new_lo;
}

// ============================================================================
// SIMD strip-form siblings — building blocks for fused tone-mapping pipelines.
// Per-pixel functions above (`apply_matrix`, `soft_clip`, `is_out_of_gamut`)
// remain the parity surface; these strip kernels gather 8 pixels into SOA
// `f32x8` lanes, do the math, and scatter back. The scalar tail falls through
// to the per-pixel reference. Dispatch is via `archmage::incant!` (V4 AVX-512
// where available, V3 AVX2+FMA, NEON, WASM128, scalar).
// ============================================================================

/// Apply a 3×3 matrix to an RGB strip in place (8-pixel SOA SIMD).
///
/// Each pixel is `[r, g, b]`; output = `M * pixel`. SIMD-equivalent to calling
/// [`apply_matrix`] in a loop over `row`. Tail pixels (< 8) fall through to
/// the scalar reference.
///
/// # Examples
///
/// ```
/// use zentone::gamut::{apply_matrix_row_simd, BT2020_TO_BT709};
/// let mut row = [[0.5_f32, 0.3, 0.8], [0.0, 1.0, 0.0]];
/// apply_matrix_row_simd(&BT2020_TO_BT709, &mut row);
/// ```
#[inline]
pub fn apply_matrix_row_simd(matrix: &[[f32; 3]; 3], row: &mut [[f32; 3]]) {
    archmage::incant!(
        crate::simd::blocks::apply_matrix_rgb_tier(matrix, row),
        [v4, v3, neon, wasm128, scalar]
    );
}

/// Apply a 3×3 matrix to an RGBA strip in place; alpha is untouched.
///
/// Each pixel is `[r, g, b, a]`; output = `[M * [r,g,b], a]`. Tail pixels
/// fall through to the scalar reference (alpha preserved).
#[inline]
pub fn apply_matrix_row_simd_rgba(matrix: &[[f32; 3]; 3], row: &mut [[f32; 4]]) {
    archmage::incant!(
        crate::simd::blocks::apply_matrix_rgba_tier(matrix, row),
        [v4, v3, neon, wasm128, scalar]
    );
}

/// Hue-preserving soft clip applied to an RGB strip in place (SIMD).
///
/// SIMD-equivalent to calling [`soft_clip`] per pixel. Negatives are clamped
/// to 0; in-gamut pixels (`max(r,g,b) <= 1`) pass through; over-range pixels
/// are scaled by the same uniform per-channel formula
/// `out = min(lo,1) + (c - lo) * (min(hi,1) - min(lo,1)) / (hi - lo)` so hue
/// is preserved and the result is clamped to `[0, 1]`.
///
/// # Examples
///
/// ```
/// use zentone::gamut::soft_clip_row_simd;
/// let mut row = [[0.8_f32, 1.3, 1.1]];
/// soft_clip_row_simd(&mut row);
/// for c in row[0] { assert!((0.0..=1.0).contains(&c)); }
/// ```
#[inline]
pub fn soft_clip_row_simd(row: &mut [[f32; 3]]) {
    archmage::incant!(
        crate::simd::blocks::soft_clip_tier(row),
        [v4, v3, neon, wasm128, scalar]
    );
}

/// Lane-wise out-of-gamut mask: write `1.0` where any channel is outside
/// `[0, 1]`, else `0.0`.
///
/// `out` must have the same length as `row`. Useful for the fused pipelines
/// that conditionally apply soft clip — reload 8 mask floats into an `f32x8`,
/// compare against `0.5`, and blend the soft-clipped output against the
/// pass-through.
///
/// Returns `1.0`/`0.0` floats rather than a `magetypes::simd::f32x8` mask
/// because the mask type's lane width and bit pattern are tier-specific
/// (they vary across V4 / V3 / NEON / WASM128) — exposing them in the public
/// API would tie users to a particular dispatch tier. Floats compose cleanly
/// with all SIMD pipelines and degrade gracefully to scalar code.
///
/// # Panics
///
/// Panics if `out.len() != row.len()`.
#[inline]
pub fn is_out_of_gamut_mask_simd(row: &[[f32; 3]], out: &mut [f32]) {
    assert_eq!(
        row.len(),
        out.len(),
        "is_out_of_gamut_mask_simd: row and out length must match"
    );
    archmage::incant!(
        crate::simd::blocks::is_out_of_gamut_mask_tier(row, out),
        [v4, v3, neon, wasm128, scalar]
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bt709_bt2020_roundtrip() {
        let rgb = [0.5_f32, 0.3, 0.8];
        let bt2020 = apply_matrix(&BT709_TO_BT2020, rgb);
        let back = apply_matrix(&BT2020_TO_BT709, bt2020);
        for i in 0..3 {
            assert!(
                (back[i] - rgb[i]).abs() < 1e-3,
                "BT.709↔BT.2020 roundtrip[{i}]: {:.5} vs {:.5}",
                back[i],
                rgb[i]
            );
        }
    }

    #[test]
    fn bt709_p3_roundtrip() {
        let rgb = [0.5_f32, 0.3, 0.8];
        let p3 = apply_matrix(&BT709_TO_P3, rgb);
        let back = apply_matrix(&P3_TO_BT709, p3);
        for i in 0..3 {
            assert!(
                (back[i] - rgb[i]).abs() < 1e-3,
                "BT.709↔P3 roundtrip[{i}]: {:.5} vs {:.5}",
                back[i],
                rgb[i]
            );
        }
    }

    #[test]
    fn bt2020_p3_roundtrip() {
        let rgb = [0.5_f32, 0.3, 0.8];
        let p3 = apply_matrix(&BT2020_TO_P3, rgb);
        let back = apply_matrix(&P3_TO_BT2020, p3);
        for i in 0..3 {
            assert!(
                (back[i] - rgb[i]).abs() < 1e-3,
                "BT.2020↔P3 roundtrip[{i}]: {:.5} vs {:.5}",
                back[i],
                rgb[i]
            );
        }
    }

    #[test]
    fn neutral_gray_preserved() {
        // Neutral gray should be unchanged by any gamut conversion
        // (D65 white point is shared).
        let gray = [0.5_f32, 0.5, 0.5];
        for (name, m) in [
            ("709→2020", &BT709_TO_BT2020),
            ("2020→709", &BT2020_TO_BT709),
            ("709→P3", &BT709_TO_P3),
            ("P3→709", &P3_TO_BT709),
        ] {
            let out = apply_matrix(m, gray);
            for (i, &c) in out.iter().enumerate() {
                assert!((c - 0.5).abs() < 0.01, "{name}: gray[{i}] = {c:.5}",);
            }
        }
    }

    #[test]
    fn row_preserves_alpha() {
        let mut row = [0.5_f32, 0.3, 0.8, 0.42];
        apply_matrix_row(&BT709_TO_BT2020, &mut row, 4);
        assert!((row[3] - 0.42).abs() < 1e-6);
    }

    #[test]
    fn soft_clip_in_gamut_is_identity() {
        let rgb = [0.5, 0.3, 0.8];
        let clipped = soft_clip(rgb);
        for i in 0..3 {
            assert!(
                (clipped[i] - rgb[i]).abs() < 1e-7,
                "in-gamut soft_clip changed channel {i}"
            );
        }
    }

    #[test]
    fn soft_clip_clamps_to_unit_range() {
        // Saturated BT.2020 green → BT.709 produces out-of-gamut values.
        let bt2020_green = [0.0, 1.0, 0.0];
        let bt709 = apply_matrix(&BT2020_TO_BT709, bt2020_green);
        // Should have negative r and/or b
        assert!(
            is_out_of_gamut(bt709),
            "BT.2020 pure green should be out of BT.709 gamut"
        );

        let clipped = soft_clip(bt709);
        for (i, &c) in clipped.iter().enumerate() {
            assert!(
                (0.0..=1.0).contains(&c),
                "soft_clip[{i}] = {c} out of [0,1]"
            );
        }
    }

    #[test]
    fn soft_clip_preserves_hue_better_than_hard_clamp() {
        // Over-range color: bright desaturated cyan-ish
        let rgb = [0.8, 1.3, 1.1];
        let clipped = soft_clip(rgb);
        let clamped = [
            rgb[0].clamp(0.0, 1.0),
            rgb[1].clamp(0.0, 1.0),
            rgb[2].clamp(0.0, 1.0),
        ];

        // Both should be in [0, 1]
        for &c in &clipped {
            assert!((0.0..=1.0).contains(&c));
        }

        // Soft clip should preserve the channel ordering (hue direction)
        // Original: g > b > r. Clipped should maintain g >= b >= r.
        assert!(clipped[1] >= clipped[2], "soft_clip: g should be >= b");
        assert!(clipped[2] >= clipped[0], "soft_clip: b should be >= r");

        // Hard clamp collapses g and b to 1.0, losing the relationship.
        // Soft clip should keep them different.
        assert!(
            (clipped[1] - clipped[2]).abs() > 0.01,
            "soft_clip should maintain g-b difference, got g={} b={}",
            clipped[1],
            clipped[2]
        );
        // Hard clamp: g=1.0, b=1.0 — difference is 0.
        assert!(
            (clamped[1] - clamped[2]).abs() < 1e-6,
            "hard clamp should collapse g and b"
        );
    }

    // ------------------------------------------------------------------
    // soft_clip_knee
    // ------------------------------------------------------------------

    #[test]
    fn soft_clip_knee_interior_is_identity() {
        // All channels below the knee → identity.
        let knee = 0.95;
        for rgb in [
            [0.0_f32, 0.0, 0.0],
            [0.1, 0.2, 0.3],
            [0.5, 0.5, 0.5],
            [0.94, 0.5, 0.0],
        ] {
            let out = soft_clip_knee(rgb, knee);
            for i in 0..3 {
                assert!(
                    (out[i] - rgb[i]).abs() < 1e-7,
                    "interior identity failed at {rgb:?}[{i}]: {out:?}"
                );
            }
        }
    }

    #[test]
    fn soft_clip_knee_at_exactly_knee_is_identity() {
        // Channel exactly at the knee → still identity (the rolloff
        // condition is `max > knee`, strictly).
        let knee = 0.95;
        let rgb = [knee, 0.5, 0.0];
        let out = soft_clip_knee(rgb, knee);
        for i in 0..3 {
            assert!(
                (out[i] - rgb[i]).abs() < 1e-7,
                "identity-at-knee failed [{i}]: {out:?}"
            );
        }
    }

    #[test]
    fn soft_clip_knee_rolls_off_above_knee() {
        let knee = 0.95;
        let rgb = [1.2_f32, 0.6, 0.0];
        let out = soft_clip_knee(rgb, knee);
        for c in out {
            assert!((0.0..=1.0).contains(&c), "out of [0,1]: {out:?}");
        }
        // Max channel must have been compressed below 1.0.
        let max = out[0].max(out[1]).max(out[2]);
        assert!(max < 1.0, "expected max < 1.0, got {max}");
    }

    #[test]
    fn soft_clip_knee_preserves_hue() {
        // After compression, channel ratios are preserved (single per-pixel
        // scale → r/g, r/b are unchanged).
        let knee = 0.8;
        let rgb = [2.0_f32, 1.0, 0.5];
        let out = soft_clip_knee(rgb, knee);
        // Original ratios: r:g = 2:1, g:b = 2:1.
        // After scale, the ratios should be the same.
        assert!((out[0] / out[1] - 2.0).abs() < 1e-4);
        assert!((out[1] / out[2] - 2.0).abs() < 1e-4);
    }

    #[test]
    fn soft_clip_knee_clamps_negatives_to_zero() {
        let out = soft_clip_knee([-0.5_f32, 1.3, 0.2], 0.95);
        assert_eq!(out[0], 0.0);
        for c in out {
            assert!((0.0..=1.0).contains(&c));
        }
    }

    #[test]
    fn soft_clip_knee_degenerate_knee_zero() {
        // knee = 0.0 → immediate hue-preserving compression at the
        // boundary. Output must be in [0, 1] for any non-negative input,
        // and ratios preserved.
        let knee = 0.0_f32;
        let rgb = [2.0_f32, 1.0, 0.5];
        let out = soft_clip_knee(rgb, knee);
        for c in out {
            assert!((0.0..=1.0).contains(&c), "knee=0 out of [0,1]: {out:?}");
        }
        // Ratios preserved.
        assert!((out[0] / out[1] - 2.0).abs() < 1e-4);
    }

    #[test]
    fn soft_clip_knee_degenerate_knee_one() {
        // knee = 1.0 → no rolloff; pass through (out-of-gamut values
        // are not compressed, only negatives are clamped).
        let knee = 1.0_f32;
        let rgb = [1.5_f32, 0.3, -0.2];
        let out = soft_clip_knee(rgb, knee);
        assert_eq!(out[0], 1.5);
        assert_eq!(out[1], 0.3);
        assert_eq!(out[2], 0.0); // negative clamped
    }

    #[test]
    fn soft_clip_knee_midrange_knee() {
        // knee = 0.5 — typical midpoint.
        let knee = 0.5_f32;
        let rgb = [0.8_f32, 0.5, 0.2];
        let out = soft_clip_knee(rgb, knee);
        for c in out {
            assert!((0.0..=1.0).contains(&c));
        }
        // Max channel (0.8 > knee) got compressed; below-knee channels
        // got scaled proportionally — but the per-pixel scale is < 1.0
        // so all outputs shrink (still hue-preserving).
        assert!(out[0] < 0.8);
    }

    #[test]
    fn soft_clip_knee_asymptote_at_unit() {
        // Very large input → output asymptotes toward 1.0 (and is in
        // [0, 1]).
        let knee = 0.95_f32;
        let out = soft_clip_knee([1e6_f32, 5e5, 1e5], knee);
        for c in out {
            assert!((0.0..=1.0).contains(&c), "asymptote escape: {c}");
        }
    }

    #[test]
    fn soft_clip_knee_strip_matches_per_pixel() {
        let knee = 0.92_f32;
        let pixels = [
            [0.0_f32, 0.0, 0.0],
            [0.5, 0.5, 0.5],
            [1.2, 0.7, 0.0],
            [0.9, 1.1, 1.05],
            [-0.1, 1.5, 0.4],
        ];
        let expected: alloc::vec::Vec<[f32; 3]> =
            pixels.iter().map(|&p| soft_clip_knee(p, knee)).collect();
        let mut actual = pixels.to_vec();
        soft_clip_knee_strip(&mut actual, knee);
        for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
            for k in 0..3 {
                assert!(
                    (a[k] - e[k]).abs() < 1e-7,
                    "strip vs per-pixel mismatch px[{i}]ch[{k}]: {a:?} vs {e:?}"
                );
            }
        }
    }

    #[test]
    fn soft_clip_knee_output_in_unit_range_for_random_inputs() {
        // Sweep a grid of inputs (both in- and out-of-gamut, with
        // negatives) and assert output is in [0, 1] for any knee value
        // in [0, 1). `knee == 1.0` is documented as identity (no rolloff;
        // out-of-gamut values pass through), so it's excluded.
        let knees = [0.0_f32, 0.3, 0.5, 0.8, 0.95];
        for knee in knees {
            for &r in &[-0.5_f32, 0.0, 0.5, 0.95, 1.0, 1.5, 5.0] {
                for &g in &[-0.5_f32, 0.0, 0.5, 0.95, 1.0, 1.5, 5.0] {
                    for &b in &[-0.5_f32, 0.0, 0.5, 0.95, 1.0, 1.5, 5.0] {
                        let out = soft_clip_knee([r, g, b], knee);
                        for c in out {
                            assert!(
                                c.is_finite() && (0.0..=1.0).contains(&c),
                                "knee={knee} rgb=[{r},{g},{b}] -> [{},{},{}] (c={c})",
                                out[0],
                                out[1],
                                out[2]
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn soft_clip_bt2020_saturated() {
        // Saturated BT.2020 colors should come out in [0,1] after matrix + soft_clip.
        let colors = [
            [1.0_f32, 0.0, 0.0], // BT.2020 red
            [0.0, 1.0, 0.0],     // BT.2020 green
            [0.0, 0.0, 1.0],     // BT.2020 blue
            [1.0, 1.0, 0.0],     // BT.2020 yellow
            [0.0, 1.0, 1.0],     // BT.2020 cyan
        ];
        for color in &colors {
            let out = soft_clip(apply_matrix(&BT2020_TO_BT709, *color));
            for (i, &c) in out.iter().enumerate() {
                assert!(
                    (0.0..=1.0).contains(&c),
                    "BT.2020 {color:?} → BT.709 clip[{i}] = {c}"
                );
            }
        }
    }

    #[test]
    fn gamut_matrices_preserve_d65_white_and_correct_bt2020_p3_signs() {
        // Regression test for #33: exact ITU-T H.273 D65 matrices with unit row sums
        // and correct signs on BT2020_TO_P3[2][0] (+) / P3_TO_BT2020[2][0] (-).
        assert!(
            BT2020_TO_P3[2][0] > 0.0,
            "BT2020_TO_P3[2][0] must be positive"
        );
        assert!(
            P3_TO_BT2020[2][0] < 0.0,
            "P3_TO_BT2020[2][0] must be negative"
        );
        for (name, m) in [
            ("BT2020_TO_BT709", &BT2020_TO_BT709),
            ("BT709_TO_BT2020", &BT709_TO_BT2020),
            ("P3_TO_BT709", &P3_TO_BT709),
            ("BT709_TO_P3", &BT709_TO_P3),
            ("BT2020_TO_P3", &BT2020_TO_P3),
            ("P3_TO_BT2020", &P3_TO_BT2020),
        ] {
            let white = apply_matrix(m, [1.0, 1.0, 1.0]);
            for (ch, &v) in white.iter().enumerate() {
                assert!(
                    (v - 1.0).abs() < 1e-6,
                    "{name} D65 white[{ch}] drifted to {v}"
                );
            }
        }
    }

    #[test]
    fn soft_clip_row_simd_maps_nan_to_zero_across_body_and_tail() {
        let mut row = [[f32::NAN, 0.5, 1.5]; 11];
        soft_clip_row_simd(&mut row);
        for (i, px) in row.iter().enumerate() {
            assert_eq!(*px, soft_clip([f32::NAN, 0.5, 1.5]), "mismatch at px {i}");
            assert!(px.iter().all(|c| c.is_finite() && (0.0..=1.0).contains(c)));
        }
    }
}
