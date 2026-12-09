//! `#[archmage::magetypes]` strip kernels for the transcendental-using
//! tonemapper curves: BT.2408, BT.2446 B/C, and `CompiledFilmicSpline`.
//!
//! These are wired up by `ToneMap::map_strip_simd` overrides in each curve's
//! own module — see the trait method default in `tone_map.rs` for the
//! contract. Each kernel processes 8 RGB pixels per chunk in SOA form
//! (gather, math, scatter); the strip's scalar tail falls back to the
//! per-pixel `ToneMap::map_rgb` reference for boundary parity.
//!
//! BT.2446 Method A used to live here as `bt2446a_tier`; it moved (with its
//! POW24 polynomial coefficients) to
//! `zenpixels_convert::hdr::bt2446a_simd::bt2446a_tier` when the curve was
//! extracted out of zentone.
//!
//! ## Tier annotations
//!
//! Kernels that call `f32x8::pow_midp` / `log2_midp` / `exp2_midp` omit
//! `v4(cfg(avx512))` — magetypes 0.9.22 doesn't implement
//! `F32x8Convert for X64V4Token`, so AVX-512 cannot resolve those entry
//! points on a 256-bit `f32x8`. AVX-512 hardware still picks the V3 (AVX2)
//! path safely. Once magetypes adds the impl, every kernel here gains the
//! v4 tier on the next bump with zero source changes.

use crate::filmic_spline::FILMIC_RATIO_LIMIT;
use crate::math::{expf, log2f, sqrtf};

// ============================================================================
// BT.2408 — PQ-domain Hermite EETF, YRGB and MaxRGB application spaces.
// ============================================================================

/// All BT.2408 spline coefficients pre-extracted from `Bt2408Tonemapper`.
#[derive(Clone, Copy)]
pub(crate) struct Bt2408Params {
    pub luma: [f32; 3],
    pub content_max_nits: f32,
    pub display_max_nits: f32,
    pub content_min_pq: f32,
    pub content_range_pq: f32,
    pub inv_content_range_pq: f32,
    pub min_lum: f32,
    pub max_lum: f32,
    pub ks: f32,
    pub one_minus_ks: f32,
    pub inv_one_minus_ks: f32,
    pub normalizer: f32,
}

/// Apply the PQ-domain Hermite EETF + black-level lift in place on a slice of
/// PQ code values `s` (`linear_to_pq(signal_nits / 10000)`), producing `e4`
/// ready for `linear_srgb::default::pq_to_linear_slice`.
#[archmage::magetypes(define(f32x8), v3, neon, wasm128, scalar)]
fn bt2408_pq_eetf_tier(token: Token, pq: &mut [f32], p: &Bt2408Params) {
    let zero = f32x8::zero_t(token);
    let one = f32x8::splat_t(token, 1.0);
    let cmin_pq = f32x8::splat_t(token, p.content_min_pq);
    let inv_range = f32x8::splat_t(token, p.inv_content_range_pq);
    let range_pq = f32x8::splat_t(token, p.content_range_pq);
    let min_lum = f32x8::splat_t(token, p.min_lum);
    let max_lum = f32x8::splat_t(token, p.max_lum);
    let ks = f32x8::splat_t(token, p.ks);
    let one_minus_ks = f32x8::splat_t(token, p.one_minus_ks);
    let inv_one_minus_ks = f32x8::splat_t(token, p.inv_one_minus_ks);
    let two = f32x8::splat_t(token, 2.0);
    let three = f32x8::splat_t(token, 3.0);
    let neg_two = f32x8::splat_t(token, -2.0);

    let (chunks, remainder) = pq.as_chunks_mut::<8>();
    for chunk in chunks {
        let s = f32x8::load_t(token, chunk);
        let normalized_pq = ((s - cmin_pq) * inv_range).min(one).max(zero);

        let t_b = (normalized_pq - ks) * inv_one_minus_ks;
        let t_b_2 = t_b * t_b;
        let t_b_3 = t_b_2 * t_b;
        let spline = (two * t_b_3 - three * t_b_2 + one) * ks
            + (t_b_3 - two * t_b_2 + t_b) * one_minus_ks
            + (neg_two * t_b_3 + three * t_b_2) * max_lum;
        let in_knee = normalized_pq.simd_lt(ks);
        let e2 = f32x8::blend(in_knee, normalized_pq, spline);

        let one_minus_e2 = one - e2;
        let one_minus_e2_2 = one_minus_e2 * one_minus_e2;
        let e3 = min_lum * (one_minus_e2_2 * one_minus_e2_2) + e2;

        let e4 = (e3 * range_pq + cmin_pq).max(zero).min(one);
        e4.store(chunk);
    }
    for s in remainder.iter_mut() {
        let normalized_pq = ((*s - p.content_min_pq) * p.inv_content_range_pq).clamp(0.0, 1.0);
        let e2 = if normalized_pq < p.ks {
            normalized_pq
        } else {
            let t_b = (normalized_pq - p.ks) * p.inv_one_minus_ks;
            let t_b_2 = t_b * t_b;
            let t_b_3 = t_b_2 * t_b;
            (2.0 * t_b_3 - 3.0 * t_b_2 + 1.0) * p.ks
                + (t_b_3 - 2.0 * t_b_2 + t_b) * p.one_minus_ks
                + (-2.0 * t_b_3 + 3.0 * t_b_2) * p.max_lum
        };
        let one_minus_e2 = 1.0 - e2;
        let one_minus_e2_2 = one_minus_e2 * one_minus_e2;
        let e3 = p.min_lum * (one_minus_e2_2 * one_minus_e2_2) + e2;
        *s = (e3 * p.content_range_pq + p.content_min_pq).clamp(0.0, 1.0);
    }
}

/// Apply BT.2408 YRGB or MaxRGB tone mapping over a strip using `linear-srgb`'s
/// rational-polynomial SIMD PQ OETF/EOTF (avoiding `pow_midp`'s ~470×
/// cancellation amplification near peak PQ) plus the SIMD Hermite EETF stage.
#[inline]
fn bt2408_strip_impl<const MAX_RGB: bool>(row: &mut [[f32; 3]], p: &Bt2408Params) {
    if p.content_max_nits <= p.display_max_nits {
        for px in row.iter_mut() {
            let signal = if MAX_RGB {
                px[0].max(px[1]).max(px[2])
            } else {
                p.luma[0] * px[0] + p.luma[1] * px[1] + p.luma[2] * px[2]
            };
            if signal * p.content_max_nits <= 0.0 {
                *px = [0.0, 0.0, 0.0];
            } else {
                px[0] *= p.normalizer;
                px[1] *= p.normalizer;
                px[2] *= p.normalizer;
            }
        }
        return;
    }

    const CHUNK: usize = 256;
    const INV_10000: f32 = 1.0 / 10000.0;
    const CUTOFF: f32 = 1e-6;

    let mut sig_buf = [0.0_f32; CHUNK];
    let mut pq_buf = [0.0_f32; CHUNK];

    for chunk in row.chunks_mut(CHUNK) {
        let n = chunk.len();
        for (i, px) in chunk.iter().enumerate() {
            let signal = if MAX_RGB {
                px[0].max(px[1]).max(px[2])
            } else {
                p.luma[0] * px[0] + p.luma[1] * px[1] + p.luma[2] * px[2]
            };
            let signal_nits = signal * p.content_max_nits;
            sig_buf[i] = signal_nits;
            pq_buf[i] = (signal_nits * INV_10000).max(0.0);
        }

        let pq_slice = &mut pq_buf[..n];
        linear_srgb::default::linear_to_pq_slice(pq_slice);
        archmage::incant!(
            bt2408_pq_eetf_tier(pq_slice, p),
            [v3, neon, wasm128, scalar]
        );
        linear_srgb::default::pq_to_linear_slice(pq_slice);

        for (i, px) in chunk.iter_mut().enumerate() {
            let signal_nits = sig_buf[i];
            if signal_nits <= 0.0 {
                *px = [0.0, 0.0, 0.0];
                continue;
            }
            let d4 = pq_slice[i] * 10000.0;
            let new_lum = d4.min(p.display_max_nits).max(0.0);
            let scale = if signal_nits <= CUTOFF {
                p.normalizer
            } else {
                (new_lum / signal_nits) * p.normalizer
            };
            px[0] *= scale;
            px[1] *= scale;
            px[2] *= scale;
        }
    }
}

pub(crate) fn bt2408_yrgb_strip(row: &mut [[f32; 3]], p: &Bt2408Params) {
    bt2408_strip_impl::<false>(row, p);
}

pub(crate) fn bt2408_maxrgb_strip(row: &mut [[f32; 3]], p: &Bt2408Params) {
    bt2408_strip_impl::<true>(row, p);
}

/// Apply ITU-R BT.2390-12 §5.4.1 / BT.2100-3 Table 6 `ICtCp` PQ-domain EETF
/// over a strip using vectorized `linear-srgb` PQ OETF/EOTF slices + SIMD
/// Hermite EETF.
pub(crate) fn bt2408_ictcp_strip(row: &mut [[f32; 3]], p: &Bt2408Params) {
    if p.content_max_nits <= p.display_max_nits {
        for px in row.iter_mut() {
            px[0] = (px[0].max(0.0) * p.normalizer).min(1.0);
            px[1] = (px[1].max(0.0) * p.normalizer).min(1.0);
            px[2] = (px[2].max(0.0) * p.normalizer).min(1.0);
        }
        return;
    }

    const CHUNK: usize = 256;
    const INV_4096_10K: f32 = 1.0 / (4096.0 * 10000.0);
    const INV_4096: f32 = 1.0 / 4096.0;
    let inv_disp = 1.0 / p.display_max_nits;

    let mut lms_buf = [0.0_f32; CHUNK * 3];
    let mut i_in_buf = [0.0_f32; CHUNK];
    let mut i_out_buf = [0.0_f32; CHUNK];
    let mut ct_buf = [0.0_f32; CHUNK];
    let mut cp_buf = [0.0_f32; CHUNK];
    let mut zero_mask = [false; CHUNK];

    for chunk in row.chunks_mut(CHUNK) {
        let n = chunk.len();
        for (i, px) in chunk.iter().enumerate() {
            let r = (px[0].max(0.0) * p.content_max_nits).min(10000.0);
            let g = (px[1].max(0.0) * p.content_max_nits).min(10000.0);
            let b = (px[2].max(0.0) * p.content_max_nits).min(10000.0);
            zero_mask[i] = r == 0.0 && g == 0.0 && b == 0.0;
            let base = i * 3;
            lms_buf[base] = (1688.0 * r + 2146.0 * g + 262.0 * b) * INV_4096_10K;
            lms_buf[base + 1] = (683.0 * r + 2951.0 * g + 462.0 * b) * INV_4096_10K;
            lms_buf[base + 2] = (99.0 * r + 309.0 * g + 3688.0 * b) * INV_4096_10K;
        }

        linear_srgb::default::linear_to_pq_slice(&mut lms_buf[..n * 3]);

        for i in 0..n {
            let base = i * 3;
            let lp = lms_buf[base];
            let mp = lms_buf[base + 1];
            let sp = lms_buf[base + 2];
            let i_in = 0.5 * (lp + mp);
            i_in_buf[i] = i_in;
            i_out_buf[i] = i_in;
            ct_buf[i] = (6610.0 * lp - 13613.0 * mp + 7003.0 * sp) * INV_4096;
            cp_buf[i] = (17933.0 * lp - 17390.0 * mp - 543.0 * sp) * INV_4096;
        }

        archmage::incant!(
            bt2408_pq_eetf_tier(&mut i_out_buf[..n], p),
            [v3, neon, wasm128, scalar]
        );

        for i in 0..n {
            let i_in = i_in_buf[i];
            let i_out = i_out_buf[i];
            let chroma_scale = if i_in > 1e-6 && i_out > 0.0 {
                (i_out / i_in).min(i_in / i_out)
            } else {
                0.0
            };
            let ct = ct_buf[i] * chroma_scale;
            let cp = cp_buf[i] * chroma_scale;
            let base = i * 3;
            lms_buf[base] = (i_out + 0.008_609_037 * ct + 0.111_029_625 * cp).clamp(0.0, 1.0);
            lms_buf[base + 1] = (i_out - 0.008_609_037 * ct - 0.111_029_625 * cp).clamp(0.0, 1.0);
            lms_buf[base + 2] = (i_out + 0.560_031_34 * ct - 0.320_627_18 * cp).clamp(0.0, 1.0);
        }

        linear_srgb::default::pq_to_linear_slice(&mut lms_buf[..n * 3]);

        for (i, px) in chunk.iter_mut().enumerate() {
            if zero_mask[i] {
                *px = [0.0, 0.0, 0.0];
                continue;
            }
            let base = i * 3;
            let l_out = lms_buf[base] * 10000.0;
            let m_out = lms_buf[base + 1] * 10000.0;
            let s_out = lms_buf[base + 2] * 10000.0;
            px[0] = ((3.436_606_6 * l_out - 2.506_452 * m_out + 0.069_845_42 * s_out) * inv_disp)
                .clamp(0.0, 1.0);
            px[1] = ((-0.791_329_56 * l_out + 1.983_600_5 * m_out - 0.192_270_9 * s_out)
                * inv_disp)
                .clamp(0.0, 1.0);
            px[2] = ((-0.025_949_9 * l_out - 0.098_913_714 * m_out + 1.124_863_6 * s_out)
                * inv_disp)
                .clamp(0.0, 1.0);
        }
    }
}

/// Apply per-channel `R'G'B'` PQ-domain BT.2390 / BT.2408 EETF over a strip.
pub(crate) fn bt2408_rgb_strip(row: &mut [[f32; 3]], p: &Bt2408Params) {
    if p.content_max_nits <= p.display_max_nits {
        for px in row.iter_mut() {
            px[0] = (px[0].max(0.0) * p.normalizer).min(1.0);
            px[1] = (px[1].max(0.0) * p.normalizer).min(1.0);
            px[2] = (px[2].max(0.0) * p.normalizer).min(1.0);
        }
        return;
    }

    const CHUNK: usize = 256;
    const INV_10000: f32 = 1.0 / 10000.0;
    let inv_disp = 1.0 / p.display_max_nits;
    let mut pq_buf = [0.0_f32; CHUNK * 3];

    for chunk in row.chunks_mut(CHUNK) {
        let n = chunk.len() * 3;
        let flat = chunk.as_flattened_mut();
        for (dst, &src) in pq_buf[..n].iter_mut().zip(flat.iter()) {
            *dst = if src > 0.0 {
                (src * p.content_max_nits).min(10000.0) * INV_10000
            } else {
                0.0
            };
        }
        let pq_slice = &mut pq_buf[..n];
        linear_srgb::default::linear_to_pq_slice(pq_slice);
        archmage::incant!(
            bt2408_pq_eetf_tier(pq_slice, p),
            [v3, neon, wasm128, scalar]
        );
        linear_srgb::default::pq_to_linear_slice(pq_slice);
        for (dst, &lin) in flat.iter_mut().zip(pq_slice.iter()) {
            *dst = if *dst > 0.0 {
                (lin * 10000.0 * inv_disp).clamp(0.0, 1.0)
            } else {
                0.0
            };
        }
    }
}

/// Apply per-channel PQ-domain BT.2390 EETF on an interleaved RGB (`ch=3`) or
/// RGBA (`ch=4`, alpha preserved) slice.
pub(crate) fn bt2390_pq_row(row: &mut [f32], ch: usize, p: &Bt2408Params) {
    if ch == 3 {
        let (strip, _) = row.as_chunks_mut::<3>();
        bt2408_rgb_strip(strip, p);
        return;
    }
    if ch != 4 {
        return;
    }
    if p.content_max_nits <= p.display_max_nits {
        for px in row.chunks_exact_mut(4) {
            px[0] = (px[0].max(0.0) * p.normalizer).min(1.0);
            px[1] = (px[1].max(0.0) * p.normalizer).min(1.0);
            px[2] = (px[2].max(0.0) * p.normalizer).min(1.0);
        }
        return;
    }

    const CHUNK: usize = 256;
    const INV_10000: f32 = 1.0 / 10000.0;
    let inv_disp = 1.0 / p.display_max_nits;
    let mut pq_buf = [0.0_f32; CHUNK * 3];

    for chunk in row.chunks_mut(CHUNK * 4) {
        let n_px = chunk.len() / 4;
        for (i, px) in chunk.chunks_exact(4).enumerate() {
            let base = i * 3;
            for c in 0..3 {
                pq_buf[base + c] = if px[c] > 0.0 {
                    (px[c] * p.content_max_nits).min(10000.0) * INV_10000
                } else {
                    0.0
                };
            }
        }
        let pq_slice = &mut pq_buf[..n_px * 3];
        linear_srgb::default::linear_to_pq_slice(pq_slice);
        archmage::incant!(
            bt2408_pq_eetf_tier(pq_slice, p),
            [v3, neon, wasm128, scalar]
        );
        linear_srgb::default::pq_to_linear_slice(pq_slice);
        for (i, px) in chunk.chunks_exact_mut(4).enumerate() {
            let base = i * 3;
            for c in 0..3 {
                px[c] = if px[c] > 0.0 {
                    (pq_slice[base + c] * 10000.0 * inv_disp).clamp(0.0, 1.0)
                } else {
                    0.0
                };
            }
        }
    }
}

// ============================================================================
// BT.2020 luma weights — shared by every BT.2446 method's strip kernel.
// (Method A used to live here; it moved to zenpixels_convert::hdr.)
// ============================================================================

/// BT.2020 luma weights (used by BT.2446 Method B and Method C strip kernels).
const LR_2020: f32 = 0.2627;
const LG_2020: f32 = 0.6780;
const LB_2020: f32 = 0.0593;

// ============================================================================
// BT.2446 Method B — chromaticity-preserving log roll-off.
// ============================================================================

#[archmage::magetypes(define(f32x8), v3, neon, wasm128, scalar)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn bt2446b_tier(
    token: Token,
    row: &mut [[f32; 3]],
    breakpoint: f32,
    gain: f32,
    log_scale: f32,
    log_offset: f32,
    log_shift: f32,
    ln_ref: f32,
) {
    let zero = f32x8::zero_t(token);
    let one = f32x8::splat_t(token, 1.0);
    let lr = f32x8::splat_t(token, LR_2020);
    let lg = f32x8::splat_t(token, LG_2020);
    let lb = f32x8::splat_t(token, LB_2020);
    let bp = f32x8::splat_t(token, breakpoint);
    let log2_ref = f32x8::splat_t(token, ln_ref / core::f32::consts::LN_2);
    let gain_v = f32x8::splat_t(token, gain);
    let log_scale_v = f32x8::splat_t(token, log_scale);
    let log_offset_v = f32x8::splat_t(token, log_offset);
    let log_shift_v = f32x8::splat_t(token, log_shift);
    let pos_eps = f32x8::splat_t(token, f32::MIN_POSITIVE);
    let fmax = f32x8::splat_t(token, f32::MAX);
    let ln2 = f32x8::splat_t(token, core::f32::consts::LN_2);
    let has_log = log_scale > 0.0;

    let mut iter = row.chunks_exact_mut(8);
    for chunk in &mut iter {
        let mut ra = [0.0_f32; 8];
        let mut ga = [0.0_f32; 8];
        let mut ba = [0.0_f32; 8];
        for (i, px) in chunk.iter().enumerate() {
            ra[i] = px[0];
            ga[i] = px[1];
            ba[i] = px[2];
        }
        let r = f32x8::load_t(token, &ra);
        let g = f32x8::load_t(token, &ga);
        let b = f32x8::load_t(token, &ba);
        let y = (lr * r + lg * g + lb * b).min(fmax);
        let y_safe = y.max(pos_eps);

        let lo_branch = gain_v * y;
        let hi_branch = if has_log {
            let arg = (y + log_shift_v).max(pos_eps);
            let ln_v = (arg.log2_midp() - log2_ref) * ln2;
            log_scale_v * ln_v + log_offset_v
        } else {
            log_offset_v
        };
        let below = y.simd_lt(bp);
        let y_sdr = f32x8::blend(below, lo_branch, hi_branch);

        let ratio = y_sdr / y_safe;
        let r_out = (r * ratio).max(zero).min(one);
        let g_out = (g * ratio).max(zero).min(one);
        let b_out = (b * ratio).max(zero).min(one);

        let pos = y.simd_gt(zero);
        let or_arr = f32x8::blend(pos, r_out, zero).to_array();
        let og_arr = f32x8::blend(pos, g_out, zero).to_array();
        let ob_arr = f32x8::blend(pos, b_out, zero).to_array();
        for (i, px) in chunk.iter_mut().enumerate() {
            px[0] = or_arr[i];
            px[1] = og_arr[i];
            px[2] = ob_arr[i];
        }
    }
    for px in iter.into_remainder().iter_mut() {
        *px = crate::bt2446b::bt2446b_scalar(
            *px, breakpoint, gain, log_scale, log_offset, log_shift, ln_ref,
        );
    }
}

// ============================================================================
// BT.2446 Method C — piecewise linear+log with crosstalk + inverse crosstalk.
// ============================================================================

#[archmage::magetypes(define(f32x8), v3, neon, wasm128, scalar)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn bt2446c_tier(
    token: Token,
    row: &mut [[f32; 3]],
    k1: f32,
    k2: f32,
    k3: f32,
    k4: f32,
    y_ip: f32,
    alpha: f32,
    hdr_peak_nits: f32,
    sdr_peak_nits: f32,
) {
    let zero = f32x8::zero_t(token);
    let lr = f32x8::splat_t(token, LR_2020);
    let lg = f32x8::splat_t(token, LG_2020);
    let lb = f32x8::splat_t(token, LB_2020);

    let a = alpha;
    let d = 1.0 - 2.0 * a;
    let a_v = f32x8::splat_t(token, a);
    let d_v = f32x8::splat_t(token, d);
    let do_crosstalk = a > 0.0;

    let denom = 1.0 - 3.0 * a;
    let do_inv_crosstalk = do_crosstalk && denom.abs() >= 1e-6;
    let inv_a = if do_inv_crosstalk { -a / denom } else { 0.0 };
    let inv_d = 1.0 - 2.0 * inv_a;
    let inv_a_v = f32x8::splat_t(token, inv_a);
    let inv_d_v = f32x8::splat_t(token, inv_d);

    let k1_v = f32x8::splat_t(token, k1);
    let k2_v = f32x8::splat_t(token, k2);
    let k3_v = f32x8::splat_t(token, k3);
    let k4_v = f32x8::splat_t(token, k4);
    let y_ip_v = f32x8::splat_t(token, y_ip);
    let inv_y_ip = f32x8::splat_t(token, 1.0 / y_ip);
    let to_nits = f32x8::splat_t(token, hdr_peak_nits);
    let inv_sdr = f32x8::splat_t(token, 1.0 / sdr_peak_nits);
    let nits_ceil = f32x8::splat_t(token, 10_000.0);
    let lo = f32x8::splat_t(token, 0.0);
    let hi = f32x8::splat_t(token, crate::bt2446c::BT2446C_MAX_LINEAR);
    let pos_eps = f32x8::splat_t(token, f32::MIN_POSITIVE);
    let ln2 = f32x8::splat_t(token, core::f32::consts::LN_2);

    let mut iter = row.chunks_exact_mut(8);
    for chunk in &mut iter {
        let mut ra = [0.0_f32; 8];
        let mut ga = [0.0_f32; 8];
        let mut ba = [0.0_f32; 8];
        for (i, px) in chunk.iter().enumerate() {
            ra[i] = px[0];
            ga[i] = px[1];
            ba[i] = px[2];
        }
        let r_nits = (f32x8::load_t(token, &ra).max(zero) * to_nits).min(nits_ceil);
        let g_nits = (f32x8::load_t(token, &ga).max(zero) * to_nits).min(nits_ceil);
        let b_nits = (f32x8::load_t(token, &ba).max(zero) * to_nits).min(nits_ceil);

        let (cr_, cg_, cb_) = if do_crosstalk {
            (
                d_v * r_nits + a_v * g_nits + a_v * b_nits,
                a_v * r_nits + d_v * g_nits + a_v * b_nits,
                a_v * r_nits + a_v * g_nits + d_v * b_nits,
            )
        } else {
            (r_nits, g_nits, b_nits)
        };

        let y = lr * cr_ + lg * cg_ + lb * cb_;
        let y_safe = y.max(pos_eps);

        // Spec §6.1.4 eq. (5): k2·ln(Y/Y_ip - k3) + k4.
        let lo_branch = k1_v * y;
        let log_arg = (y_safe * inv_y_ip - k3_v).max(pos_eps);
        let ln_v = log_arg.log2_midp() * ln2;
        let hi_branch = k2_v * ln_v + k4_v;
        let below = y.simd_lt(y_ip_v);
        let y_sdr = f32x8::blend(below, lo_branch, hi_branch);

        let ratio = y_sdr / y_safe;
        let sdr_r = cr_ * ratio;
        let sdr_g = cg_ * ratio;
        let sdr_b = cb_ * ratio;

        let (or_nits, og_nits, ob_nits) = if do_inv_crosstalk {
            (
                inv_d_v * sdr_r + inv_a_v * sdr_g + inv_a_v * sdr_b,
                inv_a_v * sdr_r + inv_d_v * sdr_g + inv_a_v * sdr_b,
                inv_a_v * sdr_r + inv_a_v * sdr_g + inv_d_v * sdr_b,
            )
        } else {
            (sdr_r, sdr_g, sdr_b)
        };

        let r_out = (or_nits * inv_sdr).max(lo).min(hi);
        let g_out = (og_nits * inv_sdr).max(lo).min(hi);
        let b_out = (ob_nits * inv_sdr).max(lo).min(hi);

        let pos = y.simd_gt(zero);
        let or_arr = f32x8::blend(pos, r_out, zero).to_array();
        let og_arr = f32x8::blend(pos, g_out, zero).to_array();
        let ob_arr = f32x8::blend(pos, b_out, zero).to_array();
        for (i, px) in chunk.iter_mut().enumerate() {
            px[0] = or_arr[i];
            px[1] = og_arr[i];
            px[2] = ob_arr[i];
        }
    }

    let inv_sdr_scalar = 1.0 / sdr_peak_nits;
    for px in iter.into_remainder().iter_mut() {
        let rgb_nits = [
            (px[0].max(0.0) * hdr_peak_nits).min(10_000.0),
            (px[1].max(0.0) * hdr_peak_nits).min(10_000.0),
            (px[2].max(0.0) * hdr_peak_nits).min(10_000.0),
        ];
        let ct = if do_crosstalk {
            [
                d * rgb_nits[0] + a * rgb_nits[1] + a * rgb_nits[2],
                a * rgb_nits[0] + d * rgb_nits[1] + a * rgb_nits[2],
                a * rgb_nits[0] + a * rgb_nits[1] + d * rgb_nits[2],
            ]
        } else {
            rgb_nits
        };
        let y = LR_2020 * ct[0] + LG_2020 * ct[1] + LB_2020 * ct[2];
        if y <= 0.0 {
            *px = [0.0, 0.0, 0.0];
            continue;
        }
        let y_sdr = if y < y_ip {
            k1 * y
        } else {
            let arg = (y / y_ip - k3).max(f32::MIN_POSITIVE);
            k2 * libm::logf(arg) + k4
        };
        let ratio = y_sdr / y;
        let sdr_nits = [ct[0] * ratio, ct[1] * ratio, ct[2] * ratio];
        let sdr = if do_inv_crosstalk {
            [
                inv_d * sdr_nits[0] + inv_a * sdr_nits[1] + inv_a * sdr_nits[2],
                inv_a * sdr_nits[0] + inv_d * sdr_nits[1] + inv_a * sdr_nits[2],
                inv_a * sdr_nits[0] + inv_a * sdr_nits[1] + inv_d * sdr_nits[2],
            ]
        } else {
            sdr_nits
        };
        *px = [
            (sdr[0] * inv_sdr_scalar).clamp(0.0, crate::bt2446c::BT2446C_MAX_LINEAR),
            (sdr[1] * inv_sdr_scalar).clamp(0.0, crate::bt2446c::BT2446C_MAX_LINEAR),
            (sdr[2] * inv_sdr_scalar).clamp(0.0, crate::bt2446c::BT2446C_MAX_LINEAR),
        ];
    }
}

// ============================================================================
// CompiledFilmicSpline — log shaper + piecewise rational + desaturate.
// ============================================================================

/// Pre-extracted spline coefficients passed in by the host.
#[derive(Clone, Copy)]
pub(crate) struct FilmicSimdParams {
    pub m1_toe: f32,
    pub m1_shoulder: f32,
    pub m2_toe: f32,
    pub m2_shoulder: f32,
    pub m2_lin: f32,
    pub m3_toe: f32,
    pub m3_shoulder: f32,
    pub m4_toe: f32,
    pub m4_shoulder: f32,
    pub m1_lin: f32,
    pub latitude_min: f32,
    pub latitude_max: f32,
    pub grey_source: f32,
    pub black_source: f32,
    pub dynamic_range: f32,
    pub sigma_toe: f32,
    pub sigma_shoulder: f32,
    pub saturation: f32,
    pub luma: [f32; 3],
}

#[archmage::magetypes(define(f32x8), v3, neon, wasm128, scalar)]
pub(crate) fn filmic_spline_tier(token: Token, row: &mut [[f32; 3]], p: &FilmicSimdParams) {
    let zero = f32x8::zero_t(token);
    let one = f32x8::splat_t(token, 1.0);
    let lr = f32x8::splat_t(token, p.luma[0]);
    let lg = f32x8::splat_t(token, p.luma[1]);
    let lb = f32x8::splat_t(token, p.luma[2]);
    let norm_floor = f32x8::splat_t(token, 1.525879e-05);
    let inv_grey = f32x8::splat_t(token, 1.0 / p.grey_source);
    let black_src = f32x8::splat_t(token, p.black_source);
    let inv_dyn = f32x8::splat_t(token, 1.0 / p.dynamic_range);
    let lat_min = f32x8::splat_t(token, p.latitude_min);
    let lat_max = f32x8::splat_t(token, p.latitude_max);
    let m1_toe = f32x8::splat_t(token, p.m1_toe);
    let m1_shoulder = f32x8::splat_t(token, p.m1_shoulder);
    let m2_toe = f32x8::splat_t(token, p.m2_toe);
    let m2_shoulder = f32x8::splat_t(token, p.m2_shoulder);
    let m2_lin = f32x8::splat_t(token, p.m2_lin);
    let m3_toe = f32x8::splat_t(token, p.m3_toe);
    let m3_shoulder = f32x8::splat_t(token, p.m3_shoulder);
    let m4_toe = f32x8::splat_t(token, p.m4_toe);
    let m4_shoulder = f32x8::splat_t(token, p.m4_shoulder);
    let m1_lin = f32x8::splat_t(token, p.m1_lin);
    let inv_sigma_toe = f32x8::splat_t(token, 1.0 / p.sigma_toe);
    let inv_sigma_shoulder = f32x8::splat_t(token, 1.0 / p.sigma_shoulder);
    let sat_pos = p.saturation.max(0.0);
    let sat = f32x8::splat_t(token, sat_pos);
    let sat2 = f32x8::splat_t(
        token,
        if sat_pos > 0.0 {
            0.5 / sqrtf(sat_pos)
        } else {
            0.0
        },
    );
    let inv_ln2 = f32x8::splat_t(token, 1.0 / core::f32::consts::LN_2);
    let ratio_lim = f32x8::splat_t(token, FILMIC_RATIO_LIMIT);
    let neg_ratio_lim = f32x8::splat_t(token, -FILMIC_RATIO_LIMIT);
    let pos_max = f32x8::splat_t(token, f32::MAX);
    let neg_max = f32x8::splat_t(token, -f32::MAX);

    let mut iter = row.chunks_exact_mut(8);
    for chunk in &mut iter {
        let mut ra = [0.0_f32; 8];
        let mut ga = [0.0_f32; 8];
        let mut ba = [0.0_f32; 8];
        for (i, px) in chunk.iter().enumerate() {
            ra[i] = px[0];
            ga[i] = px[1];
            ba[i] = px[2];
        }
        let r = f32x8::load_t(token, &ra).max(neg_max).min(pos_max);
        let g = f32x8::load_t(token, &ga).max(neg_max).min(pos_max);
        let b = f32x8::load_t(token, &ba).max(neg_max).min(pos_max);

        let norm0 = (lr * r + lg * g + lb * b).max(norm_floor).min(pos_max);
        let inv_norm = one / norm0;
        // Same ±FILMIC_RATIO_LIMIT cap as the scalar path (zentone#24): keeps
        // the negative-shift and the desaturation blend finite.
        let mut rr = (r * inv_norm).max(neg_ratio_lim).min(ratio_lim);
        let mut rg = (g * inv_norm).max(neg_ratio_lim).min(ratio_lim);
        let mut rb = (b * inv_norm).max(neg_ratio_lim).min(ratio_lim);
        let min_ratio = rr.min(rg).min(rb);
        let neg_mask = min_ratio.simd_lt(zero);
        rr = f32x8::blend(neg_mask, rr - min_ratio, rr);
        rg = f32x8::blend(neg_mask, rg - min_ratio, rg);
        rb = f32x8::blend(neg_mask, rb - min_ratio, rb);

        let log2_norm = (norm0 * inv_grey).log2_midp();
        let shaped = ((log2_norm - black_src) * inv_dyn).max(zero).min(one);

        // exp(z) = exp2(z / ln 2)
        let z_toe = -shaped * shaped * inv_sigma_toe * sat2 * inv_ln2;
        let z_sh = -(one - shaped) * (one - shaped) * inv_sigma_shoulder * sat2 * inv_ln2;
        let key_toe = z_toe.exp2_midp();
        let key_sh = z_sh.exp2_midp();
        let desat = sat - (key_toe + key_sh) * sat;

        let xi_toe = lat_min - shaped;
        let rat_toe = xi_toe * (xi_toe * m2_toe + one);
        let toe_branch = m4_toe - m1_toe * rat_toe / (rat_toe + m3_toe);

        let xi_sh = shaped - lat_max;
        let rat_sh = xi_sh * (xi_sh * m2_shoulder + one);
        let sh_branch = m4_shoulder + m1_shoulder * rat_sh / (rat_sh + m3_shoulder);

        let lin_branch = m1_lin + shaped * m2_lin;

        let in_toe = shaped.simd_lt(lat_min);
        let in_sh = shaped.simd_gt(lat_max);
        let mid = f32x8::blend(in_sh, sh_branch, lin_branch);
        let mapped = f32x8::blend(in_toe, toe_branch, mid).max(zero).min(one);

        let one_minus_desat = one - desat;
        let r_out = ((rr + (one - rr) * one_minus_desat) * mapped)
            .max(zero)
            .min(one);
        let g_out = ((rg + (one - rg) * one_minus_desat) * mapped)
            .max(zero)
            .min(one);
        let b_out = ((rb + (one - rb) * one_minus_desat) * mapped)
            .max(zero)
            .min(one);

        let or_arr = r_out.to_array();
        let og_arr = g_out.to_array();
        let ob_arr = b_out.to_array();
        for (i, px) in chunk.iter_mut().enumerate() {
            px[0] = or_arr[i];
            px[1] = og_arr[i];
            px[2] = ob_arr[i];
        }
    }

    for px in iter.into_remainder().iter_mut() {
        let mut norm =
            (px[0] * p.luma[0] + px[1] * p.luma[1] + px[2] * p.luma[2]).max(1.525879e-05);
        let mut ratios = [
            (px[0] / norm).clamp(-FILMIC_RATIO_LIMIT, FILMIC_RATIO_LIMIT),
            (px[1] / norm).clamp(-FILMIC_RATIO_LIMIT, FILMIC_RATIO_LIMIT),
            (px[2] / norm).clamp(-FILMIC_RATIO_LIMIT, FILMIC_RATIO_LIMIT),
        ];
        let min_ratio = ratios[0].min(ratios[1]).min(ratios[2]);
        if min_ratio < 0.0 {
            ratios[0] -= min_ratio;
            ratios[1] -= min_ratio;
            ratios[2] -= min_ratio;
        }
        norm = ((log2f(norm / p.grey_source) - p.black_source) / p.dynamic_range).clamp(0.0, 1.0);
        let radius_toe = norm;
        let radius_shoulder = 1.0 - norm;
        let sat2_s = 0.5 / sqrtf(p.saturation);
        let key_toe = expf(-radius_toe * radius_toe / p.sigma_toe * sat2_s);
        let key_sh = expf(-radius_shoulder * radius_shoulder / p.sigma_shoulder * sat2_s);
        let desat = p.saturation - (key_toe + key_sh) * p.saturation;
        let mapped = filmic_apply_spline_scalar(p, norm).clamp(0.0, 1.0);
        px[0] = ((ratios[0] + (1.0 - ratios[0]) * (1.0 - desat)) * mapped).clamp(0.0, 1.0);
        px[1] = ((ratios[1] + (1.0 - ratios[1]) * (1.0 - desat)) * mapped).clamp(0.0, 1.0);
        px[2] = ((ratios[2] + (1.0 - ratios[2]) * (1.0 - desat)) * mapped).clamp(0.0, 1.0);
    }
}

#[inline]
fn filmic_apply_spline_scalar(p: &FilmicSimdParams, x: f32) -> f32 {
    if x < p.latitude_min {
        let xi = p.latitude_min - x;
        let rat = xi * (xi * p.m2_toe + 1.0);
        p.m4_toe - p.m1_toe * rat / (rat + p.m3_toe)
    } else if x > p.latitude_max {
        let xi = x - p.latitude_max;
        let rat = xi * (xi * p.m2_shoulder + 1.0);
        p.m4_shoulder + p.m1_shoulder * rat / (rat + p.m3_shoulder)
    } else {
        p.m1_lin + x * p.m2_lin
    }
}
