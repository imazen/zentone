//! `#[archmage::magetypes]` strip kernels for transcendental-using tonemappers:
//! BT.2408 / BT.2390, BT.2446 B/C, and `FilmicSpline`.
//!
//! Each kernel processes chunks of up to 8 RGB pixels through the exact same
//! `f32x8` SIMD body (padding partial tails to 8 lanes), guaranteeing
//! bit-exact parity across single-pixel `map_rgb`, partial tails, full strips,
//! RGBA strips, `map_row`, `map_into`, and `zenpixels-convert` DI.

use archmage::{attune, attuned};
use magemath::SimdMath;
use magemath::expf::{ExpfDomain, ExpfOptions};
use magemath::logf::LogfOptions;

use crate::filmic_spline::FILMIC_RATIO_LIMIT;
use crate::math::sqrtf;

// ============================================================================
// BT.2408 / BT.2390 — PQ-domain Hermite EETF (Yrgb, MaxRgb, Ictcp, Rgb)
// ============================================================================

/// Precomputed BT.2390 / BT.2408 PQ-domain EETF parameters.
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
/// PQ code values, padding any partial tail through the same `f32x8` SIMD body.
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

    for chunk in pq.chunks_mut(8) {
        let mut buf = [0.0_f32; 8];
        buf[..chunk.len()].copy_from_slice(chunk);
        let s = f32x8::load_t(token, &buf);
        let normalized_pq = ((s - cmin_pq) * inv_range).min(one).max(zero);

        let t_b = ((normalized_pq - ks) * inv_one_minus_ks).max(zero).min(one);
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
        let out = e4.to_array();
        chunk.copy_from_slice(&out[..chunk.len()]);
    }
}

/// Dispatch [`bt2408_pq_eetf_tier`] on a slice of PQ code values.
#[inline]
pub(crate) fn bt2408_pq_eetf_slice(pq: &mut [f32], p: &Bt2408Params) {
    archmage::incant!(bt2408_pq_eetf_tier(pq, p), [v3, neon, wasm128, scalar]);
}

#[inline]
fn bt2408_strip_impl<const MAX_RGB: bool>(row: &mut [[f32; 3]], p: &Bt2408Params) {
    if p.content_max_nits <= p.display_max_nits && p.min_lum == 0.0 {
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
        bt2408_pq_eetf_slice(pq_slice, p);
        linear_srgb::default::pq_to_linear_slice(pq_slice);

        for (i, px) in chunk.iter_mut().enumerate() {
            let signal_nits = sig_buf[i];
            if signal_nits <= 0.0 {
                *px = [0.0, 0.0, 0.0];
                continue;
            }
            let d4 = pq_slice[i] * 10000.0;
            let new_lum = d4.min(p.display_max_nits).max(0.0);
            let scale = if signal_nits <= CUTOFF && p.min_lum == 0.0 {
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
    if p.content_max_nits <= p.display_max_nits && p.min_lum == 0.0 {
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
            zero_mask[i] = r == 0.0 && g == 0.0 && b == 0.0 && p.min_lum == 0.0;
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

        bt2408_pq_eetf_slice(&mut i_out_buf[..n], p);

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
    if p.content_max_nits <= p.display_max_nits && p.min_lum == 0.0 {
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
        bt2408_pq_eetf_slice(pq_slice, p);
        linear_srgb::default::pq_to_linear_slice(pq_slice);
        for (dst, &lin) in flat.iter_mut().zip(pq_slice.iter()) {
            *dst = if *dst > 0.0 || p.min_lum > 0.0 {
                (lin * 10000.0 * inv_disp).clamp(0.0, 1.0)
            } else {
                0.0
            };
        }
    }
}

// ============================================================================
// BT.2020 luma weights — shared by BT.2446 Method B and Method C strip kernels.
// ============================================================================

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

    for chunk in row.chunks_mut(8) {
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
}

// ============================================================================
// BT.2446 Method C — piecewise linear+log with crosstalk + inverse crosstalk.
// ============================================================================

#[archmage::magetypes(define(f32x8), v3, neon, wasm128, scalar)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn bt2446c_tier(
    token: Token,
    row: &mut [[f32; 3]],
    hdr_peak_nits: f32,
    sdr_ref_nits: f32,
    k1: f32,
    k2: f32,
    k3: f32,
    k4: f32,
    y_ip: f32,
    alpha: f32,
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
    let inv_sdr = f32x8::splat_t(token, 1.0 / sdr_ref_nits);
    let nits_ceil = f32x8::splat_t(token, 10_000.0);
    let lo = f32x8::splat_t(token, 0.0);
    let hi = f32x8::splat_t(token, crate::bt2446c::BT2446C_MAX_LINEAR);
    let pos_eps = f32x8::splat_t(token, f32::MIN_POSITIVE);
    let ln2 = f32x8::splat_t(token, core::f32::consts::LN_2);

    for chunk in row.chunks_mut(8) {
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
}

// ============================================================================
// FilmicSpline — log shaper + piecewise rational + desaturate.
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

pub(crate) fn filmic_spline_strip(row: &mut [[f32; 3]], p: &FilmicSimdParams) {
    let (blocks, tail) = row.as_chunks_mut::<8>();
    if !blocks.is_empty() {
        filmic_spline_blocks(blocks, p);
    }
    if !tail.is_empty() {
        filmic_spline_tail(tail, p);
    }
}

#[inline(never)]
fn filmic_spline_tail(tail: &mut [[f32; 3]], p: &FilmicSimdParams) {
    let mut block = [[0.0; 3]; 8];
    block[..tail.len()].copy_from_slice(tail);
    filmic_spline_blocks(core::slice::from_mut(&mut block), p);
    tail.copy_from_slice(&block[..tail.len()]);
}

fn filmic_spline_blocks(blocks: &mut [[[f32; 3]; 8]], p: &FilmicSimdParams) {
    attuned!(filmic_spline_tier(blocks, p), [v3, neon, wasm128, scalar]);
}

const FILMIC_LOG: u128 = LogfOptions::new().caller().assume_in_bounds().bits();
const FILMIC_DECAY: u128 = ExpfOptions::new()
    .caller()
    .domain(ExpfDomain::NonPositive)
    .assume_in_bounds()
    .bits();

#[attune(_v3_t, _neon_t, _wasm128_t, _scalar_t, define(f32x8))]
fn filmic_spline_tier(token: Token, blocks: &mut [[[f32; 3]; 8]], p: &FilmicSimdParams) {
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

    for block in blocks {
        let (packed, _) = block.as_flattened_mut().as_chunks_mut::<8>();
        let [r, g, b] =
            f32x8::deinterleave_3ch(core::array::from_fn(|i| f32x8::load_t(token, &packed[i])));
        let r = r.max(neg_max).min(pos_max);
        let g = g.max(neg_max).min(pos_max);
        let b = b.max(neg_max).min(pos_max);

        let norm0 = (lr * r + lg * g + lb * b).max(norm_floor).min(pos_max);
        let inv_norm = one / norm0;
        let mut rr = (r * inv_norm).max(neg_ratio_lim).min(ratio_lim);
        let mut rg = (g * inv_norm).max(neg_ratio_lim).min(ratio_lim);
        let mut rb = (b * inv_norm).max(neg_ratio_lim).min(ratio_lim);
        let min_ratio = rr.min(rg).min(rb);
        let neg_mask = min_ratio.simd_lt(zero);
        rr = f32x8::blend(neg_mask, rr - min_ratio, rr);
        rg = f32x8::blend(neg_mask, rg - min_ratio, rg);
        rb = f32x8::blend(neg_mask, rb - min_ratio, rb);

        let log2_norm = (norm0 * inv_grey).min_fast(pos_max).log2::<FILMIC_LOG>();
        let shaped = ((log2_norm - black_src) * inv_dyn).max(zero).min(one);

        let z_toe = -shaped * shaped * inv_sigma_toe * sat2 * inv_ln2;
        let z_sh = -(one - shaped) * (one - shaped) * inv_sigma_shoulder * sat2 * inv_ln2;
        let key_toe = z_toe.exp2::<FILMIC_DECAY>();
        let key_sh = z_sh.exp2::<FILMIC_DECAY>();
        let desat = sat - (key_toe + key_sh) * sat;

        let xi_toe = lat_min - shaped;
        let rat_toe = xi_toe * xi_toe.mul_add_fused(m2_toe, one);
        let toe_branch = m4_toe - m1_toe * rat_toe / (rat_toe + m3_toe);

        let xi_sh = shaped - lat_max;
        let rat_sh = xi_sh * xi_sh.mul_add_fused(m2_shoulder, one);
        let sh_branch = m4_shoulder + m1_shoulder * rat_sh / (rat_sh + m3_shoulder);

        let lin_branch = shaped.mul_add_fused(m2_lin, m1_lin);

        let in_toe = shaped.simd_lt(lat_min);
        let in_sh = shaped.simd_gt(lat_max);
        let mid = f32x8::blend(in_sh, sh_branch, lin_branch);
        let mapped = f32x8::blend(in_toe, toe_branch, mid).max(zero).min(one);

        let one_minus_desat = one - desat;
        let r_out = ((one - rr).mul_add_fused(one_minus_desat, rr) * mapped)
            .max(zero)
            .min(one);
        let g_out = ((one - rg).mul_add_fused(one_minus_desat, rg) * mapped)
            .max(zero)
            .min(one);
        let b_out = ((one - rb).mul_add_fused(one_minus_desat, rb) * mapped)
            .max(zero)
            .min(one);

        let output = f32x8::interleave_3ch([r_out, g_out, b_out]);
        for (value, dest) in output.into_iter().zip(packed) {
            value.store(dest);
        }
    }
}
