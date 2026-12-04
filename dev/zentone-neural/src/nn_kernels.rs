//! Runtime-dispatched, `#![forbid(unsafe_code)]`, cross-tier bit-exact SIMD kernels
//! built on `archmage` (`#[attune]` / `attuned!`), `magetypes` (`f32x4`/`f32x8`/`f32x16`),
//! and `magemath` (`Portability::BitExact`).
//!
//! Kernel architecture:
//! - One width-generic `define_kernels!` body instantiated for `k4` (`f32x4`: NEON,
//!   WASM128, scalar), `k8` (`f32x8`: x86-64-v3 AVX2+FMA), and `k16` (`f32x16`:
//!   x86-64-v4x AVX-512).
//! - Direct `3x3` convolution with quad-major weight packing (`pack_conv3x3`),
//!   rolling 3-row padded window with `+16`-float (1 cache line) stride skew
//!   (`pwd = (wd + 18).max(2 * W)`), row-outer / quad-inner loop order,
//!   `IC_BLOCK = 16` channel blocking (staying inside 64-entry L1 dTLB),
//!   prebuilt per-row tap table, 8 independent FMA chains (`acc_lm[0..4]` + `acc_r[0..4]`),
//!   and `tile_complete` for bit-exact tail and narrow rows.
//! - Portable single-rounding FMA (`mul_add_portable` on native + `strict-fma` WASM,
//!   `mul_add_relaxed` on default WASM) and `magemath` `Portability::BitExact`
//!   transcendentals so `scalar`, `v3`, `v4x`, `neon`, and `wasm128` agree bit for bit.

use archmage::prelude::*;
use magemath::SimdMath;
use magemath::expf::ExpfOptions;
use magemath::logf::{LogfDomain, LogfOptions};
use magemath::powf::{PowfDomain, PowfOptions};

use crate::config::PadMode;
use crate::nn::reflect_index;
use crate::{GRID_CHANNELS, RGB_CHANNELS, depth_grid_coord};

// Compile-time specialized, cross-tier bit-exact magemath configurations.
// All execute on the caller's already-attuned SIMD token (zero re-dispatch overhead).
const TONE_LN_CFG: u128 = LogfOptions::new()
    .domain(LogfDomain::PositiveNormals)
    .midp()
    .bit_exact()
    .assume_in_bounds()
    .caller()
    .bits();

const TONE_EXP_CFG: u128 = ExpfOptions::new()
    .input_range(-40.0, 40.0)
    .midp()
    .bit_exact()
    .assume_in_bounds()
    .caller()
    .bits();

const TANH_EXP_CFG: u128 = ExpfOptions::new()
    .input_range(-40.0, 0.0)
    .midp()
    .bit_exact()
    .assume_in_bounds()
    .caller()
    .bits();

const GAMMA_POW_CFG: u128 = PowfOptions::new()
    .domain(PowfDomain::Unit)
    .exponent_range(0.3, 1.0)
    .midp()
    .bit_exact()
    .clamp_finite()
    .caller()
    .bits();

/// Input-channel block size for `conv3x3` (`16 * 3 = 48 <= 64` L1 dTLB entries on Zen 4).
const IC_BLOCK: usize = 16;

/// Max `cin * 3` taps supported in stack tap table (`85 * 3 = 255 <= 256`; max model `cin = 72`).
const MAX_CONV3X3_TAPS: usize = 256;

/// Max `cin` taps supported in stack tap table for `conv1x1` (max model `1x1 cin = 48`).
const MAX_CONV1X1_TAPS: usize = 128;

/// One-time runtime probe checking whether WASM `f32x4.relaxed_madd` executes as fused
/// single-rounding FMA (true on FMA-capable x86 and ARM64 hosts) or unfused `a * b + c`.
/// Used only by the scalar reference tier under `wasm32 + relaxed-simd` so it stays
/// 0-bit identical to the hardware `Wasm128Token` tier without adding any branch to `wasm128`.
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "relaxed-simd",
    not(feature = "strict-fma")
))]
#[inline]
fn wasm_relaxed_madd_is_fused() -> bool {
    use core::sync::atomic::{AtomicU8, Ordering};
    // 0 = unknown, 1 = unfused, 2 = fused
    static STATE: AtomicU8 = AtomicU8::new(0);
    let s = STATE.load(Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    let fused = if let Some(tok) = archmage::Wasm128Token::summon() {
        use magetypes::simd::generic::f32x4;
        // (1 + 2^-12)^2 - (1 + 2^-11) = 2^-24 if fused (single rounding), 0.0 if unfused.
        let a = f32x4::splat_t(tok, 1.0_f32 + 1.0_f32 / 4096.0_f32);
        let c = f32x4::splat_t(tok, -(1.0_f32 + 1.0_f32 / 2048.0_f32));
        a.mul_add_relaxed(a, c).to_array()[0] != 0.0
    } else {
        false
    };
    STATE.store(if fused { 2 } else { 1 }, Ordering::Relaxed);
    fused
}

/// WASM uses relaxed madd by default (`strict-fma` keeps one-rounding software FMA);
/// native tiers and scalar always use portable one-rounding FMA for cross-tier bit-exactness.
macro_rules! cnn_madd {
    ($a:expr, $b:expr, $c:expr $(,)?) => {{
        #[cfg(all(
            target_arch = "wasm32",
            target_feature = "relaxed-simd",
            not(feature = "strict-fma")
        ))]
        {
            if core::any::TypeId::of::<T>() == core::any::TypeId::of::<ScalarToken>()
                && wasm_relaxed_madd_is_fused()
            {
                $a.mul_add_portable($b, $c)
            } else {
                $a.mul_add_relaxed($b, $c)
            }
        }
        #[cfg(all(
            target_arch = "wasm32",
            not(target_feature = "relaxed-simd"),
            not(feature = "strict-fma")
        ))]
        {
            $a.mul_add_relaxed($b, $c)
        }
        #[cfg(any(not(target_arch = "wasm32"), feature = "strict-fma"))]
        {
            $a.mul_add_portable($b, $c)
        }
    }};
}

/// Repack `[c_out, c_in, 3, 3]` weights into quad-major `[q][ic][ky][ob][kx]` order
/// (`12` floats per `(q, ic, ky)`). Trailing channels in a partial final quad are zero-padded.
pub(crate) fn pack_conv3x3(wts: &[f32], cin: usize, cout: usize) -> Vec<f32> {
    let nq = cout.div_ceil(4);
    let mut out = vec![0.0_f32; nq * cin * 36];
    for q in 0..nq {
        let qbase = q * cin * 36;
        for ic in 0..cin {
            for ky in 0..3 {
                let dst_base = qbase + (ic * 3 + ky) * 12;
                for ob in 0..4 {
                    let oc = q * 4 + ob;
                    if oc < cout {
                        let src_base = (oc * cin + ic) * 9 + ky * 3;
                        out[dst_base + ob * 3..dst_base + ob * 3 + 3]
                            .copy_from_slice(&wts[src_base..src_base + 3]);
                    }
                }
            }
        }
    }
    out
}

/// Repack `[c_out, c_in]` 1x1 weights into quad-major `[q][ic][ob]` order.
pub(crate) fn pack_conv1x1(wts: &[f32], cin: usize, cout: usize) -> Vec<f32> {
    let nq = cout.div_ceil(4);
    let mut out = vec![0.0_f32; nq * cin * 4];
    for q in 0..nq {
        let qbase = q * cin * 4;
        for ic in 0..cin {
            let dst_base = qbase + ic * 4;
            for ob in 0..4 {
                let oc = q * 4 + ob;
                if oc < cout {
                    out[dst_base + ob] = wts[oc * cin + ic];
                }
            }
        }
    }
    out
}

/// Pad optional bias to `ceil(c_out / 4) * 4` floats.
pub(crate) fn pad_bias(bias: Option<&[f32]>, cout: usize) -> Vec<f32> {
    let nq = cout.div_ceil(4);
    let mut out = vec![0.0_f32; nq * 4];
    if let Some(b) = bias {
        out[..cout].copy_from_slice(&b[..cout]);
    }
    out
}

/// Source tensor descriptor `(data, c_count, src_hw)` for zero-copy multi-input conv3x3.
pub(crate) type ConvSrc<'a> = (&'a [f32], usize, usize);

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn slice_ltm_pixel(
    x: usize,
    x_brackets: &[(usize, usize, f64)],
    y0_off: usize,
    y1_off: usize,
    fy: f64,
    slice_stride: usize,
    grid_depth: usize,
    guide_row: &[f32],
    grid: &[f32],
) -> [f32; GRID_CHANNELS] {
    let (x0_off, x1_off, fx) = x_brackets[x];
    let gd = depth_grid_coord(guide_row[x] as f64, grid_depth);
    let (d0, d1, fd) = if grid_depth <= 1 {
        (0usize, 0usize, 0.0_f64)
    } else {
        let max_idx = (grid_depth - 1) as f64;
        let clamped = gd.clamp(0.0, max_idx);
        let i0 = (clamped as usize).min(grid_depth - 1);
        let i1 = (i0 + 1).min(grid_depth - 1);
        (i0, i1, clamped - i0 as f64)
    };
    let d0_off = d0 * slice_stride;
    let d1_off = d1 * slice_stride;

    let idx000 = d0_off + y0_off + x0_off;
    let idx001 = d0_off + y0_off + x1_off;
    let idx010 = d0_off + y1_off + x0_off;
    let idx011 = d0_off + y1_off + x1_off;
    let idx100 = d1_off + y0_off + x0_off;
    let idx101 = d1_off + y0_off + x1_off;
    let idx110 = d1_off + y1_off + x0_off;
    let idx111 = d1_off + y1_off + x1_off;

    let mut coeff = [0.0_f32; GRID_CHANNELS];
    for (k, slot) in coeff.iter_mut().enumerate() {
        let c00 =
            grid[idx000 + k] as f64 + (grid[idx001 + k] as f64 - grid[idx000 + k] as f64) * fx;
        let c01 =
            grid[idx010 + k] as f64 + (grid[idx011 + k] as f64 - grid[idx010 + k] as f64) * fx;
        let c10 =
            grid[idx100 + k] as f64 + (grid[idx101 + k] as f64 - grid[idx100 + k] as f64) * fx;
        let c11 =
            grid[idx110 + k] as f64 + (grid[idx111 + k] as f64 - grid[idx110 + k] as f64) * fx;
        let c0 = c00 + (c01 - c00) * fy;
        let c1 = c10 + (c11 - c10) * fy;
        *slot = (c0 + (c1 - c0) * fd) as f32;
    }
    coeff
}

macro_rules! define_kernels {
    ($modname:ident, $vec:ident, $bnd:ident, $w:expr) => {
        pub(crate) mod $modname {
            use super::*;
            use magetypes::simd::backends::$bnd as Backend;
            use magetypes::simd::generic::$vec as V;

            const W: usize = $w;

            #[inline(always)]
            fn safe_pow_vec<T: Backend>(token: T, base: V<T>, exp: V<T>) -> V<T> {
                let eps = V::<T>::splat_t(token, 1e-8_f32);
                let neg4 = V::<T>::splat_t(token, -4.0_f32);
                let pos32 = V::<T>::splat_t(token, 32.0_f32);
                let neg40 = V::<T>::splat_t(token, -40.0_f32);
                let pos40 = V::<T>::splat_t(token, 40.0_f32);

                let b = base.max_fast(eps);
                let e = exp.max_fast(neg4).min_fast(pos32);
                let log_b = b.ln::<TONE_LN_CFG>().max_fast(neg40).min_fast(pos40);
                let arg = (e * log_b).max_fast(neg40).min_fast(pos40);
                arg.exp::<TONE_EXP_CFG>()
            }

            #[inline(always)]
            fn tone_curve_vec<T: Backend>(token: T, x: V<T>, a: V<T>, b: V<T>, c: V<T>) -> V<T> {
                let eps = V::<T>::splat_t(token, 1e-8_f32);
                let one = V::<T>::splat_t(token, 1.0_f32);
                let one_minus_eps = V::<T>::splat_t(token, 1.0_f32 - 1e-8_f32);

                let xc = x.max_fast(eps).min_fast(one_minus_eps);
                let term_x = safe_pow_vec(token, xc, a);
                let term_c = safe_pow_vec(token, c * (one - xc), b);
                term_x / (term_x + term_c + eps)
            }

            #[inline(always)]
            fn sigmoid_vec<T: Backend>(token: T, x: V<T>) -> V<T> {
                let one = V::<T>::splat_t(token, 1.0_f32);
                let neg40 = V::<T>::splat_t(token, -40.0_f32);
                let pos40 = V::<T>::splat_t(token, 40.0_f32);
                let neg_x = (-x).max_fast(neg40).min_fast(pos40);
                one / (neg_x.exp::<TONE_EXP_CFG>() + one)
            }

            /// Complete 3x3 sum of one `W`-wide tile at column `x` using the exact
            /// `IC_BLOCK` + per-tap `(l, m, r)` FMA sequence of the main loop.
            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            fn tile_complete<T: Backend>(
                token: T,
                taps: &[(&[f32], &[f32; 12])],
                nky: usize,
                cin: usize,
                bias: &[f32],
                oc0: usize,
                x: usize,
            ) -> [V<T>; 4] {
                let mut running = [V::<T>::splat_t(token, 0.0); 4];
                for ic0 in (0..cin).step_by(IC_BLOCK) {
                    let ic1 = (ic0 + IC_BLOCK).min(cin);
                    let mut acc = [V::<T>::splat_t(token, 0.0); 4];
                    for &(irow, w12) in &taps[ic0 * nky..ic1 * nky] {
                        let win: &[f32; $w + 2] = (&irow[x..x + W + 2]).try_into().unwrap();
                        let l = V::<T>::from_slice_t(token, &win[0..]);
                        for ob in 0..4 {
                            acc[ob] = cnn_madd!(l, V::<T>::splat_t(token, w12[ob * 3]), acc[ob]);
                        }
                        let m = V::<T>::from_slice_t(token, &win[1..]);
                        for ob in 0..4 {
                            acc[ob] =
                                cnn_madd!(m, V::<T>::splat_t(token, w12[ob * 3 + 1]), acc[ob]);
                        }
                        let r = V::<T>::from_slice_t(token, &win[2..]);
                        for ob in 0..4 {
                            acc[ob] =
                                cnn_madd!(r, V::<T>::splat_t(token, w12[ob * 3 + 2]), acc[ob]);
                        }
                    }
                    for ob in 0..4 {
                        running[ob] = if ic0 == 0 {
                            acc[ob] + V::<T>::splat_t(token, bias[oc0 + ob])
                        } else {
                            acc[ob] + running[ob]
                        };
                    }
                }
                running
            }

            /// 3x3 conv for one output row `rel_y`, up to 4 output channels `oc0..oc0+valid_ocs`.
            ///
            /// Main loop processes 2 x-tiles (`2 * W` pixels) × 4 output channels = 8 independent
            /// FMA chains (11 registers total: zero spills on AVX2 and AVX-512), halving tap-table
            /// loads, bounds checks, and AVX2 weight broadcasts.
            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            fn conv3x3_row4<T: Backend>(
                token: T,
                pin: &[f32],
                cin: usize,
                wts: &[f32],
                bias: &[f32],
                out: &mut [f32],
                wd: usize,
                rel_y: usize,
                oc0: usize,
                valid_ocs: usize,
                out_hw: usize,
                pwd: usize,
                pcs: usize,
                ky_slots: &[(usize, usize)],
            ) {
                const ZERO12: [f32; 12] = [0.0; 12];
                let mut taps: [(&[f32], &[f32; 12]); MAX_CONV3X3_TAPS] =
                    [(&[], &ZERO12); MAX_CONV3X3_TAPS];
                let q = oc0 / 4;
                let qbase = q * cin * 36;
                let mut ntap = 0usize;
                for ic in 0..cin {
                    for &(ky, slot) in ky_slots {
                        let irow = &pin[ic * pcs + slot * pwd..][..pwd];
                        let o = qbase + (ic * 3 + ky) * 12;
                        let w12: &[f32; 12] = (&wts[o..o + 12]).try_into().unwrap();
                        taps[ntap] = (irow, w12);
                        ntap += 1;
                    }
                }
                let taps = &taps[..ntap];
                let nky = ky_slots.len();

                for ic0 in (0..cin).step_by(IC_BLOCK) {
                    let ic1 = (ic0 + IC_BLOCK).min(cin);
                    let block_taps = &taps[ic0 * nky..ic1 * nky];
                    let first = ic0 == 0;
                    let mut x = 0usize;
                    while x + 2 * W <= wd {
                        let mut acc0 = [V::<T>::splat_t(token, 0.0); 4];
                        let mut acc1 = [V::<T>::splat_t(token, 0.0); 4];
                        for &(irow, w12) in block_taps {
                            let win: &[f32; $w * 2 + 2] =
                                (&irow[x..x + W * 2 + 2]).try_into().unwrap();
                            let l0 = V::<T>::from_slice_t(token, &win[0..]);
                            let l1 = V::<T>::from_slice_t(token, &win[W..]);
                            for ob in 0..4 {
                                let w = V::<T>::splat_t(token, w12[ob * 3]);
                                acc0[ob] = cnn_madd!(l0, w, acc0[ob]);
                                acc1[ob] = cnn_madd!(l1, w, acc1[ob]);
                            }
                            let m0 = V::<T>::from_slice_t(token, &win[1..]);
                            let m1 = V::<T>::from_slice_t(token, &win[W + 1..]);
                            for ob in 0..4 {
                                let w = V::<T>::splat_t(token, w12[ob * 3 + 1]);
                                acc0[ob] = cnn_madd!(m0, w, acc0[ob]);
                                acc1[ob] = cnn_madd!(m1, w, acc1[ob]);
                            }
                            let r0 = V::<T>::from_slice_t(token, &win[2..]);
                            let r1 = V::<T>::from_slice_t(token, &win[W + 2..]);
                            for ob in 0..4 {
                                let w = V::<T>::splat_t(token, w12[ob * 3 + 2]);
                                acc0[ob] = cnn_madd!(r0, w, acc0[ob]);
                                acc1[ob] = cnn_madd!(r1, w, acc1[ob]);
                            }
                        }
                        for ob in 0..valid_ocs {
                            let row_off = (oc0 + ob) * out_hw + rel_y * wd + x;
                            if first {
                                let b = V::<T>::splat_t(token, bias[oc0 + ob]);
                                acc0[ob] += b;
                                acc1[ob] += b;
                            } else {
                                acc0[ob] += V::<T>::load_t(
                                    token,
                                    (&out[row_off..row_off + W]).try_into().unwrap(),
                                );
                                acc1[ob] += V::<T>::load_t(
                                    token,
                                    (&out[row_off + W..row_off + 2 * W]).try_into().unwrap(),
                                );
                            }
                            acc0[ob].store((&mut out[row_off..row_off + W]).try_into().unwrap());
                            acc1[ob].store(
                                (&mut out[row_off + W..row_off + 2 * W]).try_into().unwrap(),
                            );
                        }
                        x += 2 * W;
                    }
                    if x + W <= wd {
                        let mut acc = [V::<T>::splat_t(token, 0.0); 4];
                        for &(irow, w12) in block_taps {
                            let win: &[f32; $w + 2] = (&irow[x..x + W + 2]).try_into().unwrap();
                            let l = V::<T>::from_slice_t(token, &win[0..]);
                            for ob in 0..4 {
                                acc[ob] =
                                    cnn_madd!(l, V::<T>::splat_t(token, w12[ob * 3]), acc[ob]);
                            }
                            let m = V::<T>::from_slice_t(token, &win[1..]);
                            for ob in 0..4 {
                                acc[ob] =
                                    cnn_madd!(m, V::<T>::splat_t(token, w12[ob * 3 + 1]), acc[ob]);
                            }
                            let r = V::<T>::from_slice_t(token, &win[2..]);
                            for ob in 0..4 {
                                acc[ob] =
                                    cnn_madd!(r, V::<T>::splat_t(token, w12[ob * 3 + 2]), acc[ob]);
                            }
                        }
                        for ob in 0..valid_ocs {
                            let row_off = (oc0 + ob) * out_hw + rel_y * wd + x;
                            if first {
                                acc[ob] += V::<T>::splat_t(token, bias[oc0 + ob]);
                            } else {
                                acc[ob] += V::<T>::load_t(
                                    token,
                                    (&out[row_off..row_off + W]).try_into().unwrap(),
                                );
                            }
                            acc[ob].store((&mut out[row_off..row_off + W]).try_into().unwrap());
                        }
                    }
                }

                if wd % W != 0 && wd >= W {
                    let xl = wd - W;
                    let acc = tile_complete(token, taps, nky, cin, bias, oc0, xl);
                    for ob in 0..valid_ocs {
                        let dst: &mut [f32; W] = (&mut out[(oc0 + ob) * out_hw + rel_y * wd + xl
                            ..(oc0 + ob) * out_hw + rel_y * wd + xl + W])
                            .try_into()
                            .unwrap();
                        acc[ob].store(dst);
                    }
                }
                if wd < W {
                    let acc = tile_complete(token, taps, nky, cin, bias, oc0, 0);
                    for ob in 0..valid_ocs {
                        let mut lanes = [0.0_f32; W];
                        acc[ob].store(&mut lanes);
                        out[(oc0 + ob) * out_hw + rel_y * wd..][..wd].copy_from_slice(&lanes[..wd]);
                    }
                }
            }

            /// Direct `3x3` dilation-1 convolution over a horizontal window of one or more
            /// logically concatenated source tensors, using a rolling 3-row `+16`-skew window.
            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            pub(crate) fn conv3x3_d1_window<T: Backend>(
                token: T,
                srcs: &[ConvSrc<'_>],
                src_y0: usize,
                global_h: usize,
                out_y_start: usize,
                out_h: usize,
                wd: usize,
                pad_mode: PadMode,
                packed: &[f32],
                bias_padded: &[f32],
                cin: usize,
                cout: usize,
                out: &mut [f32],
                pin_buf: &mut Vec<f32>,
                should_cancel: &mut dyn FnMut() -> bool,
            ) -> bool {
                assert!(
                    cin * 3 <= MAX_CONV3X3_TAPS,
                    "conv3x3: cin {cin} exceeds tap capacity"
                );
                let pwd = (wd + 18).max(2 * W);
                let pcs = 3 * pwd;
                let need = cin * pcs;
                if pin_buf.len() < need {
                    pin_buf.resize(need, 0.0);
                }
                let pin = &mut pin_buf[..need];

                let out_hw = out_h * wd;
                let left_ref = reflect_index(-1, wd);
                let right_ref = reflect_index(wd as isize, wd);

                let mut slot_y = [usize::MAX; 3];

                let fill_row = |pin: &mut [f32], global_y: usize| {
                    let slot = global_y % 3;
                    let local_y = global_y - src_y0;
                    let mut ic_global = 0usize;
                    for &(data, c_count, src_hw) in srcs {
                        for c in 0..c_count {
                            let src_off = c * src_hw + local_y * wd;
                            let src_row = &data[src_off..src_off + wd];
                            let dst_base = ic_global * pcs + slot * pwd;
                            pin[dst_base + 1..dst_base + 1 + wd].copy_from_slice(src_row);
                            match pad_mode {
                                PadMode::Reflect => {
                                    pin[dst_base] = src_row[left_ref];
                                    pin[dst_base + 1 + wd] = src_row[right_ref];
                                }
                                PadMode::Zero => {
                                    pin[dst_base] = 0.0;
                                    pin[dst_base + 1 + wd] = 0.0;
                                }
                            }
                            pin[dst_base + 2 + wd..dst_base + pwd].fill(0.0);
                            ic_global += 1;
                        }
                    }
                };

                for rel_y in 0..out_h {
                    if (rel_y & 3) == 0 && should_cancel() {
                        return false;
                    }
                    let oy = out_y_start + rel_y;
                    let mut ky_slots = [(0usize, 0usize); 3];
                    let mut nky = 0usize;
                    for ky in 0..3usize {
                        let y_signed = (oy + ky) as isize - 1;
                        let sy = match pad_mode {
                            PadMode::Zero if !(0..global_h as isize).contains(&y_signed) => {
                                continue;
                            }
                            PadMode::Zero => y_signed as usize,
                            PadMode::Reflect => reflect_index(y_signed, global_h),
                        };
                        let slot = sy % 3;
                        if slot_y[slot] != sy {
                            fill_row(pin, sy);
                            slot_y[slot] = sy;
                        }
                        ky_slots[nky] = (ky, slot);
                        nky += 1;
                    }
                    let active_slots = &ky_slots[..nky];
                    for oc0 in (0..cout).step_by(4) {
                        let valid_ocs = (cout - oc0).min(4);
                        conv3x3_row4(
                            token,
                            pin,
                            cin,
                            packed,
                            bias_padded,
                            out,
                            wd,
                            rel_y,
                            oc0,
                            valid_ocs,
                            out_hw,
                            pwd,
                            pcs,
                            active_slots,
                        );
                    }
                }
                true
            }

            /// Quad-major `1x1` convolution with prebuilt tap table, 2-tile (`2*W`) × 4-oc
            /// (8 independent FMA chains), per-band cancellation, and zero-padded tail exactness.
            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            pub(crate) fn conv1x1_window<T: Backend>(
                token: T,
                src_data: &[f32],
                cin: usize,
                src_hw: usize,
                local_start: usize,
                packed: &[f32],
                bias_padded: &[f32],
                cout: usize,
                out_data: &mut [f32],
                wd: usize,
                out_h: usize,
                should_cancel: &mut dyn FnMut() -> bool,
            ) -> bool {
                assert!(
                    cin <= MAX_CONV1X1_TAPS,
                    "conv1x1: cin {cin} exceeds tap table capacity"
                );
                const ZERO4: [f32; 4] = [0.0; 4];
                let out_hw = out_h * wd;
                const BAND_ROWS: usize = 16;

                for rel_first in (0..out_h).step_by(BAND_ROWS) {
                    if should_cancel() {
                        return false;
                    }
                    let rel_last = (rel_first + BAND_ROWS).min(out_h);
                    let band_off = rel_first * wd;
                    let band_len = (rel_last - rel_first) * wd;
                    let in_off = local_start + band_off;
                    let n = (band_len / W) * W;
                    let rem = band_len - n;

                    for oc0 in (0..cout).step_by(4) {
                        let valid_ocs = (cout - oc0).min(4);
                        let qbase = (oc0 / 4) * cin * 4;
                        let mut taps: [(&[f32], &[f32; 4]); MAX_CONV1X1_TAPS] =
                            [(&[], &ZERO4); MAX_CONV1X1_TAPS];
                        for (ic, slot) in taps[..cin].iter_mut().enumerate() {
                            let srow = &src_data[ic * src_hw + in_off..][..band_len];
                            let w4: &[f32; 4] = (&packed[qbase + ic * 4..qbase + ic * 4 + 4])
                                .try_into()
                                .unwrap();
                            *slot = (srow, w4);
                        }
                        let taps = &taps[..cin];
                        let bvec = [
                            V::<T>::splat_t(token, bias_padded[oc0]),
                            V::<T>::splat_t(token, bias_padded[oc0 + 1]),
                            V::<T>::splat_t(token, bias_padded[oc0 + 2]),
                            V::<T>::splat_t(token, bias_padded[oc0 + 3]),
                        ];

                        let mut x = 0usize;
                        while x + 2 * W <= n {
                            let mut acc0 = bvec;
                            let mut acc1 = bvec;
                            for &(srow, w4) in taps {
                                let win: &[f32; $w * 2] = (&srow[x..x + 2 * W]).try_into().unwrap();
                                let v0 = V::<T>::from_slice_t(token, &win[0..]);
                                let v1 = V::<T>::from_slice_t(token, &win[W..]);
                                for ob in 0..4 {
                                    let w = V::<T>::splat_t(token, w4[ob]);
                                    acc0[ob] = cnn_madd!(v0, w, acc0[ob]);
                                    acc1[ob] = cnn_madd!(v1, w, acc1[ob]);
                                }
                            }
                            for ob in 0..valid_ocs {
                                let base = (oc0 + ob) * out_hw + band_off + x;
                                acc0[ob].store((&mut out_data[base..base + W]).try_into().unwrap());
                                acc1[ob].store(
                                    (&mut out_data[base + W..base + 2 * W]).try_into().unwrap(),
                                );
                            }
                            x += 2 * W;
                        }
                        if x < n {
                            let mut acc = bvec;
                            for &(srow, w4) in taps {
                                let v = V::<T>::from_slice_t(token, &srow[x..]);
                                for ob in 0..4 {
                                    acc[ob] = cnn_madd!(v, V::<T>::splat_t(token, w4[ob]), acc[ob]);
                                }
                            }
                            for ob in 0..valid_ocs {
                                let base = (oc0 + ob) * out_hw + band_off + x;
                                acc[ob].store((&mut out_data[base..base + W]).try_into().unwrap());
                            }
                        }
                        if rem > 0 {
                            let mut acc = bvec;
                            for &(srow, w4) in taps {
                                let mut lanes = [0.0_f32; W];
                                lanes[..rem].copy_from_slice(&srow[n..band_len]);
                                let v = V::<T>::from_array_t(token, lanes);
                                for ob in 0..4 {
                                    acc[ob] = cnn_madd!(v, V::<T>::splat_t(token, w4[ob]), acc[ob]);
                                }
                            }
                            for ob in 0..valid_ocs {
                                let mut lanes = [0.0_f32; W];
                                acc[ob].store(&mut lanes);
                                let base = (oc0 + ob) * out_hw + band_off + n;
                                out_data[base..base + rem].copy_from_slice(&lanes[..rem]);
                            }
                        }
                    }
                }
                true
            }

            /// Depthwise `3x3` dilation-1 accumulation across a padded band.
            #[inline(always)]
            pub(crate) fn conv3x3_d1_dw_band<T: Backend>(
                token: T,
                out_band: &mut [f32],
                pad_plane: &[f32],
                wd: usize,
                pw: usize,
                k: &[f32; 9],
            ) {
                let kv = k.map(|w| V::<T>::splat_t(token, w));
                let n = (wd / W) * W;
                let rem = wd - n;
                for (y, dst_row) in out_band.chunks_exact_mut(wd).enumerate() {
                    let r0 = &pad_plane[y * pw..y * pw + wd + 2];
                    let r1 = &pad_plane[(y + 1) * pw..(y + 1) * pw + wd + 2];
                    let r2 = &pad_plane[(y + 2) * pw..(y + 2) * pw + wd + 2];
                    let mut x = 0usize;
                    while x < n {
                        let dst: &mut [f32; W] = (&mut dst_row[x..x + W]).try_into().unwrap();
                        let mut acc = V::<T>::load_t(token, dst);
                        acc = cnn_madd!(V::<T>::from_slice_t(token, &r0[x..]), kv[0], acc);
                        acc = cnn_madd!(V::<T>::from_slice_t(token, &r0[x + 1..]), kv[1], acc);
                        acc = cnn_madd!(V::<T>::from_slice_t(token, &r0[x + 2..]), kv[2], acc);
                        acc = cnn_madd!(V::<T>::from_slice_t(token, &r1[x..]), kv[3], acc);
                        acc = cnn_madd!(V::<T>::from_slice_t(token, &r1[x + 1..]), kv[4], acc);
                        acc = cnn_madd!(V::<T>::from_slice_t(token, &r1[x + 2..]), kv[5], acc);
                        acc = cnn_madd!(V::<T>::from_slice_t(token, &r2[x..]), kv[6], acc);
                        acc = cnn_madd!(V::<T>::from_slice_t(token, &r2[x + 1..]), kv[7], acc);
                        acc = cnn_madd!(V::<T>::from_slice_t(token, &r2[x + 2..]), kv[8], acc);
                        acc.store(dst);
                        x += W;
                    }
                    if rem > 0 {
                        let mut acc_arr = [0.0_f32; W];
                        acc_arr[..rem].copy_from_slice(&dst_row[n..wd]);
                        let mut acc = V::<T>::from_array_t(token, acc_arr);
                        let load_rem = |row: &[f32], off: usize| {
                            let mut tmp = [0.0_f32; W];
                            tmp[..rem].copy_from_slice(&row[n + off..n + off + rem]);
                            V::<T>::from_array_t(token, tmp)
                        };
                        acc = cnn_madd!(load_rem(r0, 0), kv[0], acc);
                        acc = cnn_madd!(load_rem(r0, 1), kv[1], acc);
                        acc = cnn_madd!(load_rem(r0, 2), kv[2], acc);
                        acc = cnn_madd!(load_rem(r1, 0), kv[3], acc);
                        acc = cnn_madd!(load_rem(r1, 1), kv[4], acc);
                        acc = cnn_madd!(load_rem(r1, 2), kv[5], acc);
                        acc = cnn_madd!(load_rem(r2, 0), kv[6], acc);
                        acc = cnn_madd!(load_rem(r2, 1), kv[7], acc);
                        acc = cnn_madd!(load_rem(r2, 2), kv[8], acc);
                        acc.store(&mut acc_arr);
                        dst_row[n..wd].copy_from_slice(&acc_arr[..rem]);
                    }
                }
            }

            /// Depthwise `3x3` dilation-2 accumulation across a padded band.
            #[inline(always)]
            pub(crate) fn conv3x3_d2_dw_band<T: Backend>(
                token: T,
                out_band: &mut [f32],
                pad_plane: &[f32],
                wd: usize,
                pw: usize,
                k: &[f32; 9],
            ) {
                let kv = k.map(|w| V::<T>::splat_t(token, w));
                let n = (wd / W) * W;
                let rem = wd - n;
                for (y, dst_row) in out_band.chunks_exact_mut(wd).enumerate() {
                    let r0 = &pad_plane[y * pw..y * pw + wd + 4];
                    let r1 = &pad_plane[(y + 2) * pw..(y + 2) * pw + wd + 4];
                    let r2 = &pad_plane[(y + 4) * pw..(y + 4) * pw + wd + 4];
                    let mut x = 0usize;
                    while x < n {
                        let dst: &mut [f32; W] = (&mut dst_row[x..x + W]).try_into().unwrap();
                        let mut acc = V::<T>::load_t(token, dst);
                        acc = cnn_madd!(V::<T>::from_slice_t(token, &r0[x..]), kv[0], acc);
                        acc = cnn_madd!(V::<T>::from_slice_t(token, &r0[x + 2..]), kv[1], acc);
                        acc = cnn_madd!(V::<T>::from_slice_t(token, &r0[x + 4..]), kv[2], acc);
                        acc = cnn_madd!(V::<T>::from_slice_t(token, &r1[x..]), kv[3], acc);
                        acc = cnn_madd!(V::<T>::from_slice_t(token, &r1[x + 2..]), kv[4], acc);
                        acc = cnn_madd!(V::<T>::from_slice_t(token, &r1[x + 4..]), kv[5], acc);
                        acc = cnn_madd!(V::<T>::from_slice_t(token, &r2[x..]), kv[6], acc);
                        acc = cnn_madd!(V::<T>::from_slice_t(token, &r2[x + 2..]), kv[7], acc);
                        acc = cnn_madd!(V::<T>::from_slice_t(token, &r2[x + 4..]), kv[8], acc);
                        acc.store(dst);
                        x += W;
                    }
                    if rem > 0 {
                        let mut acc_arr = [0.0_f32; W];
                        acc_arr[..rem].copy_from_slice(&dst_row[n..wd]);
                        let mut acc = V::<T>::from_array_t(token, acc_arr);
                        let load_rem = |row: &[f32], off: usize| {
                            let mut tmp = [0.0_f32; W];
                            tmp[..rem].copy_from_slice(&row[n + off..n + off + rem]);
                            V::<T>::from_array_t(token, tmp)
                        };
                        acc = cnn_madd!(load_rem(r0, 0), kv[0], acc);
                        acc = cnn_madd!(load_rem(r0, 2), kv[1], acc);
                        acc = cnn_madd!(load_rem(r0, 4), kv[2], acc);
                        acc = cnn_madd!(load_rem(r1, 0), kv[3], acc);
                        acc = cnn_madd!(load_rem(r1, 2), kv[4], acc);
                        acc = cnn_madd!(load_rem(r1, 4), kv[5], acc);
                        acc = cnn_madd!(load_rem(r2, 0), kv[6], acc);
                        acc = cnn_madd!(load_rem(r2, 2), kv[7], acc);
                        acc = cnn_madd!(load_rem(r2, 4), kv[8], acc);
                        acc.store(&mut acc_arr);
                        dst_row[n..wd].copy_from_slice(&acc_arr[..rem]);
                    }
                }
            }

            /// Depthwise `5x5` dilation-1 accumulation across a padded band.
            #[inline(always)]
            pub(crate) fn conv5x5_d1_dw_band<T: Backend>(
                token: T,
                out_band: &mut [f32],
                pad_plane: &[f32],
                wd: usize,
                pw: usize,
                k: &[f32; 25],
            ) {
                let kv = k.map(|w| V::<T>::splat_t(token, w));
                let n = (wd / W) * W;
                let rem = wd - n;
                for (y, dst_row) in out_band.chunks_exact_mut(wd).enumerate() {
                    let rows = [
                        &pad_plane[y * pw..y * pw + wd + 4],
                        &pad_plane[(y + 1) * pw..(y + 1) * pw + wd + 4],
                        &pad_plane[(y + 2) * pw..(y + 2) * pw + wd + 4],
                        &pad_plane[(y + 3) * pw..(y + 3) * pw + wd + 4],
                        &pad_plane[(y + 4) * pw..(y + 4) * pw + wd + 4],
                    ];
                    let mut x = 0usize;
                    while x < n {
                        let dst: &mut [f32; W] = (&mut dst_row[x..x + W]).try_into().unwrap();
                        let mut acc = V::<T>::load_t(token, dst);
                        for (ky, r) in rows.iter().enumerate() {
                            for kx in 0..5 {
                                acc = cnn_madd!(
                                    V::<T>::from_slice_t(token, &r[x + kx..]),
                                    kv[ky * 5 + kx],
                                    acc
                                );
                            }
                        }
                        acc.store(dst);
                        x += W;
                    }
                    if rem > 0 {
                        let mut acc_arr = [0.0_f32; W];
                        acc_arr[..rem].copy_from_slice(&dst_row[n..wd]);
                        let mut acc = V::<T>::from_array_t(token, acc_arr);
                        for (ky, r) in rows.iter().enumerate() {
                            for kx in 0..5 {
                                let mut tmp = [0.0_f32; W];
                                tmp[..rem].copy_from_slice(&r[n + kx..n + kx + rem]);
                                acc = cnn_madd!(
                                    V::<T>::from_array_t(token, tmp),
                                    kv[ky * 5 + kx],
                                    acc
                                );
                            }
                        }
                        acc.store(&mut acc_arr);
                        dst_row[n..wd].copy_from_slice(&acc_arr[..rem]);
                    }
                }
            }

            /// Contiguous SAXPY: `dst[i] = fma(alpha, src[i], dst[i])`.
            #[inline(always)]
            pub(crate) fn saxpy<T: Backend>(token: T, dst: &mut [f32], src: &[f32], alpha: f32) {
                let av = V::<T>::splat_t(token, alpha);
                let len = dst.len();
                let n = (len / W) * W;
                let rem = len - n;
                let mut x = 0usize;
                while x < n {
                    let s = V::<T>::from_slice_t(token, &src[x..]);
                    let d: &mut [f32; W] = (&mut dst[x..x + W]).try_into().unwrap();
                    cnn_madd!(s, av, V::<T>::load_t(token, d)).store(d);
                    x += W;
                }
                if rem > 0 {
                    let mut sd = [0.0_f32; W];
                    let mut dd = [0.0_f32; W];
                    sd[..rem].copy_from_slice(&src[n..]);
                    dd[..rem].copy_from_slice(&dst[n..]);
                    cnn_madd!(
                        V::<T>::from_array_t(token, sd),
                        av,
                        V::<T>::from_array_t(token, dd)
                    )
                    .store(&mut dd);
                    dst[n..].copy_from_slice(&dd[..rem]);
                }
            }

            /// In-place `LeakyReLU(slope)`: `max_fast(v, 0) + slope * min_fast(v, 0)`.
            #[inline(always)]
            pub(crate) fn leaky_relu<T: Backend>(token: T, data: &mut [f32], slope: f32) {
                let zero = V::<T>::splat_t(token, 0.0);
                let sv = V::<T>::splat_t(token, slope);
                let len = data.len();
                let n = (len / W) * W;
                let rem = len - n;
                let mut x = 0usize;
                while x < n {
                    let d: &mut [f32; W] = (&mut data[x..x + W]).try_into().unwrap();
                    let v = V::<T>::load_t(token, d);
                    (v.max_fast(zero) + sv * v.min_fast(zero)).store(d);
                    x += W;
                }
                if rem > 0 {
                    let mut lanes = [0.0_f32; W];
                    lanes[..rem].copy_from_slice(&data[n..]);
                    let v = V::<T>::from_array_t(token, lanes);
                    (v.max_fast(zero) + sv * v.min_fast(zero)).store(&mut lanes);
                    data[n..].copy_from_slice(&lanes[..rem]);
                }
            }

            /// In-place `Tanh` using `magemath` `BitExact` exponential with exact odd symmetry.
            #[inline(always)]
            pub(crate) fn tanh_inplace<T: Backend>(token: T, data: &mut [f32]) {
                let zero = V::<T>::splat_t(token, 0.0);
                let one = V::<T>::splat_t(token, 1.0);
                let twenty = V::<T>::splat_t(token, 20.0);
                let neg2 = V::<T>::splat_t(token, -2.0);
                let eval = |v: V<T>| {
                    let ax = v.abs().min_fast(twenty);
                    let e = (neg2 * ax).exp::<TANH_EXP_CFG>();
                    let mag = (one - e) / (one + e);
                    V::<T>::blend(v.simd_lt(zero), -mag, mag)
                };
                let len = data.len();
                let n = (len / W) * W;
                let rem = len - n;
                let mut x = 0usize;
                while x < n {
                    let d: &mut [f32; W] = (&mut data[x..x + W]).try_into().unwrap();
                    let v = V::<T>::load_t(token, d);
                    eval(v).store(d);
                    x += W;
                }
                if rem > 0 {
                    let mut lanes = [0.0_f32; W];
                    lanes[..rem].copy_from_slice(&data[n..]);
                    let v = V::<T>::from_array_t(token, lanes);
                    eval(v).store(&mut lanes);
                    data[n..].copy_from_slice(&lanes[..rem]);
                }
            }

            /// GroupNorm affine pass: `plane[i] = fma(plane[i], scale, shift)`.
            #[inline(always)]
            pub(crate) fn group_norm_affine<T: Backend>(
                token: T,
                plane: &mut [f32],
                scale: f32,
                shift: f32,
            ) {
                let sv = V::<T>::splat_t(token, scale);
                let bv = V::<T>::splat_t(token, shift);
                let len = plane.len();
                let n = (len / W) * W;
                let rem = len - n;
                let mut x = 0usize;
                while x < n {
                    let d: &mut [f32; W] = (&mut plane[x..x + W]).try_into().unwrap();
                    cnn_madd!(V::<T>::load_t(token, d), sv, bv).store(d);
                    x += W;
                }
                if rem > 0 {
                    let mut lanes = [0.0_f32; W];
                    lanes[..rem].copy_from_slice(&plane[n..]);
                    cnn_madd!(V::<T>::from_array_t(token, lanes), sv, bv).store(&mut lanes);
                    plane[n..].copy_from_slice(&lanes[..rem]);
                }
            }

            /// Coordinate Attention row gating: `dst[x] = src[x] * (ah_val * aw[x])`.
            #[inline(always)]
            pub(crate) fn coord_att_mul_row<T: Backend>(
                token: T,
                dst: &mut [f32],
                src: &[f32],
                aw: &[f32],
                ah_val: f32,
            ) {
                let ah = V::<T>::splat_t(token, ah_val);
                let len = dst.len();
                let n = (len / W) * W;
                let rem = len - n;
                let mut x = 0usize;
                while x < n {
                    let sv = V::<T>::from_slice_t(token, &src[x..]);
                    let wv = V::<T>::from_slice_t(token, &aw[x..]);
                    let d: &mut [f32; W] = (&mut dst[x..x + W]).try_into().unwrap();
                    (sv * (ah * wv)).store(d);
                    x += W;
                }
                if rem > 0 {
                    let mut ls = [0.0_f32; W];
                    let mut lw = [0.0_f32; W];
                    ls[..rem].copy_from_slice(&src[n..]);
                    lw[..rem].copy_from_slice(&aw[n..]);
                    (V::<T>::from_array_t(token, ls) * (ah * V::<T>::from_array_t(token, lw)))
                        .store(&mut ls);
                    dst[n..].copy_from_slice(&ls[..rem]);
                }
            }

            /// Separable bilinear row interpolation: contiguous SIMD vertical blend on `src_w`
            /// into L1-resident `tmp`, then 1-row horizontal interpolation into `dst`.
            #[inline(always)]
            pub(crate) fn bilinear_blend_row<T: Backend>(
                token: T,
                dst: &mut [f32],
                r0: &[f32],
                r1: &[f32],
                x_map: &[(usize, usize, f32)],
                wy: f32,
                tmp: &mut [f32],
            ) {
                let src_w = r0.len();
                debug_assert_eq!(r1.len(), src_w);
                debug_assert_eq!(tmp.len(), src_w);
                if wy == 0.0 {
                    tmp.copy_from_slice(r0);
                } else {
                    let wyv = V::<T>::splat_t(token, wy);
                    let omwy = V::<T>::splat_t(token, 1.0_f32 - wy);
                    let n = (src_w / W) * W;
                    let rem = src_w - n;
                    let mut x = 0usize;
                    while x < n {
                        let v0 = V::<T>::from_slice_t(token, &r0[x..]);
                        let v1 = V::<T>::from_slice_t(token, &r1[x..]);
                        cnn_madd!(v1, wyv, v0 * omwy)
                            .store((&mut tmp[x..x + W]).try_into().unwrap());
                        x += W;
                    }
                    if rem > 0 {
                        let mut l0 = [0.0_f32; W];
                        let mut l1 = [0.0_f32; W];
                        l0[..rem].copy_from_slice(&r0[n..]);
                        l1[..rem].copy_from_slice(&r1[n..]);
                        cnn_madd!(
                            V::<T>::from_array_t(token, l1),
                            wyv,
                            V::<T>::from_array_t(token, l0) * omwy
                        )
                        .store(&mut l0);
                        tmp[n..].copy_from_slice(&l0[..rem]);
                    }
                }

                // Horizontal pass reads only L1-resident `tmp` (2 reads instead of 4).
                // Plain IEEE mul+add is bit-identical across every tier.
                for (d, &(x0, x1, wx)) in dst.iter_mut().zip(x_map.iter()) {
                    let a = tmp[x0];
                    let b = tmp[x1];
                    *d = a + (b - a) * wx;
                }
            }

            /// Stage 2 GTM tone curve row via `magemath` `BitExact` SIMD `ln` + `exp`.
            #[inline(always)]
            pub(crate) fn apply_gtm_row<T: Backend>(
                token: T,
                dst: &mut [f32],
                src: &[f32],
                a: f32,
                b: f32,
                c: f32,
            ) {
                let av = V::<T>::splat_t(token, a);
                let bv = V::<T>::splat_t(token, b);
                let cv = V::<T>::splat_t(token, c);
                let len = dst.len();
                let n = (len / W) * W;
                let rem = len - n;
                let mut x = 0usize;
                while x < n {
                    let v = V::<T>::from_slice_t(token, &src[x..]);
                    let d: &mut [f32; W] = (&mut dst[x..x + W]).try_into().unwrap();
                    tone_curve_vec(token, v, av, bv, cv).store(d);
                    x += W;
                }
                if rem > 0 {
                    let mut lanes = [0.5_f32; W];
                    lanes[..rem].copy_from_slice(&src[n..]);
                    let v = V::<T>::from_array_t(token, lanes);
                    tone_curve_vec(token, v, av, bv, cv).store(&mut lanes);
                    dst[n..].copy_from_slice(&lanes[..rem]);
                }
            }

            /// Stage 5 Gamma `x.clamp(0, 1).powf(inv_gamma)` in place via `magemath` `BitExact` `Powf`.
            #[inline(always)]
            pub(crate) fn apply_gamma_row_inplace<T: Backend>(
                token: T,
                row: &mut [f32],
                inv_gamma: f32,
            ) {
                let len = row.len();
                let n = (len / W) * W;
                let rem = len - n;
                let mut x = 0usize;
                while x < n {
                    let d: &mut [f32; W] = (&mut row[x..x + W]).try_into().unwrap();
                    let v = V::<T>::load_t(token, d);
                    v.powf::<GAMMA_POW_CFG>(inv_gamma).store(d);
                    x += W;
                }
                if rem > 0 {
                    let mut lanes = [0.0_f32; W];
                    lanes[..rem].copy_from_slice(&row[n..]);
                    let v = V::<T>::from_array_t(token, lanes);
                    v.powf::<GAMMA_POW_CFG>(inv_gamma).store(&mut lanes);
                    row[n..].copy_from_slice(&lanes[..rem]);
                }
            }

            /// Stage 3 LTM row rendering: trilinear grid slicing + `magetypes` 3-channel
            /// `deinterleave_3ch`/`interleave_3ch` + `magemath` `BitExact` sigmoid & tone curve.
            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            pub(crate) fn render_ltm_row<T: Backend>(
                token: T,
                x_brackets: &[(usize, usize, f64)],
                y0_off: usize,
                y1_off: usize,
                fy: f64,
                slice_stride: usize,
                grid_depth: usize,
                gain_row: &[f32],
                gtm_row: &[f32],
                guide_row: &[f32],
                grid: &[f32],
                out_row: &mut [f32],
            ) {
                let wd = x_brackets.len();
                let one = V::<T>::splat_t(token, 1.0_f32);

                let n = (wd / W) * W;
                let mut x = 0usize;
                while x < n {
                    let mut a_arr = [0.0_f32; W];
                    let mut b_arr = [0.0_f32; W];
                    let mut c_arr = [0.0_f32; W];
                    let mut g_arr = [0.0_f32; W];
                    let mut w_arr = [0.0_f32; W];
                    for lane in 0..W {
                        let [a, b, c, g, wp] = slice_ltm_pixel(
                            x + lane,
                            x_brackets,
                            y0_off,
                            y1_off,
                            fy,
                            slice_stride,
                            grid_depth,
                            guide_row,
                            grid,
                        );
                        a_arr[lane] = a;
                        b_arr[lane] = b;
                        c_arr[lane] = c;
                        g_arr[lane] = g;
                        w_arr[lane] = wp;
                    }

                    let av = V::<T>::from_array_t(token, a_arr);
                    let bv = V::<T>::from_array_t(token, b_arr);
                    let cv = V::<T>::from_array_t(token, c_arr);
                    let gv = V::<T>::from_array_t(token, g_arr);
                    let wv = sigmoid_vec(token, V::<T>::from_array_t(token, w_arr));
                    let omw = one - wv;

                    let base = x * RGB_CHANNELS;
                    let gain_v = [
                        V::<T>::from_slice_t(token, &gain_row[base..]),
                        V::<T>::from_slice_t(token, &gain_row[base + W..]),
                        V::<T>::from_slice_t(token, &gain_row[base + 2 * W..]),
                    ];
                    let gtm_v = [
                        V::<T>::from_slice_t(token, &gtm_row[base..]),
                        V::<T>::from_slice_t(token, &gtm_row[base + W..]),
                        V::<T>::from_slice_t(token, &gtm_row[base + 2 * W..]),
                    ];
                    let [gr, gg, gb] = V::<T>::deinterleave_3ch(gain_v);
                    let [tr, tg, tb] = V::<T>::deinterleave_3ch(gtm_v);

                    let lr = tone_curve_vec(token, gr * gv, av, bv, cv);
                    let lg = tone_curve_vec(token, gg * gv, av, bv, cv);
                    let lb = tone_curve_vec(token, gb * gv, av, bv, cv);

                    let or = cnn_madd!(wv, lr, omw * tr);
                    let og = cnn_madd!(wv, lg, omw * tg);
                    let ob = cnn_madd!(wv, lb, omw * tb);

                    let [o0, o1, o2] = V::<T>::interleave_3ch([or, og, ob]);
                    o0.store((&mut out_row[base..base + W]).try_into().unwrap());
                    o1.store((&mut out_row[base + W..base + 2 * W]).try_into().unwrap());
                    o2.store(
                        (&mut out_row[base + 2 * W..base + 3 * W])
                            .try_into()
                            .unwrap(),
                    );
                    x += W;
                }

                let rem = wd - n;
                if rem > 0 {
                    let mut a_arr = [1.0_f32; W];
                    let mut b_arr = [1.0_f32; W];
                    let mut c_arr = [1.0_f32; W];
                    let mut g_arr = [1.0_f32; W];
                    let mut w_arr = [0.0_f32; W];
                    let mut gr_arr = [0.5_f32; W];
                    let mut gg_arr = [0.5_f32; W];
                    let mut gb_arr = [0.5_f32; W];
                    let mut tr_arr = [0.5_f32; W];
                    let mut tg_arr = [0.5_f32; W];
                    let mut tb_arr = [0.5_f32; W];

                    for lane in 0..rem {
                        let [a, b, c, g, wp] = slice_ltm_pixel(
                            n + lane,
                            x_brackets,
                            y0_off,
                            y1_off,
                            fy,
                            slice_stride,
                            grid_depth,
                            guide_row,
                            grid,
                        );
                        a_arr[lane] = a;
                        b_arr[lane] = b;
                        c_arr[lane] = c;
                        g_arr[lane] = g;
                        w_arr[lane] = wp;
                        let rb = (n + lane) * RGB_CHANNELS;
                        gr_arr[lane] = gain_row[rb];
                        gg_arr[lane] = gain_row[rb + 1];
                        gb_arr[lane] = gain_row[rb + 2];
                        tr_arr[lane] = gtm_row[rb];
                        tg_arr[lane] = gtm_row[rb + 1];
                        tb_arr[lane] = gtm_row[rb + 2];
                    }

                    let av = V::<T>::from_array_t(token, a_arr);
                    let bv = V::<T>::from_array_t(token, b_arr);
                    let cv = V::<T>::from_array_t(token, c_arr);
                    let gv = V::<T>::from_array_t(token, g_arr);
                    let wv = sigmoid_vec(token, V::<T>::from_array_t(token, w_arr));
                    let omw = one - wv;

                    let lr =
                        tone_curve_vec(token, V::<T>::from_array_t(token, gr_arr) * gv, av, bv, cv);
                    let lg =
                        tone_curve_vec(token, V::<T>::from_array_t(token, gg_arr) * gv, av, bv, cv);
                    let lb =
                        tone_curve_vec(token, V::<T>::from_array_t(token, gb_arr) * gv, av, bv, cv);

                    let mut or_arr = [0.0_f32; W];
                    let mut og_arr = [0.0_f32; W];
                    let mut ob_arr = [0.0_f32; W];
                    cnn_madd!(wv, lr, omw * V::<T>::from_array_t(token, tr_arr)).store(&mut or_arr);
                    cnn_madd!(wv, lg, omw * V::<T>::from_array_t(token, tg_arr)).store(&mut og_arr);
                    cnn_madd!(wv, lb, omw * V::<T>::from_array_t(token, tb_arr)).store(&mut ob_arr);

                    for lane in 0..rem {
                        let rb = (n + lane) * RGB_CHANNELS;
                        out_row[rb] = or_arr[lane];
                        out_row[rb + 1] = og_arr[lane];
                        out_row[rb + 2] = ob_arr[lane];
                    }
                }
            }
        }
    };
}

define_kernels!(k4, f32x4, F32x4Convert, 4);
#[cfg(target_arch = "x86_64")]
define_kernels!(k8, f32x8, F32x8Convert, 8);
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
define_kernels!(k16, f32x16, F32x16Convert, 16);

mod sealed {
    use super::*;

    pub(crate) trait NnTier: Copy {
        #[allow(clippy::too_many_arguments)]
        fn conv3x3_d1_window(
            self,
            srcs: &[ConvSrc<'_>],
            src_y0: usize,
            global_h: usize,
            out_y_start: usize,
            out_h: usize,
            wd: usize,
            pad_mode: PadMode,
            packed: &[f32],
            bias_padded: &[f32],
            cin: usize,
            cout: usize,
            out: &mut [f32],
            pin_buf: &mut Vec<f32>,
            should_cancel: &mut dyn FnMut() -> bool,
        ) -> bool;

        #[allow(clippy::too_many_arguments)]
        fn conv1x1_window(
            self,
            src_data: &[f32],
            cin: usize,
            src_hw: usize,
            local_start: usize,
            packed: &[f32],
            bias_padded: &[f32],
            cout: usize,
            out_data: &mut [f32],
            wd: usize,
            out_h: usize,
            should_cancel: &mut dyn FnMut() -> bool,
        ) -> bool;

        fn conv3x3_d1_dw_band(
            self,
            out_band: &mut [f32],
            pad_plane: &[f32],
            wd: usize,
            pw: usize,
            k: &[f32; 9],
        );
        fn conv3x3_d2_dw_band(
            self,
            out_band: &mut [f32],
            pad_plane: &[f32],
            wd: usize,
            pw: usize,
            k: &[f32; 9],
        );
        fn conv5x5_d1_dw_band(
            self,
            out_band: &mut [f32],
            pad_plane: &[f32],
            wd: usize,
            pw: usize,
            k: &[f32; 25],
        );
        fn saxpy(self, dst: &mut [f32], src: &[f32], alpha: f32);
        fn leaky_relu(self, data: &mut [f32], slope: f32);
        fn tanh_inplace(self, data: &mut [f32]);
        fn group_norm_affine(self, plane: &mut [f32], scale: f32, shift: f32);
        fn coord_att_mul_row(self, dst: &mut [f32], src: &[f32], aw: &[f32], ah_val: f32);
        #[allow(clippy::too_many_arguments)]
        fn bilinear_blend_row(
            self,
            dst: &mut [f32],
            r0: &[f32],
            r1: &[f32],
            x_map: &[(usize, usize, f32)],
            wy: f32,
            tmp: &mut [f32],
        );
        fn apply_gtm_row(self, dst: &mut [f32], src: &[f32], a: f32, b: f32, c: f32);
        fn apply_gamma_row_inplace(self, row: &mut [f32], inv_gamma: f32);
        #[allow(clippy::too_many_arguments)]
        fn render_ltm_row(
            self,
            x_brackets: &[(usize, usize, f64)],
            y0_off: usize,
            y1_off: usize,
            fy: f64,
            slice_stride: usize,
            grid_depth: usize,
            gain_row: &[f32],
            gtm_row: &[f32],
            guide_row: &[f32],
            grid: &[f32],
            out_row: &mut [f32],
        );
    }

    macro_rules! impl_nn_tier {
        ($mod:ident, $tok:ty $(, #[cfg($meta:meta)])?) => {
            $(#[cfg($meta)])?
            impl NnTier for $tok {
                #[inline(always)]
                fn conv3x3_d1_window(
                    self,
                    srcs: &[ConvSrc<'_>],
                    src_y0: usize,
                    global_h: usize,
                    out_y_start: usize,
                    out_h: usize,
                    wd: usize,
                    pad_mode: PadMode,
                    packed: &[f32],
                    bias_padded: &[f32],
                    cin: usize,
                    cout: usize,
                    out: &mut [f32],
                    pin_buf: &mut Vec<f32>,
                    should_cancel: &mut dyn FnMut() -> bool,
                ) -> bool {
                    $mod::conv3x3_d1_window(
                        self,
                        srcs,
                        src_y0,
                        global_h,
                        out_y_start,
                        out_h,
                        wd,
                        pad_mode,
                        packed,
                        bias_padded,
                        cin,
                        cout,
                        out,
                        pin_buf,
                        should_cancel,
                    )
                }

                #[inline(always)]
                fn conv1x1_window(
                    self,
                    src_data: &[f32],
                    cin: usize,
                    src_hw: usize,
                    local_start: usize,
                    packed: &[f32],
                    bias_padded: &[f32],
                    cout: usize,
                    out_data: &mut [f32],
                    wd: usize,
                    out_h: usize,
                    should_cancel: &mut dyn FnMut() -> bool,
                ) -> bool {
                    $mod::conv1x1_window(
                        self,
                        src_data,
                        cin,
                        src_hw,
                        local_start,
                        packed,
                        bias_padded,
                        cout,
                        out_data,
                        wd,
                        out_h,
                        should_cancel,
                    )
                }

                #[inline(always)]
                fn conv3x3_d1_dw_band(
                    self,
                    out_band: &mut [f32],
                    pad_plane: &[f32],
                    wd: usize,
                    pw: usize,
                    k: &[f32; 9],
                ) {
                    $mod::conv3x3_d1_dw_band(self, out_band, pad_plane, wd, pw, k);
                }

                #[inline(always)]
                fn conv3x3_d2_dw_band(
                    self,
                    out_band: &mut [f32],
                    pad_plane: &[f32],
                    wd: usize,
                    pw: usize,
                    k: &[f32; 9],
                ) {
                    $mod::conv3x3_d2_dw_band(self, out_band, pad_plane, wd, pw, k);
                }

                #[inline(always)]
                fn conv5x5_d1_dw_band(
                    self,
                    out_band: &mut [f32],
                    pad_plane: &[f32],
                    wd: usize,
                    pw: usize,
                    k: &[f32; 25],
                ) {
                    $mod::conv5x5_d1_dw_band(self, out_band, pad_plane, wd, pw, k);
                }

                #[inline(always)]
                fn saxpy(self, dst: &mut [f32], src: &[f32], alpha: f32) {
                    $mod::saxpy(self, dst, src, alpha);
                }

                #[inline(always)]
                fn leaky_relu(self, data: &mut [f32], slope: f32) {
                    $mod::leaky_relu(self, data, slope);
                }

                #[inline(always)]
                fn tanh_inplace(self, data: &mut [f32]) {
                    $mod::tanh_inplace(self, data);
                }

                #[inline(always)]
                fn group_norm_affine(self, plane: &mut [f32], scale: f32, shift: f32) {
                    $mod::group_norm_affine(self, plane, scale, shift);
                }

                #[inline(always)]
                fn coord_att_mul_row(self, dst: &mut [f32], src: &[f32], aw: &[f32], ah_val: f32) {
                    $mod::coord_att_mul_row(self, dst, src, aw, ah_val);
                }

                #[inline(always)]
                fn bilinear_blend_row(
                    self,
                    dst: &mut [f32],
                    r0: &[f32],
                    r1: &[f32],
                    x_map: &[(usize, usize, f32)],
                    wy: f32,
                    tmp: &mut [f32],
                ) {
                    $mod::bilinear_blend_row(self, dst, r0, r1, x_map, wy, tmp);
                }

                #[inline(always)]
                fn apply_gtm_row(self, dst: &mut [f32], src: &[f32], a: f32, b: f32, c: f32) {
                    $mod::apply_gtm_row(self, dst, src, a, b, c);
                }

                #[inline(always)]
                fn apply_gamma_row_inplace(self, row: &mut [f32], inv_gamma: f32) {
                    $mod::apply_gamma_row_inplace(self, row, inv_gamma);
                }

                #[inline(always)]
                fn render_ltm_row(
                    self,
                    x_brackets: &[(usize, usize, f64)],
                    y0_off: usize,
                    y1_off: usize,
                    fy: f64,
                    slice_stride: usize,
                    grid_depth: usize,
                    gain_row: &[f32],
                    gtm_row: &[f32],
                    guide_row: &[f32],
                    grid: &[f32],
                    out_row: &mut [f32],
                ) {
                    $mod::render_ltm_row(
                        self,
                        x_brackets,
                        y0_off,
                        y1_off,
                        fy,
                        slice_stride,
                        grid_depth,
                        gain_row,
                        gtm_row,
                        guide_row,
                        grid,
                        out_row,
                    );
                }
            }
        };
    }

    impl_nn_tier!(k4, ScalarToken);
    impl_nn_tier!(k8, X64V3Token, #[cfg(target_arch = "x86_64")]);
    impl_nn_tier!(k4, NeonToken, #[cfg(target_arch = "aarch64")]);
    impl_nn_tier!(k4, Wasm128Token, #[cfg(target_arch = "wasm32")]);
    impl_nn_tier!(
        k16,
        X64V4xToken,
        #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    );
}

// --- #[attune] entry points & attuned! runtime dispatchers -----------------

#[attune(_*_t, +v4x(cfg(avx512)))]
#[allow(clippy::too_many_arguments)]
fn conv3x3_d1_window_impl(
    token: Token,
    srcs: &[ConvSrc<'_>],
    src_y0: usize,
    global_h: usize,
    out_y_start: usize,
    out_h: usize,
    wd: usize,
    pad_mode: PadMode,
    packed: &[f32],
    bias_padded: &[f32],
    cin: usize,
    cout: usize,
    out: &mut [f32],
    pin_buf: &mut Vec<f32>,
    should_cancel: &mut dyn FnMut() -> bool,
) -> bool {
    <Token as sealed::NnTier>::conv3x3_d1_window(
        token,
        srcs,
        src_y0,
        global_h,
        out_y_start,
        out_h,
        wd,
        pad_mode,
        packed,
        bias_padded,
        cin,
        cout,
        out,
        pin_buf,
        should_cancel,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn conv3x3_d1_window_cancellable(
    srcs: &[ConvSrc<'_>],
    src_y0: usize,
    global_h: usize,
    out_y_start: usize,
    out_h: usize,
    wd: usize,
    pad_mode: PadMode,
    packed: &[f32],
    bias_padded: &[f32],
    cin: usize,
    cout: usize,
    out: &mut [f32],
    pin_buf: &mut Vec<f32>,
    should_cancel: &mut dyn FnMut() -> bool,
) -> bool {
    attuned!(
        conv3x3_d1_window_impl(
            srcs,
            src_y0,
            global_h,
            out_y_start,
            out_h,
            wd,
            pad_mode,
            packed,
            bias_padded,
            cin,
            cout,
            out,
            pin_buf,
            should_cancel
        ),
        [v4x_t(cfg(avx512)), v3_t, neon_t, wasm128_t, scalar_t]
    )
}

#[attune(_*_t, +v4x(cfg(avx512)))]
#[allow(clippy::too_many_arguments)]
fn conv1x1_window_impl(
    token: Token,
    src_data: &[f32],
    cin: usize,
    src_hw: usize,
    local_start: usize,
    packed: &[f32],
    bias_padded: &[f32],
    cout: usize,
    out_data: &mut [f32],
    wd: usize,
    out_h: usize,
    should_cancel: &mut dyn FnMut() -> bool,
) -> bool {
    <Token as sealed::NnTier>::conv1x1_window(
        token,
        src_data,
        cin,
        src_hw,
        local_start,
        packed,
        bias_padded,
        cout,
        out_data,
        wd,
        out_h,
        should_cancel,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn conv1x1_window_cancellable(
    src_data: &[f32],
    cin: usize,
    src_hw: usize,
    local_start: usize,
    packed: &[f32],
    bias_padded: &[f32],
    cout: usize,
    out_data: &mut [f32],
    wd: usize,
    out_h: usize,
    should_cancel: &mut dyn FnMut() -> bool,
) -> bool {
    attuned!(
        conv1x1_window_impl(
            src_data,
            cin,
            src_hw,
            local_start,
            packed,
            bias_padded,
            cout,
            out_data,
            wd,
            out_h,
            should_cancel
        ),
        [v4x_t(cfg(avx512)), v3_t, neon_t, wasm128_t, scalar_t]
    )
}

#[attune(_*_t, +v4x(cfg(avx512)))]
fn conv3x3_d1_dw_band_impl(
    token: Token,
    out_band: &mut [f32],
    pad_plane: &[f32],
    wd: usize,
    pw: usize,
    k: &[f32; 9],
) {
    <Token as sealed::NnTier>::conv3x3_d1_dw_band(token, out_band, pad_plane, wd, pw, k);
}

pub(crate) fn conv3x3_d1_band_1oc(
    out_band: &mut [f32],
    pad_plane: &[f32],
    wd: usize,
    pw: usize,
    k: &[f32; 9],
) {
    attuned!(
        conv3x3_d1_dw_band_impl(out_band, pad_plane, wd, pw, k),
        [v4x_t(cfg(avx512)), v3_t, neon_t, wasm128_t, scalar_t]
    );
}

#[attune(_*_t, +v4x(cfg(avx512)))]
fn conv3x3_d2_dw_band_impl(
    token: Token,
    out_band: &mut [f32],
    pad_plane: &[f32],
    wd: usize,
    pw: usize,
    k: &[f32; 9],
) {
    <Token as sealed::NnTier>::conv3x3_d2_dw_band(token, out_band, pad_plane, wd, pw, k);
}

pub(crate) fn conv3x3_d2_band_1oc(
    out_band: &mut [f32],
    pad_plane: &[f32],
    wd: usize,
    pw: usize,
    k: &[f32; 9],
) {
    attuned!(
        conv3x3_d2_dw_band_impl(out_band, pad_plane, wd, pw, k),
        [v4x_t(cfg(avx512)), v3_t, neon_t, wasm128_t, scalar_t]
    );
}

#[attune(_*_t, +v4x(cfg(avx512)))]
fn conv5x5_d1_dw_band_impl(
    token: Token,
    out_band: &mut [f32],
    pad_plane: &[f32],
    wd: usize,
    pw: usize,
    k: &[f32; 25],
) {
    <Token as sealed::NnTier>::conv5x5_d1_dw_band(token, out_band, pad_plane, wd, pw, k);
}

pub(crate) fn conv5x5_d1_band_1oc(
    out_band: &mut [f32],
    pad_plane: &[f32],
    wd: usize,
    pw: usize,
    k: &[f32; 25],
) {
    attuned!(
        conv5x5_d1_dw_band_impl(out_band, pad_plane, wd, pw, k),
        [v4x_t(cfg(avx512)), v3_t, neon_t, wasm128_t, scalar_t]
    );
}

#[attune(_*_t, +v4x(cfg(avx512)))]
fn saxpy_impl(token: Token, dst: &mut [f32], src: &[f32], alpha: f32) {
    <Token as sealed::NnTier>::saxpy(token, dst, src, alpha);
}

pub(crate) fn saxpy(dst: &mut [f32], src: &[f32], alpha: f32) {
    attuned!(
        saxpy_impl(dst, src, alpha),
        [v4x_t(cfg(avx512)), v3_t, neon_t, wasm128_t, scalar_t]
    );
}

#[attune(_*_t, +v4x(cfg(avx512)))]
fn leaky_relu_impl(token: Token, data: &mut [f32], slope: f32) {
    <Token as sealed::NnTier>::leaky_relu(token, data, slope);
}

pub(crate) fn leaky_relu_slice(data: &mut [f32], slope: f32) {
    attuned!(
        leaky_relu_impl(data, slope),
        [v4x_t(cfg(avx512)), v3_t, neon_t, wasm128_t, scalar_t]
    );
}

#[attune(_*_t, +v4x(cfg(avx512)))]
fn tanh_impl(token: Token, data: &mut [f32]) {
    <Token as sealed::NnTier>::tanh_inplace(token, data);
}

pub(crate) fn tanh_slice(data: &mut [f32]) {
    attuned!(
        tanh_impl(data),
        [v4x_t(cfg(avx512)), v3_t, neon_t, wasm128_t, scalar_t]
    );
}

#[attune(_*_t, +v4x(cfg(avx512)))]
fn group_norm_affine_impl(token: Token, plane: &mut [f32], scale: f32, shift: f32) {
    <Token as sealed::NnTier>::group_norm_affine(token, plane, scale, shift);
}

pub(crate) fn group_norm_affine_plane(plane: &mut [f32], scale: f64, shift: f64) {
    attuned!(
        group_norm_affine_impl(plane, scale as f32, shift as f32),
        [v4x_t(cfg(avx512)), v3_t, neon_t, wasm128_t, scalar_t]
    );
}

/// Row-major `f64` accumulation for Coordinate Attention column sums.
pub(crate) fn accum_row_f64(dst: &mut [f64], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s as f64;
    }
}

#[attune(_*_t, +v4x(cfg(avx512)))]
fn coord_att_mul_row_impl(token: Token, dst: &mut [f32], src: &[f32], aw: &[f32], ah_val: f32) {
    <Token as sealed::NnTier>::coord_att_mul_row(token, dst, src, aw, ah_val);
}

pub(crate) fn coord_att_mul_row(dst: &mut [f32], src: &[f32], aw: &[f32], ah_val: f32) {
    attuned!(
        coord_att_mul_row_impl(dst, src, aw, ah_val),
        [v4x_t(cfg(avx512)), v3_t, neon_t, wasm128_t, scalar_t]
    );
}

#[attune(_*_t, +v4x(cfg(avx512)))]
#[allow(clippy::too_many_arguments)]
fn bilinear_blend_row_impl(
    token: Token,
    dst: &mut [f32],
    r0: &[f32],
    r1: &[f32],
    x_map: &[(usize, usize, f32)],
    wy: f32,
    tmp: &mut [f32],
) {
    <Token as sealed::NnTier>::bilinear_blend_row(token, dst, r0, r1, x_map, wy, tmp);
}

pub(crate) fn bilinear_blend_row(
    dst: &mut [f32],
    r0: &[f32],
    r1: &[f32],
    x_map: &[(usize, usize, f32)],
    wy: f32,
    tmp: &mut [f32],
) {
    attuned!(
        bilinear_blend_row_impl(dst, r0, r1, x_map, wy, tmp),
        [v4x_t(cfg(avx512)), v3_t, neon_t, wasm128_t, scalar_t]
    );
}

#[attune(_*_t, +v4x(cfg(avx512)))]
fn apply_gtm_row_impl(token: Token, dst: &mut [f32], src: &[f32], a: f32, b: f32, c: f32) {
    <Token as sealed::NnTier>::apply_gtm_row(token, dst, src, a, b, c);
}

pub(crate) fn apply_gtm_row(dst: &mut [f32], src: &[f32], a: f32, b: f32, c: f32) {
    attuned!(
        apply_gtm_row_impl(dst, src, a, b, c),
        [v4x_t(cfg(avx512)), v3_t, neon_t, wasm128_t, scalar_t]
    );
}

#[attune(_*_t, +v4x(cfg(avx512)))]
fn apply_gamma_row_inplace_impl(token: Token, row: &mut [f32], inv_gamma: f32) {
    <Token as sealed::NnTier>::apply_gamma_row_inplace(token, row, inv_gamma);
}

pub(crate) fn apply_gamma_row_inplace(row: &mut [f32], inv_gamma: f32) {
    attuned!(
        apply_gamma_row_inplace_impl(row, inv_gamma),
        [v4x_t(cfg(avx512)), v3_t, neon_t, wasm128_t, scalar_t]
    );
}

#[attune(_*_t, +v4x(cfg(avx512)))]
#[allow(clippy::too_many_arguments)]
fn render_ltm_row_impl(
    token: Token,
    x_brackets: &[(usize, usize, f64)],
    y0_off: usize,
    y1_off: usize,
    fy: f64,
    slice_stride: usize,
    grid_depth: usize,
    gain_row: &[f32],
    gtm_row: &[f32],
    guide_row: &[f32],
    grid: &[f32],
    out_row: &mut [f32],
) {
    <Token as sealed::NnTier>::render_ltm_row(
        token,
        x_brackets,
        y0_off,
        y1_off,
        fy,
        slice_stride,
        grid_depth,
        gain_row,
        gtm_row,
        guide_row,
        grid,
        out_row,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn render_ltm_row(
    x_brackets: &[(usize, usize, f64)],
    y0_off: usize,
    y1_off: usize,
    fy: f64,
    slice_stride: usize,
    grid_depth: usize,
    gain_row: &[f32],
    gtm_row: &[f32],
    guide_row: &[f32],
    grid: &[f32],
    out_row: &mut [f32],
) {
    attuned!(
        render_ltm_row_impl(
            x_brackets,
            y0_off,
            y1_off,
            fy,
            slice_stride,
            grid_depth,
            gain_row,
            gtm_row,
            guide_row,
            grid,
            out_row
        ),
        [v4x_t(cfg(avx512)), v3_t, neon_t, wasm128_t, scalar_t]
    );
}

// =============================================================================
// Approach #3: Safe `#![forbid(unsafe_code)]` INT8 VNNI (`u8 x i8 -> i32`) 3x3
// convolution using `archmage::arcane` + `X64V4xToken` (`_mm512_dpbusd_epi32`)
// with a bit-identical scalar fallback on non-V4x CPUs.
// =============================================================================

/// Per-output-channel symmetric `i8`-quantized `3x3` Reflect-padded convolution weights
/// (`cin % 4 == 0`), packed for `_mm512_dpbusd_epi32` (`u8 x i8 -> i32`, 64 MACs/insn).
#[derive(Debug, Clone)]
pub(crate) struct PackedConv3x3I8 {
    pub(crate) cin: usize,
    pub(crate) cout: usize,
    /// Packed `[q][g][ky][kx][ob]` where each `i32` holds 4 contiguous `i8` weights for
    /// input channels `g*4..g*4+4`.
    pub(crate) packed_i32: Vec<i32>,
    /// Per-output-channel weight scale `absmax[oc] / 127.0` (padded to `ceil(cout/4)*4`).
    pub(crate) w_scale: Vec<f32>,
    /// Per-output-channel sum of all `cin * 9` quantized `i8` weights (padded to `ceil(cout/4)*4`).
    pub(crate) w_sum: Vec<i32>,
    /// Output bias padded to `ceil(cout/4)*4`.
    pub(crate) bias: Vec<f32>,
}

impl PackedConv3x3I8 {
    pub(crate) fn from_f32(wts: &[f32], bias: Option<&[f32]>, cin: usize, cout: usize) -> Self {
        assert_eq!(cin % 4, 0, "PackedConv3x3I8 requires cin % 4 == 0");
        let ng = cin / 4;
        let nq = cout.div_ceil(4);
        let mut packed_i32 = vec![0_i32; nq * ng * 9 * 4];
        let mut w_scale = vec![0.0_f32; nq * 4];
        let mut w_sum = vec![0_i32; nq * 4];
        let bias_pad = pad_bias(bias, cout);

        for oc in 0..cout {
            let mut absmax = 0.0_f32;
            for ic in 0..cin {
                let base = (oc * cin + ic) * 9;
                for &w in &wts[base..base + 9] {
                    absmax = absmax.max(w.abs());
                }
            }
            let scale = if absmax > 0.0 { absmax / 127.0 } else { 1.0 };
            let inv = if absmax > 0.0 { 127.0 / absmax } else { 0.0 };
            w_scale[oc] = scale;

            let q = oc / 4;
            let ob = oc % 4;
            let q_base = q * ng * 36;
            let mut sum = 0_i32;
            for g in 0..ng {
                for ky in 0..3 {
                    for kx in 0..3 {
                        let t = ky * 3 + kx;
                        let mut b = [0_u8; 4];
                        for (lane, b_slot) in b.iter_mut().enumerate() {
                            let ic = g * 4 + lane;
                            let w = wts[(oc * cin + ic) * 9 + t];
                            let wq = (w * inv).round().clamp(-127.0, 127.0) as i8;
                            sum += wq as i32;
                            *b_slot = wq as u8;
                        }
                        packed_i32[q_base + (g * 9 + t) * 4 + ob] = i32::from_le_bytes(b);
                    }
                }
            }
            w_sum[oc] = sum;
        }

        Self {
            cin,
            cout,
            packed_i32,
            w_scale,
            w_sum,
            bias: bias_pad,
        }
    }
}

/// SIMD AVX-512 `[x_min, x_max]` scan across active input rows of a strip.
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[arcane]
fn strip_minmax_v4x(
    token: X64V4xToken,
    src_data: &[f32],
    cin: usize,
    src_hw: usize,
    lo_local: usize,
    hi_local: usize,
    wd: usize,
) -> (f32, f32) {
    use magetypes::simd::generic::f32x16;
    let mut vmin = f32x16::splat_t(token, f32::INFINITY);
    let mut vmax = f32x16::splat_t(token, f32::NEG_INFINITY);
    let mut smin = f32::INFINITY;
    let mut smax = f32::NEG_INFINITY;
    for c in 0..cin {
        let slice = &src_data[c * src_hw + lo_local * wd..c * src_hw + (hi_local + 1) * wd];
        let (chunks, rem) = slice.as_chunks::<16>();
        for chunk in chunks {
            let v = f32x16::load_t(token, chunk);
            vmin = vmin.min(v);
            vmax = vmax.max(v);
        }
        for &v in rem {
            smin = smin.min(v);
            smax = smax.max(v);
        }
    }
    for v in vmin.to_array() {
        smin = smin.min(v);
    }
    for v in vmax.to_array() {
        smax = smax.max(v);
    }
    (smin, smax)
}

/// Vectorized AVX-512 row quantization: packs 16 pixels x 4 channels (`u8`) into `u32` via shifts+ORs
/// (zero `roundf` calls, bit-identical to `round_ties_even`).
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[arcane]
#[allow(clippy::too_many_arguments)]
fn fill_row_u8_pack_v4x(
    token: X64V4xToken,
    src_data: &[f32],
    src_hw: usize,
    src_y0: usize,
    global_y: usize,
    ng: usize,
    wd: usize,
    pwd: usize,
    pcs: usize,
    left_ref: usize,
    right_ref: usize,
    x_min: f32,
    inv_x: f32,
    pin: &mut [u32],
) {
    use magetypes::simd::generic::{f32x16, u32x16};
    let slot = global_y % 3;
    let local_y = global_y - src_y0;
    let vmin = f32x16::splat_t(token, x_min);
    let vinv = f32x16::splat_t(token, inv_x);
    let vzero = f32x16::zero_t(token);
    let v255 = f32x16::splat_t(token, 255.0);

    for g in 0..ng {
        let r0 = &src_data[(g * 4) * src_hw + local_y * wd..][..wd];
        let r1 = &src_data[(g * 4 + 1) * src_hw + local_y * wd..][..wd];
        let r2 = &src_data[(g * 4 + 2) * src_hw + local_y * wd..][..wd];
        let r3 = &src_data[(g * 4 + 3) * src_hw + local_y * wd..][..wd];
        let dst_base = g * pcs + slot * pwd;

        let mut x = 0usize;
        while x + 16 <= wd {
            let q0 = u32x16::<X64V4xToken>::from_raw_t(
                token,
                ((f32x16::load_t(token, (&r0[x..x + 16]).try_into().unwrap()) - vmin) * vinv)
                    .clamp(vzero, v255)
                    .to_i32_round()
                    .raw(),
            );
            let q1 = u32x16::<X64V4xToken>::from_raw_t(
                token,
                ((f32x16::load_t(token, (&r1[x..x + 16]).try_into().unwrap()) - vmin) * vinv)
                    .clamp(vzero, v255)
                    .to_i32_round()
                    .raw(),
            );
            let q2 = u32x16::<X64V4xToken>::from_raw_t(
                token,
                ((f32x16::load_t(token, (&r2[x..x + 16]).try_into().unwrap()) - vmin) * vinv)
                    .clamp(vzero, v255)
                    .to_i32_round()
                    .raw(),
            );
            let q3 = u32x16::<X64V4xToken>::from_raw_t(
                token,
                ((f32x16::load_t(token, (&r3[x..x + 16]).try_into().unwrap()) - vmin) * vinv)
                    .clamp(vzero, v255)
                    .to_i32_round()
                    .raw(),
            );
            let packed: u32x16<X64V4xToken> =
                q0 | q1.shl_const::<8>() | q2.shl_const::<16>() | q3.shl_const::<24>();
            packed.store(
                (&mut pin[dst_base + 1 + x..dst_base + 17 + x])
                    .try_into()
                    .unwrap(),
            );
            x += 16;
        }
        while x < wd {
            let q0 = ((r0[x] - x_min) * inv_x)
                .clamp(0.0, 255.0)
                .round_ties_even() as u8;
            let q1 = ((r1[x] - x_min) * inv_x)
                .clamp(0.0, 255.0)
                .round_ties_even() as u8;
            let q2 = ((r2[x] - x_min) * inv_x)
                .clamp(0.0, 255.0)
                .round_ties_even() as u8;
            let q3 = ((r3[x] - x_min) * inv_x)
                .clamp(0.0, 255.0)
                .round_ties_even() as u8;
            pin[dst_base + 1 + x] = u32::from_le_bytes([q0, q1, q2, q3]);
            x += 1;
        }
        pin[dst_base] = pin[dst_base + 1 + left_ref];
        pin[dst_base + 1 + wd] = pin[dst_base + 1 + right_ref];
        pin[dst_base + 2 + wd..dst_base + pwd].fill(0);
    }
}

/// Quantize a single input row `global_y` (4-channel groups packed as `u32`) into rolling slot.
#[inline]
#[allow(clippy::too_many_arguments)]
fn fill_row_u8_pack(
    src_data: &[f32],
    src_hw: usize,
    src_y0: usize,
    global_y: usize,
    ng: usize,
    wd: usize,
    pwd: usize,
    pcs: usize,
    left_ref: usize,
    right_ref: usize,
    x_min: f32,
    inv_x: f32,
    pin: &mut [u32],
) {
    let slot = global_y % 3;
    let local_y = global_y - src_y0;
    for g in 0..ng {
        let r0 = &src_data[(g * 4) * src_hw + local_y * wd..][..wd];
        let r1 = &src_data[(g * 4 + 1) * src_hw + local_y * wd..][..wd];
        let r2 = &src_data[(g * 4 + 2) * src_hw + local_y * wd..][..wd];
        let r3 = &src_data[(g * 4 + 3) * src_hw + local_y * wd..][..wd];
        let dst_base = g * pcs + slot * pwd;
        for x in 0..wd {
            let q0 = ((r0[x] - x_min) * inv_x)
                .clamp(0.0, 255.0)
                .round_ties_even() as u8;
            let q1 = ((r1[x] - x_min) * inv_x)
                .clamp(0.0, 255.0)
                .round_ties_even() as u8;
            let q2 = ((r2[x] - x_min) * inv_x)
                .clamp(0.0, 255.0)
                .round_ties_even() as u8;
            let q3 = ((r3[x] - x_min) * inv_x)
                .clamp(0.0, 255.0)
                .round_ties_even() as u8;
            pin[dst_base + 1 + x] = u32::from_le_bytes([q0, q1, q2, q3]);
        }
        pin[dst_base] = pin[dst_base + 1 + left_ref];
        pin[dst_base + 1 + wd] = pin[dst_base + 1 + right_ref];
        pin[dst_base + 2 + wd..dst_base + pwd].fill(0);
    }
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[arcane]
#[allow(clippy::too_many_arguments)]
fn conv3x3_i8_row4_v4x(
    token: X64V4xToken,
    pin: &[u32],
    ng: usize,
    packed: &[i32],
    out_scale: [f32; 4],
    out_bias: [f32; 4],
    leaky_slope: Option<f32>,
    out: &mut [f32],
    wd: usize,
    rel_y: usize,
    oc0: usize,
    valid_ocs: usize,
    out_hw: usize,
    pwd: usize,
    pcs: usize,
    slots: [usize; 3],
) {
    use core::arch::x86_64::_mm512_dpbusd_epi32;
    use magetypes::simd::generic::{f32x16, i32x16, u32x16};

    let q_base = (oc0 / 4) * ng * 36;
    let zero = i32x16::zero_t(token).raw();
    let v_scale = [
        f32x16::splat_t(token, out_scale[0]),
        f32x16::splat_t(token, out_scale[1]),
        f32x16::splat_t(token, out_scale[2]),
        f32x16::splat_t(token, out_scale[3]),
    ];
    let v_bias = [
        f32x16::splat_t(token, out_bias[0]),
        f32x16::splat_t(token, out_bias[1]),
        f32x16::splat_t(token, out_bias[2]),
        f32x16::splat_t(token, out_bias[3]),
    ];
    let v_slope = leaky_slope.map(|s| f32x16::splat_t(token, s));

    // Prebuild row pointers for all ng * 3 taps.
    let mut row_off = [0usize; 64];
    debug_assert!(ng * 3 <= 64);
    for g in 0..ng {
        for ky in 0..3 {
            row_off[g * 3 + ky] = g * pcs + slots[ky] * pwd;
        }
    }

    let mut x = 0usize;
    // 2-tile (32 pixels) x 4 output channels = 8 independent VNNI accumulators.
    while x + 32 <= wd {
        let mut acc0 = [zero; 4];
        let mut acc1 = [zero; 4];
        for g in 0..ng {
            let g_wbase = q_base + g * 36;
            for ky in 0..3 {
                let rbase = row_off[g * 3 + ky] + x;
                let ky_wbase = g_wbase + ky * 12;
                for kx in 0..3 {
                    let xv0 = u32x16::load_t(
                        token,
                        (&pin[rbase + kx..rbase + kx + 16]).try_into().unwrap(),
                    )
                    .raw();
                    let xv1 = u32x16::load_t(
                        token,
                        (&pin[rbase + 16 + kx..rbase + 32 + kx]).try_into().unwrap(),
                    )
                    .raw();
                    let woff = ky_wbase + kx * 4;
                    let w0 = i32x16::splat_t(token, packed[woff]).raw();
                    let w1 = i32x16::splat_t(token, packed[woff + 1]).raw();
                    let w2 = i32x16::splat_t(token, packed[woff + 2]).raw();
                    let w3 = i32x16::splat_t(token, packed[woff + 3]).raw();
                    acc0[0] = _mm512_dpbusd_epi32(acc0[0], xv0, w0);
                    acc1[0] = _mm512_dpbusd_epi32(acc1[0], xv1, w0);
                    acc0[1] = _mm512_dpbusd_epi32(acc0[1], xv0, w1);
                    acc1[1] = _mm512_dpbusd_epi32(acc1[1], xv1, w1);
                    acc0[2] = _mm512_dpbusd_epi32(acc0[2], xv0, w2);
                    acc1[2] = _mm512_dpbusd_epi32(acc1[2], xv1, w2);
                    acc0[3] = _mm512_dpbusd_epi32(acc0[3], xv0, w3);
                    acc1[3] = _mm512_dpbusd_epi32(acc1[3], xv1, w3);
                }
            }
        }
        for ob in 0..valid_ocs {
            let mut f0 = i32x16::<X64V4xToken>::from_raw_t(token, acc0[ob])
                .to_f32()
                .mul_add_portable(v_scale[ob], v_bias[ob]);
            let mut f1 = i32x16::<X64V4xToken>::from_raw_t(token, acc1[ob])
                .to_f32()
                .mul_add_portable(v_scale[ob], v_bias[ob]);
            if let Some(vs) = v_slope {
                f0 = f0.max(f0 * vs);
                f1 = f1.max(f1 * vs);
            }
            let dst_base = (oc0 + ob) * out_hw + rel_y * wd + x;
            f0.store((&mut out[dst_base..dst_base + 16]).try_into().unwrap());
            f1.store((&mut out[dst_base + 16..dst_base + 32]).try_into().unwrap());
        }
        x += 32;
    }

    // Remainder 16-pixel full tile.
    while x + 16 <= wd {
        let mut acc = [zero; 4];
        for g in 0..ng {
            let g_wbase = q_base + g * 36;
            for ky in 0..3 {
                let rbase = row_off[g * 3 + ky] + x;
                let ky_wbase = g_wbase + ky * 12;
                for kx in 0..3 {
                    let xv = u32x16::load_t(
                        token,
                        (&pin[rbase + kx..rbase + kx + 16]).try_into().unwrap(),
                    )
                    .raw();
                    let woff = ky_wbase + kx * 4;
                    for ob in 0..4 {
                        let wv = i32x16::splat_t(token, packed[woff + ob]).raw();
                        acc[ob] = _mm512_dpbusd_epi32(acc[ob], xv, wv);
                    }
                }
            }
        }
        for ob in 0..valid_ocs {
            let mut f = i32x16::<X64V4xToken>::from_raw_t(token, acc[ob])
                .to_f32()
                .mul_add_portable(v_scale[ob], v_bias[ob]);
            if let Some(vs) = v_slope {
                f = f.max(f * vs);
            }
            let dst_base = (oc0 + ob) * out_hw + rel_y * wd + x;
            f.store((&mut out[dst_base..dst_base + 16]).try_into().unwrap());
        }
        x += 16;
    }

    // Tail `< 16` pixels (exact via zero-padded `pin`).
    if x < wd {
        let mut acc = [zero; 4];
        for g in 0..ng {
            let g_wbase = q_base + g * 36;
            for ky in 0..3 {
                let rbase = row_off[g * 3 + ky] + x;
                let ky_wbase = g_wbase + ky * 12;
                for kx in 0..3 {
                    let xv = u32x16::load_t(
                        token,
                        (&pin[rbase + kx..rbase + kx + 16]).try_into().unwrap(),
                    )
                    .raw();
                    let woff = ky_wbase + kx * 4;
                    for ob in 0..4 {
                        let wv = i32x16::splat_t(token, packed[woff + ob]).raw();
                        acc[ob] = _mm512_dpbusd_epi32(acc[ob], xv, wv);
                    }
                }
            }
        }
        let rem = wd - x;
        for ob in 0..valid_ocs {
            let mut f = i32x16::<X64V4xToken>::from_raw_t(token, acc[ob])
                .to_f32()
                .mul_add_portable(v_scale[ob], v_bias[ob]);
            if let Some(vs) = v_slope {
                f = f.max(f * vs);
            }
            let lanes = f.to_array();
            let dst_base = (oc0 + ob) * out_hw + rel_y * wd + x;
            out[dst_base..dst_base + rem].copy_from_slice(&lanes[..rem]);
        }
    }
}

/// Bit-identical scalar fallback for `conv3x3_i8_row4` on CPUs without AVX-512 VNNI.
#[allow(clippy::too_many_arguments)]
fn conv3x3_i8_row4_scalar(
    pin: &[u32],
    ng: usize,
    packed: &[i32],
    out_scale: [f32; 4],
    out_bias: [f32; 4],
    leaky_slope: Option<f32>,
    out: &mut [f32],
    wd: usize,
    rel_y: usize,
    oc0: usize,
    valid_ocs: usize,
    out_hw: usize,
    pwd: usize,
    pcs: usize,
    slots: [usize; 3],
) {
    let q_base = (oc0 / 4) * ng * 36;
    for x in 0..wd {
        let mut acc = [0_i32; 4];
        for g in 0..ng {
            let g_wbase = q_base + g * 36;
            for (ky, &slot) in slots.iter().enumerate() {
                let rbase = g * pcs + slot * pwd + x;
                let ky_wbase = g_wbase + ky * 12;
                for kx in 0..3 {
                    let xb = pin[rbase + kx].to_le_bytes();
                    let woff = ky_wbase + kx * 4;
                    for ob in 0..valid_ocs {
                        let wb = packed[woff + ob].to_le_bytes();
                        acc[ob] += (xb[0] as i32) * (wb[0] as i8 as i32)
                            + (xb[1] as i32) * (wb[1] as i8 as i32)
                            + (xb[2] as i32) * (wb[2] as i8 as i32)
                            + (xb[3] as i32) * (wb[3] as i8 as i32);
                    }
                }
            }
        }
        for ob in 0..valid_ocs {
            let mut v = (acc[ob] as f32).mul_add(out_scale[ob], out_bias[ob]);
            if let Some(s) = leaky_slope
                && v < 0.0
            {
                v *= s;
            }
            out[(oc0 + ob) * out_hw + rel_y * wd + x] = v;
        }
    }
}

/// Execute a Reflect-padded `3x3` convolution using dynamic per-strip `u8` activation quantization
/// and pre-quantized `i8` weights (`_mm512_dpbusd_epi32` on `X64V4xToken`, bit-exact scalar fallback),
/// with optional fused `LeakyReLU(slope)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv3x3_d1_window_i8_cancellable(
    src_data: &[f32],
    src_hw: usize,
    src_y0: usize,
    global_h: usize,
    out_y_start: usize,
    out_h: usize,
    wd: usize,
    w: &PackedConv3x3I8,
    leaky_slope: Option<f32>,
    out: &mut [f32],
    pin_u32: &mut Vec<u32>,
    should_cancel: &mut dyn FnMut() -> bool,
) -> bool {
    let cin = w.cin;
    let cout = w.cout;
    let ng = cin / 4;
    let pwd = (wd + 18).max(32);
    let pcs = 3 * pwd;
    let need = ng * pcs;
    if pin_u32.len() < need {
        pin_u32.resize(need, 0);
    }
    let pin = &mut pin_u32[..need];

    // Compute exact dynamic `[x_min, x_max]` across active input rows of this strip.
    let mut min_sy = usize::MAX;
    let mut max_sy = 0usize;
    for rel_y in 0..out_h {
        let oy = out_y_start + rel_y;
        for ky in 0..3 {
            let sy = reflect_index((oy + ky) as isize - 1, global_h);
            min_sy = min_sy.min(sy);
            max_sy = max_sy.max(sy);
        }
    }
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    let v4x_token = X64V4xToken::summon();

    let lo_local = min_sy - src_y0;
    let hi_local = max_sy - src_y0;
    let (x_min, x_max) = {
        #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
        if let Some(tok) = v4x_token {
            strip_minmax_v4x(tok, src_data, cin, src_hw, lo_local, hi_local, wd)
        } else {
            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;
            for c in 0..cin {
                let slice = &src_data[c * src_hw + lo_local * wd..c * src_hw + (hi_local + 1) * wd];
                for &v in slice {
                    mn = mn.min(v);
                    mx = mx.max(v);
                }
            }
            (mn, mx)
        }
        #[cfg(not(all(target_arch = "x86_64", feature = "avx512")))]
        {
            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;
            for c in 0..cin {
                let slice = &src_data[c * src_hw + lo_local * wd..c * src_hw + (hi_local + 1) * wd];
                for &v in slice {
                    mn = mn.min(v);
                    mx = mx.max(v);
                }
            }
            (mn, mx)
        }
    };
    let range = x_max - x_min;
    let x_scale = if range > 1e-12 { range / 255.0 } else { 1.0 };
    let inv_x = if range > 1e-12 { 255.0 / range } else { 0.0 };

    let out_hw = out_h * wd;
    let left_ref = reflect_index(-1, wd);
    let right_ref = reflect_index(wd as isize, wd);
    let mut slot_y = [usize::MAX; 3];

    for rel_y in 0..out_h {
        if (rel_y & 3) == 0 && should_cancel() {
            return false;
        }
        let oy = out_y_start + rel_y;
        let mut slots = [0usize; 3];
        for (ky, slot_out) in slots.iter_mut().enumerate() {
            let sy = reflect_index((oy + ky) as isize - 1, global_h);
            let slot = sy % 3;
            if slot_y[slot] != sy {
                #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
                if let Some(tok) = v4x_token {
                    fill_row_u8_pack_v4x(
                        tok, src_data, src_hw, src_y0, sy, ng, wd, pwd, pcs, left_ref, right_ref,
                        x_min, inv_x, pin,
                    );
                } else {
                    fill_row_u8_pack(
                        src_data, src_hw, src_y0, sy, ng, wd, pwd, pcs, left_ref, right_ref, x_min,
                        inv_x, pin,
                    );
                }
                #[cfg(not(all(target_arch = "x86_64", feature = "avx512")))]
                fill_row_u8_pack(
                    src_data, src_hw, src_y0, sy, ng, wd, pwd, pcs, left_ref, right_ref, x_min,
                    inv_x, pin,
                );
                slot_y[slot] = sy;
            }
            *slot_out = slot;
        }

        for oc0 in (0..cout).step_by(4) {
            let valid_ocs = (cout - oc0).min(4);
            let mut out_scale = [0.0_f32; 4];
            let mut out_bias = [0.0_f32; 4];
            for ob in 0..valid_ocs {
                let oc = oc0 + ob;
                let ws = w.w_scale[oc];
                out_scale[ob] = x_scale * ws;
                out_bias[ob] = w.bias[oc] + x_min * ws * (w.w_sum[oc] as f32);
            }
            #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
            if let Some(tok) = v4x_token {
                conv3x3_i8_row4_v4x(
                    tok,
                    pin,
                    ng,
                    &w.packed_i32,
                    out_scale,
                    out_bias,
                    leaky_slope,
                    out,
                    wd,
                    rel_y,
                    oc0,
                    valid_ocs,
                    out_hw,
                    pwd,
                    pcs,
                    slots,
                );
                continue;
            }
            conv3x3_i8_row4_scalar(
                pin,
                ng,
                &w.packed_i32,
                out_scale,
                out_bias,
                leaky_slope,
                out,
                wd,
                rel_y,
                oc0,
                valid_ocs,
                out_hw,
                pwd,
                pcs,
                slots,
            );
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(n: usize, seed: u32, scale: f32) -> Vec<f32> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((s >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * scale
            })
            .collect()
    }

    #[derive(Clone, Copy, Debug)]
    enum Tier {
        Scalar,
        #[cfg(target_arch = "x86_64")]
        V3(X64V3Token),
        #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
        V4x(X64V4xToken),
        #[cfg(target_arch = "aarch64")]
        Neon(NeonToken),
        #[cfg(target_arch = "wasm32")]
        Wasm(Wasm128Token),
    }

    fn available_tiers() -> Vec<Tier> {
        #[allow(unused_mut)]
        let mut v = vec![Tier::Scalar];
        #[cfg(target_arch = "x86_64")]
        if let Some(t) = X64V3Token::summon() {
            v.push(Tier::V3(t));
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
        if let Some(t) = X64V4xToken::summon() {
            v.push(Tier::V4x(t));
        }
        #[cfg(target_arch = "aarch64")]
        if let Some(t) = NeonToken::summon() {
            v.push(Tier::Neon(t));
        }
        #[cfg(target_arch = "wasm32")]
        if let Some(t) = Wasm128Token::summon() {
            v.push(Tier::Wasm(t));
        }
        v
    }

    #[test]
    fn conv3x3_conv1x1_and_elementwise_are_bit_exact_across_all_tiers_and_widths() {
        let tiers = available_tiers();
        // Covers narrow (< W), exact multiples, and odd tails across cin > IC_BLOCK and partial cout quads.
        for &(cin, cout, h, wd, pad_mode) in &[
            (3, 10, 5, 1, PadMode::Reflect),
            (3, 10, 5, 7, PadMode::Reflect),
            (12, 24, 5, 19, PadMode::Reflect),
            (24, 24, 5, 37, PadMode::Reflect),
            (36, 12, 4, 33, PadMode::Zero),
        ] {
            let inp = lcg(cin * h * wd, 17 + wd as u32, 2.0);
            let wts = lcg(cout * cin * 9, 29 + cin as u32, 0.5);
            let bias = lcg(cout, 43, 0.25);
            let packed = pack_conv3x3(&wts, cin, cout);
            let bias_pad = pad_bias(Some(&bias), cout);
            let src_desc = [(&inp[..], cin, h * wd)];

            let mut ref_out: Option<Vec<f32>> = None;
            for &tier in &tiers {
                let mut out = vec![0.0_f32; cout * h * wd];
                let mut pin = Vec::new();
                let mut never = || false;
                let ok = match tier {
                    Tier::Scalar => conv3x3_d1_window_impl_scalar_t(
                        ScalarToken,
                        &src_desc,
                        0,
                        h,
                        0,
                        h,
                        wd,
                        pad_mode,
                        &packed,
                        &bias_pad,
                        cin,
                        cout,
                        &mut out,
                        &mut pin,
                        &mut never,
                    ),
                    #[cfg(target_arch = "x86_64")]
                    Tier::V3(t) => conv3x3_d1_window_impl_v3_t(
                        t, &src_desc, 0, h, 0, h, wd, pad_mode, &packed, &bias_pad, cin, cout,
                        &mut out, &mut pin, &mut never,
                    ),
                    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
                    Tier::V4x(t) => conv3x3_d1_window_impl_v4x_t(
                        t, &src_desc, 0, h, 0, h, wd, pad_mode, &packed, &bias_pad, cin, cout,
                        &mut out, &mut pin, &mut never,
                    ),
                    #[cfg(target_arch = "aarch64")]
                    Tier::Neon(t) => conv3x3_d1_window_impl_neon_t(
                        t, &src_desc, 0, h, 0, h, wd, pad_mode, &packed, &bias_pad, cin, cout,
                        &mut out, &mut pin, &mut never,
                    ),
                    #[cfg(target_arch = "wasm32")]
                    Tier::Wasm(t) => conv3x3_d1_window_impl_wasm128_t(
                        t, &src_desc, 0, h, 0, h, wd, pad_mode, &packed, &bias_pad, cin, cout,
                        &mut out, &mut pin, &mut never,
                    ),
                };
                assert!(ok);
                if let Some(ref want) = ref_out {
                    for (i, (&a, &b)) in out.iter().zip(want.iter()).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "conv3x3 tier {tier:?} mismatch ({cin}->{cout} {h}x{wd} {pad_mode:?}) at {i}: {a} vs {b}"
                        );
                    }
                } else {
                    ref_out = Some(out);
                }
            }
        }

        // Cross-tier bit-exact check for tanh, leaky_relu, GTM tone curve, and gamma powf.
        let sample: Vec<f32> = (0..53).map(|i| (i as f32) / 52.0).collect();
        let signed: Vec<f32> = (0..53).map(|i| (i as f32 - 26.0) * 0.35).collect();

        let mut ref_tanh = None;
        let mut ref_gtm = None;
        let mut ref_gamma = None;
        let mut ref_lrelu = None;

        for &tier in &tiers {
            let mut t_buf = signed.clone();
            let mut lr_buf = signed.clone();
            let mut gtm_buf = vec![0.0_f32; sample.len()];
            let mut gam_buf = sample.clone();

            match tier {
                Tier::Scalar => {
                    tanh_impl_scalar_t(ScalarToken, &mut t_buf);
                    leaky_relu_impl_scalar_t(ScalarToken, &mut lr_buf, 0.2);
                    apply_gtm_row_impl_scalar_t(ScalarToken, &mut gtm_buf, &sample, 1.3, 1.7, 0.8);
                    apply_gamma_row_inplace_impl_scalar_t(ScalarToken, &mut gam_buf, 1.0 / 2.2);
                }
                #[cfg(target_arch = "x86_64")]
                Tier::V3(t) => {
                    tanh_impl_v3_t(t, &mut t_buf);
                    leaky_relu_impl_v3_t(t, &mut lr_buf, 0.2);
                    apply_gtm_row_impl_v3_t(t, &mut gtm_buf, &sample, 1.3, 1.7, 0.8);
                    apply_gamma_row_inplace_impl_v3_t(t, &mut gam_buf, 1.0 / 2.2);
                }
                #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
                Tier::V4x(t) => {
                    tanh_impl_v4x_t(t, &mut t_buf);
                    leaky_relu_impl_v4x_t(t, &mut lr_buf, 0.2);
                    apply_gtm_row_impl_v4x_t(t, &mut gtm_buf, &sample, 1.3, 1.7, 0.8);
                    apply_gamma_row_inplace_impl_v4x_t(t, &mut gam_buf, 1.0 / 2.2);
                }
                #[cfg(target_arch = "aarch64")]
                Tier::Neon(t) => {
                    tanh_impl_neon_t(t, &mut t_buf);
                    leaky_relu_impl_neon_t(t, &mut lr_buf, 0.2);
                    apply_gtm_row_impl_neon_t(t, &mut gtm_buf, &sample, 1.3, 1.7, 0.8);
                    apply_gamma_row_inplace_impl_neon_t(t, &mut gam_buf, 1.0 / 2.2);
                }
                #[cfg(target_arch = "wasm32")]
                Tier::Wasm(t) => {
                    tanh_impl_wasm128_t(t, &mut t_buf);
                    leaky_relu_impl_wasm128_t(t, &mut lr_buf, 0.2);
                    apply_gtm_row_impl_wasm128_t(t, &mut gtm_buf, &sample, 1.3, 1.7, 0.8);
                    apply_gamma_row_inplace_impl_wasm128_t(t, &mut gam_buf, 1.0 / 2.2);
                }
            }

            let check = |name: &str, got: &[f32], slot: &mut Option<Vec<f32>>| {
                if let Some(ref want) = *slot {
                    for (i, (&a, &b)) in got.iter().zip(want.iter()).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "{name} tier {tier:?} mismatch at {i}: {a} vs {b}"
                        );
                    }
                } else {
                    *slot = Some(got.to_vec());
                }
            };
            check("tanh", &t_buf, &mut ref_tanh);
            check("leaky_relu", &lr_buf, &mut ref_lrelu);
            check("gtm", &gtm_buf, &mut ref_gtm);
            check("gamma", &gam_buf, &mut ref_gamma);
        }
    }

    #[test]
    fn conv3x3_i8_vnni_matches_scalar_bit_exact_across_odd_widths() {
        #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
        {
            let Some(tok) = X64V4xToken::summon() else {
                return;
            };
            let cin = 12;
            let cout = 10;
            let wts = lcg(cout * cin * 9, 1337, 0.5);
            let bias = lcg(cout, 4242, 0.2);
            let packed = PackedConv3x3I8::from_f32(&wts, Some(&bias), cin, cout);

            for &wd in &[1usize, 3, 15, 16, 17, 31, 32, 33, 65] {
                let h = 5;
                let src = lcg(cin * h * wd, 9001 + wd as u32, 3.0);
                let mut out_v4x = vec![0.0_f32; cout * h * wd];
                let mut pin_v4x = Vec::new();
                let ok = conv3x3_d1_window_i8_cancellable(
                    &src,
                    h * wd,
                    0,
                    h,
                    0,
                    h,
                    wd,
                    &packed,
                    Some(0.01),
                    &mut out_v4x,
                    &mut pin_v4x,
                    &mut || false,
                );
                assert!(ok);

                let (x_min, x_max) = strip_minmax_v4x(tok, &src, cin, h * wd, 0, h - 1, wd);
                let range = x_max - x_min;
                let x_scale = if range > 1e-12 { range / 255.0 } else { 1.0 };
                let inv_x = if range > 1e-12 { 255.0 / range } else { 0.0 };
                let ng = cin / 4;
                let pwd = (wd + 18).max(32);
                let pcs = 3 * pwd;
                let mut pin_sc = vec![0u32; ng * pcs];
                let left_ref = reflect_index(-1, wd);
                let right_ref = reflect_index(wd as isize, wd);
                let mut slot_y = [usize::MAX; 3];
                let mut out_sc = vec![0.0_f32; cout * h * wd];
                for rel_y in 0..h {
                    let mut slots = [0usize; 3];
                    for (ky, slot_out) in slots.iter_mut().enumerate() {
                        let sy = reflect_index((rel_y + ky) as isize - 1, h);
                        let slot = sy % 3;
                        if slot_y[slot] != sy {
                            fill_row_u8_pack(
                                &src,
                                h * wd,
                                0,
                                sy,
                                ng,
                                wd,
                                pwd,
                                pcs,
                                left_ref,
                                right_ref,
                                x_min,
                                inv_x,
                                &mut pin_sc,
                            );
                            slot_y[slot] = sy;
                        }
                        *slot_out = slot;
                    }
                    for oc0 in (0..cout).step_by(4) {
                        let valid_ocs = (cout - oc0).min(4);
                        let mut out_scale = [0.0_f32; 4];
                        let mut out_bias = [0.0_f32; 4];
                        for ob in 0..valid_ocs {
                            let oc = oc0 + ob;
                            let ws = packed.w_scale[oc];
                            out_scale[ob] = x_scale * ws;
                            out_bias[ob] = packed.bias[oc] + x_min * ws * (packed.w_sum[oc] as f32);
                        }
                        conv3x3_i8_row4_scalar(
                            &pin_sc,
                            ng,
                            &packed.packed_i32,
                            out_scale,
                            out_bias,
                            Some(0.01),
                            &mut out_sc,
                            wd,
                            rel_y,
                            oc0,
                            valid_ocs,
                            h * wd,
                            pwd,
                            pcs,
                            slots,
                        );
                    }
                }
                for (i, (&a, &b)) in out_v4x.iter().zip(out_sc.iter()).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "INT8 VNNI vs scalar mismatch at wd={wd} idx={i}: {a} vs {b}"
                    );
                }
            }
        }
    }
}
