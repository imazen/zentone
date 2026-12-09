//! SIMD-accelerated tone mapping kernels.
//!
//! Each curve has a single `#[archmage::magetypes(define(f32x8), ...)]`
//! kernel that the macro expands into per-tier variants (AVX-512, AVX2+FMA,
//! NEON, WASM128, scalar). `archmage::incant!` selects the best tier at
//! runtime. Respects `#![forbid(unsafe_code)]`.

use archmage::incant;

pub(crate) mod curves;

// ============================================================================
// Public dispatch — match on channel count, route to a magetypes _tier fn.
// ============================================================================

/// BT.2390 EETF strip kernel.
///
/// Bt2390 was the ONLY curve in `ToneMapCurve::map_row` without a SIMD row
/// path — it fell through to the per-pixel scalar loop. That made it the most
/// expensive curve in the suite (26.49us for a 3840-px row vs AgX's 14.11us)
/// while gaining nothing from SIMD (0.99x NEON-vs-scalar), because the per-pixel
/// kernel recomputes `ks = (1.5*target/source - 0.5).clamp(0,1)` — a divide, an
/// FMA and a clamp — on every channel, and branches on `e1 < ks`.
///
/// Here `ks` and the reciprocals are hoisted (they depend only on the curve
/// parameters) and the knee is branchless, matching the shape the other
/// `*_row` kernels already use.
#[inline]
pub(crate) fn bt2390_row(row: &mut [f32], ch: usize, source_peak: f32, target_peak: f32) {
    // Identity case: clamp negatives identically to `ToneMapCurve::Bt2390::map_rgb`.
    if source_peak <= target_peak || source_peak <= 0.0 {
        match ch {
            3 => {
                for px in row.chunks_exact_mut(3) {
                    px[0] = px[0].max(0.0);
                    px[1] = px[1].max(0.0);
                    px[2] = px[2].max(0.0);
                }
            }
            4 => {
                for px in row.chunks_exact_mut(4) {
                    px[0] = px[0].max(0.0);
                    px[1] = px[1].max(0.0);
                    px[2] = px[2].max(0.0);
                }
            }
            _ => {}
        }
        return;
    }
    let p = Bt2390Params {
        inv_source: 1.0 / source_peak,
        ks: (1.5 * target_peak / source_peak - 0.5).clamp(0.0, 1.0),
        out_scale: target_peak,
    };
    match ch {
        3 => incant!(bt2390_3_tier(row, &p), [v4, v3, neon, wasm128, scalar]),
        4 => incant!(bt2390_4_tier(row, &p), [v4, v3, neon, wasm128, scalar]),
        _ => {}
    }
}

#[inline]
pub(crate) fn narkowicz_row(row: &mut [f32], ch: usize) {
    match ch {
        3 => incant!(narkowicz_3_tier(row), [v4, v3, neon, wasm128, scalar]),
        4 => incant!(narkowicz_4_tier(row), [v4, v3, neon, wasm128, scalar]),
        _ => {}
    }
}

#[inline]
pub(crate) fn hable_row(row: &mut [f32], ch: usize) {
    match ch {
        3 => incant!(hable_3_tier(row), [v4, v3, neon, wasm128, scalar]),
        4 => incant!(hable_4_tier(row), [v4, v3, neon, wasm128, scalar]),
        _ => {}
    }
}

#[inline]
pub(crate) fn aces_ap1_row(row: &mut [f32], ch: usize) {
    // ACES is a cross-channel matrix → per-pixel; the tier's target_feature
    // context still lets LLVM auto-vectorize the rational polynomial.
    match ch {
        3 => incant!(aces_3_tier(row), [v4, v3, neon, wasm128, scalar]),
        4 => incant!(aces_4_tier(row), [v4, v3, neon, wasm128, scalar]),
        _ => {}
    }
}

#[inline]
pub(crate) fn agx_row(row: &mut [f32], ch: usize, look: crate::AgxLook) {
    // Encode look as (slope, power, saturation) tuples for SIMD dispatch.
    // None = Default (no look), Some(_) carries Punchy/Golden parameters.
    let params: Option<([f32; 3], [f32; 3], [f32; 3])> = match look {
        crate::AgxLook::Default => None,
        crate::AgxLook::Punchy => Some(([1.0, 1.0, 1.0], [1.35, 1.35, 1.35], [1.4, 1.4, 1.4])),
        crate::AgxLook::Golden => Some(([1.0, 0.9, 0.5], [0.8, 0.8, 0.8], [1.3, 1.3, 1.3])),
    };
    // AgX kernel uses f32x8::log2_midp / pow_midp which require F32x8Convert.
    // V4 (AVX-512) doesn't implement F32x8Convert for the f32x8 type, so the
    // chunk-of-8 SIMD path runs on V3 (AVX2). AVX-512 CPUs also support AVX2,
    // so this only changes which tier the dispatcher picks — never user-
    // visible. The `agx_*_tier` wrappers do the gather/scatter outside the
    // tier context and call the magetypes-generated kernel via `incant!`.
    match ch {
        3 => agx_3_tier(row, params),
        4 => agx_4_tier(row, params),
        _ => {}
    }
}

// ============================================================================
// Narkowicz — `x * (a*x + b) / (x * (c*x + d) + e)`, RGB and RGBA.
// ============================================================================

// Pre-clamp x to [0, X_MAX] before the rational. This matches the scalar
// `filmic_narkowicz` early-out for x <= 0 and x > 65536 (where the curve
// has saturated well past 1.0 anyway) and prevents x*x overflowing to Inf
// for huge inputs (which would yield Inf/Inf = NaN). The final `.min(one)`
// would mask NaN to 1.0 on x86 SSE/AVX (returns 2nd operand on NaN) but
// NOT on ARM NEON (`vminq_f32` propagates NaN), so without this pre-clamp
// the NEON path fails the bruteforce_robustness test on f32::MAX-class
// inputs. 65536 is well past the asymptote (≈1.033, clamped to 1.0).
const NARKOWICZ_X_MAX: f32 = 65536.0;

#[archmage::magetypes(define(f32x8), v4(cfg(avx512)), v3, neon, wasm128, scalar)]
fn narkowicz_3_tier(token: Token, row: &mut [f32]) {
    let a = f32x8::splat_t(token, 2.51);
    let b = f32x8::splat_t(token, 0.03);
    let c = f32x8::splat_t(token, 2.43);
    let d = f32x8::splat_t(token, 0.59);
    let e = f32x8::splat_t(token, 0.14);
    let zero = f32x8::zero_t(token);
    let one = f32x8::splat_t(token, 1.0);
    let xmax = f32x8::splat_t(token, NARKOWICZ_X_MAX);
    let (chunks, tail) = f32x8::partition_slice_mut_t(token, row);
    for chunk in chunks.iter_mut() {
        let x = f32x8::load_t(token, chunk).max(zero).min(xmax);
        (x * (a * x + b) / (x * (c * x + d) + e))
            .max(zero)
            .min(one)
            .store(chunk);
    }
    for v in tail.iter_mut() {
        *v = crate::curves::filmic_narkowicz(*v);
    }
}

#[archmage::magetypes(define(f32x8), v4(cfg(avx512)), v3, neon, wasm128, scalar)]
fn narkowicz_4_tier(token: Token, row: &mut [f32]) {
    let a = f32x8::splat_t(token, 2.51);
    let b = f32x8::splat_t(token, 0.03);
    let c = f32x8::splat_t(token, 2.43);
    let d = f32x8::splat_t(token, 0.59);
    let e = f32x8::splat_t(token, 0.14);
    let zero = f32x8::zero_t(token);
    let one = f32x8::splat_t(token, 1.0);
    let xmax = f32x8::splat_t(token, NARKOWICZ_X_MAX);
    let (chunks, tail) = f32x8::partition_slice_mut_t(token, row);
    for chunk in chunks.iter_mut() {
        let alphas = [chunk[3], chunk[7]];
        let x = f32x8::load_t(token, chunk).max(zero).min(xmax);
        (x * (a * x + b) / (x * (c * x + d) + e))
            .max(zero)
            .min(one)
            .store(chunk);
        chunk[3] = alphas[0];
        chunk[7] = alphas[1];
    }
    for c in tail.chunks_exact_mut(4) {
        c[0] = crate::curves::filmic_narkowicz(c[0]);
        c[1] = crate::curves::filmic_narkowicz(c[1]);
        c[2] = crate::curves::filmic_narkowicz(c[2]);
    }
}

// ============================================================================
// Hable filmic — rational polynomial with white-point scale, RGB and RGBA.
// ============================================================================

// Pre-clamp `x*EXPOSURE_BIAS` to a safe range. Without this, huge inputs
// (>~1e19) cause `x * (A*x + ...)` to overflow to +Inf in both numerator
// and denominator, yielding Inf/Inf = NaN. On x86 the trailing `.min(one)`
// hides the NaN by returning the second operand, but ARM NEON's
// `vminq_f32` propagates NaN — so the bruteforce_robustness test fails on
// aarch64 for f32::MAX-class inputs. The Hable curve saturates well below
// x = 11.2 (the white point), so any cap >> that is safe; 65536 is the
// same cap used for Narkowicz and well within f32 squaring headroom.
const HABLE_X_MAX: f32 = 65536.0;

#[archmage::magetypes(define(f32x8), v4(cfg(avx512)), v3, neon, wasm128, scalar)]
fn hable_3_tier(token: Token, row: &mut [f32]) {
    let a = f32x8::splat_t(token, 0.15);
    let bv = f32x8::splat_t(token, 0.50);
    let cb = f32x8::splat_t(token, 0.05);
    let de = f32x8::splat_t(token, 0.004);
    let df = f32x8::splat_t(token, 0.06);
    let ef = f32x8::splat_t(token, 0.02 / 0.30);
    let exp = f32x8::splat_t(token, 2.0);
    let ws = f32x8::splat_t(token, {
        const fn p(x: f32) -> f32 {
            ((x * (0.15 * x + 0.05) + 0.004) / (x * (0.15 * x + 0.50) + 0.06)) - 0.02 / 0.30
        }
        1.0 / p(11.2)
    });
    let zero = f32x8::zero_t(token);
    let one = f32x8::splat_t(token, 1.0);
    let xmax = f32x8::splat_t(token, HABLE_X_MAX);
    let (chunks, tail) = f32x8::partition_slice_mut_t(token, row);
    for chunk in chunks.iter_mut() {
        let v_raw = f32x8::load_t(token, chunk);
        let pos = v_raw.simd_gt(zero);
        let v = f32x8::blend(pos, v_raw, zero).min(xmax);
        let x = v * exp;
        let r = ((x * (a * x + cb) + de) / (x * (a * x + bv) + df) - ef) * ws;
        f32x8::blend(pos, r.min(one), zero).store(chunk);
    }
    for v in tail.iter_mut() {
        *v = crate::curves::hable_filmic(*v);
    }
}

#[archmage::magetypes(define(f32x8), v4(cfg(avx512)), v3, neon, wasm128, scalar)]
fn hable_4_tier(token: Token, row: &mut [f32]) {
    let a = f32x8::splat_t(token, 0.15);
    let bv = f32x8::splat_t(token, 0.50);
    let cb = f32x8::splat_t(token, 0.05);
    let de = f32x8::splat_t(token, 0.004);
    let df = f32x8::splat_t(token, 0.06);
    let ef = f32x8::splat_t(token, 0.02 / 0.30);
    let exp = f32x8::splat_t(token, 2.0);
    let ws = f32x8::splat_t(token, {
        const fn p(x: f32) -> f32 {
            ((x * (0.15 * x + 0.05) + 0.004) / (x * (0.15 * x + 0.50) + 0.06)) - 0.02 / 0.30
        }
        1.0 / p(11.2)
    });
    let zero = f32x8::zero_t(token);
    let one = f32x8::splat_t(token, 1.0);
    let xmax = f32x8::splat_t(token, HABLE_X_MAX);
    let (chunks, tail) = f32x8::partition_slice_mut_t(token, row);
    for chunk in chunks.iter_mut() {
        let alphas = [chunk[3], chunk[7]];
        let v_raw = f32x8::load_t(token, chunk);
        let pos = v_raw.simd_gt(zero);
        let v = f32x8::blend(pos, v_raw, zero).min(xmax);
        let x = v * exp;
        let r = ((x * (a * x + cb) + de) / (x * (a * x + bv) + df) - ef) * ws;
        f32x8::blend(pos, r.min(one), zero).store(chunk);
        chunk[3] = alphas[0];
        chunk[7] = alphas[1];
    }
    for c in tail.chunks_exact_mut(4) {
        c[0] = crate::curves::hable_filmic(c[0]);
        c[1] = crate::curves::hable_filmic(c[1]);
        c[2] = crate::curves::hable_filmic(c[2]);
    }
}

// ============================================================================
// ACES AP1 — cross-channel matrix, processed per-pixel. Lifted into the
// tier-specific target_feature context so LLVM auto-vectorizes the polynomial
// inside aces_ap1.
// ============================================================================

#[archmage::magetypes(define(f32x8), v4(cfg(avx512)), v3, neon, wasm128, scalar)]
fn aces_3_tier(_token: Token, row: &mut [f32]) {
    for c in row.chunks_exact_mut(3) {
        let o = crate::curves::aces_ap1([c[0], c[1], c[2]]);
        c[0] = o[0];
        c[1] = o[1];
        c[2] = o[2];
    }
}

#[archmage::magetypes(define(f32x8), v4(cfg(avx512)), v3, neon, wasm128, scalar)]
fn aces_4_tier(_token: Token, row: &mut [f32]) {
    for c in row.chunks_exact_mut(4) {
        let o = crate::curves::aces_ap1([c[0], c[1], c[2]]);
        c[0] = o[0];
        c[1] = o[1];
        c[2] = o[2];
    }
}

// ============================================================================
// AgX — 8-pixel SOA kernel with vectorized log2 + polynomial + optional look.
//
// Note: AgX uses `f32x8::log2_midp` and `f32x8::pow_midp` which require the
// `F32x8Convert` trait. AVX-512 (V4) doesn't implement that for the f32x8
// type, so AgX skips V4 and runs on V3 (AVX2) on x86. AVX-512-capable CPUs
// still support AVX2, so this is a no-op on the user side — the dispatcher
// just picks the V3 path.
// ============================================================================

/// Recover the AgxLook from optional params (used by the scalar tail loop).
fn params_to_look(params: Option<([f32; 3], [f32; 3], [f32; 3])>) -> crate::AgxLook {
    match params {
        None => crate::AgxLook::Default,
        Some(([1.0, 1.0, 1.0], [1.35, 1.35, 1.35], [1.4, 1.4, 1.4])) => crate::AgxLook::Punchy,
        Some(_) => crate::AgxLook::Golden,
    }
}

/// Process 8 SOA RGB pixels through the full AgX pipeline:
/// inset → log2 → contrast → look → outset → clamp.
///
/// `params == None` skips the look step (Default look).
#[archmage::magetypes(define(f32x8), v3, neon, wasm128, scalar)]
fn agx_kernel_8(
    token: Token,
    rin: [f32; 8],
    gin: [f32; 8],
    bin: [f32; 8],
    params: Option<([f32; 3], [f32; 3], [f32; 3])>,
) -> ([f32; 8], [f32; 8], [f32; 8]) {
    const AGX_MIN_EV: f32 = -12.47393;
    const AGX_MAX_EV: f32 = 4.026069;
    const RECIP_EV: f32 = 1.0 / (AGX_MAX_EV - AGX_MIN_EV);

    let r = f32x8::from_array_t(token, rin);
    let g = f32x8::from_array_t(token, gin);
    let b = f32x8::from_array_t(token, bin);

    // Inset matrix (Blender AgX, OCIO row-major — rows sum to 1.0).
    let z0r = f32x8::splat_t(token, 0.856627153315983) * r
        + f32x8::splat_t(token, 0.0951212405381588) * g
        + f32x8::splat_t(token, 0.0482516061458583) * b;
    let z0g = f32x8::splat_t(token, 0.137318972929847) * r
        + f32x8::splat_t(token, 0.761241990602591) * g
        + f32x8::splat_t(token, 0.101439036467562) * b;
    let z0b = f32x8::splat_t(token, 0.11189821299995) * r
        + f32x8::splat_t(token, 0.0767994186031903) * g
        + f32x8::splat_t(token, 0.811302368396859) * b;

    // log2(max(x, 1e-10)), clamped to EV range, normalized to [0, 1].
    let floor = f32x8::splat_t(token, 1e-10);
    let min_ev = f32x8::splat_t(token, AGX_MIN_EV);
    let max_ev = f32x8::splat_t(token, AGX_MAX_EV);
    let recip = f32x8::splat_t(token, RECIP_EV);

    let z2r = (z0r.max(floor).log2_midp().max(min_ev).min(max_ev) - min_ev) * recip;
    let z2g = (z0g.max(floor).log2_midp().max(min_ev).min(max_ev) - min_ev) * recip;
    let z2b = (z0b.max(floor).log2_midp().max(min_ev).min(max_ev) - min_ev) * recip;

    // Contrast polynomial normalized to 0→0, 1→1 and re-centered at `u = x - 0.5`
    // so every partial sum stays < 0.8 (avoiding ~38x f32 cancellation near x=1).
    let zero = f32x8::zero_t(token);
    let half = f32x8::splat_t(token, 0.5);
    let contrast = |x: f32x8| -> f32x8 {
        let u = x - half;
        let u2 = u * u;
        let u4 = u2 * u2;
        let u6 = u4 * u2;
        let w0 = f32x8::splat_t(token, 0.294_219_17) + f32x8::splat_t(token, 1.796_245_8) * u;
        let w1 = f32x8::splat_t(token, 2.460_932_5) + f32x8::splat_t(token, -5.508_311_7) * u;
        let w2 = f32x8::splat_t(token, -10.508_557) + f32x8::splat_t(token, 13.853_117) * u;
        let w3 = f32x8::splat_t(token, 15.829_216) + f32x8::splat_t(token, -18.239_342) * u;
        (w0 + w1 * u2 + w2 * u4 + w3 * u6).max(zero)
    };
    let cr = contrast(z2r);
    let cg = contrast(z2g);
    let cb = contrast(z2b);

    // Look transform: slope → pow → saturation blend. None = no-op (Default).
    let (lr, lg, lb) = match params {
        None => (cr, cg, cb),
        Some((slope, power, saturation)) => {
            let dr = (f32x8::splat_t(token, slope[0]) * cr).max(zero);
            let dg = (f32x8::splat_t(token, slope[1]) * cg).max(zero);
            let db = (f32x8::splat_t(token, slope[2]) * cb).max(zero);

            let pow_pos = |v: f32x8, p: f32| {
                let res = if p > 1.0 {
                    v * v.pow_midp(p - 1.0)
                } else {
                    v.pow_midp(p)
                };
                f32x8::blend(v.simd_gt(zero), res, zero)
            };
            let (zr, zg, zb) = if power == [1.0, 1.0, 1.0] {
                (dr, dg, db)
            } else {
                (
                    pow_pos(dr, power[0]),
                    pow_pos(dg, power[1]),
                    pow_pos(db, power[2]),
                )
            };

            let luma = f32x8::splat_t(token, 0.2126) * zr
                + f32x8::splat_t(token, 0.7152) * zg
                + f32x8::splat_t(token, 0.0722) * zb;

            let or = f32x8::splat_t(token, saturation[0]) * (zr - luma) + luma;
            let og = f32x8::splat_t(token, saturation[1]) * (zg - luma) + luma;
            let ob = f32x8::splat_t(token, saturation[2]) * (zb - luma) + luma;
            (or, og, ob)
        }
    };

    // Outset matrix + clamp to [0, 1] + 2.2 display EOTF -> display-linear.
    // Using `v * v * pow_midp(v, 0.2)` reduces the mantissa-boundary step of
    // `pow_midp` by 11x compared to `pow_midp(2.2)`, keeping 4K ramps strictly
    // monotonic and within 1e-6 of `libm::powf(v, 2.2)`.
    let one = f32x8::splat_t(token, 1.0);
    let pow22 = |v: f32x8| f32x8::blend(v.simd_gt(zero), v * v * v.pow_midp(0.2), zero);
    let or = pow22(
        (f32x8::splat_t(token, 1.19744107688770) * lr
            + f32x8::splat_t(token, -0.144261512698001) * lg
            + f32x8::splat_t(token, -0.0531795641897042) * lb)
            .max(zero)
            .min(one),
    );
    let og = pow22(
        (f32x8::splat_t(token, -0.196474626321346) * lr
            + f32x8::splat_t(token, 1.35409513146973) * lg
            + f32x8::splat_t(token, -0.157620505148385) * lb)
            .max(zero)
            .min(one),
    );
    let ob = pow22(
        (f32x8::splat_t(token, -0.146557417106601) * lr
            + f32x8::splat_t(token, -0.108284058788469) * lg
            + f32x8::splat_t(token, 1.25484147589507) * lb)
            .max(zero)
            .min(one),
    );

    (or.to_array(), og.to_array(), ob.to_array())
}

#[inline]
fn agx_3_tier(row: &mut [f32], params: Option<([f32; 3], [f32; 3], [f32; 3])>) {
    let look = params_to_look(params);
    let mut iter = row.chunks_exact_mut(24);
    for chunk in &mut iter {
        let mut ra = [0.0_f32; 8];
        let mut ga = [0.0_f32; 8];
        let mut ba = [0.0_f32; 8];
        for i in 0..8 {
            ra[i] = chunk[i * 3].max(0.0);
            ga[i] = chunk[i * 3 + 1].max(0.0);
            ba[i] = chunk[i * 3 + 2].max(0.0);
        }
        let (ro, go, bo) = incant!(
            agx_kernel_8(ra, ga, ba, params),
            [v3, neon, wasm128, scalar]
        );
        for i in 0..8 {
            chunk[i * 3] = ro[i];
            chunk[i * 3 + 1] = go[i];
            chunk[i * 3 + 2] = bo[i];
        }
    }
    for c in iter.into_remainder().chunks_exact_mut(3) {
        let out = crate::curves::agx_tonemap([c[0], c[1], c[2]], look);
        c[0] = out[0];
        c[1] = out[1];
        c[2] = out[2];
    }
}

#[inline]
fn agx_4_tier(row: &mut [f32], params: Option<([f32; 3], [f32; 3], [f32; 3])>) {
    let look = params_to_look(params);
    let mut iter = row.chunks_exact_mut(32);
    for chunk in &mut iter {
        let mut ra = [0.0_f32; 8];
        let mut ga = [0.0_f32; 8];
        let mut ba = [0.0_f32; 8];
        for i in 0..8 {
            ra[i] = chunk[i * 4].max(0.0);
            ga[i] = chunk[i * 4 + 1].max(0.0);
            ba[i] = chunk[i * 4 + 2].max(0.0);
        }
        let (ro, go, bo) = incant!(
            agx_kernel_8(ra, ga, ba, params),
            [v3, neon, wasm128, scalar]
        );
        for i in 0..8 {
            chunk[i * 4] = ro[i];
            chunk[i * 4 + 1] = go[i];
            chunk[i * 4 + 2] = bo[i];
        }
    }
    for c in iter.into_remainder().chunks_exact_mut(4) {
        let out = crate::curves::agx_tonemap([c[0], c[1], c[2]], look);
        c[0] = out[0];
        c[1] = out[1];
        c[2] = out[2];
    }
}

// ============================================================================
// BT.2390 EETF — Hermite knee above KS, passthrough below. RGB and RGBA.
// ============================================================================

/// Loop-invariant BT.2390 terms, derived once per row from the curve params.
pub(crate) struct Bt2390Params {
    pub inv_source: f32,
    pub ks: f32,
    pub out_scale: f32,
}

/// BT.2390 EETF, vectorised, bit-identical to `curves::bt2390_tonemap`.
///
/// Same normalise+clamp, same Hermite basis with `p1 = 1` / `m1 = 0`, same
/// final scale. The branch becomes a select — when `e1 < ks` the knee arm is
/// discarded exactly as the branch discarded it (including the `ks == 1.0`
/// case, where it is non-finite).
///
/// The per-channel maths is repeated in both tiers rather than factored into a
/// helper: `Token`/`f32x8` only exist inside a `#[magetypes]` body.
macro_rules! bt2390_body {
    ($token:ident, $chunk:expr, $p:expr) => {{
        let zero = f32x8::zero_t($token);
        let one = f32x8::splat_t($token, 1.0);
        let two = f32x8::splat_t($token, 2.0);
        let three = f32x8::splat_t($token, 3.0);
        let neg_two = f32x8::splat_t($token, -2.0);
        let ks = f32x8::splat_t($token, $p.ks);
        let one_minus_ks = f32x8::splat_t($token, 1.0 - $p.ks);
        let inv_one_minus_ks = f32x8::splat_t($token, 1.0 / (1.0 - $p.ks));
        let inv_source = f32x8::splat_t($token, $p.inv_source);
        let out_scale = f32x8::splat_t($token, $p.out_scale);

        let raw = f32x8::load_t($token, $chunk) * inv_source;
        let e1 = f32x8::blend(raw.simd_gt(zero), raw, zero).min(one);
        let t = (e1 - ks) * inv_one_minus_ks;
        let t2 = t * t;
        let t3 = t2 * t;
        let a = two * t3 - three * t2 + one;
        let b = t3 - two * t2 + t;
        let c = neg_two * t3 + three * t2;
        let knee = a * ks + b * one_minus_ks + c;
        let in_knee = e1.simd_lt(ks);
        let e2 = f32x8::blend(in_knee, e1, knee);
        e2 * out_scale
    }};
}

#[archmage::magetypes(define(f32x8), v4(cfg(avx512)), v3, neon, wasm128, scalar)]
fn bt2390_3_tier(token: Token, row: &mut [f32], p: &Bt2390Params) {
    let src_peak = 1.0 / p.inv_source;
    let tgt_peak = p.out_scale;
    let (chunks, tail) = f32x8::partition_slice_mut_t(token, row);
    for chunk in chunks.iter_mut() {
        bt2390_body!(token, chunk, p).store(chunk);
    }
    for v in tail.iter_mut() {
        *v = crate::curves::bt2390_tonemap((*v * p.inv_source).clamp(0.0, 1.0), src_peak, tgt_peak)
            * src_peak;
    }
}

#[archmage::magetypes(define(f32x8), v4(cfg(avx512)), v3, neon, wasm128, scalar)]
fn bt2390_4_tier(token: Token, row: &mut [f32], p: &Bt2390Params) {
    let src_peak = 1.0 / p.inv_source;
    let tgt_peak = p.out_scale;
    let (chunks, tail) = f32x8::partition_slice_mut_t(token, row);
    for chunk in chunks.iter_mut() {
        let alphas = [chunk[3], chunk[7]];
        bt2390_body!(token, chunk, p).store(chunk);
        chunk[3] = alphas[0];
        chunk[7] = alphas[1];
    }
    for c in tail.chunks_exact_mut(4) {
        for v in c.iter_mut().take(3) {
            *v = crate::curves::bt2390_tonemap(
                (*v * p.inv_source).clamp(0.0, 1.0),
                src_peak,
                tgt_peak,
            ) * src_peak;
        }
    }
}
