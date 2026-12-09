//! SIMD-accelerated tone mapping kernels.
//!
//! Each curve operates on `&mut [[f32; 3]]` RGB strips and processes partial
//! `< 8` tails through the exact same `f32x8` SIMD body, guaranteeing bit-exact
//! parity across single-pixel `map_rgb`, partial tails, full strips, RGBA
//! strips (`map_rgba_strip`), `map_row`, `map_into`, and `zenpixels-convert` DI.
//! Respects `#![forbid(unsafe_code)]`.

use archmage::incant;

pub(crate) mod curves;

// ============================================================================
// Strip dispatch — RGB `&mut [[f32; 3]]` only; RGBA delegates via `ToneMap`.
// ============================================================================

#[inline]
pub(crate) fn narkowicz_strip(strip: &mut [[f32; 3]]) {
    incant!(
        narkowicz_tier(strip.as_flattened_mut()),
        [v4, v3, neon, wasm128, scalar]
    );
}

#[inline]
pub(crate) fn hable_strip(strip: &mut [[f32; 3]]) {
    incant!(
        hable_tier(strip.as_flattened_mut()),
        [v4, v3, neon, wasm128, scalar]
    );
}

#[inline]
pub(crate) fn aces_ap1_strip(strip: &mut [[f32; 3]]) {
    incant!(aces_tier(strip), [v4, v3, neon, wasm128, scalar]);
}

#[inline]
pub(crate) fn agx_strip(strip: &mut [[f32; 3]], look: crate::AgxLook) {
    let params: Option<([f32; 3], [f32; 3], [f32; 3])> = match look {
        crate::AgxLook::Default => None,
        crate::AgxLook::Punchy => Some(([1.0, 1.0, 1.0], [1.35, 1.35, 1.35], [1.4, 1.4, 1.4])),
        crate::AgxLook::Golden => Some(([1.0, 0.9, 0.5], [0.8, 0.8, 0.8], [1.3, 1.3, 1.3])),
    };
    // AgX kernel uses f32x8::log2_midp / pow_midp which require F32x8Convert.
    // V4 (AVX-512) doesn't implement F32x8Convert for f32x8, so AgX runs on V3
    // (AVX2) on x86_64. Every chunk (including partial `< 8` tails) goes through
    // the exact same `agx_kernel_8` body for 0-bit-diff parity.
    for chunk in strip.chunks_mut(8) {
        let mut ra = [0.0_f32; 8];
        let mut ga = [0.0_f32; 8];
        let mut ba = [0.0_f32; 8];
        for (i, px) in chunk.iter().enumerate() {
            ra[i] = px[0].max(0.0);
            ga[i] = px[1].max(0.0);
            ba[i] = px[2].max(0.0);
        }
        let (ro, go, bo) = incant!(
            agx_kernel_8(ra, ga, ba, params),
            [v3, neon, wasm128, scalar]
        );
        for (i, px) in chunk.iter_mut().enumerate() {
            px[0] = ro[i];
            px[1] = go[i];
            px[2] = bo[i];
        }
    }
}

// ============================================================================
// Narkowicz — `x * (a*x + b) / (x * (c*x + d) + e)`
// ============================================================================

// Pre-clamp x to [0, X_MAX] before the rational so `x*x` cannot overflow to
// Inf/Inf = NaN for huge inputs. Using `simd_gt(zero)` + `blend` makes NaN
// inputs map deterministically to `0.0` on ARM NEON as well as x86/WASM/scalar.
const NARKOWICZ_X_MAX: f32 = 65536.0;

#[archmage::magetypes(define(f32x8), v4(cfg(avx512)), v3, neon, wasm128, scalar)]
fn narkowicz_tier(token: Token, data: &mut [f32]) {
    let a = f32x8::splat_t(token, 2.51);
    let b = f32x8::splat_t(token, 0.03);
    let c = f32x8::splat_t(token, 2.43);
    let d = f32x8::splat_t(token, 0.59);
    let e = f32x8::splat_t(token, 0.14);
    let zero = f32x8::zero_t(token);
    let one = f32x8::splat_t(token, 1.0);
    let xmax = f32x8::splat_t(token, NARKOWICZ_X_MAX);

    let (chunks, tail) = f32x8::partition_slice_mut_t(token, data);
    for chunk in chunks.iter_mut() {
        let v_raw = f32x8::load_t(token, chunk);
        let pos = v_raw.simd_gt(zero);
        let x = f32x8::blend(pos, v_raw, zero).min(xmax);
        let r = (x * (a * x + b) / (x * (c * x + d) + e)).max(zero).min(one);
        f32x8::blend(pos, r, zero).store(chunk);
    }
    if !tail.is_empty() {
        let mut buf = [0.0_f32; 8];
        buf[..tail.len()].copy_from_slice(tail);
        let v_raw = f32x8::load_t(token, &buf);
        let pos = v_raw.simd_gt(zero);
        let x = f32x8::blend(pos, v_raw, zero).min(xmax);
        let r = (x * (a * x + b) / (x * (c * x + d) + e)).max(zero).min(one);
        let out = f32x8::blend(pos, r, zero).to_array();
        tail.copy_from_slice(&out[..tail.len()]);
    }
}

// ============================================================================
// Hable filmic — rational polynomial with white-point scale
// ============================================================================

const HABLE_X_MAX: f32 = 65536.0;

#[archmage::magetypes(define(f32x8), v4(cfg(avx512)), v3, neon, wasm128, scalar)]
fn hable_tier(token: Token, data: &mut [f32]) {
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

    let (chunks, tail) = f32x8::partition_slice_mut_t(token, data);
    for chunk in chunks.iter_mut() {
        let v_raw = f32x8::load_t(token, chunk);
        let pos = v_raw.simd_gt(zero);
        let v = f32x8::blend(pos, v_raw, zero).min(xmax);
        let x = v * exp;
        let r = ((x * (a * x + cb) + de) / (x * (a * x + bv) + df) - ef) * ws;
        f32x8::blend(pos, r.min(one), zero).store(chunk);
    }
    if !tail.is_empty() {
        let mut buf = [0.0_f32; 8];
        buf[..tail.len()].copy_from_slice(tail);
        let v_raw = f32x8::load_t(token, &buf);
        let pos = v_raw.simd_gt(zero);
        let v = f32x8::blend(pos, v_raw, zero).min(xmax);
        let x = v * exp;
        let r = ((x * (a * x + cb) + de) / (x * (a * x + bv) + df) - ef) * ws;
        let out = f32x8::blend(pos, r.min(one), zero).to_array();
        tail.copy_from_slice(&out[..tail.len()]);
    }
}

// ============================================================================
// ACES AP1 — cross-channel matrix, processed per-pixel inside tier context.
// ============================================================================

#[archmage::magetypes(define(f32x8), v4(cfg(avx512)), v3, neon, wasm128, scalar)]
fn aces_tier(_token: Token, strip: &mut [[f32; 3]]) {
    for px in strip.iter_mut() {
        *px = crate::curves::aces_ap1(*px);
    }
}

// ============================================================================
// AgX — 8-pixel SOA kernel with vectorized log2 + polynomial + optional look.
// ============================================================================

/// Process 8 SOA RGB pixels through the full AgX pipeline:
/// inset → log2 → contrast → look → outset → clamp → 2.2 display EOTF.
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
