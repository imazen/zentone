//! SIMD-accelerated tone mapping kernels.
//!
//! Each curve operates on `&mut [[f32; 3]]` RGB strips and processes partial
//! tails through the same arithmetic as full blocks, guaranteeing bit-exact
//! parity across single-pixel `map_rgb`, partial tails, full strips, RGBA
//! strips (`map_rgba_strip`), `map_row`, `map_into`, and `zenpixels-convert` DI.
//! Respects `#![forbid(unsafe_code)]`.

use archmage::incant;

mod agx;
pub(crate) use agx::agx_strip;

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
