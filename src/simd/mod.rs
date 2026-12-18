//! SIMD-accelerated tone mapping kernels.
//!
//! Each curve operates on `&mut [[f32; 3]]` RGB strips and processes partial
//! tails through the same arithmetic as full blocks, guaranteeing bit-exact
//! parity across single-pixel `map_rgb`, partial tails, full strips, RGBA
//! strips (`map_rgba_strip`), `map_row`, `map_into`, and `zenpixels-convert` DI.
//! Respects `#![forbid(unsafe_code)]`.

use archmage::{attune, attuned, incant};
use magetypes::simd::{backends::F32x8Backend, generic::f32x8};

mod agx;
pub(crate) use agx::{AGX_MAX_EV, agx_strip};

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
    let (blocks, tail) = strip.as_chunks_mut::<8>();
    if !blocks.is_empty() {
        aces_blocks(blocks);
    }
    for pixel in tail {
        *pixel = crate::curves::aces_ap1(*pixel);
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
// ACES AP1 — packed RGB to planar vectors and back.
// ============================================================================

fn aces_blocks(blocks: &mut [[[f32; 3]; 8]]) {
    attuned!(aces_tier(blocks), [v3, neon, wasm128, scalar]);
}

#[attune(_v3_t, _neon_t, _wasm128_t, _scalar_t, define(f32x8))]
fn aces_tier(token: Token, blocks: &mut [[[f32; 3]; 8]]) {
    for block in blocks {
        let (packed, _) = block.as_flattened_mut().as_chunks_mut::<8>();
        let [r, g, b] =
            f32x8::deinterleave_3ch(core::array::from_fn(|i| f32x8::load_t(token, &packed[i])));
        let r_fit = aces_fit(aces_dot([r, g, b], [0.59719, 0.35458, 0.04823]));
        let g_fit = aces_fit(aces_dot([r, g, b], [0.07600, 0.90834, 0.01566]));
        let b_fit = aces_fit(aces_dot([r, g, b], [0.02840, 0.13383, 0.83777]));
        let fit = [r_fit, g_fit, b_fit];
        let one = f32x8::splat_t(token, 1.0);
        let output = f32x8::interleave_3ch([
            aces_dot(fit, [1.60475, -0.53108, -0.07367]).min(one),
            aces_dot(fit, [-0.10208, 1.10813, -0.00605]).min(one),
            aces_dot(fit, [-0.00327, -0.07276, 1.07602]).min(one),
        ]);
        for (value, dest) in output.into_iter().zip(packed) {
            value.store(dest);
        }
    }
}

#[inline(always)]
fn aces_dot<T: F32x8Backend>([r, g, b]: [f32x8<T>; 3], [cr, cg, cb]: [f32; 3]) -> f32x8<T> {
    let splat = |coefficient| f32x8::splat_t(r.token(), coefficient);
    r * splat(cr) + g * splat(cg) + b * splat(cb)
}

#[inline(always)]
fn aces_fit<T: F32x8Backend>(v: f32x8<T>) -> f32x8<T> {
    let splat = |coefficient| f32x8::splat_t(v.token(), coefficient);
    // Propagate invalid matrix results to the final clamp, which maps them to 1.
    let limit = 1_152_921_504_606_846_976.0;
    let x = v.maximum(splat(-limit)).minimum(splat(limit));
    (x * (x + splat(0.0245786)) - splat(0.000090537))
        / (x * (x * splat(0.983729) + splat(0.432951)) + splat(0.238081))
}

#[cfg(test)]
#[test]
fn aces_packed_matches_direct_bits() {
    let mut seed = 1u32;
    let mut pixels = [[0.0; 3]; 1031];
    for channel in pixels.as_flattened_mut() {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        *channel = if seed & 1 == 0 {
            (seed >> 12) as f32 * (1.0 / 131072.0)
        } else {
            f32::from_bits(seed)
        };
    }
    pixels[..4].copy_from_slice(&[
        [f32::INFINITY, f32::NEG_INFINITY, 0.0],
        [0.18, f32::NAN, -0.0],
        [f32::from_bits(0x7f80_0001), 0.18, 1.0],
        [f32::MAX, -f32::MAX, 1.0],
    ]);
    let expected = pixels.map(crate::curves::aces_ap1);
    aces_ap1_strip(&mut pixels);
    for (i, (actual, expected)) in pixels.into_iter().zip(expected).enumerate() {
        assert_eq!(
            actual.map(f32::to_bits),
            expected.map(f32::to_bits),
            "pixel {i}"
        );
    }
}
