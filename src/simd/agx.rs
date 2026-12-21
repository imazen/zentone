//! AgX strip kernels, shared across SIMD widths and the scalar fallback.

#[cfg(all(feature = "avx512", target_arch = "x86_64"))]
use archmage::{SimdToken, X64V4Token};
use archmage::{attune, attuned};
use core::ops::{Add, Mul, Sub};
use magemath::SimdMath;
use magemath::logf::LogfOptions;
use magemath::powf::{PowfDomain, PowfOptions};
use magetypes::simd::{backends::F32x8Backend, generic::f32x8};
#[cfg(all(feature = "avx512", target_arch = "x86_64"))]
use magetypes::simd::{backends::F32x16Backend, generic::f32x16};

use crate::AgxLook;

const MIN_EV: f32 = -12.47393;
pub(crate) const AGX_MAX_EV: f32 = 4.026069;
const RECIP_EV: f32 = 1.0 / (AGX_MAX_EV - MIN_EV);

const LOG2: u128 = LogfOptions::new().caller().assume_in_bounds().bits();
const UNIT_POWER: PowfOptions = PowfOptions::new()
    .caller()
    .domain(PowfDomain::Unit)
    .assume_in_bounds();
const PUNCHY_POWER: u128 = PowfOptions::new()
    .caller()
    // The fitted contrast polynomial can round slightly above 1.0.
    .domain(PowfDomain::NonNegative)
    .base_range(f32::MIN_POSITIVE, 2.0)
    .assume_in_bounds()
    .const_exponent(1.35 - 1.0)
    .bits();
const GOLDEN_POWER: u128 = UNIT_POWER.const_exponent(0.8).bits();
const DISPLAY_POWER: u128 = UNIT_POWER.const_exponent(0.2).bits();

#[inline]
pub(crate) fn agx_strip(strip: &mut [[f32; 3]], look: AgxLook) {
    #[cfg(all(feature = "avx512", target_arch = "x86_64"))]
    if strip.len() >= 16
        && let Some(token) = X64V4Token::summon()
    {
        agx_wide_strip_v4_t(token, strip, look);
        return;
    }
    agx_narrow_strip(strip, look);
}

fn agx_narrow_strip(strip: &mut [[f32; 3]], look: AgxLook) {
    let (blocks, tail) = strip.as_chunks_mut::<8>();
    if !blocks.is_empty() {
        agx_narrow_blocks(blocks, look);
    }
    if !tail.is_empty() {
        agx_tail(tail, look);
    }
}

// Keep the padding and its copy out of the full-block kernels.
#[inline(never)]
fn agx_tail(tail: &mut [[f32; 3]], look: AgxLook) {
    let mut block = [[0.0; 3]; 8];
    block[..tail.len()].copy_from_slice(tail);
    agx_narrow_blocks(core::slice::from_mut(&mut block), look);
    tail.copy_from_slice(&block[..tail.len()]);
}

fn agx_narrow_blocks(blocks: &mut [[[f32; 3]; 8]], look: AgxLook) {
    attuned!(agx_blocks_8(blocks, look), [v3, neon, wasm128, scalar]);
}

#[attune(_v3_t, _neon_t, _wasm128_t, _scalar_t, define(f32x8))]
fn agx_blocks_8(token: Token, blocks: &mut [[[f32; 3]; 8]], look: AgxLook) {
    for block in blocks {
        let (packed, _) = block.as_flattened_mut().as_chunks_mut::<8>();
        let rgb =
            f32x8::deinterleave_3ch(core::array::from_fn(|i| f32x8::load_t(token, &packed[i])));
        let output = f32x8::interleave_3ch(agx_block(rgb, look));
        for (value, dest) in output.into_iter().zip(packed) {
            value.store(dest);
        }
    }
}

#[attune(_v4_t(cfg(avx512)), define(f32x16))]
fn agx_wide_strip(token: Token, strip: &mut [[f32; 3]], look: AgxLook) {
    let (blocks, tail) = strip.as_chunks_mut::<16>();
    for block in blocks {
        let (packed, _) = block.as_flattened_mut().as_chunks_mut::<16>();
        let rgb =
            f32x16::deinterleave_3ch(core::array::from_fn(|i| f32x16::load_t(token, &packed[i])));
        let output = f32x16::interleave_3ch(agx_block(rgb, look));
        for (value, dest) in output.into_iter().zip(packed) {
            value.store(dest);
        }
    }
    if !tail.is_empty() {
        agx_narrow_strip(tail, look);
    }
}

// Magemath shares the transcendental operations across widths. This trait adds
// the ordinary vector operations needed by the AgX matrices and polynomial.
trait AgxVector: SimdMath + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> {
    fn splat(self, value: f32) -> Self;
    fn positive_or_zero(self) -> Self;
    fn max(self, bound: Self) -> Self;
    fn min(self, bound: Self) -> Self;
    fn mul_add(self, factor: Self, addend: Self) -> Self;
    #[cfg(feature = "custom-agx")]
    fn look_power(self, exponent: f32) -> Self;
}

impl<T: F32x8Backend> AgxVector for f32x8<T>
where
    f32x8<T>: SimdMath,
{
    #[inline(always)]
    fn splat(self, value: f32) -> Self {
        Self::splat_t(self.token(), value)
    }
    #[inline(always)]
    fn positive_or_zero(self) -> Self {
        let zero = Self::zero_t(self.token());
        Self::blend(self.simd_gt(zero), self, zero)
    }
    #[inline(always)]
    fn max(self, bound: Self) -> Self {
        self.max_fast(bound)
    }
    #[inline(always)]
    fn min(self, bound: Self) -> Self {
        self.min_fast(bound)
    }
    #[inline(always)]
    fn mul_add(self, factor: Self, addend: Self) -> Self {
        self.mul_add_fused(factor, addend)
    }
    #[cfg(feature = "custom-agx")]
    fn look_power(self, exponent: f32) -> Self {
        Self::from_array_t(
            self.token(),
            self.to_array().map(|base| look_power(base, exponent)),
        )
    }
}

#[cfg(all(feature = "avx512", target_arch = "x86_64"))]
impl<T: F32x16Backend> AgxVector for f32x16<T>
where
    f32x16<T>: SimdMath,
{
    #[inline(always)]
    fn splat(self, value: f32) -> Self {
        Self::splat_t(self.token(), value)
    }
    #[inline(always)]
    fn positive_or_zero(self) -> Self {
        let zero = Self::zero_t(self.token());
        Self::blend(self.simd_gt(zero), self, zero)
    }
    #[inline(always)]
    fn max(self, bound: Self) -> Self {
        self.max_fast(bound)
    }
    #[inline(always)]
    fn min(self, bound: Self) -> Self {
        self.min_fast(bound)
    }
    #[inline(always)]
    fn mul_add(self, factor: Self, addend: Self) -> Self {
        self.mul_add_fused(factor, addend)
    }
    #[cfg(feature = "custom-agx")]
    fn look_power(self, exponent: f32) -> Self {
        Self::from_array_t(
            self.token(),
            self.to_array().map(|base| look_power(base, exponent)),
        )
    }
}

#[inline(always)]
fn dot<V: AgxVector>([r, g, b]: [V; 3], [cr, cg, cb]: [f32; 3]) -> V {
    b.mul_add(b.splat(cb), g.mul_add(g.splat(cg), r * r.splat(cr)))
}

#[inline(always)]
fn contrast<V: AgxVector>(x: V) -> V {
    // Bound the positive-normal log input beyond both EV cutoffs.
    let log = x
        .max(x.splat(1.0 / 8192.0))
        .min(x.splat(32.0))
        .log2::<LOG2>();
    let u = log
        .mul_add(x.splat(RECIP_EV), x.splat(-MIN_EV * RECIP_EV - 0.5))
        .max(x.splat(-0.5))
        .min(x.splat(0.5));

    // Recenter at 0.5 and group in powers of u². The two halves can run in
    // parallel and only the final FMA depends on both.
    let u2 = u * u;
    let u4 = u2 * u2;
    let w0 = u.mul_add(x.splat(1.796_245_8), x.splat(0.294_219_17));
    let w1 = u.mul_add(x.splat(-5.508_311_7), x.splat(2.460_932_5));
    let w2 = u.mul_add(x.splat(13.853_117), x.splat(-10.508_557));
    let w3 = u.mul_add(x.splat(-18.239_342), x.splat(15.829_216));
    u4.mul_add(w3.mul_add(u2, w2), w1.mul_add(u2, w0))
        .max(x.splat(0.0))
}

#[inline(always)]
fn agx_block<V: AgxVector>([r, g, b]: [V; 3], look: AgxLook) -> [V; 3] {
    let rgb = [
        r.positive_or_zero(),
        g.positive_or_zero(),
        b.positive_or_zero(),
    ];
    #[cfg(feature = "custom-agx")]
    let rgb = if let AgxLook::Custom(custom) = look
        && custom.exposure_ev != 0.0
    {
        let scale = crate::math::exp2f(custom.exposure_ev);
        [
            rgb[0] * rgb[0].splat(scale),
            rgb[1] * rgb[1].splat(scale),
            rgb[2] * rgb[2].splat(scale),
        ]
    } else {
        rgb
    };
    // Blender AgX inset matrix in OCIO row order.
    let r = contrast(dot(
        rgb,
        [0.856627153315983, 0.0951212405381588, 0.0482516061458583],
    ));
    let g = contrast(dot(
        rgb,
        [0.137318972929847, 0.761241990602591, 0.101439036467562],
    ));
    let b = contrast(dot(
        rgb,
        [0.11189821299995, 0.0767994186031903, 0.811302368396859],
    ));

    let rgb = match look {
        AgxLook::Default => [r, g, b],
        AgxLook::Punchy => saturate(
            [
                r * r.powf_const::<PUNCHY_POWER>(),
                g * g.powf_const::<PUNCHY_POWER>(),
                b * b.powf_const::<PUNCHY_POWER>(),
            ],
            1.4,
        ),
        AgxLook::Golden => saturate(
            [
                r.min(r.splat(1.0)).powf_const::<GOLDEN_POWER>(),
                (g * g.splat(0.9)).powf_const::<GOLDEN_POWER>(),
                (b * b.splat(0.5)).powf_const::<GOLDEN_POWER>(),
            ],
            1.3,
        ),
        #[cfg(feature = "custom-agx")]
        AgxLook::Custom(look) => custom_look([r, g, b], look),
    };

    // Blender AgX outset matrix in OCIO row order.
    [
        display_linear(dot(
            rgb,
            [1.19744107688770, -0.144261512698001, -0.0531795641897042],
        )),
        display_linear(dot(
            rgb,
            [-0.196474626321346, 1.35409513146973, -0.157620505148385],
        )),
        display_linear(dot(
            rgb,
            [-0.146557417106601, -0.108284058788469, 1.25484147589507],
        )),
    ]
}

#[cfg(feature = "custom-agx")]
const LOOK_LIMIT: f32 = f32::MAX / 16.0;

#[cfg(feature = "custom-agx")]
#[inline(never)]
fn look_power(base: f32, exponent: f32) -> f32 {
    if exponent == 1.0 {
        return base;
    }
    crate::math::powf(base, exponent).min(LOOK_LIMIT)
}

#[cfg(feature = "custom-agx")]
fn custom_look<V: AgxVector>(rgb: [V; 3], look: crate::AgxCustomLook) -> [V; 3] {
    let adjusted = core::array::from_fn(|i| {
        let v = rgb[i];
        v.mul_add(v.splat(look.slope[i]), v.splat(look.offset[i]))
            .positive_or_zero()
            .min(v.splat(LOOK_LIMIT))
            .look_power(look.power[i])
    });
    let luma = dot(adjusted, [0.2126, 0.7152, 0.0722]);
    core::array::from_fn(|i| {
        let v = adjusted[i];
        let saturation = look.saturation[i];
        if saturation == 1.0 {
            v
        } else {
            // Keep extreme user settings within the finite range of the outset matrix.
            (v - luma)
                .mul_add(v.splat(saturation), luma)
                .max(v.splat(-LOOK_LIMIT))
                .min(v.splat(LOOK_LIMIT))
        }
    })
}

#[inline(always)]
fn display_linear<V: AgxVector>(v: V) -> V {
    // Splitting the square off the 2.2 EOTF attenuates the approximation
    // error of the fractional power near black.
    let v = v.max(v.splat(0.0)).min(v.splat(1.0));
    v * v * v.powf_const::<DISPLAY_POWER>()
}

#[inline(always)]
fn saturate<V: AgxVector>([r, g, b]: [V; 3], saturation: f32) -> [V; 3] {
    let luma = dot([r, g, b], [0.2126, 0.7152, 0.0722]);
    let saturation = r.splat(saturation);
    [
        (r - luma).mul_add(saturation, luma),
        (g - luma).mul_add(saturation, luma),
        (b - luma).mul_add(saturation, luma),
    ]
}

#[cfg(test)]
#[test]
fn agx_tiers_match_scalar_bits() {
    let looks = [AgxLook::Default, AgxLook::Punchy, AgxLook::Golden];
    #[cfg(feature = "custom-agx")]
    let looks = looks.into_iter().chain([
        AgxLook::Custom(
            crate::AgxCustomLook::new(
                [1.1, 0.9, 0.8],
                [0.1, -0.05, 0.0],
                [0.9, 1.3, 2.0],
                [0.8, 1.1, 1.2],
            )
            .unwrap(),
        ),
        AgxLook::Custom(
            crate::AgxCustomLook::new(
                [1.05, 0.95, 0.9],
                [0.02, 0.0, -0.02],
                [1.1, 1.0, 0.95],
                [1.2, 1.1, 1.0],
            )
            .unwrap()
            .with_exposure_ev(1.5)
            .unwrap(),
        ),
    ]);
    for look in looks {
        for len in (0..32).chain(4096..4112) {
            let mut seed = 1u32;
            let mut source = alloc::vec![[0.0f32; 3]; len];
            for sample in source.as_flattened_mut() {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *sample = if seed & 1 != 0 {
                    f32::from_bits(seed)
                } else {
                    (seed >> 8) as f32 * (1.0 / 262144.0)
                };
            }
            let special = [
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::from_bits(0x7f80_0001), // Signalling NaN
                f32::NAN,
                f32::from_bits(1), // Smallest subnormal
                f32::MAX,
            ];
            for (i, pixel) in source.iter_mut().take(special.len()).enumerate() {
                *pixel = [special[i], 0.18, special[special.len() - 1 - i]];
            }

            let mut expected = source.clone();
            let (blocks, tail) = expected.as_chunks_mut::<8>();
            agx_blocks_8_scalar_t(archmage::ScalarToken, blocks, look);
            let mut padded = [[0.0; 3]; 8];
            padded[..tail.len()].copy_from_slice(tail);
            agx_blocks_8_scalar_t(
                archmage::ScalarToken,
                core::slice::from_mut(&mut padded),
                look,
            );
            tail.copy_from_slice(&padded[..tail.len()]);
            let check = |actual: &[[f32; 3]]| {
                for (i, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
                    assert_eq!(
                        actual.map(f32::to_bits),
                        expected.map(f32::to_bits),
                        "{look:?}, len={len}, pixel={i}"
                    );
                }
            };
            let mut narrow = source.clone();
            agx_narrow_strip(&mut narrow, look);
            check(&narrow);
            #[cfg(all(feature = "avx512", target_arch = "x86_64"))]
            if let Some(token) = X64V4Token::summon() {
                agx_wide_strip_v4_t(token, &mut source, look);
                check(&source);
            }
        }
    }
}
