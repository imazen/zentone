//! End-to-end integration tests for `zenpixels_convert::ToneMapper` DI impls.
//!
//! Verifies that every zentone curve plugs into `zenpixels_convert::RowPlan`
//! across diverse bit depths (`u8`, `u16`, `f32`), channel layouts (`RGB`,
//! `RGBA`, `BGRA`), transfers (PQ, HLG), primaries (BT.2020, Display P3,
//! BT.709), baked vs pipeline-managed peaks, and cooperative cancellation.

#![cfg(feature = "zenpixels-convert")]

use std::sync::Arc;

use enough::StopReason;
use how_far::StopOnly;
use zenpixels::{DiffuseWhite, HlgMode, HlgRendering, Nits, PixelFormat, Primaries, Transfer};
use zenpixels_convert::{ConvertError, ConvertPolicy, RowPlan, ToneMapper};

fn sdr_policy() -> ConvertPolicy {
    ConvertPolicy::display_sdr(DiffuseWhite::BT2408, Nits::new_positive_or_panic(203.0))
}
use zentone::{
    AgxLook, Bt2408Tonemapper, Bt2446B, Bt2446C, CompiledFilmicSpline, EetfSpace,
    FilmicSplineConfig, ToneMapCurve,
};

fn nits_to_pq_u16(nits: f32) -> u16 {
    let pq = linear_srgb::default::linear_to_pq(nits / 10_000.0);
    (pq.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16
}

fn pq_u16_ramp_bytes(nits: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(nits.len() * 6);
    for &n in nits {
        let q = nits_to_pq_u16(n).to_ne_bytes();
        out.extend_from_slice(&q);
        out.extend_from_slice(&q);
        out.extend_from_slice(&q);
    }
    out
}

#[test]
fn row_plan_pq_rgb16_to_srgb_rgb8_all_curves() {
    let nits = [0.0_f32, 18.0, 50.0, 203.0, 500.0, 1000.0];
    let src_bytes = pq_u16_ramp_bytes(&nits);
    let src_fmt = PixelFormat::RGB16_BT2100_PQ;
    let dst_fmt = PixelFormat::RGB8_SRGB;
    let peak = Some(Nits::new_positive_or_panic(1000.0));

    let mappers: Vec<(&'static str, Arc<dyn ToneMapper>)> = vec![
        (
            "bt2408-baked",
            Arc::new(Bt2408Tonemapper::new(1000.0, 203.0)),
        ),
        (
            "bt2408-managed",
            Arc::new(Bt2408Tonemapper::pipeline_managed()),
        ),
        (
            "bt2408-maxrgb",
            Arc::new(Bt2408Tonemapper::pipeline_managed_with_space(
                EetfSpace::MaxRgb,
            )),
        ),
        (
            "bt2408-ictcp",
            Arc::new(Bt2408Tonemapper::pipeline_managed_with_space(
                EetfSpace::Ictcp,
            )),
        ),
        ("bt2446b-baked", Arc::new(Bt2446B::new(1000.0, 203.0))),
        ("bt2446b-managed", Arc::new(Bt2446B::pipeline_managed())),
        ("bt2446c-baked", Arc::new(Bt2446C::new(1000.0, 100.0))),
        ("bt2446c-managed", Arc::new(Bt2446C::pipeline_managed())),
        ("agx-default", Arc::new(ToneMapCurve::Agx(AgxLook::Default))),
        ("aces-ap1", Arc::new(ToneMapCurve::AcesAp1)),
        ("hable", Arc::new(ToneMapCurve::HableFilmic)),
        ("narkowicz", Arc::new(ToneMapCurve::Narkowicz)),
        (
            "filmic-spline",
            Arc::new(CompiledFilmicSpline::new(&FilmicSplineConfig::default())),
        ),
    ];

    for (label, mapper) in mappers {
        let policy = sdr_policy().with_tone_mapper(mapper);
        let plan = RowPlan::build(&src_fmt, &dst_fmt, &policy, peak)
            .unwrap_or_else(|e| panic!("{label}: RowPlan::build failed: {e}"));
        let mut dst = vec![0u8; nits.len() * 3];
        plan.convert_row(&src_bytes, &mut dst, nits.len() as u32)
            .unwrap();

        // Black stays black (filmic spline has a small configurable black lift).
        assert!(
            dst[0] <= 12 && dst[1] <= 12 && dst[2] <= 12,
            "{label}: black not dark: {:?}",
            &dst[..3]
        );
        // 1000-nit peak is bright (well-exposed, not 10x underexposed).
        let peak_px = &dst[(nits.len() - 1) * 3..];
        assert!(
            peak_px[0] >= 180,
            "{label}: 1000-nit peak underexposed: {peak_px:?}"
        );
        // Monotonic neutral ramp across the 6 luminance levels.
        let mut prev = 0u8;
        for (i, px) in dst.as_chunks::<3>().0.iter().enumerate() {
            assert!(
                px[0].saturating_add(1) >= prev,
                "{label}: non-monotonic at step {i}: {} < {prev}",
                px[0]
            );
            prev = px[0];
        }
    }
}

#[test]
fn row_plan_bt2408_1000_to_203_matches_physical_nits() {
    let nits = [203.0_f32, 1000.0];
    let src_bytes = pq_u16_ramp_bytes(&nits);
    let policy = sdr_policy().with_tone_mapper(Arc::new(Bt2408Tonemapper::new(1000.0, 203.0)));
    let plan = RowPlan::build(
        PixelFormat::RGB16_BT2100_PQ,
        PixelFormat::RGB8_SRGB,
        &policy,
        None, // baked peaks: no external peak required
    )
    .unwrap();
    let mut dst = vec![0u8; nits.len() * 3];
    plan.convert_row(&src_bytes, &mut dst, nits.len() as u32)
        .unwrap();

    // 203 nits SDR reference white maps near sRGB ~229; 1000 nits maps to 255.
    assert!(
        (220..=238).contains(&dst[0]),
        "203 nits expected ~229, got {}",
        dst[0]
    );
    assert!(dst[3] >= 253, "1000 nits expected ~255, got {}", dst[3]);
}

#[test]
fn row_plan_hlg_rgbaf32_to_bgra8_preserves_alpha_and_swizzles() {
    let hlg_fmt = PixelFormat::RGBAF32_LINEAR
        .with_primaries(Primaries::Bt2020)
        .unwrap()
        .with_transfer(Transfer::Hlg(HlgMode::Display(
            HlgRendering::REFERENCE_1000_NIT,
        )))
        .unwrap();
    let dst_fmt = PixelFormat::BGRA8_SRGB;

    let pixels: [[f32; 4]; 3] = [
        [0.75, 0.75, 0.75, 0.50], // HLG 75% neutral white, 50% alpha
        [0.90, 0.20, 0.10, 0.25], // saturated warm red, 25% alpha
        [0.10, 0.20, 0.90, 1.00], // saturated blue, 100% alpha
    ];
    let mut src_bytes = Vec::with_capacity(pixels.len() * 16);
    for px in pixels {
        for c in px {
            src_bytes.extend_from_slice(&c.to_ne_bytes());
        }
    }

    let policy = sdr_policy().with_tone_mapper(Arc::new(ToneMapCurve::Agx(AgxLook::Default)));
    let plan = RowPlan::build(hlg_fmt, dst_fmt, &policy, None).unwrap();
    let mut dst = vec![0u8; pixels.len() * 4];
    plan.convert_row(&src_bytes, &mut dst, pixels.len() as u32)
        .unwrap();

    // BGRA layout: index 0 = B, 1 = G, 2 = R, 3 = A.
    // Pixel 0: neutral gray, alpha ~128.
    assert!((dst[0] as i16 - dst[2] as i16).abs() <= 2);
    assert!((dst[3] as i16 - 128).abs() <= 1, "alpha0={}", dst[3]);
    // Pixel 1: warm red -> R (idx 2) > B (idx 0), alpha ~64.
    assert!(dst[6] > dst[4], "BGRA swizzle red: {:?}", &dst[4..8]);
    assert!((dst[7] as i16 - 64).abs() <= 1, "alpha1={}", dst[7]);
    // Pixel 2: blue -> B (idx 0) > R (idx 2), alpha 255.
    assert!(dst[8] > dst[10], "BGRA swizzle blue: {:?}", &dst[8..12]);
    assert_eq!(dst[11], 255);
}

#[test]
fn row_plan_pq_to_rgb16_srgb_output() {
    let nits = [0.0_f32, 203.0, 1000.0];
    let src_bytes = pq_u16_ramp_bytes(&nits);
    let policy = sdr_policy().with_tone_mapper(Arc::new(Bt2446B::pipeline_managed()));
    let plan = RowPlan::build(
        PixelFormat::RGB16_BT2100_PQ,
        PixelFormat::RGB16_SRGB,
        &policy,
        Some(Nits::new_positive_or_panic(1000.0)),
    )
    .unwrap();
    let mut dst_bytes = vec![0u8; nits.len() * 6];
    plan.convert_row(&src_bytes, &mut dst_bytes, nits.len() as u32)
        .unwrap();
    let vals: Vec<u16> = dst_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_ne_bytes(c))
        .collect();
    assert_eq!(vals[0], 0);
    assert!(vals[3] > 30_000, "203 nits u16 sRGB: {}", vals[3]);
    assert!(vals[6] >= 65_000, "1000 nits u16 sRGB: {}", vals[6]);
}

#[test]
fn prepare_honors_how_far_cancellation() {
    struct CancelledStop;
    impl enough::Stop for CancelledStop {
        fn check(&self) -> Result<(), StopReason> {
            Err(StopReason::Cancelled)
        }
    }

    let stop = CancelledStop;
    let pulse = StopOnly::borrowed(&stop);
    let policy = sdr_policy().with_tone_mapper(Arc::new(Bt2408Tonemapper::pipeline_managed()));
    let err = RowPlan::build_with_pulse(
        PixelFormat::RGB16_BT2100_PQ,
        PixelFormat::RGB8_SRGB,
        &policy,
        Some(Nits::new_positive_or_panic(1000.0)),
        Some(&pulse),
    )
    .unwrap_err();
    assert!(
        matches!(err.error(), ConvertError::Cancelled(StopReason::Cancelled)),
        "expected Cancelled, got {err}"
    );
}
