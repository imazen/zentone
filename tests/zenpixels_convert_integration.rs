//! End-to-end integration tests for `zenpixels_convert::ToneMapper` DI impls.
//!
//! Verifies that every zentone curve plugs into `zenpixels_convert::RowPlan`
//! across diverse bit depths (`u8`, `u16`, `f32`), channel layouts (`RGB`,
//! `RGBA`, `BGRA`), CICP color spaces (`BT.709`, `Display P3`, `BT.2020`,
//! `AdobeRGB` × `PQ`, `HLG`, `sRGB`), custom [`DiffuseWhite`] anchors, baked
//! vs pipeline-managed peaks, and cooperative cancellation.

use std::sync::Arc;

use enough::StopReason;
use how_far::StopOnly;
use zenpixels::{
    AlphaMode, Cicp, DiffuseWhite, HlgMode, HlgRendering, Nits, PeakSource, PixelBuf, PixelFormat,
    Primaries, SampleLayout, Transfer,
};
use zenpixels_convert::{ConvertError, ConvertPolicy, PixelPlan, RowPlan, ToneMapper};
use zentone::{
    AgxLook, Bt2390, Bt2408, Bt2446B, Bt2446C, DEFAULT_MOBIUS_KNEE, EetfSpace, FilmicSpline,
    FilmicSplineConfig, Mobius, ToneMapCurve,
};

fn nits(v: f32) -> Nits {
    Nits::new_positive_or_panic(v)
}

fn sdr_policy() -> ConvertPolicy {
    ConvertPolicy::display_sdr(DiffuseWhite::BT2408, nits(203.0))
}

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

fn pq_u16_rgb_bytes(pixels_nits: &[[f32; 3]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(pixels_nits.len() * 6);
    for &[r, g, b] in pixels_nits {
        out.extend_from_slice(&nits_to_pq_u16(r).to_ne_bytes());
        out.extend_from_slice(&nits_to_pq_u16(g).to_ne_bytes());
        out.extend_from_slice(&nits_to_pq_u16(b).to_ne_bytes());
    }
    out
}

#[test]
fn row_plan_pq_rgb16_to_srgb_rgb8_all_curves() {
    let ramp = [0.0_f32, 18.0, 50.0, 203.0, 500.0, 1000.0];
    let src_bytes = pq_u16_ramp_bytes(&ramp);
    let src_fmt = PixelFormat::RGB16_BT2100_PQ;
    let dst_fmt = PixelFormat::RGB8_SRGB;
    let peak = Some(nits(1000.0));

    let mappers: Vec<(&'static str, Arc<dyn ToneMapper>)> = vec![
        (
            "bt2408-baked",
            Arc::new(Bt2408::new(nits(1000.0), nits(203.0))),
        ),
        ("bt2408-managed", Arc::new(Bt2408::pipeline_managed())),
        (
            "bt2408-maxrgb",
            Arc::new(Bt2408::pipeline_managed().with_space(EetfSpace::MaxRgb)),
        ),
        (
            "bt2408-ictcp",
            Arc::new(Bt2408::pipeline_managed().with_space(EetfSpace::Ictcp)),
        ),
        (
            "bt2390-rgb",
            Arc::new(Bt2390::pipeline_managed().with_space(EetfSpace::Rgb)),
        ),
        (
            "bt2446b-baked",
            Arc::new(Bt2446B::new(nits(1000.0), nits(203.0))),
        ),
        ("bt2446b-managed", Arc::new(Bt2446B::pipeline_managed())),
        (
            "bt2446c-baked",
            Arc::new(Bt2446C::new(nits(1000.0), nits(100.0))),
        ),
        ("bt2446c-managed", Arc::new(Bt2446C::pipeline_managed())),
        (
            "mobius-baked",
            Arc::new(Mobius::from_peaks(
                nits(1000.0),
                nits(203.0),
                DEFAULT_MOBIUS_KNEE,
            )),
        ),
        (
            "mobius-managed",
            Arc::new(Mobius::pipeline_managed(DEFAULT_MOBIUS_KNEE)),
        ),
        ("agx-default", Arc::new(ToneMapCurve::Agx(AgxLook::Default))),
        ("aces-ap1", Arc::new(ToneMapCurve::AcesAp1)),
        ("hable", Arc::new(ToneMapCurve::HableFilmic)),
        ("narkowicz", Arc::new(ToneMapCurve::Narkowicz)),
        (
            "filmic-spline-baked",
            Arc::new(FilmicSpline::new(&FilmicSplineConfig::default())),
        ),
        (
            "filmic-spline-managed",
            Arc::new(FilmicSpline::pipeline_managed()),
        ),
    ];

    for (label, mapper) in mappers {
        let policy = sdr_policy().with_tone_mapper(mapper);
        let plan = RowPlan::build(&src_fmt, &dst_fmt, &policy, peak)
            .unwrap_or_else(|e| panic!("{label}: RowPlan::build failed: {e}"));
        let mut dst = vec![0u8; ramp.len() * 3];
        plan.convert_row(&src_bytes, &mut dst, ramp.len() as u32)
            .unwrap();

        // Black stays black (filmic spline has a small configurable black lift).
        assert!(
            dst[0] <= 12 && dst[1] <= 12 && dst[2] <= 12,
            "{label}: black not dark: {:?}",
            &dst[..3]
        );
        // 1000-nit peak is bright (well-exposed, not 10x underexposed).
        let peak_px = &dst[(ramp.len() - 1) * 3..];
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
    let ramp = [203.0_f32, 1000.0];
    let src_bytes = pq_u16_ramp_bytes(&ramp);
    let policy = sdr_policy().with_tone_mapper(Arc::new(Bt2408::new(nits(1000.0), nits(203.0))));
    let plan = RowPlan::build(
        PixelFormat::RGB16_BT2100_PQ,
        PixelFormat::RGB8_SRGB,
        &policy,
        None, // baked peaks: no external peak required
    )
    .unwrap();
    let mut dst = vec![0u8; ramp.len() * 3];
    plan.convert_row(&src_bytes, &mut dst, ramp.len() as u32)
        .unwrap();

    // 203 nits SDR reference white maps near sRGB ~229; 1000 nits maps to 255.
    assert!(
        (220..=238).contains(&dst[0]),
        "203 nits expected ~229, got {}",
        dst[0]
    );
    assert!(dst[3] >= 253, "1000 nits expected ~255, got {}", dst[3]);
}

/// Regression test for Sol P0-1: Möbius expects target-peak-normalized input
/// (`1.0 = target_peak_nits`), NOT `203`-nit scene-referred input.
/// For 1000 → 100 nits with knee=0.30:
/// - 30 nits (0.30 × 100, right at knee) → linear 0.30 → sRGB8 149
/// - 100 nits (1.00 × 100) → linear ~0.666 → sRGB8 213
/// - 1000 nits (10.0 × 100) → linear 1.000 → sRGB8 255
#[test]
fn row_plan_mobius_1000_to_100_exact_pins() {
    let ramp = [30.0_f32, 100.0, 1000.0];
    let src_bytes = pq_u16_ramp_bytes(&ramp);
    let policy_100 = ConvertPolicy::display_sdr(DiffuseWhite::new_or_panic(100.0), nits(100.0));

    let mappers: [(&str, Arc<dyn ToneMapper>, Option<Nits>); 2] = [
        (
            "mobius-managed",
            Arc::new(Mobius::pipeline_managed(DEFAULT_MOBIUS_KNEE)),
            Some(nits(1000.0)),
        ),
        (
            "mobius-baked",
            Arc::new(Mobius::from_peaks(
                nits(1000.0),
                nits(100.0),
                DEFAULT_MOBIUS_KNEE,
            )),
            None,
        ),
    ];

    for (label, mapper, peak) in mappers {
        let policy = policy_100.clone().with_tone_mapper(mapper);
        let plan = RowPlan::build(
            PixelFormat::RGB16_BT2100_PQ,
            PixelFormat::RGB8_SRGB,
            &policy,
            peak,
        )
        .unwrap();
        let mut dst = vec![0u8; ramp.len() * 3];
        plan.convert_row(&src_bytes, &mut dst, ramp.len() as u32)
            .unwrap();
        assert!(
            (dst[0] as i16 - 149).abs() <= 1,
            "{label}: 30 nits expected ~149, got {}",
            dst[0]
        );
        assert!(
            (dst[3] as i16 - 213).abs() <= 1,
            "{label}: 100 nits expected ~213, got {}",
            dst[3]
        );
        assert!(
            dst[6] >= 254,
            "{label}: 1000 nits expected 255, got {}",
            dst[6]
        );
    }
}

/// Regression test for Opus P0-4: `Bt2446C::pipeline_managed()` under
/// `display_sdr(203, 203)` must NOT dim peak white to ~199 (0.58 linear).
#[test]
fn row_plan_bt2446c_203_nit_does_not_dim() {
    let ramp = [100.0_f32, 500.0, 1000.0];
    let src_bytes = pq_u16_ramp_bytes(&ramp);
    let policy = sdr_policy().with_tone_mapper(Arc::new(Bt2446C::pipeline_managed()));
    let plan = RowPlan::build(
        PixelFormat::RGB16_BT2100_PQ,
        PixelFormat::RGB8_SRGB,
        &policy,
        Some(nits(1000.0)),
    )
    .unwrap();
    let mut dst = vec![0u8; ramp.len() * 3];
    plan.convert_row(&src_bytes, &mut dst, ramp.len() as u32)
        .unwrap();
    assert!(
        dst[6] >= 253,
        "Bt2446C at 1000->203 nits dimmed peak white to {}",
        dst[6]
    );
}

#[test]
fn row_plan_bt2408_display_min_lifts_black() {
    let ramp = [0.0_f32, 203.0, 1000.0];
    let src_bytes = pq_u16_ramp_bytes(&ramp);
    let policy = sdr_policy().with_tone_mapper(Arc::new(
        Bt2408::pipeline_managed()
            .with_space(EetfSpace::Ictcp)
            .with_display_min(nits(0.5)),
    ));
    let plan = RowPlan::build(
        PixelFormat::RGB16_BT2100_PQ,
        PixelFormat::RGB8_SRGB,
        &policy,
        Some(nits(1000.0)),
    )
    .unwrap();
    let mut dst = vec![0u8; ramp.len() * 3];
    plan.convert_row(&src_bytes, &mut dst, ramp.len() as u32)
        .unwrap();
    assert!(
        dst[0] > 0 && dst[0] < 30,
        "display_min=0.5 nits should gently lift black, got {}",
        dst[0]
    );
    assert!(
        dst[6] >= 253,
        "peak white should remain ~255, got {}",
        dst[6]
    );
}

/// End-to-end CICP color-space test: constructs `PixelFormat` directly from
/// H.273 `Cicp` tuples across BT.709 PQ `(1,16,0,true)`, Display P3 PQ
/// `(12,16,0,true)`, BT.2020 PQ `(9,16,0,true)` → BT.709 sRGB `(1,13,0,true)`,
/// Display P3 sRGB `(12,13,0,true)`, and AdobeRGB, verifying neutral balance,
/// primary preservation, and cross-gamut conversion.
#[test]
fn row_plan_cicp_end_to_end_color_spaces() {
    let fmt_from_cicp = |layout: SampleLayout, cicp: Cicp| -> PixelFormat {
        let cs = cicp.to_color_space(AlphaMode::None).unwrap();
        PixelFormat::new(layout, cs).unwrap()
    };

    let bt709_pq = fmt_from_cicp(SampleLayout::RGB16, Cicp::new(1, 16, 0, true));
    let p3_pq = fmt_from_cicp(SampleLayout::RGB16, Cicp::new(12, 16, 0, true));
    let bt2020_pq = fmt_from_cicp(SampleLayout::RGB16, Cicp::BT2100_PQ_RGB);

    let bt709_srgb = fmt_from_cicp(SampleLayout::RGB8, Cicp::SRGB);
    let p3_srgb = fmt_from_cicp(SampleLayout::RGB8, Cicp::DISPLAY_P3);
    let adobe_rgb8 = PixelFormat::RGB8_SRGB
        .with_primaries(Primaries::AdobeRgb)
        .unwrap();

    // Test neutral grey, saturated red, green, blue, and peak white in PQ nits.
    let pixels_nits: [[f32; 3]; 5] = [
        [100.0, 100.0, 100.0],
        [400.0, 20.0, 20.0],
        [20.0, 400.0, 20.0],
        [20.0, 20.0, 400.0],
        [1000.0, 1000.0, 1000.0],
    ];
    let src_bytes = pq_u16_rgb_bytes(&pixels_nits);
    let peak = Some(nits(1000.0));

    let routes: &[(&str, PixelFormat, PixelFormat)] = &[
        ("bt709-pq->srgb", bt709_pq.clone(), bt709_srgb.clone()),
        ("p3-pq->srgb", p3_pq.clone(), bt709_srgb.clone()),
        ("p3-pq->p3-srgb", p3_pq.clone(), p3_srgb.clone()),
        ("bt2020-pq->srgb", bt2020_pq.clone(), bt709_srgb.clone()),
        ("bt2020-pq->p3-srgb", bt2020_pq.clone(), p3_srgb.clone()),
        ("bt2020-pq->adobe", bt2020_pq.clone(), adobe_rgb8.clone()),
    ];

    let mappers: [(&str, Arc<dyn ToneMapper>); 3] = [
        (
            "bt2408-ictcp",
            Arc::new(Bt2408::pipeline_managed().with_space(EetfSpace::Ictcp)),
        ),
        (
            "bt2408-yrgb-p3",
            Arc::new(Bt2408::pipeline_managed().with_primaries(Primaries::DisplayP3)),
        ),
        ("agx", Arc::new(ToneMapCurve::Agx(AgxLook::Default))),
    ];

    for (m_name, mapper) in &mappers {
        let policy = sdr_policy().with_tone_mapper(Arc::clone(mapper));
        let mut p3_red_in_srgb = 0u8;
        let mut p3_red_in_p3 = 0u8;

        for (r_name, src_fmt, dst_fmt) in routes {
            let plan = RowPlan::build(src_fmt, dst_fmt, &policy, peak)
                .unwrap_or_else(|e| panic!("{m_name}/{r_name}: build failed: {e}"));
            let mut dst = vec![0u8; pixels_nits.len() * 3];
            plan.convert_row(&src_bytes, &mut dst, pixels_nits.len() as u32)
                .unwrap();

            // Pixel 0 (100-nit neutral) stays neutral.
            assert!(
                (dst[0] as i16 - dst[1] as i16).abs() <= 2
                    && (dst[1] as i16 - dst[2] as i16).abs() <= 2,
                "{m_name}/{r_name}: neutral drifted: {:?}",
                &dst[0..3]
            );
            // Pixel 1 (red): R dominant.
            assert!(
                dst[3] > dst[4] && dst[3] > dst[5],
                "{m_name}/{r_name}: red lost dominance: {:?}",
                &dst[3..6]
            );
            // Pixel 2 (green): G dominant.
            assert!(
                dst[7] > dst[6] && dst[7] > dst[8],
                "{m_name}/{r_name}: green lost dominance: {:?}",
                &dst[6..9]
            );
            // Pixel 3 (blue): B dominant.
            assert!(
                dst[11] > dst[9] && dst[11] > dst[10],
                "{m_name}/{r_name}: blue lost dominance: {:?}",
                &dst[9..12]
            );
            // Pixel 4 (1000-nit white) stays bright and neutral.
            assert!(
                dst[12] >= 200
                    && (dst[12] as i16 - dst[13] as i16).abs() <= 2
                    && (dst[13] as i16 - dst[14] as i16).abs() <= 2,
                "{m_name}/{r_name}: white bad: {:?}",
                &dst[12..15]
            );

            if *r_name == "p3-pq->srgb" {
                p3_red_in_srgb = dst[3];
            } else if *r_name == "p3-pq->p3-srgb" {
                p3_red_in_p3 = dst[3];
            }
        }

        // A saturated P3 red converted to narrower sRGB pushes R higher than
        // when kept in wider Display P3 (verifies CICP primaries aren't ignored).
        assert!(
            p3_red_in_srgb >= p3_red_in_p3,
            "{m_name}: P3 red in sRGB ({p3_red_in_srgb}) unexpectedly < in P3 ({p3_red_in_p3})"
        );
    }
}

/// End-to-end custom `DiffuseWhite` test across physical and scene-referred curves.
///
/// Verifies:
/// 1. Physical curves (`Bt2408`, `Bt2446B`, `Mobius`) respect custom
///    `ConvertPolicy::display_sdr(dw, target)` at 80n, 150n, and 203n.
/// 2. Scene-referred curves (`ToneMapCurve::with_diffuse_white(dw)` and
///    `FilmicSpline::pipeline_managed().with_diffuse_white(dw)`) map identical
///    *relative* luminance (`L / dw`) to the exact same SDR output regardless
///    of whether `dw` is 80 nits, 150 nits, or 203 nits!
#[test]
fn row_plan_custom_diffuse_white_end_to_end() {
    let dw80 = DiffuseWhite::new_or_panic(80.0);
    let dw150 = DiffuseWhite::new_or_panic(150.0);
    let dw203 = DiffuseWhite::BT2408;

    // 1. AnchoredCurve invariance: 1.0 × diffuse_white maps to the exact same
    //    SDR code value whether diffuse_white is 80, 150, or 203 nits!
    for curve in [
        ToneMapCurve::Agx(AgxLook::Default),
        ToneMapCurve::Narkowicz,
        ToneMapCurve::HableFilmic,
        ToneMapCurve::AcesAp1,
    ] {
        let mut white_outputs = Vec::new();
        let mut hundred_nit_outputs = Vec::new();

        for dw in [dw80, dw150, dw203] {
            let policy = ConvertPolicy::display_sdr(dw, nits(dw.nits()))
                .with_tone_mapper(Arc::new(curve.with_diffuse_white(dw)));
            let plan = RowPlan::build(
                PixelFormat::RGB16_BT2100_PQ,
                PixelFormat::RGB8_SRGB,
                &policy,
                Some(nits(1000.0)),
            )
            .unwrap();
            let src = pq_u16_ramp_bytes(&[dw.nits(), 100.0]);
            let mut dst = [0u8; 6];
            plan.convert_row(&src, &mut dst, 2).unwrap();
            white_outputs.push(dst[0]);
            hundred_nit_outputs.push(dst[3]);
        }

        // `L = 1.0 * dw` must match across 80n, 150n, 203n within ±1 LSB (PQ u16 quantization).
        assert!(
            (white_outputs[0] as i16 - white_outputs[1] as i16).abs() <= 1
                && (white_outputs[1] as i16 - white_outputs[2] as i16).abs() <= 1,
            "{curve:?}: 1.0*dw varied across 80/150/203 nits: {white_outputs:?}"
        );
        // Same physical 100-nit stimulus must be brighter at 80n diffuse white than at 203n!
        assert!(
            hundred_nit_outputs[0] > hundred_nit_outputs[1]
                && hundred_nit_outputs[1] > hundred_nit_outputs[2],
            "{curve:?}: 100 nits should brighten as diffuse_white lowers (80>150>203): {hundred_nit_outputs:?}"
        );
    }

    // 2. FilmicSplinePipelineManaged with custom DiffuseWhite (80n vs 203n):
    //    100 nits is brighter when anchored to 80n diffuse white than 203n.
    let mut filmic_100 = Vec::new();
    for dw in [dw80, dw203] {
        let policy = ConvertPolicy::display_sdr(dw, nits(dw.nits())).with_tone_mapper(Arc::new(
            FilmicSpline::pipeline_managed()
                .with_primaries(Primaries::Bt2020)
                .with_diffuse_white(dw),
        ));
        let plan = RowPlan::build(
            PixelFormat::RGB16_BT2100_PQ,
            PixelFormat::RGB8_SRGB,
            &policy,
            Some(nits(1000.0)),
        )
        .unwrap();
        let src = pq_u16_ramp_bytes(&[100.0]);
        let mut dst = [0u8; 3];
        plan.convert_row(&src, &mut dst, 1).unwrap();
        filmic_100.push(dst[0]);
    }
    assert!(
        filmic_100[0] > filmic_100[1] + 20,
        "FilmicSpline custom diffuse_white 80n vs 203n: {filmic_100:?}"
    );

    // 3. Physical curves (`Bt2408` ICtCp, `Mobius`) at 80n vs 203n target display:
    //    same 100-nit stimulus is brighter on an 80-nit target than a 203-nit target.
    for (label, mapper) in [
        (
            "bt2408-ictcp",
            Arc::new(Bt2408::pipeline_managed().with_space(EetfSpace::Ictcp))
                as Arc<dyn ToneMapper>,
        ),
        (
            "mobius",
            Arc::new(Mobius::pipeline_managed(DEFAULT_MOBIUS_KNEE)) as Arc<dyn ToneMapper>,
        ),
    ] {
        let mut outs = Vec::new();
        for dw in [dw80, dw203] {
            let policy = ConvertPolicy::display_sdr(dw, nits(dw.nits()))
                .with_tone_mapper(Arc::clone(&mapper));
            let plan = RowPlan::build(
                PixelFormat::RGB16_BT2100_PQ,
                PixelFormat::RGB8_SRGB,
                &policy,
                Some(nits(1000.0)),
            )
            .unwrap();
            let src = pq_u16_ramp_bytes(&[100.0]);
            let mut dst = [0u8; 3];
            plan.convert_row(&src, &mut dst, 1).unwrap();
            outs.push(dst[0]);
        }
        assert!(
            outs[0] > outs[1] + 15,
            "{label}: 100 nits on 80n vs 203n display: {outs:?}"
        );
    }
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
    assert!((dst[0] as i16 - dst[2] as i16).abs() <= 2);
    assert!((dst[3] as i16 - 128).abs() <= 1, "alpha0={}", dst[3]);
    assert!(dst[6] > dst[4], "BGRA swizzle red: {:?}", &dst[4..8]);
    assert!((dst[7] as i16 - 64).abs() <= 1, "alpha1={}", dst[7]);
    assert!(dst[8] > dst[10], "BGRA swizzle blue: {:?}", &dst[8..12]);
    assert_eq!(dst[11], 255);
}

#[test]
fn row_plan_pq_to_rgb16_srgb_output() {
    let ramp = [0.0_f32, 203.0, 1000.0];
    let src_bytes = pq_u16_ramp_bytes(&ramp);
    let policy = sdr_policy().with_tone_mapper(Arc::new(Bt2446B::pipeline_managed()));
    let plan = RowPlan::build(
        PixelFormat::RGB16_BT2100_PQ,
        PixelFormat::RGB16_SRGB,
        &policy,
        Some(nits(1000.0)),
    )
    .unwrap();
    let mut dst_bytes = vec![0u8; ramp.len() * 6];
    plan.convert_row(&src_bytes, &mut dst_bytes, ramp.len() as u32)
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
    let policy = sdr_policy().with_tone_mapper(Arc::new(Bt2408::pipeline_managed()));
    let err = RowPlan::build_with_pulse(
        PixelFormat::RGB16_BT2100_PQ,
        PixelFormat::RGB8_SRGB,
        &policy,
        Some(nits(1000.0)),
        Some(&pulse),
    )
    .unwrap_err();
    assert!(
        matches!(err.error(), ConvertError::Cancelled(StopReason::Cancelled)),
        "expected Cancelled, got {err}"
    );
}

#[test]
fn pixel_plan_converts_whole_hdr_pixel_view_to_sdr_buf_and_view_mut() {
    let ramp = [0.0_f32, 50.0, 203.0, 1000.0];
    let mut hdr = PixelBuf::new_raw_zeroed(4, 2, PixelFormat::RGB16_BT2100_PQ).unwrap();
    {
        let mut v = hdr.as_view_mut();
        for y in 0..2 {
            let row = v.row_as_mut::<[u16; 3]>(y).unwrap();
            for (x, &l_nits) in ramp.iter().enumerate() {
                let q = nits_to_pq_u16(l_nits);
                row[x] = [q, q, q];
            }
        }
    }

    let policy = sdr_policy().with_tone_mapper(Arc::new(
        Bt2408::pipeline_managed().with_space(EetfSpace::Ictcp),
    ));

    // Whole-image `PixelPlan::convert_with_peak` -> owned `PixelBuf`:
    let sdr = PixelPlan::convert_with_peak(
        &hdr.as_view(),
        PixelFormat::RGB8_SRGB,
        &policy,
        PeakSource::Fixed(nits(1000.0)),
    )
    .unwrap();
    assert_eq!((sdr.width(), sdr.height()), (4, 2));

    // Caller-owned `PixelPlan::convert_into_with_peak` -> `&mut PixelViewMut`:
    let mut dst_buf = PixelBuf::new_raw_zeroed(4, 2, PixelFormat::RGB8_SRGB).unwrap();
    PixelPlan::convert_into_with_peak(
        &hdr.as_view(),
        &mut dst_buf.as_view_mut(),
        &policy,
        PeakSource::Fixed(nits(1000.0)),
    )
    .unwrap();

    // Streaming automatic peak measurement (`PixelPlan::convert`):
    let sdr_auto = PixelPlan::convert(&hdr.as_view(), PixelFormat::RGB8_SRGB, &policy).unwrap();
    assert_eq!(sdr_auto.as_view().row_as::<[u8; 3]>(0).unwrap()[3][0], 255);

    for y in 0..2 {
        let r_buf = sdr.as_view().row_as::<[u8; 3]>(y).unwrap();
        let r_mut = dst_buf.as_view().row_as::<[u8; 3]>(y).unwrap();
        assert_eq!(r_buf, r_mut);
        assert_eq!(r_buf[0], [0, 0, 0]);
        assert!(r_buf[1][0] > 100 && r_buf[1][0] < 160);
        assert!((220..=238).contains(&r_buf[2][0]));
        assert!(r_buf[3][0] >= 253);
    }
}

#[cfg(feature = "custom-agx")]
#[test]
fn custom_agx_look_is_used_for_sdr_conversion_and_hdr_rendering() {
    use zentone::{AgxCustomLook, AgxDisplay, ToneMap};

    let white = DiffuseWhite::BT2408;
    let peak = nits(1000.0);
    let look = AgxLook::Custom(
        AgxCustomLook::new([1.0, 0.85, 0.7], [0.025, 0.0, 0.0], [1.0; 3], [1.0; 3]).unwrap(),
    );
    let curve = ToneMapCurve::Agx(look);
    assert_eq!(ToneMapper::name(&curve), "agx-custom");
    let scene_white = [1.0; 3];
    let display = AgxDisplay::new(look, white, peak).unwrap();
    assert_eq!(
        display.map_rgb(scene_white).map(f32::to_bits),
        curve.map_rgb(scene_white).map(f32::to_bits)
    );
    assert!(display.map_rgb([64.0; 3])[0] > 1.0);

    let render = |look| {
        let plan = RowPlan::build(
            PixelFormat::RGB16_BT2100_PQ,
            PixelFormat::RGB8_SRGB,
            &sdr_policy().with_tone_mapper(Arc::new(ToneMapCurve::Agx(look))),
            Some(peak),
        )
        .unwrap();
        let mut dst = [0u8; 3];
        plan.convert_row(&pq_u16_ramp_bytes(&[203.0]), &mut dst, 1)
            .unwrap();
        dst
    };
    let custom = render(look);
    assert!(custom[0] > custom[2]);
    assert_ne!(custom, render(AgxLook::Default));
}

#[cfg(feature = "tone-map-spaces")]
#[test]
fn selectable_tone_mapping_spaces_work_in_row_and_pixel_plans() {
    use zentone::ToneMapSpace;

    const WIDTH: u32 = 67;
    let src = PixelFormat::RGB16_BT2100_PQ;
    let dst = PixelFormat::RGB16_SRGB
        .with_primaries(Primaries::Bt2020)
        .unwrap();
    let mut hdr = PixelBuf::new_raw_zeroed(WIDTH, 2, src.clone()).unwrap();
    let neutral = [nits_to_pq_u16(100.0); 3];
    let color = [350.0, 170.0, 100.0].map(nits_to_pq_u16);
    for row in hdr.as_view_mut().rows_as_mut::<[u16; 3]>().unwrap() {
        row.fill(color);
        row[0] = neutral;
    }

    let peak = nits(1000.0);
    let mapper: Arc<dyn ToneMapper> = Arc::new(ToneMapCurve::Narkowicz);
    assert!(Arc::ptr_eq(
        &mapper,
        &ToneMapSpace::Rgb.with_mapper(Arc::clone(&mapper))
    ));
    let mut results = Vec::new();
    let spaces = [
        (ToneMapSpace::Rgb, mapper.name()),
        (ToneMapSpace::Yrg, "yrg"),
    ];
    #[cfg(feature = "jzazbz")]
    let spaces = spaces.into_iter().chain([(ToneMapSpace::Jzazbz, "jzazbz")]);
    for (space, name) in spaces {
        let wrapped = space.with_mapper(Arc::clone(&mapper));
        assert_eq!(wrapped.name(), name);
        let policy = sdr_policy().with_tone_mapper(wrapped);
        let row_plan = RowPlan::build(src.clone(), dst.clone(), &policy, Some(peak)).unwrap();
        let image = PixelPlan::convert_with_peak(
            &hdr.as_view(),
            dst.clone(),
            &policy,
            PeakSource::Fixed(peak),
        )
        .unwrap();
        let image_view = image.as_view();
        let mut row_bytes = [0; WIDTH as usize * 6];
        for y in 0..2 {
            row_plan
                .convert_row(hdr.as_view().row(y), &mut row_bytes, WIDTH)
                .unwrap();
            assert_eq!(row_bytes, image_view.row(y));
        }
        let row = image_view.row_as::<[u16; 3]>(0).unwrap();
        assert_eq!(row[1], row[66]);
        results.push((row[0], row[1]));
    }
    assert!(results.iter().all(|(grey, _)| *grey == results[0].0));
    assert_ne!(results[0].1, results[1].1);
    #[cfg(feature = "jzazbz")]
    {
        assert_ne!(results[0].1, results[2].1);
        assert_ne!(results[1].1, results[2].1);
    }
}

#[cfg(feature = "hagc")]
#[test]
fn row_plan_hagc_and_rwtmo_di_integration() {
    use zentone::hagc::{Chromaticities, Metadata, Rwtmo};

    let ramp = [0.0_f32, 18.0, 50.0, 203.0, 500.0, 1000.0];
    let src_bytes = pq_u16_ramp_bytes(&ramp);
    let src_fmt = PixelFormat::RGB16_BT2100_PQ;
    let dst_fmt = PixelFormat::RGB8_SRGB;
    let peak = Some(nits(1000.0));

    let meta = Metadata::reference_white_tone_map(2.3004).unwrap();
    let compiled = meta.compile(0.0);
    let rwtmo_baked = Rwtmo::from_nits(nits(1000.0), DiffuseWhite::BT2408, 0.0).unwrap();
    let rwtmo_managed = Rwtmo::pipeline_managed();

    let mappers: Vec<(&'static str, Arc<dyn ToneMapper>)> = vec![
        ("rwtmo-baked", Arc::new(rwtmo_baked)),
        ("rwtmo-managed", Arc::new(rwtmo_managed)),
        ("hagc-metadata", Arc::new(meta)),
        ("hagc-compiled", Arc::new(compiled)),
    ];

    for (label, mapper) in mappers {
        let policy = sdr_policy().with_tone_mapper(mapper);
        let plan = RowPlan::build(&src_fmt, &dst_fmt, &policy, peak)
            .unwrap_or_else(|e| panic!("{label}: RowPlan::build failed: {e}"));
        let mut dst = vec![0u8; ramp.len() * 3];
        plan.convert_row(&src_bytes, &mut dst, ramp.len() as u32)
            .unwrap();
        // Black stays black; 1000-nit peak reaches near SDR white (255).
        assert_eq!(&dst[..3], &[0, 0, 0], "{label}: black shifted");
        let peak_px = &dst[(ramp.len() - 1) * 3..];
        assert!(
            peak_px[0] >= 245,
            "{label}: 1000-nit peak should hit SDR white (~255), got {peak_px:?}"
        );
        // Monotonic neutral ramp.
        let mut prev = 0u8;
        let (pixels, _) = dst.as_chunks::<3>();
        for px in pixels {
            assert!(px[0] >= prev, "{label}: non-monotonic ramp {dst:?}");
            prev = px[0];
        }
    }

    // Custom chromaticities cannot be mapped to zenpixels::Primaries and must
    // fail cleanly in prepare() instead of silently running in the wrong space.
    let custom_meta = Metadata::new(
        2.0,
        Chromaticities::Custom([0.64, 0.33, 0.30, 0.60, 0.15, 0.06, 0.3127, 0.3290]),
        Vec::new(),
    )
    .unwrap();
    let policy = sdr_policy().with_tone_mapper(Arc::new(custom_meta));
    let err = RowPlan::build(&src_fmt, &dst_fmt, &policy, peak).unwrap_err();
    assert!(
        matches!(err.error(), ConvertError::ToneMapperFailed),
        "expected ToneMapperFailed for custom chromaticities, got {err:?}"
    );

    // 80-nit (sRGB nominal) and 100-nit (BT.1886) SDR targets with BT.2408 (203 nits)
    // must NOT blow out midtones by multiplying SDR output by 203/80 = 2.54x.
    for target_peak in [80.0_f32, 100.0, 203.0] {
        let policy_sdr = ConvertPolicy::display_sdr(DiffuseWhite::BT2408, nits(target_peak))
            .with_tone_mapper(Arc::new(Rwtmo::pipeline_managed()));
        let plan = RowPlan::build(&src_fmt, &dst_fmt, &policy_sdr, peak).unwrap();
        let mut dst = vec![0u8; ramp.len() * 3];
        plan.convert_row(&src_bytes, &mut dst, ramp.len() as u32)
            .unwrap();
        // 203 nits (ramp[3]) under RWTMO maps to y_white = 0.5 linear (~188 sRGB8), NOT 255!
        let mid_white = dst[3 * 3];
        assert!(
            (175..=200).contains(&mid_white),
            "target={target_peak}: 203-nit diffuse white should stay near ~188 sRGB8, got {mid_white} (ramp={dst:?})"
        );
        // 1000-nit peak hits ~255.
        assert!(
            dst[5 * 3] >= 250,
            "target={target_peak}: peak={}",
            dst[5 * 3]
        );
    }

    // Flag-0 HAGC (reference white only, tone_map_enabled = false) falls back to RWTMO
    // in zenpixels-convert rather than emitting unmapped 4.92x HDR that clips 203 nits to 255.
    let flag0 = Metadata::from_st2094_50_bytes(&[0x00, 0x80, 0x03, 0xF7]).unwrap();
    assert!(!flag0.tone_map_enabled());
    let policy_flag0 = sdr_policy().with_tone_mapper(Arc::new(flag0));
    let plan_flag0 = RowPlan::build(&src_fmt, &dst_fmt, &policy_flag0, peak).unwrap();
    let mut dst_flag0 = vec![0u8; ramp.len() * 3];
    plan_flag0
        .convert_row(&src_bytes, &mut dst_flag0, ramp.len() as u32)
        .unwrap();
    assert!(
        (175..=200).contains(&dst_flag0[3 * 3]),
        "flag-0 HAGC should RWTMO 203 nits to ~188 sRGB8, got {} (ramp={dst_flag0:?})",
        dst_flag0[3 * 3]
    );
    assert!(dst_flag0[5 * 3] >= 250);
}
