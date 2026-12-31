//! Unit and regression tests for SMPTE ST 2094-50:2026 / ICC `'HAGC'` and RWTMO.

use alloc::vec;
use alloc::vec::Vec;
use zenpixels::{DiffuseWhite, Nits, Primaries};

use crate::ToneMap;
use crate::math::{exp2f, log2f};

use super::*;

#[test]
fn rwtmo_1000_nits_to_sdr_is_bounded_and_monotonic() {
    let rwtmo = Rwtmo::from_nits(
        Nits::new_positive_or_panic(1000.0),
        DiffuseWhite::BT2408,
        0.0,
    )
    .unwrap();

    let mut prev = -1.0f32;
    for i in 0..=100 {
        let x = i as f32 * 0.1;
        let out = rwtmo.map_rgb([x, x, x]);
        assert!(
            out[0] >= prev - 1e-5,
            "non-monotonic at x={x}: {prev} -> {}",
            out[0]
        );
        assert!(out[0] <= 1.001, "exceeds SDR ceiling at x={x}: {}", out[0]);
        prev = out[0];
    }
    let peak = 1000.0 / 203.0;
    let mapped_peak = rwtmo.map_rgb([peak, peak, peak]);
    assert!((mapped_peak[0] - 1.0).abs() < 1e-3, "peak={mapped_peak:?}");
    assert_eq!(rwtmo.map_rgb([0.0, 0.0, 0.0]), [0.0, 0.0, 0.0]);
}

#[test]
fn rwtmo_preserves_chromaticity_and_baseline_identity() {
    let h_base = log2f(1000.0 / 203.0);
    let id = Rwtmo::from_headroom(h_base, h_base).unwrap();
    let px = [2.5, 1.0, 0.5];
    let out_id = id.map_rgb(px);
    for c in 0..3 {
        assert!((out_id[c] - px[c]).abs() < 1e-5);
    }
    // At target >= baseline, RWTMO is identity and does NOT clamp > baseline.
    let over = [20.0, 10.0, 5.0];
    assert_eq!(id.map_rgb(over), over);

    let sdr = Rwtmo::from_headroom(h_base, 0.0).unwrap();
    let out_sdr = sdr.map_rgb(px);
    let r0 = out_sdr[0] / px[0];
    let r1 = out_sdr[1] / px[1];
    let r2 = out_sdr[2] / px[2];
    assert!((r0 - r1).abs() < 1e-5 && (r1 - r2).abs() < 1e-5);
}

#[test]
fn icc_hagc_tag_roundtrip_rwtmo_and_pchip_compact() {
    let rwtm = Metadata::reference_white_tone_map(2.3)
        .unwrap()
        .with_hdr_reference_white(DiffuseWhite::BT2408)
        .unwrap();
    let tag = rwtm.to_icc_hagc_tag().unwrap();
    assert_eq!(&tag[0..4], b"hagc");
    assert_eq!(tag.len() % 4, 0);
    let decoded = Metadata::from_icc_hagc_tag(&tag).unwrap();
    assert!(decoded.uses_reference_white_tone_mapping());
    assert!((decoded.baseline_hdr_headroom() - 2.3).abs() < 1e-4);
    assert!((decoded.hdr_reference_white().nits() - 203.0).abs() < 1e-3);
    assert_eq!(decoded.alternates().len(), 2);

    // PCHIP curve preserves pchip flag and stays compact (no slope angles emitted).
    let curve0 = GainCurve::from_pchip_points(&[(0.0, 0.0), (1.0, -0.4), (4.0, -2.0)]).unwrap();
    assert!(curve0.is_pchip());
    let alt0 = Alternate {
        hdr_headroom: 0.0,
        mixing: ComponentMixing::custom(0.25, 0.5, 0.0, 0.25, 0.0, 0.0).unwrap(),
        curve: curve0,
    };
    let custom = Metadata::new(
        2.0,
        Chromaticities::Custom([0.64, 0.33, 0.30, 0.60, 0.15, 0.06, 0.3127, 0.3290]),
        vec![alt0],
    )
    .unwrap();
    let raw1 = custom.to_st2094_50_bytes().unwrap();
    let parsed = Metadata::from_st2094_50_bytes(&raw1).unwrap();
    assert!(parsed.alternates()[0].curve.is_pchip());
    let raw2 = parsed.to_st2094_50_bytes().unwrap();
    assert_eq!(raw1, raw2, "PCHIP re-serialization should be stable");

    let t1 = custom.compile(0.0);
    let t2 = parsed.compile(0.0);
    for &rgb in &[[0.5, 0.5, 0.5], [3.0, 1.5, 0.2], [6.0, 2.0, 1.0]] {
        let a = t1.map_rgb(rgb);
        let b = t2.map_rgb(rgb);
        for c in 0..3 {
            assert!((a[c] - b[c]).abs() < 2e-3);
        }
    }
}

#[test]
fn m1_one_point_curve_and_non_finite_pixels_never_panic() {
    let curves = [
        GainCurve::new(vec![ControlPoint {
            x: 1.0,
            y: -1.0,
            m: 0.0,
        }])
        .unwrap(),
        GainCurve::from_pchip_points(&[(0.0, 0.0), (4.0, -2.0)]).unwrap(),
        GainCurve::from_pchip_points(
            &(0..32)
                .map(|i| (i as f32 * 0.5, -(i as f32) * 0.1))
                .collect::<Vec<_>>(),
        )
        .unwrap(),
    ];
    let mixings = [
        ComponentMixing::max_rgb(),
        ComponentMixing::per_component(),
        ComponentMixing::max_and_mean(),
        ComponentMixing::custom(0.5, 0.0, 0.0, 0.5, 0.0, 0.0).unwrap(),
        ComponentMixing::custom(0.0, 0.0, 0.0, 0.0, 0.5, 0.5).unwrap(),
    ];
    let specials = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, 1.0];

    for curve in &curves {
        // Direct eval on NaN / +/-inf must never panic.
        assert_eq!(curve.eval(f32::NAN), curve.points()[0].y);
        let _ = curve.eval(f32::INFINITY);
        let _ = curve.eval(f32::NEG_INFINITY);

        for &mixing in &mixings {
            let meta = Metadata::new(
                2.0,
                Chromaticities::Bt2020,
                vec![Alternate {
                    hdr_headroom: 0.0,
                    mixing,
                    curve: curve.clone(),
                }],
            )
            .unwrap();
            let tm = meta.compile(0.0);
            for &s in &specials {
                let _ = tm.map_rgb([s, 0.5, 0.5]);
                let _ = tm.map_rgb([0.5, s, 0.5]);
                let _ = tm.map_rgb([0.5, 0.5, s]);
                let _ = tm.map_rgb([s, s, s]);
            }
        }
    }
}

#[test]
fn m2_steep_wire_slopes_produce_finite_output_for_finite_pixels() {
    // Reproducer: two points at x=0 and x=64, y=0, theta=35999 (slope ~ +11459).
    let mut bytes = Vec::new();
    bytes.push(0x00); // gen_info
    bytes.push(0x40); // tone_map_enabled=1
    bytes.extend_from_slice(&20_000u16.to_be_bytes()); // baseline 2.0 stops
    bytes.push((1u8 << 4) | (2u8 << 2)); // 1 alt, BT.2020
    bytes.extend_from_slice(&0u16.to_be_bytes()); // alt headroom 0.0
    bytes.push(0x00); // MaxRgb
    bytes.push(1u8 << 3); // 2 control points, explicit slopes
    bytes.extend_from_slice(&0u16.to_be_bytes()); // x0 = 0
    bytes.extend_from_slice(&64_000u16.to_be_bytes()); // x1 = 64
    bytes.extend_from_slice(&0u16.to_be_bytes()); // y0 = 0
    bytes.extend_from_slice(&0u16.to_be_bytes()); // y1 = 0
    bytes.extend_from_slice(&35_999u16.to_be_bytes()); // theta0 = 35999
    bytes.extend_from_slice(&35_999u16.to_be_bytes()); // theta1 = 35999

    let meta = Metadata::from_st2094_50_bytes(&bytes).unwrap();
    let tm = meta.compile(0.0);
    for px in [[1.0, 0.0, 0.5], [32.0, 0.0, 16.0], [1e-30, 0.0, 1e30]] {
        let out = tm.map_rgb(px);
        assert!(
            out.iter().all(|v| v.is_finite()),
            "non-finite output for {px:?}: {out:?}"
        );
        // Zero channel must stay exact zero, never 0 * inf = NaN.
        assert_eq!(out[1], 0.0);
    }
}

#[test]
fn m4_parser_clamps_alternate_counts_5_to_7_and_rejects_reserved_mixing_bits() {
    // Valid payload declaring 5 alternates (3-bit value 5 -> clamped to 4 per C.2.3/C.3.4).
    let mut bytes = Vec::new();
    bytes.push(0x00);
    bytes.push(0x40);
    bytes.extend_from_slice(&50_000u16.to_be_bytes()); // baseline 5.0
    bytes.push((5u8 << 4) | (2u8 << 2)); // raw num_alts = 5, BT.2020
    for i in 0..4u16 {
        bytes.extend_from_slice(&(i * 10_000).to_be_bytes()); // headrooms 0, 1, 2, 3
        bytes.push(0x00); // MaxRgb
        bytes.push(0x04); // 1 point, PCHIP=1
        bytes.extend_from_slice(&1_000u16.to_be_bytes()); // x=1.0
        bytes.extend_from_slice(&5_000u16.to_be_bytes()); // y=-0.5
    }
    let meta = Metadata::from_st2094_50_bytes(&bytes).unwrap();
    assert_eq!(meta.alternates().len(), 4);

    // Non-zero reserved bits on mixing type 0, 1, 2 must be rejected (C.2.4).
    for mix_type in 0..=2u8 {
        let mut bad = Vec::new();
        bad.push(0x00);
        bad.push(0x40);
        bad.extend_from_slice(&20_000u16.to_be_bytes());
        bad.push((1u8 << 4) | (2u8 << 2));
        bad.extend_from_slice(&0u16.to_be_bytes());
        bad.push((mix_type << 6) | 0x01); // non-zero reserved bit
        bad.push(0x04);
        bad.extend_from_slice(&1_000u16.to_be_bytes());
        bad.extend_from_slice(&0u16.to_be_bytes());
        let err = Metadata::from_st2094_50_bytes(&bad).unwrap_err();
        assert_eq!(*err.error(), Error::NonZeroReservedBits);
    }
}

#[test]
fn m5_normative_validation_and_fallible_serialization() {
    // Out-of-range X (> 64) and Y (> 6) rejected with InvalidControlPoint.
    let err = GainCurve::new(vec![ControlPoint {
        x: 100.0,
        y: 0.0,
        m: 0.0,
    }])
    .unwrap_err();
    assert_eq!(*err.error(), Error::InvalidControlPoint { index: 0 });

    let err = GainCurve::new(vec![ControlPoint {
        x: 1.0,
        y: 7.0,
        m: 0.0,
    }])
    .unwrap_err();
    assert_eq!(*err.error(), Error::InvalidControlPoint { index: 0 });

    // Duplicate X with differing Y rejected per §6.2.2.
    let err = GainCurve::from_pchip_points(&[(1.0, 0.0), (1.0, -0.5)]).unwrap_err();
    assert_eq!(*err.error(), Error::NonMonotonicControlPoints);

    // Mixing weights > 1.0 rejected per §6.4.2.
    assert_eq!(
        *ComponentMixing::custom(3.0, 1.0, 0.0, 0.0, 0.0, 0.0)
            .unwrap_err()
            .error(),
        Error::InvalidComponentMixing
    );

    // Degenerate / negative chromaticities rejected per §6.5.2.
    assert_eq!(
        *Metadata::new(2.0, Chromaticities::Custom([-9.0; 8]), Vec::new())
            .unwrap_err()
            .error(),
        Error::InvalidChromaticities
    );
    // White point outside primary triangle rejected.
    assert_eq!(
        *Metadata::new(
            2.0,
            Chromaticities::Custom([0.64, 0.33, 0.30, 0.60, 0.15, 0.06, 0.90, 0.90]),
            Vec::new()
        )
        .unwrap_err()
        .error(),
        Error::InvalidChromaticities
    );

    // Wrong-sign Y fails serialization instead of silently flipping sign.
    let wrong_sign = Metadata::new(
        2.0,
        Chromaticities::Bt2020,
        vec![Alternate {
            hdr_headroom: 0.0,
            mixing: ComponentMixing::max_rgb(),
            curve: GainCurve::from_pchip_points(&[(1.0, 1.0)]).unwrap(),
        }],
    )
    .unwrap();
    assert_eq!(
        *wrong_sign.to_st2094_50_bytes().unwrap_err().error(),
        Error::UnrepresentableGainSign {
            alternate: 0,
            index: 0
        }
    );

    // Post-quantization headroom collision rejected.
    let tiny_gap = Metadata::new(
        2.0,
        Chromaticities::Bt2020,
        vec![Alternate {
            hdr_headroom: 2.0 - 0.00001,
            mixing: ComponentMixing::max_rgb(),
            curve: GainCurve::from_pchip_points(&[(1.0, -0.1)]).unwrap(),
        }],
    )
    .unwrap();
    assert_eq!(
        *tiny_gap.to_st2094_50_bytes().unwrap_err().error(),
        Error::QuantizationCollision
    );

    // Small custom mixing weight is max-normalized before 1/50_000 wire quantization
    // (preserving full 16-bit precision instead of rounding to 0).
    let tiny_weight = Metadata::new(
        2.0,
        Chromaticities::Bt2020,
        vec![Alternate {
            hdr_headroom: 0.0,
            mixing: ComponentMixing::custom(1e-6, 0.0, 0.0, 0.0, 0.0, 0.0).unwrap(),
            curve: GainCurve::from_pchip_points(&[(1.0, -0.5)]).unwrap(),
        }],
    )
    .unwrap();
    let tiny_rt =
        Metadata::from_st2094_50_bytes(&tiny_weight.to_st2094_50_bytes().unwrap()).unwrap();
    assert_eq!(
        tiny_rt.alternates()[0].mixing.normalized_weights(),
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    );

    // S3: 256 alternates reports TooManyAlternates(256), never truncated u8(0).
    let curve = GainCurve::from_pchip_points(&[(1.0, -0.5)]).unwrap();
    let too_many: Vec<Alternate> = (0..256)
        .map(|i| Alternate {
            hdr_headroom: i as f32 * 0.01,
            mixing: ComponentMixing::max_rgb(),
            curve: curve.clone(),
        })
        .collect();
    assert_eq!(
        *Metadata::new(5.0, Chromaticities::Bt2020, too_many)
            .unwrap_err()
            .error(),
        Error::TooManyAlternates(256)
    );
}

#[test]
fn m7_zero_alternates_smpte_identity_vs_icc_clamp() {
    let meta = Metadata::new(2.0, Chromaticities::Bt2020, Vec::new()).unwrap();
    let smpte = meta.compile(1.0);
    assert_eq!(smpte.map_rgb([-0.5, 1.2, 5.0]), [-0.5, 1.2, 5.0]);

    let icc = meta.compile_icc(1.0); // 2^1 = 2.0 ceiling
    assert_eq!(icc.map_rgb([-0.5, 1.2, 5.0]), [0.0, 1.2, 2.0]);
}

#[test]
fn s3_plus_inf_target_headroom_clamps_to_max_not_sdr() {
    let meta = Metadata::reference_white_tone_map(2.0).unwrap();
    let tm = meta.compile(f32::INFINITY);
    assert_eq!(tm.target_headroom(), MAX_HDR_HEADROOM_STOPS);
    assert_eq!(tm.map_rgb([3.0, 1.5, 0.5]), [3.0, 1.5, 0.5]);

    let nan_tm = meta.compile(f32::NAN);
    assert_eq!(nan_tm.target_headroom(), 0.0);
}

#[test]
fn pchip_slopes_monotone_and_flat_at_extrema() {
    let curve =
        GainCurve::from_pchip_points(&[(0.0, 0.0), (1.0, -0.5), (2.0, -0.2), (4.0, -1.5)]).unwrap();
    let pts = curve.points();
    assert_eq!(pts[1].m, 0.0);
    assert_eq!(pts[2].m, 0.0);
}

#[test]
fn shared_fixed_byte_vectors_match_independent_expectations() {
    // Fixed ST 2094-50 compact RWTMO payload:
    // gen_info=0x00, flags=0x40 (tone_map_enabled), baseline=23004 (2.3004 stops ≈ 1000/203),
    // hdr_flags=0x80 (rwtm=1).
    let rwtmo_bytes: [u8; 5] = [0x00, 0x40, 0x59, 0xDC, 0x80];
    let meta = Metadata::from_st2094_50_bytes(&rwtmo_bytes).unwrap();
    assert!(meta.uses_reference_white_tone_mapping());
    assert_eq!(
        meta.chromaticities().to_primaries(),
        Some(Primaries::Bt2020)
    );
    assert!((meta.baseline_hdr_headroom() - 2.3004).abs() < 1e-6);
    assert_eq!(meta.to_st2094_50_bytes().unwrap(), rwtmo_bytes);

    // At SDR (0 stops): y_white = 0.5 (for baseline >= log2(1000/203)), so input [1, 1, 1]
    // maps to 0.5 and input [exp2(2.3004), ...] maps to 1.0.
    let sdr = meta.compile(0.0);
    let mid = sdr.map_rgb([1.0, 1.0, 1.0]);
    assert!((mid[0] - 0.5).abs() < 1e-3, "white={mid:?}");
    let peak_in = exp2f(2.3004);
    let peak_out = sdr.map_rgb([peak_in, peak_in, peak_in]);
    assert!((peak_out[0] - 1.0).abs() < 1e-3, "peak={peak_out:?}");

    // Fixed 1-alternate PCHIP payload (2.0 stops -> 0.0 stops, Display P3, MaxRgb, 2 points):
    // x = [1.0, 4.0], y = [0.0, -2.0] -> linear log2 gain from 0 to -2.
    let pchip_bytes: [u8; 17] = [
        0x00, // gen_info
        0x40, // flags: tone_map_enabled
        0x4E, 0x20, // baseline = 20000 (2.0)
        0x14, // num_alts=1, chrom=1 (DisplayP3)
        0x00, 0x00, // alt_headroom = 0.0
        0x00, // MaxRgb
        0x0C, // last_idx=1 (2 pts), pchip=1
        0x03, 0xE8, 0x0F, 0xA0, // x = [1000, 4000] -> [1.0, 4.0]
        0x00, 0x00, 0x4E, 0x20, // y_mag = [0, 20000] -> [0.0, -2.0]
    ];
    let p_meta = Metadata::from_st2094_50_bytes(&pchip_bytes).unwrap();
    assert_eq!(p_meta.chromaticities(), Chromaticities::DisplayP3);
    assert_eq!(
        p_meta.chromaticities().to_primaries(),
        Some(Primaries::DisplayP3)
    );
    assert_eq!(p_meta.to_st2094_50_bytes().unwrap(), pchip_bytes);
    let p_tm = p_meta.compile(0.0);
    // At x=2.5 (midpoint of linear segment): log2_gain = -1.0 -> gain = 0.5 -> out = 1.25.
    let out = p_tm.map_rgb([2.5, 1.25, 0.5]);
    assert!((out[0] - 1.25).abs() < 1e-4, "out={out:?}");
    assert!((out[1] - 0.625).abs() < 1e-4, "out={out:?}");
    assert!((out[2] - 0.25).abs() < 1e-4, "out={out:?}");
}

#[test]
fn near_equal_rwtmo_headroom_never_panics_in_debug() {
    // Reproducer from lcms#29 review M4: near-equal CRWL & MDCV produces h_base ~ 1e-6,
    // which previously collapsed synthesized RWTMO knots and tripped debug_assert.
    let dw = DiffuseWhite::new_or_panic(1000.0);
    for step in 0u32..80 {
        let peak = f32::from_bits(1000.0f32.to_bits() + step);
        let rwtmo = Rwtmo::from_nits(Nits::new_positive_or_panic(peak), dw, 0.0).unwrap();
        let out = rwtmo.map_rgb([0.5, 0.5, 0.5]);
        assert!(out.iter().all(|v| v.is_finite()));
    }
    let tiny = Metadata::reference_white_tone_map(1e-6).unwrap();
    assert!(tiny.alternates().is_empty());
}

#[test]
fn wire_rejects_control_point_x_quantization_collision_and_degenerate_custom_chrom() {
    // Reproducer from lcms#29 review S6: x=1.0 and x=1.0004 both quantize to 1000 with different y.
    let curve = GainCurve::new(vec![
        ControlPoint::new(1.0, -0.1, 0.0),
        ControlPoint::new(1.0004, -0.5, 0.0),
    ])
    .unwrap();
    let meta = Metadata::new(
        2.0,
        Chromaticities::Bt2020,
        vec![Alternate::new(0.0, ComponentMixing::max_rgb(), curve)],
    )
    .unwrap();
    let err = meta.to_st2094_50_bytes().unwrap_err();
    assert_eq!(*err.error(), Error::QuantizationCollision);

    // Barely-inside white point that collapses onto the triangle edge after 1/50_000 rounding.
    let curve_ok = GainCurve::from_pchip_points(&[(1.0, 0.0), (4.0, -2.0)]).unwrap();
    let edge_chrom = Chromaticities::Custom([
        0.64, 0.33, // R
        0.30, 0.60, // G
        0.15, 0.06, // B
        0.30, 0.599_995, // white point barely inside R-G-B, rounds onto G vertex (0.30, 0.60)
    ]);
    let meta_chrom = Metadata::new(
        2.0,
        edge_chrom,
        vec![Alternate::new(0.0, ComponentMixing::max_rgb(), curve_ok)],
    )
    .unwrap();
    let err_chrom = meta_chrom.to_st2094_50_bytes().unwrap_err();
    assert_eq!(*err_chrom.error(), Error::InvalidChromaticities);
}

#[test]
fn wire_compresses_common_mixing_and_curve_params() {
    // 3 alternates sharing mixing AND (pchip, x) -> sets both bits (0x03) and saves 16 bytes (37 vs 53).
    let shared = Metadata::new(
        2.0,
        Chromaticities::Bt2020,
        vec![
            Alternate::new(
                0.0,
                ComponentMixing::max_rgb(),
                GainCurve::from_pchip_points(&[(0.0, 0.0), (1.0, -0.3), (4.0, -2.0)]).unwrap(),
            ),
            Alternate::new(
                1.0,
                ComponentMixing::max_rgb(),
                GainCurve::from_pchip_points(&[(0.0, 0.0), (1.0, -0.1), (4.0, -1.0)]).unwrap(),
            ),
            Alternate::new(
                3.5,
                ComponentMixing::max_rgb(),
                GainCurve::from_pchip_points(&[(0.0, 0.0), (1.0, 0.4), (4.0, 1.2)]).unwrap(),
            ),
        ],
    )
    .unwrap();
    let bytes = shared.to_st2094_50_bytes().unwrap();
    assert_eq!(
        bytes[4] & 0x03,
        0x03,
        "expected common_mixing | common_curve"
    );
    assert_eq!(bytes.len(), 37);
    let rt = Metadata::from_st2094_50_bytes(&bytes).unwrap();
    assert_eq!(rt.alternates().len(), 3);
    for target in [0.0, 0.5, 1.5, 2.75] {
        assert_eq!(
            shared.compile(target).map_rgb([3.0, 1.5, 0.5]),
            rt.compile(target).map_rgb([3.0, 1.5, 0.5])
        );
    }

    // Proportional custom weights compress via common_mixing (bit 1) even when curve X differs (bit 0 = 0).
    let prop = Metadata::new(
        2.0,
        Chromaticities::DisplayP3,
        vec![
            Alternate::new(
                0.0,
                ComponentMixing::custom(0.2, 0.4, 0.0, 0.0, 0.0, 0.0).unwrap(),
                GainCurve::from_pchip_points(&[(0.0, 0.0), (4.0, -2.0)]).unwrap(),
            ),
            Alternate::new(
                1.0,
                ComponentMixing::custom(0.5, 1.0, 0.0, 0.0, 0.0, 0.0).unwrap(),
                GainCurve::from_pchip_points(&[(0.0, 0.0), (2.0, -0.5), (4.0, -1.0)]).unwrap(),
            ),
        ],
    )
    .unwrap();
    let pbytes = prop.to_st2094_50_bytes().unwrap();
    assert_eq!(pbytes[4] & 0x03, 0x02, "expected common_mixing only");
    let prt = Metadata::from_st2094_50_bytes(&pbytes).unwrap();
    assert_eq!(
        prt.alternates()[0].mixing.normalized_weights(),
        prt.alternates()[1].mixing.normalized_weights()
    );
}
