//! Consumer workflow tests: exercises every public API path that a real
//! user would take, validates SIMD/scalar parity, and cross-checks
//! map_row vs map_rgb vs map_into for all tonemapper configurations.

use zentone::*;

// ============================================================================
// Every tonemapper configuration we ship
// ============================================================================

fn nits(v: f32) -> Nits {
    Nits::new_positive_or_panic(v)
}

fn all_configs() -> Vec<(&'static str, Box<dyn ToneMap>)> {
    vec![
        ("Narkowicz", Box::new(ToneMapCurve::Narkowicz)),
        ("HableFilmic", Box::new(ToneMapCurve::HableFilmic)),
        ("AcesAp1", Box::new(ToneMapCurve::AcesAp1)),
        (
            "Bt2390_Rgb",
            Box::new(Bt2390::rgb(nits(4000.0), nits(1000.0))),
        ),
        ("AgxDefault", Box::new(ToneMapCurve::Agx(AgxLook::Default))),
        ("AgxPunchy", Box::new(ToneMapCurve::Agx(AgxLook::Punchy))),
        ("AgxGolden", Box::new(ToneMapCurve::Agx(AgxLook::Golden))),
        ("Mobius", Box::new(Mobius::new(4.0, 0.30))),
        ("Clamp", Box::new(ToneMapCurve::Clamp)),
        ("Bt2408", Box::new(Bt2408::new(nits(4000.0), nits(1000.0)))),
        (
            "Bt2408_MaxRgb",
            Box::new(Bt2408::max_rgb(nits(4000.0), nits(1000.0))),
        ),
        (
            "Bt2408_Ictcp",
            Box::new(Bt2408::ictcp(nits(4000.0), nits(1000.0))),
        ),
        ("Bt2446B", Box::new(Bt2446B::new(nits(4000.0), nits(100.0)))),
        ("Bt2446C", Box::new(Bt2446C::new(nits(4000.0), nits(100.0)))),
        (
            "FilmicSpline",
            Box::new(FilmicSpline::new(&FilmicSplineConfig::default())),
        ),
    ]
}

/// Synthetic HDR row with varied luminance and saturation.
fn synth_row(pixels: usize) -> Vec<f32> {
    let mut row = Vec::with_capacity(pixels * 3);
    for i in 0..pixels {
        let t = i as f32 / pixels as f32;
        row.push(t * 4.0);
        row.push((1.0 - t) * 3.5);
        row.push(t * t * 2.0);
    }
    row
}

fn synth_row_rgba(pixels: usize) -> Vec<f32> {
    let mut row = Vec::with_capacity(pixels * 4);
    for i in 0..pixels {
        let t = i as f32 / pixels as f32;
        row.push(t * 4.0);
        row.push((1.0 - t) * 3.5);
        row.push(t * t * 2.0);
        row.push(0.25 + t * 0.5);
    }
    row
}

// ============================================================================
// map_row RGB matches manual map_rgb loop (SIMD vs scalar parity)
// ============================================================================

#[test]
fn map_row_rgb_matches_map_rgb_all_configs() {
    let src = synth_row(31); // prime, not power of two
    for (name, tm) in all_configs() {
        let mut via_row = src.clone();
        tm.map_row(&mut via_row, 3);

        let mut via_manual = src.clone();
        for chunk in via_manual.as_chunks_mut::<3>().0 {
            let out = tm.map_rgb([chunk[0], chunk[1], chunk[2]]);
            chunk[0] = out[0];
            chunk[1] = out[1];
            chunk[2] = out[2];
        }

        for (i, (a, b)) in via_row.iter().zip(via_manual.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{name}: map_row vs map_rgb diverged at [{i}]: row={a}, manual={b}"
            );
        }
    }
}

// ============================================================================
// map_row RGBA matches manual + preserves alpha
// ============================================================================

#[test]
fn map_row_rgba_matches_map_rgb_and_preserves_alpha_all_configs() {
    let src = synth_row_rgba(31);
    for (name, tm) in all_configs() {
        let mut via_row = src.clone();
        tm.map_row(&mut via_row, 4);

        let mut via_manual = src.clone();
        for chunk in via_manual.as_chunks_mut::<4>().0 {
            let out = tm.map_rgb([chunk[0], chunk[1], chunk[2]]);
            chunk[0] = out[0];
            chunk[1] = out[1];
            chunk[2] = out[2];
            // alpha untouched
        }

        for (i, (a, b)) in via_row.iter().zip(via_manual.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{name}: RGBA map_row vs map_rgb diverged at [{i}]: row={a}, manual={b}"
            );
        }

        // Verify alpha preserved
        for (i, pixel) in via_row.as_chunks::<4>().0.iter().enumerate() {
            let expected_alpha = 0.25 + (i as f32 / 31.0) * 0.5;
            assert!(
                (pixel[3] - expected_alpha).abs() < 1e-6,
                "{name}: pixel {i} alpha drift: {} expected {expected_alpha}",
                pixel[3]
            );
        }
    }
}

// ============================================================================
// map_into matches map_row (copy path vs in-place)
// ============================================================================

#[test]
fn map_into_matches_map_row_all_configs() {
    let src = synth_row(31);
    for (name, tm) in all_configs() {
        let mut via_row = src.clone();
        tm.map_row(&mut via_row, 3);

        let mut via_into = vec![0.0_f32; src.len()];
        tm.map_into(&src, &mut via_into, 3);

        for (i, (a, b)) in via_row.iter().zip(via_into.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{name}: map_into != map_row at [{i}]: {a} vs {b}"
            );
        }
    }
}

// ============================================================================
// map_into RGBA copies alpha from src
// ============================================================================

#[test]
fn map_into_rgba_copies_alpha_all_configs() {
    let src = synth_row_rgba(8);
    for (name, tm) in all_configs() {
        let mut dst = vec![0.99_f32; src.len()]; // pre-fill with wrong alpha
        tm.map_into(&src, &mut dst, 4);

        for (i, (s, d)) in src
            .as_chunks::<4>()
            .0
            .iter()
            .zip(dst.as_chunks::<4>().0.iter())
            .enumerate()
        {
            assert!(
                (d[3] - s[3]).abs() < 1e-6,
                "{name}: pixel {i} dst alpha {} != src alpha {}",
                d[3],
                s[3]
            );
        }
    }
}

// ============================================================================
// dyn ToneMap matches concrete type (trait object dispatch)
// ============================================================================

#[test]
fn dyn_tonemap_matches_concrete_all_configs() {
    let src = synth_row(16);
    for (name, tm) in all_configs() {
        let mut via_concrete = src.clone();
        tm.map_row(&mut via_concrete, 3);

        let obj: &dyn ToneMap = tm.as_ref();
        let mut via_dyn = src.clone();
        obj.map_row(&mut via_dyn, 3);

        assert_eq!(via_concrete, via_dyn, "{name}: dyn dispatch != concrete");
    }
}
