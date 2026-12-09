//! Parity between strip-form SIMD curve kernels (`ToneMap::map_strip_simd`)
//! and their per-pixel `ToneMap::map_rgb` scalar references across greys,
//! primaries, mixed colors, HDR magnitudes up to ~10×, and arbitrary strip
//! lengths (exercising both SIMD body and scalar tail).

use zentone::{Bt2408Tonemapper, Bt2446B, Bt2446C, CompiledFilmicSpline, FilmicSplineConfig};

fn property_inputs() -> Vec<[f32; 3]> {
    let mut v = Vec::new();
    for g in [0.0_f32, 0.001, 0.05, 0.18, 0.5, 0.75, 1.0, 2.0, 5.0, 10.0] {
        v.push([g, g, g]);
    }
    for prim in [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 1.0],
        [1.0, 0.0, 1.0],
    ] {
        v.push(prim);
    }
    for &c in &[
        [0.5, 0.3, 0.8],
        [0.2, 0.7, 0.4],
        [0.9, 0.1, 0.05],
        [0.04, 0.55, 0.95],
        [0.18, 0.18, 0.18],
        [0.7, 0.7, 0.2],
        [1.3_f32, 0.7, 0.9],
        [0.05, 1.5, 0.1],
        [-0.02, 0.6, 0.8],
        [3.0, 1.0, 0.5],
        [10.0, 0.5, 0.05],
        [0.5, 9.5, 1.2],
    ] {
        v.push(c);
    }
    v
}

fn property_strip() -> Vec<[f32; 3]> {
    let base = property_inputs();
    let mut row = Vec::with_capacity(base.len() * 5 + 7);
    for _ in 0..5 {
        row.extend_from_slice(&base);
    }
    row.truncate(row.len() - 3);
    row
}

fn random_strip(n: usize, seed: u64) -> Vec<[f32; 3]> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut next_u32 = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) & 0xFFFF_FFFF) as u32
    };
    let mut next_f01 = || (next_u32() as f32) / (u32::MAX as f32);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let scale = if next_f01() < 0.5 { 1.0 } else { 10.0 };
        let r = next_f01() * scale - 0.05;
        let g = next_f01() * scale - 0.05;
        let b = next_f01() * scale - 0.05;
        out.push([r, g, b]);
    }
    out
}

fn check_strip_vs_per_pixel<T: zentone::ToneMap + ?Sized>(tm: &T, abs_tol: f32) -> (usize, f32) {
    let mut max_err = 0.0_f32;
    let mut cases = 0;
    let mut strips = vec![property_strip()];
    for &n in &[1_usize, 7, 8, 17, 64, 257, 1024] {
        strips.push(random_strip(n, n as u64 * 0x1234_5678));
    }
    for strip in &strips {
        let mut via_simd = strip.clone();
        tm.map_strip_simd(&mut via_simd);
        for (i, px_in) in strip.iter().enumerate() {
            let expected = tm.map_rgb(*px_in);
            for c in 0..3 {
                let mag = expected[c].abs().max(via_simd[i][c].abs()).max(1.0);
                let tol = abs_tol * mag;
                let err = (via_simd[i][c] - expected[c]).abs();
                max_err = max_err.max(err);
                assert!(
                    err < tol,
                    "strip[{i},{c}] in={px_in:?}: simd={} ref={} err={err:.3e} tol={tol:.3e}",
                    via_simd[i][c],
                    expected[c]
                );
                cases += 1;
            }
        }
    }
    (cases, max_err)
}

#[test]
fn bt2408_strip_simd_matches_per_pixel() {
    let curves = [
        Bt2408Tonemapper::new(4000.0, 1000.0),
        Bt2408Tonemapper::new(1000.0, 203.0),
        Bt2408Tonemapper::max_rgb(4000.0, 1000.0),
        Bt2408Tonemapper::max_rgb(1000.0, 203.0),
        Bt2408Tonemapper::ictcp(4000.0, 1000.0),
        Bt2408Tonemapper::ictcp(1000.0, 203.0),
        Bt2408Tonemapper::ictcp(500.0, 1000.0),
        Bt2408Tonemapper::rgb(1000.0, 203.0),
        Bt2408Tonemapper::new(500.0, 1000.0),
    ];
    for tm in &curves {
        check_strip_vs_per_pixel(tm, 1e-4);
    }
}

#[test]
fn bt2446b_strip_simd_matches_per_pixel() {
    for tm in &[Bt2446B::new(1000.0, 100.0), Bt2446B::new(4000.0, 100.0)] {
        check_strip_vs_per_pixel(tm, 1e-5);
    }
}

#[test]
fn bt2446c_strip_simd_matches_per_pixel() {
    let curves = [
        Bt2446C::new(1000.0, 100.0),
        Bt2446C::with_params(1000.0, 100.0, 0.83802, 15.09968, 0.74204, 78.99439, 0.1),
    ];
    for tm in &curves {
        check_strip_vs_per_pixel(tm, 1e-5);
    }
}

#[test]
fn filmic_spline_strip_simd_matches_per_pixel() {
    let mut cfg_dt = FilmicSplineConfig::default();
    cfg_dt.output_power = 4.0;
    cfg_dt.latitude = 0.01;
    cfg_dt.white_point_source = 4.0;
    cfg_dt.contrast = 1.0;
    let mut cfg_sat = FilmicSplineConfig::default();
    cfg_sat.saturation = 50.0;
    for cfg in &[FilmicSplineConfig::default(), cfg_dt, cfg_sat] {
        let tm = CompiledFilmicSpline::new(cfg);
        check_strip_vs_per_pixel(&tm, 5e-5);
    }
}

#[test]
fn tone_map_curve_strip_simd_matches_per_pixel_loop() {
    use zentone::{AgxLook, ToneMapCurve};
    for tm in [
        ToneMapCurve::Narkowicz,
        ToneMapCurve::HableFilmic,
        ToneMapCurve::AcesAp1,
        ToneMapCurve::Agx(AgxLook::Default),
        ToneMapCurve::Bt2390 {
            source_peak: 4.0,
            target_peak: 1.0,
        },
        ToneMapCurve::Mobius {
            source_peak: 4.0,
            knee: 0.30,
        },
        ToneMapCurve::Clamp,
    ] {
        let tol = if matches!(tm, ToneMapCurve::Agx(_)) {
            2e-4
        } else {
            1e-5
        };
        check_strip_vs_per_pixel(&tm, tol);
    }
}
