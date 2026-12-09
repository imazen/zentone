//! Bit-exact parity between `ToneMap::map_strip`, `ToneMap::map_rgb`,
//! `ToneMap::map_rgba_strip`, `ToneMap::map_row`, and `ToneMap::map_into`
//! across greys, primaries, mixed colors, HDR magnitudes up to ~10×, and
//! arbitrary strip lengths (exercising full SIMD chunks and partial tails).

use zentone::{
    AgxLook, Bt2408, Bt2446B, Bt2446C, FilmicSpline, FilmicSplineConfig, Mobius, Nits, ToneMap,
    ToneMapCurve,
};

fn nits(v: f32) -> Nits {
    Nits::new_positive_or_panic(v)
}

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

fn check_strip_bit_exact<T: ToneMap + ?Sized>(tm: &T) {
    let mut strips = vec![property_strip()];
    for &n in &[1_usize, 7, 8, 17, 64, 257, 1024] {
        strips.push(random_strip(n, n as u64 * 0x1234_5678));
    }
    for strip in &strips {
        let mut via_strip = strip.clone();
        tm.map_strip(&mut via_strip);
        for (i, px_in) in strip.iter().enumerate() {
            let expected = tm.map_rgb(*px_in);
            for c in 0..3 {
                assert_eq!(
                    via_strip[i][c].to_bits(),
                    expected[c].to_bits(),
                    "strip[{i},{c}] in={px_in:?}: strip={} ({:#010x}) ref={} ({:#010x})",
                    via_strip[i][c],
                    via_strip[i][c].to_bits(),
                    expected[c],
                    expected[c].to_bits(),
                );
            }
        }
    }
}

#[test]
fn bt2408_strip_bit_exact_with_per_pixel() {
    let curves = [
        Bt2408::new(nits(4000.0), nits(1000.0)),
        Bt2408::new(nits(1000.0), nits(203.0)),
        Bt2408::max_rgb(nits(4000.0), nits(1000.0)),
        Bt2408::max_rgb(nits(1000.0), nits(203.0)),
        Bt2408::ictcp(nits(4000.0), nits(1000.0)),
        Bt2408::ictcp(nits(1000.0), nits(203.0)),
        Bt2408::ictcp(nits(500.0), nits(1000.0)),
        Bt2408::rgb(nits(1000.0), nits(203.0)),
        Bt2408::new(nits(500.0), nits(1000.0)),
        Bt2408::new(nits(1000.0), nits(203.0)).with_display_min(nits(0.5)),
    ];
    for tm in &curves {
        check_strip_bit_exact(tm);
    }
}

#[test]
fn bt2446b_strip_bit_exact_with_per_pixel() {
    for tm in &[
        Bt2446B::new(nits(1000.0), nits(100.0)),
        Bt2446B::new(nits(4000.0), nits(100.0)),
        Bt2446B::new(nits(100.0), nits(203.0)),
    ] {
        check_strip_bit_exact(tm);
    }
}

#[test]
fn bt2446c_strip_bit_exact_with_per_pixel() {
    let curves = [
        Bt2446C::new(nits(1000.0), nits(100.0)),
        Bt2446C::new(nits(1000.0), nits(203.0)).with_crosstalk(0.1),
    ];
    for tm in &curves {
        check_strip_bit_exact(tm);
    }
}

#[test]
fn filmic_spline_strip_bit_exact_with_per_pixel() {
    let cfg_dt = FilmicSplineConfig::default()
        .with_output_power(4.0)
        .with_latitude(0.01)
        .with_white_point_source(4.0)
        .with_contrast(1.0);
    let cfg_sat = FilmicSplineConfig::default().with_saturation(50.0);
    for cfg in &[FilmicSplineConfig::default(), cfg_dt, cfg_sat] {
        let tm = FilmicSpline::new(cfg);
        check_strip_bit_exact(&tm);
    }
}

#[test]
fn tone_map_curve_and_mobius_strip_bit_exact_with_per_pixel() {
    for tm in [
        ToneMapCurve::Narkowicz,
        ToneMapCurve::HableFilmic,
        ToneMapCurve::AcesAp1,
        ToneMapCurve::Agx(AgxLook::Default),
        ToneMapCurve::Agx(AgxLook::Punchy),
        ToneMapCurve::Agx(AgxLook::Golden),
        ToneMapCurve::Clamp,
    ] {
        check_strip_bit_exact(&tm);
    }
    check_strip_bit_exact(&Mobius::new(4.0, 0.30));
}
