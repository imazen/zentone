//! Scalar-vs-SIMD benchmarks for tone mapping kernels and end-to-end
//! `zenpixels-convert` PQ -> sRGB8 pipelines.
//!
//! Three sections:
//!
//! 1. **Curve `map_strip_simd` overrides** — compares the per-pixel
//!    `for px { *px = self.map_rgb(*px); }` default against each curve's
//!    SIMD override directly on linear HDR RGB strips (`bt2408`, `bt2446b`,
//!    `bt2446c`, `filmic`, `aces2`).
//! 2. **End-to-end `zenpixels-convert::RowPlan` PQ -> sRGB8** — benchmarks
//!    `Bt2408Tonemapper` plugged into `zenpixels_convert::RowPlan` via
//!    `ConvertPolicy::display_sdr(...).with_tone_mapper(...)`.
//! 3. **Per-channel `ToneMapCurve::map_row` kernels** — Narkowicz, Hable,
//!    ACES AP1, AgX SIMD row kernels vs per-pixel scalar loops.
//!
//! Run: `cargo bench --bench pipeline_bench --features experimental`

use std::sync::Arc;

use zenbench::prelude::*;
use zenpixels::{DiffuseWhite, Nits, PixelFormat};
use zenpixels_convert::{ConvertPolicy, RowPlan};

use zentone::experimental::{Aces2Config, Aces2OutputTransform, Chromaticities};
use zentone::{AgxLook, Bt2408, Bt2446B, Bt2446C, FilmicSpline, ToneMap, ToneMapCurve};

const WIDTHS: [usize; 3] = [256, 1024, 4096];

/// Linear HDR strip with highlights above 1.0 (diffuse white = 1.0).
fn synth_linear_hdr_strip(width: usize) -> Vec<[f32; 3]> {
    (0..width)
        .map(|i| {
            let t = i as f32 / width as f32;
            [t * 4.0, (1.0 - t) * 3.5, t * t * 2.0]
        })
        .collect()
}

/// PQ-encoded RGB u16 bytes for end-to-end `RowPlan` benchmarking.
fn synth_pq_rgb16_bytes(width: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(width * 6);
    for i in 0..width {
        let t = i as f32 / width as f32;
        let px = [0.05 + t * 0.85, 0.1 + (1.0 - t) * 0.7, 0.2 + t * t * 0.6];
        for c in px {
            let q = (c.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
            bytes.extend_from_slice(&q.to_ne_bytes());
        }
    }
    bytes
}

/// Flat row buffer (interleaved f32) for `ToneMapCurve::map_row`.
fn synth_linear_flat(width: usize) -> Vec<f32> {
    let mut row = Vec::with_capacity(width * 3);
    for i in 0..width {
        let t = i as f32 / width as f32;
        row.push(t * 4.0);
        row.push((1.0 - t) * 3.5);
        row.push(t * t * 2.0);
    }
    row
}

struct ScalarFallback<T: ToneMap>(T);
impl<T: ToneMap> ToneMap for ScalarFallback<T> {
    fn map_rgb(&self, rgb: [f32; 3]) -> [f32; 3] {
        self.0.map_rgb(rgb)
    }
}

fn bench_curve_map_strip_pair<T, F>(g: &mut BenchGroup, name: &str, mk: F, width: usize)
where
    T: ToneMap + Send + Sync + 'static,
    F: Fn() -> T,
{
    let src_a = synth_linear_hdr_strip(width);
    let src_b = src_a.clone();
    let scalar = ScalarFallback(mk());
    let mut buf_a = src_a.clone();
    g.bench(format!("{name}_w{width}_scalar"), move |b| {
        b.iter(|| {
            buf_a.copy_from_slice(&src_a);
            scalar.map_strip(black_box(&mut buf_a));
            black_box(&buf_a);
        });
    });

    let curve = mk();
    let mut buf_b = src_b.clone();
    g.bench(format!("{name}_w{width}_simd"), move |b| {
        b.iter(|| {
            buf_b.copy_from_slice(&src_b);
            curve.map_strip(black_box(&mut buf_b));
            black_box(&buf_b);
        });
    });
}

fn bench_pr4_curves(suite: &mut Suite) {
    let n = Nits::new_positive_or_panic;
    suite.group("pr4_bt2408", |g| {
        for &w in &WIDTHS {
            g.throughput(Throughput::Elements(w as u64));
            bench_curve_map_strip_pair(g, "bt2408", move || Bt2408::new(n(4000.0), n(1000.0)), w);
        }
    });
    suite.group("pr4_bt2446b", |g| {
        for &w in &WIDTHS {
            g.throughput(Throughput::Elements(w as u64));
            bench_curve_map_strip_pair(g, "bt2446b", move || Bt2446B::new(n(1000.0), n(203.0)), w);
        }
    });
    suite.group("pr4_bt2446c", |g| {
        for &w in &WIDTHS {
            g.throughput(Throughput::Elements(w as u64));
            bench_curve_map_strip_pair(g, "bt2446c", move || Bt2446C::new(n(1000.0), n(203.0)), w);
        }
    });
    suite.group("pr4_filmic", |g| {
        for &w in &WIDTHS {
            g.throughput(Throughput::Elements(w as u64));
            bench_curve_map_strip_pair(
                g,
                "filmic",
                move || FilmicSpline::for_hdr_peak(n(1000.0)),
                w,
            );
        }
    });
}

fn bench_aces2(suite: &mut Suite) {
    suite.group("aces2_sdr_rec709", |g| {
        for &w in &WIDTHS {
            g.throughput(Throughput::Elements(w as u64));
            bench_curve_map_strip_pair(
                g,
                "aces2_100nit_rec709",
                || Aces2OutputTransform::new(Aces2Config::default()).unwrap(),
                w,
            );
        }
    });
    suite.group("aces2_hdr_rec2020", |g| {
        for &w in &WIDTHS {
            g.throughput(Throughput::Elements(w as u64));
            bench_curve_map_strip_pair(
                g,
                "aces2_1000nit_rec2020",
                || {
                    Aces2OutputTransform::new(Aces2Config {
                        peak_luminance: 1000.0,
                        limiting_primaries: Chromaticities::REC2020,
                    })
                    .unwrap()
                },
                w,
            );
        }
    });
}

fn bench_e2e_pq_to_srgb8(suite: &mut Suite) {
    suite.group("e2e_pq_to_srgb8", |g| {
        let w = 1024;
        g.throughput(Throughput::Elements(w as u64));

        let src_fmt = PixelFormat::RGB16_BT2100_PQ;
        let dst_fmt = PixelFormat::RGB8_SRGB;
        let peak = Some(Nits::new_positive_or_panic(4000.0));

        let policy =
            ConvertPolicy::display_sdr(DiffuseWhite::BT2408, Nits::new_positive_or_panic(203.0))
                .with_tone_mapper(Arc::new(Bt2408::new(
                    Nits::new_positive_or_panic(4000.0),
                    Nits::new_positive_or_panic(203.0),
                )));

        let plan = RowPlan::build(src_fmt, dst_fmt, &policy, peak).expect("RowPlan::build");
        let pq_bytes = synth_pq_rgb16_bytes(w);
        let mut out_bytes = vec![0u8; w * 3];

        g.bench("rowplan_pq_to_srgb8_w1024", move |b| {
            b.iter(|| {
                plan.convert_row(black_box(&pq_bytes), black_box(&mut out_bytes), w as u32)
                    .expect("convert_row");
                black_box(&out_bytes);
            });
        });
    });
}

fn pr1_scalar_loop(name: &str, row: &mut [f32]) {
    match name {
        "narkowicz" => {
            for v in row.iter_mut() {
                *v = zentone::curves::filmic_narkowicz(*v);
            }
        }
        "hable" => {
            for v in row.iter_mut() {
                *v = zentone::curves::hable_filmic(*v);
            }
        }
        "aces_ap1" => {
            for c in row.as_chunks_mut::<3>().0 {
                let o = zentone::curves::aces_ap1([c[0], c[1], c[2]]);
                c[0] = o[0];
                c[1] = o[1];
                c[2] = o[2];
            }
        }
        "agx" => {
            for c in row.as_chunks_mut::<3>().0 {
                let o = zentone::curves::agx_tonemap([c[0], c[1], c[2]], AgxLook::Default);
                c[0] = o[0];
                c[1] = o[1];
                c[2] = o[2];
            }
        }
        _ => unreachable!(),
    }
}

fn bench_pr1_curve(suite: &mut Suite, group: &str, name: &str, curve: ToneMapCurve) {
    suite.group(group, |g| {
        let w = 1024;
        g.throughput(Throughput::Elements(w as u64));

        let src = synth_linear_flat(w);
        let scalar_name = format!("{name}_w1024_scalar");
        let simd_name = format!("{name}_w1024_simd");

        let src_s = src.clone();
        let n_scalar = String::from(name);
        g.bench(scalar_name, move |b| {
            let src_inner = src_s.clone();
            b.with_input(move || src_inner.clone()).run(|mut row| {
                pr1_scalar_loop(&n_scalar, &mut row);
                row
            });
        });

        let src_v = src;
        g.bench(simd_name, move |b| {
            let src_inner = src_v.clone();
            b.with_input(move || src_inner.clone()).run(|mut row| {
                curve.map_row(&mut row, 3);
                row
            });
        });
    });
}

fn bench_pr1_curves(suite: &mut Suite) {
    bench_pr1_curve(suite, "pr1_narkowicz", "narkowicz", ToneMapCurve::Narkowicz);
    bench_pr1_curve(suite, "pr1_hable", "hable", ToneMapCurve::HableFilmic);
    bench_pr1_curve(suite, "pr1_aces_ap1", "aces_ap1", ToneMapCurve::AcesAp1);
    bench_pr1_curve(suite, "pr1_agx", "agx", ToneMapCurve::Agx(AgxLook::Default));
}

zenbench::main!(
    bench_pr4_curves,
    bench_aces2,
    bench_e2e_pq_to_srgb8,
    bench_pr1_curves
);
