//! Accelerated `D_LTM` guidance paths for [`LtmQuality::Balanced`] and [`LtmQuality::Fast`].
//!
//! All operators are pure Rust (`#![forbid(unsafe_code)]`), use the caller's exact frozen
//! Style #0 weights with zero retraining, and are 100% bit-exact across thread counts
//! (`1T == NT`) and across SIMD tiers (`v4x == v3 == neon == wasm128 == scalar`):
//! - **`Balanced`**: Affine pre-commuted `s4/s2` + edge-adaptive `24x128` sparse full-res
//!   `s1` (`T = 0.02`) with INT8 VNNI (`u8 x i8 -> i32`) guidance tails.
//! - **`Fast`**: Native coarse `s4/s2` + half-resolution `s1` with INT8 VNNI tails and
//!   O(1) separable Fast Guided Filter (`r = 2, eps = 1e-3`) edge-preserving upsampling.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use how_far::StopReason;
use whereat::prelude::*;

use crate::config::GuideConcatOrder;
use crate::ltm::{GuidanceBranchWeights, LtmError, LtmWorkspace, StripScratch};
use crate::nn::{
    Conv2dWeights, NnScratch, Tensor, bilinear_resize, conv2d_window_cancellable, interp_coord_pub,
    reflect_index, tanh_inplace,
};
use crate::nn_kernels::{PackedConv3x3I8, bilinear_blend_row, conv3x3_d1_window_i8_cancellable};

/// Edge-contrast threshold for [`crate::config::LtmQuality::Balanced`] sparse full-res `s1`.
pub(crate) const BALANCED_SPARSE_THRESHOLD: f32 = 0.02;

/// Fast Guided Filter box radius for [`crate::config::LtmQuality::Fast`] upsampling.
pub(crate) const FAST_GUIDED_RADIUS: usize = 2;

/// Fast Guided Filter regularization epsilon for [`crate::config::LtmQuality::Fast`] upsampling.
pub(crate) const FAST_GUIDED_EPS: f32 = 1e-3;

/// Pre-quantized `i8` VNNI weights for one guidance branch tail (`conv1..3`).
#[derive(Debug, Clone)]
pub(crate) struct Int8BranchTail {
    pub(crate) conv1: PackedConv3x3I8,
    pub(crate) conv2: PackedConv3x3I8,
    pub(crate) conv3: PackedConv3x3I8,
}

impl Int8BranchTail {
    fn from_branch(b: &GuidanceBranchWeights) -> Self {
        Self {
            conv1: PackedConv3x3I8::from_f32(
                &b.conv1.weight,
                b.conv1.bias.as_deref(),
                b.conv1.c_in,
                b.conv1.c_out,
            ),
            conv2: PackedConv3x3I8::from_f32(
                &b.conv2.weight,
                b.conv2.bias.as_deref(),
                b.conv2.c_in,
                b.conv2.c_out,
            ),
            conv3: PackedConv3x3I8::from_f32(
                &b.conv3.weight,
                b.conv3.bias.as_deref(),
                b.conv3.c_in,
                b.conv3.c_out,
            ),
        }
    }
}

/// Pre-quantized `i8` VNNI guidance branch tails and affine pre-commuted `fuse_conv0` kernels
/// for [`crate::config::LtmQuality::Balanced`] and [`crate::config::LtmQuality::Fast`].
#[derive(Debug, Clone)]
pub(crate) struct Int8GuideWeights {
    pub(crate) s1: Int8BranchTail,
    pub(crate) s2: Int8BranchTail,
    pub(crate) s4: Int8BranchTail,
    pub(crate) fuse_s1: PackedConv3x3I8,
    pub(crate) fuse_s1_half: PackedConv3x3I8,
    pub(crate) fuse_s2: PackedConv3x3I8,
    pub(crate) fuse_s2_exact: PackedConv3x3I8,
    pub(crate) fuse_s4: PackedConv3x3I8,
    pub(crate) fuse_s4_half: PackedConv3x3I8,
}

impl Int8GuideWeights {
    /// Build quantized branch tails and affine bilinear-pullback fuse kernels from already
    /// `conv4`-folded `fuse_conv0`.
    pub(crate) fn build(
        s1: &GuidanceBranchWeights,
        s2: &GuidanceBranchWeights,
        s4: &GuidanceBranchWeights,
        fuse_conv0: &Conv2dWeights,
        concat_order: GuideConcatOrder,
    ) -> Self {
        let (idx_s4, idx_s2, idx_s1) = match concat_order {
            GuideConcatOrder::S4S2S1 => (0, 1, 2),
            GuideConcatOrder::S1S2S4 => (2, 1, 0),
            GuideConcatOrder::S2S1S4 => (2, 0, 1),
        };
        let pack = |c: &Conv2dWeights| {
            PackedConv3x3I8::from_f32(&c.weight, c.bias.as_deref(), c.c_in, c.c_out)
        };
        let f_s4 = extract_pulled_back_3x3(fuse_conv0, idx_s4 * 24, 0.25_f64, false);
        let f_s4_half = extract_pulled_back_3x3(fuse_conv0, idx_s4 * 24, 0.5_f64, false);
        let f_s2 = extract_pulled_back_3x3(fuse_conv0, idx_s2 * 24, 0.5_f64, false);
        let f_s2_exact = extract_pulled_back_3x3(fuse_conv0, idx_s2 * 24, 1.0_f64, false);
        let f_s1 = extract_pulled_back_3x3(fuse_conv0, idx_s1 * 24, 1.0_f64, true);
        let f_s1_half = extract_pulled_back_3x3(fuse_conv0, idx_s1 * 24, 0.5_f64, true);
        Self {
            s1: Int8BranchTail::from_branch(s1),
            s2: Int8BranchTail::from_branch(s2),
            s4: Int8BranchTail::from_branch(s4),
            fuse_s1: pack(&f_s1),
            fuse_s1_half: pack(&f_s1_half),
            fuse_s2: pack(&f_s2),
            fuse_s2_exact: pack(&f_s2_exact),
            fuse_s4: pack(&f_s4),
            fuse_s4_half: pack(&f_s4_half),
        }
    }
}

/// Extract an affine bilinear-pullback `24 -> cout, 3x3` sub-kernel from `fuse_conv0` (`72 -> cout`).
///
/// For a coarse tensor upsampled by factor `s` (`h = 1/s`), applying a `3x3` kernel `W` on the
/// fine grid at coarse nodes equals applying `K_h = (P_h x P_h) W` on the coarse grid, where
/// `P_h` maps offset `-h -> (h, 1-h, 0)`, `0 -> (0, 1, 0)`, `+h -> (0, 1-h, h)`.
fn extract_pulled_back_3x3(
    fuse: &Conv2dWeights,
    c_off: usize,
    h: f64,
    keep_bias: bool,
) -> Conv2dWeights {
    let cout = fuse.c_out;
    let mut weight = vec![0.0_f32; cout * 24 * 9];
    let p = [[h, 0.0, 0.0], [1.0 - h, 1.0, 1.0 - h], [0.0, 0.0, h]];
    for oc in 0..cout {
        for ic in 0..24 {
            let src_base = (oc * 72 + c_off + ic) * 9;
            let dst_base = (oc * 24 + ic) * 9;
            for (my, p_my) in p.iter().enumerate() {
                for (mx, p_mx) in p.iter().enumerate() {
                    let mut sum = 0.0_f64;
                    for (ky, &py) in p_my.iter().enumerate() {
                        if py == 0.0 {
                            continue;
                        }
                        for (kx, &px) in p_mx.iter().enumerate() {
                            if px == 0.0 {
                                continue;
                            }
                            sum += py * px * (fuse.weight[src_base + ky * 3 + kx] as f64);
                        }
                    }
                    weight[dst_base + my * 3 + mx] = sum as f32;
                }
            }
        }
    }
    let bias = if keep_bias { fuse.bias.clone() } else { None };
    Conv2dWeights::build(24, cout, 3, 3, 1, 1, fuse.pad_mode, weight, bias)
}

/// Run `conv1 -> LReLU -> conv2 -> LReLU -> conv3 -> LReLU -> fuse` in L2-resident `24x88`
/// (`+4px` halo = `96 = 3 * 32`) INT8 VNNI tiles across `threads` (`1T == NT` bit-exact).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_branch_tail_i8_tiled(
    ca_out: &Tensor,
    tail: &Int8BranchTail,
    fuse: &PackedConv3x3I8,
    slope: f32,
    out: &mut Tensor,
    threads: usize,
    should_cancel: &mut impl FnMut() -> bool,
) -> Result<(), At<LtmError>> {
    const TILE_H: usize = 24;
    const TILE_W: usize = 88; // 88 + 2*4 halo = 96 = 3 * 32 (exact 2x16 AVX-512 VNNI width)
    const HALO: usize = 4;

    let height = ca_out.h;
    let width = ca_out.w;
    let hw = height * width;
    let c_in = ca_out.c;
    let out_c = fuse.cout;
    out.resize_uninit_zero(out_c, height, width);

    let run_strip = |y0: usize,
                     y1: usize,
                     tile_in: &mut Tensor,
                     strip_a: &mut Tensor,
                     strip_b: &mut Tensor,
                     pin_u32: &mut Vec<u32>,
                     dst_strip: &mut [f32],
                     check: &mut dyn FnMut() -> bool|
     -> Result<(), At<LtmError>> {
        let ty = y1 - y0;
        let dst_hw = ty * width;
        for x0 in (0..width).step_by(TILE_W) {
            if check() {
                return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
            }
            let x1 = (x0 + TILE_W).min(width);
            let tx = x1 - x0;
            let th = ty + 2 * HALO;
            let tw = tx + 2 * HALO;
            tile_in.resize_uninit_zero(c_in, th, tw);
            let tile_hw = th * tw;
            let interior_x = x0 >= HALO && x1 + HALO <= width;
            for ch in 0..c_in {
                let src_plane = &ca_out.data[ch * hw..(ch + 1) * hw];
                let dst_plane = &mut tile_in.data[ch * tile_hw..(ch + 1) * tile_hw];
                for dy in 0..th {
                    let sy = reflect_index(y0 as isize - HALO as isize + dy as isize, height);
                    let srow = &src_plane[sy * width..(sy + 1) * width];
                    let drow = &mut dst_plane[dy * tw..(dy + 1) * tw];
                    if interior_x {
                        drow.copy_from_slice(&srow[x0 - HALO..x1 + HALO]);
                    } else {
                        for (dx, dst_px) in drow.iter_mut().enumerate().take(tw) {
                            let sx =
                                reflect_index(x0 as isize - HALO as isize + dx as isize, width);
                            *dst_px = srow[sx];
                        }
                    }
                }
            }

            let mut c = || check();
            run_i8_tail_4_layers(
                tile_in, th, tw, ty, tail, fuse, slope, strip_a, strip_b, pin_u32, &mut c,
            )?;

            let src_hw = ty * tw;
            for ch in 0..out_c {
                let s_plane = &strip_b.data[ch * src_hw..(ch + 1) * src_hw];
                let d_plane = &mut dst_strip[ch * dst_hw..(ch + 1) * dst_hw];
                for ry in 0..ty {
                    d_plane[ry * width + x0..ry * width + x1]
                        .copy_from_slice(&s_plane[ry * tw + HALO..ry * tw + HALO + tx]);
                }
            }
        }
        Ok(())
    };

    let n_strips = height.div_ceil(TILE_H);
    let workers = threads.min(n_strips).max(1);
    if workers <= 1 {
        let mut tile_in = Tensor::default();
        let mut strip_a = Tensor::default();
        let mut strip_b = Tensor::default();
        let mut pin_u32 = Vec::new();
        let mut dst_strip = vec![0.0_f32; out_c * TILE_H.min(height) * width];
        for strip_idx in 0..n_strips {
            let y0 = strip_idx * TILE_H;
            let y1 = (y0 + TILE_H).min(height);
            let ty = y1 - y0;
            let dst_slice = &mut dst_strip[..out_c * ty * width];
            run_strip(
                y0,
                y1,
                &mut tile_in,
                &mut strip_a,
                &mut strip_b,
                &mut pin_u32,
                dst_slice,
                should_cancel,
            )?;
            let strip_hw = ty * width;
            for ch in 0..out_c {
                out.data[ch * hw + y0 * width..ch * hw + y1 * width]
                    .copy_from_slice(&dst_slice[ch * strip_hw..(ch + 1) * strip_hw]);
            }
        }
        return Ok(());
    }

    let next_strip = AtomicUsize::new(0);
    let cancelled = AtomicBool::new(false);
    let out_mutex = Mutex::new(&mut out.data[..]);

    crate::parallel::scope(|s| {
        for w_idx in 0..workers {
            let next_ref = &next_strip;
            let cancel_ref = &cancelled;
            let out_ref = &out_mutex;
            let run_one = |check_cb: &mut dyn FnMut() -> bool| {
                let mut tile_in = Tensor::default();
                let mut strip_a = Tensor::default();
                let mut strip_b = Tensor::default();
                let mut pin_u32 = Vec::new();
                let mut dst_strip = vec![0.0_f32; out_c * TILE_H.min(height) * width];
                loop {
                    if cancel_ref.load(Ordering::Relaxed) {
                        break;
                    }
                    let strip_idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if strip_idx >= n_strips {
                        break;
                    }
                    let y0 = strip_idx * TILE_H;
                    let y1 = (y0 + TILE_H).min(height);
                    let ty = y1 - y0;
                    let dst_slice = &mut dst_strip[..out_c * ty * width];
                    if run_strip(
                        y0,
                        y1,
                        &mut tile_in,
                        &mut strip_a,
                        &mut strip_b,
                        &mut pin_u32,
                        dst_slice,
                        check_cb,
                    )
                    .is_err()
                    {
                        cancel_ref.store(true, Ordering::Relaxed);
                        break;
                    }
                    let strip_hw = ty * width;
                    let mut out_guard = out_ref
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    for ch in 0..out_c {
                        out_guard[ch * hw + y0 * width..ch * hw + y1 * width]
                            .copy_from_slice(&dst_slice[ch * strip_hw..(ch + 1) * strip_hw]);
                    }
                }
            };
            if w_idx + 1 < workers {
                s.spawn(move || {
                    let mut check = || cancel_ref.load(Ordering::Relaxed);
                    run_one(&mut check);
                });
            } else {
                let mut main_check = || {
                    if cancel_ref.load(Ordering::Relaxed) {
                        return true;
                    }
                    if should_cancel() {
                        cancel_ref.store(true, Ordering::Relaxed);
                        return true;
                    }
                    false
                };
                run_one(&mut main_check);
            }
        }
    });

    if cancelled.load(Ordering::Relaxed) {
        return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
    }
    Ok(())
}

/// Shared 4-layer INT8 VNNI cascade: `conv1 -> LReLU -> conv2 -> LReLU -> conv3 -> LReLU -> fuse`
/// writing `(fuse.cout, ty, tw)` into `strip_b`.
#[allow(clippy::too_many_arguments)]
fn run_i8_tail_4_layers(
    tile_in: &Tensor,
    th: usize,
    tw: usize,
    ty: usize,
    tail: &Int8BranchTail,
    fuse: &PackedConv3x3I8,
    slope: f32,
    strip_a: &mut Tensor,
    strip_b: &mut Tensor,
    pin_u32: &mut Vec<u32>,
    should_cancel: &mut impl FnMut() -> bool,
) -> Result<(), At<LtmError>> {
    strip_a.resize_uninit_zero(tail.conv1.cout, ty + 6, tw);
    if !conv3x3_d1_window_i8_cancellable(
        &tile_in.data,
        th * tw,
        0,
        th,
        1,
        ty + 6,
        tw,
        &tail.conv1,
        Some(slope),
        &mut strip_a.data,
        pin_u32,
        should_cancel,
    ) {
        return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
    }
    strip_b.resize_uninit_zero(tail.conv2.cout, ty + 4, tw);
    if !conv3x3_d1_window_i8_cancellable(
        &strip_a.data,
        (ty + 6) * tw,
        1,
        th,
        2,
        ty + 4,
        tw,
        &tail.conv2,
        Some(slope),
        &mut strip_b.data,
        pin_u32,
        should_cancel,
    ) {
        return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
    }
    strip_a.resize_uninit_zero(tail.conv3.cout, ty + 2, tw);
    if !conv3x3_d1_window_i8_cancellable(
        &strip_b.data,
        (ty + 4) * tw,
        2,
        th,
        3,
        ty + 2,
        tw,
        &tail.conv3,
        Some(slope),
        &mut strip_a.data,
        pin_u32,
        should_cancel,
    ) {
        return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
    }
    strip_b.resize_uninit_zero(fuse.cout, ty, tw);
    if !conv3x3_d1_window_i8_cancellable(
        &strip_a.data,
        (ty + 2) * tw,
        3,
        th,
        4,
        ty,
        tw,
        fuse,
        None,
        &mut strip_b.data,
        pin_u32,
        should_cancel,
    ) {
        return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
    }
    Ok(())
}

/// Edge-adaptive sparse `24x128` tiled INT8 VNNI `s1` tail for [`crate::config::LtmQuality::Balanced`].
///
/// Detail tiles (max local contrast >= `BALANCED_SPARSE_THRESHOLD`) run full-res `s1.conv1..3 + fuse_s1`;
/// smooth tiles run half-res `s1.conv1..3 + fuse_s1_half` + `feat_s2` -> `fuse_conv1 -> Tanh`
/// with seamless bilinear upsampling. Bit-exact across `1T == NT`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_s1_sparse_i8_tiles(
    guide_in: &Tensor,
    i8w: &Int8GuideWeights,
    fuse_conv1: &Conv2dWeights,
    slope: f32,
    align_corners: bool,
    height: usize,
    width: usize,
    ws: &mut LtmWorkspace,
    guide_out: &mut Tensor,
    threads: usize,
    should_cancel: &mut impl FnMut() -> bool,
) -> Result<(), At<LtmError>> {
    const TILE_H: usize = 24;
    const TILE_W: usize = 120; // 120 + 2*4 halo = 128 = 4 * 32 (exact 2x16 AVX-512 VNNI width)

    guide_out.resize_uninit_zero(1, height, width);
    let n_strips = height.div_ceil(TILE_H);
    let h2 = ws.guide_feat_s2.h;
    let w2 = ws.guide_feat_s2.w;
    let x_map: Vec<(usize, usize, f32)> = (0..width)
        .map(|ox| interp_coord_pub(ox, width, w2, align_corners))
        .collect();
    let y_map: Vec<(usize, usize, f32)> = (0..height)
        .map(|oy| interp_coord_pub(oy, height, h2, align_corners))
        .collect();

    if threads <= 1 || n_strips <= 1 {
        for y0 in (0..height).step_by(TILE_H) {
            if should_cancel() {
                return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
            }
            let y1 = (y0 + TILE_H).min(height);
            let out_slice = &mut guide_out.data[y0 * width..y1 * width];
            run_sparse_i8_strip(
                guide_in,
                &ws.buf_b,
                &ws.guide_feat_s2,
                i8w,
                fuse_conv1,
                slope,
                &x_map,
                &y_map,
                height,
                width,
                y0,
                y1,
                TILE_W,
                &mut ws.nn,
                &mut ws.strip_s4,
                &mut ws.strip_a,
                &mut ws.strip_b,
                &mut ws.strip_s2,
                &mut ws.strip_out,
                out_slice,
                should_cancel,
            )?;
        }
        return Ok(());
    }

    let s1_ca = &ws.buf_b;
    let feat_s2 = &ws.guide_feat_s2;
    let workers = threads.min(n_strips);
    if ws.worker_strips.len() < workers {
        ws.worker_strips.resize_with(workers, StripScratch::default);
    }
    let strip_elems = TILE_H * width;
    let queue = Mutex::new(guide_out.data.chunks_mut(strip_elems).enumerate());
    let cancelled = AtomicBool::new(false);
    let x_ref = &x_map[..];
    let y_ref = &y_map[..];

    let run_worker = |scratch: &mut StripScratch,
                      is_main: bool,
                      main_cancel: &mut Option<&mut dyn FnMut() -> bool>| {
        loop {
            if cancelled.load(Ordering::Relaxed) {
                break;
            }
            if is_main
                && let Some(cb) = main_cancel
                && cb()
            {
                cancelled.store(true, Ordering::Relaxed);
                break;
            }
            let next = queue
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .next();
            let Some((strip_idx, out_slice)) = next else {
                break;
            };
            let y0 = strip_idx * TILE_H;
            let y1 = (y0 + TILE_H).min(height);
            let res = if is_main {
                let mut check = || {
                    if cancelled.load(Ordering::Relaxed) {
                        return true;
                    }
                    if let Some(cb) = main_cancel
                        && cb()
                    {
                        cancelled.store(true, Ordering::Relaxed);
                        return true;
                    }
                    false
                };
                run_sparse_i8_strip(
                    guide_in,
                    s1_ca,
                    feat_s2,
                    i8w,
                    fuse_conv1,
                    slope,
                    x_ref,
                    y_ref,
                    height,
                    width,
                    y0,
                    y1,
                    TILE_W,
                    &mut scratch.nn,
                    &mut scratch.strip_s4,
                    &mut scratch.strip_a,
                    &mut scratch.strip_b,
                    &mut scratch.strip_s2,
                    &mut scratch.strip_out,
                    out_slice,
                    &mut check,
                )
            } else {
                let mut check = || cancelled.load(Ordering::Relaxed);
                run_sparse_i8_strip(
                    guide_in,
                    s1_ca,
                    feat_s2,
                    i8w,
                    fuse_conv1,
                    slope,
                    x_ref,
                    y_ref,
                    height,
                    width,
                    y0,
                    y1,
                    TILE_W,
                    &mut scratch.nn,
                    &mut scratch.strip_s4,
                    &mut scratch.strip_a,
                    &mut scratch.strip_b,
                    &mut scratch.strip_s2,
                    &mut scratch.strip_out,
                    out_slice,
                    &mut check,
                )
            };
            if res.is_err() {
                cancelled.store(true, Ordering::Relaxed);
                break;
            }
        }
    };

    let (main_scratch, rest_scratch) = ws.worker_strips[..workers].split_first_mut().unwrap();
    crate::parallel::scope(|s| {
        for w_scratch in rest_scratch.iter_mut() {
            s.spawn(move || {
                let mut none: Option<&mut dyn FnMut() -> bool> = None;
                run_worker(w_scratch, false, &mut none);
            });
        }
        let mut main_cb: Option<&mut dyn FnMut() -> bool> = Some(should_cancel);
        run_worker(main_scratch, true, &mut main_cb);
    });

    if cancelled.load(Ordering::Relaxed) {
        return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_sparse_i8_strip(
    guide_in: &Tensor,
    s1_ca: &Tensor,
    feat_s2: &Tensor,
    i8w: &Int8GuideWeights,
    fuse_conv1: &Conv2dWeights,
    slope: f32,
    x_map: &[(usize, usize, f32)],
    y_map: &[(usize, usize, f32)],
    height: usize,
    width: usize,
    y0: usize,
    y1: usize,
    tile_w: usize,
    nn: &mut NnScratch,
    tile_in: &mut Tensor,
    strip_a: &mut Tensor,
    strip_b: &mut Tensor,
    strip_s2: &mut Tensor,
    strip_out: &mut Tensor,
    out_slice: &mut [f32],
    should_cancel: &mut impl FnMut() -> bool,
) -> Result<(), At<LtmError>> {
    let ty = y1 - y0;
    let hw = height * width;
    let h2 = feat_s2.h;
    let w2 = feat_s2.w;
    let hw2 = h2 * w2;
    let cout = i8w.fuse_s1.cout;
    let mut tmp_row = vec![0.0_f32; w2];
    let mut x_local_map = Vec::with_capacity(tile_w);

    for x0 in (0..width).step_by(tile_w) {
        if should_cancel() {
            return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
        }
        let x1 = (x0 + tile_w).min(width);
        let tx = x1 - x0;

        // Check max local adjacent contrast inside tile + 4-pixel halo.
        let mut is_detail = false;
        let gy0 = y0.saturating_sub(4);
        let gy1 = (y1 + 4).min(height);
        let gx0 = x0.saturating_sub(4);
        let gx1 = (x1 + 4).min(width);
        'scan: for y in gy0..gy1 {
            let row = &guide_in.data[y * width..(y + 1) * width];
            let next_row = if y + 1 < gy1 {
                Some(&guide_in.data[(y + 1) * width..(y + 2) * width])
            } else {
                None
            };
            for x in gx0..gx1 {
                let v = row[x];
                if x + 1 < gx1 && (v - row[x + 1]).abs() >= BALANCED_SPARSE_THRESHOLD {
                    is_detail = true;
                    break 'scan;
                }
                if let Some(nr) = next_row
                    && (v - nr[x]).abs() >= BALANCED_SPARSE_THRESHOLD
                {
                    is_detail = true;
                    break 'scan;
                }
            }
        }

        if is_detail {
            // Full-res detail tile with 4-pixel global reflection halo on all 4 sides.
            let th = ty + 8;
            let tw = tx + 8;
            tile_in.resize_uninit_zero(s1_ca.c, th, tw);
            let tile_hw = th * tw;
            let interior_x = x0 >= 4 && x1 + 4 <= width;
            for ch in 0..s1_ca.c {
                let src_plane = &s1_ca.data[ch * hw..(ch + 1) * hw];
                let dst_plane = &mut tile_in.data[ch * tile_hw..(ch + 1) * tile_hw];
                for dy in 0..th {
                    let sy = reflect_index(y0 as isize - 4 + dy as isize, height);
                    let srow = &src_plane[sy * width..(sy + 1) * width];
                    let drow = &mut dst_plane[dy * tw..(dy + 1) * tw];
                    if interior_x {
                        drow.copy_from_slice(&srow[x0 - 4..x1 + 4]);
                    } else {
                        for (dx, dst_px) in drow.iter_mut().enumerate().take(tw) {
                            let sx = reflect_index(x0 as isize - 4 + dx as isize, width);
                            *dst_px = srow[sx];
                        }
                    }
                }
            }

            run_i8_tail_4_layers(
                tile_in,
                th,
                tw,
                ty,
                &i8w.s1,
                &i8w.fuse_s1,
                slope,
                strip_a,
                strip_b,
                &mut nn.pin_u32,
                should_cancel,
            )?;

            // Crop interior `[4..4+tx]` and add upsampled `feat_s2` + LeakyReLU.
            strip_a.resize_uninit_zero(cout, ty, tx);
            strip_s2.resize_uninit_zero(1, 1, tx);
            let b_hw = ty * tw;
            let a_hw = ty * tx;
            let x_sub = &x_map[x0..x1];
            for ch in 0..cout {
                let s2_plane = &feat_s2.data[ch * hw2..(ch + 1) * hw2];
                let b_plane = &strip_b.data[ch * b_hw..(ch + 1) * b_hw];
                let a_plane = &mut strip_a.data[ch * a_hw..(ch + 1) * a_hw];
                for ry in 0..ty {
                    let (r0, r1, wy) = y_map[y0 + ry];
                    bilinear_blend_row(
                        &mut strip_s2.data,
                        &s2_plane[r0 * w2..(r0 + 1) * w2],
                        &s2_plane[r1 * w2..(r1 + 1) * w2],
                        x_sub,
                        wy,
                        &mut tmp_row,
                    );
                    let b_row = &b_plane[ry * tw + 4..ry * tw + 4 + tx];
                    let a_row = &mut a_plane[ry * tx..(ry + 1) * tx];
                    for dx in 0..tx {
                        let v = b_row[dx] + strip_s2.data[dx];
                        a_row[dx] = if v < 0.0 { v * slope } else { v };
                    }
                }
            }

            if !conv2d_window_cancellable(
                strip_a,
                0,
                ty,
                0..ty,
                fuse_conv1,
                nn,
                strip_out,
                should_cancel,
            ) {
                return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
            }
            tanh_inplace(strip_out);
            for ry in 0..ty {
                out_slice[ry * width + x0..ry * width + x1]
                    .copy_from_slice(&strip_out.data[ry * tx..(ry + 1) * tx]);
            }
        } else {
            // Smooth tile: run s1.conv1..3 + fuse_s1_half at coarse `(H/2, W/2)` bounding box.
            let mut cy_min = h2 - 1;
            let mut cy_max = 0usize;
            for &(r0, r1, _) in &y_map[y0..y1] {
                cy_min = cy_min.min(r0).min(r1);
                cy_max = cy_max.max(r0).max(r1);
            }
            let mut cx_min = w2 - 1;
            let mut cx_max = 0usize;
            for &(c0, c1, _) in &x_map[x0..x1] {
                cx_min = cx_min.min(c0).min(c1);
                cx_max = cx_max.max(c0).max(c1);
            }
            let cty = cy_max - cy_min + 1;
            let ctx = cx_max - cx_min + 1;
            let cth = cty + 8;
            let ctw = ctx + 8;
            tile_in.resize_uninit_zero(s1_ca.c, cth, ctw);
            let c_tile_hw = cth * ctw;

            for ch in 0..s1_ca.c {
                let src_plane = &s1_ca.data[ch * hw..(ch + 1) * hw];
                let dst_plane = &mut tile_in.data[ch * c_tile_hw..(ch + 1) * c_tile_hw];
                for dy in 0..cth {
                    let cy = reflect_index(cy_min as isize - 4 + dy as isize, h2);
                    let fy0 = (cy * 2).min(height - 1);
                    let fy1 = (cy * 2 + 1).min(height - 1);
                    let row0 = &src_plane[fy0 * width..(fy0 + 1) * width];
                    let row1 = &src_plane[fy1 * width..(fy1 + 1) * width];
                    let drow = &mut dst_plane[dy * ctw..(dy + 1) * ctw];
                    for (dx, dst_px) in drow.iter_mut().enumerate().take(ctw) {
                        let cx = reflect_index(cx_min as isize - 4 + dx as isize, w2);
                        let fx0 = (cx * 2).min(width - 1);
                        let fx1 = (cx * 2 + 1).min(width - 1);
                        *dst_px = 0.25 * (row0[fx0] + row0[fx1] + row1[fx0] + row1[fx1]);
                    }
                }
            }

            run_i8_tail_4_layers(
                tile_in,
                cth,
                ctw,
                cty,
                &i8w.s1,
                &i8w.fuse_s1_half,
                slope,
                strip_a,
                strip_b,
                &mut nn.pin_u32,
                should_cancel,
            )?;

            // Crop interior `[4..4+ctx]` and add `feat_s2` directly at coarse coords + LeakyReLU.
            strip_a.resize_uninit_zero(cout, cty, ctx);
            let cb_hw = cty * ctw;
            let ca_hw = cty * ctx;
            for ch in 0..cout {
                let s2_plane = &feat_s2.data[ch * hw2..(ch + 1) * hw2];
                let b_plane = &strip_b.data[ch * cb_hw..(ch + 1) * cb_hw];
                let a_plane = &mut strip_a.data[ch * ca_hw..(ch + 1) * ca_hw];
                for ry in 0..cty {
                    let s2_row = &s2_plane[(cy_min + ry) * w2 + cx_min..];
                    let b_row = &b_plane[ry * ctw + 4..ry * ctw + 4 + ctx];
                    let a_row = &mut a_plane[ry * ctx..(ry + 1) * ctx];
                    for dx in 0..ctx {
                        let v = b_row[dx] + s2_row[dx];
                        a_row[dx] = if v < 0.0 { v * slope } else { v };
                    }
                }
            }

            if !conv2d_window_cancellable(
                strip_a,
                0,
                cty,
                0..cty,
                fuse_conv1,
                nn,
                strip_out,
                should_cancel,
            ) {
                return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
            }
            tanh_inplace(strip_out);

            // Seamless bilinear upsample from coarse `(cty, ctx)` into full-res `(ty, tx)`.
            x_local_map.clear();
            for &(c0, c1, wx) in &x_map[x0..x1] {
                x_local_map.push((c0 - cx_min, c1 - cx_min, wx));
            }
            let mut local_tmp = vec![0.0_f32; ctx];
            for ry in 0..ty {
                let (r0, r1, wy) = y_map[y0 + ry];
                let lr0 = r0 - cy_min;
                let lr1 = r1 - cy_min;
                bilinear_blend_row(
                    &mut out_slice[ry * width + x0..ry * width + x1],
                    &strip_out.data[lr0 * ctx..(lr0 + 1) * ctx],
                    &strip_out.data[lr1 * ctx..(lr1 + 1) * ctx],
                    &x_local_map,
                    wy,
                    &mut local_tmp,
                );
            }
        }
    }
    Ok(())
}

/// Half-resolution (`H/2 x W/2`) tiled INT8 VNNI `s1` tail for [`crate::config::LtmQuality::Fast`].
///
/// Runs `s1.conv1..3 + fuse_s1` at `(H/2, W/2)`, adds same-resolution `feat_s2` (already merged
/// with `s4`), applies `LeakyReLU -> fuse_conv1 -> Tanh`, and writes `(1, H/2, W/2)` to `guide_out_h2`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_s1_half_i8_tail(
    i8w: &Int8GuideWeights,
    fuse_conv1: &Conv2dWeights,
    slope: f32,
    h2: usize,
    w2: usize,
    ws: &mut LtmWorkspace,
    guide_out_h2: &mut Tensor,
    threads: usize,
    should_cancel: &mut impl FnMut() -> bool,
) -> Result<(), At<LtmError>> {
    const TILE_H: usize = 24;
    const TILE_W: usize = 120;

    guide_out_h2.resize_uninit_zero(1, h2, w2);
    let n_strips = h2.div_ceil(TILE_H);
    let cout = i8w.fuse_s1.cout;
    let hw2 = h2 * w2;

    let run_strip = |s1_ca: &Tensor,
                     feat_s2: &Tensor,
                     y0: usize,
                     y1: usize,
                     nn: &mut NnScratch,
                     tile_in: &mut Tensor,
                     strip_a: &mut Tensor,
                     strip_b: &mut Tensor,
                     strip_out: &mut Tensor,
                     out_slice: &mut [f32],
                     check: &mut dyn FnMut() -> bool|
     -> Result<(), At<LtmError>> {
        let ty = y1 - y0;
        for x0 in (0..w2).step_by(TILE_W) {
            if check() {
                return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
            }
            let x1 = (x0 + TILE_W).min(w2);
            let tx = x1 - x0;
            let th = ty + 8;
            let tw = tx + 8;
            tile_in.resize_uninit_zero(s1_ca.c, th, tw);
            let tile_hw = th * tw;
            let interior_x = x0 >= 4 && x1 + 4 <= w2;
            for ch in 0..s1_ca.c {
                let src_plane = &s1_ca.data[ch * hw2..(ch + 1) * hw2];
                let dst_plane = &mut tile_in.data[ch * tile_hw..(ch + 1) * tile_hw];
                for dy in 0..th {
                    let sy = reflect_index(y0 as isize - 4 + dy as isize, h2);
                    let srow = &src_plane[sy * w2..(sy + 1) * w2];
                    let drow = &mut dst_plane[dy * tw..(dy + 1) * tw];
                    if interior_x {
                        drow.copy_from_slice(&srow[x0 - 4..x1 + 4]);
                    } else {
                        for (dx, dst_px) in drow.iter_mut().enumerate().take(tw) {
                            let sx = reflect_index(x0 as isize - 4 + dx as isize, w2);
                            *dst_px = srow[sx];
                        }
                    }
                }
            }

            let mut c = || check();
            run_i8_tail_4_layers(
                tile_in,
                th,
                tw,
                ty,
                &i8w.s1,
                &i8w.fuse_s1,
                slope,
                strip_a,
                strip_b,
                &mut nn.pin_u32,
                &mut c,
            )?;

            strip_a.resize_uninit_zero(cout, ty, tx);
            let b_hw = ty * tw;
            let a_hw = ty * tx;
            for ch in 0..cout {
                let s2_plane = &feat_s2.data[ch * hw2..(ch + 1) * hw2];
                let b_plane = &strip_b.data[ch * b_hw..(ch + 1) * b_hw];
                let a_plane = &mut strip_a.data[ch * a_hw..(ch + 1) * a_hw];
                for ry in 0..ty {
                    let s2_row = &s2_plane[(y0 + ry) * w2 + x0..(y0 + ry) * w2 + x1];
                    let b_row = &b_plane[ry * tw + 4..ry * tw + 4 + tx];
                    let a_row = &mut a_plane[ry * tx..(ry + 1) * tx];
                    for dx in 0..tx {
                        let v = b_row[dx] + s2_row[dx];
                        a_row[dx] = if v < 0.0 { v * slope } else { v };
                    }
                }
            }

            if !conv2d_window_cancellable(strip_a, 0, ty, 0..ty, fuse_conv1, nn, strip_out, &mut c)
            {
                return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
            }
            tanh_inplace(strip_out);
            for ry in 0..ty {
                out_slice[ry * w2 + x0..ry * w2 + x1]
                    .copy_from_slice(&strip_out.data[ry * tx..(ry + 1) * tx]);
            }
        }
        Ok(())
    };

    if threads <= 1 || n_strips <= 1 {
        for y0 in (0..h2).step_by(TILE_H) {
            if should_cancel() {
                return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
            }
            let y1 = (y0 + TILE_H).min(h2);
            run_strip(
                &ws.buf_b,
                &ws.guide_feat_s2,
                y0,
                y1,
                &mut ws.nn,
                &mut ws.strip_s4,
                &mut ws.strip_a,
                &mut ws.strip_b,
                &mut ws.strip_out,
                &mut guide_out_h2.data[y0 * w2..y1 * w2],
                should_cancel,
            )?;
        }
        return Ok(());
    }

    let s1_ca = &ws.buf_b;
    let feat_s2 = &ws.guide_feat_s2;
    let workers = threads.min(n_strips);
    if ws.worker_strips.len() < workers {
        ws.worker_strips.resize_with(workers, StripScratch::default);
    }
    let strip_elems = TILE_H * w2;
    let queue = Mutex::new(guide_out_h2.data.chunks_mut(strip_elems).enumerate());
    let cancelled = AtomicBool::new(false);

    let run_worker = |scratch: &mut StripScratch,
                      is_main: bool,
                      main_cancel: &mut Option<&mut dyn FnMut() -> bool>| {
        loop {
            if cancelled.load(Ordering::Relaxed) {
                break;
            }
            if is_main
                && let Some(cb) = main_cancel
                && cb()
            {
                cancelled.store(true, Ordering::Relaxed);
                break;
            }
            let next = queue
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .next();
            let Some((strip_idx, out_slice)) = next else {
                break;
            };
            let y0 = strip_idx * TILE_H;
            let y1 = (y0 + TILE_H).min(h2);
            let res = if is_main {
                let mut check = || {
                    if cancelled.load(Ordering::Relaxed) {
                        return true;
                    }
                    if let Some(cb) = main_cancel
                        && cb()
                    {
                        cancelled.store(true, Ordering::Relaxed);
                        return true;
                    }
                    false
                };
                run_strip(
                    s1_ca,
                    feat_s2,
                    y0,
                    y1,
                    &mut scratch.nn,
                    &mut scratch.strip_s4,
                    &mut scratch.strip_a,
                    &mut scratch.strip_b,
                    &mut scratch.strip_out,
                    out_slice,
                    &mut check,
                )
            } else {
                let mut check = || cancelled.load(Ordering::Relaxed);
                run_strip(
                    s1_ca,
                    feat_s2,
                    y0,
                    y1,
                    &mut scratch.nn,
                    &mut scratch.strip_s4,
                    &mut scratch.strip_a,
                    &mut scratch.strip_b,
                    &mut scratch.strip_out,
                    out_slice,
                    &mut check,
                )
            };
            if res.is_err() {
                cancelled.store(true, Ordering::Relaxed);
                break;
            }
        }
    };

    let (main_scratch, rest_scratch) = ws.worker_strips[..workers].split_first_mut().unwrap();
    crate::parallel::scope(|s| {
        for w_scratch in rest_scratch.iter_mut() {
            s.spawn(move || {
                let mut none: Option<&mut dyn FnMut() -> bool> = None;
                run_worker(w_scratch, false, &mut none);
            });
        }
        let mut main_cb: Option<&mut dyn FnMut() -> bool> = Some(should_cancel);
        run_worker(main_scratch, true, &mut main_cb);
    });

    if cancelled.load(Ordering::Relaxed) {
        return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
    }
    Ok(())
}

/// Bilinearly upsample pre-fused `s4` `(C, H/4, W/4)` into `(H/2, W/2)` and add in-place to `s2`.
pub(crate) fn merge_s4_into_s2(
    feat_s4: &Tensor,
    feat_s2: &mut Tensor,
    scratch: &mut Tensor,
    align_corners: bool,
    threads: usize,
) {
    let h2 = feat_s2.h;
    let w2 = feat_s2.w;
    let c = feat_s2.c;
    let hw2 = h2 * w2;
    let workers = threads.min(c).max(1);
    if workers <= 1 || hw2 < 4096 {
        bilinear_resize(feat_s4, h2, w2, align_corners, scratch);
        for (dst, &add) in feat_s2.data.iter_mut().zip(scratch.data.iter()) {
            *dst += add;
        }
        return;
    }

    let in_h = feat_s4.h;
    let in_w = feat_s4.w;
    let in_hw = in_h * in_w;
    let x_map: Vec<(usize, usize, f32)> = (0..w2)
        .map(|ox| interp_coord_pub(ox, w2, in_w, align_corners))
        .collect();
    let y_map: Vec<(usize, usize, f32)> = (0..h2)
        .map(|oy| interp_coord_pub(oy, h2, in_h, align_corners))
        .collect();
    let s4_data = &feat_s4.data[..];
    let x_ref = &x_map;
    let y_ref = &y_map;
    let queue = Mutex::new(feat_s2.data.chunks_mut(hw2).enumerate());

    crate::parallel::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                let mut tmp_row = vec![0.0_f32; in_w];
                let mut out_row = vec![0.0_f32; w2];
                while let Some((ch, s2_plane)) = queue
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .next()
                {
                    let s4_plane = &s4_data[ch * in_hw..(ch + 1) * in_hw];
                    for (ry, &(y0, y1, wy)) in y_ref.iter().enumerate() {
                        let row0 = &s4_plane[y0 * in_w..(y0 + 1) * in_w];
                        let row1 = &s4_plane[y1 * in_w..(y1 + 1) * in_w];
                        bilinear_blend_row(&mut out_row, row0, row1, x_ref, wy, &mut tmp_row);
                        let dst_row = &mut s2_plane[ry * w2..(ry + 1) * w2];
                        for (d, &a) in dst_row.iter_mut().zip(out_row.iter()) {
                            *d += a;
                        }
                    }
                }
            });
        }
    });
}

/// Fast Guided Filter upsampling (He et al., TPAMI 2013):
/// fits local linear model `guide_hi ~= a * I_hi + b` at coarse `(H_lo, W_lo)` with
/// box radius `radius` and regularization `eps`, bilinearly upsamples `(mean_a, mean_b)`,
/// and evaluates `clamp(a_hi * I_hi + b_hi, -1, 1)` at full `(H_hi, W_hi)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn guided_upsample_2d(
    guide_in_hi: &Tensor,
    guide_in_lo: &Tensor,
    guide_out_lo: &Tensor,
    radius: usize,
    eps: f32,
    align_corners: bool,
    out_hi: &mut Tensor,
    threads: usize,
) {
    let h_lo = guide_in_lo.h;
    let w_lo = guide_in_lo.w;
    let hw_lo = h_lo * w_lo;
    let i_lo = &guide_in_lo.data;
    let p_lo = &guide_out_lo.data;

    let mut ip = vec![0.0_f32; hw_lo];
    let mut ii = vec![0.0_f32; hw_lo];
    for idx in 0..hw_lo {
        let iv = i_lo[idx];
        ip[idx] = iv * p_lo[idx];
        ii[idx] = iv * iv;
    }

    let mut mean_i = vec![0.0_f32; hw_lo];
    let mut mean_p = vec![0.0_f32; hw_lo];
    let mut mean_ip = vec![0.0_f32; hw_lo];
    let mut mean_ii = vec![0.0_f32; hw_lo];
    let mut tmp = vec![0.0_f32; hw_lo];

    box_mean_2d(i_lo, h_lo, w_lo, radius, &mut tmp, &mut mean_i);
    box_mean_2d(p_lo, h_lo, w_lo, radius, &mut tmp, &mut mean_p);
    box_mean_2d(&ip, h_lo, w_lo, radius, &mut tmp, &mut mean_ip);
    box_mean_2d(&ii, h_lo, w_lo, radius, &mut tmp, &mut mean_ii);

    let mut a_lo = vec![0.0_f32; hw_lo];
    let mut b_lo = vec![0.0_f32; hw_lo];
    for idx in 0..hw_lo {
        let mi = mean_i[idx];
        let mp = mean_p[idx];
        let var_i = (mean_ii[idx] - mi * mi).max(0.0);
        let cov_ip = mean_ip[idx] - mi * mp;
        let a = cov_ip / (var_i + eps);
        a_lo[idx] = a;
        b_lo[idx] = mp - a * mi;
    }

    let mut mean_a = vec![0.0_f32; hw_lo];
    let mut mean_b = vec![0.0_f32; hw_lo];
    box_mean_2d(&a_lo, h_lo, w_lo, radius, &mut tmp, &mut mean_a);
    box_mean_2d(&b_lo, h_lo, w_lo, radius, &mut tmp, &mut mean_b);

    let h_hi = guide_in_hi.h;
    let w_hi = guide_in_hi.w;
    out_hi.resize_uninit_zero(1, h_hi, w_hi);

    let x_map: Vec<(usize, usize, f32)> = (0..w_hi)
        .map(|ox| interp_coord_pub(ox, w_hi, w_lo, align_corners))
        .collect();
    let y_map: Vec<(usize, usize, f32)> = (0..h_hi)
        .map(|oy| interp_coord_pub(oy, h_hi, h_lo, align_corners))
        .collect();

    let workers = threads.min(h_hi).max(1);
    let chunk_rows = h_hi.div_ceil(workers);
    let i_hi = &guide_in_hi.data[..];
    let ma_ref = &mean_a[..];
    let mb_ref = &mean_b[..];
    let x_ref = &x_map[..];
    let y_ref = &y_map[..];

    let process_chunk = |y0: usize, dst_chunk: &mut [f32]| {
        let rows = dst_chunk.len() / w_hi;
        let mut tmp_row = vec![0.0_f32; w_lo];
        let mut a_row = vec![0.0_f32; w_hi];
        let mut b_row = vec![0.0_f32; w_hi];
        for dy in 0..rows {
            let y = y0 + dy;
            let (r0, r1, wy) = y_ref[y];
            bilinear_blend_row(
                &mut a_row,
                &ma_ref[r0 * w_lo..(r0 + 1) * w_lo],
                &ma_ref[r1 * w_lo..(r1 + 1) * w_lo],
                x_ref,
                wy,
                &mut tmp_row,
            );
            bilinear_blend_row(
                &mut b_row,
                &mb_ref[r0 * w_lo..(r0 + 1) * w_lo],
                &mb_ref[r1 * w_lo..(r1 + 1) * w_lo],
                x_ref,
                wy,
                &mut tmp_row,
            );
            let i_row = &i_hi[y * w_hi..(y + 1) * w_hi];
            let out_row = &mut dst_chunk[dy * w_hi..(dy + 1) * w_hi];
            for x in 0..w_hi {
                out_row[x] = (a_row[x] * i_row[x] + b_row[x]).clamp(-1.0, 1.0);
            }
        }
    };

    if workers <= 1 || h_hi < 64 {
        process_chunk(0, &mut out_hi.data);
    } else {
        crate::parallel::scope(|s| {
            for (idx, chunk) in out_hi.data.chunks_mut(chunk_rows * w_hi).enumerate() {
                let y0 = idx * chunk_rows;
                s.spawn(move || process_chunk(y0, chunk));
            }
        });
    }
}

/// Separable O(1)-per-pixel 2D box mean filter with exact clamped-border window counts.
fn box_mean_2d(src: &[f32], h: usize, w: usize, r: usize, tmp: &mut [f32], dst: &mut [f32]) {
    let mut pfx = vec![0.0_f64; w + 1];
    for y in 0..h {
        let srow = &src[y * w..(y + 1) * w];
        let trow = &mut tmp[y * w..(y + 1) * w];
        pfx[0] = 0.0;
        for x in 0..w {
            pfx[x + 1] = pfx[x] + srow[x] as f64;
        }
        for (x, dst_px) in trow.iter_mut().enumerate().take(w) {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r + 1).min(w);
            *dst_px = ((pfx[x1] - pfx[x0]) / ((x1 - x0) as f64)) as f32;
        }
    }
    let mut col_sum = vec![0.0_f64; w];
    for y in 0..h {
        let y0 = y.saturating_sub(r);
        let y1 = (y + r + 1).min(h);
        let inv = 1.0 / ((y1 - y0) as f64);
        if y == 0 {
            col_sum.fill(0.0);
            for yy in y0..y1 {
                let row = &tmp[yy * w..(yy + 1) * w];
                for x in 0..w {
                    col_sum[x] += row[x] as f64;
                }
            }
        } else {
            let prev_y0 = (y - 1).saturating_sub(r);
            let prev_y1 = (y + r).min(h);
            if y0 > prev_y0 {
                let sub_row = &tmp[prev_y0 * w..(prev_y0 + 1) * w];
                for x in 0..w {
                    col_sum[x] -= sub_row[x] as f64;
                }
            }
            if y1 > prev_y1 {
                let add_row = &tmp[prev_y1 * w..(prev_y1 + 1) * w];
                for x in 0..w {
                    col_sum[x] += add_row[x] as f64;
                }
            }
        }
        let drow = &mut dst[y * w..(y + 1) * w];
        for x in 0..w {
            drow[x] = (col_sum[x] * inv) as f32;
        }
    }
}
