//! Pure-Rust `#![forbid(unsafe_code)]` neural network primitives for `zentone-neural`
//! photofinishing networks.
//!
//! All feature maps are stored in planar `CHW` order (`data[c * h * w + y * w + x]`).
//! Conv2d inner loops operate over contiguous `x` slices after per-channel padding
//! so the scalar baseline auto-vectorizes cleanly while keeping scratch allocations
//! reusable across calls via [`NnScratch`].

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use whereat::prelude::*;

use crate::checkpoint::{Binder, CheckpointError};
use crate::config::PadMode;
use crate::nn_kernels::{
    ConvSrc, accum_row_f64, bilinear_blend_row, conv1x1_window_cancellable, conv3x3_d1_band_1oc,
    conv3x3_d1_window_cancellable, conv3x3_d2_band_1oc, conv5x5_d1_band_1oc, coord_att_mul_row,
    group_norm_affine_plane, leaky_relu_slice, pack_conv1x1, pack_conv3x3, pad_bias, saxpy,
    tanh_slice,
};

/// Planar `CHW` single-image feature tensor.
#[derive(Debug, Clone, Default)]
pub struct Tensor {
    /// Channel count `C`.
    pub c: usize,
    /// Spatial height `H`.
    pub h: usize,
    /// Spatial width `W`.
    pub w: usize,
    /// Planar buffer of length `c * h * w`.
    pub data: Vec<f32>,
}

impl Tensor {
    /// Allocate a zero-initialized tensor of shape `(c, h, w)`.
    #[cfg(test)]
    pub fn zeros(c: usize, h: usize, w: usize) -> Self {
        Self {
            c,
            h,
            w,
            data: vec![0.0; c * h * w],
        }
    }

    /// Resize the backing buffer to `(c, h, w)` without shrinking capacity (contents overwritten).
    pub fn resize_uninit_zero(&mut self, c: usize, h: usize, w: usize) {
        self.c = c;
        self.h = h;
        self.w = w;
        let len = c * h * w;
        self.data.resize(len, 0.0);
    }

    /// Immutable slice for channel `ch` of length `h * w`.
    #[inline]
    pub fn channel(&self, ch: usize) -> &[f32] {
        let hw = self.h * self.w;
        &self.data[ch * hw..(ch + 1) * hw]
    }

    /// Mutable slice for channel `ch` of length `h * w`.
    #[inline]
    pub fn channel_mut(&mut self, ch: usize) -> &mut [f32] {
        let hw = self.h * self.w;
        &mut self.data[ch * hw..(ch + 1) * hw]
    }
}

/// Reusable scratch buffers for convolution padding and composite blocks (`MBConv`, `CA`),
/// including per-worker scratch pools for zero-page-fault multi-threaded reuse.
#[derive(Debug, Default)]
pub struct NnScratch {
    pad_plane: Vec<f32>,
    pin_buf: Vec<f32>,
    pub(crate) pin_u32: Vec<u32>,
    mb_strip: Vec<f32>,
    mb_sum: Tensor,
    ca_cat: Tensor,
    ca_mid: Tensor,
    ca_fh: Tensor,
    ca_fw: Tensor,
    ca_ah: Tensor,
    ca_aw: Tensor,
    worker_nn: Vec<NnScratch>,
    worker_out: Vec<Tensor>,
    worker_col_sums: Vec<Vec<f64>>,
}

/// Bound 2D convolution parameters (`OIHW` weight + optional `O` bias).
#[derive(Debug, Clone)]
pub struct Conv2dWeights {
    /// Input channels.
    pub c_in: usize,
    /// Output channels.
    pub c_out: usize,
    /// Kernel height.
    pub kh: usize,
    /// Kernel width.
    pub kw: usize,
    /// Dilation factor.
    pub dilation: usize,
    /// Number of groups (`1` for standard conv, `c_in` for depthwise).
    pub groups: usize,
    /// Padding mode (`Reflect` or `Zero`).
    pub pad_mode: PadMode,
    /// Weight tensor `[c_out, c_in / groups, kh, kw]`.
    pub weight: Vec<f32>,
    /// Optional bias `[c_out]`.
    pub bias: Option<Vec<f32>>,
    /// Pre-packed quad-major weights for `groups == 1` (`3x3 d=1` or `1x1`).
    packed: Vec<f32>,
    /// Bias padded to `ceil(c_out / 4) * 4` floats.
    bias_padded: Vec<f32>,
}

impl Conv2dWeights {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(
        c_in: usize,
        c_out: usize,
        kh: usize,
        kw: usize,
        dilation: usize,
        groups: usize,
        pad_mode: PadMode,
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
    ) -> Self {
        let packed = if groups == 1 && kh == 3 && kw == 3 && dilation == 1 {
            pack_conv3x3(&weight, c_in, c_out)
        } else if groups == 1 && kh == 1 && kw == 1 {
            pack_conv1x1(&weight, c_in, c_out)
        } else {
            Vec::new()
        };
        let bias_padded = pad_bias(bias.as_deref(), c_out);
        Self {
            c_in,
            c_out,
            kh,
            kw,
            dilation,
            groups,
            pad_mode,
            weight,
            bias,
            packed,
            bias_padded,
        }
    }

    /// Bind a convolution with known `(c_in, c_out, kh, kw)` from `binder`.
    #[allow(clippy::too_many_arguments)]
    pub fn bind(
        binder: &mut Binder<'_>,
        prefix: &str,
        c_in: usize,
        c_out: usize,
        kh: usize,
        kw: usize,
        dilation: usize,
        groups: usize,
        pad_mode: PadMode,
    ) -> Result<Self, At<CheckpointError>> {
        let w_name = format!("{prefix}.weight");
        let b_name = format!("{prefix}.bias");
        let weight = binder
            .require_exact(&w_name, &[c_out, c_in / groups, kh, kw])
            .at()?;
        let bias = binder.optional_exact(&b_name, &[c_out]).at()?;
        Ok(Self::build(
            c_in, c_out, kh, kw, dilation, groups, pad_mode, weight, bias,
        ))
    }

    /// Bind a standard (`groups = 1`) conv whose `c_out` is inferred from the checkpoint shape.
    pub fn bind_infer_cout(
        binder: &mut Binder<'_>,
        prefix: &str,
        c_in: usize,
        kh: usize,
        kw: usize,
        dilation: usize,
        pad_mode: PadMode,
    ) -> Result<Self, At<CheckpointError>> {
        let w_name = format!("{prefix}.weight");
        let b_name = format!("{prefix}.bias");
        let (c_out, weight) = binder
            .require_conv4d_infer_cout(&w_name, c_in, kh, kw)
            .at()?;
        let bias = binder.optional_exact(&b_name, &[c_out]).at()?;
        Ok(Self::build(
            c_in, c_out, kh, kw, dilation, 1, pad_mode, weight, bias,
        ))
    }
}

/// Bound `GroupNorm` parameters (`gamma` = weight, `beta` = bias).
#[derive(Debug, Clone)]
pub struct GroupNormWeights {
    /// Number of groups.
    pub num_groups: usize,
    /// Number of channels.
    pub channels: usize,
    /// Scale `gamma` `[channels]`.
    pub weight: Vec<f32>,
    /// Shift `beta` `[channels]`.
    pub bias: Vec<f32>,
}

impl GroupNormWeights {
    /// Bind `GroupNorm` `<prefix>.weight` and `<prefix>.bias` from `binder`.
    pub fn bind(
        binder: &mut Binder<'_>,
        prefix: &str,
        num_groups: usize,
        channels: usize,
    ) -> Result<Self, At<CheckpointError>> {
        let weight = binder
            .require_exact(&format!("{prefix}.weight"), &[channels])
            .at()?;
        let bias = binder
            .require_exact(&format!("{prefix}.bias"), &[channels])
            .at()?;
        Ok(Self {
            num_groups,
            channels,
            weight,
            bias,
        })
    }
}

/// Bound dense (fully connected) layer parameters (`OI` weight + optional `O` bias).
#[derive(Debug, Clone)]
pub struct LinearWeights {
    /// Input feature count.
    pub in_features: usize,
    /// Output feature count.
    pub out_features: usize,
    /// Weight matrix `[out_features, in_features]`.
    pub weight: Vec<f32>,
    /// Optional bias `[out_features]`.
    pub bias: Option<Vec<f32>>,
}

impl LinearWeights {
    /// Bind dense `<prefix>.weight` and optional `<prefix>.bias` from `binder`.
    pub fn bind(
        binder: &mut Binder<'_>,
        prefix: &str,
        in_features: usize,
        out_features: usize,
    ) -> Result<Self, At<CheckpointError>> {
        let weight = binder
            .require_exact(&format!("{prefix}.weight"), &[out_features, in_features])
            .at()?;
        let bias = binder
            .optional_exact(&format!("{prefix}.bias"), &[out_features])
            .at()?;
        Ok(Self {
            in_features,
            out_features,
            weight,
            bias,
        })
    }
}

/// Bound multi-branch convolutional block (`MBConv`, App. C.2 / Fig. 18).
#[derive(Debug, Clone)]
pub struct MbConvWeights {
    /// 3x3 depthwise branch (dilation 1, reflect pad 1).
    pub dw3: Conv2dWeights,
    /// 3x3 depthwise branch (dilation 2, reflect pad 2).
    pub dw3_d2: Conv2dWeights,
    /// 5x5 depthwise branch (dilation 1, reflect pad 2).
    pub dw5: Conv2dWeights,
    /// 1x1 pointwise fusion conv.
    pub pw1: Conv2dWeights,
}

impl MbConvWeights {
    /// Bind an `MBConv` block at `<prefix>.{dw3,dw3_d2,dw5,pw1}`.
    pub fn bind(
        binder: &mut Binder<'_>,
        prefix: &str,
        channels: usize,
    ) -> Result<Self, At<CheckpointError>> {
        Ok(Self {
            dw3: Conv2dWeights::bind(
                binder,
                &format!("{prefix}.dw3"),
                channels,
                channels,
                3,
                3,
                1,
                channels,
                PadMode::Reflect,
            )
            .at()?,
            dw3_d2: Conv2dWeights::bind(
                binder,
                &format!("{prefix}.dw3_d2"),
                channels,
                channels,
                3,
                3,
                2,
                channels,
                PadMode::Reflect,
            )
            .at()?,
            dw5: Conv2dWeights::bind(
                binder,
                &format!("{prefix}.dw5"),
                channels,
                channels,
                5,
                5,
                1,
                channels,
                PadMode::Reflect,
            )
            .at()?,
            pw1: Conv2dWeights::bind(
                binder,
                &format!("{prefix}.pw1"),
                channels,
                channels,
                1,
                1,
                1,
                1,
                PadMode::Zero,
            )
            .at()?,
        })
    }
}

/// Bound Coordinate Attention block (`CA`, App. C.2).
#[derive(Debug, Clone)]
pub struct CoordAttWeights {
    /// Channel reduction 1x1 conv (`C -> mid`, where `mid = max(8, C / r)`).
    pub reduce: Conv2dWeights,
    /// GroupNorm on reduced channels (`mid`).
    pub gn: GroupNormWeights,
    /// Height attention 1x1 conv (`mid -> C`).
    pub conv_h: Conv2dWeights,
    /// Width attention 1x1 conv (`mid -> C`).
    pub conv_w: Conv2dWeights,
}

impl CoordAttWeights {
    /// Bind a `CA` block at `<prefix>.{reduce,gn,conv_h,conv_w}`.
    pub fn bind(
        binder: &mut Binder<'_>,
        prefix: &str,
        channels: usize,
        reduction: usize,
        gn_groups: usize,
    ) -> Result<Self, At<CheckpointError>> {
        let mid = (channels / reduction).max(8);
        let effective_groups = if mid.is_multiple_of(gn_groups) {
            gn_groups
        } else {
            1
        };
        Ok(Self {
            reduce: Conv2dWeights::bind(
                binder,
                &format!("{prefix}.reduce"),
                channels,
                mid,
                1,
                1,
                1,
                1,
                PadMode::Zero,
            )
            .at()?,
            gn: GroupNormWeights::bind(binder, &format!("{prefix}.gn"), effective_groups, mid)
                .at()?,
            conv_h: Conv2dWeights::bind(
                binder,
                &format!("{prefix}.conv_h"),
                mid,
                channels,
                1,
                1,
                1,
                1,
                PadMode::Zero,
            )
            .at()?,
            conv_w: Conv2dWeights::bind(
                binder,
                &format!("{prefix}.conv_w"),
                mid,
                channels,
                1,
                1,
                1,
                1,
                PadMode::Zero,
            )
            .at()?,
        })
    }
}

/// Mirror reflection index (non-repeating boundary reflection, safe for tiny inputs).
#[inline]
pub fn reflect_index(mut idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let last = (len - 1) as isize;
    while idx < 0 || idx > last {
        if idx < 0 {
            idx = -idx;
        }
        if idx > last {
            idx = 2 * last - idx;
        }
    }
    idx as usize
}

/// Extract rows with a halo against the original image boundary.
///
/// `src` holds a contiguous vertical slice covering global rows
/// `[src_y0 .. src_y0 + src_h)` of an image whose true global height is `global_h`.
#[allow(clippy::too_many_arguments)]
fn pad_plane_window(
    src: &[f32],
    src_y0: usize,
    global_size: (usize, usize),
    rows: core::ops::Range<usize>,
    padding: (usize, usize),
    mode: PadMode,
    dst: &mut Vec<f32>,
) {
    let (global_h, w) = global_size;
    let (pad_h, pad_w) = padding;
    let pw = w + 2 * pad_w;
    dst.resize((rows.len() + 2 * pad_h) * pw, 0.0);

    for (py, dst_row) in dst.chunks_exact_mut(pw).enumerate() {
        let y = (rows.start + py) as isize - pad_h as isize;
        let sy = match mode {
            PadMode::Zero if !(0..global_h as isize).contains(&y) => {
                dst_row.fill(0.0);
                continue;
            }
            PadMode::Zero => y as usize,
            PadMode::Reflect => reflect_index(y, global_h),
        };
        let local_y = sy - src_y0;
        let src_row = &src[local_y * w..(local_y + 1) * w];
        dst_row[pad_w..pad_w + w].copy_from_slice(src_row);
        match mode {
            PadMode::Zero => {
                dst_row[..pad_w].fill(0.0);
                dst_row[pad_w + w..].fill(0.0);
            }
            PadMode::Reflect => {
                for (x, slot) in dst_row[..pad_w].iter_mut().enumerate() {
                    *slot = src_row[reflect_index(x as isize - pad_w as isize, w)];
                }
                for (x, slot) in dst_row[pad_w + w..].iter_mut().enumerate() {
                    *slot = src_row[reflect_index((w + x) as isize, w)];
                }
            }
        }
    }
}

/// Extract rows with a halo against the original image boundary.
fn pad_plane(
    src: &[f32],
    size: (usize, usize),
    rows: core::ops::Range<usize>,
    padding: (usize, usize),
    mode: PadMode,
    dst: &mut Vec<f32>,
) {
    pad_plane_window(src, 0, size, rows, padding, mode, dst);
}

/// Accumulate one padded input plane into one output channel slice using general `(kh, kw, dilation)` taps.
#[allow(clippy::too_many_arguments)]
fn accum_general_band(
    output: &mut [f32],
    pad_plane: &[f32],
    width: usize,
    pw: usize,
    kh: usize,
    kw: usize,
    dilation: usize,
    kernel: &[f32],
) {
    if kh == 3 && kw == 3 && dilation == 1 {
        let k: &[f32; 9] = kernel.try_into().unwrap();
        conv3x3_d1_band_1oc(output, pad_plane, width, pw, k);
        return;
    }
    if kh == 3 && kw == 3 && dilation == 2 {
        let k: &[f32; 9] = kernel.try_into().unwrap();
        conv3x3_d2_band_1oc(output, pad_plane, width, pw, k);
        return;
    }
    if kh == 5 && kw == 5 && dilation == 1 {
        let k: &[f32; 25] = kernel.try_into().unwrap();
        conv5x5_d1_band_1oc(output, pad_plane, width, pw, k);
        return;
    }
    for ky in 0..kh {
        let y_off = ky * dilation;
        for kx in 0..kw {
            let coeff = kernel[ky * kw + kx];
            if coeff == 0.0 {
                continue;
            }
            let x_off = kx * dilation;
            for (y, row) in output.chunks_exact_mut(width).enumerate() {
                let start = (y + y_off) * pw + x_off;
                saxpy(row, &pad_plane[start..start + width], coeff);
            }
        }
    }
}

/// Execute a 2D convolution on a horizontal window `out_rows` with cooperative
/// per-band cancellation, returning `false` if cancelled early.
#[allow(clippy::too_many_arguments)]
pub fn conv2d_window_cancellable(
    src: &Tensor,
    src_y0: usize,
    global_h: usize,
    out_rows: core::ops::Range<usize>,
    w: &Conv2dWeights,
    scratch: &mut NnScratch,
    out: &mut Tensor,
    should_cancel: &mut impl FnMut() -> bool,
) -> bool {
    if should_cancel() {
        return false;
    }
    debug_assert_eq!(src.c, w.c_in);
    let out_h = out_rows.len();
    let width = src.w;

    out.resize_uninit_zero(w.c_out, out_h, width);

    if w.kh == 1 && w.kw == 1 && w.groups == 1 && !w.packed.is_empty() {
        let local_start = (out_rows.start - src_y0) * width;
        let in_hw = src.h * width;
        return conv1x1_window_cancellable(
            &src.data,
            w.c_in,
            in_hw,
            local_start,
            &w.packed,
            &w.bias_padded,
            w.c_out,
            &mut out.data,
            width,
            out_h,
            should_cancel,
        );
    }

    if w.kh == 3 && w.kw == 3 && w.dilation == 1 && w.groups == 1 && !w.packed.is_empty() {
        let srcs: [ConvSrc<'_>; 1] = [(&src.data, src.c, src.h * width)];
        return conv3x3_d1_window_cancellable(
            &srcs,
            src_y0,
            global_h,
            out_rows.start,
            out_h,
            width,
            w.pad_mode,
            &w.packed,
            &w.bias_padded,
            w.c_in,
            w.c_out,
            &mut out.data,
            &mut scratch.pin_buf,
            should_cancel,
        );
    }

    for oc in 0..w.c_out {
        let b = w.bias.as_ref().map_or(0.0, |bias| bias[oc]);
        out.channel_mut(oc).fill(b);
    }

    conv2d_window_spatial_slices(
        &[src],
        src_y0,
        global_h,
        out_rows,
        w,
        scratch,
        out,
        should_cancel,
    )
}

/// Execute a 2D convolution on a horizontal window `out_rows` of a logical `global_h x w`
/// feature map whose rows `[src_y0 .. src_y0 + src.h)` are supplied in `src`.
///
/// Reflection/zero boundaries are evaluated against `global_h`, making strip-tiled
/// evaluation bit-identical to full-image [`conv2d`].
pub fn conv2d_window(
    src: &Tensor,
    src_y0: usize,
    global_h: usize,
    out_rows: core::ops::Range<usize>,
    w: &Conv2dWeights,
    scratch: &mut NnScratch,
    out: &mut Tensor,
) {
    let mut never = || false;
    let _ = conv2d_window_cancellable(src, src_y0, global_h, out_rows, w, scratch, out, &mut never);
}

/// Zero-copy convolution over three logically channel-concatenated strip tensors
/// `[s0, s1, s2]` (all covering `[src_y0 .. src_y0 + h)`), with per-band cancellation.
#[allow(clippy::too_many_arguments)]
pub fn conv2d_window_concat3_cancellable(
    s0: &Tensor,
    s1: &Tensor,
    s2: &Tensor,
    src_y0: usize,
    global_h: usize,
    out_rows: core::ops::Range<usize>,
    w: &Conv2dWeights,
    scratch: &mut NnScratch,
    out: &mut Tensor,
    should_cancel: &mut impl FnMut() -> bool,
) -> bool {
    debug_assert_eq!(s0.c + s1.c + s2.c, w.c_in);
    debug_assert_eq!(w.groups, 1);
    let out_h = out_rows.len();
    let width = s0.w;

    out.resize_uninit_zero(w.c_out, out_h, width);

    if w.kh == 3 && w.kw == 3 && w.dilation == 1 && !w.packed.is_empty() {
        let srcs: [ConvSrc<'_>; 3] = [
            (&s0.data, s0.c, s0.h * width),
            (&s1.data, s1.c, s1.h * width),
            (&s2.data, s2.c, s2.h * width),
        ];
        return conv3x3_d1_window_cancellable(
            &srcs,
            src_y0,
            global_h,
            out_rows.start,
            out_h,
            width,
            w.pad_mode,
            &w.packed,
            &w.bias_padded,
            w.c_in,
            w.c_out,
            &mut out.data,
            &mut scratch.pin_buf,
            should_cancel,
        );
    }

    for oc in 0..w.c_out {
        let b = w.bias.as_ref().map_or(0.0, |bias| bias[oc]);
        out.channel_mut(oc).fill(b);
    }
    conv2d_window_spatial_slices(
        &[s0, s1, s2],
        src_y0,
        global_h,
        out_rows,
        w,
        scratch,
        out,
        should_cancel,
    )
}

#[allow(clippy::too_many_arguments)]
fn conv2d_window_spatial_slices(
    srcs: &[&Tensor],
    src_y0: usize,
    global_h: usize,
    out_rows: core::ops::Range<usize>,
    w: &Conv2dWeights,
    scratch: &mut NnScratch,
    out: &mut Tensor,
    should_cancel: &mut impl FnMut() -> bool,
) -> bool {
    let out_h = out_rows.len();
    let width = srcs[0].w;
    let pad_h = ((w.kh - 1) * w.dilation) / 2;
    let pad_w = ((w.kw - 1) * w.dilation) / 2;
    let pw = width + 2 * pad_w;
    let kh_kw = w.kh * w.kw;

    const BAND_ROWS: usize = 12;
    let c_in_per_group = w.c_in / w.groups;
    let c_out_per_group = w.c_out / w.groups;

    for rel_first in (0..out_h).step_by(BAND_ROWS) {
        if should_cancel() {
            return false;
        }
        let rel_last = (rel_first + BAND_ROWS).min(out_h);
        let global_band = (out_rows.start + rel_first)..(out_rows.start + rel_last);
        let band_off = rel_first * width;
        let band_len = (rel_last - rel_first) * width;

        for group in 0..w.groups {
            let ic_start = group * c_in_per_group;
            let oc_start = group * c_out_per_group;
            let oc_end = oc_start + c_out_per_group;

            for ic_local in 0..c_in_per_group {
                let mut ic_rem = ic_start + ic_local;
                let mut in_plane: &[f32] = &[];
                for s in srcs {
                    if ic_rem < s.c {
                        in_plane = s.channel(ic_rem);
                        break;
                    }
                    ic_rem -= s.c;
                }

                pad_plane_window(
                    in_plane,
                    src_y0,
                    (global_h, width),
                    global_band.clone(),
                    (pad_h, pad_w),
                    w.pad_mode,
                    &mut scratch.pad_plane,
                );

                for oc in oc_start..oc_end {
                    let output = &mut out.channel_mut(oc)[band_off..band_off + band_len];
                    let k_base = (oc * c_in_per_group + ic_local) * kh_kw;
                    accum_general_band(
                        output,
                        &scratch.pad_plane,
                        width,
                        pw,
                        w.kh,
                        w.kw,
                        w.dilation,
                        &w.weight[k_base..k_base + kh_kw],
                    );
                }
            }
        }
    }
    true
}

/// Execute a 2D convolution (`1x1`, depthwise, or general grouped/standard) with
/// same-resolution spatial padding into `out`.
pub fn conv2d(src: &Tensor, w: &Conv2dWeights, scratch: &mut NnScratch, out: &mut Tensor) {
    conv2d_window(src, 0, src.h, 0..src.h, w, scratch, out);
}

/// Exact 4-way `f64` sum of a single channel plane (shared by 1T and multi-thread GroupNorm).
#[inline]
fn plane_sum_f64(plane: &[f32]) -> f64 {
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let (chunks, rem) = plane.as_chunks::<4>();
    for c in chunks {
        s0 += c[0] as f64;
        s1 += c[1] as f64;
        s2 += c[2] as f64;
        s3 += c[3] as f64;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for &v in rem {
        sum += v as f64;
    }
    sum
}

/// Exact 4-way `f64` centered sum-of-squares of a single channel plane.
#[inline]
fn plane_var_sum_f64(plane: &[f32], mean: f64) -> f64 {
    let mut v0 = 0.0_f64;
    let mut v1 = 0.0_f64;
    let mut v2 = 0.0_f64;
    let mut v3 = 0.0_f64;
    let (chunks, rem) = plane.as_chunks::<4>();
    for c in chunks {
        let d0 = c[0] as f64 - mean;
        let d1 = c[1] as f64 - mean;
        let d2 = c[2] as f64 - mean;
        let d3 = c[3] as f64 - mean;
        v0 += d0 * d0;
        v1 += d1 * d1;
        v2 += d2 * d2;
        v3 += d3 * d3;
    }
    let mut var_sum = (v0 + v1) + (v2 + v3);
    for &v in rem {
        let d = (v as f64) - mean;
        var_sum += d * d;
    }
    var_sum
}

/// Apply `GroupNorm` in place with `f64` mean/variance accumulation.
pub fn group_norm_inplace(tensor: &mut Tensor, gn: &GroupNormWeights, eps: f32) {
    debug_assert_eq!(tensor.c, gn.channels);
    debug_assert_eq!(gn.channels % gn.num_groups, 0);
    let hw = tensor.h * tensor.w;
    let ch_per_group = gn.channels / gn.num_groups;
    let group_elems = (ch_per_group * hw) as f64;
    let eps64 = eps as f64;

    for g in 0..gn.num_groups {
        let c0 = g * ch_per_group;
        let c1 = c0 + ch_per_group;

        let mut sum = 0.0_f64;
        for ch in c0..c1 {
            sum += plane_sum_f64(&tensor.data[ch * hw..(ch + 1) * hw]);
        }
        let mean = sum / group_elems;

        let mut var_sum = 0.0_f64;
        for ch in c0..c1 {
            var_sum += plane_var_sum_f64(&tensor.data[ch * hw..(ch + 1) * hw], mean);
        }
        let inv_std = 1.0 / (var_sum / group_elems + eps64).sqrt();

        for ch in c0..c1 {
            let gamma = gn.weight[ch] as f64;
            let beta = gn.bias[ch] as f64;
            let scale = gamma * inv_std;
            let shift = beta - mean * scale;
            let plane = &mut tensor.data[ch * hw..(ch + 1) * hw];
            group_norm_affine_plane(plane, scale, shift);
        }
    }
}

/// Apply `LeakyReLU(slope)` in place.
#[inline]
pub fn leaky_relu_inplace(tensor: &mut Tensor, slope: f32) {
    leaky_relu_slice(&mut tensor.data, slope);
}

/// Apply `Tanh` in place (via `magemath` `Portability::BitExact` SIMD).
#[inline]
pub fn tanh_inplace(tensor: &mut Tensor) {
    tanh_slice(&mut tensor.data);
}

/// Apply logistic `Sigmoid` in place.
#[inline]
pub fn sigmoid_inplace(tensor: &mut Tensor) {
    for v in &mut tensor.data {
        *v = crate::sigmoid(*v as f64) as f32;
    }
}

/// Evaluate `Softplus(beta, threshold)`: `ln(1 + exp(beta * x)) / beta` with linear tail above `threshold`.
#[inline]
pub fn softplus_scalar(x: f64, beta: f64, threshold: f64) -> f64 {
    let bx = beta * x;
    if bx > threshold {
        x
    } else if bx < -40.0 {
        bx.exp() / beta
    } else {
        bx.exp().ln_1p() / beta
    }
}

/// Apply `Softplus(beta, threshold)` in place to all tensor elements.
pub fn softplus_inplace(tensor: &mut Tensor, beta: f32, threshold: f32) {
    let b = beta as f64;
    let t = threshold as f64;
    for v in &mut tensor.data {
        *v = softplus_scalar(*v as f64, b, t) as f32;
    }
}

/// Bilinear spatial resize with configurable endpoint (`align_corners`) mapping.
pub fn bilinear_resize(
    src: &Tensor,
    out_h: usize,
    out_w: usize,
    align_corners: bool,
    out: &mut Tensor,
) {
    bilinear_resize_rows(src, out_h, out_w, 0..out_h, align_corners, out);
}

/// Bilinear spatial resize producing only rows `out_rows` of a logical `out_h x out_w`
/// output tensor (bit-identical to slicing full [`bilinear_resize`]).
pub fn bilinear_resize_rows(
    src: &Tensor,
    out_h: usize,
    out_w: usize,
    out_rows: core::ops::Range<usize>,
    align_corners: bool,
    out: &mut Tensor,
) {
    let strip_h = out_rows.len();
    out.resize_uninit_zero(src.c, strip_h, out_w);
    if src.h == out_h && src.w == out_w {
        let in_hw = src.h * src.w;
        let out_hw = strip_h * out_w;
        let row_off = out_rows.start * out_w;
        for ch in 0..src.c {
            let in_slice = &src.data[ch * in_hw + row_off..ch * in_hw + row_off + out_hw];
            let out_slice = &mut out.data[ch * out_hw..(ch + 1) * out_hw];
            out_slice.copy_from_slice(in_slice);
        }
        return;
    }

    let x_map: Vec<(usize, usize, f32)> = (0..out_w)
        .map(|ox| interp_coord(ox, out_w, src.w, align_corners))
        .collect();
    let y_map: Vec<(usize, usize, f32)> = out_rows
        .map(|oy| interp_coord(oy, out_h, src.h, align_corners))
        .collect();

    let in_hw = src.h * src.w;
    let out_hw = strip_h * out_w;
    let mut tmp_row = vec![0.0_f32; src.w];

    for ch in 0..src.c {
        let in_plane = &src.data[ch * in_hw..(ch + 1) * in_hw];
        let out_plane = &mut out.data[ch * out_hw..(ch + 1) * out_hw];
        for (ry, &(y0, y1, wy)) in y_map.iter().enumerate() {
            let row0 = &in_plane[y0 * src.w..(y0 + 1) * src.w];
            let row1 = &in_plane[y1 * src.w..(y1 + 1) * src.w];
            let dst_row = &mut out_plane[ry * out_w..(ry + 1) * out_w];
            bilinear_blend_row(dst_row, row0, row1, &x_map, wy, &mut tmp_row);
        }
    }
}

/// Bilinear resize directly from strided `HWC` RGB (`c = 3`) into planar `CHW`
/// `(3, out_h, out_w)`, avoiding a full-resolution planar transpose copy.
#[allow(clippy::too_many_arguments)]
pub fn bilinear_resize_rgb_hwc_to_chw(
    hwc: &[f32],
    in_h: usize,
    in_w: usize,
    row_stride_f32: usize,
    out_h: usize,
    out_w: usize,
    align_corners: bool,
    out: &mut Tensor,
) {
    out.resize_uninit_zero(3, out_h, out_w);
    let x_map: Vec<(usize, usize, f32)> = (0..out_w)
        .map(|ox| interp_coord(ox, out_w, in_w, align_corners))
        .collect();
    let y_map: Vec<(usize, usize, f32)> = (0..out_h)
        .map(|oy| interp_coord(oy, out_h, in_h, align_corners))
        .collect();
    let out_hw = out_h * out_w;

    for (oy, &(y0, y1, wy)) in y_map.iter().enumerate() {
        let row0 = &hwc[y0 * row_stride_f32..y0 * row_stride_f32 + in_w * 3];
        let row1 = &hwc[y1 * row_stride_f32..y1 * row_stride_f32 + in_w * 3];
        let one_minus_wy = 1.0 - wy;
        let dst_off = oy * out_w;
        for (ox, &(x0, x1, wx)) in x_map.iter().enumerate() {
            let i0 = x0 * 3;
            let i1 = x1 * 3;
            for ch in 0..3 {
                let p00 = row0[i0 + ch];
                let p01 = row0[i1 + ch];
                let p10 = row1[i0 + ch];
                let p11 = row1[i1 + ch];
                let top = p00 + (p01 - p00) * wx;
                let bot = p10 + (p11 - p10) * wx;
                out.data[ch * out_hw + dst_off + ox] = top * one_minus_wy + bot * wy;
            }
        }
    }
}

/// Bilinear resize directly from two strided `HWC` RGB images `(a_hwc, b_hwc)` into a
/// concatenated 6-channel planar `(6, out_h, out_w)` tensor.
#[allow(clippy::too_many_arguments)]
pub fn bilinear_resize_rgb_pair_hwc_to_chw(
    a_hwc: &[f32],
    a_row_stride_f32: usize,
    b_hwc: &[f32],
    b_row_stride_f32: usize,
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
    align_corners: bool,
    out: &mut Tensor,
) {
    out.resize_uninit_zero(6, out_h, out_w);
    let x_map: Vec<(usize, usize, f32)> = (0..out_w)
        .map(|ox| interp_coord(ox, out_w, in_w, align_corners))
        .collect();
    let y_map: Vec<(usize, usize, f32)> = (0..out_h)
        .map(|oy| interp_coord(oy, out_h, in_h, align_corners))
        .collect();
    let out_hw = out_h * out_w;

    for (oy, &(y0, y1, wy)) in y_map.iter().enumerate() {
        let a_row0 = &a_hwc[y0 * a_row_stride_f32..y0 * a_row_stride_f32 + in_w * 3];
        let a_row1 = &a_hwc[y1 * a_row_stride_f32..y1 * a_row_stride_f32 + in_w * 3];
        let b_row0 = &b_hwc[y0 * b_row_stride_f32..y0 * b_row_stride_f32 + in_w * 3];
        let b_row1 = &b_hwc[y1 * b_row_stride_f32..y1 * b_row_stride_f32 + in_w * 3];
        let one_minus_wy = 1.0 - wy;
        let dst_off = oy * out_w;
        for (ox, &(x0, x1, wx)) in x_map.iter().enumerate() {
            let i0 = x0 * 3;
            let i1 = x1 * 3;
            for ch in 0..3 {
                let p00 = a_row0[i0 + ch];
                let p01 = a_row0[i1 + ch];
                let p10 = a_row1[i0 + ch];
                let p11 = a_row1[i1 + ch];
                let top = p00 + (p01 - p00) * wx;
                let bot = p10 + (p11 - p10) * wx;
                out.data[ch * out_hw + dst_off + ox] = top * one_minus_wy + bot * wy;

                let q00 = b_row0[i0 + ch];
                let q01 = b_row0[i1 + ch];
                let q10 = b_row1[i0 + ch];
                let q11 = b_row1[i1 + ch];
                let q_top = q00 + (q01 - q00) * wx;
                let q_bot = q10 + (q11 - q10) * wx;
                out.data[(3 + ch) * out_hw + dst_off + ox] = q_top * one_minus_wy + q_bot * wy;
            }
        }
    }
}

/// Bilinear resize from `HWC` linear BT.709 RGB directly into planar `(3, out_h, out_w)`
/// YCbCr, matching `rgb_to_ycbcr` followed by `bilinear_resize` bit-for-bit without
/// allocating a full-resolution YCbCr buffer.
pub fn bilinear_resize_rgb_hwc_to_ycbcr_chw(
    rgb_hwc: &[f32],
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
    align_corners: bool,
    out: &mut Tensor,
) {
    #[inline]
    fn rgb_to_ycbcr(r: f32, g: f32, b: f32) -> [f32; 3] {
        [
            0.2126_f32 * r + 0.7152_f32 * g + 0.0722_f32 * b,
            -0.114572_f32 * r - 0.385428_f32 * g + 0.5_f32 * b,
            0.5_f32 * r - 0.454153_f32 * g - 0.045847_f32 * b,
        ]
    }

    out.resize_uninit_zero(3, out_h, out_w);
    let x_map: Vec<(usize, usize, f32)> = (0..out_w)
        .map(|ox| interp_coord(ox, out_w, in_w, align_corners))
        .collect();
    let y_map: Vec<(usize, usize, f32)> = (0..out_h)
        .map(|oy| interp_coord(oy, out_h, in_h, align_corners))
        .collect();
    let out_hw = out_h * out_w;

    for (oy, &(y0, y1, wy)) in y_map.iter().enumerate() {
        let row0 = &rgb_hwc[y0 * in_w * 3..(y0 + 1) * in_w * 3];
        let row1 = &rgb_hwc[y1 * in_w * 3..(y1 + 1) * in_w * 3];
        let one_minus_wy = 1.0 - wy;
        let dst_off = oy * out_w;
        for (ox, &(x0, x1, wx)) in x_map.iter().enumerate() {
            let i0 = x0 * 3;
            let i1 = x1 * 3;
            let c00 = rgb_to_ycbcr(row0[i0], row0[i0 + 1], row0[i0 + 2]);
            let c01 = rgb_to_ycbcr(row0[i1], row0[i1 + 1], row0[i1 + 2]);
            let c10 = rgb_to_ycbcr(row1[i0], row1[i0 + 1], row1[i0 + 2]);
            let c11 = rgb_to_ycbcr(row1[i1], row1[i1 + 1], row1[i1 + 2]);
            for ch in 0..3 {
                let top = c00[ch] + (c01[ch] - c00[ch]) * wx;
                let bot = c10[ch] + (c11[ch] - c10[ch]) * wx;
                out.data[ch * out_hw + dst_off + ox] = top * one_minus_wy + bot * wy;
            }
        }
    }
}

#[inline]
pub(crate) fn interp_coord_pub(
    out_i: usize,
    out_len: usize,
    in_len: usize,
    align_corners: bool,
) -> (usize, usize, f32) {
    interp_coord(out_i, out_len, in_len, align_corners)
}

#[inline]
fn interp_coord(
    out_idx: usize,
    out_len: usize,
    in_len: usize,
    align_corners: bool,
) -> (usize, usize, f32) {
    if in_len <= 1 {
        return (0, 0, 0.0);
    }
    let pos = if align_corners {
        if out_len <= 1 {
            0.0
        } else {
            (out_idx as f64) * ((in_len - 1) as f64) / ((out_len - 1) as f64)
        }
    } else {
        ((out_idx as f64 + 0.5) * (in_len as f64) / (out_len as f64)) - 0.5
    };
    let clamped = pos.clamp(0.0, (in_len - 1) as f64);
    let i0 = (clamped.floor() as usize).min(in_len - 1);
    let i1 = (i0 + 1).min(in_len - 1);
    let frac = (clamped - i0 as f64) as f32;
    (i0, i1, frac)
}

/// Unpadded `k x k` average pooling with stride `k` and floor-sized output `(in_h / k, in_w / k)`.
///
/// If either input dimension is smaller than `k`, falls back safely to
/// [`adaptive_avg_pool2d`] with `(in_h / k).max(1)` x `(in_w / k).max(1)`.
pub fn avg_pool2d_unpadded(src: &Tensor, k: usize, out: &mut Tensor) {
    debug_assert!(k >= 1);
    if k == 1 {
        out.resize_uninit_zero(src.c, src.h, src.w);
        out.data.copy_from_slice(&src.data);
        return;
    }
    if src.h < k || src.w < k {
        adaptive_avg_pool2d(src, (src.h / k).max(1), (src.w / k).max(1), out);
        return;
    }
    let out_h = src.h / k;
    let out_w = src.w / k;
    out.resize_uninit_zero(src.c, out_h, out_w);
    let in_hw = src.h * src.w;
    let out_hw = out_h * out_w;
    let inv_area = 1.0 / ((k * k) as f64);

    for ch in 0..src.c {
        let in_plane = &src.data[ch * in_hw..(ch + 1) * in_hw];
        let out_plane = &mut out.data[ch * out_hw..(ch + 1) * out_hw];
        for oy in 0..out_h {
            let y0 = oy * k;
            for ox in 0..out_w {
                let x0 = ox * k;
                let mut sum = 0.0_f64;
                for dy in 0..k {
                    let row_start = (y0 + dy) * src.w + x0;
                    for dx in 0..k {
                        sum += in_plane[row_start + dx] as f64;
                    }
                }
                out_plane[oy * out_w + ox] = (sum * inv_area) as f32;
            }
        }
    }
}

/// Adaptive 2D average pooling over `[floor(i * in / out), ceil((i + 1) * in / out))` windows.
pub fn adaptive_avg_pool2d(src: &Tensor, out_h: usize, out_w: usize, out: &mut Tensor) {
    out.resize_uninit_zero(src.c, out_h, out_w);
    let in_hw = src.h * src.w;
    let out_hw = out_h * out_w;

    // Fast path for global 1x1 pooling.
    if out_h == 1 && out_w == 1 {
        let inv = 1.0 / (in_hw as f64);
        for ch in 0..src.c {
            let plane = &src.data[ch * in_hw..(ch + 1) * in_hw];
            let mut sum = 0.0_f64;
            for &v in plane {
                sum += v as f64;
            }
            out.data[ch] = (sum * inv) as f32;
        }
        return;
    }

    let y_bounds: Vec<(usize, usize)> = (0..out_h)
        .map(|oy| {
            let y0 = (oy * src.h) / out_h;
            let y1 = ((oy + 1) * src.h).div_ceil(out_h).max(y0 + 1).min(src.h);
            (y0, y1)
        })
        .collect();
    let x_bounds: Vec<(usize, usize)> = (0..out_w)
        .map(|ox| {
            let x0 = (ox * src.w) / out_w;
            let x1 = ((ox + 1) * src.w).div_ceil(out_w).max(x0 + 1).min(src.w);
            (x0, x1)
        })
        .collect();

    for ch in 0..src.c {
        let in_plane = &src.data[ch * in_hw..(ch + 1) * in_hw];
        let out_plane = &mut out.data[ch * out_hw..(ch + 1) * out_hw];
        for (oy, &(y0, y1)) in y_bounds.iter().enumerate() {
            let dy = y1 - y0;
            for (ox, &(x0, x1)) in x_bounds.iter().enumerate() {
                let mut sum = 0.0_f64;
                for y in y0..y1 {
                    let row = &in_plane[y * src.w + x0..y * src.w + x1];
                    for &v in row {
                        sum += v as f64;
                    }
                }
                let area = (dy * (x1 - x0)) as f64;
                out_plane[oy * out_w + ox] = (sum / area) as f32;
            }
        }
    }
}

/// Dense (fully connected) layer: `out[o] = bias[o] + dot(weight[o], input)`.
pub fn linear(input: &[f32], w: &LinearWeights, out: &mut Vec<f32>) {
    debug_assert_eq!(input.len(), w.in_features);
    out.resize(w.out_features, 0.0);
    for (o, dst) in out.iter_mut().enumerate() {
        let mut acc = w.bias.as_ref().map_or(0.0_f64, |b| b[o] as f64);
        let row = &w.weight[o * w.in_features..(o + 1) * w.in_features];
        for (&wi, &xi) in row.iter().zip(input.iter()) {
            acc += (wi as f64) * (xi as f64);
        }
        *dst = acc as f32;
    }
}

/// Compute the summed depthwise branches of `MBConv` into `sum` using a tiny
/// per-channel row-band scratch buffer, with per-channel cooperative cancellation.
fn mbconv_depthwise_sum(
    src: &Tensor,
    w: &MbConvWeights,
    leaky_slope: f32,
    scratch: &mut NnScratch,
    sum: &mut Tensor,
    should_cancel: &mut impl FnMut() -> bool,
) -> bool {
    let c = src.c;
    let h = src.h;
    let width = src.w;
    let hw = h * width;
    sum.resize_uninit_zero(c, h, width);

    const BAND_ROWS: usize = 32;
    let branches = [&w.dw3, &w.dw3_d2, &w.dw5];

    for ch in 0..c {
        if should_cancel() {
            return false;
        }
        let in_plane = &src.data[ch * hw..(ch + 1) * hw];
        let sum_plane = &mut sum.data[ch * hw..(ch + 1) * hw];

        for first_row in (0..h).step_by(BAND_ROWS) {
            let last_row = (first_row + BAND_ROWS).min(h);
            let band_h = last_row - first_row;
            let band_elems = band_h * width;
            scratch.mb_strip.resize(band_elems, 0.0);

            for (b_idx, bw) in branches.iter().enumerate() {
                let pad_h = ((bw.kh - 1) * bw.dilation) / 2;
                let pad_w = ((bw.kw - 1) * bw.dilation) / 2;
                let pw = width + 2 * pad_w;
                let kh_kw = bw.kh * bw.kw;
                let bias = bw.bias.as_ref().map_or(0.0, |b| b[ch]);
                scratch.mb_strip.fill(bias);

                pad_plane(
                    in_plane,
                    (h, width),
                    first_row..last_row,
                    (pad_h, pad_w),
                    bw.pad_mode,
                    &mut scratch.pad_plane,
                );

                let k_base = ch * kh_kw;
                accum_general_band(
                    &mut scratch.mb_strip,
                    &scratch.pad_plane,
                    width,
                    pw,
                    bw.kh,
                    bw.kw,
                    bw.dilation,
                    &bw.weight[k_base..k_base + kh_kw],
                );

                // LeakyReLU and accumulate into sum_plane[first_row..last_row].
                let dst = &mut sum_plane[first_row * width..last_row * width];
                if b_idx == 0 {
                    for (d, &s) in dst.iter_mut().zip(scratch.mb_strip.iter()) {
                        *d = if s < 0.0 { s * leaky_slope } else { s };
                    }
                } else {
                    for (d, &s) in dst.iter_mut().zip(scratch.mb_strip.iter()) {
                        let act = if s < 0.0 { s * leaky_slope } else { s };
                        *d += act;
                    }
                }
            }
        }
    }
    true
}

/// Forward pass for `MBConv` (App. C.2 / Fig. 18):
/// `pw1(LeakyReLU(dw3(x)) + LeakyReLU(dw3_d2(x)) + LeakyReLU(dw5(x)))`.
pub fn mbconv_forward(
    src: &Tensor,
    w: &MbConvWeights,
    leaky_slope: f32,
    scratch: &mut NnScratch,
    out: &mut Tensor,
) {
    let mut sum = core::mem::take(&mut scratch.mb_sum);
    let mut never = || false;
    let _ = mbconv_depthwise_sum(src, w, leaky_slope, scratch, &mut sum, &mut never);
    conv2d(&sum, &w.pw1, scratch, out);
    scratch.mb_sum = sum;
}

/// Zero-extra-tensor `MBConv` forward pass with cooperative cancellation.
pub fn mbconv_forward_pingpong_cancellable(
    buf_a: &mut Tensor,
    buf_b: &mut Tensor,
    w: &MbConvWeights,
    leaky_slope: f32,
    scratch: &mut NnScratch,
    should_cancel: &mut impl FnMut() -> bool,
) -> bool {
    if !mbconv_depthwise_sum(buf_a, w, leaky_slope, scratch, buf_b, should_cancel) {
        return false;
    }
    conv2d_window_cancellable(
        buf_b,
        0,
        buf_b.h,
        0..buf_b.h,
        &w.pw1,
        scratch,
        buf_a,
        should_cancel,
    )
}

/// Forward pass for modified Coordinate Attention (`CA`, App. C.2).
pub fn coord_att_forward(
    src: &Tensor,
    w: &CoordAttWeights,
    leaky_slope: f32,
    gn_eps: f32,
    scratch: &mut NnScratch,
    out: &mut Tensor,
) {
    let c = src.c;
    let h = src.h;
    let width = src.w;
    let hw = h * width;
    let cat_len = h + width;

    let mut ca_cat = core::mem::take(&mut scratch.ca_cat);
    let mut ca_mid = core::mem::take(&mut scratch.ca_mid);
    let mut ca_fh = core::mem::take(&mut scratch.ca_fh);
    let mut ca_fw = core::mem::take(&mut scratch.ca_fw);
    let mut ca_ah = core::mem::take(&mut scratch.ca_ah);
    let mut ca_aw = core::mem::take(&mut scratch.ca_aw);

    // Pool along W -> (C, H, 1) and along H -> (C, W, 1), concatenated into (C, H + W, 1).
    // Row-major accumulation preserves exact `y = 0..h` summation order per column with
    // contiguous memory reads (eliminating column-stride L1 misses).
    ca_cat.resize_uninit_zero(c, cat_len, 1);
    let inv_w = 1.0 / (width as f64);
    let inv_h = 1.0 / (h as f64);
    let mut col_sums = vec![0.0_f64; width];

    for ch in 0..c {
        let plane = &src.data[ch * hw..(ch + 1) * hw];
        let cat_ch = &mut ca_cat.data[ch * cat_len..(ch + 1) * cat_len];
        col_sums.fill(0.0);

        for y in 0..h {
            let row = &plane[y * width..(y + 1) * width];
            let mut sum = 0.0_f64;
            for &v in row {
                sum += v as f64;
            }
            cat_ch[y] = (sum * inv_w) as f32;
            accum_row_f64(&mut col_sums, row);
        }
        for (dst, &sum) in cat_ch[h..h + width].iter_mut().zip(col_sums.iter()) {
            *dst = (sum * inv_h) as f32;
        }
    }

    // 1x1 reduce -> GroupNorm -> LeakyReLU
    conv2d(&ca_cat, &w.reduce, scratch, &mut ca_mid);
    group_norm_inplace(&mut ca_mid, &w.gn, gn_eps);
    leaky_relu_inplace(&mut ca_mid, leaky_slope);

    // Split back into H and W vectors.
    let mid = ca_mid.c;
    ca_fh.resize_uninit_zero(mid, h, 1);
    ca_fw.resize_uninit_zero(mid, width, 1);
    for ch in 0..mid {
        let src_ch = &ca_mid.data[ch * cat_len..(ch + 1) * cat_len];
        ca_fh.data[ch * h..(ch + 1) * h].copy_from_slice(&src_ch[..h]);
        ca_fw.data[ch * width..(ch + 1) * width].copy_from_slice(&src_ch[h..]);
    }

    conv2d(&ca_fh, &w.conv_h, scratch, &mut ca_ah);
    sigmoid_inplace(&mut ca_ah);
    conv2d(&ca_fw, &w.conv_w, scratch, &mut ca_aw);
    sigmoid_inplace(&mut ca_aw);

    // Reweight input: out[c, y, x] = src[c, y, x] * a_h[c, y] * a_w[c, x].
    out.resize_uninit_zero(c, h, width);
    for ch in 0..c {
        let in_plane = &src.data[ch * hw..(ch + 1) * hw];
        let out_plane = &mut out.data[ch * hw..(ch + 1) * hw];
        let ah = &ca_ah.data[ch * h..(ch + 1) * h];
        let aw = &ca_aw.data[ch * width..(ch + 1) * width];
        for y in 0..h {
            let gh = ah[y];
            let in_row = &in_plane[y * width..(y + 1) * width];
            let out_row = &mut out_plane[y * width..(y + 1) * width];
            coord_att_mul_row(out_row, in_row, aw, gh);
        }
    }

    scratch.ca_cat = ca_cat;
    scratch.ca_mid = ca_mid;
    scratch.ca_fh = ca_fh;
    scratch.ca_fw = ca_fw;
    scratch.ca_ah = ca_ah;
    scratch.ca_aw = ca_aw;
}

/// Bit-exact multi-threaded `conv2d_window_cancellable` via [`crate::parallel::scope`].
///
/// Splits `out_rows` into disjoint row strips with exact global boundary halos so
/// output is 100% bit-identical to 1-thread execution. Main thread runs as worker 0
/// and drives `should_cancel` -> shared `AtomicBool` so all helpers stop promptly.
#[allow(clippy::too_many_arguments)]
pub fn conv2d_window_parallel_cancellable(
    src: &Tensor,
    src_y0: usize,
    global_h: usize,
    out_rows: core::ops::Range<usize>,
    w: &Conv2dWeights,
    scratch: &mut NnScratch,
    out: &mut Tensor,
    threads: usize,
    should_cancel: &mut impl FnMut() -> bool,
) -> bool {
    let out_h = out_rows.len();
    if threads <= 1 || out_h < 16 {
        return conv2d_window_cancellable(
            src,
            src_y0,
            global_h,
            out_rows,
            w,
            scratch,
            out,
            should_cancel,
        );
    }
    if should_cancel() {
        return false;
    }

    let width = src.w;
    let out_hw = out_h * width;
    out.resize_uninit_zero(w.c_out, out_h, width);

    // Keep row chunks small (~32 rows) so per-worker scratch stays L3-resident and load balances well.
    let chunk_h = (out_h.div_ceil(threads * 2)).clamp(16, 32);
    let total_chunks = out_h.div_ceil(chunk_h);
    let workers = threads.min(total_chunks);
    let next_chunk = AtomicUsize::new(0);
    let cancelled = AtomicBool::new(false);
    let out_mtx = Mutex::new(&mut out.data[..]);

    if scratch.worker_nn.len() < workers {
        scratch.worker_nn.resize_with(workers, NnScratch::default);
    }
    if scratch.worker_out.len() < workers {
        scratch.worker_out.resize_with(workers, Tensor::default);
    }

    let run_worker = |local_nn: &mut NnScratch,
                      local_out: &mut Tensor,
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
            let idx = next_chunk.fetch_add(1, Ordering::Relaxed);
            if idx >= total_chunks {
                break;
            }
            let rel_y0 = idx * chunk_h;
            let rel_y1 = (rel_y0 + chunk_h).min(out_h);
            let sub_rows = (out_rows.start + rel_y0)..(out_rows.start + rel_y1);
            let sub_h = rel_y1 - rel_y0;

            let ok = if is_main {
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
                conv2d_window_cancellable(
                    src, src_y0, global_h, sub_rows, w, local_nn, local_out, &mut check,
                )
            } else {
                let mut check = || cancelled.load(Ordering::Relaxed);
                conv2d_window_cancellable(
                    src, src_y0, global_h, sub_rows, w, local_nn, local_out, &mut check,
                )
            };
            if !ok {
                cancelled.store(true, Ordering::Relaxed);
                break;
            }
            let sub_elems = sub_h * width;
            let dst_off = rel_y0 * width;
            let mut guard = out_mtx
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for oc in 0..w.c_out {
                guard[oc * out_hw + dst_off..oc * out_hw + dst_off + sub_elems]
                    .copy_from_slice(&local_out.data[oc * sub_elems..(oc + 1) * sub_elems]);
            }
        }
    };

    let (main_nn, rest_nn) = scratch.worker_nn[..workers].split_first_mut().unwrap();
    let (main_out, rest_out) = scratch.worker_out[..workers].split_first_mut().unwrap();
    crate::parallel::scope(|s| {
        for (w_nn, w_out) in rest_nn.iter_mut().zip(rest_out.iter_mut()) {
            s.spawn(move || {
                let mut none: Option<&mut dyn FnMut() -> bool> = None;
                run_worker(w_nn, w_out, false, &mut none);
            });
        }
        let mut main_cb: Option<&mut dyn FnMut() -> bool> = Some(should_cancel);
        run_worker(main_nn, main_out, true, &mut main_cb);
    });

    !cancelled.load(Ordering::Relaxed)
}

/// Bit-exact multi-threaded fused `GroupNorm + LeakyReLU(slope)` (keeps each 64 KiB
/// plane chunk hot in L2 cache so LeakyReLU incurs zero extra DRAM traffic or barriers).
pub fn group_norm_leaky_relu_inplace_parallel(
    tensor: &mut Tensor,
    gn: &GroupNormWeights,
    eps: f32,
    slope: f32,
    threads: usize,
) {
    group_norm_opt_leaky_relu_inplace_parallel(tensor, gn, eps, Some(slope), threads);
}

fn group_norm_opt_leaky_relu_inplace_parallel(
    tensor: &mut Tensor,
    gn: &GroupNormWeights,
    eps: f32,
    leaky_slope: Option<f32>,
    threads: usize,
) {
    if threads <= 1 || tensor.h * tensor.w < 4096 {
        group_norm_inplace(tensor, gn, eps);
        if let Some(slope) = leaky_slope {
            leaky_relu_inplace(tensor, slope);
        }
        return;
    }
    let hw = tensor.h * tensor.w;
    let ch_per_group = gn.channels / gn.num_groups;
    let group_elems = (ch_per_group * hw) as f64;
    let eps64 = eps as f64;
    let workers = threads.min(gn.channels);

    // Step 1: per-channel sums in parallel across all channels (exact bit-order match with 1T).
    let mut ch_sums = vec![0.0_f64; gn.channels];
    {
        let src_data = &tensor.data[..];
        let next_ch = AtomicUsize::new(0);
        let sums_mtx = Mutex::new(&mut ch_sums[..]);
        crate::parallel::scope(|s| {
            for _ in 0..workers {
                s.spawn(|| {
                    loop {
                        let ch = next_ch.fetch_add(1, Ordering::Relaxed);
                        if ch >= gn.channels {
                            break;
                        }
                        let v = plane_sum_f64(&src_data[ch * hw..(ch + 1) * hw]);
                        sums_mtx
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)[ch] = v;
                    }
                });
            }
        });
    }
    let mut means = vec![0.0_f64; gn.num_groups];
    for (g, mean_slot) in means.iter_mut().enumerate() {
        let sum: f64 = ch_sums[g * ch_per_group..(g + 1) * ch_per_group]
            .iter()
            .copied()
            .sum();
        *mean_slot = sum / group_elems;
    }

    // Step 2: per-channel variance sums in parallel across all channels.
    let mut ch_vars = vec![0.0_f64; gn.channels];
    {
        let src_data = &tensor.data[..];
        let means_ref = &means;
        let next_ch = AtomicUsize::new(0);
        let vars_mtx = Mutex::new(&mut ch_vars[..]);
        crate::parallel::scope(|s| {
            for _ in 0..workers {
                s.spawn(|| {
                    loop {
                        let ch = next_ch.fetch_add(1, Ordering::Relaxed);
                        if ch >= gn.channels {
                            break;
                        }
                        let g = ch / ch_per_group;
                        let v = plane_var_sum_f64(&src_data[ch * hw..(ch + 1) * hw], means_ref[g]);
                        vars_mtx
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)[ch] = v;
                    }
                });
            }
        });
    }
    let mut inv_stds = vec![0.0_f64; gn.num_groups];
    for (g, inv_std_slot) in inv_stds.iter_mut().enumerate() {
        let var_sum: f64 = ch_vars[g * ch_per_group..(g + 1) * ch_per_group]
            .iter()
            .copied()
            .sum();
        *inv_std_slot = 1.0 / (var_sum / group_elems + eps64).sqrt();
    }

    // Step 3: per-channel affine (+ optional fused LeakyReLU in L2-hot 64 KiB chunks).
    let queue = Mutex::new(tensor.data.chunks_mut(hw).enumerate());
    let means_ref = &means;
    let inv_stds_ref = &inv_stds;
    crate::parallel::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                while let Some((ch, plane)) = queue
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .next()
                {
                    let g = ch / ch_per_group;
                    let mean = means_ref[g];
                    let inv_std = inv_stds_ref[g];
                    let scale = (gn.weight[ch] as f64) * inv_std;
                    let shift = (gn.bias[ch] as f64) - mean * scale;
                    if let Some(slope) = leaky_slope {
                        for chunk in plane.chunks_mut(16_384) {
                            group_norm_affine_plane(chunk, scale, shift);
                            leaky_relu_slice(chunk, slope);
                        }
                    } else {
                        group_norm_affine_plane(plane, scale, shift);
                    }
                }
            });
        }
    });
}

/// Bit-exact multi-threaded `LeakyReLU(slope)` in place across channels.
pub fn leaky_relu_inplace_parallel(tensor: &mut Tensor, slope: f32, threads: usize) {
    let hw = tensor.h * tensor.w;
    if threads <= 1 || tensor.c <= 1 || hw < 4096 {
        leaky_relu_inplace(tensor, slope);
        return;
    }
    let workers = threads.min(tensor.c);
    let queue = Mutex::new(tensor.data.chunks_mut(hw));
    crate::parallel::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                while let Some(plane) = queue
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .next()
                {
                    leaky_relu_slice(plane, slope);
                }
            });
        }
    });
}

/// Bit-exact multi-threaded zero-extra-tensor `MBConv` forward pass.
///
/// Parallelizes the 3 depthwise branches (`dw3 + dw3_d2 + dw5`) across channels
/// directly into disjoint planes of `buf_b` (zero paste copy), then runs `pw1`
/// across row strips into `buf_a`.
#[allow(clippy::too_many_arguments)]
pub fn mbconv_forward_pingpong_parallel_cancellable(
    buf_a: &mut Tensor,
    buf_b: &mut Tensor,
    w: &MbConvWeights,
    leaky_slope: f32,
    scratch: &mut NnScratch,
    threads: usize,
    should_cancel: &mut impl FnMut() -> bool,
) -> bool {
    let c = buf_a.c;
    let h = buf_a.h;
    let width = buf_a.w;
    let hw = h * width;
    if threads <= 1 || c <= 1 || hw < 4096 {
        return mbconv_forward_pingpong_cancellable(
            buf_a,
            buf_b,
            w,
            leaky_slope,
            scratch,
            should_cancel,
        );
    }
    if should_cancel() {
        return false;
    }

    buf_b.resize_uninit_zero(c, h, width);
    const BAND_ROWS: usize = 32;
    let branches = [&w.dw3, &w.dw3_d2, &w.dw5];
    let src_data = &buf_a.data[..];
    let queue = Mutex::new(buf_b.data.chunks_mut(hw).enumerate());
    let cancelled = AtomicBool::new(false);
    let workers = threads.min(c);
    if scratch.worker_nn.len() < workers {
        scratch.worker_nn.resize_with(workers, NnScratch::default);
    }

    let run_dw = |local_nn: &mut NnScratch,
                  is_main: bool,
                  main_cancel: &mut Option<&mut dyn FnMut() -> bool>| {
        let pad_plane = &mut local_nn.pad_plane;
        let mb_strip = &mut local_nn.mb_strip;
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
            let Some((ch, sum_plane)) = next else {
                break;
            };
            let in_plane = &src_data[ch * hw..(ch + 1) * hw];
            for first_row in (0..h).step_by(BAND_ROWS) {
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
                let last_row = (first_row + BAND_ROWS).min(h);
                let band_elems = (last_row - first_row) * width;
                mb_strip.resize(band_elems, 0.0);

                for (b_idx, bw) in branches.iter().enumerate() {
                    let pad_h = ((bw.kh - 1) * bw.dilation) / 2;
                    let pad_w = ((bw.kw - 1) * bw.dilation) / 2;
                    let pw = width + 2 * pad_w;
                    let kh_kw = bw.kh * bw.kw;
                    let bias = bw.bias.as_ref().map_or(0.0, |b| b[ch]);
                    mb_strip.fill(bias);

                    pad_plane_window(
                        in_plane,
                        0,
                        (h, width),
                        first_row..last_row,
                        (pad_h, pad_w),
                        bw.pad_mode,
                        pad_plane,
                    );

                    let k_base = ch * kh_kw;
                    accum_general_band(
                        mb_strip,
                        pad_plane,
                        width,
                        pw,
                        bw.kh,
                        bw.kw,
                        bw.dilation,
                        &bw.weight[k_base..k_base + kh_kw],
                    );

                    let dst = &mut sum_plane[first_row * width..last_row * width];
                    if b_idx == 0 {
                        for (d, &s) in dst.iter_mut().zip(mb_strip.iter()) {
                            *d = if s < 0.0 { s * leaky_slope } else { s };
                        }
                    } else {
                        for (d, &s) in dst.iter_mut().zip(mb_strip.iter()) {
                            let act = if s < 0.0 { s * leaky_slope } else { s };
                            *d += act;
                        }
                    }
                }
            }
        }
    };

    {
        let (main_nn, rest_nn) = scratch.worker_nn[..workers].split_first_mut().unwrap();
        crate::parallel::scope(|s| {
            for w_nn in rest_nn.iter_mut() {
                s.spawn(move || {
                    let mut none: Option<&mut dyn FnMut() -> bool> = None;
                    run_dw(w_nn, false, &mut none);
                });
            }
            let mut main_cb: Option<&mut dyn FnMut() -> bool> = Some(should_cancel);
            run_dw(main_nn, true, &mut main_cb);
        });
    }

    if cancelled.load(Ordering::Relaxed) {
        return false;
    }

    conv2d_window_parallel_cancellable(
        buf_b,
        0,
        h,
        0..h,
        &w.pw1,
        scratch,
        buf_a,
        threads,
        should_cancel,
    )
}

/// Bit-exact multi-threaded Coordinate Attention (`CA`) forward pass.
#[allow(clippy::too_many_arguments)]
pub fn coord_att_forward_parallel(
    src: &Tensor,
    w: &CoordAttWeights,
    leaky_slope: f32,
    gn_eps: f32,
    scratch: &mut NnScratch,
    out: &mut Tensor,
    threads: usize,
) {
    let c = src.c;
    let h = src.h;
    let width = src.w;
    let hw = h * width;
    if threads <= 1 || c <= 1 || hw < 4096 {
        coord_att_forward(src, w, leaky_slope, gn_eps, scratch, out);
        return;
    }
    let cat_len = h + width;

    let mut ca_cat = core::mem::take(&mut scratch.ca_cat);
    let mut ca_mid = core::mem::take(&mut scratch.ca_mid);
    let mut ca_fh = core::mem::take(&mut scratch.ca_fh);
    let mut ca_fw = core::mem::take(&mut scratch.ca_fw);
    let mut ca_ah = core::mem::take(&mut scratch.ca_ah);
    let mut ca_aw = core::mem::take(&mut scratch.ca_aw);

    ca_cat.resize_uninit_zero(c, cat_len, 1);
    let inv_w = 1.0 / (width as f64);
    let inv_h = 1.0 / (h as f64);
    let workers = threads.min(c);

    // Parallel row/col mean pooling across channels with reused per-worker col_sums buffers.
    let pool_queue = Mutex::new(ca_cat.data.chunks_mut(cat_len).enumerate());
    let pool_queue_ref = &pool_queue;
    let src_data = &src.data[..];
    if scratch.worker_col_sums.len() < workers {
        scratch.worker_col_sums.resize_with(workers, Vec::new);
    }
    crate::parallel::scope(|s| {
        for col_sums in &mut scratch.worker_col_sums[..workers] {
            s.spawn(move || {
                col_sums.resize(width, 0.0);
                while let Some((ch, cat_ch)) = pool_queue_ref
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .next()
                {
                    let plane = &src_data[ch * hw..(ch + 1) * hw];
                    col_sums.fill(0.0);
                    for y in 0..h {
                        let row = &plane[y * width..(y + 1) * width];
                        let mut sum = 0.0_f64;
                        for &v in row {
                            sum += v as f64;
                        }
                        cat_ch[y] = (sum * inv_w) as f32;
                        accum_row_f64(col_sums, row);
                    }
                    for (dst, &sum) in cat_ch[h..h + width].iter_mut().zip(col_sums.iter()) {
                        *dst = (sum * inv_h) as f32;
                    }
                }
            });
        }
    });

    // Small 1D MLP (H + W elements) stays on main thread.
    conv2d(&ca_cat, &w.reduce, scratch, &mut ca_mid);
    group_norm_inplace(&mut ca_mid, &w.gn, gn_eps);
    leaky_relu_inplace(&mut ca_mid, leaky_slope);

    let mid = ca_mid.c;
    ca_fh.resize_uninit_zero(mid, h, 1);
    ca_fw.resize_uninit_zero(mid, width, 1);
    for ch in 0..mid {
        let src_ch = &ca_mid.data[ch * cat_len..(ch + 1) * cat_len];
        ca_fh.data[ch * h..(ch + 1) * h].copy_from_slice(&src_ch[..h]);
        ca_fw.data[ch * width..(ch + 1) * width].copy_from_slice(&src_ch[h..]);
    }

    conv2d(&ca_fh, &w.conv_h, scratch, &mut ca_ah);
    sigmoid_inplace(&mut ca_ah);
    conv2d(&ca_fw, &w.conv_w, scratch, &mut ca_aw);
    sigmoid_inplace(&mut ca_aw);

    // Parallel per-channel gating directly into disjoint output planes.
    out.resize_uninit_zero(c, h, width);
    let gate_queue = Mutex::new(out.data.chunks_mut(hw).enumerate());
    let ah_data = &ca_ah.data[..];
    let aw_data = &ca_aw.data[..];
    crate::parallel::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                while let Some((ch, out_plane)) = gate_queue
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .next()
                {
                    let in_plane = &src_data[ch * hw..(ch + 1) * hw];
                    let ah = &ah_data[ch * h..(ch + 1) * h];
                    let aw = &aw_data[ch * width..(ch + 1) * width];
                    for y in 0..h {
                        coord_att_mul_row(
                            &mut out_plane[y * width..(y + 1) * width],
                            &in_plane[y * width..(y + 1) * width],
                            aw,
                            ah[y],
                        );
                    }
                }
            });
        }
    });

    scratch.ca_cat = ca_cat;
    scratch.ca_mid = ca_mid;
    scratch.ca_fh = ca_fh;
    scratch.ca_fw = ca_fw;
    scratch.ca_ah = ca_ah;
    scratch.ca_aw = ca_aw;
}

/// Concatenate multiple tensors with matching `(h, w)` along the channel axis.
pub fn concat_channels(inputs: &[&Tensor], out: &mut Tensor) {
    debug_assert!(!inputs.is_empty());
    let h = inputs[0].h;
    let w = inputs[0].w;
    let total_c: usize = inputs.iter().map(|t| t.c).sum();
    out.resize_uninit_zero(total_c, h, w);

    let mut offset = 0usize;
    for t in inputs {
        debug_assert_eq!(t.h, h);
        debug_assert_eq!(t.w, w);
        let len = t.data.len();
        out.data[offset..offset + len].copy_from_slice(&t.data);
        offset += len;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(a: f32, b: f32, tol: f32) {
        assert!((a - b).abs() <= tol, "a={a}, b={b}, diff={}", (a - b).abs());
    }

    #[test]
    fn reflect_index_handles_mirror_and_tiny_lengths() {
        assert_eq!(reflect_index(-2, 5), 2);
        assert_eq!(reflect_index(-1, 5), 1);
        assert_eq!(reflect_index(0, 5), 0);
        assert_eq!(reflect_index(4, 5), 4);
        assert_eq!(reflect_index(5, 5), 3);
        assert_eq!(reflect_index(6, 5), 2);
        // Tiny length safety
        assert_eq!(reflect_index(-2, 1), 0);
        assert_eq!(reflect_index(3, 1), 0);
        assert_eq!(reflect_index(-2, 2), 0);
        assert_eq!(reflect_index(3, 2), 1);
    }

    #[test]
    fn convolution_bands_keep_full_image_halos_and_exact_sums() {
        let (h, w) = (53, 7);
        let mut input = Tensor::zeros(2, h, w);
        for (i, pixel) in input.data.iter_mut().enumerate() {
            *pixel = ((i * 13) % 79) as f32 / 37.0 - 1.0;
        }
        let mut kernel = Conv2dWeights::build(
            2,
            2,
            3,
            3,
            1,
            1,
            PadMode::Reflect,
            (0..36).map(|i| (i as f32 - 17.0) / 19.0).collect(),
            Some(vec![0.3, -0.7]),
        );
        let mut scratch = NnScratch::default();
        let mut output = Tensor::default();
        for mode in [PadMode::Reflect, PadMode::Zero] {
            kernel.pad_mode = mode;
            conv2d(&input, &kernel, &mut scratch, &mut output);
            for oc in 0..2 {
                for y in 0..h {
                    for x in 0..w {
                        let mut expected = kernel.bias.as_ref().unwrap()[oc];
                        for ic in 0..2 {
                            for ky in 0..3 {
                                for kx in 0..3 {
                                    let sy = (y + ky) as isize - 1;
                                    let sx = (x + kx) as isize - 1;
                                    let value = match mode {
                                        PadMode::Zero
                                            if !(0..h as isize).contains(&sy)
                                                || !(0..w as isize).contains(&sx) =>
                                        {
                                            0.0
                                        }
                                        PadMode::Zero => {
                                            input.channel(ic)[sy as usize * w + sx as usize]
                                        }
                                        PadMode::Reflect => input.channel(ic)
                                            [reflect_index(sy, h) * w + reflect_index(sx, w)],
                                    };
                                    expected +=
                                        kernel.weight[((oc * 2 + ic) * 3 + ky) * 3 + kx] * value;
                                }
                            }
                        }
                        assert_close(output.channel(oc)[y * w + x], expected, 1e-5);
                    }
                }
            }
            // Strip-windowed execution must match full-image conv2d bit-for-bit.
            let mut win_out = Tensor::default();
            for y0 in (0..h).step_by(11) {
                let y1 = (y0 + 11).min(h);
                conv2d_window(&input, 0, h, y0..y1, &kernel, &mut scratch, &mut win_out);
                for oc in 0..2 {
                    for y in y0..y1 {
                        for x in 0..w {
                            assert_eq!(
                                win_out.channel(oc)[(y - y0) * w + x].to_bits(),
                                output.channel(oc)[y * w + x].to_bits(),
                                "strip mismatch mode={mode:?} oc={oc} y={y} x={x}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn conv2d_reflect_constant_and_impulse() {
        // Constant input of 3.0 with all-ones 3x3 kernel + bias 1.5 => every pixel 3*9 + 1.5 = 28.5
        let mut src = Tensor::zeros(1, 4, 5);
        src.data.fill(3.0);
        let w = Conv2dWeights::build(
            1,
            1,
            3,
            3,
            1,
            1,
            PadMode::Reflect,
            vec![1.0; 9],
            Some(vec![1.5]),
        );
        let mut scratch = NnScratch::default();
        let mut out = Tensor::default();
        conv2d(&src, &w, &mut scratch, &mut out);
        assert_eq!((out.c, out.h, out.w), (1, 4, 5));
        for &v in &out.data {
            assert_close(v, 28.5, 1e-5);
        }
    }

    #[test]
    fn group_norm_matches_hand_derived_stats() {
        // 2 channels, 1 group, 1x2 spatial => 4 values [1, 3, 5, 7], mean=4, var=5
        let mut t = Tensor {
            c: 2,
            h: 1,
            w: 2,
            data: vec![1.0, 3.0, 5.0, 7.0],
        };
        let gn = GroupNormWeights {
            num_groups: 1,
            channels: 2,
            weight: vec![2.0, 1.0],
            bias: vec![0.5, -1.0],
        };
        group_norm_inplace(&mut t, &gn, 0.0);
        let inv_std = 1.0 / 5.0_f32.sqrt();
        assert_close(t.data[0], (1.0 - 4.0) * inv_std * 2.0 + 0.5, 1e-5);
        assert_close(t.data[1], (3.0 - 4.0) * inv_std * 2.0 + 0.5, 1e-5);
        assert_close(t.data[2], (5.0 - 4.0) * inv_std * 1.0 - 1.0, 1e-5);
        assert_close(t.data[3], (7.0 - 4.0) * inv_std * 1.0 - 1.0, 1e-5);
    }

    #[test]
    fn adaptive_avg_pool_and_bilinear_resize_exact() {
        // 1x4x4 values 0..16 pooled to 2x2 => quadrants [2.5, 4.5, 10.5, 12.5]
        let t = Tensor {
            c: 1,
            h: 4,
            w: 4,
            data: (0..16).map(|i| i as f32).collect(),
        };
        let mut out = Tensor::default();
        adaptive_avg_pool2d(&t, 2, 2, &mut out);
        assert_close(out.data[0], 2.5, 1e-6);
        assert_close(out.data[1], 4.5, 1e-6);
        assert_close(out.data[2], 10.5, 1e-6);
        assert_close(out.data[3], 12.5, 1e-6);

        // Linear ramp resized with align_corners=true reproduces exact ramp.
        let ramp = Tensor {
            c: 1,
            h: 1,
            w: 3,
            data: vec![0.0, 1.0, 2.0],
        };
        bilinear_resize(&ramp, 1, 5, true, &mut out);
        for (i, &v) in out.data.iter().enumerate() {
            assert_close(v, i as f32 * 0.5, 1e-6);
        }
    }
}
