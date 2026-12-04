//! Full Style #0 photofinishing pipeline (`D_gain` -> `D_GTM` -> `D_LTM` ->
//! `D_chroma` -> `D_gamma`) built on shared pure-Rust NN primitives.
//!
//! Reference: Afifi et al. (arXiv:2512.08564v4), Section 2.3 and Appendix C–D.

use core::fmt;
use std::sync::atomic::{AtomicBool, Ordering};

use how_far::{PhaseSpec, Stages, StopReason, Total, prelude::*};
use whereat::prelude::*;

use crate::checkpoint::{Binder, CheckpointError, ParameterStore};
use crate::config::{ConfigError, ModelConfig, PadMode};
use crate::image::{ResourceEstimate, ResourceLimits, RgbImageMut, RgbImageRef, resolve_threads};
use crate::ltm::{LtmError, LtmModel, LtmWorkspace};
use crate::nn::{
    Conv2dWeights, CoordAttWeights, GroupNormWeights, LinearWeights, MbConvWeights, NnScratch,
    Tensor, adaptive_avg_pool2d, bilinear_resize_rgb_hwc_to_chw,
    bilinear_resize_rgb_hwc_to_ycbcr_chw, concat_channels, conv2d, coord_att_forward,
    group_norm_inplace, leaky_relu_inplace, linear, mbconv_forward, softplus_scalar, tanh_inplace,
};
use crate::nn_kernels::{apply_gamma_row_inplace, apply_gtm_row};
use crate::style::{
    StyleControls, StyleError, apply_cube_lut_rows_parallel, blend_ltm_with_gtm_parallel,
    blend_strength_with_linear_input_parallel,
};
use crate::{RGB_CHANNELS, sigmoid, try_resize_zero_f32};

const SCALAR_NET_SIZE: usize = 128;

/// Errors returned by [`PhotofinishModel`] binding or execution.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum PhotofinishError {
    /// Checkpoint validation or binding error.
    Checkpoint(CheckpointError),
    /// Error from the LTM stage.
    Ltm(LtmError),
    /// Invalid style control or `.cube` 3D LUT.
    Style(StyleError),
    /// Invalid runtime configuration.
    Config(ConfigError),
    /// Invalid image dimensions (`width == 0`, `height == 0`, or overflow).
    InvalidDimensions {
        /// Width in pixels.
        width: usize,
        /// Height in pixels.
        height: usize,
    },
    /// Input RGB slice length mismatch.
    LengthMismatch {
        /// Expected `f32` count (`height * width * 3`).
        expected: usize,
        /// Actual `f32` count.
        actual: usize,
    },
    /// Input image contained `NaN` or `±Inf`.
    NonFiniteInput {
        /// First non-finite element index.
        index: usize,
    },
    /// Output image dimensions do not match input dimensions.
    OutputDimensionMismatch {
        /// Input width in pixels.
        expected_width: usize,
        /// Input height in pixels.
        expected_height: usize,
        /// Output width in pixels.
        actual_width: usize,
        /// Output height in pixels.
        actual_height: usize,
    },
    /// Estimated peak workspace memory exceeds caller's [`ResourceLimits::max_workspace_bytes`].
    ResourceLimitExceeded {
        /// Estimated peak workspace memory in bytes.
        estimated_bytes: u64,
        /// Caller-configured maximum workspace bytes.
        limit_bytes: u64,
    },
    /// Input pixel count exceeds caller's [`ResourceLimits::max_pixels`].
    PixelLimitExceeded {
        /// Input pixel count (`width * height`).
        pixels: u64,
        /// Caller-configured maximum pixels.
        limit_pixels: u64,
    },
    /// Fallible workspace allocation failed.
    OutOfMemory {
        /// Requested allocation size in bytes.
        requested_bytes: usize,
    },
    /// Execution stopped cooperatively via the caller's [`how_far::Pulse`].
    Cancelled(StopReason),
}

impl fmt::Display for PhotofinishError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Checkpoint(e) => write!(f, "{e}"),
            Self::Ltm(e) => write!(f, "{e}"),
            Self::Style(e) => write!(f, "{e}"),
            Self::Config(e) => write!(f, "{e}"),
            Self::InvalidDimensions { width, height } => {
                write!(f, "invalid image dimensions {width}x{height}")
            }
            Self::LengthMismatch { expected, actual } => {
                write!(
                    f,
                    "lsrgb length mismatch: expected {expected}, got {actual}"
                )
            }
            Self::NonFiniteInput { index } => {
                write!(f, "lsrgb contains non-finite value at index {index}")
            }
            Self::OutputDimensionMismatch {
                expected_width,
                expected_height,
                actual_width,
                actual_height,
            } => write!(
                f,
                "output dimensions {actual_width}x{actual_height} do not match input {expected_width}x{expected_height}"
            ),
            Self::ResourceLimitExceeded {
                estimated_bytes,
                limit_bytes,
            } => write!(
                f,
                "estimated workspace {estimated_bytes} bytes exceeds limit {limit_bytes} bytes"
            ),
            Self::PixelLimitExceeded {
                pixels,
                limit_pixels,
            } => write!(f, "input pixel count {pixels} exceeds limit {limit_pixels}"),
            Self::OutOfMemory { requested_bytes } => {
                write!(f, "out of memory allocating {requested_bytes} bytes")
            }
            Self::Cancelled(reason) => write!(f, "photofinish inference stopped: {reason}"),
        }
    }
}

impl std::error::Error for PhotofinishError {}

impl From<CheckpointError> for PhotofinishError {
    fn from(e: CheckpointError) -> Self {
        Self::Checkpoint(e)
    }
}

impl From<ConfigError> for PhotofinishError {
    fn from(e: ConfigError) -> Self {
        Self::Config(e)
    }
}

impl From<LtmError> for PhotofinishError {
    fn from(e: LtmError) -> Self {
        match e {
            LtmError::Cancelled(reason) => Self::Cancelled(reason),
            LtmError::OutOfMemory { requested_bytes } => Self::OutOfMemory { requested_bytes },
            other => Self::Ltm(other),
        }
    }
}

impl From<StyleError> for PhotofinishError {
    fn from(e: StyleError) -> Self {
        Self::Style(e)
    }
}

impl AsStopReason for PhotofinishError {
    fn as_stop_reason(&self) -> Option<StopReason> {
        match self {
            Self::Cancelled(reason) => Some(*reason),
            Self::Ltm(e) => e.as_stop_reason(),
            _ => None,
        }
    }
}

/// Shared scalar-predictor architecture used for both `D_gain` and `D_gamma` (App. C.3 / Fig. 19).
#[derive(Debug, Clone)]
struct ScalarNetWeights {
    conv0: Conv2dWeights,
    gn0: GroupNormWeights,
    mbconv: MbConvWeights,
    ca: CoordAttWeights,
    conv1: Conv2dWeights,
    conv2: Conv2dWeights,
    fc: LinearWeights,
}

impl ScalarNetWeights {
    fn bind(
        binder: &mut Binder<'_>,
        prefix: &str,
        ca_gn_groups: usize,
    ) -> Result<Self, At<CheckpointError>> {
        Ok(Self {
            conv0: Conv2dWeights::bind(
                binder,
                &format!("{prefix}.conv0"),
                3,
                10,
                3,
                3,
                1,
                1,
                PadMode::Reflect,
            )
            .at()?,
            gn0: GroupNormWeights::bind(binder, &format!("{prefix}.gn0"), 2, 10).at()?,
            mbconv: MbConvWeights::bind(binder, &format!("{prefix}.mbconv"), 10).at()?,
            ca: CoordAttWeights::bind(binder, &format!("{prefix}.ca"), 10, 4, ca_gn_groups).at()?,
            conv1: Conv2dWeights::bind(
                binder,
                &format!("{prefix}.conv1"),
                10,
                20,
                3,
                3,
                1,
                1,
                PadMode::Reflect,
            )
            .at()?,
            conv2: Conv2dWeights::bind(
                binder,
                &format!("{prefix}.conv2"),
                20,
                20,
                3,
                3,
                1,
                1,
                PadMode::Reflect,
            )
            .at()?,
            fc: LinearWeights::bind(binder, &format!("{prefix}.fc"), 20, 1).at()?,
        })
    }

    fn forward_sigmoid(
        &self,
        rgb_128: &Tensor,
        cfg: &ModelConfig,
        nn: &mut NnScratch,
        buf_a: &mut Tensor,
        buf_b: &mut Tensor,
        fc_out: &mut Vec<f32>,
    ) -> f32 {
        let slope = cfg.leaky_relu_slope;
        let eps = cfg.gn_eps;

        conv2d(rgb_128, &self.conv0, nn, buf_a);
        group_norm_inplace(buf_a, &self.gn0, eps);
        leaky_relu_inplace(buf_a, slope);

        mbconv_forward(buf_a, &self.mbconv, slope, nn, buf_b);
        coord_att_forward(buf_b, &self.ca, slope, eps, nn, buf_a);

        conv2d(buf_a, &self.conv1, nn, buf_b);
        leaky_relu_inplace(buf_b, slope);
        adaptive_avg_pool2d(buf_b, 32, 32, buf_a);

        conv2d(buf_a, &self.conv2, nn, buf_b);
        leaky_relu_inplace(buf_b, slope);
        adaptive_avg_pool2d(buf_b, 1, 1, buf_a);

        linear(&buf_a.data, &self.fc, fc_out);
        sigmoid(fc_out[0] as f64) as f32
    }
}

/// Global Tone-Mapping network (`D_GTM`, App. C.4 / Fig. 20).
#[derive(Debug, Clone)]
struct GtmNetWeights {
    conv0: Conv2dWeights,
    gn0: GroupNormWeights,
    mbconv: MbConvWeights,
    ca: CoordAttWeights,
    conv1: Conv2dWeights,
    conv2: Conv2dWeights,
    conv3: Conv2dWeights,
    conv4: Conv2dWeights,
    fc: LinearWeights,
}

impl GtmNetWeights {
    fn bind(
        binder: &mut Binder<'_>,
        prefix: &str,
        ca_gn_groups: usize,
    ) -> Result<Self, At<CheckpointError>> {
        Ok(Self {
            conv0: Conv2dWeights::bind(
                binder,
                &format!("{prefix}.conv0"),
                3,
                10,
                3,
                3,
                1,
                1,
                PadMode::Reflect,
            )
            .at()?,
            gn0: GroupNormWeights::bind(binder, &format!("{prefix}.gn0"), 2, 10).at()?,
            mbconv: MbConvWeights::bind(binder, &format!("{prefix}.mbconv"), 10).at()?,
            ca: CoordAttWeights::bind(binder, &format!("{prefix}.ca"), 10, 4, ca_gn_groups).at()?,
            conv1: Conv2dWeights::bind(
                binder,
                &format!("{prefix}.conv1"),
                10,
                20,
                3,
                3,
                1,
                1,
                PadMode::Reflect,
            )
            .at()?,
            conv2: Conv2dWeights::bind(
                binder,
                &format!("{prefix}.conv2"),
                20,
                20,
                3,
                3,
                1,
                1,
                PadMode::Reflect,
            )
            .at()?,
            conv3: Conv2dWeights::bind(
                binder,
                &format!("{prefix}.conv3"),
                20,
                40,
                3,
                3,
                1,
                1,
                PadMode::Reflect,
            )
            .at()?,
            conv4: Conv2dWeights::bind(
                binder,
                &format!("{prefix}.conv4"),
                40,
                40,
                3,
                3,
                1,
                1,
                PadMode::Reflect,
            )
            .at()?,
            fc: LinearWeights::bind(binder, &format!("{prefix}.fc"), 40, 3).at()?,
        })
    }

    fn forward(
        &self,
        gain_128: &Tensor,
        cfg: &ModelConfig,
        nn: &mut NnScratch,
        buf_a: &mut Tensor,
        buf_b: &mut Tensor,
        fc_out: &mut Vec<f32>,
    ) -> [f32; 3] {
        let slope = cfg.leaky_relu_slope;
        let eps = cfg.gn_eps;

        conv2d(gain_128, &self.conv0, nn, buf_a);
        group_norm_inplace(buf_a, &self.gn0, eps);
        leaky_relu_inplace(buf_a, slope);

        mbconv_forward(buf_a, &self.mbconv, slope, nn, buf_b);
        coord_att_forward(buf_b, &self.ca, slope, eps, nn, buf_a);

        conv2d(buf_a, &self.conv1, nn, buf_b);
        leaky_relu_inplace(buf_b, slope);

        conv2d(buf_b, &self.conv2, nn, buf_a);
        leaky_relu_inplace(buf_a, slope);
        adaptive_avg_pool2d(buf_a, 16, 16, buf_b);

        conv2d(buf_b, &self.conv3, nn, buf_a);
        leaky_relu_inplace(buf_a, slope);
        adaptive_avg_pool2d(buf_a, 4, 4, buf_b);

        conv2d(buf_b, &self.conv4, nn, buf_a);
        leaky_relu_inplace(buf_a, slope);
        adaptive_avg_pool2d(buf_a, 1, 1, buf_b);

        linear(&buf_b.data, &self.fc, fc_out);
        let beta = cfg.ltm_softplus_beta as f64;
        let thresh = cfg.ltm_softplus_threshold as f64;
        [
            softplus_scalar(fc_out[0] as f64, beta, thresh) as f32,
            softplus_scalar(fc_out[1] as f64, beta, thresh) as f32,
            softplus_scalar(fc_out[2] as f64, beta, thresh) as f32,
        ]
    }
}

/// Chroma-mapping network (`D_chroma`, App. C.6 / Fig. 22 + App. D).
#[derive(Debug, Clone)]
struct ChromaNetWeights {
    // Hist subnetwork
    hist_conv0: Conv2dWeights,
    hist_gn0: GroupNormWeights,
    hist_conv1: Conv2dWeights,
    hist_conv2: Conv2dWeights,
    // Luminance guidance subnetwork
    luma_conv0: Conv2dWeights,
    luma_gn0: GroupNormWeights,
    luma_ca: CoordAttWeights,
    luma_mbconv: MbConvWeights,
    luma_conv1: Conv2dWeights,
    luma_fc: LinearWeights,
    // Encoder
    enc_conv0: Conv2dWeights,
    enc_gn0: GroupNormWeights,
    enc_conv1: Conv2dWeights,
    enc_mbconv: MbConvWeights,
    enc_conv2: Conv2dWeights,
    enc_ca: CoordAttWeights,
    // Decoder
    dec_conv0: Conv2dWeights,
    dec_gn0: GroupNormWeights,
    dec_conv1: Conv2dWeights,
    dec_mbconv: MbConvWeights,
    dec_conv2: Conv2dWeights,
    dec_head: Conv2dWeights,
    // Base LuT: stored in CHW `(2, N_h, N_h)`
    base_lut: Vec<f32>,
    lut_bins: usize,
}

impl ChromaNetWeights {
    fn bind(
        binder: &mut Binder<'_>,
        prefix: &str,
        cfg: &ModelConfig,
    ) -> Result<Self, At<CheckpointError>> {
        let ca_g = cfg.ca_gn_groups;
        let (base_shape, base_lut) = binder.require_any(&format!("{prefix}.base_lut")).at()?;
        let lut_bins = match base_shape.as_slice() {
            [1, 2, h, w] if h == w && *h >= 2 => *h,
            [2, h, w] if h == w && *h >= 2 => *h,
            _ => {
                return Err(at!(CheckpointError::UnexpectedShape {
                    name: format!("{prefix}.base_lut"),
                    expected: "[1, 2, N_h, N_h] or [2, N_h, N_h]".to_string(),
                    actual: base_shape,
                }));
            }
        };

        let hist_conv0 = Conv2dWeights::bind(
            binder,
            &format!("{prefix}.hist.conv0"),
            1,
            8,
            3,
            3,
            1,
            1,
            PadMode::Reflect,
        )
        .at()?;
        let hist_gn0 = GroupNormWeights::bind(binder, &format!("{prefix}.hist.gn0"), 2, 8).at()?;
        let hist_conv1 = Conv2dWeights::bind_infer_cout(
            binder,
            &format!("{prefix}.hist.conv1"),
            8,
            3,
            3,
            1,
            PadMode::Reflect,
        )
        .at()?;
        let hist_conv2 = Conv2dWeights::bind(
            binder,
            &format!("{prefix}.hist.conv2"),
            hist_conv1.c_out,
            4,
            1,
            1,
            1,
            1,
            PadMode::Zero,
        )
        .at()?;

        let luma_conv0 = Conv2dWeights::bind(
            binder,
            &format!("{prefix}.luma.conv0"),
            1,
            8,
            3,
            3,
            1,
            1,
            PadMode::Reflect,
        )
        .at()?;
        let luma_gn0 = GroupNormWeights::bind(binder, &format!("{prefix}.luma.gn0"), 2, 8).at()?;
        let luma_ca =
            CoordAttWeights::bind(binder, &format!("{prefix}.luma.ca"), 8, 2, ca_g).at()?;
        let luma_mbconv = MbConvWeights::bind(binder, &format!("{prefix}.luma.mbconv"), 8).at()?;
        let luma_conv1 = Conv2dWeights::bind(
            binder,
            &format!("{prefix}.luma.conv1"),
            8,
            8,
            3,
            3,
            1,
            1,
            cfg.chroma_luma_conv1_pad,
        )
        .at()?;
        let luma_fc = LinearWeights::bind(binder, &format!("{prefix}.luma.fc"), 8, 28).at()?;

        let enc_conv0 = Conv2dWeights::bind(
            binder,
            &format!("{prefix}.enc.conv0"),
            6,
            28,
            3,
            3,
            1,
            1,
            PadMode::Reflect,
        )
        .at()?;
        let enc_gn0 = GroupNormWeights::bind(binder, &format!("{prefix}.enc.gn0"), 4, 28).at()?;
        let enc_conv1 = Conv2dWeights::bind(
            binder,
            &format!("{prefix}.enc.conv1"),
            28,
            28,
            3,
            3,
            1,
            1,
            PadMode::Reflect,
        )
        .at()?;
        let enc_mbconv = MbConvWeights::bind(binder, &format!("{prefix}.enc.mbconv"), 28).at()?;
        let enc_conv2 = Conv2dWeights::bind(
            binder,
            &format!("{prefix}.enc.conv2"),
            28,
            28,
            3,
            3,
            1,
            1,
            PadMode::Reflect,
        )
        .at()?;
        let enc_ca =
            CoordAttWeights::bind(binder, &format!("{prefix}.enc.ca"), 28, 4, ca_g).at()?;

        let dec_conv0 = Conv2dWeights::bind(
            binder,
            &format!("{prefix}.dec.conv0"),
            28,
            28,
            3,
            3,
            1,
            1,
            PadMode::Reflect,
        )
        .at()?;
        let dec_gn0 = GroupNormWeights::bind(binder, &format!("{prefix}.dec.gn0"), 4, 28).at()?;
        let dec_conv1 = Conv2dWeights::bind(
            binder,
            &format!("{prefix}.dec.conv1"),
            28,
            28,
            3,
            3,
            1,
            1,
            PadMode::Reflect,
        )
        .at()?;
        let dec_mbconv = MbConvWeights::bind(binder, &format!("{prefix}.dec.mbconv"), 28).at()?;
        let dec_conv2 = Conv2dWeights::bind(
            binder,
            &format!("{prefix}.dec.conv2"),
            28,
            28,
            3,
            3,
            1,
            1,
            PadMode::Reflect,
        )
        .at()?;
        let dec_head = Conv2dWeights::bind(
            binder,
            &format!("{prefix}.dec.head"),
            28,
            2,
            1,
            1,
            1,
            1,
            PadMode::Zero,
        )
        .at()?;

        Ok(Self {
            hist_conv0,
            hist_gn0,
            hist_conv1,
            hist_conv2,
            luma_conv0,
            luma_gn0,
            luma_ca,
            luma_mbconv,
            luma_conv1,
            luma_fc,
            enc_conv0,
            enc_gn0,
            enc_conv1,
            enc_mbconv,
            enc_conv2,
            enc_ca,
            dec_conv0,
            dec_gn0,
            dec_conv1,
            dec_mbconv,
            dec_conv2,
            dec_head,
            base_lut,
            lut_bins,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn predict_lut(
        &self,
        ycbcr_128: &Tensor,
        cfg: &ModelConfig,
        nn: &mut NnScratch,
        buf_a: &mut Tensor,
        buf_b: &mut Tensor,
        enc_out: &mut Tensor,
        hpos: &mut Tensor,
        y_plane: &mut Tensor,
        fc_out: &mut Vec<f32>,
        lut_out: &mut Tensor,
    ) {
        let slope = cfg.leaky_relu_slope;
        let eps = cfg.gn_eps;
        let nh = self.lut_bins;

        // 1. Differentiable 2D CbCr histogram `(1, N_h, N_h)` with layout `(Cb bin, Cr bin)`.
        compute_cbcr_histogram(
            ycbcr_128.channel(1),
            ycbcr_128.channel(2),
            nh,
            cfg.hist_sigma,
            cfg.hist_eps,
            buf_a,
        );

        // 2. Hist branch: conv0 -> gn0 -> LeakyReLU -> conv1 -> LeakyReLU -> conv2 -> Tanh
        conv2d(buf_a, &self.hist_conv0, nn, buf_b);
        group_norm_inplace(buf_b, &self.hist_gn0, eps);
        leaky_relu_inplace(buf_b, slope);
        conv2d(buf_b, &self.hist_conv1, nn, buf_a);
        leaky_relu_inplace(buf_a, slope);
        conv2d(buf_a, &self.hist_conv2, nn, buf_b);
        tanh_inplace(buf_b);

        // 3. Identity positional coordinates `(2, N_h, N_h)`: Cb changes by row, Cr by col.
        build_hpos(nh, hpos);
        concat_channels(&[buf_b, hpos], buf_a);

        // 4. Encoder -> `(28, N_h, N_h)`
        conv2d(buf_a, &self.enc_conv0, nn, buf_b);
        group_norm_inplace(buf_b, &self.enc_gn0, eps);
        leaky_relu_inplace(buf_b, slope);
        conv2d(buf_b, &self.enc_conv1, nn, buf_a);
        leaky_relu_inplace(buf_a, slope);
        mbconv_forward(buf_a, &self.enc_mbconv, slope, nn, buf_b);
        conv2d(buf_b, &self.enc_conv2, nn, buf_a);
        leaky_relu_inplace(buf_a, slope);
        coord_att_forward(buf_a, &self.enc_ca, slope, eps, nn, enc_out);

        // 5. Luminance guidance branch on `Y_128` -> 28-D sigmoid gate.
        y_plane.resize_uninit_zero(1, ycbcr_128.h, ycbcr_128.w);
        y_plane.data.copy_from_slice(ycbcr_128.channel(0));
        conv2d(y_plane, &self.luma_conv0, nn, buf_a);
        group_norm_inplace(buf_a, &self.luma_gn0, eps);
        leaky_relu_inplace(buf_a, slope);
        coord_att_forward(buf_a, &self.luma_ca, slope, eps, nn, buf_b);
        mbconv_forward(buf_b, &self.luma_mbconv, slope, nn, buf_a);
        adaptive_avg_pool2d(buf_a, 8, 8, buf_b);
        conv2d(buf_b, &self.luma_conv1, nn, buf_a);
        leaky_relu_inplace(buf_a, slope);
        adaptive_avg_pool2d(buf_a, 1, 1, buf_b);
        linear(&buf_b.data, &self.luma_fc, fc_out);

        // Channel-wise modulation of encoder features by sigmoid(luma_fc).
        let nh_sq = nh * nh;
        for (ch, &logit) in fc_out.iter().enumerate().take(28) {
            let gate = sigmoid(logit as f64) as f32;
            let plane = &mut enc_out.data[ch * nh_sq..(ch + 1) * nh_sq];
            for v in plane.iter_mut() {
                *v *= gate;
            }
        }

        // 6. Decoder -> residual `(2, N_h, N_h)` with Tanh + base_lut.
        conv2d(enc_out, &self.dec_conv0, nn, buf_a);
        group_norm_inplace(buf_a, &self.dec_gn0, eps);
        leaky_relu_inplace(buf_a, slope);
        conv2d(buf_a, &self.dec_conv1, nn, buf_b);
        leaky_relu_inplace(buf_b, slope);
        mbconv_forward(buf_b, &self.dec_mbconv, slope, nn, buf_a);
        conv2d(buf_a, &self.dec_conv2, nn, buf_b);
        leaky_relu_inplace(buf_b, slope);
        conv2d(buf_b, &self.dec_head, nn, lut_out);
        tanh_inplace(lut_out);

        for (dst, &base) in lut_out.data.iter_mut().zip(self.base_lut.iter()) {
            *dst += base;
        }
    }
}

/// Complete bound Style #0 photofinishing pipeline (`D_gain`, `D_GTM`, `D_LTM`,
/// `D_chroma`, `D_gamma`).
#[derive(Debug, Clone)]
pub struct PhotofinishModel {
    gain: ScalarNetWeights,
    gtm: GtmNetWeights,
    ltm: LtmModel,
    chroma: ChromaNetWeights,
    gamma: ScalarNetWeights,
    config: ModelConfig,
}

impl PhotofinishModel {
    /// Bind all Style #0 photofinishing tensors from `store` and verify every tensor
    /// in the checkpoint is accounted for.
    pub fn bind(store: &ParameterStore, config: ModelConfig) -> Result<Self, At<PhotofinishError>> {
        config.validate().map_err_at(PhotofinishError::from)?;
        let mut binder = Binder::new(store);
        let gain = ScalarNetWeights::bind(&mut binder, "gain", config.ca_gn_groups)
            .map_err_at(PhotofinishError::from)?;
        let gtm = GtmNetWeights::bind(&mut binder, "gtm", config.ca_gn_groups)
            .map_err_at(PhotofinishError::from)?;
        let ltm = LtmModel::bind_with_binder(&mut binder, config.clone())
            .map_err_at(PhotofinishError::from)?;
        let chroma = ChromaNetWeights::bind(&mut binder, "chroma", &config)
            .map_err_at(PhotofinishError::from)?;
        let gamma = ScalarNetWeights::bind(&mut binder, "gamma", config.ca_gn_groups)
            .map_err_at(PhotofinishError::from)?;

        let leftover = binder.unconsumed_with_prefix("");
        if !leftover.is_empty() {
            return Err(at!(PhotofinishError::Config(ConfigError::InvalidValue {
                key: "checkpoint".to_string(),
                message: format!(
                    "unconsumed tensors in Style #0 checkpoint: {}",
                    leftover.join(", ")
                ),
            })));
        }
        Ok(Self {
            gain,
            gtm,
            ltm,
            chroma,
            gamma,
            config,
        })
    }

    /// Runtime configuration bound to this model.
    #[must_use]
    pub const fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Estimate peak workspace RAM, output size, and approximate MACs for a `width x height` image.
    pub fn estimate_resources(
        &self,
        width: usize,
        height: usize,
    ) -> Result<ResourceEstimate, At<PhotofinishError>> {
        let ltm_est = self
            .ltm
            .estimate_resources(width, height)
            .map_err_at(PhotofinishError::from)?;
        let hw = (width as u64)
            .checked_mul(height as u64)
            .ok_or_else(|| at!(PhotofinishError::InvalidDimensions { width, height }))?;
        let rgb_bytes = hw.saturating_mul((RGB_CHANNELS * 4) as u64);
        // Workspace holds gain_rgb + gtm_rgb + srgb_out (worst-case for run_into) + small 128x128 buffers (~4 MiB) + LTM workspace.
        let fixed_small_bytes = 4 * 1024 * 1024_u64;
        let peak_workspace_bytes = ltm_est
            .peak_workspace_bytes
            .saturating_add(rgb_bytes.saturating_mul(3))
            .saturating_add(fixed_small_bytes);
        // Fixed 128x128 D_gain + D_GTM + D_chroma + D_gamma MACs (~140M) plus LTM MACs.
        let fixed_small_macs = 140_000_000_u64;
        Ok(ResourceEstimate {
            peak_workspace_bytes,
            output_bytes: rgb_bytes,
            estimated_macs: ltm_est.estimated_macs.saturating_add(fixed_small_macs),
        })
    }

    /// Run the full Style #0 photofinishing pipeline on HWC linear sRGB `lsrgb`
    /// and return HWC display sRGB, reusing buffers in `ws` across calls.
    pub fn run(
        &self,
        width: usize,
        height: usize,
        lsrgb: &[f32],
        ws: &mut PhotofinishWorkspace,
        pulse: &dyn Pulse,
    ) -> Result<PhotofinishOutput, At<PhotofinishError>> {
        let out_ref = self.run_into(width, height, lsrgb, ws, pulse).at()?;
        Ok(PhotofinishOutput {
            gain_factor: out_ref.gain_factor,
            gtm_params: out_ref.gtm_params,
            gamma_factor: out_ref.gamma_factor,
            srgb: out_ref.srgb.to_vec(),
        })
    }

    /// Run the full Style #0 photofinishing pipeline on validated strided RGB buffers,
    /// enforcing `limits` before allocating workspace memory and never touching row padding.
    pub fn run_strided(
        &self,
        input: RgbImageRef<'_>,
        output: &mut RgbImageMut<'_>,
        ws: &mut PhotofinishWorkspace,
        limits: &ResourceLimits,
        pulse: &dyn Pulse,
    ) -> Result<PhotofinishSummary, At<PhotofinishError>> {
        self.run_strided_with_style(input, output, ws, limits, &StyleControls::default(), pulse)
            .at()
    }

    /// Run the photofinishing pipeline on validated strided RGB buffers with zero-retraining
    /// modular [`StyleControls`] (look presets, per-stage overrides, `.cube` 3D LUTs).
    ///
    /// When `style.is_identity()` is true, output is 100% bit-identical to [`Self::run_strided`].
    pub fn run_strided_with_style(
        &self,
        input: RgbImageRef<'_>,
        output: &mut RgbImageMut<'_>,
        ws: &mut PhotofinishWorkspace,
        limits: &ResourceLimits,
        style: &StyleControls,
        pulse: &dyn Pulse,
    ) -> Result<PhotofinishSummary, At<PhotofinishError>> {
        style.validate().map_err_at(PhotofinishError::from)?;
        let width = input.width();
        let height = input.height();
        if output.width() != width || output.height() != height {
            return Err(at!(PhotofinishError::OutputDimensionMismatch {
                expected_width: width,
                expected_height: height,
                actual_width: output.width(),
                actual_height: output.height(),
            }));
        }
        let pixels = (width as u64)
            .checked_mul(height as u64)
            .ok_or_else(|| at!(PhotofinishError::InvalidDimensions { width, height }))?;
        if let Some(limit_pixels) = limits.max_pixels
            && pixels > limit_pixels
        {
            return Err(at!(PhotofinishError::PixelLimitExceeded {
                pixels,
                limit_pixels,
            }));
        }
        if let Some(limit_bytes) = limits.max_workspace_bytes {
            let est = self.estimate_resources(width, height).at()?;
            if est.peak_workspace_bytes > limit_bytes {
                return Err(at!(PhotofinishError::ResourceLimitExceeded {
                    estimated_bytes: est.peak_workspace_bytes,
                    limit_bytes,
                }));
            }
        }
        // Validate finiteness of active pixels only (never read row padding).
        let row_elems = width * RGB_CHANNELS;
        for y in 0..height {
            if (y & 63) == 0 {
                pulse
                    .check()
                    .map_err(|r| at!(PhotofinishError::Cancelled(r)))?;
            }
            let row = input.row(y);
            for (x_off, &v) in row.iter().enumerate() {
                if !v.is_finite() {
                    return Err(at!(PhotofinishError::NonFiniteInput {
                        index: y * row_elems + x_off,
                    }));
                }
            }
        }
        pulse
            .check()
            .map_err(|r| at!(PhotofinishError::Cancelled(r)))?;

        let threads = limits.resolved_threads();
        let out_stride = output.row_stride_f32();
        self.run_pipeline_strided_core(
            input.raw_data(),
            input.row_stride_f32(),
            output.raw_data_mut(),
            out_stride,
            width,
            height,
            style,
            ws,
            threads,
            pulse,
        )
        .at()
    }

    /// Run the full Style #0 photofinishing pipeline into `ws` without cloning output (single-threaded).
    pub fn run_into<'w>(
        &self,
        width: usize,
        height: usize,
        lsrgb: &[f32],
        ws: &'w mut PhotofinishWorkspace,
        pulse: &dyn Pulse,
    ) -> Result<PhotofinishOutputRef<'w>, At<PhotofinishError>> {
        self.run_into_with_threads(width, height, lsrgb, ws, 1, pulse)
            .at()
    }

    /// Run the full Style #0 photofinishing pipeline into `ws` with explicit worker thread count
    /// (`0` = auto available parallelism; `1` = single-threaded). Output is bit-exact across thread counts.
    pub fn run_into_with_threads<'w>(
        &self,
        width: usize,
        height: usize,
        lsrgb: &[f32],
        ws: &'w mut PhotofinishWorkspace,
        threads: usize,
        pulse: &dyn Pulse,
    ) -> Result<PhotofinishOutputRef<'w>, At<PhotofinishError>> {
        self.run_into_with_style(
            width,
            height,
            lsrgb,
            ws,
            threads,
            &StyleControls::default(),
            pulse,
        )
        .at()
    }

    /// Run the photofinishing pipeline into `ws` with explicit thread count and zero-retraining
    /// modular [`StyleControls`] (presets, per-stage controls, `.cube` 3D LUTs).
    ///
    /// When `style.is_identity()` is true, output is 100% bit-identical to [`Self::run_into_with_threads`].
    #[allow(clippy::too_many_arguments)]
    pub fn run_into_with_style<'w>(
        &self,
        width: usize,
        height: usize,
        lsrgb: &[f32],
        ws: &'w mut PhotofinishWorkspace,
        threads: usize,
        style: &StyleControls,
        pulse: &dyn Pulse,
    ) -> Result<PhotofinishOutputRef<'w>, At<PhotofinishError>> {
        style.validate().map_err_at(PhotofinishError::from)?;
        validate_lsrgb(width, height, lsrgb).at()?;
        pulse
            .check()
            .map_err(|r| at!(PhotofinishError::Cancelled(r)))?;

        let threads = resolve_threads(threads);
        let row_elems = width * RGB_CHANNELS;
        let n_vals = height * row_elems;
        let mut srgb_out = core::mem::take(&mut ws.srgb_out);
        let resize_res = try_resize_zero_f32(&mut srgb_out, n_vals)
            .map_err(|requested_bytes| at!(PhotofinishError::OutOfMemory { requested_bytes }));
        if let Err(err) = resize_res {
            ws.srgb_out = srgb_out;
            return Err(err);
        }

        let summary_res = self.run_pipeline_strided_core(
            lsrgb,
            row_elems,
            &mut srgb_out,
            row_elems,
            width,
            height,
            style,
            ws,
            threads,
            pulse,
        );
        ws.srgb_out = srgb_out;
        let summary = summary_res.at()?;

        Ok(PhotofinishOutputRef {
            gain_factor: summary.gain_factor,
            gtm_params: summary.gtm_params,
            gamma_factor: summary.gamma_factor,
            srgb: &ws.srgb_out,
        })
    }

    /// Unified 5-stage `how-far` pipeline writing directly into caller or workspace strided `out_rgb`.
    #[allow(clippy::too_many_arguments)]
    fn run_pipeline_strided_core(
        &self,
        in_rgb: &[f32],
        in_stride: usize,
        out_rgb: &mut [f32],
        out_stride: usize,
        width: usize,
        height: usize,
        style: &StyleControls,
        ws: &mut PhotofinishWorkspace,
        threads: usize,
        pulse: &dyn Pulse,
    ) -> Result<PhotofinishSummary, At<PhotofinishError>> {
        let row_elems = width * RGB_CHANNELS;
        let n_vals = height * row_elems;
        let is_identity = style.is_identity();

        let (stages, [gain_key, gtm_key, ltm_key, chroma_key, gamma_key]) = Stages::define(
            pulse,
            [
                PhaseSpec::new("gain", 2, Total::Unknown),
                PhaseSpec::new("gtm", 3, Total::Unknown),
                PhaseSpec::new("ltm", 85, Total::Unknown),
                PhaseSpec::new("chroma", 6, Total::Unknown),
                PhaseSpec::new("gamma", 4, Total::Unknown),
            ],
        );

        let is_stop = |e: &At<PhotofinishError>| e.error().as_stop_reason().is_some();
        stages.complete_with_classified(is_stop, |stages| {
            // Stage 1: Digital Gain (direct strided HWC -> 128x128 bilinear -> D_gain -> [0.25, 4.0]).
            let gain_stage = stages.begin(gain_key);
            let gain_res: Result<f32, At<PhotofinishError>> = (|| {
                gain_stage
                    .check()
                    .map_err(|r| at!(PhotofinishError::Cancelled(r)))?;
                bilinear_resize_rgb_hwc_to_chw(
                    in_rgb,
                    height,
                    width,
                    in_stride,
                    SCALAR_NET_SIZE,
                    SCALAR_NET_SIZE,
                    self.config.resize_align_corners,
                    &mut ws.rgb_128,
                );
                let gain_sig = self.gain.forward_sigmoid(
                    &ws.rgb_128,
                    &self.config,
                    &mut ws.nn,
                    &mut ws.buf_a,
                    &mut ws.buf_b,
                    &mut ws.fc_out,
                );
                let base_gain = 0.25_f32 + 3.75_f32 * gain_sig;
                let gain_factor = if is_identity {
                    base_gain
                } else {
                    style.resolve_gain(base_gain)
                };
                try_resize_zero_f32(&mut ws.gain_rgb, n_vals).map_err(|requested_bytes| {
                    at!(PhotofinishError::OutOfMemory { requested_bytes })
                })?;
                let mut should_cancel = || gain_stage.check().is_err();
                let res = apply_gain_strided_rows_parallel(
                    in_rgb,
                    in_stride,
                    &mut ws.gain_rgb,
                    row_elems,
                    height,
                    gain_factor,
                    threads,
                    &mut should_cancel,
                );
                if let Err(err) = res {
                    return Err(preserve_pf_stop_reason(err, &gain_stage));
                }
                gain_stage
                    .check()
                    .map_err(|r| at!(PhotofinishError::Cancelled(r)))?;
                Ok(gain_factor)
            })();
            let gain_factor = gain_stage.complete_classified(gain_res, is_stop)?;

            // Stage 2: Global Tone Mapping (128x128 bilinear -> D_GTM -> (a, b, c) -> f_TM).
            let gtm_stage = stages.begin(gtm_key);
            let gtm_res: Result<[f32; 3], At<PhotofinishError>> = (|| {
                gtm_stage
                    .check()
                    .map_err(|r| at!(PhotofinishError::Cancelled(r)))?;
                // Scaling linear RGB commutes with linear resize, so scale rgb_128 directly.
                for v in &mut ws.rgb_128.data {
                    *v *= gain_factor;
                }
                let gtm_params = self.gtm.forward(
                    &ws.rgb_128,
                    &self.config,
                    &mut ws.nn,
                    &mut ws.buf_a,
                    &mut ws.buf_b,
                    &mut ws.fc_out,
                );
                try_resize_zero_f32(&mut ws.gtm_rgb, n_vals).map_err(|requested_bytes| {
                    at!(PhotofinishError::OutOfMemory { requested_bytes })
                })?;
                let mut should_cancel = || gtm_stage.check().is_err();
                let res = apply_gtm_rows_parallel(
                    &mut ws.gtm_rgb,
                    &ws.gain_rgb,
                    row_elems,
                    height,
                    gtm_params,
                    threads,
                    &mut should_cancel,
                );
                if let Err(err) = res {
                    return Err(preserve_pf_stop_reason(err, &gtm_stage));
                }
                gtm_stage
                    .check()
                    .map_err(|r| at!(PhotofinishError::Cancelled(r)))?;
                Ok(gtm_params)
            })();
            let gtm_params = gtm_stage.complete_classified(gtm_res, is_stop)?;

            // Stage 3: Local Tone Mapping (D_LTM). If `ltm_strength == 0.0`, skip D_LTM cleanly.
            let ltm_k = if is_identity {
                1.0
            } else {
                style.effective_ltm_strength()
            };
            if ltm_k == 0.0 {
                let _ = ltm_key;
                stages.skip();
                let dst = ws.ltm_ws.ltm_rgb_mut();
                try_resize_zero_f32(dst, n_vals).map_err(|requested_bytes| {
                    at!(PhotofinishError::OutOfMemory { requested_bytes })
                })?;
                dst.copy_from_slice(&ws.gtm_rgb);
            } else {
                let ltm_stage = stages.begin(ltm_key);
                let ltm_res: Result<(), At<PhotofinishError>> = (|| {
                    let _ = self
                        .ltm
                        .predict_and_render_into_with_threads_validated(
                            width,
                            height,
                            &ws.gain_rgb,
                            &ws.gtm_rgb,
                            &mut ws.ltm_ws,
                            threads,
                            &ltm_stage,
                        )
                        .map_err_at(PhotofinishError::from)?;
                    if ltm_k != 1.0 {
                        blend_ltm_with_gtm_parallel(
                            ws.ltm_ws.ltm_rgb_mut(),
                            &ws.gtm_rgb,
                            ltm_k,
                            threads,
                        );
                    }
                    ltm_stage
                        .check()
                        .map_err(|r| at!(PhotofinishError::Cancelled(r)))?;
                    Ok(())
                })();
                ltm_stage.complete_classified(ltm_res, is_stop)?;
            }

            // Stage 4: Chroma LuT prediction + fused BT.709 RGB -> YCbCr -> LuT -> RGB.
            let chroma_stage = stages.begin(chroma_key);
            let chroma_res: Result<(), At<PhotofinishError>> = (|| {
                chroma_stage
                    .check()
                    .map_err(|r| at!(PhotofinishError::Cancelled(r)))?;
                let ltm_rgb = ws.ltm_ws.ltm_rgb_slice();
                bilinear_resize_rgb_hwc_to_ycbcr_chw(
                    ltm_rgb,
                    height,
                    width,
                    SCALAR_NET_SIZE,
                    SCALAR_NET_SIZE,
                    self.config.resize_align_corners,
                    &mut ws.rgb_128,
                );
                self.chroma.predict_lut(
                    &ws.rgb_128,
                    &self.config,
                    &mut ws.nn,
                    &mut ws.buf_a,
                    &mut ws.buf_b,
                    &mut ws.enc_out,
                    &mut ws.hpos,
                    &mut ws.y_plane,
                    &mut ws.fc_out,
                    &mut ws.lut_out,
                );
                if !is_identity {
                    style.modulate_chroma_lut(&ws.hpos, &mut ws.lut_out);
                }
                chroma_stage
                    .check()
                    .map_err(|r| at!(PhotofinishError::Cancelled(r)))?;
                let mut should_cancel = || chroma_stage.check().is_err();
                let res = apply_chroma_lut_from_rgb_hwc_rows_parallel(
                    ltm_rgb,
                    &ws.lut_out,
                    width,
                    height,
                    out_rgb,
                    out_stride,
                    threads,
                    &mut should_cancel,
                );
                if let Err(err) = res {
                    return Err(preserve_pf_stop_reason(err, &chroma_stage));
                }
                chroma_stage
                    .check()
                    .map_err(|r| at!(PhotofinishError::Cancelled(r)))?;
                Ok(())
            })();
            chroma_stage.complete_classified(chroma_res, is_stop)?;

            // Stage 5: Display Gamma (+ optional 3D .cube LUT and global strength blend).
            let gamma_stage = stages.begin(gamma_key);
            let gamma_res: Result<f32, At<PhotofinishError>> = (|| {
                gamma_stage
                    .check()
                    .map_err(|r| at!(PhotofinishError::Cancelled(r)))?;
                bilinear_resize_rgb_hwc_to_chw(
                    out_rgb,
                    height,
                    width,
                    out_stride,
                    SCALAR_NET_SIZE,
                    SCALAR_NET_SIZE,
                    self.config.resize_align_corners,
                    &mut ws.rgb_128,
                );
                let gamma_sig = self.gamma.forward_sigmoid(
                    &ws.rgb_128,
                    &self.config,
                    &mut ws.nn,
                    &mut ws.buf_a,
                    &mut ws.buf_b,
                    &mut ws.fc_out,
                );
                let base_gamma = 1.2_f32 + 1.8_f32 * gamma_sig;
                let gamma_factor = if is_identity {
                    base_gamma
                } else {
                    style.resolve_gamma(base_gamma)
                };
                let inv_gamma = 1.0_f32 / gamma_factor;

                let mut should_cancel = || gamma_stage.check().is_err();
                let res = apply_gamma_rows_parallel(
                    out_rgb,
                    out_stride,
                    row_elems,
                    height,
                    inv_gamma,
                    threads,
                    &mut should_cancel,
                );
                if let Err(err) = res {
                    return Err(preserve_pf_stop_reason(err, &gamma_stage));
                }

                if !is_identity {
                    if let Some(cube_lut) = style.cube_lut() {
                        let mut should_cancel = || gamma_stage.check().is_err();
                        if !apply_cube_lut_rows_parallel(
                            cube_lut,
                            out_rgb,
                            out_stride,
                            row_elems,
                            height,
                            threads,
                            &mut should_cancel,
                        ) {
                            return Err(preserve_pf_stop_reason(
                                at!(PhotofinishError::Cancelled(StopReason::Cancelled)),
                                &gamma_stage,
                            ));
                        }
                    }
                    if style.strength() != 1.0 {
                        blend_strength_with_linear_input_parallel(
                            in_rgb,
                            in_stride,
                            out_rgb,
                            out_stride,
                            row_elems,
                            height,
                            style.strength(),
                            threads,
                        );
                    }
                }
                gamma_stage
                    .check()
                    .map_err(|r| at!(PhotofinishError::Cancelled(r)))?;
                Ok(gamma_factor)
            })();
            let gamma_factor = gamma_stage.complete_classified(gamma_res, is_stop)?;

            Ok(PhotofinishSummary {
                gain_factor,
                gtm_params,
                gamma_factor,
            })
        })
    }
}

/// Reusable scratch buffers across [`PhotofinishModel`] calls.
#[derive(Debug, Default)]
pub struct PhotofinishWorkspace {
    nn: NnScratch,
    ltm_ws: LtmWorkspace,
    rgb_128: Tensor,
    buf_a: Tensor,
    buf_b: Tensor,
    enc_out: Tensor,
    hpos: Tensor,
    y_plane: Tensor,
    lut_out: Tensor,
    fc_out: Vec<f32>,
    gain_rgb: Vec<f32>,
    gtm_rgb: Vec<f32>,
    srgb_out: Vec<f32>,
}

/// Owned output from [`PhotofinishModel::run`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PhotofinishOutput {
    gain_factor: f32,
    gtm_params: [f32; 3],
    gamma_factor: f32,
    srgb: Vec<f32>,
}

impl PhotofinishOutput {
    /// Predicted global digital gain `d_g in [0.25, 4.0]`.
    #[must_use]
    pub const fn gain_factor(&self) -> f32 {
        self.gain_factor
    }

    /// Predicted global tone-curve parameters `(a_GTM, b_GTM, c_GTM)`.
    #[must_use]
    pub const fn gtm_params(&self) -> [f32; 3] {
        self.gtm_params
    }

    /// Predicted display gamma factor `gamma in [1.2, 3.0]` (applied as `x^(1/gamma)`).
    #[must_use]
    pub const fn gamma_factor(&self) -> f32 {
        self.gamma_factor
    }

    /// Output display sRGB image `(H, W, 3)` HWC.
    #[must_use]
    pub fn srgb(&self) -> &[f32] {
        &self.srgb
    }

    /// Consume and return the output display sRGB buffer `(H, W, 3)` HWC.
    #[must_use]
    pub fn into_srgb(self) -> Vec<f32> {
        self.srgb
    }
}

/// Scalar stage outputs returned by [`PhotofinishModel::run_strided`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct PhotofinishSummary {
    gain_factor: f32,
    gtm_params: [f32; 3],
    gamma_factor: f32,
}

impl PhotofinishSummary {
    /// Predicted global digital gain `d_g in [0.25, 4.0]`.
    #[must_use]
    pub const fn gain_factor(&self) -> f32 {
        self.gain_factor
    }

    /// Predicted global tone-curve parameters `(a_GTM, b_GTM, c_GTM)`.
    #[must_use]
    pub const fn gtm_params(&self) -> [f32; 3] {
        self.gtm_params
    }

    /// Predicted display gamma factor `gamma in [1.2, 3.0]` (applied as `x^(1/gamma)`).
    #[must_use]
    pub const fn gamma_factor(&self) -> f32 {
        self.gamma_factor
    }
}

/// Borrowed output pointing directly into [`PhotofinishWorkspace`].
#[derive(Debug)]
#[non_exhaustive]
pub struct PhotofinishOutputRef<'a> {
    gain_factor: f32,
    gtm_params: [f32; 3],
    gamma_factor: f32,
    srgb: &'a [f32],
}

impl<'a> PhotofinishOutputRef<'a> {
    /// Predicted global digital gain `d_g in [0.25, 4.0]`.
    #[must_use]
    pub const fn gain_factor(&self) -> f32 {
        self.gain_factor
    }

    /// Predicted global tone-curve parameters `(a_GTM, b_GTM, c_GTM)`.
    #[must_use]
    pub const fn gtm_params(&self) -> [f32; 3] {
        self.gtm_params
    }

    /// Predicted display gamma factor `gamma in [1.2, 3.0]`.
    #[must_use]
    pub const fn gamma_factor(&self) -> f32 {
        self.gamma_factor
    }

    /// Output display sRGB image `(H, W, 3)` HWC.
    #[must_use]
    pub const fn srgb(&self) -> &'a [f32] {
        self.srgb
    }
}

#[inline]
fn preserve_pf_stop_reason(err: At<PhotofinishError>, pulse: &dyn Pulse) -> At<PhotofinishError> {
    if matches!(err.error(), PhotofinishError::Cancelled(_))
        && let Err(reason) = pulse.check()
    {
        return err.map_error(|_| PhotofinishError::Cancelled(reason));
    }
    err
}

/// Linear BT.709 RGB (HWC) -> planar YCbCr (CHW) (kept for unit testing).
#[cfg(test)]
fn rgb_hwc_to_ycbcr_chw(rgb_hwc: &[f32], h: usize, w: usize, out: &mut Tensor) {
    let hw = h * w;
    out.resize_uninit_zero(3, h, w);
    for p in 0..hw {
        let base = p * 3;
        let r = rgb_hwc[base];
        let g = rgb_hwc[base + 1];
        let b = rgb_hwc[base + 2];
        out.data[p] = 0.2126_f32 * r + 0.7152_f32 * g + 0.0722_f32 * b;
        out.data[hw + p] = -0.114572_f32 * r - 0.385428_f32 * g + 0.5_f32 * b;
        out.data[2 * hw + p] = 0.5_f32 * r - 0.454153_f32 * g - 0.045847_f32 * b;
    }
}

/// Differentiable 2D CbCr Gaussian histogram (Appendix D, Eq. 20–23).
///
/// Layout is `(1, N_h, N_h)` with row index = Cb bin and col index = Cr bin.
fn compute_cbcr_histogram(
    cb_plane: &[f32],
    cr_plane: &[f32],
    nh: usize,
    sigma: f32,
    eps: f32,
    out: &mut Tensor,
) {
    debug_assert_eq!(cb_plane.len(), cr_plane.len());
    let centers: Vec<f64> = (0..nh)
        .map(|i| -0.5 + (i as f64) / ((nh - 1) as f64))
        .collect();
    let inv_two_sigma_sq = 1.0 / (2.0 * (sigma as f64) * (sigma as f64));

    let mut hist = vec![0.0_f64; nh * nh];
    let mut w_cb = vec![0.0_f64; nh];
    let mut w_cr = vec![0.0_f64; nh];

    for (&cb, &cr) in cb_plane.iter().zip(cr_plane.iter()) {
        let cb64 = cb as f64;
        let cr64 = cr as f64;
        for (k, &c) in centers.iter().enumerate() {
            let db = cb64 - c;
            let dr = cr64 - c;
            w_cb[k] = (-db * db * inv_two_sigma_sq).exp();
            w_cr[k] = (-dr * dr * inv_two_sigma_sq).exp();
        }
        for i in 0..nh {
            let wb = w_cb[i];
            let row = &mut hist[i * nh..(i + 1) * nh];
            for j in 0..nh {
                row[j] += wb * w_cr[j];
            }
        }
    }

    let total: f64 = hist.iter().sum();
    let inv_denom = 1.0 / (total + eps as f64);

    out.resize_uninit_zero(1, nh, nh);
    for (dst, &h_val) in out.data.iter_mut().zip(hist.iter()) {
        *dst = (h_val * inv_denom).sqrt() as f32;
    }
}

/// Identity coordinate planes `H_pos (2, N_h, N_h)`: plane 0 = Cb (varies by row),
/// plane 1 = Cr (varies by col), endpoints `-0.5..0.5`.
fn build_hpos(nh: usize, out: &mut Tensor) {
    out.resize_uninit_zero(2, nh, nh);
    let nh_sq = nh * nh;
    for i in 0..nh {
        let cb = (-0.5 + (i as f64) / ((nh - 1) as f64)) as f32;
        for j in 0..nh {
            let cr = (-0.5 + (j as f64) / ((nh - 1) as f64)) as f32;
            out.data[i * nh + j] = cb;
            out.data[nh_sq + i * nh + j] = cr;
        }
    }
}

/// Apply fused BT.709 RGB -> YCbCr -> 2D chroma LuT -> inverse BT.709 RGB to one row.
#[inline]
fn apply_chroma_lut_row(
    src_row: &[f32],
    dst_row: &mut [f32],
    lut_cb: &[f32],
    lut_cr: &[f32],
    nh: usize,
    scale: f64,
) {
    let w = src_row.len() / RGB_CHANNELS;
    debug_assert_eq!(dst_row.len(), w * RGB_CHANNELS);
    for p in 0..w {
        let base = p * 3;
        let r = src_row[base];
        let g = src_row[base + 1];
        let b = src_row[base + 2];
        let y_val = 0.2126_f32 * r + 0.7152_f32 * g + 0.0722_f32 * b;
        let cb = -0.114572_f32 * r - 0.385428_f32 * g + 0.5_f32 * b;
        let cr = 0.5_f32 * r - 0.454153_f32 * g - 0.045847_f32 * b;

        let gx = ((cb.clamp(-0.5, 0.5) as f64) + 0.5) * scale;
        let gy = ((cr.clamp(-0.5, 0.5) as f64) + 0.5) * scale;

        let x0 = (gx.floor() as usize).min(nh - 1);
        let x1 = (x0 + 1).min(nh - 1);
        let fx = gx - x0 as f64;

        let y0 = (gy.floor() as usize).min(nh - 1);
        let y1 = (y0 + 1).min(nh - 1);
        let fy = gy - y0 as f64;

        let idx00 = y0 * nh + x0;
        let idx01 = y0 * nh + x1;
        let idx10 = y1 * nh + x0;
        let idx11 = y1 * nh + x1;

        let cb_top = lut_cb[idx00] as f64 + (lut_cb[idx01] as f64 - lut_cb[idx00] as f64) * fx;
        let cb_bot = lut_cb[idx10] as f64 + (lut_cb[idx11] as f64 - lut_cb[idx10] as f64) * fx;
        let cb_new = (cb_top + (cb_bot - cb_top) * fy) as f32;

        let cr_top = lut_cr[idx00] as f64 + (lut_cr[idx01] as f64 - lut_cr[idx00] as f64) * fx;
        let cr_bot = lut_cr[idx10] as f64 + (lut_cr[idx11] as f64 - lut_cr[idx10] as f64) * fx;
        let cr_new = (cr_top + (cr_bot - cr_top) * fy) as f32;

        dst_row[base] = (y_val + 1.5748_f32 * cr_new).clamp(0.0, 1.0);
        dst_row[base + 1] = (y_val - 0.1873_f32 * cb_new - 0.4681_f32 * cr_new).clamp(0.0, 1.0);
        dst_row[base + 2] = (y_val + 1.8556_f32 * cb_new).clamp(0.0, 1.0);
    }
}

/// Multiply strided `src` rows by `gain_factor` into packed `dst` rows, optionally in parallel.
#[allow(clippy::too_many_arguments)]
fn apply_gain_strided_rows_parallel(
    src: &[f32],
    src_stride: usize,
    dst: &mut [f32],
    row_elems: usize,
    height: usize,
    gain_factor: f32,
    threads: usize,
    should_cancel: &mut impl FnMut() -> bool,
) -> Result<(), At<PhotofinishError>> {
    let workers = threads.min(height).max(1);
    if workers <= 1 || height < 64 {
        for y in 0..height {
            if (y & 63) == 0 && should_cancel() {
                return Err(at!(PhotofinishError::Cancelled(StopReason::Cancelled)));
            }
            let s0 = y * src_stride;
            let d0 = y * row_elems;
            for (d, &s) in dst[d0..d0 + row_elems]
                .iter_mut()
                .zip(&src[s0..s0 + row_elems])
            {
                *d = s * gain_factor;
            }
        }
        return Ok(());
    }

    let chunk_rows = height.div_ceil(workers);
    let cancelled = AtomicBool::new(false);
    crate::parallel::scope(|s| {
        let mut iter = dst.chunks_mut(chunk_rows * row_elems).enumerate();
        let first = iter.next();
        for (chunk_idx, dst_chunk) in iter {
            let y0 = chunk_idx * chunk_rows;
            let rows = dst_chunk.len() / row_elems;
            let cancel_ref = &cancelled;
            s.spawn(move || {
                for dy in 0..rows {
                    if (dy & 63) == 0 && cancel_ref.load(Ordering::Relaxed) {
                        return;
                    }
                    let y = y0 + dy;
                    let s0 = y * src_stride;
                    let d0 = dy * row_elems;
                    for (d, &v) in dst_chunk[d0..d0 + row_elems]
                        .iter_mut()
                        .zip(&src[s0..s0 + row_elems])
                    {
                        *d = v * gain_factor;
                    }
                }
            });
        }
        if let Some((chunk_idx, dst_chunk)) = first {
            let y0 = chunk_idx * chunk_rows;
            let rows = dst_chunk.len() / row_elems;
            for dy in 0..rows {
                if (dy & 63) == 0 && should_cancel() {
                    cancelled.store(true, Ordering::Relaxed);
                    return;
                }
                let y = y0 + dy;
                let s0 = y * src_stride;
                let d0 = dy * row_elems;
                for (d, &v) in dst_chunk[d0..d0 + row_elems]
                    .iter_mut()
                    .zip(&src[s0..s0 + row_elems])
                {
                    *d = v * gain_factor;
                }
            }
        }
    });
    if cancelled.load(Ordering::Relaxed) || should_cancel() {
        return Err(at!(PhotofinishError::Cancelled(StopReason::Cancelled)));
    }
    Ok(())
}

/// Apply global tone curve `f_TM` row-by-row, optionally in parallel (bit-exact across threads).
fn apply_gtm_rows_parallel(
    gtm_rgb: &mut [f32],
    gain_rgb: &[f32],
    row_elems: usize,
    height: usize,
    gtm_params: [f32; 3],
    threads: usize,
    should_cancel: &mut impl FnMut() -> bool,
) -> Result<(), At<PhotofinishError>> {
    let workers = threads.min(height).max(1);
    if workers <= 1 || height < 32 {
        for y in 0..height {
            if (y & 63) == 0 && should_cancel() {
                return Err(at!(PhotofinishError::Cancelled(StopReason::Cancelled)));
            }
            let r0 = y * row_elems;
            let r1 = r0 + row_elems;
            apply_gtm_row(
                &mut gtm_rgb[r0..r1],
                &gain_rgb[r0..r1],
                gtm_params[0],
                gtm_params[1],
                gtm_params[2],
            );
        }
        return Ok(());
    }

    let chunk_rows = height.div_ceil(workers);
    let cancelled = AtomicBool::new(false);
    crate::parallel::scope(|s| {
        let mut iter = gtm_rgb.chunks_mut(chunk_rows * row_elems).enumerate();
        let first = iter.next();
        for (chunk_idx, dst_chunk) in iter {
            let y0 = chunk_idx * chunk_rows;
            let rows = dst_chunk.len() / row_elems;
            let cancel_ref = &cancelled;
            s.spawn(move || {
                for dy in 0..rows {
                    if (dy & 63) == 0 && cancel_ref.load(Ordering::Relaxed) {
                        return;
                    }
                    let y = y0 + dy;
                    let s0 = y * row_elems;
                    let d0 = dy * row_elems;
                    apply_gtm_row(
                        &mut dst_chunk[d0..d0 + row_elems],
                        &gain_rgb[s0..s0 + row_elems],
                        gtm_params[0],
                        gtm_params[1],
                        gtm_params[2],
                    );
                }
            });
        }
        if let Some((chunk_idx, dst_chunk)) = first {
            let y0 = chunk_idx * chunk_rows;
            let rows = dst_chunk.len() / row_elems;
            for dy in 0..rows {
                if (dy & 63) == 0 && should_cancel() {
                    cancelled.store(true, Ordering::Relaxed);
                    return;
                }
                let y = y0 + dy;
                let s0 = y * row_elems;
                let d0 = dy * row_elems;
                apply_gtm_row(
                    &mut dst_chunk[d0..d0 + row_elems],
                    &gain_rgb[s0..s0 + row_elems],
                    gtm_params[0],
                    gtm_params[1],
                    gtm_params[2],
                );
            }
        }
    });
    if cancelled.load(Ordering::Relaxed) || should_cancel() {
        return Err(at!(PhotofinishError::Cancelled(StopReason::Cancelled)));
    }
    Ok(())
}

/// Fused BT.709 RGB -> YCbCr -> 2D chroma LuT lookup -> inverse BT.709 RGB (clipped `[0, 1]`),
/// processing row chunks in parallel without ever touching strided row padding.
#[allow(clippy::too_many_arguments)]
fn apply_chroma_lut_from_rgb_hwc_rows_parallel(
    ltm_rgb_hwc: &[f32],
    lut: &Tensor,
    width: usize,
    height: usize,
    out_rgb_hwc: &mut [f32],
    out_stride_f32: usize,
    threads: usize,
    should_cancel: &mut impl FnMut() -> bool,
) -> Result<(), At<PhotofinishError>> {
    let nh = lut.h;
    debug_assert_eq!(lut.c, 2);
    debug_assert_eq!(lut.w, nh);

    let lut_cb = lut.channel(0);
    let lut_cr = lut.channel(1);
    let scale = (nh - 1) as f64;
    let row_elems = width * RGB_CHANNELS;
    let workers = threads.min(height).max(1);

    if workers <= 1 || height < 32 {
        for y in 0..height {
            if (y & 63) == 0 && should_cancel() {
                return Err(at!(PhotofinishError::Cancelled(StopReason::Cancelled)));
            }
            let src_row = &ltm_rgb_hwc[y * row_elems..(y + 1) * row_elems];
            let dst_start = y * out_stride_f32;
            let dst_row = &mut out_rgb_hwc[dst_start..dst_start + row_elems];
            apply_chroma_lut_row(src_row, dst_row, lut_cb, lut_cr, nh, scale);
        }
        return Ok(());
    }

    // Clamp backing slice to exact required extent so `chunks_mut(chunk_rows * out_stride_f32)`
    // never yields an extra empty/padding-only tail chunk beyond row `height - 1`.
    let active_len = (height - 1) * out_stride_f32 + row_elems;
    let out_active = &mut out_rgb_hwc[..active_len];
    let chunk_rows = height.div_ceil(workers);
    let cancelled = AtomicBool::new(false);

    crate::parallel::scope(|s| {
        let mut iter = out_active
            .chunks_mut(chunk_rows * out_stride_f32)
            .enumerate();
        let first = iter.next();
        for (chunk_idx, dst_chunk) in iter {
            let y0 = chunk_idx * chunk_rows;
            let rows = (height - y0).min(chunk_rows);
            let cancel_ref = &cancelled;
            s.spawn(move || {
                for dy in 0..rows {
                    if (dy & 63) == 0 && cancel_ref.load(Ordering::Relaxed) {
                        return;
                    }
                    let y = y0 + dy;
                    let src_row = &ltm_rgb_hwc[y * row_elems..(y + 1) * row_elems];
                    let d0 = dy * out_stride_f32;
                    let dst_row = &mut dst_chunk[d0..d0 + row_elems];
                    apply_chroma_lut_row(src_row, dst_row, lut_cb, lut_cr, nh, scale);
                }
            });
        }
        if let Some((chunk_idx, dst_chunk)) = first {
            let y0 = chunk_idx * chunk_rows;
            let rows = (height - y0).min(chunk_rows);
            for dy in 0..rows {
                if (dy & 63) == 0 && should_cancel() {
                    cancelled.store(true, Ordering::Relaxed);
                    return;
                }
                let y = y0 + dy;
                let src_row = &ltm_rgb_hwc[y * row_elems..(y + 1) * row_elems];
                let d0 = dy * out_stride_f32;
                let dst_row = &mut dst_chunk[d0..d0 + row_elems];
                apply_chroma_lut_row(src_row, dst_row, lut_cb, lut_cr, nh, scale);
            }
        }
    });
    if cancelled.load(Ordering::Relaxed) || should_cancel() {
        return Err(at!(PhotofinishError::Cancelled(StopReason::Cancelled)));
    }
    Ok(())
}

/// Apply display gamma in-place across strided or packed RGB rows, optionally in parallel.
/// Never reads or writes trailing row padding beyond `row_elems`.
fn apply_gamma_rows_parallel(
    out_rgb_hwc: &mut [f32],
    out_stride_f32: usize,
    row_elems: usize,
    height: usize,
    inv_gamma: f32,
    threads: usize,
    should_cancel: &mut impl FnMut() -> bool,
) -> Result<(), At<PhotofinishError>> {
    let workers = threads.min(height).max(1);
    if workers <= 1 || height < 32 {
        for y in 0..height {
            if (y & 63) == 0 && should_cancel() {
                return Err(at!(PhotofinishError::Cancelled(StopReason::Cancelled)));
            }
            let r0 = y * out_stride_f32;
            apply_gamma_row_inplace(&mut out_rgb_hwc[r0..r0 + row_elems], inv_gamma);
        }
        return Ok(());
    }

    let active_len = (height - 1) * out_stride_f32 + row_elems;
    let out_active = &mut out_rgb_hwc[..active_len];
    let chunk_rows = height.div_ceil(workers);
    let cancelled = AtomicBool::new(false);

    crate::parallel::scope(|s| {
        let mut iter = out_active
            .chunks_mut(chunk_rows * out_stride_f32)
            .enumerate();
        let first = iter.next();
        for (chunk_idx, dst_chunk) in iter {
            let y0 = chunk_idx * chunk_rows;
            let rows = (height - y0).min(chunk_rows);
            let cancel_ref = &cancelled;
            s.spawn(move || {
                for dy in 0..rows {
                    if (dy & 63) == 0 && cancel_ref.load(Ordering::Relaxed) {
                        return;
                    }
                    let d0 = dy * out_stride_f32;
                    apply_gamma_row_inplace(&mut dst_chunk[d0..d0 + row_elems], inv_gamma);
                }
            });
        }
        if let Some((chunk_idx, dst_chunk)) = first {
            let y0 = chunk_idx * chunk_rows;
            let rows = (height - y0).min(chunk_rows);
            for dy in 0..rows {
                if (dy & 63) == 0 && should_cancel() {
                    cancelled.store(true, Ordering::Relaxed);
                    return;
                }
                let d0 = dy * out_stride_f32;
                apply_gamma_row_inplace(&mut dst_chunk[d0..d0 + row_elems], inv_gamma);
            }
        }
    });
    if cancelled.load(Ordering::Relaxed) || should_cancel() {
        return Err(at!(PhotofinishError::Cancelled(StopReason::Cancelled)));
    }
    Ok(())
}

/// Apply 2D chroma LuT `(2, N_h, N_h)` with `x = Cb`, `y = Cr` (`align_corners = true`,
/// clamped to `[-0.5, 0.5]`), preserve spatial `Y`, and convert back to RGB clipped `[0, 1]`.
#[cfg(test)]
fn apply_chroma_lut_and_to_rgb(ycbcr_chw: &Tensor, lut: &Tensor, out_rgb_hwc: &mut Vec<f32>) {
    let hw = ycbcr_chw.h * ycbcr_chw.w;
    let nh = lut.h;
    debug_assert_eq!(lut.c, 2);
    debug_assert_eq!(lut.w, nh);

    let y_plane = ycbcr_chw.channel(0);
    let cb_plane = ycbcr_chw.channel(1);
    let cr_plane = ycbcr_chw.channel(2);
    let lut_cb = lut.channel(0);
    let lut_cr = lut.channel(1);
    let scale = (nh - 1) as f64;

    out_rgb_hwc.resize(hw * RGB_CHANNELS, 0.0);

    for p in 0..hw {
        // Clamp Cb, Cr to [-0.5, 0.5]; normalized x = 2*Cb, y = 2*Cr in [-1, 1];
        // align_corners=true => coord = ((norm + 1) / 2) * (N_h - 1) = (val + 0.5) * (N_h - 1).
        let gx = ((cb_plane[p].clamp(-0.5, 0.5) as f64) + 0.5) * scale;
        let gy = ((cr_plane[p].clamp(-0.5, 0.5) as f64) + 0.5) * scale;

        let x0 = (gx.floor() as usize).min(nh - 1);
        let x1 = (x0 + 1).min(nh - 1);
        let fx = gx - x0 as f64;

        let y0 = (gy.floor() as usize).min(nh - 1);
        let y1 = (y0 + 1).min(nh - 1);
        let fy = gy - y0 as f64;

        let idx00 = y0 * nh + x0;
        let idx01 = y0 * nh + x1;
        let idx10 = y1 * nh + x0;
        let idx11 = y1 * nh + x1;

        let cb_top = lut_cb[idx00] as f64 + (lut_cb[idx01] as f64 - lut_cb[idx00] as f64) * fx;
        let cb_bot = lut_cb[idx10] as f64 + (lut_cb[idx11] as f64 - lut_cb[idx10] as f64) * fx;
        let cb_new = (cb_top + (cb_bot - cb_top) * fy) as f32;

        let cr_top = lut_cr[idx00] as f64 + (lut_cr[idx01] as f64 - lut_cr[idx00] as f64) * fx;
        let cr_bot = lut_cr[idx10] as f64 + (lut_cr[idx11] as f64 - lut_cr[idx10] as f64) * fx;
        let cr_new = (cr_top + (cr_bot - cr_top) * fy) as f32;

        let y_val = y_plane[p];
        let base = p * 3;
        out_rgb_hwc[base] = (y_val + 1.5748_f32 * cr_new).clamp(0.0, 1.0);
        out_rgb_hwc[base + 1] = (y_val - 0.1873_f32 * cb_new - 0.4681_f32 * cr_new).clamp(0.0, 1.0);
        out_rgb_hwc[base + 2] = (y_val + 1.8556_f32 * cb_new).clamp(0.0, 1.0);
    }
}

fn validate_lsrgb(width: usize, height: usize, lsrgb: &[f32]) -> Result<(), At<PhotofinishError>> {
    if width == 0 || height == 0 {
        return Err(at!(PhotofinishError::InvalidDimensions { width, height }));
    }
    let expected = height
        .checked_mul(width)
        .and_then(|n| n.checked_mul(RGB_CHANNELS))
        .ok_or_else(|| at!(PhotofinishError::InvalidDimensions { width, height }))?;
    if lsrgb.len() != expected {
        return Err(at!(PhotofinishError::LengthMismatch {
            expected,
            actual: lsrgb.len(),
        }));
    }
    for (idx, &v) in lsrgb.iter().enumerate() {
        if !v.is_finite() {
            return Err(at!(PhotofinishError::NonFiniteInput { index: idx }));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bt709_rgb_ycbcr_roundtrip_and_identity_lut() {
        let rgb = vec![
            0.0, 0.0, 0.0, // black
            1.0, 1.0, 1.0, // white
            0.8, 0.2, 0.4, // saturated midtone
            0.1, 0.7, 0.3, // green-ish
        ];
        let mut ycbcr = Tensor::default();
        rgb_hwc_to_ycbcr_chw(&rgb, 2, 2, &mut ycbcr);

        // Identity 2D LuT with x=Cb, y=Cr: lut[0, y, x] = c[x], lut[1, y, x] = c[y].
        let nh = 24;
        let mut lut = Tensor::zeros(2, nh, nh);
        let nh_sq = nh * nh;
        for y in 0..nh {
            let cr = (-0.5 + (y as f64) / ((nh - 1) as f64)) as f32;
            for x in 0..nh {
                let cb = (-0.5 + (x as f64) / ((nh - 1) as f64)) as f32;
                lut.data[y * nh + x] = cb;
                lut.data[nh_sq + y * nh + x] = cr;
            }
        }

        let mut back = Vec::new();
        apply_chroma_lut_and_to_rgb(&ycbcr, &lut, &mut back);
        for (a, b) in back.iter().zip(rgb.iter()) {
            assert!(
                (a - b).abs() < 2e-4,
                "BT.709 roundtrip mismatch: {a} vs {b}"
            );
        }
    }

    #[test]
    fn cbcr_histogram_is_unit_l2_normalized_and_peaked_at_input() {
        let cb = vec![0.0_f32; 16];
        let cr = vec![0.25_f32; 16];
        let mut hist = Tensor::default();
        compute_cbcr_histogram(&cb, &cr, 24, 0.075, 1e-8, &mut hist);
        assert_eq!((hist.c, hist.h, hist.w), (1, 24, 24));
        // Sum of squares should be ~1.0 (since H_hat = sqrt(H / (sum(H) + eps))).
        let sum_sq: f64 = hist.data.iter().map(|&v| (v as f64) * (v as f64)).sum();
        assert!((sum_sq - 1.0).abs() < 1e-5, "sum_sq={sum_sq}");

        // Peak must sit near Cb=0 (row ~11..12) and Cr=0.25 (col ~17..18).
        let (max_idx, _) = hist
            .data
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        let peak_row = max_idx / 24;
        let peak_col = max_idx % 24;
        assert!((11..=12).contains(&peak_row), "peak_row={peak_row}");
        assert!((17..=18).contains(&peak_col), "peak_col={peak_col}");
    }

    fn build_synthetic_style0_store() -> ParameterStore {
        use crate::checkpoint::ParameterStoreBuilder;

        fn add_conv(
            b: &mut ParameterStoreBuilder,
            p: &str,
            cout: usize,
            cin_pg: usize,
            k: usize,
            bias: bool,
        ) {
            b.add(
                format!("{p}.weight"),
                vec![cout, cin_pg, k, k],
                vec![0.005; cout * cin_pg * k * k],
            );
            if bias {
                b.add(format!("{p}.bias"), vec![cout], vec![0.0; cout]);
            }
        }
        fn add_gn(b: &mut ParameterStoreBuilder, p: &str, c: usize) {
            b.add(format!("{p}.weight"), vec![c], vec![1.0; c]);
            b.add(format!("{p}.bias"), vec![c], vec![0.0; c]);
        }
        fn add_fc(b: &mut ParameterStoreBuilder, p: &str, out_f: usize, in_f: usize) {
            b.add(
                format!("{p}.weight"),
                vec![out_f, in_f],
                vec![0.01; out_f * in_f],
            );
            b.add(format!("{p}.bias"), vec![out_f], vec![0.0; out_f]);
        }
        fn add_mb(b: &mut ParameterStoreBuilder, p: &str, c: usize) {
            add_conv(b, &format!("{p}.dw3"), c, 1, 3, true);
            add_conv(b, &format!("{p}.dw3_d2"), c, 1, 3, true);
            add_conv(b, &format!("{p}.dw5"), c, 1, 5, true);
            add_conv(b, &format!("{p}.pw1"), c, c, 1, true);
        }
        fn add_ca(b: &mut ParameterStoreBuilder, p: &str, c: usize, r: usize) {
            let mid = (c / r).max(8);
            add_conv(b, &format!("{p}.reduce"), mid, c, 1, false);
            add_gn(b, &format!("{p}.gn"), mid);
            add_conv(b, &format!("{p}.conv_h"), c, mid, 1, false);
            add_conv(b, &format!("{p}.conv_w"), c, mid, 1, false);
        }
        fn add_scalar_net(b: &mut ParameterStoreBuilder, p: &str) {
            add_conv(b, &format!("{p}.conv0"), 10, 3, 3, true);
            add_gn(b, &format!("{p}.gn0"), 10);
            add_mb(b, &format!("{p}.mbconv"), 10);
            add_ca(b, &format!("{p}.ca"), 10, 4);
            add_conv(b, &format!("{p}.conv1"), 20, 10, 3, true);
            add_conv(b, &format!("{p}.conv2"), 20, 20, 3, true);
            add_fc(b, &format!("{p}.fc"), 1, 20);
        }

        let mut b = ParameterStoreBuilder::new();
        add_scalar_net(&mut b, "gain");
        add_scalar_net(&mut b, "gamma");
        add_conv(&mut b, "gtm.conv0", 10, 3, 3, true);
        add_gn(&mut b, "gtm.gn0", 10);
        add_mb(&mut b, "gtm.mbconv", 10);
        add_ca(&mut b, "gtm.ca", 10, 4);
        add_conv(&mut b, "gtm.conv1", 20, 10, 3, true);
        add_conv(&mut b, "gtm.conv2", 20, 20, 3, true);
        add_conv(&mut b, "gtm.conv3", 40, 20, 3, true);
        add_conv(&mut b, "gtm.conv4", 40, 40, 3, true);
        add_fc(&mut b, "gtm.fc", 3, 40);
        for s in ["s1", "s2", "s4"] {
            let p = format!("ltm.guide.{s}");
            add_conv(&mut b, &format!("{p}.conv0"), 12, 1, 3, true);
            add_gn(&mut b, &format!("{p}.gn0"), 12);
            add_mb(&mut b, &format!("{p}.mbconv"), 12);
            add_ca(&mut b, &format!("{p}.ca"), 12, 4);
            add_conv(&mut b, &format!("{p}.conv1"), 24, 12, 3, true);
            add_conv(&mut b, &format!("{p}.conv2"), 24, 24, 3, true);
            add_conv(&mut b, &format!("{p}.conv3"), 24, 24, 3, true);
            add_conv(&mut b, &format!("{p}.conv4"), 24, 24, 1, true);
        }
        add_conv(&mut b, "ltm.guide.fuse_conv0", 24, 72, 3, true);
        add_conv(&mut b, "ltm.guide.fuse_conv1", 1, 24, 1, true);
        add_conv(&mut b, "ltm.grid.conv0", 24, 6, 3, true);
        add_gn(&mut b, "ltm.grid.gn0", 24);
        add_mb(&mut b, "ltm.grid.mbconv", 24);
        add_ca(&mut b, "ltm.grid.ca", 24, 4);
        add_conv(&mut b, "ltm.grid.conv2", 48, 24, 3, true);
        add_conv(&mut b, "ltm.grid.conv3", 48, 48, 3, true);
        add_gn(&mut b, "ltm.grid.gn3", 48);
        add_conv(&mut b, "ltm.grid.conv4", 48, 48, 3, true);
        add_gn(&mut b, "ltm.grid.gn4", 48);
        add_conv(&mut b, "ltm.grid.head", 18 * 5, 48, 1, true);
        b.add(
            "chroma.base_lut",
            vec![1, 2, 24, 24],
            vec![0.0; 2 * 24 * 24],
        );
        add_conv(&mut b, "chroma.hist.conv0", 8, 1, 3, true);
        add_gn(&mut b, "chroma.hist.gn0", 8);
        add_conv(&mut b, "chroma.hist.conv1", 8, 8, 3, true);
        add_conv(&mut b, "chroma.hist.conv2", 4, 8, 1, true);
        add_conv(&mut b, "chroma.luma.conv0", 8, 1, 3, true);
        add_gn(&mut b, "chroma.luma.gn0", 8);
        add_ca(&mut b, "chroma.luma.ca", 8, 2);
        add_mb(&mut b, "chroma.luma.mbconv", 8);
        add_conv(&mut b, "chroma.luma.conv1", 8, 8, 3, true);
        add_fc(&mut b, "chroma.luma.fc", 28, 8);
        add_conv(&mut b, "chroma.enc.conv0", 28, 6, 3, true);
        add_gn(&mut b, "chroma.enc.gn0", 28);
        add_conv(&mut b, "chroma.enc.conv1", 28, 28, 3, true);
        add_mb(&mut b, "chroma.enc.mbconv", 28);
        add_conv(&mut b, "chroma.enc.conv2", 28, 28, 3, true);
        add_ca(&mut b, "chroma.enc.ca", 28, 4);
        add_conv(&mut b, "chroma.dec.conv0", 28, 28, 3, true);
        add_gn(&mut b, "chroma.dec.gn0", 28);
        add_conv(&mut b, "chroma.dec.conv1", 28, 28, 3, true);
        add_mb(&mut b, "chroma.dec.mbconv", 28);
        add_conv(&mut b, "chroma.dec.conv2", 28, 28, 3, true);
        add_conv(&mut b, "chroma.dec.head", 2, 28, 1, true);
        b.build().unwrap()
    }

    struct AlwaysStop(StopReason);

    impl how_far::Stop for AlwaysStop {
        fn check(&self) -> Result<(), StopReason> {
            Err(self.0)
        }
    }

    #[test]
    fn photofinish_handles_singleton_tiny_extremes_workspace_reuse_and_errors() {
        use how_far::{NoPulse, StopOnly};

        let store = build_synthetic_style0_store();
        let cfg = ModelConfig::default()
            .with_ltm_grid_input_size(16)
            .with_ltm_grid_size(8);
        let model = PhotofinishModel::bind(&store, cfg).unwrap();
        let mut ws = PhotofinishWorkspace::default();

        // Singleton, tiny, and non-tile-aligned dimensions with darks, highlights, negatives.
        let extreme_pattern = [0.0_f32, 1e-7, -0.05, 0.18, 1.0, 4.0];
        let mut saved_13x11: Option<Vec<f32>> = None;
        for &(w, h) in &[(1, 1), (1, 5), (5, 1), (3, 2), (13, 11), (3, 2), (13, 11)] {
            let lsrgb: Vec<f32> = (0..h * w * 3)
                .map(|i| extreme_pattern[i % extreme_pattern.len()])
                .collect();
            let out = model.run(w, h, &lsrgb, &mut ws, &NoPulse).unwrap();
            assert_eq!(out.srgb().len(), h * w * 3);
            assert!(
                out.srgb()
                    .iter()
                    .all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0),
                "invalid output on {w}x{h}"
            );
            if (w, h) == (13, 11) {
                if let Some(ref prev) = saved_13x11 {
                    assert_eq!(
                        out.srgb(),
                        prev.as_slice(),
                        "workspace reuse changed output"
                    );
                } else {
                    saved_13x11 = Some(out.into_srgb());
                }
            }
        }

        // Validation and cancellation errors (including StopReason::TimedOut preservation).
        assert_eq!(
            model.run(0, 4, &[], &mut ws, &NoPulse).unwrap_err().error(),
            &PhotofinishError::InvalidDimensions {
                width: 0,
                height: 4
            }
        );
        assert_eq!(
            model
                .run(2, 2, &[0.5; 11], &mut ws, &NoPulse)
                .unwrap_err()
                .error(),
            &PhotofinishError::LengthMismatch {
                expected: 12,
                actual: 11
            }
        );
        let mut nan_img = vec![0.2_f32; 12];
        nan_img[7] = f32::INFINITY;
        assert_eq!(
            model
                .run(2, 2, &nan_img, &mut ws, &NoPulse)
                .unwrap_err()
                .error(),
            &PhotofinishError::NonFiniteInput { index: 7 }
        );
        let cancel_pulse = StopOnly::new(AlwaysStop(StopReason::Cancelled));
        let cancel_err = model
            .run(2, 2, &[0.2; 12], &mut ws, &cancel_pulse)
            .unwrap_err();
        assert_eq!(
            cancel_err.error(),
            &PhotofinishError::Cancelled(StopReason::Cancelled)
        );
        assert_eq!(
            cancel_err.error().as_stop_reason(),
            Some(StopReason::Cancelled)
        );
        let timeout_pulse = StopOnly::new(AlwaysStop(StopReason::TimedOut));
        let timeout_err = model
            .run(2, 2, &[0.2; 12], &mut ws, &timeout_pulse)
            .unwrap_err();
        assert_eq!(
            timeout_err.error(),
            &PhotofinishError::Cancelled(StopReason::TimedOut)
        );
        assert_eq!(
            timeout_err.error().as_stop_reason(),
            Some(StopReason::TimedOut)
        );
    }

    #[test]
    fn photofinish_run_strided_matches_packed_bit_exact_and_preserves_padding() {
        use how_far::NoPulse;

        let store = build_synthetic_style0_store();
        let cfg = ModelConfig::default()
            .with_ltm_grid_input_size(16)
            .with_ltm_grid_size(8);
        let model = PhotofinishModel::bind(&store, cfg).unwrap();
        let mut ws_packed = PhotofinishWorkspace::default();
        let mut ws_strided = PhotofinishWorkspace::default();

        let (w, h) = (17, 13);
        let row_elems = w * RGB_CHANNELS;
        let in_stride = row_elems + 11;
        let out_stride = row_elems + 19;

        let mut packed_in = vec![0.0_f32; h * row_elems];
        let mut strided_in = vec![f32::NAN; h * in_stride];
        for y in 0..h {
            for x in 0..row_elems {
                let v = ((y * 37 + x * 13) % 97) as f32 * 0.015 - 0.05;
                packed_in[y * row_elems + x] = v;
                strided_in[y * in_stride + x] = v;
            }
        }

        let packed_out = model
            .run(w, h, &packed_in, &mut ws_packed, &NoPulse)
            .unwrap();

        let sentinel = -42.25_f32;
        let mut strided_out = vec![sentinel; h * out_stride];
        let in_view = RgbImageRef::new(&strided_in, w, h, in_stride).unwrap();
        let mut out_view = RgbImageMut::new(&mut strided_out, w, h, out_stride).unwrap();
        let summary = model
            .run_strided(
                in_view,
                &mut out_view,
                &mut ws_strided,
                &ResourceLimits::new(),
                &NoPulse,
            )
            .unwrap();

        assert_eq!(
            summary.gain_factor().to_bits(),
            packed_out.gain_factor().to_bits()
        );
        assert_eq!(
            summary.gamma_factor().to_bits(),
            packed_out.gamma_factor().to_bits()
        );
        for k in 0..3 {
            assert_eq!(
                summary.gtm_params()[k].to_bits(),
                packed_out.gtm_params()[k].to_bits()
            );
        }
        for y in 0..h {
            let p_row = &packed_out.srgb()[y * row_elems..(y + 1) * row_elems];
            let s_row = &strided_out[y * out_stride..y * out_stride + row_elems];
            for (i, (&a, &b)) in p_row.iter().zip(s_row.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "strided mismatch at row {y} elem {i}: {a} vs {b}"
                );
            }
            for &pad in &strided_out[y * out_stride + row_elems..(y + 1) * out_stride] {
                assert_eq!(
                    pad.to_bits(),
                    sentinel.to_bits(),
                    "output row padding modified at row {y}"
                );
            }
        }
    }

    #[test]
    fn photofinish_resource_estimates_limits_and_non_strip_aligned_heights() {
        use how_far::NoPulse;

        let store = build_synthetic_style0_store();
        let cfg = ModelConfig::default()
            .with_ltm_grid_input_size(16)
            .with_ltm_grid_size(8);
        let model = PhotofinishModel::bind(&store, cfg).unwrap();

        let est = model.estimate_resources(1536, 2048).unwrap();
        assert_eq!(est.output_bytes(), 1536 * 2048 * 3 * 4);
        assert!(est.peak_workspace_bytes() > est.output_bytes());
        assert!(est.peak_workspace_bytes() < 1024 * 1024 * 1024);
        assert!(est.estimated_macs() > 1_000_000_000);

        let mut ws = PhotofinishWorkspace::default();
        let img = vec![0.25_f32; 8 * 8 * 3];
        let mut out_buf = vec![0.0_f32; 8 * 8 * 3];
        let in_view = RgbImageRef::from_packed(&img, 8, 8).unwrap();
        let mut out_view = RgbImageMut::from_packed(&mut out_buf, 8, 8).unwrap();

        // Pixel limit rejects before allocation.
        assert_eq!(
            model
                .run_strided(
                    in_view,
                    &mut out_view,
                    &mut ws,
                    &ResourceLimits::new().with_max_pixels(63),
                    &NoPulse
                )
                .unwrap_err()
                .error(),
            &PhotofinishError::PixelLimitExceeded {
                pixels: 64,
                limit_pixels: 63
            }
        );

        // Workspace byte limit rejects before allocation.
        let tiny_est = model.estimate_resources(8, 8).unwrap();
        assert_eq!(
            model
                .run_strided(
                    in_view,
                    &mut out_view,
                    &mut ws,
                    &ResourceLimits::new()
                        .with_max_workspace_bytes(tiny_est.peak_workspace_bytes() - 1),
                    &NoPulse
                )
                .unwrap_err()
                .error(),
            &PhotofinishError::ResourceLimitExceeded {
                estimated_bytes: tiny_est.peak_workspace_bytes(),
                limit_bytes: tiny_est.peak_workspace_bytes() - 1
            }
        );

        // Dimension mismatch rejected.
        let mut wrong_buf = vec![0.0_f32; 7 * 8 * 3];
        let mut wrong_view = RgbImageMut::from_packed(&mut wrong_buf, 7, 8).unwrap();
        assert_eq!(
            model
                .run_strided(
                    in_view,
                    &mut wrong_view,
                    &mut ws,
                    &ResourceLimits::new(),
                    &NoPulse
                )
                .unwrap_err()
                .error(),
            &PhotofinishError::OutputDimensionMismatch {
                expected_width: 8,
                expected_height: 8,
                actual_width: 7,
                actual_height: 8
            }
        );

        // Non-strip-aligned heights (around strip size 36 and multiples of 4) all produce finite [0, 1] outputs.
        for &h in &[1, 2, 3, 4, 5, 35, 36, 37, 63, 64, 65] {
            let w = 9;
            let data: Vec<f32> = (0..w * h * 3).map(|i| ((i % 29) as f32) * 0.03).collect();
            let out = model.run(w, h, &data, &mut ws, &NoPulse).unwrap();
            assert_eq!(out.srgb().len(), w * h * 3);
            assert!(
                out.srgb()
                    .iter()
                    .all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
                "non-finite or out-of-range output at height {h}"
            );
        }
    }

    #[test]
    fn photofinish_multithread_matches_single_thread_bit_exact_packed_and_strided() {
        use how_far::NoPulse;

        let store = build_synthetic_style0_store();
        let cfg = ModelConfig::default()
            .with_ltm_grid_input_size(16)
            .with_ltm_grid_size(8);
        let model = PhotofinishModel::bind(&store, cfg).unwrap();

        // Height 75 spans multiple LTM guidance strips (strip height 36) and non-aligned tail rows.
        let (w, h) = (37, 75);
        let row_elems = w * RGB_CHANNELS;
        let in_stride = row_elems + 13;
        let out_stride = row_elems + 17;

        let mut packed_in = vec![0.0_f32; h * row_elems];
        let mut strided_in = vec![f32::NAN; h * in_stride];
        for y in 0..h {
            for x in 0..row_elems {
                let v = ((y * 53 + x * 19) % 101) as f32 * 0.012 - 0.03;
                packed_in[y * row_elems + x] = v;
                strided_in[y * in_stride + x] = v;
            }
        }

        let mut ws1 = PhotofinishWorkspace::default();
        let mut ws4 = PhotofinishWorkspace::default();
        let out1 = model
            .run_into_with_threads(w, h, &packed_in, &mut ws1, 1, &NoPulse)
            .unwrap()
            .srgb()
            .to_vec();
        let out4 = model
            .run_into_with_threads(w, h, &packed_in, &mut ws4, 4, &NoPulse)
            .unwrap()
            .srgb()
            .to_vec();
        assert_eq!(out1.len(), out4.len());
        for (i, (&a, &b)) in out1.iter().zip(out4.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "packed 1T vs 4T mismatch at elem {i}: {a} vs {b}"
            );
        }

        let sentinel = -99.5_f32;
        let mut strided_out = vec![sentinel; h * out_stride];
        let in_view = RgbImageRef::new(&strided_in, w, h, in_stride).unwrap();
        let mut out_view = RgbImageMut::new(&mut strided_out, w, h, out_stride).unwrap();
        let mut ws_s = PhotofinishWorkspace::default();
        model
            .run_strided(
                in_view,
                &mut out_view,
                &mut ws_s,
                &ResourceLimits::new().with_threads(4),
                &NoPulse,
            )
            .unwrap();
        for y in 0..h {
            let p_row = &out1[y * row_elems..(y + 1) * row_elems];
            let s_row = &strided_out[y * out_stride..y * out_stride + row_elems];
            for (i, (&a, &b)) in p_row.iter().zip(s_row.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "strided 4T vs packed 1T mismatch at row {y} elem {i}: {a} vs {b}"
                );
            }
            for &pad in &strided_out[y * out_stride + row_elems..(y + 1) * out_stride] {
                assert_eq!(
                    pad.to_bits(),
                    sentinel.to_bits(),
                    "strided 4T modified row padding at row {y}"
                );
            }
        }
    }

    #[test]
    fn photofinish_ltm_quality_modes_are_finite_and_multithread_bit_exact() {
        use crate::config::LtmQuality;
        use how_far::NoPulse;

        let store = build_synthetic_style0_store();
        // Odd >=128-tall image with spatially varying ramp + texture so top/middle/bottom strips
        // have distinct dynamic ranges and exercise both sparse tiling and INT8 quantization.
        let (w, h) = (133, 137);
        let mut packed_in = vec![0.0f32; h * w * RGB_CHANNELS];
        for y in 0..h {
            let yf = y as f32 / h as f32;
            for x in 0..w {
                let xf = x as f32 / w as f32;
                let base = (y * w + x) * RGB_CHANNELS;
                let tex = (((x * 29 + y * 13) % 83) as f32) * 0.004;
                packed_in[base] = (0.05 + 0.9 * yf * yf + tex).min(1.5);
                packed_in[base + 1] = (0.08 + 0.7 * xf * yf + tex).min(1.5);
                packed_in[base + 2] = (0.12 + 0.6 * (1.0 - yf) + tex).min(1.5);
            }
        }

        for quality in [LtmQuality::Exact, LtmQuality::Balanced, LtmQuality::Fast] {
            let cfg = ModelConfig::default()
                .with_ltm_grid_input_size(16)
                .with_ltm_grid_size(8)
                .with_ltm_quality(quality);
            let model = PhotofinishModel::bind(&store, cfg).unwrap();
            let est = model.estimate_resources(w, h).unwrap();
            assert!(est.peak_workspace_bytes() > 0);
            assert_eq!(est.output_bytes(), (w * h * RGB_CHANNELS * 4) as u64);
            assert!(est.estimated_macs() > 0);

            let mut ws1 = PhotofinishWorkspace::default();
            let mut ws4 = PhotofinishWorkspace::default();
            let out1 = model
                .run_into_with_threads(w, h, &packed_in, &mut ws1, 1, &NoPulse)
                .unwrap()
                .srgb()
                .to_vec();
            let out4 = model
                .run_into_with_threads(w, h, &packed_in, &mut ws4, 4, &NoPulse)
                .unwrap()
                .srgb()
                .to_vec();
            assert!(
                out1.iter()
                    .all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
                "{quality} produced non-finite or out-of-range output"
            );
            for (i, (&a, &b)) in out1.iter().zip(out4.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{quality} 1T vs 4T mismatch at elem {i}: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn style_controls_presets_monochrome_and_cube_lut_are_bit_exact_across_threads() {
        use crate::style::{CubeLut3d, LookPreset, StyleControls};
        use how_far::NoPulse;

        let store = build_synthetic_style0_store();
        let cfg = ModelConfig::default()
            .with_ltm_grid_input_size(16)
            .with_ltm_grid_size(8);
        let model = PhotofinishModel::bind(&store, cfg).unwrap();
        let (w, h) = (41, 39);
        let mut packed_in = vec![0.0f32; h * w * RGB_CHANNELS];
        for y in 0..h {
            for x in 0..w {
                let base = (y * w + x) * RGB_CHANNELS;
                packed_in[base] = (0.1 + 0.7 * (x as f32 / w as f32)).min(1.0);
                packed_in[base + 1] = (0.05 + 0.6 * (y as f32 / h as f32)).min(1.0);
                packed_in[base + 2] = (0.15 + 0.5 * ((x + y) as f32 / (w + h) as f32)).min(1.0);
            }
        }

        // Default StyleControls must match run_into_with_threads bit-for-bit.
        let mut ws_a = PhotofinishWorkspace::default();
        let mut ws_b = PhotofinishWorkspace::default();
        let ref_out = model
            .run_into_with_threads(w, h, &packed_in, &mut ws_a, 1, &NoPulse)
            .unwrap()
            .srgb()
            .to_vec();
        let def_out = model
            .run_into_with_style(
                w,
                h,
                &packed_in,
                &mut ws_b,
                4,
                &StyleControls::default(),
                &NoPulse,
            )
            .unwrap()
            .srgb()
            .to_vec();
        assert_eq!(ref_out.len(), def_out.len());
        for (i, (&a, &b)) in ref_out.iter().zip(def_out.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "default style mismatch at elem {i}"
            );
        }

        // Build a synthetic warm 4x4x4 .cube 3D LUT.
        let n = 4usize;
        let mut cube_table = Vec::with_capacity(n * n * n * 3);
        for b in 0..n {
            for g in 0..n {
                for r in 0..n {
                    let rf = (r as f32 / (n - 1) as f32).powf(0.92);
                    let gf = g as f32 / (n - 1) as f32;
                    let bf = (b as f32 / (n - 1) as f32).powf(1.08);
                    cube_table.extend_from_slice(&[rf, gf, bf]);
                }
            }
        }
        let cube = CubeLut3d::from_rgb_table(n, [0.0; 3], [1.0; 3], cube_table).unwrap();

        let styles = [
            StyleControls::preset(LookPreset::Natural),
            StyleControls::preset(LookPreset::Vivid),
            StyleControls::preset(LookPreset::WarmFilm),
            StyleControls::preset(LookPreset::CoolCinema),
            StyleControls::preset(LookPreset::Monochrome),
            StyleControls::preset(LookPreset::HighKey),
            StyleControls::preset(LookPreset::LowKey),
            StyleControls::default().with_ltm_strength(0.0),
            StyleControls::default()
                .with_strength(0.5)
                .with_exposure_ev(0.25)
                .with_warmth(0.3)
                .with_cube_lut(cube),
        ];

        for style in &styles {
            let out1 = model
                .run_into_with_style(w, h, &packed_in, &mut ws_a, 1, style, &NoPulse)
                .unwrap()
                .srgb()
                .to_vec();
            let out4 = model
                .run_into_with_style(w, h, &packed_in, &mut ws_b, 4, style, &NoPulse)
                .unwrap()
                .srgb()
                .to_vec();
            assert!(
                out1.iter()
                    .all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
                "style {:?} produced non-finite or out-of-range values",
                style.look()
            );
            for (i, (&a, &b)) in out1.iter().zip(out4.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "style {:?} 1T vs 4T mismatch at elem {i}",
                    style.look()
                );
            }
            if style.look() == LookPreset::Monochrome {
                let (pixels, _) = out1.as_chunks::<3>();
                for px in pixels {
                    assert!(
                        (px[0] - px[1]).abs() < 1e-5 && (px[1] - px[2]).abs() < 1e-5,
                        "Monochrome pixel not neutral gray: {px:?}"
                    );
                }
            }
        }
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn photofinish_rayon_custom_pool_is_bit_exact_across_modes() {
        use crate::config::LtmQuality;
        use how_far::NoPulse;

        let store = build_synthetic_style0_store();
        let (w, h) = (65, 131);
        let packed_in: Vec<f32> = (0..h * w * RGB_CHANNELS)
            .map(|i| ((i * 23) % 79) as f32 * 0.012)
            .collect();

        let pool1 = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let pool3 = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();

        for quality in [LtmQuality::Exact, LtmQuality::Balanced, LtmQuality::Fast] {
            let cfg = ModelConfig::default()
                .with_ltm_grid_input_size(16)
                .with_ltm_grid_size(8)
                .with_ltm_quality(quality);
            let model = PhotofinishModel::bind(&store, cfg).unwrap();
            let mut ws1 = PhotofinishWorkspace::default();
            let out_seq = model
                .run_into_with_threads(w, h, &packed_in, &mut ws1, 1, &NoPulse)
                .unwrap()
                .srgb()
                .to_vec();

            // Even with 4 requested tasks inside a 1-thread Rayon pool, must not deadlock and must match bit-for-bit.
            let out_p1 = pool1.install(|| {
                let mut ws = PhotofinishWorkspace::default();
                model
                    .run_into_with_threads(w, h, &packed_in, &mut ws, 4, &NoPulse)
                    .unwrap()
                    .srgb()
                    .to_vec()
            });
            // threads=0 inside a 3-thread pool resolves to 3 and matches bit-for-bit.
            let out_p3 = pool3.install(|| {
                let mut ws = PhotofinishWorkspace::default();
                model
                    .run_into_with_threads(w, h, &packed_in, &mut ws, 0, &NoPulse)
                    .unwrap()
                    .srgb()
                    .to_vec()
            });
            for (i, (&a, &b)) in out_seq.iter().zip(out_p1.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{quality} pool1 mismatch at {i}");
            }
            for (i, (&a, &b)) in out_seq.iter().zip(out_p3.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{quality} pool3 mismatch at {i}");
            }
        }
    }
}
