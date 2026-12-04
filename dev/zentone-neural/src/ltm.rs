//! Learned Local Tone-Mapping predictor (`D_LTM`, Appendix C.5 / Fig. 21) and
//! end-to-end LTM execution with reusable buffers and cancellation support.
//!
//! Supports three zero-retraining [`LtmQuality`] paths on caller-supplied Style #0 weights:
//! - [`LtmQuality::Exact`]: full-resolution FP32 multi-scale `s4/s2/s1` guidance.
//! - [`LtmQuality::Balanced`]: affine pre-commuted `s4/s2` + edge-adaptive sparse `s1` + INT8 VNNI.
//! - [`LtmQuality::Fast`]: native `s4/s2` + half-resolution `s1` + INT8 VNNI + Fast Guided Filter.

use core::fmt;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use how_far::{PhaseSpec, Stages, StopReason, Total, prelude::*};
use whereat::prelude::*;

use crate::checkpoint::{Binder, CheckpointError, ParameterStore};
use crate::config::{
    ConfigError, GridReshapeOrder, GuideConcatOrder, GuideInputChannel, LtmQuality,
    LtmSoftplusMode, ModelConfig, PadMode,
};
use crate::image::{ResourceEstimate, resolve_threads};
use crate::ltm_fast::{
    FAST_GUIDED_EPS, FAST_GUIDED_RADIUS, Int8BranchTail, Int8GuideWeights, guided_upsample_2d,
    merge_s4_into_s2, run_branch_tail_i8_tiled, run_s1_half_i8_tail, run_s1_sparse_i8_tiles,
};
use crate::nn::{
    Conv2dWeights, CoordAttWeights, GroupNormWeights, MbConvWeights, NnScratch, Tensor,
    adaptive_avg_pool2d, avg_pool2d_unpadded, bilinear_resize_rgb_pair_hwc_to_chw,
    bilinear_resize_rows, conv2d, conv2d_window_cancellable, conv2d_window_concat3_cancellable,
    conv2d_window_parallel_cancellable, coord_att_forward_parallel, group_norm_inplace,
    group_norm_leaky_relu_inplace_parallel, leaky_relu_inplace, leaky_relu_inplace_parallel,
    mbconv_forward_pingpong_parallel_cancellable, softplus_inplace, softplus_scalar, tanh_inplace,
};
use crate::nn_kernels::PackedConv3x3I8;
use crate::{GRID_CHANNELS, RGB_CHANNELS, try_resize_zero_f32};

/// Strip height for fused LTM guidance tail (multiple of `BAND_ROWS = 12`, keeps strips
/// L2/L3-hot and keeps cooperative cancellation latency well under 20 ms at 2K).
pub(crate) const LTM_GUIDE_STRIP_H: usize = 36;

/// Errors returned by [`LtmModel`] binding or execution.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum LtmError {
    /// Checkpoint validation or binding error.
    Checkpoint(CheckpointError),
    /// Invalid runtime configuration.
    Config(ConfigError),
    /// Invalid image dimensions (`width == 0` or `height == 0` or overflow).
    InvalidDimensions {
        /// Width in pixels.
        width: usize,
        /// Height in pixels.
        height: usize,
    },
    /// Input slice length did not match `height * width * 3`.
    LengthMismatch {
        /// Input name.
        name: &'static str,
        /// Expected `f32` count.
        expected: usize,
        /// Actual `f32` count.
        actual: usize,
    },
    /// Input image contained `NaN` or `±Inf`.
    NonFiniteInput {
        /// Input name.
        name: &'static str,
        /// First non-finite index.
        index: usize,
    },
    /// Fallible workspace allocation failed.
    OutOfMemory {
        /// Requested allocation size in bytes.
        requested_bytes: usize,
    },
    /// Execution stopped cooperatively via the caller's [`how_far::Pulse`].
    Cancelled(StopReason),
}

impl fmt::Display for LtmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Checkpoint(e) => write!(f, "{e}"),
            Self::Config(e) => write!(f, "{e}"),
            Self::InvalidDimensions { width, height } => {
                write!(f, "invalid image dimensions {width}x{height}")
            }
            Self::LengthMismatch {
                name,
                expected,
                actual,
            } => write!(
                f,
                "{name} length mismatch: expected {expected}, got {actual}"
            ),
            Self::NonFiniteInput { name, index } => {
                write!(f, "{name} contains non-finite value at index {index}")
            }
            Self::OutOfMemory { requested_bytes } => {
                write!(f, "out of memory allocating {requested_bytes} bytes")
            }
            Self::Cancelled(reason) => write!(f, "LTM inference stopped: {reason}"),
        }
    }
}

impl std::error::Error for LtmError {}

impl From<CheckpointError> for LtmError {
    fn from(e: CheckpointError) -> Self {
        Self::Checkpoint(e)
    }
}

impl From<ConfigError> for LtmError {
    fn from(e: ConfigError) -> Self {
        Self::Config(e)
    }
}

impl AsStopReason for LtmError {
    fn as_stop_reason(&self) -> Option<StopReason> {
        match self {
            Self::Cancelled(reason) => Some(*reason),
            _ => None,
        }
    }
}

/// Bound weights for one single-scale guidance branch (`ltm.guide.{s1,s2,s4}`).
#[derive(Debug, Clone)]
pub(crate) struct GuidanceBranchWeights {
    conv0: Conv2dWeights,
    gn0: GroupNormWeights,
    mbconv: MbConvWeights,
    ca: CoordAttWeights,
    pub(crate) conv1: Conv2dWeights,
    pub(crate) conv2: Conv2dWeights,
    pub(crate) conv3: Conv2dWeights,
}

impl GuidanceBranchWeights {
    fn bind(
        binder: &mut Binder<'_>,
        prefix: &str,
        ca_gn_groups: usize,
    ) -> Result<(Self, Conv2dWeights), At<CheckpointError>> {
        let branch = Self {
            conv0: Conv2dWeights::bind(
                binder,
                &format!("{prefix}.conv0"),
                1,
                12,
                3,
                3,
                1,
                1,
                PadMode::Reflect,
            )
            .at()?,
            gn0: GroupNormWeights::bind(binder, &format!("{prefix}.gn0"), 2, 12).at()?,
            mbconv: MbConvWeights::bind(binder, &format!("{prefix}.mbconv"), 12).at()?,
            ca: CoordAttWeights::bind(binder, &format!("{prefix}.ca"), 12, 4, ca_gn_groups).at()?,
            conv1: Conv2dWeights::bind(
                binder,
                &format!("{prefix}.conv1"),
                12,
                24,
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
                24,
                24,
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
                24,
                24,
                3,
                3,
                1,
                1,
                PadMode::Reflect,
            )
            .at()?,
        };
        let conv4 = Conv2dWeights::bind(
            binder,
            &format!("{prefix}.conv4"),
            24,
            24,
            1,
            1,
            1,
            1,
            PadMode::Zero,
        )
        .at()?;
        Ok((branch, conv4))
    }
}

/// Bound weights for the grid-prediction subnetwork (`ltm.grid.*`).
#[derive(Debug, Clone)]
pub(crate) struct GridPredWeights {
    conv0: Conv2dWeights,
    gn0: GroupNormWeights,
    conv1: Option<(Conv2dWeights, GroupNormWeights)>,
    mbconv: MbConvWeights,
    ca: CoordAttWeights,
    conv2: Conv2dWeights,
    conv3: Conv2dWeights,
    gn3: GroupNormWeights,
    conv4: Conv2dWeights,
    gn4: GroupNormWeights,
    head: Conv2dWeights,
    grid_depth: usize,
}

impl GridPredWeights {
    fn bind(
        binder: &mut Binder<'_>,
        prefix: &str,
        ca_gn_groups: usize,
    ) -> Result<Self, At<CheckpointError>> {
        let conv0 = Conv2dWeights::bind(
            binder,
            &format!("{prefix}.conv0"),
            6,
            24,
            3,
            3,
            1,
            1,
            PadMode::Reflect,
        )
        .at()?;
        let gn0 = GroupNormWeights::bind(binder, &format!("{prefix}.gn0"), 2, 24).at()?;

        let conv1 = if binder.contains(&format!("{prefix}.conv1.weight")) {
            let c1 = Conv2dWeights::bind(
                binder,
                &format!("{prefix}.conv1"),
                24,
                24,
                3,
                3,
                1,
                1,
                PadMode::Reflect,
            )
            .at()?;
            let g1 = GroupNormWeights::bind(binder, &format!("{prefix}.gn1"), 2, 24).at()?;
            Some((c1, g1))
        } else {
            None
        };

        let mbconv = MbConvWeights::bind(binder, &format!("{prefix}.mbconv"), 24).at()?;
        let ca =
            CoordAttWeights::bind(binder, &format!("{prefix}.ca"), 24, 4, ca_gn_groups).at()?;
        let conv2 = Conv2dWeights::bind(
            binder,
            &format!("{prefix}.conv2"),
            24,
            48,
            3,
            3,
            1,
            1,
            PadMode::Reflect,
        )
        .at()?;
        let conv3 = Conv2dWeights::bind(
            binder,
            &format!("{prefix}.conv3"),
            48,
            48,
            3,
            3,
            1,
            1,
            PadMode::Reflect,
        )
        .at()?;
        let gn3 = GroupNormWeights::bind(binder, &format!("{prefix}.gn3"), 4, 48).at()?;
        let conv4 = Conv2dWeights::bind(
            binder,
            &format!("{prefix}.conv4"),
            48,
            48,
            3,
            3,
            1,
            1,
            PadMode::Reflect,
        )
        .at()?;
        let gn4 = GroupNormWeights::bind(binder, &format!("{prefix}.gn4"), 4, 48).at()?;
        let head = Conv2dWeights::bind_infer_cout(
            binder,
            &format!("{prefix}.head"),
            48,
            1,
            1,
            1,
            PadMode::Zero,
        )
        .at()?;
        if head.c_out == 0 || !head.c_out.is_multiple_of(GRID_CHANNELS) {
            return Err(at!(CheckpointError::UnexpectedShape {
                name: format!("{prefix}.head.weight"),
                expected: "[D*5, 48, 1, 1] with D >= 1".to_string(),
                actual: vec![head.c_out, 48, 1, 1],
            }));
        }
        let grid_depth = head.c_out / GRID_CHANNELS;

        Ok(Self {
            conv0,
            gn0,
            conv1,
            mbconv,
            ca,
            conv2,
            conv3,
            gn3,
            conv4,
            gn4,
            head,
            grid_depth,
        })
    }
}

/// Bound immutable `D_LTM` model ready for repeated inference calls.
#[derive(Debug, Clone)]
pub struct LtmModel {
    guide_s1: GuidanceBranchWeights,
    guide_s2: GuidanceBranchWeights,
    guide_s4: GuidanceBranchWeights,
    fuse_conv0: Conv2dWeights,
    int8_guide: Option<Int8GuideWeights>,
    fuse_conv1: Conv2dWeights,
    grid: GridPredWeights,
    config: ModelConfig,
}

impl LtmModel {
    /// Bind all `ltm.*` tensors from `store` using `config`, validating exact shapes
    /// and ensuring no unexpected unconsumed `ltm.*` tensors remain.
    pub fn bind(store: &ParameterStore, config: ModelConfig) -> Result<Self, At<LtmError>> {
        config.validate().map_err_at(LtmError::from)?;
        let mut binder = Binder::new(store);
        let model = Self::bind_with_binder(&mut binder, config).at()?;
        let leftover = binder.unconsumed_with_prefix("ltm.");
        if !leftover.is_empty() {
            return Err(at!(LtmError::Config(ConfigError::InvalidValue {
                key: "checkpoint".to_string(),
                message: format!(
                    "unconsumed ltm.* tensors in checkpoint: {}",
                    leftover.join(", ")
                ),
            })));
        }
        Ok(model)
    }

    /// Bind `ltm.*` tensors using a shared [`Binder`] (for full photofinisher binding).
    pub(crate) fn bind_with_binder(
        binder: &mut Binder<'_>,
        config: ModelConfig,
    ) -> Result<Self, At<LtmError>> {
        config.validate().map_err_at(LtmError::from)?;
        let (guide_s1, s1_conv4) =
            GuidanceBranchWeights::bind(binder, "ltm.guide.s1", config.ca_gn_groups)
                .map_err_at(LtmError::from)?;
        let (guide_s2, s2_conv4) =
            GuidanceBranchWeights::bind(binder, "ltm.guide.s2", config.ca_gn_groups)
                .map_err_at(LtmError::from)?;
        let (guide_s4, s4_conv4) =
            GuidanceBranchWeights::bind(binder, "ltm.guide.s4", config.ca_gn_groups)
                .map_err_at(LtmError::from)?;
        let fuse_conv0 = Conv2dWeights::bind_infer_cout(
            binder,
            "ltm.guide.fuse_conv0",
            72,
            3,
            3,
            1,
            PadMode::Reflect,
        )
        .map_err_at(LtmError::from)?;
        let fuse_conv1 = Conv2dWeights::bind(
            binder,
            "ltm.guide.fuse_conv1",
            fuse_conv0.c_out,
            1,
            1,
            1,
            1,
            1,
            PadMode::Zero,
        )
        .map_err_at(LtmError::from)?;
        let grid = GridPredWeights::bind(binder, "ltm.grid", config.ca_gn_groups)
            .map_err_at(LtmError::from)?;

        // Algebraically fold linear 1x1 `conv4` of all 3 guidance branches (s1, s2, s4)
        // directly into `fuse_conv0` (exact because conv4 has no activation, bilinear upsampling
        // is affine with weights summing to 1, and fuse_conv0 uses Reflect padding).
        let ordered_c4s = match config.ltm_guide_concat_order {
            GuideConcatOrder::S4S2S1 => [&s4_conv4, &s2_conv4, &s1_conv4],
            GuideConcatOrder::S1S2S4 => [&s1_conv4, &s2_conv4, &s4_conv4],
            GuideConcatOrder::S2S1S4 => [&s2_conv4, &s1_conv4, &s4_conv4],
        };
        let fuse_conv0 = fold_three_1x1_into_3x3(&ordered_c4s, &fuse_conv0);

        // Pre-quantize INT8 VNNI branch tails + affine pullback fuse kernels for Balanced/Fast.
        let int8_guide = match config.ltm_quality {
            LtmQuality::Exact => None,
            LtmQuality::Balanced | LtmQuality::Fast => Some(Int8GuideWeights::build(
                &guide_s1,
                &guide_s2,
                &guide_s4,
                &fuse_conv0,
                config.ltm_guide_concat_order,
            )),
        };

        Ok(Self {
            guide_s1,
            guide_s2,
            guide_s4,
            fuse_conv0,
            int8_guide,
            fuse_conv1,
            grid,
            config,
        })
    }

    /// Grid depth `D = N_c` inferred from `ltm.grid.head.weight`.
    pub fn grid_depth(&self) -> usize {
        self.grid.grid_depth
    }

    /// Grid spatial width/height `N_g` (default 64).
    pub fn grid_size(&self) -> usize {
        self.config.ltm_grid_size
    }

    /// Reference to the active [`ModelConfig`].
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Estimate peak workspace RAM, output size, and approximate MACs for a `width x height` image.
    pub fn estimate_resources(
        &self,
        width: usize,
        height: usize,
    ) -> Result<ResourceEstimate, At<LtmError>> {
        if width == 0 || height == 0 {
            return Err(at!(LtmError::InvalidDimensions { width, height }));
        }
        let w = width as u64;
        let h = height as u64;
        let hw = w
            .checked_mul(h)
            .ok_or_else(|| at!(LtmError::InvalidDimensions { width, height }))?;
        let f32_bytes = 4u64;
        let s2_hw = (h / 2).max(1) * (w / 2).max(1);
        let s4_hw = (h / 4).max(1) * (w / 4).max(1);
        let grid_in = self.config.ltm_grid_input_size as u64;
        let ng = self.config.ltm_grid_size as u64;
        let d = self.grid.grid_depth as u64;

        let branch_macs = |px: u64| -> u64 {
            px.saturating_mul(12 * 9 + 12 * (9 + 9 + 25 + 12) + 12 * 24 * 9 + 2 * 24 * 24 * 9)
        };
        let grid_px = grid_in * grid_in;
        let grid_macs = grid_px
            .saturating_mul(6 * 24 * 9 + 24 * (9 + 9 + 25 + 24) + 24 * 48 * 9 + 48 * 48 * 9)
            .saturating_add((ng * ng).saturating_mul(48 * 48 * 9 + 48 * d * 5));

        let (peak_workspace_bytes, estimated_macs) = match self.config.ltm_quality {
            LtmQuality::Exact => {
                let ping_pong = (12 * hw).max(48 * grid_px);
                let strip_h = h.min((LTM_GUIDE_STRIP_H + 6) as u64);
                let strip_bytes = (4 * 24 + 1) * strip_h * w * f32_bytes;
                let ws_bytes = (hw
                    + s2_hw
                    + 24 * s2_hw
                    + 24 * s4_hw
                    + hw
                    + 2 * ping_pong
                    + d * ng * ng * (GRID_CHANNELS as u64)
                    + 3 * hw)
                    .saturating_mul(f32_bytes)
                    .saturating_add(strip_bytes);
                let fuse_macs = hw.saturating_mul(72 * 24 * 9 + 24);
                let macs = branch_macs(hw)
                    .saturating_add(branch_macs(s2_hw))
                    .saturating_add(branch_macs(s4_hw))
                    .saturating_add(fuse_macs)
                    .saturating_add(grid_macs);
                (ws_bytes, macs)
            }
            LtmQuality::Balanced => {
                let ping_pong = (12 * hw).max(48 * grid_px);
                let ws_bytes = (hw
                    + s2_hw
                    + 24 * s2_hw
                    + 24 * s4_hw
                    + hw
                    + 2 * ping_pong
                    + d * ng * ng * (GRID_CHANNELS as u64)
                    + 3 * hw)
                    .saturating_mul(f32_bytes);
                let fuse_macs = hw
                    .saturating_mul(24 * 24 * 9 + 24)
                    .saturating_add((s2_hw + s4_hw).saturating_mul(24 * 24 * 9));
                let macs = branch_macs(hw)
                    .saturating_add(branch_macs(s2_hw))
                    .saturating_add(branch_macs(s4_hw))
                    .saturating_add(fuse_macs)
                    .saturating_add(grid_macs);
                (ws_bytes, macs)
            }
            LtmQuality::Fast => {
                let ping_pong = (12 * s2_hw).max(48 * grid_px);
                let ws_bytes = (hw
                    + 2 * s2_hw
                    + 24 * s2_hw
                    + 24 * s4_hw
                    + hw
                    + 2 * ping_pong
                    + d * ng * ng * (GRID_CHANNELS as u64)
                    + 3 * hw)
                    .saturating_mul(f32_bytes);
                let fuse_macs = s2_hw
                    .saturating_mul(2 * 24 * 24 * 9 + 24)
                    .saturating_add(s4_hw.saturating_mul(24 * 24 * 9));
                let macs = branch_macs(s2_hw)
                    .saturating_mul(2)
                    .saturating_add(branch_macs(s4_hw))
                    .saturating_add(fuse_macs)
                    .saturating_add(grid_macs);
                (ws_bytes, macs)
            }
        };

        let output_bytes = hw
            .saturating_mul(RGB_CHANNELS as u64)
            .saturating_mul(f32_bytes);

        Ok(ResourceEstimate {
            peak_workspace_bytes,
            output_bytes,
            estimated_macs,
        })
    }

    /// Run `D_LTM` prediction + rendering, returning owned `(guide, grid, ltm_rgb)`.
    pub fn predict_and_render(
        &self,
        width: usize,
        height: usize,
        gain_rgb: &[f32],
        gtm_rgb: &[f32],
        ws: &mut LtmWorkspace,
        pulse: &dyn Pulse,
    ) -> Result<LtmPrediction, At<LtmError>> {
        let out = self
            .predict_and_render_into(width, height, gain_rgb, gtm_rgb, ws, pulse)
            .at()?;
        Ok(LtmPrediction {
            width: out.width,
            height: out.height,
            grid_width: out.grid_width,
            grid_height: out.grid_height,
            grid_depth: out.grid_depth,
            guide: out.guide.to_vec(),
            grid: out.grid.to_vec(),
            ltm_rgb: out.ltm_rgb.to_vec(),
        })
    }

    /// Run `D_LTM` prediction + rendering into `ws` without cloning output buffers (single-threaded).
    pub fn predict_and_render_into<'w>(
        &self,
        width: usize,
        height: usize,
        gain_rgb: &[f32],
        gtm_rgb: &[f32],
        ws: &'w mut LtmWorkspace,
        pulse: &dyn Pulse,
    ) -> Result<LtmPredictionRef<'w>, At<LtmError>> {
        self.predict_and_render_into_with_threads(width, height, gain_rgb, gtm_rgb, ws, 1, pulse)
            .at()
    }

    /// Run `D_LTM` prediction + rendering into `ws` using `threads` worker threads (`0` = auto).
    #[allow(clippy::too_many_arguments)]
    pub fn predict_and_render_into_with_threads<'w>(
        &self,
        width: usize,
        height: usize,
        gain_rgb: &[f32],
        gtm_rgb: &[f32],
        ws: &'w mut LtmWorkspace,
        threads: usize,
        pulse: &dyn Pulse,
    ) -> Result<LtmPredictionRef<'w>, At<LtmError>> {
        validate_rgb_inputs(width, height, gain_rgb, gtm_rgb).at()?;
        self.predict_and_render_into_with_threads_validated(
            width, height, gain_rgb, gtm_rgb, ws, threads, pulse,
        )
        .at()
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn predict_and_render_into_with_threads_validated<'w>(
        &self,
        width: usize,
        height: usize,
        gain_rgb: &[f32],
        gtm_rgb: &[f32],
        ws: &'w mut LtmWorkspace,
        threads: usize,
        pulse: &dyn Pulse,
    ) -> Result<LtmPredictionRef<'w>, At<LtmError>> {
        pulse.check().map_err(|r| at!(LtmError::Cancelled(r)))?;
        let threads = resolve_threads(threads);

        let (stages, [guide_key, render_key]) = Stages::define(
            pulse,
            [
                PhaseSpec::new("guide_and_grid", 85, Total::Unknown),
                PhaseSpec::new("render_ltm", 15, Total::Exact(height as u64)),
            ],
        );

        let is_stop = |e: &At<LtmError>| e.error().as_stop_reason().is_some();
        let (grid_w, grid_h, grid_d) = stages.complete_with_classified(is_stop, |stages| {
            let guide_stage = stages.begin(guide_key);
            let guide_res: Result<(), At<LtmError>> = (|| {
                guide_stage
                    .check()
                    .map_err(|r| at!(LtmError::Cancelled(r)))?;
                extract_guide_channel(
                    gain_rgb,
                    width,
                    height,
                    self.config.ltm_guide_input,
                    &mut ws.guide_in_s1,
                    threads,
                );
                guide_stage
                    .check()
                    .map_err(|r| at!(LtmError::Cancelled(r)))?;

                // Tiny images (<8x8) always take the exact FP32 path cleanly.
                let effective_quality = if height < 8 || width < 8 {
                    LtmQuality::Exact
                } else {
                    self.config.ltm_quality
                };

                let mut should_cancel = || guide_stage.check().is_err();
                let res = match effective_quality {
                    LtmQuality::Exact => self.run_exact_guidance_and_grid(
                        width,
                        height,
                        gain_rgb,
                        gtm_rgb,
                        ws,
                        threads,
                        &mut should_cancel,
                    ),
                    LtmQuality::Balanced => self.run_balanced_guidance_and_grid(
                        width,
                        height,
                        gain_rgb,
                        gtm_rgb,
                        ws,
                        threads,
                        &mut should_cancel,
                    ),
                    LtmQuality::Fast => self.run_fast_guidance_and_grid(
                        width,
                        height,
                        gain_rgb,
                        gtm_rgb,
                        ws,
                        threads,
                        &mut should_cancel,
                    ),
                };
                if let Err(err) = res {
                    return Err(preserve_stop_reason(err, &guide_stage));
                }
                guide_stage
                    .check()
                    .map_err(|r| at!(LtmError::Cancelled(r)))?;
                Ok(())
            })();
            guide_stage.complete_classified(guide_res, is_stop)?;

            let grid_w = self.grid_size();
            let grid_h = self.grid_size();
            let grid_d = self.grid_depth();

            let render_stage = stages.begin(render_key);
            let render_res: Result<(), At<LtmError>> = (|| {
                let mut should_cancel = || render_stage.check().is_err();
                let res = render_ltm_ref(
                    width,
                    height,
                    grid_w,
                    grid_h,
                    grid_d,
                    gain_rgb,
                    gtm_rgb,
                    &ws.guide_out.data,
                    &ws.grid_dhw5,
                    &self.config,
                    &mut ws.ltm_rgb_out,
                    threads,
                    &mut should_cancel,
                );
                if let Err(err) = res {
                    return Err(preserve_stop_reason(err, &render_stage));
                }
                render_stage
                    .step(height as u64)
                    .map_err(|r| at!(LtmError::Cancelled(r)))?;
                Ok(())
            })();
            render_stage.complete_classified(render_res, is_stop)?;
            Ok((grid_w, grid_h, grid_d))
        })?;

        Ok(LtmPredictionRef {
            width,
            height,
            grid_width: grid_w,
            grid_height: grid_h,
            grid_depth: grid_d,
            guide: &ws.guide_out.data,
            grid: &ws.grid_dhw5,
            ltm_rgb: &ws.ltm_rgb_out,
        })
    }

    // -----------------------------------------------------------------------
    // Path 1: LtmQuality::Exact (full-res FP32 s4/s2/s1 + strip-fused fuse_conv0)
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn run_exact_guidance_and_grid(
        &self,
        width: usize,
        height: usize,
        gain_rgb: &[f32],
        gtm_rgb: &[f32],
        ws: &mut LtmWorkspace,
        threads: usize,
        should_cancel: &mut impl FnMut() -> bool,
    ) -> Result<(), At<LtmError>> {
        if threads >= 4 && height >= 128 {
            let t_s4_grid = if threads >= 8 { 2 } else { 1 };
            let t_s2 = if threads >= 8 { 3 } else { 1 };
            let t_s1 = (threads - t_s4_grid - t_s2).max(1);

            let guide_in = &ws.guide_in_s1;
            let s1_nn = &mut ws.nn;
            let s1_buf_a = &mut ws.buf_a;
            let s1_buf_b = &mut ws.buf_b;
            let s2_scratch = &mut ws.s2_scratch;
            let feat_s2 = &mut ws.guide_feat_s2;
            let s4g_scratch = &mut ws.s4_grid_scratch;
            let feat_s4 = &mut ws.guide_feat_s4;
            let grid_dhw5 = &mut ws.grid_dhw5;
            let cancelled = AtomicBool::new(false);

            let mut s1_res = Ok(());
            let mut s2_res = Ok(());
            let mut s4g_res = Ok(());
            let s2_slot = &mut s2_res;
            let s4g_slot = &mut s4g_res;

            crate::parallel::scope(|scope| {
                let cancel_ref = &cancelled;
                scope.spawn(move || {
                    if cancel_ref.load(Ordering::Relaxed) {
                        *s2_slot = Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
                        return;
                    }
                    avg_pool2d_unpadded(guide_in, 2, &mut s2_scratch.in_sub);
                    let mut check = || cancel_ref.load(Ordering::Relaxed);
                    *s2_slot = run_guidance_branch_cancellable(
                        &s2_scratch.in_sub,
                        &self.guide_s2,
                        &self.config,
                        None,
                        &mut s2_scratch.nn,
                        &mut s2_scratch.buf_a,
                        &mut s2_scratch.buf_b,
                        feat_s2,
                        t_s2,
                        &mut check,
                    );
                });
                scope.spawn(move || {
                    if cancel_ref.load(Ordering::Relaxed) {
                        *s4g_slot = Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
                        return;
                    }
                    avg_pool2d_unpadded(guide_in, 4, &mut s4g_scratch.in_sub);
                    let mut check = || cancel_ref.load(Ordering::Relaxed);
                    if let Err(e) = run_guidance_branch_cancellable(
                        &s4g_scratch.in_sub,
                        &self.guide_s4,
                        &self.config,
                        None,
                        &mut s4g_scratch.nn,
                        &mut s4g_scratch.buf_a,
                        &mut s4g_scratch.buf_b,
                        feat_s4,
                        t_s4_grid,
                        &mut check,
                    ) {
                        *s4g_slot = Err(e);
                        return;
                    }
                    *s4g_slot = self.run_grid_predictor_into(
                        width,
                        height,
                        gain_rgb,
                        gtm_rgb,
                        &mut s4g_scratch.nn,
                        &mut s4g_scratch.buf_a,
                        &mut s4g_scratch.buf_b,
                        grid_dhw5,
                        t_s4_grid,
                        &mut check,
                    );
                });
                let mut main_check = || {
                    if cancelled.load(Ordering::Relaxed) {
                        return true;
                    }
                    if should_cancel() {
                        cancelled.store(true, Ordering::Relaxed);
                        return true;
                    }
                    false
                };
                s1_res =
                    self.run_s1_prefix(guide_in, s1_nn, s1_buf_a, s1_buf_b, t_s1, &mut main_check);
                if s1_res.is_err() {
                    cancelled.store(true, Ordering::Relaxed);
                }
            });
            s1_res?;
            s2_res?;
            s4g_res?;
        } else {
            // Sequential 1T..3T or small frames.
            if height >= 4 && width >= 4 {
                avg_pool2d_unpadded(&ws.guide_in_s1, 4, &mut ws.guide_in_sub);
            } else {
                ws.guide_in_sub.resize_uninit_zero(1, height, width);
                ws.guide_in_sub.data.copy_from_slice(&ws.guide_in_s1.data);
            }
            run_guidance_branch_cancellable(
                &ws.guide_in_sub,
                &self.guide_s4,
                &self.config,
                None,
                &mut ws.nn,
                &mut ws.buf_a,
                &mut ws.buf_b,
                &mut ws.guide_feat_s4,
                threads,
                should_cancel,
            )?;
            if height >= 2 && width >= 2 {
                avg_pool2d_unpadded(&ws.guide_in_s1, 2, &mut ws.guide_in_sub);
            } else {
                ws.guide_in_sub.resize_uninit_zero(1, height, width);
                ws.guide_in_sub.data.copy_from_slice(&ws.guide_in_s1.data);
            }
            run_guidance_branch_cancellable(
                &ws.guide_in_sub,
                &self.guide_s2,
                &self.config,
                None,
                &mut ws.nn,
                &mut ws.buf_a,
                &mut ws.buf_b,
                &mut ws.guide_feat_s2,
                threads,
                should_cancel,
            )?;
            self.run_grid_predictor(width, height, gain_rgb, gtm_rgb, ws, threads, should_cancel)?;
            let guide_in = core::mem::take(&mut ws.guide_in_s1);
            let s1_res = self.run_s1_prefix(
                &guide_in,
                &mut ws.nn,
                &mut ws.buf_a,
                &mut ws.buf_b,
                threads,
                should_cancel,
            );
            ws.guide_in_s1 = guide_in;
            s1_res?;
        }

        let mut guide_out = core::mem::take(&mut ws.guide_out);
        let tail_res =
            self.run_s1_exact_strip_tail(height, width, ws, &mut guide_out, threads, should_cancel);
        ws.guide_out = guide_out;
        tail_res
    }

    // -----------------------------------------------------------------------
    // Path 2: LtmQuality::Balanced (sparse s1 + affine s4/s2 + INT8 VNNI)
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn run_balanced_guidance_and_grid(
        &self,
        width: usize,
        height: usize,
        gain_rgb: &[f32],
        gtm_rgb: &[f32],
        ws: &mut LtmWorkspace,
        threads: usize,
        should_cancel: &mut impl FnMut() -> bool,
    ) -> Result<(), At<LtmError>> {
        let i8w = self
            .int8_guide
            .as_ref()
            .expect("int8_guide built for Balanced");
        let s2_i8 = Some((&i8w.s2, &i8w.fuse_s2));
        let s4_i8 = Some((&i8w.s4, &i8w.fuse_s4));

        if threads >= 4 && height >= 128 {
            let t_s4_grid = if threads >= 8 { 3 } else { 1 };
            let t_s2 = if threads >= 8 { 3 } else { 1 };
            let t_s1 = (threads - t_s4_grid - t_s2).max(1);

            let guide_in = &ws.guide_in_s1;
            let s1_nn = &mut ws.nn;
            let s1_buf_a = &mut ws.buf_a;
            let s1_buf_b = &mut ws.buf_b;
            let s2_scratch = &mut ws.s2_scratch;
            let feat_s2 = &mut ws.guide_feat_s2;
            let s4g_scratch = &mut ws.s4_grid_scratch;
            let feat_s4 = &mut ws.guide_feat_s4;
            let grid_dhw5 = &mut ws.grid_dhw5;
            let cancelled = AtomicBool::new(false);

            let mut s1_res = Ok(());
            let mut s2_res = Ok(());
            let mut s4g_res = Ok(());
            let s2_slot = &mut s2_res;
            let s4g_slot = &mut s4g_res;

            crate::parallel::scope(|scope| {
                let cancel_ref = &cancelled;
                scope.spawn(move || {
                    if cancel_ref.load(Ordering::Relaxed) {
                        *s2_slot = Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
                        return;
                    }
                    avg_pool2d_unpadded(guide_in, 2, &mut s2_scratch.in_sub);
                    let mut check = || cancel_ref.load(Ordering::Relaxed);
                    *s2_slot = run_guidance_branch_cancellable(
                        &s2_scratch.in_sub,
                        &self.guide_s2,
                        &self.config,
                        s2_i8,
                        &mut s2_scratch.nn,
                        &mut s2_scratch.buf_a,
                        &mut s2_scratch.buf_b,
                        feat_s2,
                        t_s2,
                        &mut check,
                    );
                });
                scope.spawn(move || {
                    if cancel_ref.load(Ordering::Relaxed) {
                        *s4g_slot = Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
                        return;
                    }
                    avg_pool2d_unpadded(guide_in, 4, &mut s4g_scratch.in_sub);
                    let mut check = || cancel_ref.load(Ordering::Relaxed);
                    if let Err(e) = run_guidance_branch_cancellable(
                        &s4g_scratch.in_sub,
                        &self.guide_s4,
                        &self.config,
                        s4_i8,
                        &mut s4g_scratch.nn,
                        &mut s4g_scratch.buf_a,
                        &mut s4g_scratch.buf_b,
                        feat_s4,
                        t_s4_grid,
                        &mut check,
                    ) {
                        *s4g_slot = Err(e);
                        return;
                    }
                    *s4g_slot = self.run_grid_predictor_into(
                        width,
                        height,
                        gain_rgb,
                        gtm_rgb,
                        &mut s4g_scratch.nn,
                        &mut s4g_scratch.buf_a,
                        &mut s4g_scratch.buf_b,
                        grid_dhw5,
                        t_s4_grid,
                        &mut check,
                    );
                });
                let mut main_check = || {
                    if cancelled.load(Ordering::Relaxed) {
                        return true;
                    }
                    if should_cancel() {
                        cancelled.store(true, Ordering::Relaxed);
                        return true;
                    }
                    false
                };
                s1_res =
                    self.run_s1_prefix(guide_in, s1_nn, s1_buf_a, s1_buf_b, t_s1, &mut main_check);
                if s1_res.is_err() {
                    cancelled.store(true, Ordering::Relaxed);
                }
            });
            s1_res?;
            s2_res?;
            s4g_res?;
        } else {
            avg_pool2d_unpadded(&ws.guide_in_s1, 4, &mut ws.guide_in_sub);
            run_guidance_branch_cancellable(
                &ws.guide_in_sub,
                &self.guide_s4,
                &self.config,
                s4_i8,
                &mut ws.nn,
                &mut ws.buf_a,
                &mut ws.buf_b,
                &mut ws.guide_feat_s4,
                threads,
                should_cancel,
            )?;
            avg_pool2d_unpadded(&ws.guide_in_s1, 2, &mut ws.guide_in_sub);
            run_guidance_branch_cancellable(
                &ws.guide_in_sub,
                &self.guide_s2,
                &self.config,
                s2_i8,
                &mut ws.nn,
                &mut ws.buf_a,
                &mut ws.buf_b,
                &mut ws.guide_feat_s2,
                threads,
                should_cancel,
            )?;
            self.run_grid_predictor(width, height, gain_rgb, gtm_rgb, ws, threads, should_cancel)?;
            let guide_in = core::mem::take(&mut ws.guide_in_s1);
            let s1_res = self.run_s1_prefix(
                &guide_in,
                &mut ws.nn,
                &mut ws.buf_a,
                &mut ws.buf_b,
                threads,
                should_cancel,
            );
            ws.guide_in_s1 = guide_in;
            s1_res?;
        }

        merge_s4_into_s2(
            &ws.guide_feat_s4,
            &mut ws.guide_feat_s2,
            &mut ws.buf_a,
            self.config.resize_align_corners,
            threads,
        );
        let guide_in = core::mem::take(&mut ws.guide_in_s1);
        let mut guide_out = core::mem::take(&mut ws.guide_out);
        let tail_res = run_s1_sparse_i8_tiles(
            &guide_in,
            i8w,
            &self.fuse_conv1,
            self.config.leaky_relu_slope,
            self.config.resize_align_corners,
            height,
            width,
            ws,
            &mut guide_out,
            threads,
            should_cancel,
        );
        ws.guide_in_s1 = guide_in;
        ws.guide_out = guide_out;
        tail_res
    }

    // -----------------------------------------------------------------------
    // Path 3: LtmQuality::Fast (native s4/s2 + H/2 s1 + INT8 VNNI + Guided Filter)
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn run_fast_guidance_and_grid(
        &self,
        width: usize,
        height: usize,
        gain_rgb: &[f32],
        gtm_rgb: &[f32],
        ws: &mut LtmWorkspace,
        threads: usize,
        should_cancel: &mut impl FnMut() -> bool,
    ) -> Result<(), At<LtmError>> {
        let i8w = self.int8_guide.as_ref().expect("int8_guide built for Fast");
        let s2_i8 = Some((&i8w.s2, &i8w.fuse_s2_exact));
        let s4_i8 = Some((&i8w.s4, &i8w.fuse_s4_half));

        avg_pool2d_unpadded(&ws.guide_in_s1, 2, &mut ws.guide_in_down);
        let h2 = ws.guide_in_down.h;
        let w2 = ws.guide_in_down.w;

        if threads >= 4 && height >= 128 {
            let t_s4_grid = if threads >= 8 { 4 } else { 1 };
            let t_s2 = if threads >= 8 { 4 } else { 1 };
            let t_s1 = (threads - t_s4_grid - t_s2).max(1);

            let guide_in_full = &ws.guide_in_s1;
            let guide_in_h2 = &ws.guide_in_down;
            let s1_nn = &mut ws.nn;
            let s1_buf_a = &mut ws.buf_a;
            let s1_buf_b = &mut ws.buf_b;
            let s2_scratch = &mut ws.s2_scratch;
            let feat_s2 = &mut ws.guide_feat_s2;
            let s4g_scratch = &mut ws.s4_grid_scratch;
            let feat_s4 = &mut ws.guide_feat_s4;
            let grid_dhw5 = &mut ws.grid_dhw5;
            let cancelled = AtomicBool::new(false);

            let mut s1_res = Ok(());
            let mut s2_res = Ok(());
            let mut s4g_res = Ok(());
            let s2_slot = &mut s2_res;
            let s4g_slot = &mut s4g_res;

            crate::parallel::scope(|scope| {
                let cancel_ref = &cancelled;
                scope.spawn(move || {
                    if cancel_ref.load(Ordering::Relaxed) {
                        *s2_slot = Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
                        return;
                    }
                    let mut check = || cancel_ref.load(Ordering::Relaxed);
                    *s2_slot = run_guidance_branch_cancellable(
                        guide_in_h2,
                        &self.guide_s2,
                        &self.config,
                        s2_i8,
                        &mut s2_scratch.nn,
                        &mut s2_scratch.buf_a,
                        &mut s2_scratch.buf_b,
                        feat_s2,
                        t_s2,
                        &mut check,
                    );
                });
                scope.spawn(move || {
                    if cancel_ref.load(Ordering::Relaxed) {
                        *s4g_slot = Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
                        return;
                    }
                    avg_pool2d_unpadded(guide_in_full, 4, &mut s4g_scratch.in_sub);
                    let mut check = || cancel_ref.load(Ordering::Relaxed);
                    if let Err(e) = run_guidance_branch_cancellable(
                        &s4g_scratch.in_sub,
                        &self.guide_s4,
                        &self.config,
                        s4_i8,
                        &mut s4g_scratch.nn,
                        &mut s4g_scratch.buf_a,
                        &mut s4g_scratch.buf_b,
                        feat_s4,
                        t_s4_grid,
                        &mut check,
                    ) {
                        *s4g_slot = Err(e);
                        return;
                    }
                    *s4g_slot = self.run_grid_predictor_into(
                        width,
                        height,
                        gain_rgb,
                        gtm_rgb,
                        &mut s4g_scratch.nn,
                        &mut s4g_scratch.buf_a,
                        &mut s4g_scratch.buf_b,
                        grid_dhw5,
                        t_s4_grid,
                        &mut check,
                    );
                });
                let mut main_check = || {
                    if cancelled.load(Ordering::Relaxed) {
                        return true;
                    }
                    if should_cancel() {
                        cancelled.store(true, Ordering::Relaxed);
                        return true;
                    }
                    false
                };
                s1_res = self.run_s1_prefix(
                    guide_in_h2,
                    s1_nn,
                    s1_buf_a,
                    s1_buf_b,
                    t_s1,
                    &mut main_check,
                );
                if s1_res.is_err() {
                    cancelled.store(true, Ordering::Relaxed);
                }
            });
            s1_res?;
            s2_res?;
            s4g_res?;
        } else {
            avg_pool2d_unpadded(&ws.guide_in_s1, 4, &mut ws.guide_in_sub);
            run_guidance_branch_cancellable(
                &ws.guide_in_sub,
                &self.guide_s4,
                &self.config,
                s4_i8,
                &mut ws.nn,
                &mut ws.buf_a,
                &mut ws.buf_b,
                &mut ws.guide_feat_s4,
                threads,
                should_cancel,
            )?;
            self.run_grid_predictor(width, height, gain_rgb, gtm_rgb, ws, threads, should_cancel)?;
            let in_h2 = core::mem::take(&mut ws.guide_in_down);
            let s2_res = run_guidance_branch_cancellable(
                &in_h2,
                &self.guide_s2,
                &self.config,
                s2_i8,
                &mut ws.nn,
                &mut ws.buf_a,
                &mut ws.buf_b,
                &mut ws.guide_feat_s2,
                threads,
                should_cancel,
            );
            let s1_res = if s2_res.is_ok() {
                self.run_s1_prefix(
                    &in_h2,
                    &mut ws.nn,
                    &mut ws.buf_a,
                    &mut ws.buf_b,
                    threads,
                    should_cancel,
                )
            } else {
                s2_res
            };
            ws.guide_in_down = in_h2;
            s1_res?;
        }

        merge_s4_into_s2(
            &ws.guide_feat_s4,
            &mut ws.guide_feat_s2,
            &mut ws.buf_a,
            self.config.resize_align_corners,
            threads,
        );
        let mut out_h2 = core::mem::take(&mut ws.guide_out_down);
        let tail_res = run_s1_half_i8_tail(
            i8w,
            &self.fuse_conv1,
            self.config.leaky_relu_slope,
            h2,
            w2,
            ws,
            &mut out_h2,
            threads,
            should_cancel,
        );
        ws.guide_out_down = out_h2;
        tail_res?;

        guided_upsample_2d(
            &ws.guide_in_s1,
            &ws.guide_in_down,
            &ws.guide_out_down,
            FAST_GUIDED_RADIUS,
            FAST_GUIDED_EPS,
            self.config.resize_align_corners,
            &mut ws.guide_out,
            threads,
        );
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Shared guidance prefix, exact strip tail, and grid predictor
    // -----------------------------------------------------------------------

    /// Run `s1.conv0 -> gn0 -> LeakyReLU -> MBConv -> CA`, leaving the 12-ch result in `buf_b`.
    #[allow(clippy::too_many_arguments)]
    fn run_s1_prefix(
        &self,
        guide_in: &Tensor,
        nn: &mut NnScratch,
        buf_a: &mut Tensor,
        buf_b: &mut Tensor,
        threads: usize,
        should_cancel: &mut impl FnMut() -> bool,
    ) -> Result<(), At<LtmError>> {
        let slope = self.config.leaky_relu_slope;
        let eps = self.config.gn_eps;
        let height = guide_in.h;
        if !conv2d_window_parallel_cancellable(
            guide_in,
            0,
            height,
            0..height,
            &self.guide_s1.conv0,
            nn,
            buf_a,
            threads,
            should_cancel,
        ) {
            return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
        }
        group_norm_leaky_relu_inplace_parallel(buf_a, &self.guide_s1.gn0, eps, slope, threads);
        if should_cancel() {
            return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
        }
        if !mbconv_forward_pingpong_parallel_cancellable(
            buf_a,
            buf_b,
            &self.guide_s1.mbconv,
            slope,
            nn,
            threads,
            should_cancel,
        ) {
            return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
        }
        coord_att_forward_parallel(buf_a, &self.guide_s1.ca, slope, eps, nn, buf_b, threads);
        if should_cancel() {
            return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
        }
        Ok(())
    }

    /// Exact full-resolution FP32 strip-fused `s1.conv1..3 + fuse_conv0 + fuse_conv1 + Tanh`.
    #[allow(clippy::too_many_arguments)]
    fn run_s1_exact_strip_tail(
        &self,
        height: usize,
        width: usize,
        ws: &mut LtmWorkspace,
        guide_out: &mut Tensor,
        threads: usize,
        should_cancel: &mut impl FnMut() -> bool,
    ) -> Result<(), At<LtmError>> {
        guide_out.resize_uninit_zero(1, height, width);

        const PAR_STRIP_H: usize = 24;
        let strip_h = if threads <= 1 {
            LTM_GUIDE_STRIP_H
        } else {
            PAR_STRIP_H
        };
        let n_strips = height.div_ceil(strip_h);
        if threads <= 1 || n_strips <= 1 {
            for y0 in (0..height).step_by(strip_h) {
                if should_cancel() {
                    return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
                }
                let y1 = (y0 + strip_h).min(height);
                let out_slice = &mut guide_out.data[y0 * width..y1 * width];
                self.run_exact_guidance_strip(
                    &ws.buf_b,
                    &ws.guide_feat_s2,
                    &ws.guide_feat_s4,
                    height,
                    width,
                    y0,
                    y1,
                    &mut ws.nn,
                    &mut ws.strip_a,
                    &mut ws.strip_b,
                    &mut ws.strip_s2,
                    &mut ws.strip_s4,
                    &mut ws.strip_out,
                    out_slice,
                    should_cancel,
                )?;
            }
            return Ok(());
        }

        let s1_ca = &ws.buf_b;
        let feat_s2 = &ws.guide_feat_s2;
        let feat_s4 = &ws.guide_feat_s4;
        let workers = threads.min(n_strips);
        if ws.worker_strips.len() < workers {
            ws.worker_strips.resize_with(workers, StripScratch::default);
        }
        let strip_elems = strip_h * width;
        let queue = Mutex::new(guide_out.data.chunks_mut(strip_elems).enumerate());
        let cancelled = AtomicBool::new(false);

        let run_worker =
            |scratch: &mut StripScratch,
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
                    let y0 = strip_idx * strip_h;
                    let y1 = (y0 + strip_h).min(height);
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
                        self.run_exact_guidance_strip(
                            s1_ca,
                            feat_s2,
                            feat_s4,
                            height,
                            width,
                            y0,
                            y1,
                            &mut scratch.nn,
                            &mut scratch.strip_a,
                            &mut scratch.strip_b,
                            &mut scratch.strip_s2,
                            &mut scratch.strip_s4,
                            &mut scratch.strip_out,
                            out_slice,
                            &mut check,
                        )
                    } else {
                        let mut check = || cancelled.load(Ordering::Relaxed);
                        self.run_exact_guidance_strip(
                            s1_ca,
                            feat_s2,
                            feat_s4,
                            height,
                            width,
                            y0,
                            y1,
                            &mut scratch.nn,
                            &mut scratch.strip_a,
                            &mut scratch.strip_b,
                            &mut scratch.strip_s2,
                            &mut scratch.strip_s4,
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
    fn run_exact_guidance_strip(
        &self,
        s1_ca: &Tensor,
        feat_s2: &Tensor,
        feat_s4: &Tensor,
        height: usize,
        width: usize,
        y0: usize,
        y1: usize,
        nn: &mut NnScratch,
        strip_a: &mut Tensor,
        strip_b: &mut Tensor,
        strip_s2: &mut Tensor,
        strip_s4: &mut Tensor,
        strip_out: &mut Tensor,
        out_slice: &mut [f32],
        should_cancel: &mut impl FnMut() -> bool,
    ) -> Result<(), At<LtmError>> {
        let slope = self.config.leaky_relu_slope;
        let r1 = y0.saturating_sub(1)..(y1 + 1).min(height);
        let r2 = r1.start.saturating_sub(1)..(r1.end + 1).min(height);
        let r3 = r2.start.saturating_sub(1)..(r2.end + 1).min(height);

        if !conv2d_window_cancellable(
            s1_ca,
            0,
            height,
            r3.clone(),
            &self.guide_s1.conv1,
            nn,
            strip_a,
            should_cancel,
        ) {
            return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
        }
        leaky_relu_inplace(strip_a, slope);

        if !conv2d_window_cancellable(
            strip_a,
            r3.start,
            height,
            r2.clone(),
            &self.guide_s1.conv2,
            nn,
            strip_b,
            should_cancel,
        ) {
            return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
        }
        leaky_relu_inplace(strip_b, slope);

        if !conv2d_window_cancellable(
            strip_b,
            r2.start,
            height,
            r1.clone(),
            &self.guide_s1.conv3,
            nn,
            strip_a,
            should_cancel,
        ) {
            return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
        }
        leaky_relu_inplace(strip_a, slope);

        bilinear_resize_rows(
            feat_s4,
            height,
            width,
            r1.clone(),
            self.config.resize_align_corners,
            strip_s4,
        );
        bilinear_resize_rows(
            feat_s2,
            height,
            width,
            r1.clone(),
            self.config.resize_align_corners,
            strip_s2,
        );

        let (f0, f1, f2) = match self.config.ltm_guide_concat_order {
            GuideConcatOrder::S4S2S1 => (&*strip_s4, &*strip_s2, &*strip_a),
            GuideConcatOrder::S1S2S4 => (&*strip_a, &*strip_s2, &*strip_s4),
            GuideConcatOrder::S2S1S4 => (&*strip_s2, &*strip_a, &*strip_s4),
        };
        if !conv2d_window_concat3_cancellable(
            f0,
            f1,
            f2,
            r1.start,
            height,
            y0..y1,
            &self.fuse_conv0,
            nn,
            strip_b,
            should_cancel,
        ) {
            return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
        }
        leaky_relu_inplace(strip_b, slope);

        if !conv2d_window_cancellable(
            strip_b,
            y0,
            height,
            y0..y1,
            &self.fuse_conv1,
            nn,
            strip_out,
            should_cancel,
        ) {
            return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
        }
        tanh_inplace(strip_out);
        out_slice.copy_from_slice(&strip_out.data);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_grid_predictor(
        &self,
        width: usize,
        height: usize,
        gain_rgb: &[f32],
        gtm_rgb: &[f32],
        ws: &mut LtmWorkspace,
        threads: usize,
        should_cancel: &mut impl FnMut() -> bool,
    ) -> Result<(), At<LtmError>> {
        self.run_grid_predictor_into(
            width,
            height,
            gain_rgb,
            gtm_rgb,
            &mut ws.nn,
            &mut ws.buf_a,
            &mut ws.buf_b,
            &mut ws.grid_dhw5,
            threads,
            should_cancel,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_grid_predictor_into(
        &self,
        width: usize,
        height: usize,
        gain_rgb: &[f32],
        gtm_rgb: &[f32],
        nn: &mut NnScratch,
        buf_a: &mut Tensor,
        buf_b: &mut Tensor,
        grid_dhw5: &mut Vec<f32>,
        threads: usize,
        should_cancel: &mut impl FnMut() -> bool,
    ) -> Result<(), At<LtmError>> {
        run_grid_weights_into(
            &self.grid,
            self.config.ltm_grid_input_size,
            &self.config,
            width,
            height,
            gain_rgb,
            gtm_rgb,
            nn,
            buf_a,
            buf_b,
            grid_dhw5,
            threads,
            should_cancel,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn run_grid_weights_into(
    grid: &GridPredWeights,
    target: usize,
    config: &ModelConfig,
    width: usize,
    height: usize,
    gain_rgb: &[f32],
    gtm_rgb: &[f32],
    nn: &mut NnScratch,
    buf_a: &mut Tensor,
    buf_b: &mut Tensor,
    grid_dhw5: &mut Vec<f32>,
    threads: usize,
    should_cancel: &mut impl FnMut() -> bool,
) -> Result<(), At<LtmError>> {
    bilinear_resize_rgb_pair_hwc_to_chw(
        gain_rgb,
        width * RGB_CHANNELS,
        gtm_rgb,
        width * RGB_CHANNELS,
        height,
        width,
        target,
        target,
        config.resize_align_corners,
        buf_b,
    );

    let slope = config.leaky_relu_slope;
    let eps = config.gn_eps;

    if !conv2d_window_parallel_cancellable(
        buf_b,
        0,
        target,
        0..target,
        &grid.conv0,
        nn,
        buf_a,
        threads,
        should_cancel,
    ) {
        return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
    }
    group_norm_leaky_relu_inplace_parallel(buf_a, &grid.gn0, eps, slope, threads);
    if should_cancel() {
        return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
    }

    if let Some((ref conv1, ref gn1)) = grid.conv1 {
        if !conv2d_window_parallel_cancellable(
            buf_a,
            0,
            target,
            0..target,
            conv1,
            nn,
            buf_b,
            threads,
            should_cancel,
        ) {
            return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
        }
        group_norm_leaky_relu_inplace_parallel(buf_b, gn1, eps, slope, threads);
        core::mem::swap(buf_a, buf_b);
    }

    if !mbconv_forward_pingpong_parallel_cancellable(
        buf_a,
        buf_b,
        &grid.mbconv,
        slope,
        nn,
        threads,
        should_cancel,
    ) {
        return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
    }
    coord_att_forward_parallel(buf_a, &grid.ca, slope, eps, nn, buf_b, threads);
    if should_cancel() {
        return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
    }

    if !conv2d_window_parallel_cancellable(
        buf_b,
        0,
        target,
        0..target,
        &grid.conv2,
        nn,
        buf_a,
        threads,
        should_cancel,
    ) {
        return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
    }
    leaky_relu_inplace_parallel(buf_a, slope, threads);

    if !conv2d_window_parallel_cancellable(
        buf_a,
        0,
        target,
        0..target,
        &grid.conv3,
        nn,
        buf_b,
        threads,
        should_cancel,
    ) {
        return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
    }
    group_norm_leaky_relu_inplace_parallel(buf_b, &grid.gn3, eps, slope, threads);
    if should_cancel() {
        return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
    }

    let ng = config.ltm_grid_size;
    adaptive_avg_pool2d(buf_b, ng, ng, buf_a);

    conv2d(buf_a, &grid.conv4, nn, buf_b);
    group_norm_inplace(buf_b, &grid.gn4, eps);
    leaky_relu_inplace(buf_b, slope);

    conv2d(buf_b, &grid.head, nn, buf_a);
    core::mem::swap(buf_a, buf_b);
    let d = grid.grid_depth;
    let ng_sq = ng * ng;

    match config.ltm_softplus_channels {
        LtmSoftplusMode::All5 => {
            softplus_inplace(
                buf_b,
                config.ltm_softplus_beta,
                config.ltm_softplus_threshold,
            );
        }
        LtmSoftplusMode::AbcgOnly => {
            let beta = config.ltm_softplus_beta as f64;
            let thresh = config.ltm_softplus_threshold as f64;
            for ch in 0..buf_b.c {
                let is_w = match config.ltm_grid_reshape {
                    GridReshapeOrder::WabcgChannelMajor => ch < d,
                    GridReshapeOrder::AbcgwChannelMajor => ch >= 4 * d,
                    GridReshapeOrder::DepthMajorDx5 => ch % GRID_CHANNELS == 4,
                };
                if !is_w {
                    for v in buf_b.channel_mut(ch) {
                        *v = softplus_scalar(*v as f64, beta, thresh) as f32;
                    }
                }
            }
        }
    }

    grid_dhw5.resize(d * ng * ng * GRID_CHANNELS, 0.0);
    for depth in 0..d {
        let (ch_a, ch_b, ch_c, ch_g, ch_w) = match config.ltm_grid_reshape {
            GridReshapeOrder::WabcgChannelMajor => (
                d + depth,
                2 * d + depth,
                3 * d + depth,
                4 * d + depth,
                depth,
            ),
            GridReshapeOrder::AbcgwChannelMajor => (
                depth,
                d + depth,
                2 * d + depth,
                3 * d + depth,
                4 * d + depth,
            ),
            GridReshapeOrder::DepthMajorDx5 => (
                depth * 5,
                depth * 5 + 1,
                depth * 5 + 2,
                depth * 5 + 3,
                depth * 5 + 4,
            ),
        };
        let plane_a = &buf_b.data[ch_a * ng_sq..(ch_a + 1) * ng_sq];
        let plane_b = &buf_b.data[ch_b * ng_sq..(ch_b + 1) * ng_sq];
        let plane_c = &buf_b.data[ch_c * ng_sq..(ch_c + 1) * ng_sq];
        let plane_g = &buf_b.data[ch_g * ng_sq..(ch_g + 1) * ng_sq];
        let plane_w = &buf_b.data[ch_w * ng_sq..(ch_w + 1) * ng_sq];

        let slice_base = depth * ng_sq * GRID_CHANNELS;
        for p in 0..ng_sq {
            let dst = slice_base + p * GRID_CHANNELS;
            grid_dhw5[dst] = plane_a[p];
            grid_dhw5[dst + 1] = plane_b[p];
            grid_dhw5[dst + 2] = plane_c[p];
            grid_dhw5[dst + 3] = plane_g[p];
            grid_dhw5[dst + 4] = plane_w[p];
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_guidance_branch_cancellable(
    input: &Tensor,
    w: &GuidanceBranchWeights,
    cfg: &ModelConfig,
    i8_tail: Option<(&Int8BranchTail, &PackedConv3x3I8)>,
    nn: &mut NnScratch,
    buf_a: &mut Tensor,
    buf_b: &mut Tensor,
    out: &mut Tensor,
    threads: usize,
    should_cancel: &mut impl FnMut() -> bool,
) -> Result<(), At<LtmError>> {
    let slope = cfg.leaky_relu_slope;
    let eps = cfg.gn_eps;
    let h = input.h;

    if !conv2d_window_parallel_cancellable(
        input,
        0,
        h,
        0..h,
        &w.conv0,
        nn,
        buf_a,
        threads,
        should_cancel,
    ) {
        return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
    }
    group_norm_leaky_relu_inplace_parallel(buf_a, &w.gn0, eps, slope, threads);

    if !mbconv_forward_pingpong_parallel_cancellable(
        buf_a,
        buf_b,
        &w.mbconv,
        slope,
        nn,
        threads,
        should_cancel,
    ) {
        return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
    }
    coord_att_forward_parallel(buf_a, &w.ca, slope, eps, nn, buf_b, threads);

    if let Some((tail_i8, fuse_i8)) = i8_tail {
        return run_branch_tail_i8_tiled(
            buf_b,
            tail_i8,
            fuse_i8,
            slope,
            out,
            threads,
            should_cancel,
        );
    }

    if !conv2d_window_parallel_cancellable(
        buf_b,
        0,
        h,
        0..h,
        &w.conv1,
        nn,
        buf_a,
        threads,
        should_cancel,
    ) {
        return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
    }
    leaky_relu_inplace_parallel(buf_a, slope, threads);

    if !conv2d_window_parallel_cancellable(
        buf_a,
        0,
        h,
        0..h,
        &w.conv2,
        nn,
        buf_b,
        threads,
        should_cancel,
    ) {
        return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
    }
    leaky_relu_inplace_parallel(buf_b, slope, threads);

    if !conv2d_window_parallel_cancellable(
        buf_b,
        0,
        h,
        0..h,
        &w.conv3,
        nn,
        out,
        threads,
        should_cancel,
    ) {
        return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
    }
    leaky_relu_inplace_parallel(out, slope, threads);
    // conv4 (1x1 linear) is algebraically folded into `fuse_conv0` at bind time.
    Ok(())
}

/// Exact algebraic fold of three 24->24 linear `1x1` convs (`conv4` of each guidance branch)
/// into the downstream 72->`c_out` `3x3` `Reflect`-padded `fuse_conv0`.
fn fold_three_1x1_into_3x3(c4s: &[&Conv2dWeights; 3], fuse: &Conv2dWeights) -> Conv2dWeights {
    debug_assert_eq!(fuse.c_in, 72);
    debug_assert_eq!((fuse.kh, fuse.kw), (3, 3));
    let cout = fuse.c_out;
    let mut weight = vec![0.0_f32; cout * 72 * 9];
    let mut bias = vec![0.0_f64; cout];
    if let Some(ref fb) = fuse.bias {
        for oc in 0..cout {
            bias[oc] = fb[oc] as f64;
        }
    }

    for (b_idx, c4) in c4s.iter().enumerate() {
        debug_assert_eq!((c4.c_in, c4.c_out, c4.kh, c4.kw), (24, 24, 1, 1));
        let c_off = b_idx * 24;
        for (oc, bias_oc) in bias.iter_mut().enumerate().take(cout) {
            if let Some(ref b4) = c4.bias {
                for (k, &b4_k) in b4.iter().enumerate() {
                    let fuse_base = (oc * 72 + c_off + k) * 9;
                    let mut w_sum = 0.0_f64;
                    for t in 0..9 {
                        w_sum += fuse.weight[fuse_base + t] as f64;
                    }
                    *bias_oc += w_sum * (b4_k as f64);
                }
            }
            for j in 0..24 {
                let dst_base = (oc * 72 + c_off + j) * 9;
                for t in 0..9 {
                    let mut sum = 0.0_f64;
                    for k in 0..24 {
                        let fuse_base = (oc * 72 + c_off + k) * 9;
                        sum += (fuse.weight[fuse_base + t] as f64) * (c4.weight[k * 24 + j] as f64);
                    }
                    weight[dst_base + t] = sum as f32;
                }
            }
        }
    }
    let bias_f32: Vec<f32> = bias.into_iter().map(|v| v as f32).collect();
    Conv2dWeights::build(72, cout, 3, 3, 1, 1, fuse.pad_mode, weight, Some(bias_f32))
}

/// Reusable scratch buffers for [`LtmModel`] inference across calls.
#[derive(Debug, Default)]
pub struct LtmWorkspace {
    pub(crate) nn: NnScratch,
    guide_in_s1: Tensor,
    guide_in_down: Tensor,
    guide_out_down: Tensor,
    guide_in_sub: Tensor,
    pub(crate) guide_feat_s2: Tensor,
    guide_feat_s4: Tensor,
    pub(crate) strip_a: Tensor,
    pub(crate) strip_b: Tensor,
    pub(crate) strip_s2: Tensor,
    pub(crate) strip_s4: Tensor,
    pub(crate) strip_out: Tensor,
    pub(crate) worker_strips: Vec<StripScratch>,
    s2_scratch: BranchScratch,
    s4_grid_scratch: BranchScratch,
    guide_out: Tensor,
    buf_a: Tensor,
    pub(crate) buf_b: Tensor,
    grid_dhw5: Vec<f32>,
    ltm_rgb_out: Vec<f32>,
}

/// Reusable scratch for a concurrent DAG branch (`s2`, or `s4 -> grid_predictor`).
#[derive(Debug, Default)]
struct BranchScratch {
    nn: NnScratch,
    in_sub: Tensor,
    buf_a: Tensor,
    buf_b: Tensor,
}

/// Extract single-channel guidance input from HWC RGB (parallel on large images).
fn extract_guide_channel(
    gain_rgb: &[f32],
    width: usize,
    height: usize,
    channel: GuideInputChannel,
    out: &mut Tensor,
    threads: usize,
) {
    let hw = height * width;
    out.resize_uninit_zero(1, height, width);
    let workers = threads.min(height).max(1);
    if workers <= 1 || hw < 65_536 {
        extract_guide_chunk(&mut out.data, gain_rgb, channel);
        return;
    }
    let chunk_px = hw.div_ceil(workers);
    crate::parallel::scope(|s| {
        for (idx, dst) in out.data.chunks_mut(chunk_px).enumerate() {
            let p0 = idx * chunk_px;
            let src = &gain_rgb[p0 * 3..(p0 + dst.len()) * 3];
            s.spawn(move || extract_guide_chunk(dst, src, channel));
        }
    });
}

#[inline]
fn extract_guide_chunk(dst: &mut [f32], src_rgb: &[f32], channel: GuideInputChannel) {
    let (pixels, _) = src_rgb.as_chunks::<3>();
    match channel {
        GuideInputChannel::Red => {
            for (d, px) in dst.iter_mut().zip(pixels) {
                *d = px[0];
            }
        }
        GuideInputChannel::Green => {
            for (d, px) in dst.iter_mut().zip(pixels) {
                *d = px[1];
            }
        }
        GuideInputChannel::Blue => {
            for (d, px) in dst.iter_mut().zip(pixels) {
                *d = px[2];
            }
        }
        GuideInputChannel::LumaBt709 => {
            for (d, px) in dst.iter_mut().zip(pixels) {
                *d = 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2];
            }
        }
    }
}

/// Reusable per-worker scratch buffers for parallel strip-fused guidance evaluation.
#[derive(Debug, Default)]
pub(crate) struct StripScratch {
    pub(crate) nn: NnScratch,
    pub(crate) strip_a: Tensor,
    pub(crate) strip_b: Tensor,
    pub(crate) strip_s2: Tensor,
    pub(crate) strip_s4: Tensor,
    pub(crate) strip_out: Tensor,
}

impl LtmWorkspace {
    #[inline]
    pub(crate) fn ltm_rgb_slice(&self) -> &[f32] {
        &self.ltm_rgb_out
    }

    #[inline]
    pub(crate) fn ltm_rgb_mut(&mut self) -> &mut Vec<f32> {
        &mut self.ltm_rgb_out
    }
}

/// Owned outputs from [`LtmModel::predict_and_render`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct LtmPrediction {
    width: usize,
    height: usize,
    grid_width: usize,
    grid_height: usize,
    grid_depth: usize,
    guide: Vec<f32>,
    grid: Vec<f32>,
    ltm_rgb: Vec<f32>,
}

impl LtmPrediction {
    /// Image width in pixels.
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }
    /// Image height in pixels.
    #[must_use]
    pub const fn height(&self) -> usize {
        self.height
    }
    /// Grid width `N_g`.
    #[must_use]
    pub const fn grid_width(&self) -> usize {
        self.grid_width
    }
    /// Grid height `N_g`.
    #[must_use]
    pub const fn grid_height(&self) -> usize {
        self.grid_height
    }
    /// Grid depth `N_c`.
    #[must_use]
    pub const fn grid_depth(&self) -> usize {
        self.grid_depth
    }
    /// Predicted guidance map `(H, W)` in `[-1, 1]`.
    #[must_use]
    pub fn guide(&self) -> &[f32] {
        &self.guide
    }
    /// Predicted coefficient grid `(D, H_g, W_g, 5)` in `(A, B, C, G, W')` order.
    #[must_use]
    pub fn grid(&self) -> &[f32] {
        &self.grid
    }
    /// Rendered local tone-mapped linear RGB `(H, W, 3)`.
    #[must_use]
    pub fn ltm_rgb(&self) -> &[f32] {
        &self.ltm_rgb
    }
    /// Consume and return the rendered `(H, W, 3)` linear RGB buffer.
    #[must_use]
    pub fn into_ltm_rgb(self) -> Vec<f32> {
        self.ltm_rgb
    }
}

/// Borrowed outputs pointing directly into [`LtmWorkspace`] (zero copy).
#[derive(Debug)]
#[non_exhaustive]
pub struct LtmPredictionRef<'a> {
    width: usize,
    height: usize,
    grid_width: usize,
    grid_height: usize,
    grid_depth: usize,
    guide: &'a [f32],
    grid: &'a [f32],
    ltm_rgb: &'a [f32],
}

impl<'a> LtmPredictionRef<'a> {
    /// Image width in pixels.
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }
    /// Image height in pixels.
    #[must_use]
    pub const fn height(&self) -> usize {
        self.height
    }
    /// Grid width `N_g`.
    #[must_use]
    pub const fn grid_width(&self) -> usize {
        self.grid_width
    }
    /// Grid height `N_g`.
    #[must_use]
    pub const fn grid_height(&self) -> usize {
        self.grid_height
    }
    /// Grid depth `N_c`.
    #[must_use]
    pub const fn grid_depth(&self) -> usize {
        self.grid_depth
    }
    /// Predicted guidance map `(H, W)` in `[-1, 1]`.
    #[must_use]
    pub const fn guide(&self) -> &'a [f32] {
        self.guide
    }
    /// Predicted coefficient grid `(D, H_g, W_g, 5)` in `(A, B, C, G, W')` order.
    #[must_use]
    pub const fn grid(&self) -> &'a [f32] {
        self.grid
    }
    /// Rendered local tone-mapped linear RGB `(H, W, 3)`.
    #[must_use]
    pub const fn ltm_rgb(&self) -> &'a [f32] {
        self.ltm_rgb
    }
}

#[inline]
fn preserve_stop_reason(err: At<LtmError>, pulse: &dyn Pulse) -> At<LtmError> {
    if matches!(err.error(), LtmError::Cancelled(_))
        && let Err(reason) = pulse.check()
    {
        return err.map_error(|_| LtmError::Cancelled(reason));
    }
    err
}

/// Reference tone curve `f_TM(x; a, b, c)` matching the Style #0 numerical settings:
/// - `x` clamped to `[1e-8, 1 - 1e-8]` in `f32`
/// - power base lower-bounded at `1e-8`
/// - exponent clamped to `[-4, 32]`
/// - `ln(base)` and `exp` argument clamped to `[-40, 40]`
/// - denominator `+ 1e-8`
#[cfg(test)]
#[inline]
pub(crate) fn tone_curve_ref_f32(x: f32, a: f32, b: f32, c: f32) -> f32 {
    let x = x.clamp(1e-8_f32, 1.0_f32 - 1e-8_f32);
    let term_x = safe_pow_ref_f32(x, a);
    let term_c = safe_pow_ref_f32(c * (1.0_f32 - x), b);
    term_x / (term_x + term_c + 1e-8_f32)
}

#[cfg(test)]
#[inline]
fn safe_pow_ref_f32(base: f32, exp: f32) -> f32 {
    let base = base.max(1e-8_f32);
    let exp = exp.clamp(-4.0_f32, 32.0_f32);
    let log_base = base.ln().clamp(-40.0_f32, 40.0_f32);
    (exp * log_base).clamp(-40.0_f32, 40.0_f32).exp()
}

/// Endpoint-aligned spatial grid coordinate (`align_corners=true`), mapping singleton axes to `0.0`.
#[inline]
fn spatial_grid_coord_ref(idx: usize, img_len: usize, grid_len: usize) -> f64 {
    if grid_len <= 1 || img_len <= 1 {
        0.0
    } else {
        (idx as f64) * ((grid_len - 1) as f64) / ((img_len - 1) as f64)
    }
}

#[inline]
fn bracket_nonneg(coord: f64, len: usize) -> (usize, usize, f64) {
    if len <= 1 {
        return (0, 0, 0.0);
    }
    let max_idx = (len - 1) as f64;
    let clamped = coord.clamp(0.0, max_idx);
    let i0 = (clamped as usize).min(len - 1);
    let i1 = (i0 + 1).min(len - 1);
    let frac = clamped - (i0 as f64);
    (i0, i1, frac)
}

#[allow(clippy::too_many_arguments)]
fn render_ltm_ref(
    width: usize,
    height: usize,
    grid_width: usize,
    grid_height: usize,
    grid_depth: usize,
    gain_rgb: &[f32],
    gtm_rgb: &[f32],
    guide: &[f32],
    grid: &[f32],
    _config: &ModelConfig,
    out: &mut Vec<f32>,
    threads: usize,
    should_cancel: &mut impl FnMut() -> bool,
) -> Result<(), At<LtmError>> {
    let row_elems = width * RGB_CHANNELS;
    let rgb_len = height * row_elems;
    try_resize_zero_f32(out, rgb_len)
        .map_err(|requested_bytes| at!(LtmError::OutOfMemory { requested_bytes }))?;

    let row_stride = grid_width * GRID_CHANNELS;
    let slice_stride = grid_height * row_stride;

    let x_brackets: Vec<(usize, usize, f64)> = (0..width)
        .map(|x| {
            let (x0, x1, fx) =
                bracket_nonneg(spatial_grid_coord_ref(x, width, grid_width), grid_width);
            (x0 * GRID_CHANNELS, x1 * GRID_CHANNELS, fx)
        })
        .collect();

    if threads <= 1 || height < 32 {
        for y in 0..height {
            if (y & 63) == 0 && should_cancel() {
                return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
            }
            let (y0, y1, fy) =
                bracket_nonneg(spatial_grid_coord_ref(y, height, grid_height), grid_height);
            let y0_off = y0 * row_stride;
            let y1_off = y1 * row_stride;
            let px_start = y * width;
            let rgb_start = px_start * RGB_CHANNELS;
            let rgb_end = rgb_start + row_elems;

            crate::nn_kernels::render_ltm_row(
                &x_brackets,
                y0_off,
                y1_off,
                fy,
                slice_stride,
                grid_depth,
                &gain_rgb[rgb_start..rgb_end],
                &gtm_rgb[rgb_start..rgb_end],
                &guide[px_start..px_start + width],
                grid,
                &mut out[rgb_start..rgb_end],
            );
        }
        return Ok(());
    }

    const CHUNK_ROWS: usize = 32;
    let n_chunks = height.div_ceil(CHUNK_ROWS);
    let workers = threads.min(n_chunks);
    let queue = Mutex::new(out.chunks_mut(CHUNK_ROWS * row_elems).enumerate());
    let cancelled = AtomicBool::new(false);
    let x_ref = &x_brackets;

    let run_worker = |is_main: bool, main_cancel: &mut Option<&mut dyn FnMut() -> bool>| {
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
            let Some((chunk_idx, out_chunk)) = next else {
                break;
            };
            let y_start = chunk_idx * CHUNK_ROWS;
            let rows_in_chunk = out_chunk.len() / row_elems;
            for dy in 0..rows_in_chunk {
                let y = y_start + dy;
                let (y0, y1, fy) =
                    bracket_nonneg(spatial_grid_coord_ref(y, height, grid_height), grid_height);
                let y0_off = y0 * row_stride;
                let y1_off = y1 * row_stride;
                let px_start = y * width;
                let rgb_start = px_start * RGB_CHANNELS;
                crate::nn_kernels::render_ltm_row(
                    x_ref,
                    y0_off,
                    y1_off,
                    fy,
                    slice_stride,
                    grid_depth,
                    &gain_rgb[rgb_start..rgb_start + row_elems],
                    &gtm_rgb[rgb_start..rgb_start + row_elems],
                    &guide[px_start..px_start + width],
                    grid,
                    &mut out_chunk[dy * row_elems..(dy + 1) * row_elems],
                );
            }
        }
    };

    crate::parallel::scope(|s| {
        for _ in 1..workers {
            s.spawn(|| {
                let mut none: Option<&mut dyn FnMut() -> bool> = None;
                run_worker(false, &mut none);
            });
        }
        let mut main_cb: Option<&mut dyn FnMut() -> bool> = Some(should_cancel);
        run_worker(true, &mut main_cb);
    });

    if cancelled.load(Ordering::Relaxed) {
        return Err(at!(LtmError::Cancelled(StopReason::Cancelled)));
    }
    Ok(())
}

fn validate_rgb_inputs(
    width: usize,
    height: usize,
    gain_rgb: &[f32],
    gtm_rgb: &[f32],
) -> Result<(), At<LtmError>> {
    if width == 0 || height == 0 {
        return Err(at!(LtmError::InvalidDimensions { width, height }));
    }
    let expected = height
        .checked_mul(width)
        .and_then(|n| n.checked_mul(RGB_CHANNELS))
        .ok_or_else(|| at!(LtmError::InvalidDimensions { width, height }))?;
    if gain_rgb.len() != expected {
        return Err(at!(LtmError::LengthMismatch {
            name: "gain_rgb",
            expected,
            actual: gain_rgb.len(),
        }));
    }
    if gtm_rgb.len() != expected {
        return Err(at!(LtmError::LengthMismatch {
            name: "gtm_rgb",
            expected,
            actual: gtm_rgb.len(),
        }));
    }
    for (idx, &v) in gain_rgb.iter().enumerate() {
        if !v.is_finite() {
            return Err(at!(LtmError::NonFiniteInput {
                name: "gain_rgb",
                index: idx,
            }));
        }
    }
    for (idx, &v) in gtm_rgb.iter().enumerate() {
        if !v.is_finite() {
            return Err(at!(LtmError::NonFiniteInput {
                name: "gtm_rgb",
                index: idx,
            }));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::ParameterStoreBuilder;

    fn add_conv(
        b: &mut ParameterStoreBuilder,
        prefix: &str,
        cout: usize,
        cin_pg: usize,
        k: usize,
        with_bias: bool,
        val: f32,
    ) {
        b.add(
            format!("{prefix}.weight"),
            vec![cout, cin_pg, k, k],
            vec![val; cout * cin_pg * k * k],
        );
        if with_bias {
            b.add(format!("{prefix}.bias"), vec![cout], vec![0.0; cout]);
        }
    }

    fn add_gn(b: &mut ParameterStoreBuilder, prefix: &str, c: usize) {
        b.add(format!("{prefix}.weight"), vec![c], vec![1.0; c]);
        b.add(format!("{prefix}.bias"), vec![c], vec![0.0; c]);
    }

    fn add_mbconv(b: &mut ParameterStoreBuilder, prefix: &str, c: usize) {
        add_conv(b, &format!("{prefix}.dw3"), c, 1, 3, true, 0.01);
        add_conv(b, &format!("{prefix}.dw3_d2"), c, 1, 3, true, 0.01);
        add_conv(b, &format!("{prefix}.dw5"), c, 1, 5, true, 0.01);
        add_conv(b, &format!("{prefix}.pw1"), c, c, 1, true, 0.01);
    }

    fn add_ca(b: &mut ParameterStoreBuilder, prefix: &str, c: usize, r: usize) {
        let mid = (c / r).max(8);
        add_conv(b, &format!("{prefix}.reduce"), mid, c, 1, false, 0.01);
        add_gn(b, &format!("{prefix}.gn"), mid);
        add_conv(b, &format!("{prefix}.conv_h"), c, mid, 1, false, 0.01);
        add_conv(b, &format!("{prefix}.conv_w"), c, mid, 1, false, 0.01);
    }

    fn synthetic_ltm_store(depth: usize) -> ParameterStore {
        let mut b = ParameterStoreBuilder::new();
        for s in ["s1", "s2", "s4"] {
            let p = format!("ltm.guide.{s}");
            add_conv(&mut b, &format!("{p}.conv0"), 12, 1, 3, true, 0.02);
            add_gn(&mut b, &format!("{p}.gn0"), 12);
            add_mbconv(&mut b, &format!("{p}.mbconv"), 12);
            add_ca(&mut b, &format!("{p}.ca"), 12, 4);
            add_conv(&mut b, &format!("{p}.conv1"), 24, 12, 3, true, 0.01);
            add_conv(&mut b, &format!("{p}.conv2"), 24, 24, 3, true, 0.01);
            add_conv(&mut b, &format!("{p}.conv3"), 24, 24, 3, true, 0.01);
            add_conv(&mut b, &format!("{p}.conv4"), 24, 24, 1, true, 0.01);
        }
        add_conv(&mut b, "ltm.guide.fuse_conv0", 24, 72, 3, true, 0.01);
        add_conv(&mut b, "ltm.guide.fuse_conv1", 1, 24, 1, true, 0.01);

        add_conv(&mut b, "ltm.grid.conv0", 24, 6, 3, true, 0.01);
        add_gn(&mut b, "ltm.grid.gn0", 24);
        add_mbconv(&mut b, "ltm.grid.mbconv", 24);
        add_ca(&mut b, "ltm.grid.ca", 24, 4);
        add_conv(&mut b, "ltm.grid.conv2", 48, 24, 3, true, 0.01);
        add_conv(&mut b, "ltm.grid.conv3", 48, 48, 3, true, 0.01);
        add_gn(&mut b, "ltm.grid.gn3", 48);
        add_conv(&mut b, "ltm.grid.conv4", 48, 48, 3, true, 0.01);
        add_gn(&mut b, "ltm.grid.gn4", 48);
        add_conv(&mut b, "ltm.grid.head", depth * 5, 48, 1, true, 0.01);
        b.build().unwrap()
    }

    #[test]
    fn synthetic_ltm_runs_and_reuses_workspace_and_checks_cancellation() {
        let store = synthetic_ltm_store(18);
        let cfg = ModelConfig::default()
            .with_ltm_grid_input_size(16)
            .with_ltm_grid_size(8);
        let model = LtmModel::bind(&store, cfg).unwrap();
        assert_eq!(model.grid_depth(), 18);

        let (w, h) = (13, 11);
        let gain: Vec<f32> = (0..h * w * 3).map(|i| (i % 17) as f32 / 16.0).collect();
        let gtm: Vec<f32> = (0..h * w * 3).map(|i| (i % 11) as f32 / 10.0).collect();

        let mut ws = LtmWorkspace::default();
        let out1 = model
            .predict_and_render(w, h, &gain, &gtm, &mut ws, &how_far::NoPulse)
            .unwrap();
        let out2 = model
            .predict_and_render(w, h, &gain, &gtm, &mut ws, &how_far::NoPulse)
            .unwrap();

        assert_eq!(out1.guide().len(), h * w);
        assert_eq!(out1.grid().len(), 18 * 8 * 8 * 5);
        assert_eq!(out1.ltm_rgb().len(), h * w * 3);
        assert!(
            out1.guide()
                .iter()
                .all(|v| v.is_finite() && *v >= -1.0 && *v <= 1.0)
        );
        assert!(out1.grid().iter().all(|v| v.is_finite() && *v >= 0.0));
        assert!(out1.ltm_rgb().iter().all(|v| v.is_finite()));
        assert_eq!(out1.ltm_rgb(), out2.ltm_rgb());

        struct AlwaysStop;
        impl how_far::Stop for AlwaysStop {
            fn check(&self) -> Result<(), StopReason> {
                Err(StopReason::TimedOut)
            }
        }
        let err = model
            .predict_and_render(
                w,
                h,
                &gain,
                &gtm,
                &mut ws,
                &how_far::StopOnly::new(AlwaysStop),
            )
            .unwrap_err();
        assert_eq!(err.error(), &LtmError::Cancelled(StopReason::TimedOut));

        let mut bad = gain.clone();
        bad[5] = f32::NAN;
        let err = model
            .predict_and_render(w, h, &bad, &gtm, &mut ws, &how_far::NoPulse)
            .unwrap_err();
        assert_eq!(
            err.error(),
            &LtmError::NonFiniteInput {
                name: "gain_rgb",
                index: 5
            }
        );
    }

    #[test]
    fn tone_curve_ref_f32_handles_extremes_cleanly() {
        assert!(tone_curve_ref_f32(0.0, 1.5, 1.2, 0.9).is_finite());
        assert!(tone_curve_ref_f32(1.0, 1.5, 1.2, 0.9).is_finite());
        assert!(tone_curve_ref_f32(5.0, 100.0, -10.0, 0.0).is_finite());
        assert!(tone_curve_ref_f32(-1.0, 0.5, 0.5, 1.0).is_finite());
        let mid = tone_curve_ref_f32(0.5, 1.0, 1.0, 1.0);
        assert!((mid - 0.5).abs() < 1e-6);
    }
}
