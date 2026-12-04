//! Clean-room pure-Rust (`#![forbid(unsafe_code)]`) neural photofinishing and local
//! tone-mapping engine (`zentone-neural`), implementing the public *Modular Neural
//! Image Signal Processing* architecture (Afifi et al.,
//! `https://arxiv.org/html/2512.08564v4`, Section 2.3 and Appendix C–D).
//!
//! ## Clean-Room Provenance
//!
//! This crate is an independent clean-room implementation built exclusively from:
//! - the public academic paper specification (equations, figures, and hyperparameters),
//! - standard mathematical and Rust documentation, and
//! - a neutral tensor/scalar interface specification plus black-box output-similarity
//!   checks run by a separate blind evaluator.
//!
//! No external reference source code was read or inspected during implementation, and
//! no third-party weights or evaluation images are included in this repository. All
//! parameters are supplied by the caller at runtime via [`checkpoint::ParameterStore`].

use core::fmt;

use whereat::prelude::*;

whereat::define_at_crate_info!(path = "dev/zentone-neural/");

pub mod checkpoint;
pub mod config;
pub mod image;
pub mod ltm;
mod ltm_fast;
mod nn;
mod nn_kernels;
mod parallel;
pub mod photofinish;
pub mod style;

pub use checkpoint::{CheckpointError, ParameterStore, ParameterStoreBuilder};
pub use config::{ConfigError, LtmQuality, ModelConfig};
pub use how_far::{NoPulse, Pulse, StopOnly, StopReason};
pub use image::{ImageError, ResourceEstimate, ResourceLimits, RgbImageMut, RgbImageRef};
pub use ltm::{LtmError, LtmModel, LtmPrediction, LtmPredictionRef, LtmWorkspace};
pub use photofinish::{
    PhotofinishError, PhotofinishModel, PhotofinishOutput, PhotofinishOutputRef,
    PhotofinishSummary, PhotofinishWorkspace,
};
pub use style::{CubeLut3d, LookPreset, StyleControls, StyleError};
pub use whereat::At;

/// Fallibly allocate a zeroed `Vec<f32>` via `bytemuck::allocation::try_zeroed_vec`.
#[inline]
pub(crate) fn try_alloc_zeroed_f32(len: usize) -> Result<Vec<f32>, usize> {
    bytemuck::allocation::try_zeroed_vec(len).map_err(|_| len.saturating_mul(4))
}

/// Fallibly resize `buf` to `len` elements filled with `0.0` (zero-alloc on warm reuse).
#[inline]
pub(crate) fn try_resize_zero_f32(buf: &mut Vec<f32>, len: usize) -> Result<(), usize> {
    if len > buf.capacity() {
        let extra = len - buf.len();
        buf.try_reserve(extra).map_err(|_| len.saturating_mul(4))?;
    }
    buf.resize(len, 0.0);
    Ok(())
}

/// Number of channels per grid node: `(A, B, C, G, W_pre_sigmoid)`.
pub const GRID_CHANNELS: usize = 5;

/// Number of color channels in HWC linear RGB tensors.
pub const RGB_CHANNELS: usize = 3;

/// Spatial and grid dimensions for [`render_ltm`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct RenderDimensions {
    width: usize,
    height: usize,
    grid_width: usize,
    grid_height: usize,
    grid_depth: usize,
}

impl RenderDimensions {
    /// Construct validated spatial and grid dimensions for [`render_ltm`].
    pub fn new(
        width: usize,
        height: usize,
        grid_width: usize,
        grid_height: usize,
        grid_depth: usize,
    ) -> Result<Self, At<RenderError>> {
        let dims = Self {
            width,
            height,
            grid_width,
            grid_height,
            grid_depth,
        };
        dims.validate().at()?;
        Ok(dims)
    }

    /// Output / input image width in pixels (`WIDTH`).
    #[inline]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// Output / input image height in pixels (`HEIGHT`).
    #[inline]
    pub const fn height(&self) -> usize {
        self.height
    }

    /// Coefficient grid width (`GRID_WIDTH`, `N_g` along x).
    #[inline]
    pub const fn grid_width(&self) -> usize {
        self.grid_width
    }

    /// Coefficient grid height (`GRID_HEIGHT`, `N_g` along y).
    #[inline]
    pub const fn grid_height(&self) -> usize {
        self.grid_height
    }

    /// Coefficient grid depth (`GRID_DEPTH`, `N_c` along guide axis).
    #[inline]
    pub const fn grid_depth(&self) -> usize {
        self.grid_depth
    }

    /// Validate that all dimensions are non-zero and element counts do not overflow `usize`.
    pub fn validate(&self) -> Result<(), At<RenderError>> {
        if self.width == 0
            || self.height == 0
            || self.grid_width == 0
            || self.grid_height == 0
            || self.grid_depth == 0
        {
            return Err(at!(RenderError::ZeroDimension(*self)));
        }
        let _ = self.rgb_len().at()?;
        let _ = self.guide_len().at()?;
        let _ = self.grid_len().at()?;
        Ok(())
    }

    /// Expected number of `f32` elements in an HWC RGB tensor (`HEIGHT * WIDTH * 3`).
    pub fn rgb_len(&self) -> Result<usize, At<RenderError>> {
        self.height
            .checked_mul(self.width)
            .and_then(|n| n.checked_mul(RGB_CHANNELS))
            .ok_or_else(|| at!(RenderError::DimensionOverflow(*self)))
    }

    /// Expected number of `f32` elements in the HW guide map (`HEIGHT * WIDTH`).
    pub fn guide_len(&self) -> Result<usize, At<RenderError>> {
        self.height
            .checked_mul(self.width)
            .ok_or_else(|| at!(RenderError::DimensionOverflow(*self)))
    }

    /// Expected number of `f32` elements in the `(D, H_g, W_g, 5)` coefficient grid.
    pub fn grid_len(&self) -> Result<usize, At<RenderError>> {
        self.grid_depth
            .checked_mul(self.grid_height)
            .and_then(|n| n.checked_mul(self.grid_width))
            .and_then(|n| n.checked_mul(GRID_CHANNELS))
            .ok_or_else(|| at!(RenderError::DimensionOverflow(*self)))
    }
}

/// Errors returned by [`render_ltm`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum RenderError {
    /// At least one spatial or grid dimension is zero.
    ZeroDimension(RenderDimensions),
    /// Tensor element count overflowed `usize`.
    DimensionOverflow(RenderDimensions),
    /// An input tensor did not have the expected element count.
    LengthMismatch {
        /// Human-readable tensor name.
        tensor: &'static str,
        /// Expected element count.
        expected: usize,
        /// Actual element count provided.
        actual: usize,
    },
    /// Fallible buffer allocation failed.
    OutOfMemory {
        /// Requested allocation size in bytes.
        requested_bytes: usize,
    },
}

impl fmt::Display for RenderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDimension(d) => write!(
                f,
                "all dimensions must be >= 1, got image={}x{}, grid={}x{}x{}",
                d.width, d.height, d.grid_width, d.grid_height, d.grid_depth
            ),
            Self::DimensionOverflow(d) => write!(
                f,
                "dimension overflow for image={}x{}, grid={}x{}x{}",
                d.width, d.height, d.grid_width, d.grid_height, d.grid_depth
            ),
            Self::LengthMismatch {
                tensor,
                expected,
                actual,
            } => write!(
                f,
                "{tensor} length mismatch: expected {expected} f32 values, got {actual}"
            ),
            Self::OutOfMemory { requested_bytes } => {
                write!(f, "out of memory allocating {requested_bytes} bytes")
            }
        }
    }
}

impl std::error::Error for RenderError {}

/// Numerically stable logistic sigmoid: `1 / (1 + exp(-z))`.
#[inline]
pub fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let ez = z.exp();
        ez / (1.0 + ez)
    }
}

/// Parametric tone-mapping curve `f_TM(x; a, b, c)` from Equation (5):
///
/// ```text
/// f_TM(x; a, b, c) = x^a / (x^a + (c * (1 - x))^b)
/// ```
///
/// Boundary and numerical stability conventions:
/// - The paper defines `x in [0, 1]`. Because local gain `X_LTM = I_gain * G_LTM`
///   can exceed `1.0` on highlights or drop below `0.0` on negative inputs, `x` is
///   clamped to `[0.0, 1.0]` before exponentiation to prevent `NaN` from negative
///   bases raised to non-integer powers.
/// - `c` is clamped to `>= 0.0` (grid outputs are non-negative via Softplus in the paper).
/// - At `x = 0.0` (with `a > 0`), returns exact `0.0`; at `x = 1.0` (with `b > 0`),
///   returns exact `1.0`.
/// - For `x in (0, 1)` and `c > 0`, falls back to the mathematically identical
///   log-space form `sigmoid(a * ln(x) - b * ln(c * (1 - x)))` if `x^a + (c*(1-x))^b`
///   underflows to zero or overflows to infinity.
#[inline]
pub fn tone_curve(x: f64, a: f64, b: f64, c: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    let c = c.max(0.0);

    if x <= 0.0 {
        return if a > 0.0 {
            0.0
        } else {
            1.0 / (1.0 + c.powf(b))
        };
    }
    if x >= 1.0 {
        return if b > 0.0 { 1.0 } else { 0.5 };
    }
    if c <= 0.0 {
        return if b > 0.0 {
            1.0
        } else {
            let xa = x.powf(a);
            xa / (xa + 1.0)
        };
    }

    let xa = x.powf(a);
    let cx1 = c * (1.0 - x);
    let cx1b = cx1.powf(b);
    let denom = xa + cx1b;

    if denom > 0.0 && denom.is_finite() {
        xa / denom
    } else {
        // Underflow/overflow-safe identity:
        // x^a / (x^a + (c*(1-x))^b) == sigmoid(a*ln(x) - b*ln(c*(1-x)))
        sigmoid(a * x.ln() - b * cx1.ln())
    }
}

/// Map a pixel index `idx in 0..img_len` to a continuous grid coordinate in `[0, grid_len - 1]`
/// using endpoint-aligned (`align_corners = true`) `linspace(-1, 1)` geometry.
///
/// - When `img_len > 1`, `idx = 0` maps to `0.0` and `idx = img_len - 1` maps to `(grid_len - 1)`.
/// - When `img_len == 1`, maps to the grid center `0.5 * (grid_len - 1)`.
#[inline]
pub fn spatial_grid_coord(idx: usize, img_len: usize, grid_len: usize) -> f64 {
    if grid_len <= 1 {
        0.0
    } else if img_len <= 1 {
        0.5 * ((grid_len - 1) as f64)
    } else {
        (idx as f64) * ((grid_len - 1) as f64) / ((img_len - 1) as f64)
    }
}

/// Map a normalized guide value `g in [-1, 1]` to a continuous depth coordinate
/// in `[0, grid_depth - 1]` using endpoint-aligned (`align_corners = true`) geometry
/// with border clamping (`padding_mode = 'border'`).
#[inline]
pub fn depth_grid_coord(guide: f64, grid_depth: usize) -> f64 {
    if grid_depth <= 1 {
        0.0
    } else {
        let g = guide.clamp(-1.0, 1.0);
        ((g + 1.0) * 0.5) * ((grid_depth - 1) as f64)
    }
}

#[inline]
fn axis_bracket(coord: f64, len: usize) -> (usize, usize, f64) {
    if len <= 1 {
        return (0, 0, 0.0);
    }
    let max_idx = (len - 1) as f64;
    let clamped = coord.clamp(0.0, max_idx);
    let i0 = (clamped.floor() as usize).min(len - 1);
    let i1 = (i0 + 1).min(len - 1);
    let frac = clamped - (i0 as f64);
    (i0, i1, frac)
}

#[inline]
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

/// Trilinearly sample the 5-channel coefficient tuple `(A, B, C, G, W_pre_sigmoid)`
/// from a `(D, H_g, W_g, 5)` grid at continuous grid coordinates `(gx, gy, gd)`.
///
/// Coordinates outside `[0, N - 1]` are clamped to the grid border.
#[inline]
pub fn trilinear_sample(
    grid: &[f32],
    grid_width: usize,
    grid_height: usize,
    grid_depth: usize,
    gx: f64,
    gy: f64,
    gd: f64,
) -> [f64; GRID_CHANNELS] {
    let (x0, x1, fx) = axis_bracket(gx, grid_width);
    let (y0, y1, fy) = axis_bracket(gy, grid_height);
    let (d0, d1, fd) = axis_bracket(gd, grid_depth);

    let row_stride = grid_width * GRID_CHANNELS;
    let slice_stride = grid_height * row_stride;

    let idx000 = d0 * slice_stride + y0 * row_stride + x0 * GRID_CHANNELS;
    let idx001 = d0 * slice_stride + y0 * row_stride + x1 * GRID_CHANNELS;
    let idx010 = d0 * slice_stride + y1 * row_stride + x0 * GRID_CHANNELS;
    let idx011 = d0 * slice_stride + y1 * row_stride + x1 * GRID_CHANNELS;
    let idx100 = d1 * slice_stride + y0 * row_stride + x0 * GRID_CHANNELS;
    let idx101 = d1 * slice_stride + y0 * row_stride + x1 * GRID_CHANNELS;
    let idx110 = d1 * slice_stride + y1 * row_stride + x0 * GRID_CHANNELS;
    let idx111 = d1 * slice_stride + y1 * row_stride + x1 * GRID_CHANNELS;

    let mut out = [0.0_f64; GRID_CHANNELS];
    for (k, slot) in out.iter_mut().enumerate() {
        let c00 = lerp(grid[idx000 + k] as f64, grid[idx001 + k] as f64, fx);
        let c01 = lerp(grid[idx010 + k] as f64, grid[idx011 + k] as f64, fx);
        let c10 = lerp(grid[idx100 + k] as f64, grid[idx101 + k] as f64, fx);
        let c11 = lerp(grid[idx110 + k] as f64, grid[idx111 + k] as f64, fx);
        let c0 = lerp(c00, c01, fy);
        let c1 = lerp(c10, c11, fy);
        *slot = lerp(c0, c1, fd);
    }
    out
}

/// Render the local tone-mapped linear RGB image `I_LTM` from:
/// - `gain_rgb`: gain-adjusted linear RGB (`H * W * 3`, HWC)
/// - `gtm_rgb`: globally tone-mapped linear RGB (`H * W * 3`, HWC)
/// - `guide`: guidance map (`H * W`, HW, normalized to `[-1, 1]`)
/// - `grid`: coefficient volume (`D * H_g * W_g * 5`, tuple order `A, B, C, G, W_pre_sigmoid`)
///
/// Implements Equations (5), (6), and (7) from Section 2.3 and trilinear guide
/// slicing from Appendix C.5.
pub fn render_ltm(
    dims: RenderDimensions,
    gain_rgb: &[f32],
    gtm_rgb: &[f32],
    guide: &[f32],
    grid: &[f32],
) -> Result<Vec<f32>, At<RenderError>> {
    dims.validate().at()?;
    let rgb_len = dims.rgb_len().at()?;
    let guide_len = dims.guide_len().at()?;
    let grid_len = dims.grid_len().at()?;

    if gain_rgb.len() != rgb_len {
        return Err(at!(RenderError::LengthMismatch {
            tensor: "gain_rgb",
            expected: rgb_len,
            actual: gain_rgb.len(),
        }));
    }
    if gtm_rgb.len() != rgb_len {
        return Err(at!(RenderError::LengthMismatch {
            tensor: "gtm_rgb",
            expected: rgb_len,
            actual: gtm_rgb.len(),
        }));
    }
    if guide.len() != guide_len {
        return Err(at!(RenderError::LengthMismatch {
            tensor: "guide",
            expected: guide_len,
            actual: guide.len(),
        }));
    }
    if grid.len() != grid_len {
        return Err(at!(RenderError::LengthMismatch {
            tensor: "grid",
            expected: grid_len,
            actual: grid.len(),
        }));
    }

    // Precompute x grid coordinates once per column.
    let gx_table: Vec<f64> = (0..dims.width)
        .map(|x| spatial_grid_coord(x, dims.width, dims.grid_width))
        .collect();

    let mut out = try_alloc_zeroed_f32(rgb_len)
        .map_err(|requested_bytes| at!(RenderError::OutOfMemory { requested_bytes }))?;

    for y in 0..dims.height {
        let gy = spatial_grid_coord(y, dims.height, dims.grid_height);
        let row_guide_offset = y * dims.width;

        for (x, &gx) in gx_table.iter().enumerate() {
            let pixel_idx = row_guide_offset + x;
            let gd = depth_grid_coord(guide[pixel_idx] as f64, dims.grid_depth);

            let [a, b, c, g_ltm, w_pre_sigmoid] = trilinear_sample(
                grid,
                dims.grid_width,
                dims.grid_height,
                dims.grid_depth,
                gx,
                gy,
                gd,
            );
            let w = sigmoid(w_pre_sigmoid);
            let one_minus_w = 1.0 - w;

            let rgb_base = pixel_idx * RGB_CHANNELS;
            for ch in 0..RGB_CHANNELS {
                let x_ltm = (gain_rgb[rgb_base + ch] as f64) * g_ltm;
                let local_tm = tone_curve(x_ltm, a, b, c);
                let gtm_val = gtm_rgb[rgb_base + ch] as f64;
                out[rgb_base + ch] = (one_minus_w * gtm_val + w * local_tm) as f32;
            }
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: f64, expected: f64, tol: f64) {
        assert!(
            (actual - expected).abs() <= tol,
            "actual={actual}, expected={expected}, diff={}, tol={tol}",
            (actual - expected).abs()
        );
    }

    #[test]
    fn tone_curve_identity_and_hand_derived_values() {
        // When a=1, b=1, c=1: x / (x + (1 - x)) == x identically on [0, 1].
        for i in 0..=20 {
            let x = i as f64 / 20.0;
            assert_close(tone_curve(x, 1.0, 1.0, 1.0), x, 1e-12);
        }

        // Hand-derived: x = 0.5, a = 2, b = 1, c = 2
        // x^2 = 0.25, (2 * 0.5)^1 = 1.0 => 0.25 / 1.25 = 0.2
        assert_close(tone_curve(0.5, 2.0, 1.0, 2.0), 0.2, 1e-12);

        // Hand-derived: x = 0.25, a = 0.5, b = 2.0, c = 4/3
        // x^0.5 = 0.5, (4/3 * 0.75)^2 = 1.0^2 = 1.0 => 0.5 / 1.5 = 1/3
        assert_close(tone_curve(0.25, 0.5, 2.0, 4.0 / 3.0), 1.0 / 3.0, 1e-12);
    }

    #[test]
    fn tone_curve_extremes_dark_highlights_and_overflow_safety() {
        // Exact endpoints
        assert_eq!(tone_curve(0.0, 0.5, 1.5, 1.2), 0.0);
        assert_eq!(tone_curve(1.0, 1.5, 0.5, 1.2), 1.0);

        // Highlights (> 1) and negative inputs (< 0) clamp cleanly without NaN
        assert_eq!(tone_curve(2.5, 1.3, 0.7, 1.1), 1.0);
        assert_eq!(tone_curve(-0.25, 0.7, 1.3, 1.1), 0.0);

        // Very dark positive inputs remain finite and strictly positive when representable
        let dark = tone_curve(1e-12, 1.5, 1.2, 0.8);
        assert!(dark.is_finite() && dark > 0.0);
        let expected_dark = 1e-18 / (1e-18 + 0.8_f64.powf(1.2));
        assert_close(dark, expected_dark, 1e-24);

        // Underflow fallback when both terms underflow in f64 (0.5^2000 == 0.0 in f64)
        let underflow_sym = tone_curve(0.5, 2000.0, 2000.0, 1.0);
        assert_close(underflow_sym, 0.5, 1e-12);

        // Zero c edge case
        assert_eq!(tone_curve(0.3, 1.2, 1.5, 0.0), 1.0);
        assert_eq!(tone_curve(0.0, 1.2, 1.5, 0.0), 0.0);

        // Monotonicity on [0, 1] for positive (a, b, c)
        let mut prev = 0.0;
        for i in 0..=100 {
            let x = i as f64 / 100.0;
            let y = tone_curve(x, 1.35, 0.85, 1.7);
            assert!(y.is_finite());
            assert!(y >= prev - 1e-15, "non-monotone at x={x}: {y} < {prev}");
            prev = y;
        }
    }

    #[test]
    fn sigmoid_stability_and_values() {
        assert_close(sigmoid(0.0), 0.5, 1e-15);
        assert_close(sigmoid(2.0) + sigmoid(-2.0), 1.0, 1e-15);
        assert_eq!(sigmoid(1000.0), 1.0);
        assert_eq!(sigmoid(-1000.0), 0.0);
        assert!(sigmoid(1e6).is_finite());
        assert!(sigmoid(-1e6).is_finite());
    }

    #[test]
    fn trilinear_axis_separation_on_rectangular_grid() {
        // Rectangular grid with distinct dimensions: D=3, H_g=5, W_g=7.
        // Encode exact coordinates in channels:
        //   ch 0 = gx, ch 1 = gy, ch 2 = gd, ch 3 = gx + 10*gy + 100*gd, ch 4 = 1.0
        // Linear functions must be reproduced EXACTLY by trilinear interpolation!
        let (gw, gh, gd) = (7, 5, 3);
        let mut grid = vec![0.0_f32; gd * gh * gw * GRID_CHANNELS];
        for d in 0..gd {
            for y in 0..gh {
                for x in 0..gw {
                    let base = ((d * gh + y) * gw + x) * GRID_CHANNELS;
                    grid[base] = x as f32;
                    grid[base + 1] = y as f32;
                    grid[base + 2] = d as f32;
                    grid[base + 3] = (x + 10 * y + 100 * d) as f32;
                    grid[base + 4] = 1.0;
                }
            }
        }

        // Non-tile-aligned image dimensions: 13 x 11
        let (w, h) = (13, 11);
        let guides = [-1.0_f64, -0.5, 0.0, 0.25, 1.0];
        for y in 0..h {
            let gy = spatial_grid_coord(y, h, gh);
            for x in 0..w {
                let gx = spatial_grid_coord(x, w, gw);
                let g = guides[(y * w + x) % guides.len()];
                let gz = depth_grid_coord(g, gd);
                let sampled = trilinear_sample(&grid, gw, gh, gd, gx, gy, gz);
                assert_close(sampled[0], gx, 1e-6);
                assert_close(sampled[1], gy, 1e-6);
                assert_close(sampled[2], gz, 1e-6);
                assert_close(sampled[3], gx + 10.0 * gy + 100.0 * gz, 1e-5);
                assert_close(sampled[4], 1.0, 1e-6);
            }
        }
    }

    #[test]
    fn trilinear_guide_clamping_and_singleton_axes() {
        // D=2, H_g=1, W_g=1 grid: slice 0 has value 10, slice 1 has value 20.
        let grid = vec![
            10.0, 10.0, 10.0, 10.0, 10.0, // d = 0
            20.0, 20.0, 20.0, 20.0, 20.0, // d = 1
        ];
        // g = -1 => 10, g = 0 => 15, g = +1 => 20
        assert_close(
            trilinear_sample(&grid, 1, 1, 2, 0.0, 0.0, depth_grid_coord(-1.0, 2))[0],
            10.0,
            1e-12,
        );
        assert_close(
            trilinear_sample(&grid, 1, 1, 2, 0.0, 0.0, depth_grid_coord(0.0, 2))[0],
            15.0,
            1e-12,
        );
        assert_close(
            trilinear_sample(&grid, 1, 1, 2, 0.0, 0.0, depth_grid_coord(1.0, 2))[0],
            20.0,
            1e-12,
        );
        // Out-of-range guides clamp to border slices instead of attenuating to 0.
        assert_close(
            trilinear_sample(&grid, 1, 1, 2, 0.0, 0.0, depth_grid_coord(-2.5, 2))[0],
            10.0,
            1e-12,
        );
        assert_close(
            trilinear_sample(&grid, 1, 1, 2, 0.0, 0.0, depth_grid_coord(3.0, 2))[0],
            20.0,
            1e-12,
        );

        // 1-pixel spatial dimension maps to grid center (not out of bounds).
        assert_close(spatial_grid_coord(0, 1, 5), 2.0, 1e-12);
        assert_close(spatial_grid_coord(0, 1, 1), 0.0, 1e-12);
    }

    #[test]
    fn render_ltm_blend_limits_and_edge_aware_slicing() {
        // 4x2 image over a 1x1x2 grid:
        // Depth slice 0 (guide = -1): G = 0.5, A=1, B=1, C=1, W' = +50 (W -> 1, pure local)
        // Depth slice 1 (guide = +1): G = 2.0, A=1, B=1, C=1, W' = -50 (W -> 0, pure GTM)
        let dims = RenderDimensions {
            width: 4,
            height: 2,
            grid_width: 1,
            grid_height: 1,
            grid_depth: 2,
        };
        let grid = vec![
            1.0, 1.0, 1.0, 0.5, 50.0, // d = 0
            1.0, 1.0, 1.0, 2.0, -50.0, // d = 1
        ];
        // Left half of image has guide = -1 (dark side of edge), right half has guide = +1.
        let guide = vec![
            -1.0, -1.0, 1.0, 1.0, // row 0
            -1.0, -1.0, 1.0, 1.0, // row 1
        ];
        let gain_rgb = vec![0.4_f32; 4 * 2 * 3];
        let gtm_rgb = vec![0.75_f32; 4 * 2 * 3];

        let out = render_ltm(dims, &gain_rgb, &gtm_rgb, &guide, &grid).unwrap();
        for y in 0..2 {
            for x in 0..4 {
                let expected = if x < 2 { 0.2 } else { 0.75 };
                for c in 0..3 {
                    let actual = out[(y * 4 + x) * 3 + c] as f64;
                    assert_close(actual, expected, 1e-6);
                }
            }
        }
    }

    #[test]
    fn render_ltm_hand_derived_50_50_blend_and_highlights_darks() {
        // Single 3x1 image with [very dark, midtone, bright highlight] pixels over a 1x1x1 grid.
        // Grid: A=2.0, B=1.0, C=2.0, G=1.25, W'=0.0 (W=0.5).
        let dims = RenderDimensions {
            width: 3,
            height: 1,
            grid_width: 1,
            grid_height: 1,
            grid_depth: 1,
        };
        let gain_rgb = vec![
            0.0, 1e-7, -0.05, // pixel 0: zero, very dark, negative
            0.4, 0.4, 0.4, // pixel 1: X_LTM = 0.4 * 1.25 = 0.5 => f_TM = 0.2
            0.9, 1.5, 5.0, // pixel 2: X_LTM > 1.0 => clamped to 1.0 => f_TM = 1.0
        ];
        let gtm_rgb = vec![
            0.0, 0.01, 0.0, // pixel 0
            0.6, 0.8, 1.0, // pixel 1
            0.8, 0.9, 1.0, // pixel 2
        ];
        let guide = vec![0.0, 0.0, 0.0];
        let grid = vec![2.0, 1.0, 2.0, 1.25, 0.0];

        let out = render_ltm(dims, &gain_rgb, &gtm_rgb, &guide, &grid).unwrap();
        assert!(out.iter().all(|v| v.is_finite()));

        // Pixel 0: x=0 -> f_TM=0; x=1.25e-7 -> f_TM ≈ 0; x=-0.0625 -> clamped 0 -> f_TM=0.
        assert_close(out[0] as f64, 0.0, 1e-7);
        assert_close(out[1] as f64, 0.005, 1e-6);
        assert_close(out[2] as f64, 0.0, 1e-7);

        // Pixel 1: 0.5 * gtm + 0.5 * 0.2
        assert_close(out[3] as f64, 0.5 * 0.6 + 0.5 * 0.2, 1e-6);
        assert_close(out[4] as f64, 0.5 * 0.8 + 0.5 * 0.2, 1e-6);
        assert_close(out[5] as f64, 0.5 * 1.0 + 0.5 * 0.2, 1e-6);

        // Pixel 2: highlights clamp to 1.0 -> 0.5 * gtm + 0.5 * 1.0
        assert_close(out[6] as f64, 0.5 * 0.8 + 0.5, 1e-6);
        assert_close(out[7] as f64, 0.5 * 0.9 + 0.5, 1e-6);
        assert_close(out[8] as f64, 0.5 * 1.0 + 0.5, 1e-6);
    }

    #[test]
    fn render_ltm_rejects_bad_dimensions_and_lengths() {
        assert!(matches!(
            RenderDimensions::new(0, 2, 2, 2, 2).map_err(|e| e.decompose().0),
            Err(RenderError::ZeroDimension(_))
        ));

        let dims = RenderDimensions::new(2, 2, 2, 2, 2).unwrap();
        let err = render_ltm(dims, &[0.0; 11], &[0.0; 12], &[0.0; 4], &[1.0; 40]).unwrap_err();
        assert_eq!(
            err.error(),
            &RenderError::LengthMismatch {
                tensor: "gain_rgb",
                expected: 12,
                actual: 11,
            }
        );
    }
}
