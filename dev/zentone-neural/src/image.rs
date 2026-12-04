//! Validated strided RGB image views, resource estimation, and memory-budget guards
//! for production callers.

use core::fmt;

use whereat::prelude::*;

use crate::RGB_CHANNELS;

/// Validation error for strided image buffers.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ImageError {
    /// Width or height is zero.
    ZeroDimension {
        /// Width in pixels.
        width: usize,
        /// Height in pixels.
        height: usize,
    },
    /// Dimension or stride arithmetic overflowed `usize`.
    DimensionOverflow,
    /// `row_stride_f32` is smaller than `width * 3`.
    StrideTooSmall {
        /// Minimum required row stride in `f32` elements (`width * 3`).
        min_stride: usize,
        /// Caller-provided row stride in `f32` elements.
        actual_stride: usize,
    },
    /// Backing slice is shorter than `(height - 1) * row_stride_f32 + width * 3`.
    BufferTooSmall {
        /// Minimum required `f32` elements.
        required: usize,
        /// Actual slice length in `f32` elements.
        actual: usize,
    },
    /// Tightly packed slice length does not equal `height * width * 3`.
    PackedLengthMismatch {
        /// Exact expected `f32` elements (`height * width * 3`).
        expected: usize,
        /// Actual slice length in `f32` elements.
        actual: usize,
    },
}

impl fmt::Display for ImageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDimension { width, height } => {
                write!(f, "image dimensions must be >= 1, got {width}x{height}")
            }
            Self::DimensionOverflow => write!(f, "image dimension or stride overflow"),
            Self::StrideTooSmall {
                min_stride,
                actual_stride,
            } => write!(
                f,
                "row stride {actual_stride} f32s is smaller than row width {min_stride} f32s"
            ),
            Self::BufferTooSmall { required, actual } => write!(
                f,
                "image buffer too small: need at least {required} f32s, got {actual}"
            ),
            Self::PackedLengthMismatch { expected, actual } => write!(
                f,
                "packed image length mismatch: expected {expected} f32s, got {actual}"
            ),
        }
    }
}

impl std::error::Error for ImageError {}

fn validate_strided_layout(
    len: usize,
    width: usize,
    height: usize,
    row_stride_f32: usize,
) -> Result<(), At<ImageError>> {
    if width == 0 || height == 0 {
        return Err(at!(ImageError::ZeroDimension { width, height }));
    }
    let min_stride = width
        .checked_mul(RGB_CHANNELS)
        .ok_or_else(|| at!(ImageError::DimensionOverflow))?;
    if row_stride_f32 < min_stride {
        return Err(at!(ImageError::StrideTooSmall {
            min_stride,
            actual_stride: row_stride_f32,
        }));
    }
    let required = (height - 1)
        .checked_mul(row_stride_f32)
        .and_then(|n| n.checked_add(min_stride))
        .ok_or_else(|| at!(ImageError::DimensionOverflow))?;
    if len < required {
        return Err(at!(ImageError::BufferTooSmall {
            required,
            actual: len,
        }));
    }
    Ok(())
}

/// Validated immutable strided `f32` RGB image view (`HWC`, 3 channels per pixel).
///
/// Unused stride padding beyond `width * 3` on each row is never read.
#[derive(Debug, Clone, Copy)]
pub struct RgbImageRef<'a> {
    data: &'a [f32],
    width: usize,
    height: usize,
    row_stride_f32: usize,
}

impl<'a> RgbImageRef<'a> {
    /// Construct a validated strided RGB image view.
    pub fn new(
        data: &'a [f32],
        width: usize,
        height: usize,
        row_stride_f32: usize,
    ) -> Result<Self, At<ImageError>> {
        validate_strided_layout(data.len(), width, height, row_stride_f32).at()?;
        Ok(Self {
            data,
            width,
            height,
            row_stride_f32,
        })
    }

    /// Construct a tightly packed (`row_stride_f32 == width * 3`) RGB image view.
    pub fn from_packed(
        data: &'a [f32],
        width: usize,
        height: usize,
    ) -> Result<Self, At<ImageError>> {
        if width == 0 || height == 0 {
            return Err(at!(ImageError::ZeroDimension { width, height }));
        }
        let row_stride = width
            .checked_mul(RGB_CHANNELS)
            .ok_or_else(|| at!(ImageError::DimensionOverflow))?;
        let expected = height
            .checked_mul(row_stride)
            .ok_or_else(|| at!(ImageError::DimensionOverflow))?;
        if data.len() != expected {
            return Err(at!(ImageError::PackedLengthMismatch {
                expected,
                actual: data.len(),
            }));
        }
        Self::new(data, width, height, row_stride).at()
    }

    /// Image width in pixels.
    #[inline]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Image height in pixels.
    #[inline]
    pub fn height(&self) -> usize {
        self.height
    }

    /// Row stride in `f32` elements (`>= width * 3`).
    #[inline]
    pub fn row_stride_f32(&self) -> usize {
        self.row_stride_f32
    }

    /// Active slice for row `y` (exact length `width * 3`).
    #[inline]
    pub fn row(&self, y: usize) -> &'a [f32] {
        let start = y * self.row_stride_f32;
        &self.data[start..start + self.width * RGB_CHANNELS]
    }

    /// Underlying backing slice (may include trailing stride padding).
    #[inline]
    pub fn raw_data(&self) -> &'a [f32] {
        self.data
    }
}

/// Validated mutable strided `f32` RGB image view (`HWC`, 3 channels per pixel).
///
/// Unused stride padding beyond `width * 3` on each row is never modified.
#[derive(Debug)]
pub struct RgbImageMut<'a> {
    data: &'a mut [f32],
    width: usize,
    height: usize,
    row_stride_f32: usize,
}

impl<'a> RgbImageMut<'a> {
    /// Construct a validated mutable strided RGB image view.
    pub fn new(
        data: &'a mut [f32],
        width: usize,
        height: usize,
        row_stride_f32: usize,
    ) -> Result<Self, At<ImageError>> {
        validate_strided_layout(data.len(), width, height, row_stride_f32).at()?;
        Ok(Self {
            data,
            width,
            height,
            row_stride_f32,
        })
    }

    /// Construct a tightly packed (`row_stride_f32 == width * 3`) mutable RGB image view.
    pub fn from_packed(
        data: &'a mut [f32],
        width: usize,
        height: usize,
    ) -> Result<Self, At<ImageError>> {
        if width == 0 || height == 0 {
            return Err(at!(ImageError::ZeroDimension { width, height }));
        }
        let row_stride = width
            .checked_mul(RGB_CHANNELS)
            .ok_or_else(|| at!(ImageError::DimensionOverflow))?;
        let expected = height
            .checked_mul(row_stride)
            .ok_or_else(|| at!(ImageError::DimensionOverflow))?;
        if data.len() != expected {
            return Err(at!(ImageError::PackedLengthMismatch {
                expected,
                actual: data.len(),
            }));
        }
        Self::new(data, width, height, row_stride).at()
    }

    /// Image width in pixels.
    #[inline]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Image height in pixels.
    #[inline]
    pub fn height(&self) -> usize {
        self.height
    }

    /// Row stride in `f32` elements (`>= width * 3`).
    #[inline]
    pub fn row_stride_f32(&self) -> usize {
        self.row_stride_f32
    }

    /// Immutable active slice for row `y` (exact length `width * 3`).
    #[inline]
    pub fn row(&self, y: usize) -> &[f32] {
        let start = y * self.row_stride_f32;
        &self.data[start..start + self.width * RGB_CHANNELS]
    }

    /// Mutable active slice for row `y` (exact length `width * 3`).
    #[inline]
    pub fn row_mut(&mut self, y: usize) -> &mut [f32] {
        let start = y * self.row_stride_f32;
        &mut self.data[start..start + self.width * RGB_CHANNELS]
    }

    /// Underlying backing slice (may include trailing stride padding).
    #[inline]
    pub fn raw_data(&self) -> &[f32] {
        self.data
    }

    /// Mutable underlying backing slice (for internal row-chunk parallelism; callers must never touch row padding).
    #[inline]
    pub(crate) fn raw_data_mut(&mut self) -> &mut [f32] {
        self.data
    }
}

/// Estimated memory and compute requirements for an inference call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct ResourceEstimate {
    pub(crate) peak_workspace_bytes: u64,
    pub(crate) output_bytes: u64,
    pub(crate) estimated_macs: u64,
}

impl ResourceEstimate {
    /// Estimated peak transient + workspace RAM in bytes (excluding caller input).
    #[must_use]
    pub const fn peak_workspace_bytes(&self) -> u64 {
        self.peak_workspace_bytes
    }

    /// Output RGB image size in bytes (`width * height * 3 * 4`).
    #[must_use]
    pub const fn output_bytes(&self) -> u64 {
        self.output_bytes
    }

    /// Approximate multiply-accumulate (MAC) operations for the run.
    #[must_use]
    pub const fn estimated_macs(&self) -> u64 {
        self.estimated_macs
    }
}

/// Caller-configurable bounds and execution budget for production calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct ResourceLimits {
    pub(crate) max_workspace_bytes: Option<u64>,
    pub(crate) max_pixels: Option<u64>,
    pub(crate) threads: usize,
}

impl Default for ResourceLimits {
    fn default() -> Self {
        Self {
            max_workspace_bytes: None,
            max_pixels: None,
            threads: 1,
        }
    }
}

impl ResourceLimits {
    /// Construct default single-threaded unbounded limits.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Optional upper bound on estimated peak workspace bytes.
    #[must_use]
    pub const fn max_workspace_bytes(&self) -> Option<u64> {
        self.max_workspace_bytes
    }

    /// Optional upper bound on total input pixel count (`width * height`).
    #[must_use]
    pub const fn max_pixels(&self) -> Option<u64> {
        self.max_pixels
    }

    /// Configured worker thread budget (`1` = single-threaded; `0` = auto).
    #[must_use]
    pub const fn threads(&self) -> usize {
        self.threads
    }

    /// Set a maximum allowed peak workspace budget in bytes.
    #[must_use]
    pub fn with_max_workspace_bytes(mut self, bytes: u64) -> Self {
        self.max_workspace_bytes = Some(bytes);
        self
    }

    /// Set a maximum allowed pixel count (`width * height`).
    #[must_use]
    pub fn with_max_pixels(mut self, pixels: u64) -> Self {
        self.max_pixels = Some(pixels);
        self
    }

    /// Set the worker thread budget (`1` = single-threaded; `0` = auto available parallelism).
    #[must_use]
    pub fn with_threads(mut self, threads: usize) -> Self {
        self.threads = threads;
        self
    }

    /// Resolve effective worker thread count (`>= 1`).
    #[must_use]
    pub fn resolved_threads(&self) -> usize {
        resolve_threads(self.threads)
    }
}

/// Resolve caller thread setting.
///
/// With the `rayon` feature enabled (default), `0` resolves to the active Rayon pool size
/// (`rayon::current_num_threads().max(1)`) and `>= 1` returns the requested task concurrency.
/// Without `rayon`, always resolves to `1` (sequential execution).
#[inline]
pub(crate) fn resolve_threads(threads: usize) -> usize {
    #[cfg(feature = "rayon")]
    {
        if threads == 0 {
            rayon::current_num_threads().max(1)
        } else {
            threads
        }
    }
    #[cfg(not(feature = "rayon"))]
    {
        let _ = threads;
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strided_view_validation_rejects_bad_layouts_and_overflow() {
        assert_eq!(
            RgbImageRef::new(&[], 0, 4, 0).unwrap_err().error(),
            &ImageError::ZeroDimension {
                width: 0,
                height: 4
            }
        );
        assert_eq!(
            RgbImageRef::new(&[0.0; 12], 3, 2, 8).unwrap_err().error(),
            &ImageError::StrideTooSmall {
                min_stride: 9,
                actual_stride: 8
            }
        );
        // Overflow on width * 3 and (height - 1) * stride
        assert_eq!(
            RgbImageRef::new(&[], usize::MAX, 1, usize::MAX)
                .unwrap_err()
                .error(),
            &ImageError::DimensionOverflow
        );
        assert_eq!(
            RgbImageRef::new(&[], 2, usize::MAX, 16)
                .unwrap_err()
                .error(),
            &ImageError::DimensionOverflow
        );
        // Minimum required is (h - 1) * stride + w * 3 = 1 * 16 + 6 = 22
        assert_eq!(
            RgbImageRef::new(&[0.0; 21], 2, 2, 16).unwrap_err().error(),
            &ImageError::BufferTooSmall {
                required: 22,
                actual: 21
            }
        );
        let ok = RgbImageRef::new(&[0.0; 22], 2, 2, 16).unwrap();
        assert_eq!(ok.row(0).len(), 6);
        assert_eq!(ok.row(1).len(), 6);

        assert_eq!(
            RgbImageRef::from_packed(&[0.0; 15], 2, 2)
                .unwrap_err()
                .error(),
            &ImageError::PackedLengthMismatch {
                expected: 12,
                actual: 15
            }
        );
    }
}
