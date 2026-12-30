//! Error types for SMPTE ST 2094-50:2026 / ICC `'HAGC'` parsing, validation,
//! and serialization.

use core::fmt;

/// Errors returned when parsing, validating, constructing, or serializing
/// HAGC metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// Input buffer ended before the declared structure finished.
    UnexpectedEof,
    /// Invalid ICC `'hagc'` tag header signature, reserved bytes, or size field.
    InvalidHeader,
    /// Unsupported SMPTE ST 2094-50 minimum application version.
    UnsupportedVersion(u8),
    /// Non-zero reserved bits where the specification requires zero.
    NonZeroReservedBits,
    /// Alternate image count exceeds the spec maximum of 4.
    TooManyAlternates(usize),
    /// Gain curve has 0 or more than 32 control points.
    InvalidControlPointCount(usize),
    /// Control point at `index` has out-of-range or non-finite `(x, y, m)`
    /// (`x` must be in `[0, 64]`, `y` in `[-6, 6]`, and `m` finite).
    InvalidControlPoint {
        /// Zero-based index of the invalid control point.
        index: usize,
    },
    /// Control point X coordinates are not monotonically non-decreasing, or
    /// duplicate X coordinates disagree on Y (SMPTE ST 2094-50 §6.2.2).
    NonMonotonicControlPoints,
    /// Custom component mixing weights are invalid (non-finite, outside `[0, 1]`,
    /// sum to zero, or quantize to all zeros in wire format).
    InvalidComponentMixing,
    /// Headroom value is non-finite or outside `[0.0, 6.0]`, or alternate headrooms
    /// are not strictly increasing or collide with the baseline headroom.
    InvalidHeadroom,
    /// Reference white luminance is not finite, non-positive, or exceeds `10_000 cd/m²`.
    InvalidReferenceWhite,
    /// Custom chromaticity coordinates are non-finite, outside `[0, 1]`, form a
    /// degenerate primary triangle, or place the white point outside the triangle
    /// (SMPTE ST 2094-50 §6.5.2).
    InvalidChromaticities,
    /// Control point Y gain has a sign that cannot be represented by the
    /// SMPTE ST 2094-50 wire format (`y <= 0` required when `alt_headroom < baseline`,
    /// `y >= 0` required when `alt_headroom > baseline`).
    UnrepresentableGainSign {
        /// Zero-based index of the alternate image.
        alternate: usize,
        /// Zero-based index of the offending control point.
        index: usize,
    },
    /// Wire quantization caused two headroom values (alternates or baseline)
    /// to collide at `1/10_000`-stop resolution.
    QuantizationCollision,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedEof => f.write_str("unexpected end of HAGC metadata"),
            Self::InvalidHeader => f.write_str("invalid ICC 'hagc' header"),
            Self::UnsupportedVersion(v) => {
                write!(f, "unsupported SMPTE ST 2094-50 minimum version {v}")
            }
            Self::NonZeroReservedBits => f.write_str("non-zero reserved bits in HAGC metadata"),
            Self::TooManyAlternates(n) => {
                write!(f, "HAGC alternate image count {n} exceeds maximum 4")
            }
            Self::InvalidControlPointCount(n) => {
                write!(f, "HAGC control point count {n} must be in 1..=32")
            }
            Self::InvalidControlPoint { index } => {
                write!(
                    f,
                    "HAGC control point {index} out of range (require finite x in [0, 64], y in [-6, 6], finite m)"
                )
            }
            Self::NonMonotonicControlPoints => f.write_str(
                "HAGC control point X coordinates must be non-decreasing with matching Y on duplicate X",
            ),
            Self::InvalidComponentMixing => f.write_str(
                "HAGC component mixing weights must be finite in [0, 1] and sum > 0",
            ),
            Self::InvalidHeadroom => {
                f.write_str("HAGC headroom values must be finite in [0, 6] and distinct/sorted")
            }
            Self::InvalidReferenceWhite => {
                f.write_str("HDR reference white luminance must be finite in (0, 10000] cd/m²")
            }
            Self::InvalidChromaticities => f.write_str(
                "HAGC chromaticities must lie in [0, 1] with non-degenerate primaries containing the white point",
            ),
            Self::UnrepresentableGainSign { alternate, index } => write!(
                f,
                "HAGC alternate {alternate} control point {index} gain sign cannot be encoded in wire format"
            ),
            Self::QuantizationCollision => {
                f.write_str("HAGC headrooms collide after 1/10000-stop wire quantization")
            }
        }
    }
}

impl core::error::Error for Error {}
