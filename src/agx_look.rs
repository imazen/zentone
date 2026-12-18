use core::fmt;
use whereat::At;

/// Per-channel adjustments in AgX's contrast-encoded RGB space.
///
/// AgX applies slope and offset, floors the result at zero, and raises it to
/// the corresponding power. Saturation scales each channel's distance from
/// BT.709 luma. The AgX outset matrix and display rendering follow the look.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AgxCustomLook {
    pub(crate) slope: [f32; 3],
    pub(crate) offset: [f32; 3],
    pub(crate) power: [f32; 3],
    pub(crate) saturation: [f32; 3],
}

// Construction rules exclude NaN from all fields.
impl Eq for AgxCustomLook {}

impl Default for AgxCustomLook {
    fn default() -> Self {
        Self {
            slope: [1.0; 3],
            offset: [0.0; 3],
            power: [1.0; 3],
            saturation: [1.0; 3],
        }
    }
}

impl AgxCustomLook {
    /// Define slope, offset, power, and saturation in RGB channel order.
    ///
    /// ```
    /// use zentone::{AgxCustomLook, AgxLook, ToneMapCurve};
    /// let look = AgxCustomLook::new([1.0, 0.9, 0.8], [0.0; 3], [1.0; 3], [1.1; 3])?;
    /// let curve = ToneMapCurve::Agx(AgxLook::Custom(look));
    /// # Ok::<(), Box<dyn core::error::Error>>(())
    /// ```
    ///
    /// # Errors
    /// Returns [`AgxLookError::InvalidParameters`] if any value is non-finite,
    /// a slope or saturation is negative, or a power is nonpositive.
    pub fn new(
        slope: [f32; 3],
        offset: [f32; 3],
        power: [f32; 3],
        saturation: [f32; 3],
    ) -> Result<Self, At<AgxLookError>> {
        if !slope
            .into_iter()
            .chain(saturation)
            .all(|v| v.is_finite() && v >= 0.0)
            || !offset.into_iter().all(f32::is_finite)
            || !power.into_iter().all(|v| v.is_finite() && v > 0.0)
        {
            return Err(whereat::at!(AgxLookError::InvalidParameters));
        }
        Ok(Self {
            slope,
            offset,
            power,
            saturation,
        })
    }
}

/// Invalid parameters for an [`AgxCustomLook`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum AgxLookError {
    /// A channel parameter is outside its valid range.
    InvalidParameters,
}

impl fmt::Display for AgxLookError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameters => f.write_str(
                "AgX look parameters must be finite, with nonnegative slope and saturation and positive power",
            ),
        }
    }
}

impl core::error::Error for AgxLookError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AgxLook, ToneMap, ToneMapCurve};

    #[test]
    fn custom_look_shares_the_agx_render_and_applies_sop_then_saturation() {
        let input = [8.0, 0.5, 2.0];
        let identity = ToneMapCurve::Agx(AgxLook::Custom(AgxCustomLook::default()));
        let default = ToneMapCurve::Agx(AgxLook::Default);
        assert_eq!(
            identity.map_rgb(input).map(f32::to_bits),
            default.map_rgb(input).map(f32::to_bits)
        );

        let custom =
            AgxCustomLook::new([0.0; 3], [-0.1, 0.5, 0.5], [1.0, 2.0, 1.0], [0.0; 3]).unwrap();
        let expected = crate::math::powf(0.7152 * 0.25 + 0.0722 * 0.5, 2.2);
        let curve = ToneMapCurve::Agx(AgxLook::Custom(custom));
        for output in curve.map_rgb(input) {
            assert!((output - expected).abs() < 1e-6);
        }
        let error = AgxCustomLook::new([1.0; 3], [0.0; 3], [0.0; 3], [1.0; 3]).unwrap_err();
        assert_eq!(error.error(), &AgxLookError::InvalidParameters);
        assert!(alloc::format!("{}", error.error()).contains("positive power"));
    }
}
