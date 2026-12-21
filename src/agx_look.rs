use core::fmt;
use whereat::At;

/// Per-channel adjustments in AgX's contrast-encoded RGB space, with optional
/// scene-linear pre-exposure in EV stops.
///
/// Pre-exposure scales scene-linear RGB by `2^exposure_ev` before the AgX
/// inset matrix. After the contrast curve, AgX applies slope and offset,
/// floors the result at zero, and raises it to the corresponding power.
/// Saturation scales each channel's distance from BT.709 luma. The AgX outset
/// matrix and display rendering follow the look.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AgxCustomLook {
    pub(crate) slope: [f32; 3],
    pub(crate) offset: [f32; 3],
    pub(crate) power: [f32; 3],
    pub(crate) saturation: [f32; 3],
    pub(crate) exposure_ev: f32,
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
            exposure_ev: 0.0,
        }
    }
}

impl AgxCustomLook {
    /// Define slope, offset, power, and saturation in RGB channel order, with
    /// default pre-exposure of `0.0` EV.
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
            exposure_ev: 0.0,
        })
    }

    /// Apply a scene-linear pre-exposure shift in EV stops (`2^exposure_ev`)
    /// before the AgX inset matrix.
    ///
    /// Default is `0.0` EV (unity scale).
    ///
    /// # Errors
    /// Returns [`AgxLookError::InvalidParameters`] if `exposure_ev` is
    /// non-finite or `2^exposure_ev` is not a positive finite `f32`.
    pub fn with_exposure_ev(mut self, exposure_ev: f32) -> Result<Self, At<AgxLookError>> {
        if !exposure_ev.is_finite() {
            return Err(whereat::at!(AgxLookError::InvalidParameters));
        }
        let scale = crate::math::exp2f(exposure_ev);
        if !scale.is_finite() || scale <= 0.0 {
            return Err(whereat::at!(AgxLookError::InvalidParameters));
        }
        self.exposure_ev = if exposure_ev == 0.0 { 0.0 } else { exposure_ev };
        Ok(self)
    }

    /// Configured RGB slope values.
    #[inline]
    #[must_use]
    pub const fn slope(&self) -> [f32; 3] {
        self.slope
    }

    /// Configured RGB offset values.
    #[inline]
    #[must_use]
    pub const fn offset(&self) -> [f32; 3] {
        self.offset
    }

    /// Configured RGB power values.
    #[inline]
    #[must_use]
    pub const fn power(&self) -> [f32; 3] {
        self.power
    }

    /// Configured RGB saturation values.
    #[inline]
    #[must_use]
    pub const fn saturation(&self) -> [f32; 3] {
        self.saturation
    }

    /// Configured scene-linear pre-exposure in EV stops (default `0.0`).
    #[inline]
    #[must_use]
    pub const fn exposure_ev(&self) -> f32 {
        self.exposure_ev
    }

    /// Sample the SDR AgX response curve across `steps` evenly spaced exposure
    /// stops from `min_ev` to `max_ev` (inclusive when `steps >= 2`).
    ///
    /// At each stop `ev`, evaluates neutral grey `[1, 1, 1]` and saturated red
    /// `[1, 0.04, 0.04]`, green `[0.04, 1, 0.04]`, and blue `[0.04, 0.04, 1]`
    /// scaled by `2^ev`, returning display-linear RGB outputs packed as
    /// `[ev, n_r, n_g, n_b, r_r, r_g, r_b, g_r, g_g, g_b, b_r, b_g, b_b]`.
    ///
    /// Returns an empty vector if `steps == 0` or either EV bound is non-finite.
    #[must_use]
    pub fn sample_curve_lut(
        &self,
        min_ev: f32,
        max_ev: f32,
        steps: usize,
    ) -> alloc::vec::Vec<[f32; 13]> {
        let look = crate::AgxLook::Custom(*self);
        crate::agx_display::sample_curve_lut_with(
            |strip| crate::simd::agx_strip(strip, look),
            min_ev,
            max_ev,
            steps,
        )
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

    #[test]
    fn custom_look_pre_exposure_ev_matches_input_scaling_and_validates() {
        let base = AgxCustomLook::new(
            [1.05, 0.98, 0.92],
            [0.01, 0.0, -0.01],
            [1.1, 1.0, 0.95],
            [1.2, 1.1, 1.0],
        )
        .unwrap();
        assert_eq!(base.exposure_ev(), 0.0);
        assert_eq!(base.slope(), [1.05, 0.98, 0.92]);
        assert_eq!(base.offset(), [0.01, 0.0, -0.01]);
        assert_eq!(base.power(), [1.1, 1.0, 0.95]);
        assert_eq!(base.saturation(), [1.2, 1.1, 1.0]);

        let zero_neg = base.with_exposure_ev(-0.0).unwrap();
        assert_eq!(zero_neg.exposure_ev().to_bits(), 0.0_f32.to_bits());

        for ev in [-2.0_f32, -0.5, 1.0, 2.5] {
            let exposed = base.with_exposure_ev(ev).unwrap();
            assert_eq!(exposed.exposure_ev(), ev);
            let scale = crate::math::exp2f(ev);
            let input = [0.25, 0.5, 1.25];
            let actual = ToneMapCurve::Agx(AgxLook::Custom(exposed)).map_rgb(input);
            let expected = ToneMapCurve::Agx(AgxLook::Custom(base)).map_rgb([
                input[0] * scale,
                input[1] * scale,
                input[2] * scale,
            ]);
            assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
        }

        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 200.0, -200.0] {
            assert_eq!(
                base.with_exposure_ev(bad).unwrap_err().error(),
                &AgxLookError::InvalidParameters
            );
        }
    }

    #[test]
    fn custom_look_sample_curve_lut_monotonic_and_exposure_shifted() {
        let look = AgxCustomLook::default();
        assert!(look.sample_curve_lut(-10.0, 6.0, 0).is_empty());
        assert!(look.sample_curve_lut(f32::NAN, 6.0, 16).is_empty());
        assert!(look.sample_curve_lut(-10.0, f32::INFINITY, 16).is_empty());

        let single = look.sample_curve_lut(0.0, 6.0, 1);
        assert_eq!(single.len(), 1);
        assert_eq!(single[0][0], 0.0);

        let lut = look.sample_curve_lut(-10.0, 6.0, 129);
        assert_eq!(lut.len(), 129);
        assert_eq!(lut[0][0], -10.0);
        assert_eq!(lut[128][0], 6.0);
        let mut prev = 0.0_f32;
        for row in &lut {
            assert!(
                row[1] >= prev - 1e-6,
                "non-monotonic neutral at EV {}",
                row[0]
            );
            assert!((row[1] - row[2]).abs() < 1e-6 && (row[1] - row[3]).abs() < 1e-6);
            prev = row[1];
        }
        // Extreme red highlight at +6 EV rolls toward white (G, B clearly positive).
        let top = lut[128];
        assert!(
            top[4] > 0.85 && top[5] > 0.3 && top[6] > 0.3,
            "top red: {:?}",
            &top[4..7]
        );

        // +1 EV exposure shifts neutral response one stop earlier (ev -1 matches base ev 0).
        let plus1 = look.with_exposure_ev(1.0).unwrap();
        let lut_p1 = plus1.sample_curve_lut(-10.0, 6.0, 129);
        // step 72 is ev = -10 + 72*0.125 = -1.0; step 80 is ev = 0.0
        assert_eq!(lut_p1[72][1].to_bits(), lut[80][1].to_bits());
    }
}
