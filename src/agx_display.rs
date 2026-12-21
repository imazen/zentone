use core::fmt;
use whereat::At;

use crate::{AgxLook, DiffuseWhite, Nits, simd};

/// Display-targeted AgX with extra highlight headroom.
///
/// Input is scene-linear BT.709 RGB with diffuse white at `1.0`.
/// Output is display-linear BT.709 RGB with `1.0` representing the
/// configured diffuse white. With a 203-nit white and 1,000-nit display peak,
/// the output ceiling is about 4.93. Convert primaries, gamut-map and encode
/// the transfer function in the output pipeline.
///
/// This preserves the selected AgX look at and below scene diffuse white.
/// Above white, a smooth shoulder adds headroom based on the brightest scene
/// channel before AgX clips it. Highlights with identical SDR values can
/// therefore still have different HDR values. The HDR shoulder spans from
/// scene diffuse white to the SDR AgX exposure ceiling plus the display's
/// headroom in stops. A common RGB gain preserves the
/// chromaticity of the rendered AgX color.
///
/// ```
/// use zentone::{AgxDisplay, AgxLook, DiffuseWhite, Nits};
///
/// let transform = AgxDisplay::new(
///     AgxLook::Default,
///     DiffuseWhite::BT2408,
///     Nits::new_positive_or_panic(1000.0),
/// ).unwrap();
/// let [r, _, _] = transform.map_rgb([32.0; 3]);
/// assert!(r > 1.0);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct AgxDisplay {
    look: AgxLook,
    diffuse_white: DiffuseWhite,
    display_peak: Nits,
    headroom: f32,
    inv_highlight_ev: f32,
    exposure_ev: f32,
    exposure_scale: f32,
}

/// Invalid display configuration for [AgxDisplay].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AgxDisplayError {
    /// Display peak is below diffuse white.
    PeakBelowDiffuseWhite,
    /// Peak divided by diffuse white cannot be represented as a finite f32.
    UnrepresentableHeadroom,
    /// Pre-exposure EV is non-finite or produces a non-finite / non-positive scale.
    InvalidExposureEv,
}

impl fmt::Display for AgxDisplayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::PeakBelowDiffuseWhite => "display peak is below diffuse white",
            Self::UnrepresentableHeadroom => "display headroom exceeds the finite f32 range",
            Self::InvalidExposureEv => {
                "exposure EV must be finite and map to a positive finite f32 scale"
            }
        })
    }
}

impl core::error::Error for AgxDisplayError {}

impl AgxDisplay {
    /// Prepare a transform for the specified look and display luminance.
    ///
    /// Equal peak and diffuse white reproduce the corresponding SDR AgX look.
    ///
    /// # Errors
    ///
    /// Returns an error if peak is below diffuse white or their ratio is
    /// beyond the finite range of f32.
    pub fn new(
        look: AgxLook,
        diffuse_white: DiffuseWhite,
        display_peak: Nits,
    ) -> Result<Self, At<AgxDisplayError>> {
        if display_peak.nits() < diffuse_white.nits() {
            return Err(whereat::at!(AgxDisplayError::PeakBelowDiffuseWhite));
        }
        let headroom = display_peak.nits() / diffuse_white.nits();
        if !headroom.is_finite() {
            return Err(whereat::at!(AgxDisplayError::UnrepresentableHeadroom));
        }
        Ok(Self {
            look,
            diffuse_white,
            display_peak,
            headroom,
            inv_highlight_ev: 1.0 / (simd::AGX_MAX_EV + crate::math::log2f(headroom)),
            exposure_ev: 0.0,
            exposure_scale: 1.0,
        })
    }

    /// Apply a scene-linear pre-exposure shift in EV stops (`2^exposure_ev`)
    /// before both the highlight shoulder guide and the AgX curve.
    ///
    /// Default is `0.0` EV (unity scale). When combined with
    /// [`AgxLook::Custom`](crate::AgxLook) carrying its own `exposure_ev`,
    /// both shifts compose additively in EV.
    ///
    /// # Errors
    ///
    /// Returns [`AgxDisplayError::InvalidExposureEv`] if `exposure_ev` is
    /// non-finite or `2^exposure_ev` is not a positive finite `f32`.
    pub fn with_exposure_ev(mut self, exposure_ev: f32) -> Result<Self, At<AgxDisplayError>> {
        if !exposure_ev.is_finite() {
            return Err(whereat::at!(AgxDisplayError::InvalidExposureEv));
        }
        let scale = crate::math::exp2f(exposure_ev);
        if !scale.is_finite() || scale <= 0.0 {
            return Err(whereat::at!(AgxDisplayError::InvalidExposureEv));
        }
        self.exposure_ev = if exposure_ev == 0.0 { 0.0 } else { exposure_ev };
        self.exposure_scale = if self.exposure_ev == 0.0 { 1.0 } else { scale };
        Ok(self)
    }

    /// Configured AgX look.
    #[must_use]
    pub const fn look(&self) -> AgxLook {
        self.look
    }

    /// Configured scene-linear pre-exposure in EV stops (default `0.0`).
    #[must_use]
    pub const fn exposure_ev(&self) -> f32 {
        self.exposure_ev
    }

    /// Diffuse white represented by output value `1.0`.
    #[must_use]
    pub const fn diffuse_white(&self) -> DiffuseWhite {
        self.diffuse_white
    }

    /// Target display peak in cd/m².
    #[must_use]
    pub const fn display_peak(&self) -> Nits {
        self.display_peak
    }

    /// Map one scene-linear BT.709 RGB pixel to display-linear RGB.
    #[must_use]
    pub fn map_rgb(&self, rgb: [f32; 3]) -> [f32; 3] {
        let mut pixel = [rgb];
        self.map_strip(&mut pixel);
        pixel[0]
    }

    /// Sample the display response curve across `steps` evenly spaced exposure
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
        sample_curve_lut_with(|strip| self.map_strip(strip), min_ev, max_ev, steps)
    }

    /// Map an interleaved RGB strip in place with bounded stack scratch.
    pub fn map_strip(&self, strip: &mut [[f32; 3]]) {
        if self.headroom == 1.0 {
            if self.exposure_ev != 0.0 {
                let scale = self.exposure_scale;
                for px in strip.iter_mut() {
                    px[0] *= scale;
                    px[1] *= scale;
                    px[2] *= scale;
                }
            }
            simd::agx_strip(strip, self.look);
            return;
        }

        let look_exposure_scale = look_exposure_scale(self.look);
        let mut weights = [0.0; 128];
        for pixels in strip.chunks_mut(weights.len()) {
            if self.exposure_ev != 0.0 {
                let scale = self.exposure_scale;
                for px in pixels.iter_mut() {
                    px[0] *= scale;
                    px[1] *= scale;
                    px[2] *= scale;
                }
            }
            let weights = &mut weights[..pixels.len()];
            for (weight, &[r, g, b]) in weights.iter_mut().zip(pixels.iter()) {
                // Preserve the peak guide before the AgX EV clamp.
                let scene_max = if look_exposure_scale != 1.0 {
                    1.0_f32
                        .max(r * look_exposure_scale)
                        .max(g * look_exposure_scale)
                        .max(b * look_exposure_scale)
                } else {
                    1.0_f32.max(r).max(g).max(b)
                };
                let t = (crate::math::log2f(scene_max) * self.inv_highlight_ev).min(1.0);
                // Smoothstep joins the unchanged shadows and the peak with zero slope.
                *weight = (t * t * (3.0 - 2.0 * t)).min(1.0);
            }
            simd::agx_strip(pixels, self.look);
            for (pixel, &weight) in pixels.iter_mut().zip(weights.iter()) {
                let rendered_peak = pixel[0].max(pixel[1]).max(pixel[2]);
                if weight > 0.0 && rendered_peak > 0.0 {
                    let target = (rendered_peak + (self.headroom - rendered_peak) * weight)
                        .min(self.headroom);
                    // Divide before multiplying so even an extreme headroom ratio
                    // cannot overflow an intermediate scale factor.
                    for channel in pixel {
                        *channel = (*channel / rendered_peak) * target;
                    }
                }
            }
        }
    }
}

#[inline]
fn look_exposure_scale(look: AgxLook) -> f32 {
    #[cfg(feature = "custom-agx")]
    if let AgxLook::Custom(custom) = look
        && custom.exposure_ev != 0.0
    {
        return crate::math::exp2f(custom.exposure_ev);
    }
    let _ = look;
    1.0
}

pub(crate) fn sample_curve_lut_with(
    mut eval_strip: impl FnMut(&mut [[f32; 3]]),
    min_ev: f32,
    max_ev: f32,
    steps: usize,
) -> alloc::vec::Vec<[f32; 13]> {
    if steps == 0 || !min_ev.is_finite() || !max_ev.is_finite() {
        return alloc::vec::Vec::new();
    }
    const BASES: [[f32; 3]; 4] = [
        [1.0, 1.0, 1.0],
        [1.0, 0.04, 0.04],
        [0.04, 1.0, 0.04],
        [0.04, 0.04, 1.0],
    ];
    let mut out = alloc::vec::Vec::with_capacity(steps);
    let mut samples = [[0.0_f32; 3]; 4];
    let span = max_ev - min_ev;
    let denom = if steps > 1 { (steps - 1) as f32 } else { 1.0 };
    for step in 0..steps {
        let ev = if steps == 1 {
            min_ev
        } else {
            min_ev + span * (step as f32 / denom)
        };
        let gain = crate::math::exp2f(ev);
        for (slot, base) in samples.iter_mut().zip(BASES.iter()) {
            *slot = [base[0] * gain, base[1] * gain, base[2] * gain];
        }
        eval_strip(&mut samples);
        out.push([
            ev,
            samples[0][0],
            samples[0][1],
            samples[0][2],
            samples[1][0],
            samples[1][1],
            samples[1][2],
            samples[2][0],
            samples[2][1],
            samples[2][2],
            samples[3][0],
            samples[3][1],
            samples[3][2],
        ]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ToneMap, ToneMapCurve};

    fn peak(nits: f32) -> Nits {
        Nits::new_positive_or_panic(nits)
    }

    #[test]
    fn targets_are_validated() {
        assert!(AgxDisplay::new(AgxLook::Default, DiffuseWhite::BT2408, peak(200.0)).is_err());
        assert!(
            AgxDisplay::new(
                AgxLook::Default,
                DiffuseWhite::new_or_panic(f32::MIN_POSITIVE),
                peak(f32::MAX),
            )
            .is_err()
        );
    }

    #[test]
    fn sdr_and_diffuse_white_anchors_are_bit_exact() {
        let white = DiffuseWhite::new_or_panic(100.0);
        for look in [AgxLook::Default, AgxLook::Punchy, AgxLook::Golden] {
            let sdr = ToneMapCurve::Agx(look);
            let same = AgxDisplay::new(look, white, peak(100.0)).unwrap();
            let hdr = AgxDisplay::new(look, white, peak(1000.0)).unwrap();
            assert_eq!(hdr.diffuse_white(), white);
            assert_eq!(hdr.display_peak(), peak(1000.0));
            assert_eq!(
                same.map_rgb([8.0, 2.0, 1.0]).map(f32::to_bits),
                sdr.map_rgb([8.0, 2.0, 1.0]).map(f32::to_bits)
            );
            for rgb in [[0.0; 3], [0.18; 3], [1.0; 3], [0.8, 0.2, 0.6]] {
                assert_eq!(
                    hdr.map_rgb(rgb).map(f32::to_bits),
                    sdr.map_rgb(rgb).map(f32::to_bits)
                );
            }
        }
    }

    #[test]
    fn neutral_hdr_shoulders_preserve_separation_and_stay_below_peak() {
        for nits in [400.0, 1000.0, 4000.0] {
            let tm = AgxDisplay::new(AgxLook::Default, DiffuseWhite::BT2408, peak(nits)).unwrap();
            let ceiling = nits / 203.0;
            let mut previous = 0.0;
            for i in 0..2048 {
                let value = crate::math::exp2f(i as f32 / 128.0 - 4.0);
                let [r, g, b] = tm.map_rgb([value; 3]);
                assert!((0.0..=ceiling).contains(&r));
                assert!((r - g).abs().max((r - b).abs()) < 2e-6 * ceiling);
                assert!(
                    r >= previous - 2e-6 * ceiling,
                    "input {value}, {r} < {previous}"
                );
                previous = r;
            }
            assert!(
                previous >= ceiling * (1.0 - 2e-6),
                "peak {nits}: {previous} vs {ceiling}"
            );
        }
        let tm = AgxDisplay::new(AgxLook::Default, DiffuseWhite::BT2408, peak(1000.0)).unwrap();
        let sdr = ToneMapCurve::Agx(AgxLook::Default);
        assert_eq!(sdr.map_rgb([32.0; 3]), sdr.map_rgb([64.0; 3]));
        assert!(tm.map_rgb([64.0; 3])[0] > tm.map_rgb([32.0; 3])[0]);
    }

    #[test]
    fn highlight_gain_preserves_rendered_chromaticity() {
        let scene = [12.0, 4.0, 2.0];
        for look in [AgxLook::Default, AgxLook::Punchy, AgxLook::Golden] {
            let hdr = AgxDisplay::new(look, DiffuseWhite::BT2408, peak(1000.0)).unwrap();
            let rgb = hdr.map_rgb(scene);
            let sdr = ToneMapCurve::Agx(look).map_rgb(scene);
            assert!(rgb[0] > sdr[0]);
            for c in 1..3 {
                assert!((rgb[c] / rgb[0] - sdr[c] / sdr[0]).abs() < 2e-7);
            }
        }
    }

    #[test]
    fn strip_matches_pixels_across_scratch_boundaries() {
        let mut source = [[0.0; 3]; 271];
        for (i, pixel) in source.iter_mut().enumerate() {
            *pixel = [i as f32 * 0.25, i as f32 * 0.1, 0.8];
        }
        source[127] = [f32::INFINITY, f32::NAN, -1.0];
        for look in [AgxLook::Default, AgxLook::Punchy, AgxLook::Golden] {
            let tm = AgxDisplay::new(look, DiffuseWhite::BT2408, peak(1000.0)).unwrap();
            let expected = source.map(|pixel| tm.map_rgb(pixel).map(f32::to_bits));
            let mut strip = source;
            tm.map_strip(&mut strip);
            assert_eq!(strip.map(|pixel| pixel.map(f32::to_bits)), expected);
        }
    }

    #[test]
    fn display_pre_exposure_ev_matches_input_scaling_and_validates() {
        let base = AgxDisplay::new(AgxLook::Default, DiffuseWhite::BT2408, peak(1000.0)).unwrap();
        assert_eq!(base.exposure_ev(), 0.0);
        assert_eq!(base.look(), AgxLook::Default);

        for ev in [-1.5_f32, 0.0, 1.0, 2.0] {
            let exposed = base.with_exposure_ev(ev).unwrap();
            assert_eq!(exposed.exposure_ev(), ev);
            let scale = crate::math::exp2f(ev);
            for input in [[0.18, 0.18, 0.18], [0.5, 0.8, 0.3], [4.0, 1.5, 0.4]] {
                let actual = exposed.map_rgb(input);
                let expected = base.map_rgb([input[0] * scale, input[1] * scale, input[2] * scale]);
                assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
            }
        }

        // Also check SDR fast path (headroom == 1.0) with non-zero exposure EV.
        let sdr_base = AgxDisplay::new(AgxLook::Punchy, DiffuseWhite::BT2408, peak(203.0)).unwrap();
        let sdr_p1 = sdr_base.with_exposure_ev(1.0).unwrap();
        assert_eq!(
            sdr_p1.map_rgb([0.25, 0.5, 0.1]).map(f32::to_bits),
            sdr_base.map_rgb([0.5, 1.0, 0.2]).map(f32::to_bits)
        );

        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 200.0, -200.0] {
            assert_eq!(
                base.with_exposure_ev(bad).unwrap_err().error(),
                &AgxDisplayError::InvalidExposureEv
            );
        }
    }

    #[cfg(feature = "custom-agx")]
    #[test]
    fn display_shoulder_respects_custom_look_exposure_ev() {
        let custom_p1 = crate::AgxCustomLook::default()
            .with_exposure_ev(1.0)
            .unwrap();
        let via_look = AgxDisplay::new(
            AgxLook::Custom(custom_p1),
            DiffuseWhite::BT2408,
            peak(1000.0),
        )
        .unwrap();
        let via_display = AgxDisplay::new(AgxLook::Default, DiffuseWhite::BT2408, peak(1000.0))
            .unwrap()
            .with_exposure_ev(1.0)
            .unwrap();
        for rgb in [[0.18, 0.18, 0.18], [1.0, 1.0, 1.0], [8.0, 2.0, 0.5]] {
            let a = via_look.map_rgb(rgb);
            let b = via_display.map_rgb(rgb);
            for c in 0..3 {
                assert!((a[c] - b[c]).abs() < 1e-5, "{rgb:?}[{c}]: {a:?} vs {b:?}");
            }
        }
    }

    #[test]
    fn display_sample_curve_lut_covers_hdr_headroom() {
        let hdr = AgxDisplay::new(AgxLook::Default, DiffuseWhite::BT2408, peak(1000.0)).unwrap();
        let ceiling = 1000.0 / 203.0;
        let lut = hdr.sample_curve_lut(-8.0, 8.0, 65);
        assert_eq!(lut.len(), 65);
        assert_eq!(lut[0][0], -8.0);
        assert_eq!(lut[64][0], 8.0);
        assert!(lut[64][1] > 1.0 && lut[64][1] <= ceiling + 1e-5);
        assert!(hdr.sample_curve_lut(-8.0, 8.0, 0).is_empty());
    }
}
