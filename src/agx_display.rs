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
}

/// Invalid display configuration for [AgxDisplay].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AgxDisplayError {
    /// Display peak is below diffuse white.
    PeakBelowDiffuseWhite,
    /// Peak divided by diffuse white cannot be represented as a finite f32.
    UnrepresentableHeadroom,
}

impl fmt::Display for AgxDisplayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::PeakBelowDiffuseWhite => "display peak is below diffuse white",
            Self::UnrepresentableHeadroom => "display headroom exceeds the finite f32 range",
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
        })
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

    /// Map an interleaved RGB strip in place with bounded stack scratch.
    pub fn map_strip(&self, strip: &mut [[f32; 3]]) {
        if self.headroom == 1.0 {
            simd::agx_strip(strip, self.look);
            return;
        }

        let mut weights = [0.0; 128];
        for pixels in strip.chunks_mut(weights.len()) {
            let weights = &mut weights[..pixels.len()];
            for (weight, &[r, g, b]) in weights.iter_mut().zip(pixels.iter()) {
                // Preserve the peak guide before the AgX EV clamp.
                let scene_max = 1.0_f32.max(r).max(g).max(b);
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
}
