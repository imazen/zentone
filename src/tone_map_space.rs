use alloc::{boxed::Box, sync::Arc};
use how_far::Pulse;
use whereat::At;
#[cfg(feature = "jzazbz")]
use zenpixels::{DiffuseWhite, PerceptualSpace};
use zenpixels::{Primaries, WhitePoint};
#[cfg(feature = "jzazbz")]
use zenpixels_convert::perceptual::{linear_rgb_to_perceptual, perceptual_to_linear_rgb};
use zenpixels_convert::{
    ConvertError, PreparedMapper, Requirements, StripMapper, ToneMapContext, ToneMapper,
};

/// Color space used to apply a tone mapper in `RowPlan` or `PixelPlan`.
///
/// The conversion plan still controls working RGB primaries and destination
/// gamut mapping. Yrg and Jzazbz evaluate the chosen curve on neutral linear
/// luminance and retain the input pixel's chromaticity or opponent coordinates.
/// Use RGB to apply the curve's own color rendering, including AgX look chroma.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum ToneMapSpace {
    /// Pass working RGB to the unmodified tone mapper.
    #[default]
    Rgb,
    /// Replace CIE 2006 luminance while preserving Yrg chromaticity.
    Yrg,
    /// Map linear luminance and reconstruct with the original az and bz.
    #[cfg(feature = "jzazbz")]
    Jzazbz,
}

impl ToneMapSpace {
    /// Adapt a mapper for use with `ConvertPolicy::with_tone_mapper`.
    ///
    /// ```
    /// use std::sync::Arc;
    /// use zenpixels_convert::ConvertPolicy;
    /// use zentone::{Bt2408, DiffuseWhite, Nits, ToneMapSpace};
    /// let mapper = ToneMapSpace::Yrg.with_mapper(Arc::new(Bt2408::pipeline_managed()));
    /// let policy = ConvertPolicy::display_sdr(DiffuseWhite::BT2408, Nits::new_positive_or_panic(203.0))
    ///     .with_tone_mapper(mapper);
    /// ```
    #[must_use]
    pub fn with_mapper(self, mapper: Arc<dyn ToneMapper>) -> Arc<dyn ToneMapper> {
        match self {
            Self::Rgb => mapper,
            _ => Arc::new(ColorMapper {
                space: self,
                mapper,
            }),
        }
    }
}

#[derive(Debug)]
struct ColorMapper {
    space: ToneMapSpace,
    mapper: Arc<dyn ToneMapper>,
}

impl ToneMapper for ColorMapper {
    fn requirements(&self) -> Requirements {
        self.mapper.requirements()
    }

    fn prepare(
        &self,
        ctx: &ToneMapContext,
        pulse: Option<&dyn Pulse>,
    ) -> Result<PreparedMapper, At<ConvertError>> {
        let primaries = ctx.working_primaries;
        let xyz = primaries
            .rgb_to_xyz_f32(WhitePoint::D65)
            .ok_or_else(|| whereat::at!(ConvertError::UnsupportedRoute))?;
        let reconstruction = match self.space {
            ToneMapSpace::Yrg => Reconstruction::Yrg,
            #[cfg(feature = "jzazbz")]
            ToneMapSpace::Jzazbz => Reconstruction::Jzazbz {
                primaries,
                source_white: DiffuseWhite::new(ctx.source_peak_nits)
                    .ok_or_else(|| whereat::at!(ConvertError::UnsupportedRoute))?,
                target_white: DiffuseWhite::new(ctx.target_peak_nits)
                    .ok_or_else(|| whereat::at!(ConvertError::UnsupportedRoute))?,
            },
            ToneMapSpace::Rgb => return self.mapper.prepare(ctx, pulse),
        };
        let mut weights = match reconstruction {
            Reconstruction::Yrg => yrg_luminance_weights(xyz),
            #[cfg(feature = "jzazbz")]
            Reconstruction::Jzazbz { .. } => xyz[1],
        };
        let sum: f32 = weights.iter().sum();
        if !sum.is_finite() || sum <= 0.0 {
            return Err(whereat::at!(ConvertError::UnsupportedRoute));
        }
        for weight in &mut weights {
            *weight /= sum;
        }
        let PreparedMapper::Streaming(inner) = self.mapper.prepare(ctx, pulse)? else {
            return Err(whereat::at!(ConvertError::FullImageMapperNotSupported));
        };
        Ok(PreparedMapper::Streaming(Box::new(ColorStrip {
            inner,
            weights,
            reconstruction,
        })))
    }

    fn name(&self) -> &'static str {
        match self.space {
            ToneMapSpace::Rgb => self.mapper.name(),
            ToneMapSpace::Yrg => "yrg",
            #[cfg(feature = "jzazbz")]
            ToneMapSpace::Jzazbz => "jzazbz",
        }
    }

    fn working_primaries_for(&self, target: Primaries) -> Primaries {
        self.mapper.working_primaries_for(target)
    }

    fn baked_peaks(&self) -> Option<(f32, f32)> {
        self.mapper.baked_peaks()
    }
}

fn yrg_luminance_weights(xyz: [[f32; 3]; 3]) -> [f32; 3] {
    // Fold the Y projection of Kirk's 2019 CIE 1931 XYZ to LMS approximation
    // into the working RGB matrix. Holding r,g fixed scales the entire LMS ray.
    const LONG: [f32; 3] = [0.257085, 0.859943, -0.031061];
    const MEDIUM: [f32; 3] = [-0.394427, 1.1758, 0.106423];
    let y = core::array::from_fn::<_, 3, _>(|i| 0.68990272 * LONG[i] + 0.34832189 * MEDIUM[i]);
    core::array::from_fn(|i| y[0] * xyz[0][i] + y[1] * xyz[1][i] + y[2] * xyz[2][i])
}

#[derive(Debug)]
enum Reconstruction {
    Yrg,
    #[cfg(feature = "jzazbz")]
    Jzazbz {
        primaries: Primaries,
        source_white: DiffuseWhite,
        target_white: DiffuseWhite,
    },
}

impl Reconstruction {
    fn apply(&self, rgb: [f32; 3], input_y: f32, output_y: f32) -> [f32; 3] {
        if input_y <= 0.0 || !input_y.is_finite() || output_y == 0.0 || is_neutral(rgb) {
            return [output_y; 3];
        }
        let scale = f64::from(output_y) / f64::from(input_y);
        let scaled = rgb.map(|v| (f64::from(v) * scale) as f32);
        if scaled.iter().any(|v| !v.is_finite()) {
            return [output_y; 3];
        }
        #[cfg(feature = "jzazbz")]
        if let Self::Jzazbz {
            primaries,
            source_white,
            target_white,
        } = *self
        {
            const SPACE: PerceptualSpace = PerceptualSpace::Jzazbz;
            let [_, az, bz] = linear_rgb_to_perceptual(rgb, primaries, SPACE, source_white);
            let [jz, ..] = linear_rgb_to_perceptual(scaled, primaries, SPACE, target_white);
            let rebuilt = perceptual_to_linear_rgb([jz, az, bz], primaries, SPACE, target_white);
            if rebuilt.iter().all(|v| v.is_finite()) {
                return rebuilt;
            }
        }
        scaled
    }
}

#[cfg(test)]
#[test]
fn yrg_uses_neutral_output_if_chromaticity_scaling_overflows() {
    let rgb = [f32::MAX, -f32::MAX, 0.0];
    let rebuilt = Reconstruction::Yrg.apply(rgb, f32::MIN_POSITIVE, 1.0);
    assert_eq!(rebuilt, [1.0; 3]);
}

#[derive(Debug)]
struct ColorStrip {
    inner: Box<dyn StripMapper>,
    weights: [f32; 3],
    reconstruction: Reconstruction,
}

impl StripMapper for ColorStrip {
    fn map_strip(&self, input: &[f32], output: &mut [f32]) {
        const PIXELS: usize = 64;
        let mut neutral = [[0.0; 3]; PIXELS];
        let mut mapped = [[0.0; 3]; PIXELS];
        let (input, _) = input.as_chunks::<3>();
        let (output, _) = output.as_chunks_mut::<3>();
        for (src, dst) in input.chunks(PIXELS).zip(output.chunks_mut(PIXELS)) {
            let neutral = &mut neutral[..src.len()];
            let mapped = &mut mapped[..src.len()];
            for (&rgb, sample) in src.iter().zip(neutral.iter_mut()) {
                *sample = [luminance(rgb, self.weights).max(0.0); 3];
            }
            self.inner
                .map_strip(neutral.as_flattened(), mapped.as_flattened_mut());
            for (((&rgb, [input_y, ..]), &out), target) in
                src.iter().zip(neutral).zip(mapped.iter()).zip(dst)
            {
                let output_y = luminance(out, self.weights).max(0.0);
                *target = self.reconstruction.apply(rgb, *input_y, output_y);
            }
        }
    }
}

fn is_neutral([r, g, b]: [f32; 3]) -> bool {
    r == g && r == b
}

fn luminance(rgb: [f32; 3], weights: [f32; 3]) -> f32 {
    if is_neutral(rgb) {
        rgb[0]
    } else {
        rgb[0] * weights[0] + rgb[1] * weights[1] + rgb[2] * weights[2]
    }
}

#[cfg(all(test, feature = "jzazbz"))]
mod tests {
    use super::*;

    #[test]
    fn jz_reconstruction_preserves_opponent_coordinates() {
        let source_white = DiffuseWhite::new_or_panic(1000.0);
        let target_white = DiffuseWhite::BT2408;
        let primaries = Primaries::Bt2020;
        let space = PerceptualSpace::Jzazbz;
        let reconstruction = Reconstruction::Jzazbz {
            primaries,
            source_white,
            target_white,
        };
        let original = [0.35, 0.3, 0.22];
        let original_jab = linear_rgb_to_perceptual(original, primaries, space, source_white);
        let target_jab =
            linear_rgb_to_perceptual(original.map(|v| v * 1.25), primaries, space, target_white);
        let actual = reconstruction.apply(original, 0.3, 0.375);
        let [jz, az, bz] = linear_rgb_to_perceptual(actual, primaries, space, target_white);
        assert!((jz - target_jab[0]).abs() < 1e-6);
        assert!((az - original_jab[1]).abs() < 1e-6);
        assert!((bz - original_jab[2]).abs() < 1e-6);
    }
}
