//! Compiled SMPTE ST 2094-50:2026 / ICC `'HAGC'` tone mapper.

use zenpixels::DiffuseWhite;

use crate::ToneMap;
use crate::math::exp2f;

use super::{
    Chromaticities, ComponentMixing, GainCurve, MAX_ALTERNATE_IMAGES, Metadata,
    sanitize_target_headroom,
};

#[derive(Clone, Debug)]
struct WeightedCurve {
    weight: f32,
    mixing: ComponentMixing,
    curve: GainCurve,
}

impl WeightedCurve {
    #[inline]
    fn eval_rgb(&self, rgb: [f32; 3]) -> [f32; 3] {
        let mixed = self.mixing.mix_rgb(rgb);
        if self.mixing.is_achromatic() {
            let g = self.curve.eval(mixed[0]);
            [g, g, g]
        } else {
            [
                self.curve.eval(mixed[0]),
                self.curve.eval(mixed[1]),
                self.curve.eval(mixed[2]),
            ]
        }
    }
}

#[derive(Clone, Debug)]
enum CompiledMode {
    /// No gain applied (target equals baseline, tone mapping disabled, or
    /// SMPTE ST 2094-50 zero-alternate identity per Clause 6.2.5).
    Identity,
    /// ICC `'HAGC'` §0.1.2.6 zero-alternate clamp to `[0.0, 2^target_headroom]`.
    IccClamp(f32),
    /// One or two weighted alternate curves (`second` is `Some` when interpolating
    /// between adjacent alternates).
    Active {
        first: WeightedCurve,
        second: Option<WeightedCurve>,
    },
}

/// Apply `c * 2^log2_gain` safely so finite inputs always produce finite outputs:
/// - `0.0 * gain` stays `0.0` (never `0.0 * inf = NaN`).
/// - `log2_gain` is capped to `[-127.0, 127.0]` so steep wire slopes cannot
///   overflow `exp2f` to `inf` while preserving all in-range overshoot.
/// - Products exceeding `f32::MAX` saturate to `±f32::MAX`.
#[inline]
fn apply_gain_channel(c: f32, log2_gain: f32) -> f32 {
    if !c.is_finite() {
        return c;
    }
    if c == 0.0 {
        return 0.0;
    }
    let exp = if log2_gain.is_nan() {
        0.0
    } else {
        log2_gain.clamp(-127.0, 127.0)
    };
    let out = c * exp2f(exp);
    if out.is_finite() {
        out
    } else if out.is_sign_negative() {
        -f32::MAX
    } else {
        f32::MAX
    }
}

/// Compiled SMPTE ST 2094-50:2026 / ICC `'HAGC'` tone mapper for a specific
/// target headroom (in log2 stops).
///
/// Operates on **HDR-reference-white-normalized display-linear RGB**
/// (`1.0` = [`reference_white()`](Self::reference_white), default `203 cd/m²`)
/// in the [`chromaticities()`](Self::chromaticities) color space.
/// When `target_headroom > 0.0`, outputs may exceed `1.0`.
///
/// Implements both [`ToneMap`] and [`zenpixels_convert::ToneMapper`].
#[derive(Clone, Debug)]
pub struct HagcToneMap {
    reference_white: DiffuseWhite,
    chromaticities: Chromaticities,
    baseline_headroom: f32,
    target_headroom: f32,
    mode: CompiledMode,
}

impl HagcToneMap {
    /// Compile an HAGC evaluator for `target_headroom_stops` (`0.0` = SDR).
    ///
    /// When `icc_zero_alt_clamp` is `false`, zero-alternate payloads evaluate as
    /// pure identity per SMPTE ST 2094-50 Clause 6.2.5. When `true`, zero-alternate
    /// payloads clamp to `[0.0, 2^target_headroom]` per ICC `'HAGC'` §0.1.2.6.
    pub(crate) fn from_metadata(
        meta: &Metadata,
        target_headroom_stops: f32,
        icc_zero_alt_clamp: bool,
    ) -> Self {
        let target = sanitize_target_headroom(target_headroom_stops);
        let reference_white = meta.hdr_reference_white;
        let chromaticities = meta.chromaticities;
        let baseline_headroom = meta.baseline_hdr_headroom;

        if !meta.tone_map_enabled {
            return Self {
                reference_white,
                chromaticities,
                baseline_headroom,
                target_headroom: target,
                mode: CompiledMode::Identity,
            };
        }

        if meta.alternates.is_empty() {
            let mode = if icc_zero_alt_clamp {
                CompiledMode::IccClamp(exp2f(target))
            } else {
                CompiledMode::Identity
            };
            return Self {
                reference_white,
                chromaticities,
                baseline_headroom,
                target_headroom: target,
                mode,
            };
        }

        // Build sorted union H of baseline (None) and alternates (Some(idx)).
        let mut h_vals = [0.0f32; MAX_ALTERNATE_IMAGES + 1];
        let mut h_idx: [Option<usize>; MAX_ALTERNATE_IMAGES + 1] = [None; MAX_ALTERNATE_IMAGES + 1];
        let mut n = 0usize;
        let mut inserted_base = false;
        for (i, alt) in meta.alternates.iter().enumerate() {
            if !inserted_base && baseline_headroom < alt.hdr_headroom {
                h_vals[n] = baseline_headroom;
                h_idx[n] = None;
                n += 1;
                inserted_base = true;
            }
            h_vals[n] = alt.hdr_headroom;
            h_idx[n] = Some(i);
            n += 1;
        }
        if !inserted_base {
            h_vals[n] = baseline_headroom;
            h_idx[n] = None;
            n += 1;
        }

        let make_weighted = |idx: usize, weight: f32| -> WeightedCurve {
            let alt = &meta.alternates[idx];
            WeightedCurve {
                weight,
                mixing: alt.mixing,
                curve: alt.curve.clone(),
            }
        };

        let mode = if target <= h_vals[0] {
            match h_idx[0] {
                Some(idx) => CompiledMode::Active {
                    first: make_weighted(idx, 1.0),
                    second: None,
                },
                None => CompiledMode::Identity,
            }
        } else if target >= h_vals[n - 1] {
            match h_idx[n - 1] {
                Some(idx) => CompiledMode::Active {
                    first: make_weighted(idx, 1.0),
                    second: None,
                },
                None => CompiledMode::Identity,
            }
        } else {
            let mut seg = 0usize;
            for i in 0..n - 1 {
                if h_vals[i] <= target && target <= h_vals[i + 1] {
                    seg = i;
                    break;
                }
            }
            let denom = h_vals[seg + 1] - h_vals[seg];
            let w0 = if denom > 0.0 {
                (h_vals[seg + 1] - target) / denom
            } else {
                1.0
            };
            let w1 = 1.0 - w0;
            match (h_idx[seg], h_idx[seg + 1]) {
                (None, None) => CompiledMode::Identity,
                (Some(i0), None) => {
                    if w0 > 0.0 {
                        CompiledMode::Active {
                            first: make_weighted(i0, w0),
                            second: None,
                        }
                    } else {
                        CompiledMode::Identity
                    }
                }
                (None, Some(i1)) => {
                    if w1 > 0.0 {
                        CompiledMode::Active {
                            first: make_weighted(i1, w1),
                            second: None,
                        }
                    } else {
                        CompiledMode::Identity
                    }
                }
                (Some(i0), Some(i1)) => {
                    if w0 <= 0.0 {
                        CompiledMode::Active {
                            first: make_weighted(i1, w1),
                            second: None,
                        }
                    } else if w1 <= 0.0 {
                        CompiledMode::Active {
                            first: make_weighted(i0, w0),
                            second: None,
                        }
                    } else {
                        CompiledMode::Active {
                            first: make_weighted(i0, w0),
                            second: Some(make_weighted(i1, w1)),
                        }
                    }
                }
            }
        };

        Self {
            reference_white,
            chromaticities,
            baseline_headroom,
            target_headroom: target,
            mode,
        }
    }

    /// HDR Reference White luminance (`1.0` in input/output linear units).
    #[inline]
    #[must_use]
    pub const fn reference_white(&self) -> DiffuseWhite {
        self.reference_white
    }

    /// Gain application color space chromaticities expected for input RGB.
    #[inline]
    #[must_use]
    pub const fn chromaticities(&self) -> Chromaticities {
        self.chromaticities
    }

    /// Baseline HDR headroom of the source content in log2 stops.
    #[inline]
    #[must_use]
    pub const fn baseline_headroom(&self) -> f32 {
        self.baseline_headroom
    }

    /// Configured target display headroom in log2 stops.
    #[inline]
    #[must_use]
    pub const fn target_headroom(&self) -> f32 {
        self.target_headroom
    }
}

impl ToneMap for HagcToneMap {
    #[inline]
    fn map_rgb(&self, rgb: [f32; 3]) -> [f32; 3] {
        match &self.mode {
            CompiledMode::Identity => rgb,
            CompiledMode::IccClamp(peak) => [
                if rgb[0].is_nan() {
                    rgb[0]
                } else {
                    rgb[0].clamp(0.0, *peak)
                },
                if rgb[1].is_nan() {
                    rgb[1]
                } else {
                    rgb[1].clamp(0.0, *peak)
                },
                if rgb[2].is_nan() {
                    rgb[2]
                } else {
                    rgb[2].clamp(0.0, *peak)
                },
            ],
            CompiledMode::Active { first, second } => {
                let g0 = first.eval_rgb(rgb);
                match second {
                    None => [
                        apply_gain_channel(rgb[0], first.weight * g0[0]),
                        apply_gain_channel(rgb[1], first.weight * g0[1]),
                        apply_gain_channel(rgb[2], first.weight * g0[2]),
                    ],
                    Some(sec) => {
                        let g1 = sec.eval_rgb(rgb);
                        [
                            apply_gain_channel(rgb[0], first.weight * g0[0] + sec.weight * g1[0]),
                            apply_gain_channel(rgb[1], first.weight * g0[1] + sec.weight * g1[1]),
                            apply_gain_channel(rgb[2], first.weight * g0[2] + sec.weight * g1[2]),
                        ]
                    }
                }
            }
        }
    }
}
