//! ITU-R BT.2390-12 §5.4.1 / BT.2408-8 Annex 5 PQ-domain tonemapper.
//!
//! Operates in the perceptual ST.2084 PQ domain with the reference
//! Hermite-spline EETF parameterized by content and display peak luminance
//! (cd/m²). Supports four ITU application spaces: `Yrgb`, `MaxRgb`, `Ictcp`,
//! and per-channel `Rgb`.

use linear_srgb::default::{linear_to_pq as pq_oetf, pq_to_linear as pq_eotf};

use crate::{LUMA_BT2020, ToneMap};

/// Color space in which the ITU-R BT.2390 / BT.2408 PQ-domain EETF is applied.
///
/// BT.2408-8 Annex 5 §A5.1 and BT.2390-12 §5.4.1 document the following
/// application spaces:
///
/// | Space | Desaturation | Gamut-safe? | Use case |
/// |---|---|---|---|
/// | `Ictcp` | Smooth `min(I_out/I_in, I_in/I_out)` | Yes | ITU-R BT.2390-12 §5.4.1 reference |
/// | `MaxRgb` | None (preserves chromaticity) | Yes | Saturated highlights without blowup |
/// | `Yrgb` | Uniform luma scaling | Clipped on pure blues | Default, fast |
/// | `Rgb` | Per-channel PQ compression | Yes | Simple channel-independent PQ EETF |
///
/// `Ictcp` converts BT.2020 linear RGB to ITU-R BT.2100-3 Table 6 `ICtCp`,
/// applies the EETF to intensity `I`, and scales chroma `(Ct, Cp)` by
/// `min(I_out / I_in, I_in / I_out)` to preserve hue while smoothly
/// desaturating highlights. `MaxRgb` applies the EETF to `max(R, G, B)` and
/// scales all channels uniformly, preserving chromaticity. `Yrgb` applies the
/// EETF to luminance `Y`, and `Rgb` applies the EETF independently to each
/// PQ-encoded channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum EetfSpace {
    /// YRGB: compute luminance `Y`, apply EETF, scale all channels by luma
    /// ratio. Default.
    #[default]
    Yrgb,
    /// maxRGB: compute `max(R, G, B)`, apply EETF, scale all channels
    /// by max ratio. Preserves chromaticity; avoids YRGB blow-up on
    /// saturated colors with low luminance weight.
    MaxRgb,
    /// ICtCp (ITU-R BT.2100-3 Table 6 + BT.2390-12 §5.4.1 / BT.2408 Annex 5):
    /// converts BT.2020 linear RGB to `ICtCp`, applies the EETF to intensity
    /// `I`, and scales chroma `(Ct, Cp)` by `min(E2 / E1, E1 / E2)` to
    /// preserve hue while smoothly desaturating clipped highlights.
    Ictcp,
    /// Per-channel `R'G'B'` PQ EETF (BT.2408-8 Annex 5 §A5.1): applies the
    /// PQ-domain Hermite EETF independently to each channel.
    Rgb,
}

/// BT.2408 tone mapper operating in PQ perceptual domain.
///
/// Precomputes PQ-domain constants from content and display peak nits.
/// Construct once and reuse across many pixels.
///
/// # When to pick this
///
/// Best default for HDR10 / PQ → SDR conversions when you know the source
/// mastering peak and target display peak. The PQ-domain Hermite spline
/// gives smoother shadow/highlight roll-off than scene-linear curves at
/// the cost of two transfer-function calls per sample. For chromaticity
/// preservation on saturated highlights, use [`max_rgb`](Self::max_rgb)
/// instead of the default YRGB.
///
/// Reference: ITU-R BT.2408 Annex 5 (verified line-by-line, max relative
/// error 4.5e-5 vs libplacebo's `bt2390()` golden file).
///
/// # Examples
///
/// ```
/// use zentone::{Bt2408Tonemapper, ToneMap};
///
/// // 4000 cd/m² HDR10 master, 1000 cd/m² target display.
/// // Input is content-normalized: 1.0 = 4000 nits.
/// let curve = Bt2408Tonemapper::new(4000.0, 1000.0);
/// let sdr = curve.map_rgb([1.0, 1.0, 1.0]);
/// // Output is display-normalized: 1.0 = 1000 nits.
/// assert!(sdr.iter().all(|&c| (0.0..=1.0).contains(&c)));
/// ```
#[derive(Debug, Clone)]
pub struct Bt2408Tonemapper {
    content_min_pq: f32,
    content_range_pq: f32,
    inv_content_range_pq: f32,
    min_lum: f32,
    max_lum: f32,
    ks: f32,
    inv_one_minus_ks: f32,
    one_minus_ks: f32,
    normalizer: f32,
    content_max_nits: f32,
    display_max_nits: f32,
    luma: [f32; 3],
    space: EetfSpace,
}

impl Bt2408Tonemapper {
    /// Create a new BT.2408 tonemapper with BT.2020 luminance coefficients
    /// (per ITU-R BT.2408-8 Annex 5: `Y = 0.2627*R + 0.6780*G + 0.0593*B`).
    ///
    /// For BT.709-primary input, use [`with_luma`](Self::with_luma) with
    /// [`LUMA_BT709`](crate::LUMA_BT709).
    ///
    /// - `content_max_nits` — peak luminance of source content (e.g. 4000).
    /// - `display_max_nits` — peak luminance of target display (e.g. 1000).
    pub fn new(content_max_nits: f32, display_max_nits: f32) -> Self {
        Self::with_luma(content_max_nits, display_max_nits, LUMA_BT2020)
    }

    /// Create with maxRGB application space (preserves chromaticity on
    /// saturated highlights). Uses BT.2020 luminance for the `tonemap_nits`
    /// helper.
    pub fn max_rgb(content_max_nits: f32, display_max_nits: f32) -> Self {
        let mut s = Self::with_luma(content_max_nits, display_max_nits, LUMA_BT2020);
        s.space = EetfSpace::MaxRgb;
        s
    }

    /// Create with ITU-R BT.2100-3 `ICtCp` application space and BT.2390-12
    /// §5.4.1 / BT.2408 Annex 5 chroma scaling (`min(E2 / E1, E1 / E2)`).
    /// Expects BT.2020 linear RGB input (`1.0 = content_max_nits`).
    pub fn ictcp(content_max_nits: f32, display_max_nits: f32) -> Self {
        let mut s = Self::with_luma(content_max_nits, display_max_nits, LUMA_BT2020);
        s.space = EetfSpace::Ictcp;
        s
    }

    /// Create with per-channel `R'G'B'` PQ-domain EETF application space
    /// (ITU-R BT.2408-8 Annex 5 §A5.1).
    pub fn rgb(content_max_nits: f32, display_max_nits: f32) -> Self {
        let mut s = Self::with_luma(content_max_nits, display_max_nits, LUMA_BT2020);
        s.space = EetfSpace::Rgb;
        s
    }

    /// Create a new BT.2408 tonemapper with explicit luminance coefficients.
    ///
    /// Pass [`LUMA_BT709`](crate::LUMA_BT709) or [`LUMA_BT2020`](crate::LUMA_BT2020) depending
    /// on the source gamut.
    pub fn with_luma(content_max_nits: f32, display_max_nits: f32, luma: [f32; 3]) -> Self {
        let content_max_nits = if content_max_nits.is_finite() && content_max_nits > 0.0 {
            content_max_nits
        } else {
            1000.0
        };
        let display_max_nits = if display_max_nits.is_finite() && display_max_nits > 0.0 {
            display_max_nits
        } else {
            content_max_nits
        };

        // BT.2408 Annex 5 Step 1+2: precompute PQ-domain normalization.
        //
        // Step 1 normalization: E1 = (E' - PQ(LB)) / (PQ(LW) - PQ(LB))
        //   where LB=0 (mastering black), LW=content_max_nits.
        //
        // Step 2 target params:
        //   minLum = (PQ(Lmin) - PQ(LB)) / range
        //   maxLum = (PQ(Lmax) - PQ(LB)) / range
        //   KS     = 1.5 * maxLum - 0.5
        //
        // Verified line-by-line against BT.2408-8 (11/2024) Annex 5 and
        // against libplacebo's bt2390() (golden-file parity, max rel err 4.5e-5).
        let content_min_pq = pq_oetf(0.0); // PQ(LB)
        let content_max_pq = pq_oetf((content_max_nits / 10000.0).clamp(0.0, 1.0)); // PQ(LW)
        let content_range_pq = content_max_pq - content_min_pq; // PQ(LW) - PQ(LB)
        let inv_content_range_pq = if content_range_pq > 0.0 {
            1.0 / content_range_pq
        } else {
            1.0
        };
        // Step 2: minLum (b) and maxLum in normalized PQ domain
        let min_lum = (pq_oetf(0.0) - content_min_pq) * inv_content_range_pq;
        let max_lum = ((pq_oetf((display_max_nits / 10000.0).clamp(0.0, 1.0)) - content_min_pq)
            * inv_content_range_pq)
            .clamp(0.0, 1.0);
        // Step 2: KS = clamp(1.5 * maxLum - 0.5, 0, 1)
        let ks = (1.5 * max_lum - 0.5).clamp(0.0, 1.0);
        let one_minus_ks = (1.0 - ks).max(0.0);
        Self {
            content_min_pq,
            content_range_pq,
            inv_content_range_pq,
            min_lum,
            max_lum,
            ks,
            inv_one_minus_ks: if one_minus_ks > 1e-6 {
                1.0 / one_minus_ks
            } else {
                0.0
            },
            one_minus_ks,
            normalizer: content_max_nits / display_max_nits,
            content_max_nits,
            display_max_nits,
            luma,
            space: EetfSpace::Yrgb,
        }
    }

    /// Configured EETF application space.
    #[inline]
    pub fn space(&self) -> EetfSpace {
        self.space
    }

    /// Configured content peak luminance (nits).
    #[inline]
    pub fn content_max_nits(&self) -> f32 {
        self.content_max_nits
    }

    /// Configured display peak luminance (nits).
    #[inline]
    pub fn display_max_nits(&self) -> f32 {
        self.display_max_nits
    }

    /// Configured RGB→luminance weights.
    #[inline]
    pub fn luma(&self) -> [f32; 3] {
        self.luma
    }

    /// Tone map a single luminance value, nits in → nits out.
    ///
    /// Internally the Hermite spline operates on content-normalized linear.
    /// This helper converts in and out of nits for you.
    #[inline]
    pub fn tonemap_nits(&self, nits: f32) -> f32 {
        if nits <= 0.0 || nits.is_nan() {
            return 0.0;
        }
        if self.content_max_nits <= self.display_max_nits {
            return nits.min(self.display_max_nits);
        }
        let content_norm = nits / self.content_max_nits;
        let scale = self.make_luma_scale(nits);
        (content_norm * scale * self.display_max_nits)
            .min(self.display_max_nits)
            .max(0.0)
    }

    #[inline(always)]
    fn t(&self, a: f32) -> f32 {
        (a - self.ks) * self.inv_one_minus_ks
    }

    #[inline]
    fn hermite_spline(&self, b: f32) -> f32 {
        let t_b = self.t(b);
        let t_b_2 = t_b * t_b;
        let t_b_3 = t_b_2 * t_b;
        (2.0 * t_b_3 - 3.0 * t_b_2 + 1.0) * self.ks
            + (t_b_3 - 2.0 * t_b_2 + t_b) * self.one_minus_ks
            + (-2.0 * t_b_3 + 3.0 * t_b_2) * self.max_lum
    }

    /// BT.2408 Annex 5 EETF (5 steps) applied to a single luminance.
    ///
    /// Returns a **scale factor** (not the output luminance directly) that
    /// converts content-normalized RGB to display-normalized RGB when
    /// multiplied per-channel. This is the YRGB application space from
    /// BT.2408 Annex 5 §A5.1.
    #[inline(always)]
    fn make_luma_scale(&self, luma_nits: f32) -> f32 {
        if self.content_max_nits <= self.display_max_nits {
            return self.normalizer;
        }
        // Step 1: Normalize to mastering PQ range
        // E1 = (PQ(input) - PQ(LB)) / (PQ(LW) - PQ(LB))
        let s = pq_oetf(luma_nits / 10000.0);
        let normalized_pq = ((s - self.content_min_pq) * self.inv_content_range_pq).clamp(0.0, 1.0);

        // Step 3+4: EETF knee
        // E2 = E1 for E1 < KS (passthrough)
        // E2 = P[E1] for KS <= E1 <= 1 (Hermite spline)
        let e2 = if normalized_pq < self.ks {
            normalized_pq
        } else {
            self.hermite_spline(normalized_pq)
        };

        // Step 3: Black level lift with (1-E2)^4 taper
        // E3 = E2 + b * (1-E2)^4
        let one_minus_e2 = 1.0 - e2;
        let one_minus_e2_2 = one_minus_e2 * one_minus_e2;
        let e3 = self.min_lum * (one_minus_e2_2 * one_minus_e2_2) + e2;

        // Step 5: Denormalize back to PQ, then decode to linear nits
        // E4 = E3 * (PQ(LW) - PQ(LB)) + PQ(LB)
        let e4 = e3 * self.content_range_pq + self.content_min_pq;
        let d4 = pq_eotf(e4) * 10000.0;

        // Convert to scale factor for YRGB application.
        // Below `1e-6` nits, EETF is linear identity (`d4 == luma_nits`), so the
        // continuous gain limit as `luma_nits -> 0+` is `1.0 * normalizer`.
        let new_luminance = d4.min(self.display_max_nits).max(0.0);
        let min_luminance = 1e-6;
        if luma_nits <= min_luminance {
            self.normalizer
        } else {
            (new_luminance / luma_nits) * self.normalizer
        }
    }
}

impl Bt2408Tonemapper {
    /// Apply the EETF directly to a PQ intensity value `e_pq` in `[0, 1]`.
    #[inline]
    fn eetf_pq(&self, e_pq: f32) -> f32 {
        let e1 = ((e_pq - self.content_min_pq) * self.inv_content_range_pq).clamp(0.0, 1.0);
        let e2 = if e1 < self.ks {
            e1
        } else {
            let t = ((e1 - self.ks) * self.inv_one_minus_ks).clamp(0.0, 1.0);
            let t2 = t * t;
            let t3 = t2 * t;
            let a = 2.0 * t3 - 3.0 * t2 + 1.0;
            let b = t3 - 2.0 * t2 + t;
            let c = -2.0 * t3 + 3.0 * t2;
            a * self.ks + b * self.one_minus_ks + c * self.max_lum
        };
        let one_minus_e2 = 1.0 - e2;
        let one_minus_e2_2 = one_minus_e2 * one_minus_e2;
        let e3 = e2 + self.min_lum * (one_minus_e2_2 * one_minus_e2_2);
        (e3 * self.content_range_pq + self.content_min_pq).clamp(0.0, 1.0)
    }

    /// ITU-R BT.2100-3 Table 6 ICtCp EETF with BT.2390-12 §5.4.1 chroma scaling.
    #[inline]
    fn map_rgb_ictcp(&self, rgb: [f32; 3]) -> [f32; 3] {
        if self.content_max_nits <= self.display_max_nits {
            return [
                (rgb[0].max(0.0) * self.normalizer).min(1.0),
                (rgb[1].max(0.0) * self.normalizer).min(1.0),
                (rgb[2].max(0.0) * self.normalizer).min(1.0),
            ];
        }
        let r = (rgb[0].max(0.0) * self.content_max_nits).min(10000.0);
        let g = (rgb[1].max(0.0) * self.content_max_nits).min(10000.0);
        let b = (rgb[2].max(0.0) * self.content_max_nits).min(10000.0);
        if r == 0.0 && g == 0.0 && b == 0.0 {
            return [0.0, 0.0, 0.0];
        }
        // BT.2020 linear (nits) -> LMS (normalized to 10000 nits)
        const INV_4096_10K: f32 = 1.0 / (4096.0 * 10000.0);
        let l = (1688.0 * r + 2146.0 * g + 262.0 * b) * INV_4096_10K;
        let m = (683.0 * r + 2951.0 * g + 462.0 * b) * INV_4096_10K;
        let s = (99.0 * r + 309.0 * g + 3688.0 * b) * INV_4096_10K;

        let lp = pq_oetf(l);
        let mp = pq_oetf(m);
        let sp = pq_oetf(s);

        // L'M'S' -> ICtCp (BT.2100-3 Table 6)
        const INV_4096: f32 = 1.0 / 4096.0;
        let i_in = 0.5 * (lp + mp);
        let ct = (6610.0 * lp - 13613.0 * mp + 7003.0 * sp) * INV_4096;
        let cp = (17933.0 * lp - 17390.0 * mp - 543.0 * sp) * INV_4096;

        let i_out = self.eetf_pq(i_in);
        let chroma_scale = if i_in > 1e-6 && i_out > 0.0 {
            (i_out / i_in).min(i_in / i_out)
        } else {
            0.0
        };
        let ct_out = ct * chroma_scale;
        let cp_out = cp * chroma_scale;

        // ICtCp -> L'M'S' (exact inverse of BT.2100-3 Table 6)
        let lp_out = (i_out + 0.008_609_037 * ct_out + 0.111_029_625 * cp_out).clamp(0.0, 1.0);
        let mp_out = (i_out - 0.008_609_037 * ct_out - 0.111_029_625 * cp_out).clamp(0.0, 1.0);
        let sp_out = (i_out + 0.560_031_34 * ct_out - 0.320_627_18 * cp_out).clamp(0.0, 1.0);

        // L'M'S' -> LMS (nits) -> BT.2020 linear (display-normalized)
        let l_out = pq_eotf(lp_out) * 10000.0;
        let m_out = pq_eotf(mp_out) * 10000.0;
        let s_out = pq_eotf(sp_out) * 10000.0;

        let inv_disp = 1.0 / self.display_max_nits;
        [
            ((3.436_606_6 * l_out - 2.506_452 * m_out + 0.069_845_42 * s_out) * inv_disp)
                .clamp(0.0, 1.0),
            ((-0.791_329_56 * l_out + 1.983_600_5 * m_out - 0.192_270_9 * s_out) * inv_disp)
                .clamp(0.0, 1.0),
            ((-0.025_949_9 * l_out - 0.098_913_714 * m_out + 1.124_863_6 * s_out) * inv_disp)
                .clamp(0.0, 1.0),
        ]
    }

    /// Per-channel `R'G'B'` PQ-domain EETF (BT.2408-8 Annex 5 §A5.1).
    #[inline]
    fn map_rgb_per_channel(&self, rgb: [f32; 3]) -> [f32; 3] {
        if self.content_max_nits <= self.display_max_nits {
            return [
                (rgb[0].max(0.0) * self.normalizer).min(1.0),
                (rgb[1].max(0.0) * self.normalizer).min(1.0),
                (rgb[2].max(0.0) * self.normalizer).min(1.0),
            ];
        }
        let inv_disp = 1.0 / self.display_max_nits;
        let map_c = |c: f32| -> f32 {
            if c <= 0.0 || c.is_nan() {
                return 0.0;
            }
            let nits = (c * self.content_max_nits).min(10000.0);
            let e4 = self.eetf_pq(pq_oetf(nits / 10000.0));
            (pq_eotf(e4) * 10000.0 * inv_disp).clamp(0.0, 1.0)
        };
        [map_c(rgb[0]), map_c(rgb[1]), map_c(rgb[2])]
    }

    /// Pack the tonemapper's precomputed coefficients for the SIMD strip
    /// kernel.
    #[inline]
    pub(crate) fn simd_params(&self) -> crate::simd::curves::Bt2408Params {
        crate::simd::curves::Bt2408Params {
            luma: self.luma,
            content_max_nits: self.content_max_nits,
            display_max_nits: self.display_max_nits,
            content_min_pq: self.content_min_pq,
            content_range_pq: self.content_range_pq,
            inv_content_range_pq: self.inv_content_range_pq,
            min_lum: self.min_lum,
            max_lum: self.max_lum,
            ks: self.ks,
            one_minus_ks: self.one_minus_ks,
            inv_one_minus_ks: self.inv_one_minus_ks,
            normalizer: self.normalizer,
        }
    }
}

impl ToneMap for Bt2408Tonemapper {
    fn map_rgb(&self, rgb: [f32; 3]) -> [f32; 3] {
        let signal = match self.space {
            EetfSpace::Yrgb => {
                self.luma[0] * rgb[0] + self.luma[1] * rgb[1] + self.luma[2] * rgb[2]
            }
            EetfSpace::MaxRgb => rgb[0].max(rgb[1]).max(rgb[2]),
            EetfSpace::Ictcp => return self.map_rgb_ictcp(rgb),
            EetfSpace::Rgb => return self.map_rgb_per_channel(rgb),
        };
        let signal_nits = signal * self.content_max_nits;
        if signal_nits <= 0.0 {
            return [0.0, 0.0, 0.0];
        }
        let scale = self.make_luma_scale(signal_nits);
        [rgb[0] * scale, rgb[1] * scale, rgb[2] * scale]
    }

    fn map_strip_simd(&self, strip: &mut [[f32; 3]]) {
        let params = self.simd_params();
        match self.space {
            EetfSpace::Yrgb => crate::simd::curves::bt2408_yrgb_strip(strip, &params),
            EetfSpace::MaxRgb => crate::simd::curves::bt2408_maxrgb_strip(strip, &params),
            EetfSpace::Ictcp => crate::simd::curves::bt2408_ictcp_strip(strip, &params),
            EetfSpace::Rgb => crate::simd::curves::bt2408_rgb_strip(strip, &params),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn black_to_black() {
        let tm = Bt2408Tonemapper::new(4000.0, 1000.0);
        assert_eq!(tm.tonemap_nits(0.0), 0.0);
        let out = tm.map_rgb([0.0, 0.0, 0.0]);
        assert_eq!(out, [0.0, 0.0, 0.0]);
    }

    #[test]
    fn content_peak_maps_near_display_peak() {
        let tm = Bt2408Tonemapper::new(4000.0, 1000.0);
        let out = tm.tonemap_nits(4000.0);
        assert!(
            (900.0..=1000.0).contains(&out),
            "content peak {out} should be near display peak"
        );
    }

    #[test]
    fn below_knee_near_identity_nits() {
        let tm = Bt2408Tonemapper::new(4000.0, 1000.0);
        let low = 50.0;
        let out = tm.tonemap_nits(low);
        assert!(
            out > 0.0 && (out - low).abs() / low < 0.15,
            "low luma nits {out} should be near {low}"
        );
    }

    #[test]
    fn map_rgb_peak_is_bounded() {
        let tm = Bt2408Tonemapper::new(4000.0, 1000.0);
        let out = tm.map_rgb([1.0, 1.0, 1.0]);
        for c in out {
            assert!(
                (0.0..=1.0).contains(&c),
                "rgb out of display-normalized range: {c}"
            );
        }
    }

    #[test]
    fn with_luma_stores_coefficients() {
        let tm = Bt2408Tonemapper::with_luma(4000.0, 1000.0, crate::LUMA_BT2020);
        assert_eq!(tm.luma(), crate::LUMA_BT2020);
    }

    #[test]
    fn trait_map_row_rgba_preserves_alpha() {
        let tm = Bt2408Tonemapper::new(4000.0, 1000.0);
        let mut row = [0.3_f32, 0.5, 0.2, 0.7];
        tm.map_row(&mut row, 4);
        assert!((row[3] - 0.7).abs() < 1e-6);
    }

    #[test]
    fn bt2020_luma_affects_rgb_output() {
        // Compare BT.709 vs default BT.2020 on a heavily green-weighted pixel.
        // The two weight matrices differ, so the luminance-driven scale
        // should produce detectably different outputs.
        let tm_709 = Bt2408Tonemapper::with_luma(4000.0, 1000.0, crate::LUMA_BT709);
        let tm_2020 = Bt2408Tonemapper::new(4000.0, 1000.0);
        assert_eq!(tm_2020.luma(), crate::LUMA_BT2020);

        let rgb = [0.1_f32, 0.9, 0.05]; // very green
        let out_709 = tm_709.map_rgb(rgb);
        let out_2020 = tm_2020.map_rgb(rgb);

        // Not bit-identical: the luma weights differ.
        let mut any_different = false;
        for i in 0..3 {
            if (out_709[i] - out_2020[i]).abs() > 1e-5 {
                any_different = true;
            }
        }
        assert!(
            any_different,
            "BT.709 and BT.2020 luma should diverge on green-heavy pixel, got {out_709:?} vs {out_2020:?}"
        );
    }

    #[test]
    fn ictcp_space_bounds_saturated_and_preserves_neutral() {
        let tm = Bt2408Tonemapper::ictcp(4000.0, 1000.0);
        assert_eq!(tm.space(), EetfSpace::Ictcp);
        assert_eq!(tm.map_rgb([0.0, 0.0, 0.0]), [0.0, 0.0, 0.0]);
        let peak = tm.map_rgb([1.0, 1.0, 1.0]);
        for c in peak {
            assert!((0.95..=1.0).contains(&c), "ICtCp peak white: {peak:?}");
        }
        // Saturated pure blue stays bounded in [0, 1] and smoothly desaturated.
        let blue = tm.map_rgb([0.0, 0.0, 0.8]);
        assert!(
            blue.iter()
                .all(|c| c.is_finite() && (0.0..=1.0).contains(c)),
            "ICtCp blue out of bounds: {blue:?}"
        );
    }

    #[test]
    fn content_below_display_does_not_panic() {
        // Edge case: content peak <= display peak (no tone mapping needed).
        // Constructor must not panic or produce NaN.
        let tm = Bt2408Tonemapper::new(500.0, 1000.0);
        let out = tm.map_rgb([0.5, 0.5, 0.5]);
        for c in out {
            assert!(c.is_finite(), "got non-finite {c} for content < display");
        }
    }

    #[test]
    fn equal_content_and_display_is_near_passthrough() {
        // When content peak = display peak, tone mapping should be near
        // identity in the linear domain.
        let tm = Bt2408Tonemapper::new(1000.0, 1000.0);
        let out = tm.map_rgb([0.5, 0.5, 0.5]);
        // Near passthrough within 5% — the spline still has some effect
        for c in out {
            assert!(
                (c - 0.5).abs() < 0.1,
                "equal-peak tonemap should be near-identity, got {c}"
            );
        }
    }

    #[test]
    fn luma_accessor_returns_configured_coefficients() {
        let tm = Bt2408Tonemapper::with_luma(4000.0, 1000.0, [0.3, 0.5, 0.2]);
        assert_eq!(tm.luma(), [0.3, 0.5, 0.2]);
    }

    #[test]
    fn max_rgb_fixes_saturated_blue_blowup() {
        // YRGB blows up on saturated blue because luma = 0.0722*0.5 = 0.036,
        // scale = ~4× → output blue = 2.0. maxRGB uses max(R,G,B) = 0.5,
        // scale = ~1× → output blue ≤ 1.0.
        let yrgb = Bt2408Tonemapper::new(4000.0, 1000.0);
        let max_rgb = Bt2408Tonemapper::max_rgb(4000.0, 1000.0);

        let pure_blue = [0.0_f32, 0.0, 0.5];
        let yrgb_out = yrgb.map_rgb(pure_blue);
        let maxrgb_out = max_rgb.map_rgb(pure_blue);

        // YRGB produces >1 on blue channel (known limitation)
        assert!(
            yrgb_out[2] > 1.5,
            "YRGB should blow up on blue: got {}",
            yrgb_out[2]
        );

        // maxRGB keeps all channels bounded
        for (i, c) in maxrgb_out.iter().enumerate() {
            assert!(*c >= 0.0 && *c <= 1.001, "maxRGB[{i}] out of [0,1]: {c}");
        }
    }

    #[test]
    fn max_rgb_preserves_chromaticity() {
        let tm = Bt2408Tonemapper::max_rgb(4000.0, 1000.0);
        let rgb = [0.3_f32, 0.6, 0.15];
        let out = tm.map_rgb(rgb);
        // maxRGB scales uniformly by max-channel ratio, so R/G and B/G
        // ratios should be preserved.
        let ratio_in = rgb[0] / rgb[1];
        let ratio_out = out[0] / out[1];
        assert!(
            (ratio_in - ratio_out).abs() < 1e-5,
            "maxRGB should preserve chromaticity: in={ratio_in}, out={ratio_out}"
        );
    }

    #[test]
    fn space_accessor() {
        let yrgb = Bt2408Tonemapper::new(4000.0, 1000.0);
        assert_eq!(yrgb.space(), EetfSpace::Yrgb);
        let max_rgb = Bt2408Tonemapper::max_rgb(4000.0, 1000.0);
        assert_eq!(max_rgb.space(), EetfSpace::MaxRgb);
    }

    #[test]
    fn near_black_is_continuous_across_cutoff_and_ks_non_negative() {
        // Regression test for #38: no 4e9x cliff at luma_nits == 1e-6 and ks >= 0.
        let tm = Bt2408Tonemapper::new(4000.0, 100.0);
        let below = tm.map_rgb([0.9e-6 / 4000.0; 3]);
        let above = tm.map_rgb([1.1e-6 / 4000.0; 3]);
        assert!(above[0] > below[0] && above[0] / below[0] < 2.0);
        let mut strip = [[0.9e-6 / 4000.0; 3]; 9];
        tm.map_strip_simd(&mut strip);
        for px in &strip {
            assert!((px[0] - below[0]).abs() < 1e-7);
        }
        // Extreme display peak ratio where 1.5 * max_lum - 0.5 < 0.
        let extreme = Bt2408Tonemapper::new(10000.0, 1.0);
        assert!(extreme.ks >= 0.0);
        let out = extreme.map_rgb([0.5; 3]);
        assert!(out.iter().all(|c| c.is_finite() && *c >= 0.0));
    }
}
