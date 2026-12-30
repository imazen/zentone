//! Core [`ToneMap`] trait.
//!
//! Every tonemapper in zentone implements this trait. The trait is dyn-safe;
//! typed strip methods ([`map_strip`](ToneMap::map_strip),
//! [`map_rgba_strip`](ToneMap::map_rgba_strip)) and interleaved row methods
//! ([`map_row`](ToneMap::map_row), [`map_into`](ToneMap::map_into)) all route
//! through the same strip implementation so every path produces bit-identical
//! pixels.

use whereat::{At, ResultAtExt};
use zenpixels::{AlphaMode, BitPacking, ChannelOrder, PixelViewMut, SampleType, Transfer};
use zenpixels_convert::ConvertError;

/// A linear-light RGB tonemapper.
///
/// Implementors provide [`map_rgb`](Self::map_rgb) and optionally override
/// [`map_strip`](Self::map_strip) with a SIMD kernel. All other row/strip
/// entry points ([`map_rgba_strip`](Self::map_rgba_strip),
/// [`map_row`](Self::map_row), [`map_into`](Self::map_into)) delegate to
/// [`map_strip`](Self::map_strip) so every path produces bit-identical pixels
/// and RGBA alpha is preserved untouched.
///
/// # Contract
///
/// - **Input**: linear-light RGB. Decode any wire-format transfer (PQ, HLG,
///   sRGB) before calling (or plug the curve into `zenpixels-convert::RowPlan`
///   via [`zenpixels_convert::ToneMapper`]).
/// - **Input scale**:
///   - ITU curves ([`Bt2408`](crate::Bt2408), [`Bt2446B`](crate::Bt2446B),
///     [`Bt2446C`](crate::Bt2446C)) use content-normalized linear RGB
///     (`1.0 = source_peak`).
///   - [`Mobius`](crate::Mobius) uses target-normalized linear RGB
///     (`1.0 = target_peak`).
///   - Scene-referred curves ([`ToneMapCurve`](crate::ToneMapCurve),
///     [`FilmicSpline`](crate::FilmicSpline)) treat `1.0` as SDR diffuse white
///     (default `DiffuseWhite::BT2408` = 203 cd/m², configurable via
///     `with_diffuse_white`).
///   - Headroom-adaptive curves (`hagc::HagcToneMap`, `hagc::Rwtmo`, behind the
///     opt-in `hagc` feature) use HDR-reference-white-normalized display-linear
///     RGB (`1.0` = HDR reference white, default `203 cd/m²`) for **both** input
///     and output; output may exceed `1.0` when `target_headroom > 0.0`.
/// - **Output**: linear SDR RGB for SDR curves (most curves emit values in
///   `[0, 1]`; [`Bt2446C`](crate::Bt2446C) preserves ITU-R BT.2446-1 Table 1
///   super-white up to `1.09^2.4 ≈ 1.23` linear), or reference-white-normalized
///   HDR/SDR RGB for `hagc::HagcToneMap` / `hagc::Rwtmo`.
/// - **Monotonic** on neutral luminance; **black at black** (`T(0,0,0) = (0,0,0)`
///   unless a non-zero display black level or filmic `black_point_target` is
///   configured).
pub trait ToneMap {
    /// Map a single linear-light RGB triple to linear SDR output.
    #[must_use]
    fn map_rgb(&self, rgb: [f32; 3]) -> [f32; 3];

    /// Tonemap a typed RGB strip in place.
    ///
    /// Concrete tonemappers override this with a SIMD strip kernel; all other
    /// row/strip entry points ([`map_rgba_strip`](Self::map_rgba_strip),
    /// [`map_row`](Self::map_row), [`map_into`](Self::map_into)) and the
    /// `zenpixels-convert` [`ToneMapper`](zenpixels_convert::ToneMapper)
    /// adapter delegate here so every path produces bit-identical output.
    #[inline]
    fn map_strip(&self, strip: &mut [[f32; 3]]) {
        for px in strip.iter_mut() {
            *px = self.map_rgb(*px);
        }
    }

    /// Tonemap a typed RGBA strip in place, preserving alpha untouched.
    ///
    /// Batches RGB triples through [`map_strip`](Self::map_strip) in a
    /// stack-allocated 256-pixel buffer so RGBA output is bit-identical to
    /// RGB output with zero heap allocation.
    #[inline]
    fn map_rgba_strip(&self, strip: &mut [[f32; 4]]) {
        let mut buf = [[0.0_f32; 3]; 256];
        for chunk in strip.chunks_mut(256) {
            let n = chunk.len();
            for (dst, src) in buf[..n].iter_mut().zip(chunk.iter()) {
                *dst = [src[0], src[1], src[2]];
            }
            self.map_strip(&mut buf[..n]);
            for (dst, src) in chunk.iter_mut().zip(buf[..n].iter()) {
                dst[0] = src[0];
                dst[1] = src[1];
                dst[2] = src[2];
            }
        }
    }

    /// Tonemap a row of interleaved linear `f32` pixels in place.
    ///
    /// Prefer typed [`map_strip`](Self::map_strip) (`&mut [[f32; 3]]`) or
    /// [`map_rgba_strip`](Self::map_rgba_strip) (`&mut [[f32; 4]]`) when your
    /// buffer is already grouped by pixel.
    ///
    /// # Panics
    ///
    /// Panics if `channels` is not `3` or `4`, or if `row.len()` is not a
    /// multiple of `channels`.
    #[inline]
    fn map_row(&self, row: &mut [f32], channels: u8) {
        assert!(
            channels == 3 || channels == 4,
            "channels must be 3 or 4, got {channels}"
        );
        let cn = channels as usize;
        assert!(
            row.len().is_multiple_of(cn),
            "map_row: slice length {} is not a multiple of channels ({cn})",
            row.len()
        );
        match channels {
            3 => {
                let (pixels, _) = row.as_chunks_mut::<3>();
                self.map_strip(pixels);
            }
            4 => {
                let (pixels, _) = row.as_chunks_mut::<4>();
                self.map_rgba_strip(pixels);
            }
            _ => unreachable!(),
        }
    }

    /// Tonemap `src` into `dst`.
    ///
    /// Copies `src` into `dst` and applies [`map_row`](Self::map_row) so
    /// output is bit-identical to in-place mapping and alpha is preserved.
    ///
    /// # Panics
    ///
    /// Panics if `channels` is not `3` or `4`, if `src.len() != dst.len()`, or
    /// if `src.len()` is not a multiple of `channels`.
    #[inline]
    fn map_into(&self, src: &[f32], dst: &mut [f32], channels: u8) {
        assert_eq!(
            src.len(),
            dst.len(),
            "map_into: src and dst length mismatch ({} vs {})",
            src.len(),
            dst.len()
        );
        dst.copy_from_slice(src);
        self.map_row(dst, channels);
    }

    /// Tonemap a strided linear-light `f32` [`PixelViewMut`] in place.
    ///
    /// Accepts `RGBF32_LINEAR` or `RGBAF32_LINEAR` views (any row stride or
    /// cropped sub-rectangle) with non-premultiplied alpha (`None`, `Opaque`,
    /// or `Straight`), delegating each row zero-copy to
    /// [`map_strip`](Self::map_strip) or
    /// [`map_rgba_strip`](Self::map_rgba_strip).
    ///
    /// For wire-format inputs (`u8`/`u16`/`f16`, PQ, HLG, sRGB, ICC,
    /// premultiplied alpha, or primary conversion), plug the curve into
    /// [`zenpixels_convert::PixelPlan::convert`] / `convert_into` via
    /// [`zenpixels_convert::ConvertPolicy::with_tone_mapper`] instead.
    ///
    /// # Errors
    ///
    /// Returns [`ConvertError::UnsupportedRoute`] if `view` is not linear-light
    /// `f32` `Rgb`/`Rgba` (non-premultiplied), or [`ConvertError::Buffer`] if
    /// row alignment fails.
    fn map_view_mut(&self, view: &mut PixelViewMut<'_>) -> Result<(), At<ConvertError>> {
        let fmt = view.format();
        let layout = fmt.layout();
        let color = fmt.color();
        if !color.is_rgb()
            || color.transfer() != Some(Transfer::Linear)
            || color.alpha() == AlphaMode::Premultiplied
            || layout.sample() != SampleType::F32
            || layout.packing() != BitPacking::Full
        {
            return Err(whereat::at!(ConvertError::UnsupportedRoute));
        }
        let order = layout.order();
        let height = view.height();
        match order {
            ChannelOrder::Rgb => {
                for y in 0..height {
                    let row = view
                        .row_as_mut::<[f32; 3]>(y)
                        .map_err_at(ConvertError::from)?;
                    self.map_strip(row);
                }
            }
            ChannelOrder::Rgba => {
                for y in 0..height {
                    let row = view
                        .row_as_mut::<[f32; 4]>(y)
                        .map_err_at(ConvertError::from)?;
                    self.map_rgba_strip(row);
                }
            }
            _ => return Err(whereat::at!(ConvertError::UnsupportedRoute)),
        }
        Ok(())
    }
}

#[cfg(feature = "bt2446a")]
impl ToneMap for crate::Bt2446A {
    #[inline]
    fn map_rgb(&self, rgb: [f32; 3]) -> [f32; 3] {
        self.map_rgb_bt2020_peak_normalized(rgb)
    }

    #[inline]
    fn map_strip(&self, strip: &mut [[f32; 3]]) {
        self.map_strip_bt2020_peak_normalized(strip);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AgxLook, Bt2408, Bt2446B, Bt2446C, FilmicSpline, Mobius, ToneMapCurve};
    use zenpixels::Nits;

    fn synth_row_rgb(pixels: usize) -> alloc::vec::Vec<f32> {
        let mut row = alloc::vec::Vec::with_capacity(pixels * 3);
        for i in 0..pixels {
            let t = i as f32 / pixels as f32;
            row.push(t * 4.0);
            row.push((1.0 - t) * 3.5);
            row.push(t * t * 2.0);
        }
        row
    }

    fn synth_row_rgba(pixels: usize) -> alloc::vec::Vec<f32> {
        let mut row = alloc::vec::Vec::with_capacity(pixels * 4);
        for i in 0..pixels {
            let t = i as f32 / pixels as f32;
            row.push(t * 4.0);
            row.push((1.0 - t) * 3.5);
            row.push(t * t * 2.0);
            row.push(0.25 + 0.5 * t);
        }
        row
    }

    #[test]
    fn all_curves_bit_exact_across_strip_row_into_and_rgba() {
        let p1000 = Nits::new_positive_or_panic(1000.0);
        let p203 = Nits::new_positive_or_panic(203.0);
        let curves: alloc::vec::Vec<(&'static str, alloc::boxed::Box<dyn ToneMap>)> = alloc::vec![
            ("Narkowicz", alloc::boxed::Box::new(ToneMapCurve::Narkowicz)),
            (
                "HableFilmic",
                alloc::boxed::Box::new(ToneMapCurve::HableFilmic),
            ),
            ("AcesAp1", alloc::boxed::Box::new(ToneMapCurve::AcesAp1)),
            (
                "AgxDefault",
                alloc::boxed::Box::new(ToneMapCurve::Agx(AgxLook::Default)),
            ),
            (
                "AgxPunchy",
                alloc::boxed::Box::new(ToneMapCurve::Agx(AgxLook::Punchy)),
            ),
            (
                "AgxGolden",
                alloc::boxed::Box::new(ToneMapCurve::Agx(AgxLook::Golden)),
            ),
            ("Clamp", alloc::boxed::Box::new(ToneMapCurve::Clamp)),
            ("Mobius", alloc::boxed::Box::new(Mobius::new(4.0, 0.30))),
            (
                "Bt2408Yrgb",
                alloc::boxed::Box::new(Bt2408::new(p1000, p203))
            ),
            (
                "Bt2408MaxRgb",
                alloc::boxed::Box::new(Bt2408::max_rgb(p1000, p203)),
            ),
            (
                "Bt2408Ictcp",
                alloc::boxed::Box::new(Bt2408::ictcp(p1000, p203)),
            ),
            (
                "Bt2408Rgb",
                alloc::boxed::Box::new(Bt2408::rgb(p1000, p203))
            ),
            ("Bt2446B", alloc::boxed::Box::new(Bt2446B::new(p1000, p203))),
            ("Bt2446C", alloc::boxed::Box::new(Bt2446C::new(p1000, p203))),
            (
                "FilmicSpline",
                alloc::boxed::Box::new(FilmicSpline::for_hdr_peak(p1000)),
            ),
        ];

        for &n in &[1_usize, 7, 17, 257] {
            let src_rgb = synth_row_rgb(n);
            let src_rgba = synth_row_rgba(n);

            for (name, tm) in &curves {
                let mut via_row = src_rgb.clone();
                tm.map_row(&mut via_row, 3);

                let mut via_into = alloc::vec![0.0_f32; src_rgb.len()];
                tm.map_into(&src_rgb, &mut via_into, 3);
                assert_eq!(
                    via_row
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<alloc::vec::Vec<_>>(),
                    via_into
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<alloc::vec::Vec<_>>(),
                    "{name} n={n}: map_row vs map_into bit mismatch"
                );

                let mut via_rgba = src_rgba.clone();
                tm.map_row(&mut via_rgba, 4);
                for i in 0..n {
                    for c in 0..3 {
                        assert_eq!(
                            via_rgba[i * 4 + c].to_bits(),
                            via_row[i * 3 + c].to_bits(),
                            "{name} n={n} px={i} ch={c}: RGBA vs RGB bit mismatch"
                        );
                    }
                    assert_eq!(
                        via_rgba[i * 4 + 3].to_bits(),
                        src_rgba[i * 4 + 3].to_bits(),
                        "{name} n={n} px={i}: alpha modified"
                    );
                }

                // Single-pixel map_rgb bit parity check
                for i in 0..n {
                    let px = tm.map_rgb([src_rgb[i * 3], src_rgb[i * 3 + 1], src_rgb[i * 3 + 2]]);
                    for c in 0..3 {
                        assert_eq!(
                            px[c].to_bits(),
                            via_row[i * 3 + c].to_bits(),
                            "{name} n={n} px={i} ch={c}: map_rgb={} vs map_strip={}",
                            px[c],
                            via_row[i * 3 + c]
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "channels must be 3 or 4")]
    fn map_row_rejects_bad_channels() {
        let mut row = [0.5_f32; 4];
        ToneMapCurve::Clamp.map_row(&mut row, 2);
    }

    #[test]
    #[should_panic(expected = "not a multiple of channels")]
    fn map_row_rejects_unaligned_length() {
        let mut row = [0.5_f32; 5];
        ToneMapCurve::Clamp.map_row(&mut row, 3);
    }

    #[test]
    #[should_panic(expected = "length mismatch")]
    fn map_into_rejects_mismatched_lengths() {
        let src = [0.5_f32; 6];
        let mut dst = [0.0_f32; 3];
        ToneMapCurve::Clamp.map_into(&src, &mut dst, 3);
    }

    #[test]
    fn map_view_mut_strided_cropped_rgb_and_rgba_bit_exact() {
        use zenpixels::{PixelBuf, PixelFormat, PixelRect};

        let tm = Bt2408::ictcp(
            Nits::new_positive_or_panic(1000.0),
            Nits::new_positive_or_panic(203.0),
        );

        // RGB 6×4 buffer, crop a 4×2 sub-rectangle at (1, 1) to exercise real row stride > width.
        let mut rgb_buf = PixelBuf::new_raw_zeroed(6, 4, PixelFormat::RGBF32_LINEAR).unwrap();
        {
            let mut v = rgb_buf.as_view_mut();
            for y in 0..4 {
                let row = v.row_as_mut::<[f32; 3]>(y).unwrap();
                for (x, px) in row.iter_mut().enumerate() {
                    *px = [0.1 + x as f32 * 0.12, 0.05 + y as f32 * 0.2, 0.3];
                }
            }
        }
        let orig_corner = rgb_buf.as_view().row_as::<[f32; 3]>(0).unwrap()[0];
        let mut expected_row1 = rgb_buf.as_view().row_as::<[f32; 3]>(1).unwrap()[1..5].to_vec();
        tm.map_strip(&mut expected_row1);

        {
            let mut sub = rgb_buf.crop_view_mut(PixelRect::new(1, 1, 4, 2)).unwrap();
            tm.map_view_mut(&mut sub).unwrap();
        }
        // Outside crop untouched:
        assert_eq!(
            rgb_buf.as_view().row_as::<[f32; 3]>(0).unwrap()[0],
            orig_corner
        );
        // Inside crop bit-exact with map_strip:
        let mapped_row1 = &rgb_buf.as_view().row_as::<[f32; 3]>(1).unwrap()[1..5];
        for (a, b) in mapped_row1.iter().zip(&expected_row1) {
            for c in 0..3 {
                assert_eq!(a[c].to_bits(), b[c].to_bits());
            }
        }

        // RGBA 4×2 preserves alpha bit-for-bit.
        let mut rgba_buf = PixelBuf::new_raw_zeroed(4, 2, PixelFormat::RGBAF32_LINEAR).unwrap();
        {
            let mut v = rgba_buf.as_view_mut();
            for y in 0..2 {
                let row = v.row_as_mut::<[f32; 4]>(y).unwrap();
                for (x, px) in row.iter_mut().enumerate() {
                    *px = [0.4, 0.2, 0.8, 0.25 + x as f32 * 0.15];
                }
            }
        }
        tm.map_view_mut(&mut rgba_buf.as_view_mut()).unwrap();
        for y in 0..2 {
            let row = rgba_buf.as_view().row_as::<[f32; 4]>(y).unwrap();
            for (x, px) in row.iter().enumerate() {
                assert_eq!(px[3].to_bits(), (0.25 + x as f32 * 0.15_f32).to_bits());
                assert!(px[0] > 0.0 && px[0] <= 1.0);
            }
        }
    }

    #[test]
    fn map_view_mut_rejects_nonlinear_and_premultiplied_views() {
        use zenpixels::{PixelBuf, PixelFormat};

        let tm = ToneMapCurve::Narkowicz;

        let mut srgb = PixelBuf::new_raw_zeroed(4, 2, PixelFormat::RGB8_SRGB).unwrap();
        assert_eq!(
            *tm.map_view_mut(&mut srgb.as_view_mut())
                .unwrap_err()
                .error(),
            ConvertError::UnsupportedRoute
        );

        let mut pq = PixelBuf::new_raw_zeroed(4, 2, PixelFormat::RGB16_BT2100_PQ).unwrap();
        assert_eq!(
            *tm.map_view_mut(&mut pq.as_view_mut()).unwrap_err().error(),
            ConvertError::UnsupportedRoute
        );

        let mut premul = PixelBuf::new_raw_zeroed(
            4,
            2,
            PixelFormat::RGBAF32_LINEAR
                .with_alpha(AlphaMode::Premultiplied)
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            *tm.map_view_mut(&mut premul.as_view_mut())
                .unwrap_err()
                .error(),
            ConvertError::UnsupportedRoute
        );
    }

    #[cfg(feature = "bt2446a")]
    #[test]
    fn bt2446a_reexport_implements_tonemap_bit_exact() {
        use zenpixels::{PixelBuf, PixelFormat};

        let tm = crate::Bt2446A::with_peaks(
            Nits::new_positive_or_panic(1000.0),
            Nits::new_positive_or_panic(100.0),
        );
        let _managed: crate::Bt2446APipelineManaged = crate::Bt2446A::pipeline_managed();

        let src = [[0.0_f32, 0.0, 0.0], [0.2, 0.4, 0.6], [1.0, 1.0, 1.0]];
        let mut via_tonemap = src;
        tm.map_strip(&mut via_tonemap);
        let mut via_inherent = src;
        tm.map_strip_bt2020_peak_normalized(&mut via_inherent);
        assert_eq!(
            via_tonemap.map(|p| p.map(f32::to_bits)),
            via_inherent.map(|p| p.map(f32::to_bits))
        );
        for (input, out) in src.iter().zip(&via_tonemap) {
            assert_eq!(tm.map_rgb(*input).map(f32::to_bits), out.map(f32::to_bits));
        }

        let mut buf = PixelBuf::new_raw_zeroed(3, 1, PixelFormat::RGBF32_LINEAR).unwrap();
        buf.as_view_mut()
            .row_as_mut::<[f32; 3]>(0)
            .unwrap()
            .copy_from_slice(&src);
        tm.map_view_mut(&mut buf.as_view_mut()).unwrap();
        let mapped = buf.as_view().row_as::<[f32; 3]>(0).unwrap();
        assert_eq!(
            [mapped[0], mapped[1], mapped[2]].map(|p| p.map(f32::to_bits)),
            via_tonemap.map(|p| p.map(f32::to_bits))
        );
    }
}
