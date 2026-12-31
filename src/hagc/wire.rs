//! Binary parser and serializer for SMPTE ST 2094-50:2026 metadata payloads
//! and ICC.1 `headroomAdaptiveGainCurveType` (`'hagc'`) tags.

use alloc::vec::Vec;
use whereat::{At, at};
use zenpixels::DiffuseWhite;

use super::rwtmo::build_rwtmo_alternates;
use super::{
    Alternate, Chromaticities, ComponentMixing, ControlPoint, Error, GainCurve,
    ICC_HAGC_TYPE_SIGNATURE, MAX_ALTERNATE_IMAGES, Metadata,
};

impl Metadata {
    /// Parse raw SMPTE ST 2094-50:2026 metadata bytes (starting at the General
    /// Information byte, i.e., byte 12 of an ICC `'hagc'` tag).
    ///
    /// Follows Annex C parser rules:
    /// - Trailing bytes are ignored (C.2.1).
    /// - Out-of-range fixed-point fields are clamped per C.3.
    /// - Declared alternate counts `5..=7` are clamped to `4` (C.2.3 / C.3.4).
    /// - Non-zero reserved bits (including mixing byte bits 0..5 for types 0–2)
    ///   are rejected (C.2.4).
    pub fn from_st2094_50_bytes(bytes: &[u8]) -> Result<Self, At<Error>> {
        let mut r = Reader::new(bytes);
        let gen_info = r.u8()?;
        let _app_version = (gen_info >> 5) & 0x07;
        let min_app_version = (gen_info >> 2) & 0x07;
        let gen_reserved = gen_info & 0x03;
        if min_app_version > 0 {
            return Err(at!(Error::UnsupportedVersion(min_app_version)));
        }
        if gen_reserved != 0 {
            return Err(at!(Error::NonZeroReservedBits));
        }

        let flags = r.u8()?;
        let custom_ref_white = (flags >> 7) & 1 != 0;
        let tone_map_enabled = (flags >> 6) & 1 != 0;
        if (flags & 0x3F) != 0 {
            return Err(at!(Error::NonZeroReservedBits));
        }

        let hdr_reference_white = if custom_ref_white {
            let raw = r.u16()?;
            let nits = raw.clamp(1, 50_000) as f32 / 5.0;
            DiffuseWhite::new(nits).ok_or_else(|| at!(Error::InvalidReferenceWhite))?
        } else {
            DiffuseWhite::BT2408
        };

        if !tone_map_enabled {
            return Ok(Self {
                hdr_reference_white,
                has_custom_reference_white: custom_ref_white,
                tone_map_enabled: false,
                baseline_hdr_headroom: 0.0,
                use_reference_white_tone_mapping: false,
                chromaticities: Chromaticities::Bt2020,
                alternates: Vec::new(),
            });
        }

        let baseline_raw = r.u16()?;
        let baseline_hdr_headroom = baseline_raw.min(60_000) as f32 / 10_000.0;

        let hdr_flags = r.u8()?;
        let rwtm_flag = (hdr_flags >> 7) & 1 != 0;
        // ST 2094-50 C.2.3 / C.3.4: clamp 3-bit alternate count to min(raw, 4).
        let num_alts = (((hdr_flags >> 4) & 0x07) as usize).min(MAX_ALTERNATE_IMAGES);
        let chrom_mode = (hdr_flags >> 2) & 0x03;
        let common_mixing = (hdr_flags >> 1) & 1 != 0;
        let common_curve = hdr_flags & 1 != 0;

        if rwtm_flag {
            if (hdr_flags & 0x7F) != 0 {
                return Err(at!(Error::NonZeroReservedBits));
            }
            let alternates = build_rwtmo_alternates(baseline_hdr_headroom);
            return Ok(Self {
                hdr_reference_white,
                has_custom_reference_white: custom_ref_white,
                tone_map_enabled: true,
                baseline_hdr_headroom,
                use_reference_white_tone_mapping: true,
                chromaticities: Chromaticities::Bt2020,
                alternates,
            });
        }

        let chromaticities = match chrom_mode {
            0 => Chromaticities::Bt709,
            1 => Chromaticities::DisplayP3,
            2 => Chromaticities::Bt2020,
            3 => {
                let mut coords = [0.0f32; 8];
                for c in &mut coords {
                    *c = r.u16()?.min(50_000) as f32 / 50_000.0;
                }
                let custom = Chromaticities::Custom(coords);
                custom.validate()?;
                custom
            }
            _ => unreachable!(),
        };

        let mut alternates: Vec<Alternate> = Vec::with_capacity(num_alts);
        let mut first_mixing: Option<ComponentMixing> = None;
        let mut first_xs: Option<Vec<f32>> = None;
        let mut first_pchip = false;

        for a in 0..num_alts {
            let alt_headroom = r.u16()?.min(60_000) as f32 / 10_000.0;
            if alt_headroom == baseline_hdr_headroom {
                return Err(at!(Error::InvalidHeadroom));
            }
            if a > 0 && alt_headroom <= alternates[a - 1].hdr_headroom {
                return Err(at!(Error::InvalidHeadroom));
            }

            let mixing = if a == 0 || !common_mixing {
                let mix_byte = r.u8()?;
                let mix_type = (mix_byte >> 6) & 0x03;
                let coeff_flags = mix_byte & 0x3F;
                let m = match mix_type {
                    0 => {
                        // ST 2094-50 C.2.4: reserved bits must be zero for types 0..=2.
                        if coeff_flags != 0 {
                            return Err(at!(Error::NonZeroReservedBits));
                        }
                        ComponentMixing::max_rgb()
                    }
                    1 => {
                        if coeff_flags != 0 {
                            return Err(at!(Error::NonZeroReservedBits));
                        }
                        ComponentMixing::per_component()
                    }
                    2 => {
                        if coeff_flags != 0 {
                            return Err(at!(Error::NonZeroReservedBits));
                        }
                        ComponentMixing::max_and_mean()
                    }
                    3 => {
                        let mut coeffs = [0.0f32; 6];
                        for (idx, c) in coeffs.iter_mut().enumerate() {
                            let bit = 5 - idx;
                            if (coeff_flags >> bit) & 1 != 0 {
                                *c = r.u16()?.min(50_000) as f32 / 50_000.0;
                            }
                        }
                        ComponentMixing::custom(
                            coeffs[0], coeffs[1], coeffs[2], coeffs[3], coeffs[4], coeffs[5],
                        )?
                    }
                    _ => unreachable!(),
                };
                if a == 0 {
                    first_mixing = Some(m);
                }
                m
            } else {
                first_mixing.ok_or_else(|| at!(Error::InvalidComponentMixing))?
            };

            let (xs, pchip) = if a == 0 || !common_curve {
                let curve_byte = r.u8()?;
                let last_idx = ((curve_byte >> 3) & 0x1F) as usize;
                let pchip_flag = (curve_byte >> 2) & 1 != 0;
                if (curve_byte & 0x03) != 0 {
                    return Err(at!(Error::NonZeroReservedBits));
                }
                let count = last_idx + 1;
                let mut xs = Vec::with_capacity(count);
                for _ in 0..count {
                    xs.push(r.u16()?.min(64_000) as f32 / 1_000.0);
                }
                if a == 0 {
                    first_xs = Some(xs.clone());
                    first_pchip = pchip_flag;
                }
                (xs, pchip_flag)
            } else {
                (
                    first_xs
                        .clone()
                        .ok_or_else(|| at!(Error::InvalidControlPointCount(0)))?,
                    first_pchip,
                )
            };

            let sign = if baseline_hdr_headroom < alt_headroom {
                1.0f32
            } else {
                -1.0f32
            };
            let count = xs.len();
            let mut ys = Vec::with_capacity(count);
            for _ in 0..count {
                ys.push(sign * (r.u16()?.min(60_000) as f32 / 10_000.0));
            }

            let curve = if pchip {
                let pairs: Vec<(f32, f32)> = xs.into_iter().zip(ys).collect();
                GainCurve::from_pchip_points(&pairs)?
            } else {
                let mut pts = Vec::with_capacity(count);
                for (x, y) in xs.into_iter().zip(ys) {
                    let theta = r.u16()?.clamp(1, 35_999) as f32;
                    let angle = (theta - 18_000.0) * (core::f32::consts::PI / 36_000.0);
                    let m = libm::tanf(angle);
                    pts.push(ControlPoint { x, y, m });
                }
                GainCurve::new(pts)?
            };

            alternates.push(Alternate {
                hdr_headroom: alt_headroom,
                mixing,
                curve,
            });
        }

        Self::validate_parts(baseline_hdr_headroom, chromaticities, &alternates)?;
        Ok(Self {
            hdr_reference_white,
            has_custom_reference_white: custom_ref_white,
            tone_map_enabled: true,
            baseline_hdr_headroom,
            use_reference_white_tone_mapping: false,
            chromaticities,
            alternates,
        })
    }

    /// Serialize to raw SMPTE ST 2094-50:2026 metadata bytes.
    ///
    /// Re-encodes floating-point parameters into SMPTE ST 2094-50 fixed-point
    /// wire precision (`1/10_000` stop for headrooms and gains, `1/1_000` for X,
    /// `1/50_000` for chromaticities and mixing weights, `1/5` cd/m² for
    /// reference white, `1/100` deg for explicit slope angles). Curves built via
    /// [`GainCurve::from_pchip_points`] or parsed with the PCHIP flag set keep
    /// the PCHIP flag enabled and omit explicit slope angles.
    ///
    /// # Errors
    /// Returns an error if the metadata cannot be faithfully represented in the
    /// wire format:
    /// - [`Error::UnrepresentableGainSign`] if any control point `y` has the
    ///   opposite sign from `(alt.hdr_headroom - baseline_hdr_headroom)`
    /// - [`Error::QuantizationCollision`] if baseline and alternate headrooms
    ///   (or adjacent alternates) collide after `1/10_000`-stop rounding, or if
    ///   adjacent control points collapse onto the same `1/1_000` quantized `x`
    ///   with different quantized `y`
    /// - [`Error::InvalidChromaticities`] if custom chromaticities become
    ///   degenerate after `1/50_000` rounding
    /// - [`Error::InvalidComponentMixing`] if all custom mixing weights round to `0`
    pub fn to_st2094_50_bytes(&self) -> Result<Vec<u8>, At<Error>> {
        let mut out = Vec::new();
        // Byte 0: app_version=0, min_app_version=0, reserved=0.
        out.push(0u8);
        // Byte 1: custom_ref_white | tone_map_enabled.
        let mut flags = 0u8;
        if self.has_custom_reference_white {
            flags |= 1 << 7;
        }
        if self.tone_map_enabled {
            flags |= 1 << 6;
        }
        out.push(flags);

        if self.has_custom_reference_white {
            let raw =
                libm::roundf(self.hdr_reference_white.nits() * 5.0).clamp(1.0, 50_000.0) as u16;
            out.extend_from_slice(&raw.to_be_bytes());
        }

        if !self.tone_map_enabled {
            return Ok(out);
        }

        let base_raw =
            libm::roundf(self.baseline_hdr_headroom * 10_000.0).clamp(0.0, 60_000.0) as u16;
        out.extend_from_slice(&base_raw.to_be_bytes());

        if self.use_reference_white_tone_mapping {
            out.push(1u8 << 7);
            return Ok(out);
        }

        if self.alternates.len() > MAX_ALTERNATE_IMAGES {
            return Err(at!(Error::TooManyAlternates(self.alternates.len())));
        }

        // Validate and quantize custom chromaticities before emitting any bytes.
        let custom_chrom_raw = if let Chromaticities::Custom(coords) = self.chromaticities {
            self.chromaticities.validate()?;
            let mut raw_coords = [0u16; 8];
            let mut quant_coords = [0.0f32; 8];
            for (k, &c) in coords.iter().enumerate() {
                let raw = libm::roundf(c * 50_000.0).clamp(0.0, 50_000.0) as u16;
                raw_coords[k] = raw;
                quant_coords[k] = raw as f32 / 50_000.0;
            }
            // Re-validate post-quantization so serialized bytes always re-parse.
            Chromaticities::Custom(quant_coords).validate()?;
            Some(raw_coords)
        } else {
            None
        };

        struct PreparedAlt {
            alt_raw: u16,
            mix_header: u8,
            mix_coeffs: [u16; 6],
            pchip: bool,
            raw_xs: Vec<u16>,
            raw_ys: Vec<u16>,
            thetas: Vec<u16>,
        }

        let mut prepared = Vec::with_capacity(self.alternates.len());
        let mut prev_alt_raw: Option<u16> = None;
        for (a_idx, alt) in self.alternates.iter().enumerate() {
            let alt_raw = libm::roundf(alt.hdr_headroom * 10_000.0).clamp(0.0, 60_000.0) as u16;
            if alt_raw == base_raw {
                return Err(at!(Error::QuantizationCollision));
            }
            if let Some(prev) = prev_alt_raw
                && alt_raw <= prev
            {
                return Err(at!(Error::QuantizationCollision));
            }
            prev_alt_raw = Some(alt_raw);

            // Wire sign is fixed by `base_raw < alt_raw` (C.3.6). Reject opposite-sign Y.
            let expect_non_negative = base_raw < alt_raw;
            let pts = alt.curve.points();
            for (p_idx, p) in pts.iter().enumerate() {
                if expect_non_negative && p.y < 0.0 || !expect_non_negative && p.y > 0.0 {
                    return Err(at!(Error::UnrepresentableGainSign {
                        alternate: a_idx,
                        index: p_idx,
                    }));
                }
            }

            let (mix_header, mix_coeffs) = match alt.mixing.mixing_type() {
                0 => (0u8 << 6, [0u16; 6]),
                1 => (1u8 << 6, [0u16; 6]),
                2 => (2u8 << 6, [0u16; 6]),
                3 => {
                    let coeffs = alt.mixing.raw_weights();
                    let max_c = coeffs.iter().copied().fold(0.0f32, f32::max);
                    if max_c <= 0.0 {
                        return Err(at!(Error::InvalidComponentMixing));
                    }
                    let scale = 50_000.0 / max_c;
                    let mut raw_coeffs = [0u16; 6];
                    let mut mask = 0u8;
                    for (idx, &v) in coeffs.iter().enumerate() {
                        let q = libm::roundf(v * scale).clamp(0.0, 50_000.0) as u16;
                        if q > 0 {
                            mask |= 1u8 << (5 - idx);
                            raw_coeffs[idx] = q;
                        }
                    }
                    if mask == 0 {
                        return Err(at!(Error::InvalidComponentMixing));
                    }
                    ((3u8 << 6) | mask, raw_coeffs)
                }
                _ => unreachable!(),
            };

            let pchip = alt.curve.is_pchip();
            let mut raw_xs = Vec::with_capacity(pts.len());
            let mut raw_ys = Vec::with_capacity(pts.len());
            for p in pts {
                let raw_x = libm::roundf(p.x * 1_000.0).clamp(0.0, 64_000.0) as u16;
                let raw_y = libm::roundf(p.y.abs() * 10_000.0).clamp(0.0, 60_000.0) as u16;
                if let (Some(&px), Some(&py)) = (raw_xs.last(), raw_ys.last())
                    && (raw_x < px || (raw_x == px && raw_y != py))
                {
                    return Err(at!(Error::QuantizationCollision));
                }
                raw_xs.push(raw_x);
                raw_ys.push(raw_y);
            }
            let mut thetas = Vec::new();
            if !pchip {
                thetas.reserve(pts.len());
                for p in pts {
                    let theta = libm::roundf(
                        libm::atanf(p.m) * (36_000.0 / core::f32::consts::PI) + 18_000.0,
                    )
                    .clamp(1.0, 35_999.0) as u16;
                    thetas.push(theta);
                }
            }
            prepared.push(PreparedAlt {
                alt_raw,
                mix_header,
                mix_coeffs,
                pchip,
                raw_xs,
                raw_ys,
                thetas,
            });
        }

        // Set wire compression flags when >= 2 alternates share mixing or curve X/PCHIP.
        let common_mixing = prepared.len() > 1
            && prepared[1..].iter().all(|a| {
                a.mix_header == prepared[0].mix_header && a.mix_coeffs == prepared[0].mix_coeffs
            });
        let common_curve = prepared.len() > 1
            && prepared[1..]
                .iter()
                .all(|a| a.pchip == prepared[0].pchip && a.raw_xs == prepared[0].raw_xs);

        let num_alts = prepared.len() as u8;
        let hdr_flags = (num_alts << 4)
            | (self.chromaticities.mode_bits() << 2)
            | ((common_mixing as u8) << 1)
            | (common_curve as u8);
        out.push(hdr_flags);

        if let Some(raw_coords) = custom_chrom_raw {
            for raw in raw_coords {
                out.extend_from_slice(&raw.to_be_bytes());
            }
        }

        for (a_idx, alt) in prepared.iter().enumerate() {
            out.extend_from_slice(&alt.alt_raw.to_be_bytes());

            if a_idx == 0 || !common_mixing {
                out.push(alt.mix_header);
                if (alt.mix_header >> 6) == 3 {
                    let mask = alt.mix_header & 0x3F;
                    for (idx, &q) in alt.mix_coeffs.iter().enumerate() {
                        if (mask >> (5 - idx)) & 1 != 0 {
                            out.extend_from_slice(&q.to_be_bytes());
                        }
                    }
                }
            }

            if a_idx == 0 || !common_curve {
                let last_idx = (alt.raw_xs.len() - 1).min(31) as u8;
                let curve_byte = (last_idx << 3) | ((alt.pchip as u8) << 2);
                out.push(curve_byte);
                for &raw_x in &alt.raw_xs {
                    out.extend_from_slice(&raw_x.to_be_bytes());
                }
            }

            for &raw_y in &alt.raw_ys {
                out.extend_from_slice(&raw_y.to_be_bytes());
            }
            for &theta in &alt.thetas {
                out.extend_from_slice(&theta.to_be_bytes());
            }
        }

        Ok(out)
    }

    /// Parse a full ICC `headroomAdaptiveGainCurveType` (`'hagc'`) tag payload
    /// (starting with `'hagc'`, 4 zero bytes, 4-byte ST 2094-50 length).
    pub fn from_icc_hagc_tag(bytes: &[u8]) -> Result<Self, At<Error>> {
        if bytes.len() < 12 {
            return Err(at!(Error::UnexpectedEof));
        }
        if bytes[0..4] != ICC_HAGC_TYPE_SIGNATURE || bytes[4..8] != [0, 0, 0, 0] {
            return Err(at!(Error::InvalidHeader));
        }
        let payload_len = u32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        let payload = bytes
            .get(12..12usize.saturating_add(payload_len))
            .ok_or_else(|| at!(Error::UnexpectedEof))?;
        Self::from_st2094_50_bytes(payload)
    }

    /// Serialize to a full 4-byte-padded ICC `headroomAdaptiveGainCurveType`
    /// (`'hagc'`) tag payload (ICC.1 §7.1.2 / HAGC Amendment Table 1).
    pub fn to_icc_hagc_tag(&self) -> Result<Vec<u8>, At<Error>> {
        let payload = self.to_st2094_50_bytes()?;
        let mut out = Vec::with_capacity(12 + ((payload.len() + 3) & !3));
        out.extend_from_slice(&ICC_HAGC_TYPE_SIGNATURE);
        out.extend_from_slice(&[0u8; 4]);
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        out.extend_from_slice(&payload);
        while out.len() % 4 != 0 {
            out.push(0);
        }
        Ok(out)
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn u8(&mut self) -> Result<u8, At<Error>> {
        let b = *self
            .buf
            .get(self.pos)
            .ok_or_else(|| at!(Error::UnexpectedEof))?;
        self.pos += 1;
        Ok(b)
    }

    fn u16(&mut self) -> Result<u16, At<Error>> {
        let slice = self
            .buf
            .get(self.pos..self.pos + 2)
            .ok_or_else(|| at!(Error::UnexpectedEof))?;
        self.pos += 2;
        Ok(u16::from_be_bytes([slice[0], slice[1]]))
    }
}
