//! Zero-retraining modular style controls, built-in look presets, and standard `.cube`
//! 3D LUT support layered cleanly over the modular neural photofinishing stages
//! (`D_gain -> D_GTM -> D_LTM -> D_chroma 2D LuT -> D_gamma`).
//!
//! When [`StyleControls::default()`] is used, [`StyleControls::is_identity`] returns `true`
//! and the photofinishing pipeline takes its unmodified, 0-bit-exact Style #0 path.

use core::fmt;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use whereat::prelude::*;

use crate::RGB_CHANNELS;
use crate::nn::Tensor;

/// Errors returned when validating [`StyleControls`] or parsing a `.cube` 3D LUT.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum StyleError {
    /// Invalid scalar control value (non-finite or out of range).
    InvalidControl {
        /// Control parameter name.
        name: &'static str,
        /// Human-readable reason.
        reason: String,
    },
    /// Unknown look preset name.
    UnknownPreset(String),
    /// Filesystem I/O error reading a `.cube` LUT file.
    Io(String),
    /// Malformed or unsupported `.cube` 3D LUT file.
    InvalidCubeLut(String),
}

impl fmt::Display for StyleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidControl { name, reason } => {
                write!(f, "invalid style control `{name}`: {reason}")
            }
            Self::UnknownPreset(name) => write!(
                f,
                "unknown look preset `{name}` (valid: style0, natural, vivid, warm-film, cool-cinema, monochrome, high-key, low-key)"
            ),
            Self::Io(msg) => write!(f, "failed to read `.cube` LUT: {msg}"),
            Self::InvalidCubeLut(msg) => write!(f, "invalid `.cube` 3D LUT: {msg}"),
        }
    }
}

impl std::error::Error for StyleError {}

/// Zero-retraining look presets composed cleanly into the modular photofinishing stages.
///
/// Every preset preserves learned local tone-mapping (`D_LTM`) while modulating
/// exposure, local contrast blend, the `24x24` CbCr chroma LUT, and display gamma at
/// effectively zero extra compute cost.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum LookPreset {
    /// Exact Style #0 checkpoint output (identity — zero modification).
    #[default]
    Style0,
    /// Faithful documentary look: gentler local contrast and neutral color.
    Natural,
    /// Punchy look: richer chroma and higher local contrast.
    Vivid,
    /// Warm film stock look: gentle amber highlight bias and soft shadow roll-off.
    WarmFilm,
    /// Cinematic split-tone: subtle teal shadows, warm highlights, deeper gamma.
    CoolCinema,
    /// Monochrome B&W: rich learned local tone-mapping contrast with zero chroma.
    Monochrome,
    /// Bright, airy high-key exposure (+0.35 EV, lifted midtones).
    HighKey,
    /// Moody, deep-shadow low-key exposure (-0.35 EV, higher micro-contrast).
    LowKey,
}

impl LookPreset {
    /// All built-in look presets in canonical order.
    pub const ALL: &'static [LookPreset] = &[
        Self::Style0,
        Self::Natural,
        Self::Vivid,
        Self::WarmFilm,
        Self::CoolCinema,
        Self::Monochrome,
        Self::HighKey,
        Self::LowKey,
    ];

    /// Canonical CLI/config name for this preset.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Style0 => "style0",
            Self::Natural => "natural",
            Self::Vivid => "vivid",
            Self::WarmFilm => "warm-film",
            Self::CoolCinema => "cool-cinema",
            Self::Monochrome => "monochrome",
            Self::HighKey => "high-key",
            Self::LowKey => "low-key",
        }
    }

    /// Parse a look preset name (case-insensitive; `-` and `_` interchangeable).
    pub fn parse(name: &str) -> Result<Self, At<StyleError>> {
        let norm = name.trim().to_ascii_lowercase().replace('_', "-");
        match norm.as_str() {
            "style0" | "default" | "reference" => Ok(Self::Style0),
            "natural" | "neutral" | "documentary" => Ok(Self::Natural),
            "vivid" | "punchy" | "vibrant" => Ok(Self::Vivid),
            "warm-film" | "film" | "warm" | "portra" => Ok(Self::WarmFilm),
            "cool-cinema" | "cinema" | "cinematic" | "teal-orange" => Ok(Self::CoolCinema),
            "monochrome" | "mono" | "bw" | "black-and-white" => Ok(Self::Monochrome),
            "high-key" | "highkey" | "bright" => Ok(Self::HighKey),
            "low-key" | "lowkey" | "moody" => Ok(Self::LowKey),
            _ => Err(at!(StyleError::UnknownPreset(name.to_string()))),
        }
    }

    pub(crate) fn effective_params(self) -> PresetParams {
        match self {
            Self::Style0 => PresetParams::IDENTITY,
            Self::Natural => PresetParams {
                exposure_ev: 0.0,
                ltm_strength: 0.75,
                chroma_strength: 0.35,
                saturation: 0.96,
                warmth: 0.0,
                tint: 0.0,
                split_teal_amber: 0.0,
                gamma_scale: 1.0,
                monochrome: false,
            },
            Self::Vivid => PresetParams {
                exposure_ev: 0.05,
                ltm_strength: 1.15,
                chroma_strength: 1.35,
                saturation: 1.14,
                warmth: 0.04,
                tint: 0.0,
                split_teal_amber: 0.0,
                gamma_scale: 1.02,
                monochrome: false,
            },
            Self::WarmFilm => PresetParams {
                exposure_ev: 0.08,
                ltm_strength: 0.90,
                chroma_strength: 0.85,
                saturation: 0.96,
                warmth: 0.22,
                tint: 0.04,
                split_teal_amber: 0.08,
                gamma_scale: 0.96,
                monochrome: false,
            },
            Self::CoolCinema => PresetParams {
                exposure_ev: -0.10,
                ltm_strength: 1.12,
                chroma_strength: 0.90,
                saturation: 0.95,
                warmth: -0.08,
                tint: -0.02,
                split_teal_amber: 0.28,
                gamma_scale: 1.05,
                monochrome: false,
            },
            Self::Monochrome => PresetParams {
                exposure_ev: 0.0,
                ltm_strength: 1.20,
                chroma_strength: 0.0,
                saturation: 0.0,
                warmth: 0.0,
                tint: 0.0,
                split_teal_amber: 0.0,
                gamma_scale: 1.04,
                monochrome: true,
            },
            Self::HighKey => PresetParams {
                exposure_ev: 0.35,
                ltm_strength: 0.80,
                chroma_strength: 0.80,
                saturation: 0.95,
                warmth: 0.05,
                tint: 0.0,
                split_teal_amber: 0.0,
                gamma_scale: 0.92,
                monochrome: false,
            },
            Self::LowKey => PresetParams {
                exposure_ev: -0.35,
                ltm_strength: 1.22,
                chroma_strength: 0.90,
                saturation: 0.92,
                warmth: -0.04,
                tint: 0.0,
                split_teal_amber: 0.10,
                gamma_scale: 1.08,
                monochrome: false,
            },
        }
    }
}

impl fmt::Display for LookPreset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct PresetParams {
    pub(crate) exposure_ev: f32,
    pub(crate) ltm_strength: f32,
    pub(crate) chroma_strength: f32,
    pub(crate) saturation: f32,
    pub(crate) warmth: f32,
    pub(crate) tint: f32,
    pub(crate) split_teal_amber: f32,
    pub(crate) gamma_scale: f32,
    pub(crate) monochrome: bool,
}

impl PresetParams {
    const IDENTITY: Self = Self {
        exposure_ev: 0.0,
        ltm_strength: 1.0,
        chroma_strength: 1.0,
        saturation: 1.0,
        warmth: 0.0,
        tint: 0.0,
        split_teal_amber: 0.0,
        gamma_scale: 1.0,
        monochrome: false,
    };
}

/// Standard `.cube` 3D LUT applied with tetrahedral interpolation.
///
/// Table layout follows the `.cube` specification: `size^3` RGB entries indexed with
/// red fastest, green middle, blue slowest (`((b * size + g) * size + r) * 3`).
#[derive(Debug, Clone, PartialEq)]
pub struct CubeLut3d {
    title: Option<String>,
    size: usize,
    domain_min: [f32; 3],
    domain_max: [f32; 3],
    table: Vec<f32>,
}

impl CubeLut3d {
    /// Maximum supported 3D LUT edge size (`65^3 * 3 = 823,875` floats ≈ 3.1 MiB).
    pub const MAX_SIZE: usize = 65;

    /// Construct a validated [`CubeLut3d`] from an in-memory red-fastest RGB table.
    pub fn from_rgb_table(
        size: usize,
        domain_min: [f32; 3],
        domain_max: [f32; 3],
        table: Vec<f32>,
    ) -> Result<Self, At<StyleError>> {
        if !(2..=Self::MAX_SIZE).contains(&size) {
            return Err(at!(StyleError::InvalidCubeLut(format!(
                "LUT_3D_SIZE {size} out of supported range 2..={}",
                Self::MAX_SIZE
            ))));
        }
        for ch in 0..3 {
            if !domain_min[ch].is_finite()
                || !domain_max[ch].is_finite()
                || domain_max[ch] <= domain_min[ch]
            {
                return Err(at!(StyleError::InvalidCubeLut(format!(
                    "invalid domain for channel {ch}: min={} max={}",
                    domain_min[ch], domain_max[ch]
                ))));
            }
        }
        let expected = size
            .checked_mul(size)
            .and_then(|n| n.checked_mul(size))
            .and_then(|n| n.checked_mul(RGB_CHANNELS))
            .ok_or_else(|| {
                at!(StyleError::InvalidCubeLut(
                    "LUT table size overflow".to_string()
                ))
            })?;
        if table.len() != expected {
            return Err(at!(StyleError::InvalidCubeLut(format!(
                "expected {expected} floats ({size}^3 RGB triplets), found {}",
                table.len()
            ))));
        }
        if let Some((idx, v)) = table.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(at!(StyleError::InvalidCubeLut(format!(
                "non-finite LUT entry {v} at index {idx}"
            ))));
        }
        Ok(Self {
            title: None,
            size,
            domain_min,
            domain_max,
            table,
        })
    }

    /// Parse a `.cube` 3D LUT from UTF-8 text.
    pub fn parse_str(text: &str) -> Result<Self, At<StyleError>> {
        let mut title = None;
        let mut size: Option<usize> = None;
        let mut domain_min = [0.0_f32; 3];
        let mut domain_max = [1.0_f32; 3];
        let mut table = Vec::new();

        for (line_idx, raw_line) in text.lines().enumerate() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            if let Some(rest) = line.strip_prefix("TITLE") {
                let t = rest.trim().trim_matches('"').trim();
                if !t.is_empty() {
                    title = Some(t.to_string());
                }
                continue;
            }
            if line.starts_with("LUT_1D_SIZE") {
                return Err(at!(StyleError::InvalidCubeLut(
                    "1D `.cube` LUTs are not supported; supply a 3D LUT (LUT_3D_SIZE)".to_string(),
                )));
            }
            if let Some(rest) = line.strip_prefix("LUT_3D_SIZE") {
                let n: usize = rest.trim().parse().map_err(|e| {
                    at!(StyleError::InvalidCubeLut(format!(
                        "line {}: bad LUT_3D_SIZE: {e}",
                        line_idx + 1
                    )))
                })?;
                size = Some(n);
                if (2..=Self::MAX_SIZE).contains(&n) {
                    table.reserve(n * n * n * RGB_CHANNELS);
                }
                continue;
            }
            if let Some(rest) = line.strip_prefix("DOMAIN_MIN") {
                domain_min = parse_triplet(rest, line_idx + 1, "DOMAIN_MIN").at()?;
                continue;
            }
            if let Some(rest) = line.strip_prefix("DOMAIN_MAX") {
                domain_max = parse_triplet(rest, line_idx + 1, "DOMAIN_MAX").at()?;
                continue;
            }
            // Ignore any other metadata headers (`LUT_3D_INPUT_RANGE`, etc.) only if non-numeric.
            let rgb = parse_triplet(line, line_idx + 1, "RGB triplet").at()?;
            table.extend_from_slice(&rgb);
        }

        let n = size.ok_or_else(|| {
            at!(StyleError::InvalidCubeLut(
                "missing required `LUT_3D_SIZE` header".to_string()
            ))
        })?;
        let mut lut = Self::from_rgb_table(n, domain_min, domain_max, table).at()?;
        lut.title = title;
        Ok(lut)
    }

    /// Load and validate a `.cube` 3D LUT from disk.
    pub fn load_file(path: &Path) -> Result<Self, At<StyleError>> {
        let text = fs::read_to_string(path)
            .map_err(|e| at!(StyleError::Io(format!("{}: {e}", path.display()))))?;
        Self::parse_str(&text).at()
    }

    /// Optional `TITLE` header from the `.cube` file.
    pub fn title(&self) -> Option<&str> {
        self.title.as_deref()
    }

    /// Grid edge length `N` (table contains `N^3` RGB triplets).
    pub fn size(&self) -> usize {
        self.size
    }

    /// Evaluate the 3D LUT at one `(r, g, b)` point using tetrahedral interpolation.
    #[inline]
    pub fn eval_tetrahedral(&self, r: f32, g: f32, b: f32) -> [f32; 3] {
        let n = self.size;
        let max_f = (n - 1) as f32;
        let rn = ((r - self.domain_min[0]) / (self.domain_max[0] - self.domain_min[0]))
            .clamp(0.0, 1.0)
            * max_f;
        let gn = ((g - self.domain_min[1]) / (self.domain_max[1] - self.domain_min[1]))
            .clamp(0.0, 1.0)
            * max_f;
        let bn = ((b - self.domain_min[2]) / (self.domain_max[2] - self.domain_min[2]))
            .clamp(0.0, 1.0)
            * max_f;

        let r0 = (rn as usize).min(n - 1);
        let g0 = (gn as usize).min(n - 1);
        let b0 = (bn as usize).min(n - 1);
        let r1 = (r0 + 1).min(n - 1);
        let g1 = (g0 + 1).min(n - 1);
        let b1 = (b0 + 1).min(n - 1);

        let fr = rn - r0 as f32;
        let fg = gn - g0 as f32;
        let fb = bn - b0 as f32;

        let idx = |ri: usize, gi: usize, bi: usize| -> usize { ((bi * n + gi) * n + ri) * 3 };
        let c000 = idx(r0, g0, b0);
        let c111 = idx(r1, g1, b1);

        // Select one of the 6 tetrahedra sharing the neutral (0,0,0) -> (1,1,1) diagonal.
        let (ca, cb, wa, wb, wc) = if fr >= fg {
            if fg >= fb {
                // fr >= fg >= fb: c000, c100, c110, c111
                (idx(r1, g0, b0), idx(r1, g1, b0), fr - fg, fg - fb, fb)
            } else if fr >= fb {
                // fr >= fb > fg: c000, c100, c101, c111
                (idx(r1, g0, b0), idx(r1, g0, b1), fr - fb, fb - fg, fg)
            } else {
                // fb > fr >= fg: c000, c001, c101, c111
                (idx(r0, g0, b1), idx(r1, g0, b1), fb - fr, fr - fg, fg)
            }
        } else if fb > fg {
            // fb > fg > fr: c000, c001, c011, c111
            (idx(r0, g0, b1), idx(r0, g1, b1), fb - fg, fg - fr, fr)
        } else if fb > fr {
            // fg >= fb > fr: c000, c010, c011, c111
            (idx(r0, g1, b0), idx(r0, g1, b1), fg - fb, fb - fr, fr)
        } else {
            // fg > fr >= fb: c000, c010, c110, c111
            (idx(r0, g1, b0), idx(r1, g1, b0), fg - fr, fr - fb, fb)
        };
        let w0 = 1.0 - wa - wb - wc;
        let t = &self.table;
        [
            (w0 * t[c000] + wa * t[ca] + wb * t[cb] + wc * t[c111]).clamp(0.0, 1.0),
            (w0 * t[c000 + 1] + wa * t[ca + 1] + wb * t[cb + 1] + wc * t[c111 + 1]).clamp(0.0, 1.0),
            (w0 * t[c000 + 2] + wa * t[ca + 2] + wb * t[cb + 2] + wc * t[c111 + 2]).clamp(0.0, 1.0),
        ]
    }
}

fn parse_triplet(s: &str, line_num: usize, label: &str) -> Result<[f32; 3], At<StyleError>> {
    let mut parts = s.split_whitespace();
    let mut out = [0.0_f32; 3];
    for slot in &mut out {
        let tok = parts.next().ok_or_else(|| {
            at!(StyleError::InvalidCubeLut(format!(
                "line {line_num}: incomplete {label}"
            )))
        })?;
        *slot = tok.parse::<f32>().map_err(|e| {
            at!(StyleError::InvalidCubeLut(format!(
                "line {line_num}: bad float in {label}: {e}"
            )))
        })?;
    }
    if parts.next().is_some() {
        return Err(at!(StyleError::InvalidCubeLut(format!(
            "line {line_num}: trailing tokens in {label}"
        ))));
    }
    Ok(out)
}

/// Zero-retraining modular style controls layered over the photofinishing pipeline.
///
/// Construct via [`StyleControls::default()`] (exact Style #0) or [`StyleControls::preset`]
/// and customize with builder methods.
#[derive(Debug, Clone, PartialEq)]
pub struct StyleControls {
    look: LookPreset,
    strength: f32,
    exposure_ev: f32,
    gain_override: Option<f32>,
    ltm_strength: f32,
    chroma_strength: f32,
    saturation: f32,
    warmth: f32,
    tint: f32,
    gamma_scale: f32,
    gamma_override: Option<f32>,
    cube_lut: Option<CubeLut3d>,
}

impl Default for StyleControls {
    fn default() -> Self {
        Self {
            look: LookPreset::Style0,
            strength: 1.0,
            exposure_ev: 0.0,
            gain_override: None,
            ltm_strength: 1.0,
            chroma_strength: 1.0,
            saturation: 1.0,
            warmth: 0.0,
            tint: 0.0,
            gamma_scale: 1.0,
            gamma_override: None,
            cube_lut: None,
        }
    }
}

impl StyleControls {
    /// Start from a built-in [`LookPreset`].
    pub fn preset(look: LookPreset) -> Self {
        Self {
            look,
            ..Self::default()
        }
    }

    /// Set the built-in look preset.
    pub fn with_look(mut self, look: LookPreset) -> Self {
        self.look = look;
        self
    }

    /// Set overall look strength (`0.0` = neutral linear->sRGB input, `1.0` = full look, up to `2.0`).
    pub fn with_strength(mut self, strength: f32) -> Self {
        self.strength = strength;
        self
    }

    /// Set additive exposure shift in stops (`-4.0..=4.0`, applied on top of `D_gain`).
    pub fn with_exposure_ev(mut self, exposure_ev: f32) -> Self {
        self.exposure_ev = exposure_ev;
        self
    }

    /// Override `D_gain` directly with a fixed linear multiplier (`0.0625..=16.0`).
    pub fn with_gain_override(mut self, gain: f32) -> Self {
        self.gain_override = Some(gain);
        self
    }

    /// Scale local tone-mapping strength (`0.0` = global `I_GTM` only, skips `D_LTM`; `1.0` = exact; up to `2.0`).
    pub fn with_ltm_strength(mut self, ltm_strength: f32) -> Self {
        self.ltm_strength = ltm_strength;
        self
    }

    /// Scale `D_chroma`'s learned residual 2D CbCr LUT (`0.0` = neutral BT.709 color, `1.0` = exact, up to `2.0`).
    pub fn with_chroma_strength(mut self, chroma_strength: f32) -> Self {
        self.chroma_strength = chroma_strength;
        self
    }

    /// Multiply chroma saturation directly inside the `24x24` CbCr LUT (`0.0` = monochrome, `1.0` = unchanged, up to `2.0`).
    pub fn with_saturation(mut self, saturation: f32) -> Self {
        self.saturation = saturation;
        self
    }

    /// Shift color temperature (`-1.0` cool blue .. `0.0` neutral .. `+1.0` warm amber) in the CbCr LUT.
    pub fn with_warmth(mut self, warmth: f32) -> Self {
        self.warmth = warmth;
        self
    }

    /// Shift green/magenta tint (`-1.0` green .. `0.0` neutral .. `+1.0` magenta) in the CbCr LUT.
    pub fn with_tint(mut self, tint: f32) -> Self {
        self.tint = tint;
        self
    }

    /// Scale predicted `D_gamma` (`0.5..=2.0`, default `1.0`).
    pub fn with_gamma_scale(mut self, gamma_scale: f32) -> Self {
        self.gamma_scale = gamma_scale;
        self
    }

    /// Override `D_gamma` directly (`1.0..=4.0`, e.g. `2.2`).
    pub fn with_gamma_override(mut self, gamma: f32) -> Self {
        self.gamma_override = Some(gamma);
        self
    }

    /// Attach a `.cube` 3D LUT applied in display sRGB space after `D_gamma`.
    pub fn with_cube_lut(mut self, lut: CubeLut3d) -> Self {
        self.cube_lut = Some(lut);
        self
    }

    /// Active look preset.
    pub fn look(&self) -> LookPreset {
        self.look
    }

    /// Overall look blend strength.
    pub fn strength(&self) -> f32 {
        self.strength
    }

    /// Returns `true` iff all controls are at exact Style #0 defaults (zero runtime overhead).
    pub fn is_identity(&self) -> bool {
        self.look == LookPreset::Style0
            && self.strength == 1.0
            && self.exposure_ev == 0.0
            && self.gain_override.is_none()
            && self.ltm_strength == 1.0
            && self.chroma_strength == 1.0
            && self.saturation == 1.0
            && self.warmth == 0.0
            && self.tint == 0.0
            && self.gamma_scale == 1.0
            && self.gamma_override.is_none()
            && self.cube_lut.is_none()
    }

    /// Validate all control ranges.
    pub fn validate(&self) -> Result<(), At<StyleError>> {
        let check = |name: &'static str, v: f32, lo: f32, hi: f32| -> Result<(), At<StyleError>> {
            if !v.is_finite() || v < lo || v > hi {
                return Err(at!(StyleError::InvalidControl {
                    name,
                    reason: format!("expected finite value in {lo}..={hi}, got {v}"),
                }));
            }
            Ok(())
        };
        check("strength", self.strength, 0.0, 2.0).at()?;
        check("exposure_ev", self.exposure_ev, -4.0, 4.0).at()?;
        if let Some(g) = self.gain_override {
            check("gain_override", g, 0.0625, 16.0).at()?;
        }
        check("ltm_strength", self.ltm_strength, 0.0, 2.0).at()?;
        check("chroma_strength", self.chroma_strength, 0.0, 2.0).at()?;
        check("saturation", self.saturation, 0.0, 2.0).at()?;
        check("warmth", self.warmth, -1.0, 1.0).at()?;
        check("tint", self.tint, -1.0, 1.0).at()?;
        check("gamma_scale", self.gamma_scale, 0.5, 2.0).at()?;
        if let Some(g) = self.gamma_override {
            check("gamma_override", g, 1.0, 4.0).at()?;
        }
        Ok(())
    }

    /// Resolve effective gain multiplier after preset + user exposure controls.
    pub(crate) fn resolve_gain(&self, predicted_gain: f32) -> f32 {
        let p = self.look.effective_params();
        let base = self.gain_override.unwrap_or(predicted_gain);
        let ev = p.exposure_ev + self.exposure_ev;
        if ev == 0.0 {
            base
        } else {
            (base * 2.0_f32.powf(ev)).clamp(0.0625, 16.0)
        }
    }

    /// Effective local tone-mapping strength (`0.0` skips `D_LTM` entirely).
    pub(crate) fn effective_ltm_strength(&self) -> f32 {
        let p = self.look.effective_params();
        (p.ltm_strength * self.ltm_strength).clamp(0.0, 2.0)
    }

    /// Resolve effective display gamma after preset + user gamma controls.
    pub(crate) fn resolve_gamma(&self, predicted_gamma: f32) -> f32 {
        if let Some(g) = self.gamma_override {
            return g;
        }
        let p = self.look.effective_params();
        let scale = p.gamma_scale * self.gamma_scale;
        if scale == 1.0 {
            predicted_gamma
        } else {
            (predicted_gamma * scale).clamp(1.0, 4.0)
        }
    }

    /// Compose preset + user chroma controls directly into the `24x24` CbCr LUT (`2 * 576` floats).
    pub(crate) fn modulate_chroma_lut(&self, hpos: &Tensor, lut: &mut Tensor) {
        let p = self.look.effective_params();
        let chroma_k = (p.chroma_strength * self.chroma_strength).clamp(0.0, 2.0);
        let sat = if p.monochrome {
            0.0
        } else {
            (p.saturation * self.saturation).clamp(0.0, 2.0)
        };
        let warmth = (p.warmth + self.warmth).clamp(-1.0, 1.0);
        let tint = (p.tint + self.tint).clamp(-1.0, 1.0);
        let split = p.split_teal_amber;

        if chroma_k == 1.0 && sat == 1.0 && warmth == 0.0 && tint == 0.0 && split == 0.0 {
            return;
        }

        let plane_len = lut.h * lut.w;
        debug_assert_eq!(lut.c, 2);
        debug_assert_eq!(hpos.c, 2);
        debug_assert_eq!(hpos.h * hpos.w, plane_len);

        let (cb_plane, cr_plane) = lut.data.split_at_mut(plane_len);
        let (h_cb, h_cr) = hpos.data.split_at(plane_len);

        for i in 0..plane_len {
            // 1. Scale learned Style #0 residual relative to identity `hpos`.
            let mut cb = h_cb[i] + chroma_k * (cb_plane[i] - h_cb[i]);
            let mut cr = h_cr[i] + chroma_k * (cr_plane[i] - h_cr[i]);

            // 2. Apply saturation around neutral (0, 0).
            cb *= sat;
            cr *= sat;

            if !p.monochrome {
                // 3. Temperature (warmth: -Cb, +Cr) and green/magenta tint (+Cb, +Cr).
                cb += -0.055 * warmth + 0.030 * tint;
                cr += 0.070 * warmth + 0.045 * tint;

                // 4. Optional teal-shadow / amber-highlight cinema split-tone along Cb-Cr diagonal:
                //    cool pixels (h_cb > h_cr) lean slightly teal; warm pixels lean warm amber.
                if split != 0.0 {
                    let warm_axis = (h_cr[i] - h_cb[i]).clamp(-0.5, 0.5);
                    cb += -0.035 * split * (0.25 + warm_axis);
                    cr += 0.045 * split * warm_axis;
                }
            }

            cb_plane[i] = cb.clamp(-0.5, 0.5);
            cr_plane[i] = cr.clamp(-0.5, 0.5);
        }
    }

    /// Optional `.cube` 3D LUT reference.
    pub(crate) fn cube_lut(&self) -> Option<&CubeLut3d> {
        self.cube_lut.as_ref()
    }
}

/// Blend `ltm_rgb` toward `gtm_rgb` in-place when `ltm_strength != 1.0`.
pub(crate) fn blend_ltm_with_gtm_parallel(
    ltm_rgb: &mut [f32],
    gtm_rgb: &[f32],
    ltm_strength: f32,
    threads: usize,
) {
    debug_assert_eq!(ltm_rgb.len(), gtm_rgb.len());
    let workers = threads.min(ltm_rgb.len().div_ceil(16_384)).max(1);
    if workers <= 1 {
        for (l, &g) in ltm_rgb.iter_mut().zip(gtm_rgb.iter()) {
            *l = (g + ltm_strength * (*l - g)).clamp(0.0, 1.0);
        }
        return;
    }
    let chunk_len = ltm_rgb.len().div_ceil(workers);
    crate::parallel::scope(|s| {
        for (lc, gc) in ltm_rgb.chunks_mut(chunk_len).zip(gtm_rgb.chunks(chunk_len)) {
            s.spawn(move || {
                for (l, &g) in lc.iter_mut().zip(gc.iter()) {
                    *l = (g + ltm_strength * (*l - g)).clamp(0.0, 1.0);
                }
            });
        }
    });
}

/// Apply a `.cube` 3D LUT in-place over strided HWC RGB rows (parallel, 1T == NT bit-exact).
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_cube_lut_rows_parallel(
    lut: &CubeLut3d,
    buf: &mut [f32],
    row_stride: usize,
    row_elems: usize,
    height: usize,
    threads: usize,
    should_cancel: &mut impl FnMut() -> bool,
) -> bool {
    let apply_row = |row: &mut [f32]| {
        let (pixels, _) = row[..row_elems].as_chunks_mut::<RGB_CHANNELS>();
        for px in pixels {
            let out = lut.eval_tetrahedral(px[0], px[1], px[2]);
            *px = out;
        }
    };

    if threads <= 1 || height < 32 {
        for y in 0..height {
            if (y & 63) == 0 && should_cancel() {
                return false;
            }
            apply_row(&mut buf[y * row_stride..y * row_stride + row_elems]);
        }
        return true;
    }

    let workers = threads.min(height).max(1);
    let rows_per = height.div_ceil(workers);
    let cancelled = AtomicBool::new(false);
    crate::parallel::scope(|s| {
        let mut chunks: Vec<&mut [f32]> = buf.chunks_mut(rows_per * row_stride).collect();
        let last = chunks.pop();
        for chunk in chunks {
            let cancel_ref = &cancelled;
            s.spawn(move || {
                for row in chunk.chunks_mut(row_stride) {
                    if cancel_ref.load(Ordering::Relaxed) {
                        return;
                    }
                    apply_row(row);
                }
            });
        }
        if let Some(chunk) = last {
            for (dy, row) in chunk.chunks_mut(row_stride).enumerate() {
                if (dy & 31) == 0 && (cancelled.load(Ordering::Relaxed) || should_cancel()) {
                    cancelled.store(true, Ordering::Relaxed);
                    return;
                }
                apply_row(row);
            }
        }
    });
    !cancelled.load(Ordering::Relaxed)
}

/// Blend finished display sRGB `out` against neutral `clamp(input_linear, 0, 1)^(1/2.2)`
/// when `strength != 1.0` (parallel across rows, 1T == NT bit-exact).
#[allow(clippy::too_many_arguments)]
pub(crate) fn blend_strength_with_linear_input_parallel(
    input_linear: &[f32],
    in_stride: usize,
    out_srgb: &mut [f32],
    out_stride: usize,
    row_elems: usize,
    height: usize,
    strength: f32,
    threads: usize,
) {
    const INV_SRGB_GAMMA: f32 = 1.0_f32 / 2.2_f32;
    let blend_row = |in_row: &[f32], out_row: &mut [f32]| {
        for (dst, &lin) in out_row[..row_elems]
            .iter_mut()
            .zip(in_row[..row_elems].iter())
        {
            let neutral = lin.clamp(0.0, 1.0).powf(INV_SRGB_GAMMA);
            *dst = (neutral + strength * (*dst - neutral)).clamp(0.0, 1.0);
        }
    };

    if threads <= 1 || height < 32 {
        for y in 0..height {
            blend_row(
                &input_linear[y * in_stride..y * in_stride + row_elems],
                &mut out_srgb[y * out_stride..y * out_stride + row_elems],
            );
        }
        return;
    }

    let workers = threads.min(height).max(1);
    let rows_per = height.div_ceil(workers);
    crate::parallel::scope(|s| {
        for (chunk_idx, out_chunk) in out_srgb.chunks_mut(rows_per * out_stride).enumerate() {
            let y0 = chunk_idx * rows_per;
            let rows = (height - y0).min(rows_per);
            let in_chunk = &input_linear[y0 * in_stride..(y0 + rows) * in_stride];
            s.spawn(move || {
                for dy in 0..rows {
                    blend_row(
                        &in_chunk[dy * in_stride..dy * in_stride + row_elems],
                        &mut out_chunk[dy * out_stride..dy * out_stride + row_elems],
                    );
                }
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preset_names_roundtrip_and_default_is_identity() {
        assert!(StyleControls::default().is_identity());
        assert!(StyleControls::default().validate().is_ok());
        for &p in LookPreset::ALL {
            let parsed = LookPreset::parse(p.as_str()).unwrap();
            assert_eq!(parsed, p);
        }
        assert!(LookPreset::parse("not-a-preset").is_err());
    }

    #[test]
    fn cube_lut_identity_and_nonlinear_tetrahedral_accuracy() {
        // Build a 5x5x5 identity .cube string.
        let n = 5usize;
        let mut text = String::from(
            "# test LUT\nTITLE \"Identity 5\"\nLUT_3D_SIZE 5\nDOMAIN_MIN 0.0 0.0 0.0\nDOMAIN_MAX 1.0 1.0 1.0\n",
        );
        for b in 0..n {
            for g in 0..n {
                for r in 0..n {
                    let rf = r as f32 / (n - 1) as f32;
                    let gf = g as f32 / (n - 1) as f32;
                    let bf = b as f32 / (n - 1) as f32;
                    text.push_str(&format!("{rf:.6} {gf:.6} {bf:.6}\n"));
                }
            }
        }
        let lut = CubeLut3d::parse_str(&text).unwrap();
        assert_eq!(lut.title(), Some("Identity 5"));
        assert_eq!(lut.size(), 5);
        for &(r, g, b) in &[
            (0.0, 0.0, 0.0),
            (0.37, 0.61, 0.19),
            (0.5, 0.5, 0.5),
            (0.91, 0.12, 0.77),
            (1.0, 1.0, 1.0),
        ] {
            let out = lut.eval_tetrahedral(r, g, b);
            assert!((out[0] - r).abs() < 1e-5);
            assert!((out[1] - g).abs() < 1e-5);
            assert!((out[2] - b).abs() < 1e-5);
        }

        // Reject 1D LUT and truncated tables.
        assert!(CubeLut3d::parse_str("LUT_1D_SIZE 32\n0 0 0\n").is_err());
        assert!(CubeLut3d::parse_str("LUT_3D_SIZE 2\n0 0 0\n").is_err());
    }

    #[test]
    fn monochrome_lut_zeroes_chroma_planes() {
        let mut hpos = Tensor::zeros(2, 4, 4);
        let mut lut = Tensor::zeros(2, 4, 4);
        for i in 0..16 {
            hpos.data[i] = -0.5 + (i as f32) / 15.0;
            hpos.data[16 + i] = 0.5 - (i as f32) / 15.0;
            lut.data[i] = hpos.data[i] * 0.9 + 0.05;
            lut.data[16 + i] = hpos.data[16 + i] * 0.8 - 0.03;
        }
        StyleControls::preset(LookPreset::Monochrome).modulate_chroma_lut(&hpos, &mut lut);
        assert!(lut.data.iter().all(|&v| v == 0.0));
    }
}
