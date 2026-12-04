//! Scalar runtime configuration for `zentone-neural` photofinishing models.
//!
//! Covers every published architecture setting and records explicit choices for
//! details left underspecified by the paper, so an evaluator can supply neutral
//! scalar metadata (`metadata.tsv` or flat `metadata.json`) alongside weights.

use core::fmt;
use std::fs;
use std::path::Path;

use whereat::prelude::*;

/// Errors returned when parsing or validating [`ModelConfig`] or [`LtmQuality`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConfigError {
    /// Filesystem I/O error reading optional metadata files.
    Io(String),
    /// Invalid or out-of-range scalar hyperparameter.
    InvalidValue {
        /// Parameter key or field name.
        key: String,
        /// Human-readable description.
        message: String,
    },
    /// Malformed metadata TSV or JSON syntax.
    Parse(String),
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "config I/O error: {msg}"),
            Self::InvalidValue { key, message } => write!(f, "invalid config `{key}`: {message}"),
            Self::Parse(msg) => write!(f, "config parse error: {msg}"),
        }
    }
}

impl std::error::Error for ConfigError {}

/// Execution quality / speed preset for the `D_LTM` guidance subnetwork (`G_guide`).
///
/// All modes use the caller's exact Style #0 weights with zero retraining and produce
/// 100% bit-exact output across thread counts (`1T == NT`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum LtmQuality {
    /// Exact full-resolution FP32 multi-scale `s4/s2/s1` guidance (default).
    #[default]
    Exact,
    /// Edge-adaptive sparse full-res `s1` (`T=0.02`) + affine pre-commuted `s4/s2` +
    /// INT8 VNNI guidance tails (~2x faster at 2K; imperceptible perceptual delta).
    Balanced,
    /// Native coarse `s4/s2` + half-resolution `s1` with INT8 VNNI tails and Fast Guided
    /// Filter edge-preserving upsampling (~2.6x faster and ~40% less RAM at 2K).
    Fast,
}

impl LtmQuality {
    /// Parse a CLI / metadata quality name (`exact`, `balanced`, `fast`).
    pub fn parse(name: &str) -> Result<Self, At<ConfigError>> {
        match name.trim().to_ascii_lowercase().as_str() {
            "exact" => Ok(Self::Exact),
            "balanced" => Ok(Self::Balanced),
            "fast" => Ok(Self::Fast),
            _ => Err(at!(ConfigError::InvalidValue {
                key: "ltm_quality".to_string(),
                message: format!("unknown quality '{name}' (expected: exact, balanced, fast)"),
            })),
        }
    }

    /// Canonical lowercase name for CLI / display.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Balanced => "balanced",
            Self::Fast => "fast",
        }
    }
}

impl fmt::Display for LtmQuality {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Input channel extraction for the multi-scale LTM guidance subnetwork (App. C.5 / Fig. 21).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum GuideInputChannel {
    /// Red channel `I_gain(R)` (labeled in Fig. 21).
    Red,
    /// Green channel `I_gain(G)`.
    Green,
    /// Blue channel `I_gain(B)`.
    Blue,
    /// ITU-R BT.709 luminance `0.2126 R + 0.7152 G + 0.0722 B` (mentioned in App. C.5 text).
    LumaBt709,
}

/// Reshape order of the `N_c * 5` channels output by `D_LTM`'s grid head.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum GridReshapeOrder {
    /// Raw channels are `18 W'`, then `18 A`, `18 B`, `18 C`, `18 G` (Style #0 reference order).
    WabcgChannelMajor,
    /// Channels laid out as `(5, D, H_g, W_g)` where outer axis is `(A, B, C, G, W')`.
    AbcgwChannelMajor,
    /// Channels laid out as `(D, 5, H_g, W_g)` where inner axis is `(A, B, C, G, W')`.
    DepthMajorDx5,
}

/// Which channels of the LTM grid head receive `Softplus` activation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum LtmSoftplusMode {
    /// All 5 channels `(A, B, C, G, W')` receive `Softplus` (App. C.5 / Fig. 21 literal).
    All5,
    /// Only `(A, B, C, G)` receive `Softplus`; `W'` stays linear before slicing + sigmoid.
    AbcgOnly,
}

/// Concatenation order of the three guidance scale branches `(x1, x1/2, x1/4)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum GuideConcatOrder {
    /// `[x1/4, x1/2, x1]` (evaluation reference order: `s4, s2, s1`).
    S4S2S1,
    /// `[x1, x1/2, x1/4]`.
    S1S2S4,
    /// `[x1/2, x1, x1/4]`.
    S2S1S4,
}

/// Coordinate order for the 2D CbCr histogram and chroma LuT.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum LutAxisOrder {
    /// `(Cb, Cr)` order.
    CbCr,
    /// `(Cr, Cb)` order.
    CrCb,
}

/// Coordinate range of the identity positional meshgrid `H_pos` in `D_chroma`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum HposRange {
    /// `[-1.0, 1.0]`.
    Neg1To1,
    /// `[-0.5, 0.5]`.
    NegHalfToHalf,
}

/// Padding mode for 2D convolutions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum PadMode {
    /// Reflection padding (mirror without repeating edge).
    Reflect,
    /// Zero padding.
    Zero,
}

/// Scalar hyperparameters controlling inference behavior.
///
/// Construct with [`ModelConfig::default`] (or [`ModelConfig::load_optional_from_dir`])
/// and customize via fluent `with_*` setters.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ModelConfig {
    pub(crate) leaky_relu_slope: f32,
    pub(crate) gn_eps: f32,
    pub(crate) ca_gn_groups: usize,
    pub(crate) resize_align_corners: bool,
    pub(crate) grid_sample_align_corners: bool,
    pub(crate) grid_sample_padding_border: bool,
    pub(crate) ltm_guide_input: GuideInputChannel,
    pub(crate) ltm_guide_concat_order: GuideConcatOrder,
    pub(crate) ltm_grid_reshape: GridReshapeOrder,
    pub(crate) ltm_softplus_channels: LtmSoftplusMode,
    pub(crate) ltm_softplus_beta: f32,
    pub(crate) ltm_softplus_threshold: f32,
    pub(crate) ltm_grid_size: usize,
    pub(crate) ltm_grid_input_size: usize,
    pub(crate) tm_clamp_eps: f32,
    pub(crate) tm_denom_eps: f32,
    pub(crate) hist_bins: usize,
    pub(crate) hist_sigma: f32,
    pub(crate) hist_eps: f32,
    pub(crate) lut_axis_order: LutAxisOrder,
    pub(crate) hpos_range: HposRange,
    pub(crate) chroma_luma_conv1_pad: PadMode,
    pub(crate) ltm_quality: LtmQuality,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            leaky_relu_slope: 0.01,
            gn_eps: 1e-5,
            ca_gn_groups: 4,
            resize_align_corners: true,
            grid_sample_align_corners: true,
            grid_sample_padding_border: true,
            ltm_guide_input: GuideInputChannel::Red,
            ltm_guide_concat_order: GuideConcatOrder::S4S2S1,
            ltm_grid_reshape: GridReshapeOrder::WabcgChannelMajor,
            ltm_softplus_channels: LtmSoftplusMode::All5,
            ltm_softplus_beta: 1.0,
            ltm_softplus_threshold: 20.0,
            ltm_grid_size: 64,
            ltm_grid_input_size: 384,
            tm_clamp_eps: 1e-8,
            tm_denom_eps: 1e-8,
            hist_bins: 24,
            hist_sigma: 0.075,
            hist_eps: 1e-8,
            lut_axis_order: LutAxisOrder::CbCr,
            hpos_range: HposRange::NegHalfToHalf,
            chroma_luma_conv1_pad: PadMode::Zero,
            ltm_quality: LtmQuality::Exact,
        }
    }
}

impl ModelConfig {
    /// Active `D_LTM` quality / speed mode.
    #[must_use]
    pub const fn ltm_quality(&self) -> LtmQuality {
        self.ltm_quality
    }

    /// Spatial size `N_g` of the LTM coefficient grid (default `64`).
    #[must_use]
    pub const fn ltm_grid_size(&self) -> usize {
        self.ltm_grid_size
    }

    /// Resize target for the LTM grid-prediction subnetwork (default `384`).
    #[must_use]
    pub const fn ltm_grid_input_size(&self) -> usize {
        self.ltm_grid_input_size
    }

    /// Whether bilinear resizing uses `align_corners`.
    #[must_use]
    pub const fn resize_align_corners(&self) -> bool {
        self.resize_align_corners
    }

    /// `LeakyReLU` negative slope (default `0.01`).
    #[must_use]
    pub const fn leaky_relu_slope(&self) -> f32 {
        self.leaky_relu_slope
    }

    /// `GroupNorm` numerical epsilon (default `1e-5`).
    #[must_use]
    pub const fn gn_eps(&self) -> f32 {
        self.gn_eps
    }

    /// Number of groups for `GroupNorm` inside Coordinate Attention blocks.
    #[must_use]
    pub const fn ca_gn_groups(&self) -> usize {
        self.ca_gn_groups
    }

    /// Number of bins `N_h` in the differentiable CbCr histogram / 2D LuT (default `24`).
    #[must_use]
    pub const fn hist_bins(&self) -> usize {
        self.hist_bins
    }

    /// Set the `D_LTM` quality / speed mode (`Exact`, `Balanced`, or `Fast`).
    #[must_use]
    pub const fn with_ltm_quality(mut self, quality: LtmQuality) -> Self {
        self.ltm_quality = quality;
        self
    }

    /// Set the `D_LTM` spatial grid size `N_g` (default `64`).
    #[must_use]
    pub const fn with_ltm_grid_size(mut self, size: usize) -> Self {
        self.ltm_grid_size = size;
        self
    }

    /// Set the `D_LTM` grid-predictor input resize target (default `384`).
    #[must_use]
    pub const fn with_ltm_grid_input_size(mut self, size: usize) -> Self {
        self.ltm_grid_input_size = size;
        self
    }

    /// Set `align_corners` for bilinear resizing (default `true`).
    #[must_use]
    pub const fn with_resize_align_corners(mut self, align: bool) -> Self {
        self.resize_align_corners = align;
        self
    }

    /// Set `align_corners` for trilinear LTM grid slicing and 2D LuT lookup (default `true`).
    #[must_use]
    pub const fn with_grid_sample_align_corners(mut self, align: bool) -> Self {
        self.grid_sample_align_corners = align;
        self
    }

    /// Set border clamping (`true`) vs zero-padding (`false`) for grid sampling.
    #[must_use]
    pub const fn with_grid_sample_padding_border(mut self, border: bool) -> Self {
        self.grid_sample_padding_border = border;
        self
    }

    /// Set `LeakyReLU` negative slope (default `0.01`).
    #[must_use]
    pub const fn with_leaky_relu_slope(mut self, slope: f32) -> Self {
        self.leaky_relu_slope = slope;
        self
    }

    /// Set `GroupNorm` numerical epsilon (default `1e-5`).
    #[must_use]
    pub const fn with_gn_eps(mut self, eps: f32) -> Self {
        self.gn_eps = eps;
        self
    }

    /// Set number of groups for Coordinate Attention `GroupNorm` (default `4`).
    #[must_use]
    pub const fn with_ca_gn_groups(mut self, groups: usize) -> Self {
        self.ca_gn_groups = groups;
        self
    }

    /// Set single-channel extraction for `D_LTM` guidance.
    #[must_use]
    pub const fn with_ltm_guide_input(mut self, channel: GuideInputChannel) -> Self {
        self.ltm_guide_input = channel;
        self
    }

    /// Set scale concatenation order for `D_LTM` multi-scale guidance fusion.
    #[must_use]
    pub const fn with_ltm_guide_concat_order(mut self, order: GuideConcatOrder) -> Self {
        self.ltm_guide_concat_order = order;
        self
    }

    /// Set channel reshape order for `D_LTM` grid prediction output.
    #[must_use]
    pub const fn with_ltm_grid_reshape(mut self, order: GridReshapeOrder) -> Self {
        self.ltm_grid_reshape = order;
        self
    }

    /// Set `Softplus` channel mode for `D_LTM` grid output.
    #[must_use]
    pub const fn with_ltm_softplus_channels(mut self, mode: LtmSoftplusMode) -> Self {
        self.ltm_softplus_channels = mode;
        self
    }

    /// Set `Softplus` beta and linear threshold parameters.
    #[must_use]
    pub const fn with_ltm_softplus_params(mut self, beta: f32, threshold: f32) -> Self {
        self.ltm_softplus_beta = beta;
        self.ltm_softplus_threshold = threshold;
        self
    }

    /// Set optional clamp and denominator epsilons for `f_TM`.
    #[must_use]
    pub const fn with_tm_epsilons(mut self, clamp_eps: f32, denom_eps: f32) -> Self {
        self.tm_clamp_eps = clamp_eps;
        self.tm_denom_eps = denom_eps;
        self
    }

    /// Set CbCr histogram bin count, softness `sigma`, and normalization epsilon.
    #[must_use]
    pub const fn with_histogram_params(mut self, bins: usize, sigma: f32, eps: f32) -> Self {
        self.hist_bins = bins;
        self.hist_sigma = sigma;
        self.hist_eps = eps;
        self
    }

    /// Set axis order for CbCr histogram and 2D LuT lookup.
    #[must_use]
    pub const fn with_lut_axis_order(mut self, order: LutAxisOrder) -> Self {
        self.lut_axis_order = order;
        self
    }

    /// Set value range for `H_pos` meshgrid in `D_chroma`.
    #[must_use]
    pub const fn with_hpos_range(mut self, range: HposRange) -> Self {
        self.hpos_range = range;
        self
    }

    /// Set padding mode for the second 3x3 conv in `D_chroma` luminance guidance.
    #[must_use]
    pub const fn with_chroma_luma_conv1_pad(mut self, pad: PadMode) -> Self {
        self.chroma_luma_conv1_pad = pad;
        self
    }

    /// Load optional metadata overrides from `metadata.tsv` or `metadata.json` in `dir`.
    ///
    /// If neither file exists, returns `ModelConfig::default()`.
    pub fn load_optional_from_dir(dir: &Path) -> Result<Self, At<ConfigError>> {
        let mut cfg = Self::default();
        let tsv_path = dir.join("metadata.tsv");
        if tsv_path.is_file() {
            let text = fs::read_to_string(&tsv_path).map_err(|e| {
                at!(ConfigError::Io(format!(
                    "failed reading {}: {e}",
                    tsv_path.display()
                )))
            })?;
            cfg.apply_tsv(&text).at()?;
        }
        let json_path = dir.join("metadata.json");
        if json_path.is_file() {
            let text = fs::read_to_string(&json_path).map_err(|e| {
                at!(ConfigError::Io(format!(
                    "failed reading {}: {e}",
                    json_path.display()
                )))
            })?;
            cfg.apply_flat_json(&text).at()?;
        }
        cfg.validate().at()?;
        Ok(cfg)
    }

    /// Validate scalar hyperparameters for finiteness and valid ranges.
    pub fn validate(&self) -> Result<(), At<ConfigError>> {
        let bad = |key: &str, msg: &str| {
            Err(at!(ConfigError::InvalidValue {
                key: key.to_string(),
                message: msg.to_string(),
            }))
        };
        if !self.leaky_relu_slope.is_finite() {
            return bad("leaky_relu_slope", "must be finite");
        }
        if !self.gn_eps.is_finite() || self.gn_eps < 0.0 {
            return bad("gn_eps", "must be finite and >= 0");
        }
        if self.ca_gn_groups == 0 {
            return bad("ca_gn_groups", "must be >= 1");
        }
        if !self.ltm_softplus_beta.is_finite() || self.ltm_softplus_beta <= 0.0 {
            return bad("ltm_softplus_beta", "must be finite and > 0");
        }
        if !self.ltm_softplus_threshold.is_finite() {
            return bad("ltm_softplus_threshold", "must be finite");
        }
        if self.ltm_grid_size == 0 || self.ltm_grid_input_size == 0 {
            return bad(
                "ltm_grid_size",
                "ltm_grid_size and ltm_grid_input_size must be >= 1",
            );
        }
        if !self.tm_clamp_eps.is_finite() || self.tm_clamp_eps < 0.0 || self.tm_clamp_eps >= 0.5 {
            return bad("tm_clamp_eps", "must be finite in [0, 0.5)");
        }
        if !self.tm_denom_eps.is_finite() || self.tm_denom_eps < 0.0 {
            return bad("tm_denom_eps", "must be finite and >= 0");
        }
        if self.hist_bins < 2 {
            return bad("hist_bins", "must be >= 2");
        }
        if !self.hist_sigma.is_finite() || self.hist_sigma <= 0.0 {
            return bad("hist_sigma", "must be finite and > 0");
        }
        if !self.hist_eps.is_finite() || self.hist_eps < 0.0 {
            return bad("hist_eps", "must be finite and >= 0");
        }
        Ok(())
    }

    /// Parse `key<TAB>value` lines and apply known scalar settings.
    pub fn apply_tsv(&mut self, text: &str) -> Result<(), At<ConfigError>> {
        for (line_idx, raw_line) in text.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((key, val)) = line.split_once('\t') else {
                return Err(at!(ConfigError::Parse(format!(
                    "metadata.tsv line {}: expected 'key<TAB>value'",
                    line_idx + 1
                ))));
            };
            let k = key.trim();
            let v = val.trim();
            if line_idx == 0 && k.eq_ignore_ascii_case("key") && v.eq_ignore_ascii_case("value") {
                continue;
            }
            self.apply_kv(k, v).at()?;
        }
        Ok(())
    }

    /// Parse a flat JSON object `{"key": value, ...}` without external JSON crates.
    pub fn apply_flat_json(&mut self, text: &str) -> Result<(), At<ConfigError>> {
        let trimmed = text.trim();
        let body = trimmed
            .strip_prefix('{')
            .and_then(|s| s.strip_suffix('}'))
            .ok_or_else(|| {
                at!(ConfigError::Parse(
                    "metadata.json must be a flat JSON object".to_string()
                ))
            })?;
        for entry in split_top_level_commas(body) {
            let entry = entry.trim();
            if entry.is_empty() {
                continue;
            }
            let Some((raw_k, raw_v)) = entry.split_once(':') else {
                return Err(at!(ConfigError::Parse(format!(
                    "metadata.json invalid entry: '{entry}'"
                ))));
            };
            let k = unquote(raw_k.trim()).at()?;
            let v = raw_v.trim();
            let v_clean = if v.starts_with('"') && v.ends_with('"') {
                unquote(v).at()?
            } else {
                v.to_string()
            };
            self.apply_kv(&k, &v_clean).at()?;
        }
        Ok(())
    }

    fn apply_kv(&mut self, key: &str, val: &str) -> Result<(), At<ConfigError>> {
        let invalid = |k: &str, v: &str| {
            Err(at!(ConfigError::InvalidValue {
                key: k.to_string(),
                message: format!("unsupported value '{v}'"),
            }))
        };
        match key {
            "leaky_relu_slope" => self.leaky_relu_slope = parse_f32(key, val).at()?,
            "gn_eps" => self.gn_eps = parse_f32(key, val).at()?,
            "ca_gn_groups" => self.ca_gn_groups = parse_usize(key, val).at()?,
            "resize_align_corners" => self.resize_align_corners = parse_bool(key, val).at()?,
            "grid_sample_align_corners" => {
                self.grid_sample_align_corners = parse_bool(key, val).at()?
            }
            "grid_sample_padding_mode" => {
                self.grid_sample_padding_border = match val.to_ascii_lowercase().as_str() {
                    "border" => true,
                    "zeros" | "zero" => false,
                    _ => return invalid(key, val),
                };
            }
            "ltm_guide_input" => {
                self.ltm_guide_input = match val.to_ascii_lowercase().as_str() {
                    "r" | "red" => GuideInputChannel::Red,
                    "g" | "green" => GuideInputChannel::Green,
                    "b" | "blue" => GuideInputChannel::Blue,
                    "y" | "luma" | "luma_bt709" => GuideInputChannel::LumaBt709,
                    _ => return invalid(key, val),
                };
            }
            "ltm_guide_concat_order" => {
                self.ltm_guide_concat_order = match val.to_ascii_lowercase().as_str() {
                    "s4_s2_s1" => GuideConcatOrder::S4S2S1,
                    "s1_s2_s4" => GuideConcatOrder::S1S2S4,
                    "s2_s1_s4" => GuideConcatOrder::S2S1S4,
                    _ => return invalid(key, val),
                };
            }
            "ltm_grid_reshape" => {
                self.ltm_grid_reshape = match val.to_ascii_lowercase().as_str() {
                    "wabcg" | "wabcg_channel_major" => GridReshapeOrder::WabcgChannelMajor,
                    "5xd" | "channel_major" | "(5, d, h, w)" | "5,d,h,w" => {
                        GridReshapeOrder::AbcgwChannelMajor
                    }
                    "dx5" | "depth_major" | "(d, 5, h, w)" | "d,5,h,w" => {
                        GridReshapeOrder::DepthMajorDx5
                    }
                    _ => return invalid(key, val),
                };
            }
            "ltm_softplus_channels" => {
                self.ltm_softplus_channels = match val.to_ascii_lowercase().as_str() {
                    "all_5" | "all5" | "all" => LtmSoftplusMode::All5,
                    "abcg_only" | "abcg" => LtmSoftplusMode::AbcgOnly,
                    _ => return invalid(key, val),
                };
            }
            "ltm_softplus_beta" => self.ltm_softplus_beta = parse_f32(key, val).at()?,
            "ltm_softplus_threshold" => self.ltm_softplus_threshold = parse_f32(key, val).at()?,
            "ltm_grid_size" => self.ltm_grid_size = parse_usize(key, val).at()?,
            "ltm_grid_input_size" => self.ltm_grid_input_size = parse_usize(key, val).at()?,
            "ltm_quality" => self.ltm_quality = LtmQuality::parse(val).at()?,
            "tm_clamp_eps" => self.tm_clamp_eps = parse_f32(key, val).at()?,
            "tm_denom_eps" => self.tm_denom_eps = parse_f32(key, val).at()?,
            "hist_bins" => self.hist_bins = parse_usize(key, val).at()?,
            "hist_sigma" => self.hist_sigma = parse_f32(key, val).at()?,
            "hist_eps" => self.hist_eps = parse_f32(key, val).at()?,
            "lut_axis_order" => {
                self.lut_axis_order = match val.to_ascii_lowercase().as_str() {
                    "cb_cr" | "cbcr" => LutAxisOrder::CbCr,
                    "cr_cb" | "crcb" => LutAxisOrder::CrCb,
                    _ => return invalid(key, val),
                };
            }
            "hpos_range" => {
                self.hpos_range = match val.to_ascii_lowercase().as_str() {
                    "[-1, 1]" | "neg1_to_1" | "-1..1" => HposRange::Neg1To1,
                    "[-0.5, 0.5]" | "neg_half_to_half" | "-0.5..0.5" => HposRange::NegHalfToHalf,
                    _ => return invalid(key, val),
                };
            }
            "chroma_luma_conv1_pad" => {
                self.chroma_luma_conv1_pad = match val.to_ascii_lowercase().as_str() {
                    "zero" | "zeros" => PadMode::Zero,
                    "reflect" | "reflection" => PadMode::Reflect,
                    _ => return invalid(key, val),
                };
            }
            _ => {
                // Unknown neutral metadata keys are ignored for forwards compatibility.
            }
        }
        Ok(())
    }
}

fn parse_f32(key: &str, val: &str) -> Result<f32, At<ConfigError>> {
    val.parse::<f32>().map_err(|e| {
        at!(ConfigError::InvalidValue {
            key: key.to_string(),
            message: format!("invalid f32 '{val}': {e}"),
        })
    })
}

fn parse_usize(key: &str, val: &str) -> Result<usize, At<ConfigError>> {
    val.parse::<usize>().map_err(|e| {
        at!(ConfigError::InvalidValue {
            key: key.to_string(),
            message: format!("invalid usize '{val}': {e}"),
        })
    })
}

fn parse_bool(key: &str, val: &str) -> Result<bool, At<ConfigError>> {
    match val.to_ascii_lowercase().as_str() {
        "true" | "1" => Ok(true),
        "false" | "0" => Ok(false),
        _ => Err(at!(ConfigError::InvalidValue {
            key: key.to_string(),
            message: format!("invalid bool '{val}'"),
        })),
    }
}

fn unquote(s: &str) -> Result<String, At<ConfigError>> {
    let inner = s
        .strip_prefix('"')
        .and_then(|x| x.strip_suffix('"'))
        .ok_or_else(|| {
            at!(ConfigError::Parse(format!(
                "expected quoted JSON string, got '{s}'"
            )))
        })?;
    Ok(inner.to_string())
}

fn split_top_level_commas(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut in_quotes = false;
    let mut depth = 0usize;
    let mut start = 0usize;
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' if in_quotes => {
                i += 2;
                continue;
            }
            b'"' => in_quotes = !in_quotes,
            b'[' | b'{' if !in_quotes => depth += 1,
            b']' | b'}' if !in_quotes => depth = depth.saturating_sub(1),
            b',' if !in_quotes && depth == 0 => {
                parts.push(&s[start..i]);
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    if start <= s.len() {
        parts.push(&s[start..]);
    }
    parts
}
