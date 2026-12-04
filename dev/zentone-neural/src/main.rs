//! CLI entry point for `zentone-neural` (local tone-mapping and neural photofinishing).
//!
//! Contract:
//! ```text
//! zentone-neural render WIDTH HEIGHT GRID_WIDTH GRID_HEIGHT GRID_DEPTH
//! ```
//!
//! Reads exact little-endian `f32` tensors from stdin in order:
//! 1. gain-adjusted linear RGB `(HEIGHT, WIDTH, 3)`
//! 2. globally mapped linear RGB `(HEIGHT, WIDTH, 3)`
//! 3. guide `(HEIGHT, WIDTH)`, normalized to `[-1, 1]`
//! 4. grid `(GRID_DEPTH, GRID_HEIGHT, GRID_WIDTH, 5)` in `(A, B, C, G, W_pre_sigmoid)` order
//!
//! Writes only the output HWC `f32` linear RGB `(HEIGHT, WIDTH, 3)` to stdout.
//! All diagnostics are written to stderr.

use std::env;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::process::ExitCode;

use zentone_neural::checkpoint::ParameterStore;
use zentone_neural::config::{LtmQuality, ModelConfig};
use zentone_neural::ltm::{LtmModel, LtmWorkspace};
use zentone_neural::photofinish::{PhotofinishModel, PhotofinishWorkspace};
use zentone_neural::{
    CubeLut3d, LookPreset, NoPulse, RGB_CHANNELS, RenderDimensions, StyleControls, render_ltm,
};

fn parse_dim(arg: &str, name: &str) -> Result<usize, String> {
    let value = arg
        .parse::<usize>()
        .map_err(|e| format!("invalid {name} '{arg}': {e}"))?;
    if value == 0 {
        return Err(format!("{name} must be >= 1, got 0"));
    }
    Ok(value)
}

fn read_f32_tensor<R: Read>(reader: &mut R, count: usize, name: &str) -> Result<Vec<f32>, String> {
    let byte_len = count
        .checked_mul(4)
        .ok_or_else(|| format!("{name} byte length overflow for {count} f32 values"))?;
    let mut bytes = vec![0_u8; byte_len];
    reader
        .read_exact(&mut bytes)
        .map_err(|e| format!("failed reading {name} ({count} f32s / {byte_len} bytes): {e}"))?;

    let (chunks, remainder) = bytes.as_chunks::<4>();
    debug_assert!(remainder.is_empty());
    let mut out = Vec::with_capacity(count);
    for &chunk in chunks {
        out.push(f32::from_le_bytes(chunk));
    }
    Ok(out)
}

fn write_f32_tensor<W: Write>(writer: &mut W, data: &[f32]) -> Result<(), String> {
    // Stream in 64 KiB chunks so large 2K outputs never allocate an extra full-frame byte buffer.
    const CHUNK_FLOATS: usize = 16 * 1024;
    let mut buf = [0_u8; CHUNK_FLOATS * 4];
    for chunk in data.chunks(CHUNK_FLOATS) {
        let byte_len = chunk.len() * 4;
        for (i, &v) in chunk.iter().enumerate() {
            buf[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        writer
            .write_all(&buf[..byte_len])
            .map_err(|e| format!("failed writing output RGB tensor: {e}"))?;
    }
    writer
        .flush()
        .map_err(|e| format!("failed flushing stdout: {e}"))
}

fn run_render(args: &[String]) -> Result<(), String> {
    if args.len() != 5 {
        return Err(
            "usage: zentone-neural render WIDTH HEIGHT GRID_WIDTH GRID_HEIGHT GRID_DEPTH"
                .to_string(),
        );
    }

    let dims = RenderDimensions::new(
        parse_dim(&args[0], "WIDTH")?,
        parse_dim(&args[1], "HEIGHT")?,
        parse_dim(&args[2], "GRID_WIDTH")?,
        parse_dim(&args[3], "GRID_HEIGHT")?,
        parse_dim(&args[4], "GRID_DEPTH")?,
    )
    .map_err(|e| e.to_string())?;

    let rgb_len = dims.rgb_len().map_err(|e| e.to_string())?;
    let guide_len = dims.guide_len().map_err(|e| e.to_string())?;
    let grid_len = dims.grid_len().map_err(|e| e.to_string())?;

    let stdin = io::stdin();
    let mut reader = BufReader::new(stdin.lock());

    let gain_rgb = read_f32_tensor(&mut reader, rgb_len, "gain_rgb")?;
    let gtm_rgb = read_f32_tensor(&mut reader, rgb_len, "gtm_rgb")?;
    let guide = read_f32_tensor(&mut reader, guide_len, "guide")?;
    let grid = read_f32_tensor(&mut reader, grid_len, "grid")?;

    // Verify exact input framing: reject unexpected trailing bytes.
    let mut extra = [0_u8; 1];
    match reader.read(&mut extra) {
        Ok(0) => {}
        Ok(_) => {
            return Err(
                "unexpected trailing bytes on stdin after reading all four tensors".to_string(),
            );
        }
        Err(e) => return Err(format!("failed checking stdin EOF: {e}")),
    }

    let out_rgb =
        render_ltm(dims, &gain_rgb, &gtm_rgb, &guide, &grid).map_err(|e| e.to_string())?;

    let stdout = io::stdout();
    let mut writer = BufWriter::new(stdout.lock());
    write_f32_tensor(&mut writer, &out_rgb)
}

struct RunFlags {
    threads: usize,
    quality: Option<LtmQuality>,
    style: StyleControls,
}

fn parse_f32_flag(args: &[String], idx: usize, flag: &str, usage: &str) -> Result<f32, String> {
    let val = args
        .get(idx + 1)
        .ok_or_else(|| format!("missing value for {flag}\n{usage}"))?;
    val.parse::<f32>()
        .map_err(|e| format!("invalid {flag} '{val}': {e}"))
}

fn parse_optional_flags(
    args: &[String],
    allow_style: bool,
    usage: &str,
) -> Result<RunFlags, String> {
    let mut threads = 1_usize;
    let mut quality = None;
    let mut style = StyleControls::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--threads" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| format!("missing value for --threads\n{usage}"))?;
                threads = val
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --threads '{val}': {e}"))?;
                i += 2;
            }
            "--quality" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| format!("missing value for --quality\n{usage}"))?;
                quality = Some(LtmQuality::parse(val).map_err(|e| e.to_string())?);
                i += 2;
            }
            "--look" if allow_style => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| format!("missing value for --look\n{usage}"))?;
                let preset = LookPreset::parse(val).map_err(|e| e.to_string())?;
                style = style.with_look(preset);
                i += 2;
            }
            "--strength" if allow_style => {
                style = style.with_strength(parse_f32_flag(args, i, "--strength", usage)?);
                i += 2;
            }
            "--exposure-ev" if allow_style => {
                style = style.with_exposure_ev(parse_f32_flag(args, i, "--exposure-ev", usage)?);
                i += 2;
            }
            "--ltm-strength" if allow_style => {
                style = style.with_ltm_strength(parse_f32_flag(args, i, "--ltm-strength", usage)?);
                i += 2;
            }
            "--chroma-strength" if allow_style => {
                style = style.with_chroma_strength(parse_f32_flag(
                    args,
                    i,
                    "--chroma-strength",
                    usage,
                )?);
                i += 2;
            }
            "--saturation" if allow_style => {
                style = style.with_saturation(parse_f32_flag(args, i, "--saturation", usage)?);
                i += 2;
            }
            "--warmth" if allow_style => {
                style = style.with_warmth(parse_f32_flag(args, i, "--warmth", usage)?);
                i += 2;
            }
            "--tint" if allow_style => {
                style = style.with_tint(parse_f32_flag(args, i, "--tint", usage)?);
                i += 2;
            }
            "--gamma-scale" if allow_style => {
                style = style.with_gamma_scale(parse_f32_flag(args, i, "--gamma-scale", usage)?);
                i += 2;
            }
            "--gamma-override" if allow_style => {
                style =
                    style.with_gamma_override(parse_f32_flag(args, i, "--gamma-override", usage)?);
                i += 2;
            }
            "--cube-lut" if allow_style => {
                let path = args
                    .get(i + 1)
                    .ok_or_else(|| format!("missing value for --cube-lut\n{usage}"))?;
                let lut = CubeLut3d::load_file(Path::new(path)).map_err(|e| e.to_string())?;
                style = style.with_cube_lut(lut);
                i += 2;
            }
            other => {
                return Err(format!("unexpected argument '{other}'\n{usage}"));
            }
        }
    }
    style.validate().map_err(|e| e.to_string())?;
    Ok(RunFlags {
        threads,
        quality,
        style,
    })
}

fn run_ltm_predict(args: &[String]) -> Result<(), String> {
    const USAGE: &str = "usage: zentone-neural ltm-predict WIDTH HEIGHT WEIGHTS_PATH [--threads N] [--quality exact|balanced|fast]";
    if args.len() < 3 {
        return Err(USAGE.to_string());
    }
    let width = parse_dim(&args[0], "WIDTH")?;
    let height = parse_dim(&args[1], "HEIGHT")?;
    let weights_dir = Path::new(&args[2]);
    let flags = parse_optional_flags(&args[3..], false, USAGE)?;

    let rgb_len = height
        .checked_mul(width)
        .and_then(|n| n.checked_mul(RGB_CHANNELS))
        .ok_or_else(|| format!("dimension overflow for {width}x{height}"))?;

    let store = ParameterStore::load_dir(weights_dir).map_err(|e| e.to_string())?;
    let mut config = ModelConfig::load_optional_from_dir(weights_dir).map_err(|e| e.to_string())?;
    if let Some(q) = flags.quality {
        config = config.with_ltm_quality(q);
    }
    let model = LtmModel::bind(&store, config).map_err(|e| e.to_string())?;

    let stdin = io::stdin();
    let mut reader = BufReader::new(stdin.lock());
    let gain_rgb = read_f32_tensor(&mut reader, rgb_len, "gain_rgb")?;
    let gtm_rgb = read_f32_tensor(&mut reader, rgb_len, "gtm_rgb")?;

    let mut extra = [0_u8; 1];
    match reader.read(&mut extra) {
        Ok(0) => {}
        Ok(_) => {
            return Err(
                "unexpected trailing bytes on stdin after reading gain_rgb and gtm_rgb".to_string(),
            );
        }
        Err(e) => return Err(format!("failed checking stdin EOF: {e}")),
    }

    let mut ws = LtmWorkspace::default();
    let out = model
        .predict_and_render_into_with_threads(
            width,
            height,
            &gain_rgb,
            &gtm_rgb,
            &mut ws,
            flags.threads,
            &NoPulse,
        )
        .map_err(|e| e.to_string())?;

    let stdout = io::stdout();
    let mut writer = BufWriter::new(stdout.lock());
    write_f32_tensor(&mut writer, out.guide())?;
    write_f32_tensor(&mut writer, out.grid())?;
    write_f32_tensor(&mut writer, out.ltm_rgb())
}

fn run_photofinish(args: &[String]) -> Result<(), String> {
    const USAGE: &str = "usage: zentone-neural photofinish WIDTH HEIGHT WEIGHTS_PATH [--threads N] [--quality exact|balanced|fast] [--look NAME] [--strength F] [--exposure-ev EV] [--ltm-strength F] [--chroma-strength F] [--saturation F] [--warmth F] [--tint F] [--gamma-scale F] [--gamma-override G] [--cube-lut PATH]";
    if args.len() < 3 {
        return Err(USAGE.to_string());
    }
    let width = parse_dim(&args[0], "WIDTH")?;
    let height = parse_dim(&args[1], "HEIGHT")?;
    let weights_dir = Path::new(&args[2]);
    let flags = parse_optional_flags(&args[3..], true, USAGE)?;

    let rgb_len = height
        .checked_mul(width)
        .and_then(|n| n.checked_mul(RGB_CHANNELS))
        .ok_or_else(|| format!("dimension overflow for {width}x{height}"))?;

    let store = ParameterStore::load_dir(weights_dir).map_err(|e| e.to_string())?;
    let mut config = ModelConfig::load_optional_from_dir(weights_dir).map_err(|e| e.to_string())?;
    if let Some(q) = flags.quality {
        config = config.with_ltm_quality(q);
    }
    let model = PhotofinishModel::bind(&store, config).map_err(|e| e.to_string())?;

    let stdin = io::stdin();
    let mut reader = BufReader::new(stdin.lock());
    let lsrgb = read_f32_tensor(&mut reader, rgb_len, "lsrgb")?;

    let mut extra = [0_u8; 1];
    match reader.read(&mut extra) {
        Ok(0) => {}
        Ok(_) => {
            return Err("unexpected trailing bytes on stdin after reading lsrgb".to_string());
        }
        Err(e) => return Err(format!("failed checking stdin EOF: {e}")),
    }

    let mut ws = PhotofinishWorkspace::default();
    let out = model
        .run_into_with_style(
            width,
            height,
            &lsrgb,
            &mut ws,
            flags.threads,
            &flags.style,
            &NoPulse,
        )
        .map_err(|e| e.to_string())?;

    let stdout = io::stdout();
    let mut writer = BufWriter::new(stdout.lock());
    write_f32_tensor(&mut writer, out.srgb())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("render") => run_render(&args[1..]),
        Some("ltm-predict") => run_ltm_predict(&args[1..]),
        Some("photofinish") => run_photofinish(&args[1..]),
        _ => Err(
            "usage: zentone-neural <render WIDTH HEIGHT GRID_WIDTH GRID_HEIGHT GRID_DEPTH | ltm-predict WIDTH HEIGHT WEIGHTS_PATH | photofinish WIDTH HEIGHT WEIGHTS_PATH>"
                .to_string(),
        ),
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
