//! Integration tests for the `zentone-neural` binary CLI contract.

use std::io::Write;
use std::process::{Command, Stdio};

use zentone_neural::{GRID_CHANNELS, NoPulse, RenderDimensions, render_ltm};

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_zentone-neural")
}

fn encode_f32s(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn decode_f32s(bytes: &[u8]) -> Vec<f32> {
    let (chunks, remainder) = bytes.as_chunks::<4>();
    assert!(
        remainder.is_empty(),
        "stdout byte count must be multiple of 4"
    );
    chunks.iter().copied().map(f32::from_le_bytes).collect()
}

#[test]
fn cli_render_rectangular_non_tile_aligned_matches_library() {
    let dims = RenderDimensions::new(7, 5, 4, 3, 5).unwrap();

    let n_pix = dims.width() * dims.height();
    let mut gain_rgb = Vec::with_capacity(n_pix * 3);
    let mut gtm_rgb = Vec::with_capacity(n_pix * 3);
    let mut guide = Vec::with_capacity(n_pix);

    for y in 0..dims.height() {
        for x in 0..dims.width() {
            let fx = x as f32 / (dims.width() - 1) as f32;
            let fy = y as f32 / (dims.height() - 1) as f32;
            // Include darks, midtones, and highlights (> 1.0).
            gain_rgb.push(fx * 1.4);
            gain_rgb.push(fy * 0.8 + 1e-6);
            gain_rgb.push(((x + y) as f32 / 10.0) * 1.1);

            gtm_rgb.push((fx * 0.9).clamp(0.0, 1.0));
            gtm_rgb.push((fy * 0.7 + 0.1).clamp(0.0, 1.0));
            gtm_rgb.push(0.5);

            guide.push((fx - fy) * 1.1); // spans slightly past [-1, 1] to test border clamping
        }
    }

    let mut grid = Vec::with_capacity(
        dims.grid_depth() * dims.grid_height() * dims.grid_width() * GRID_CHANNELS,
    );
    for d in 0..dims.grid_depth() {
        for gy in 0..dims.grid_height() {
            for gx in 0..dims.grid_width() {
                let fd = d as f32 / (dims.grid_depth() - 1) as f32;
                let fy = gy as f32 / (dims.grid_height() - 1) as f32;
                let fx = gx as f32 / (dims.grid_width() - 1) as f32;
                grid.push(0.8 + 0.6 * fx); // A
                grid.push(0.9 + 0.5 * fy); // B
                grid.push(0.7 + 0.8 * fd); // C
                grid.push(0.6 + 0.9 * (fx * 0.5 + fd * 0.5)); // G
                grid.push((fd - 0.5) * 4.0); // W_pre_sigmoid
            }
        }
    }

    let expected = render_ltm(dims, &gain_rgb, &gtm_rgb, &guide, &grid).unwrap();

    let mut stdin_bytes = Vec::new();
    stdin_bytes.extend_from_slice(&encode_f32s(&gain_rgb));
    stdin_bytes.extend_from_slice(&encode_f32s(&gtm_rgb));
    stdin_bytes.extend_from_slice(&encode_f32s(&guide));
    stdin_bytes.extend_from_slice(&encode_f32s(&grid));

    let mut child = Command::new(bin_path())
        .args([
            "render",
            &dims.width().to_string(),
            &dims.height().to_string(),
            &dims.grid_width().to_string(),
            &dims.grid_height().to_string(),
            &dims.grid_depth().to_string(),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn zentone-neural");

    child
        .stdin
        .take()
        .unwrap()
        .write_all(&stdin_bytes)
        .expect("write stdin");

    let output = child.wait_with_output().expect("wait child");
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        output.stderr.is_empty(),
        "expected clean stderr on success, got: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let actual = decode_f32s(&output.stdout);
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(a.is_finite(), "non-finite output at {i}");
        assert_eq!(
            a.to_bits(),
            e.to_bits(),
            "mismatch at index {i}: {a} vs {e}"
        );
    }
}

#[test]
fn cli_rejects_truncated_and_trailing_stdin() {
    // 1x1 image, 1x1x1 grid needs (3 + 3 + 1 + 5) * 4 = 48 bytes.
    let mut valid = vec![0_u8; 48];
    // Put valid positive grid values A=1, B=1, C=1, G=1, W'=0 at byte offset 28..48.
    let grid_bytes = encode_f32s(&[1.0, 1.0, 1.0, 1.0, 0.0]);
    valid[28..48].copy_from_slice(&grid_bytes);

    // Truncated by 4 bytes
    let mut child = Command::new(bin_path())
        .args(["render", "1", "1", "1", "1", "1"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(&valid[..44]).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(!out.status.success());
    assert!(out.stdout.is_empty());
    assert!(!out.stderr.is_empty());

    // Extra trailing byte
    let mut extra = valid.clone();
    extra.push(0);
    let mut child = Command::new(bin_path())
        .args(["render", "1", "1", "1", "1", "1"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(&extra).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(!out.status.success());
    assert!(out.stdout.is_empty());
    assert!(!out.stderr.is_empty());
}

#[test]
fn cli_ltm_predict_roundtrip_synthetic_checkpoint() {
    use zentone_neural::checkpoint::ParameterStoreBuilder;
    use zentone_neural::config::ModelConfig;
    use zentone_neural::ltm::{LtmModel, LtmWorkspace};

    fn add_conv(
        b: &mut ParameterStoreBuilder,
        p: &str,
        cout: usize,
        cin_pg: usize,
        k: usize,
        bias: bool,
    ) {
        b.add(
            format!("{p}.weight"),
            vec![cout, cin_pg, k, k],
            vec![0.01; cout * cin_pg * k * k],
        );
        if bias {
            b.add(format!("{p}.bias"), vec![cout], vec![0.0; cout]);
        }
    }
    fn add_gn(b: &mut ParameterStoreBuilder, p: &str, c: usize) {
        b.add(format!("{p}.weight"), vec![c], vec![1.0; c]);
        b.add(format!("{p}.bias"), vec![c], vec![0.0; c]);
    }
    fn add_mb(b: &mut ParameterStoreBuilder, p: &str, c: usize) {
        add_conv(b, &format!("{p}.dw3"), c, 1, 3, true);
        add_conv(b, &format!("{p}.dw3_d2"), c, 1, 3, true);
        add_conv(b, &format!("{p}.dw5"), c, 1, 5, true);
        add_conv(b, &format!("{p}.pw1"), c, c, 1, true);
    }
    fn add_ca(b: &mut ParameterStoreBuilder, p: &str, c: usize, r: usize) {
        let mid = (c / r).max(8);
        add_conv(b, &format!("{p}.reduce"), mid, c, 1, false);
        add_gn(b, &format!("{p}.gn"), mid);
        add_conv(b, &format!("{p}.conv_h"), c, mid, 1, false);
        add_conv(b, &format!("{p}.conv_w"), c, mid, 1, false);
    }

    let mut b = ParameterStoreBuilder::new();
    for s in ["s1", "s2", "s4"] {
        let p = format!("ltm.guide.{s}");
        add_conv(&mut b, &format!("{p}.conv0"), 12, 1, 3, true);
        add_gn(&mut b, &format!("{p}.gn0"), 12);
        add_mb(&mut b, &format!("{p}.mbconv"), 12);
        add_ca(&mut b, &format!("{p}.ca"), 12, 4);
        add_conv(&mut b, &format!("{p}.conv1"), 24, 12, 3, true);
        add_conv(&mut b, &format!("{p}.conv2"), 24, 24, 3, true);
        add_conv(&mut b, &format!("{p}.conv3"), 24, 24, 3, true);
        add_conv(&mut b, &format!("{p}.conv4"), 24, 24, 1, true);
    }
    add_conv(&mut b, "ltm.guide.fuse_conv0", 24, 72, 3, true);
    add_conv(&mut b, "ltm.guide.fuse_conv1", 1, 24, 1, true);
    add_conv(&mut b, "ltm.grid.conv0", 24, 6, 3, true);
    add_gn(&mut b, "ltm.grid.gn0", 24);
    add_mb(&mut b, "ltm.grid.mbconv", 24);
    add_ca(&mut b, "ltm.grid.ca", 24, 4);
    add_conv(&mut b, "ltm.grid.conv2", 48, 24, 3, true);
    add_conv(&mut b, "ltm.grid.conv3", 48, 48, 3, true);
    add_gn(&mut b, "ltm.grid.gn3", 48);
    add_conv(&mut b, "ltm.grid.conv4", 48, 48, 3, true);
    add_gn(&mut b, "ltm.grid.gn4", 48);
    add_conv(&mut b, "ltm.grid.head", 18 * 5, 48, 1, true);
    let store = b.build().unwrap();

    let tmp_dir =
        std::env::temp_dir().join(format!("zentone_neural_ltm_cli_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    store.save_dir(&tmp_dir).unwrap();
    // Use small grid input/size via metadata.tsv to keep test sub-second in debug mode.
    std::fs::write(
        tmp_dir.join("metadata.tsv"),
        "key\tvalue\nltm_grid_input_size\t16\nltm_grid_size\t8\n",
    )
    .unwrap();

    let (w, h) = (9, 7);
    let gain: Vec<f32> = (0..h * w * 3).map(|i| ((i % 23) as f32) / 22.0).collect();
    let gtm: Vec<f32> = (0..h * w * 3).map(|i| ((i % 19) as f32) / 18.0).collect();

    let cfg = ModelConfig::load_optional_from_dir(&tmp_dir).unwrap();
    let model = LtmModel::bind(&store, cfg).unwrap();
    let mut ws = LtmWorkspace::default();
    let expected = model
        .predict_and_render(w, h, &gain, &gtm, &mut ws, &NoPulse)
        .unwrap();

    let mut stdin_bytes = Vec::new();
    stdin_bytes.extend_from_slice(&encode_f32s(&gain));
    stdin_bytes.extend_from_slice(&encode_f32s(&gtm));

    let mut child = Command::new(bin_path())
        .args([
            "ltm-predict",
            &w.to_string(),
            &h.to_string(),
            tmp_dir.to_str().unwrap(),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(&stdin_bytes).unwrap();
    let out = child.wait_with_output().unwrap();
    let _ = std::fs::remove_dir_all(&tmp_dir);

    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(out.stderr.is_empty());

    let got = decode_f32s(&out.stdout);
    let guide_len = h * w;
    let grid_len = 18 * 8 * 8 * 5;
    let rgb_len = h * w * 3;
    assert_eq!(got.len(), guide_len + grid_len + rgb_len);
    assert_eq!(&got[..guide_len], expected.guide());
    assert_eq!(&got[guide_len..guide_len + grid_len], expected.grid());
    assert_eq!(&got[guide_len + grid_len..], expected.ltm_rgb());
}

#[test]
fn cli_photofinish_roundtrip_synthetic_style0() {
    use zentone_neural::checkpoint::ParameterStoreBuilder;
    use zentone_neural::config::ModelConfig;
    use zentone_neural::photofinish::{PhotofinishModel, PhotofinishWorkspace};

    fn add_conv(
        b: &mut ParameterStoreBuilder,
        p: &str,
        cout: usize,
        cin_pg: usize,
        k: usize,
        bias: bool,
    ) {
        b.add(
            format!("{p}.weight"),
            vec![cout, cin_pg, k, k],
            vec![0.005; cout * cin_pg * k * k],
        );
        if bias {
            b.add(format!("{p}.bias"), vec![cout], vec![0.0; cout]);
        }
    }
    fn add_gn(b: &mut ParameterStoreBuilder, p: &str, c: usize) {
        b.add(format!("{p}.weight"), vec![c], vec![1.0; c]);
        b.add(format!("{p}.bias"), vec![c], vec![0.0; c]);
    }
    fn add_fc(b: &mut ParameterStoreBuilder, p: &str, out_f: usize, in_f: usize) {
        b.add(
            format!("{p}.weight"),
            vec![out_f, in_f],
            vec![0.01; out_f * in_f],
        );
        b.add(format!("{p}.bias"), vec![out_f], vec![0.0; out_f]);
    }
    fn add_mb(b: &mut ParameterStoreBuilder, p: &str, c: usize) {
        add_conv(b, &format!("{p}.dw3"), c, 1, 3, true);
        add_conv(b, &format!("{p}.dw3_d2"), c, 1, 3, true);
        add_conv(b, &format!("{p}.dw5"), c, 1, 5, true);
        add_conv(b, &format!("{p}.pw1"), c, c, 1, true);
    }
    fn add_ca(b: &mut ParameterStoreBuilder, p: &str, c: usize, r: usize) {
        let mid = (c / r).max(8);
        add_conv(b, &format!("{p}.reduce"), mid, c, 1, false);
        add_gn(b, &format!("{p}.gn"), mid);
        add_conv(b, &format!("{p}.conv_h"), c, mid, 1, false);
        add_conv(b, &format!("{p}.conv_w"), c, mid, 1, false);
    }
    fn add_scalar_net(b: &mut ParameterStoreBuilder, p: &str) {
        add_conv(b, &format!("{p}.conv0"), 10, 3, 3, true);
        add_gn(b, &format!("{p}.gn0"), 10);
        add_mb(b, &format!("{p}.mbconv"), 10);
        add_ca(b, &format!("{p}.ca"), 10, 4);
        add_conv(b, &format!("{p}.conv1"), 20, 10, 3, true);
        add_conv(b, &format!("{p}.conv2"), 20, 20, 3, true);
        add_fc(b, &format!("{p}.fc"), 1, 20);
    }

    let mut b = ParameterStoreBuilder::new();
    add_scalar_net(&mut b, "gain");
    add_scalar_net(&mut b, "gamma");

    // GTM
    add_conv(&mut b, "gtm.conv0", 10, 3, 3, true);
    add_gn(&mut b, "gtm.gn0", 10);
    add_mb(&mut b, "gtm.mbconv", 10);
    add_ca(&mut b, "gtm.ca", 10, 4);
    add_conv(&mut b, "gtm.conv1", 20, 10, 3, true);
    add_conv(&mut b, "gtm.conv2", 20, 20, 3, true);
    add_conv(&mut b, "gtm.conv3", 40, 20, 3, true);
    add_conv(&mut b, "gtm.conv4", 40, 40, 3, true);
    add_fc(&mut b, "gtm.fc", 3, 40);

    // LTM
    for s in ["s1", "s2", "s4"] {
        let p = format!("ltm.guide.{s}");
        add_conv(&mut b, &format!("{p}.conv0"), 12, 1, 3, true);
        add_gn(&mut b, &format!("{p}.gn0"), 12);
        add_mb(&mut b, &format!("{p}.mbconv"), 12);
        add_ca(&mut b, &format!("{p}.ca"), 12, 4);
        add_conv(&mut b, &format!("{p}.conv1"), 24, 12, 3, true);
        add_conv(&mut b, &format!("{p}.conv2"), 24, 24, 3, true);
        add_conv(&mut b, &format!("{p}.conv3"), 24, 24, 3, true);
        add_conv(&mut b, &format!("{p}.conv4"), 24, 24, 1, true);
    }
    add_conv(&mut b, "ltm.guide.fuse_conv0", 24, 72, 3, true);
    add_conv(&mut b, "ltm.guide.fuse_conv1", 1, 24, 1, true);
    add_conv(&mut b, "ltm.grid.conv0", 24, 6, 3, true);
    add_gn(&mut b, "ltm.grid.gn0", 24);
    add_mb(&mut b, "ltm.grid.mbconv", 24);
    add_ca(&mut b, "ltm.grid.ca", 24, 4);
    add_conv(&mut b, "ltm.grid.conv2", 48, 24, 3, true);
    add_conv(&mut b, "ltm.grid.conv3", 48, 48, 3, true);
    add_gn(&mut b, "ltm.grid.gn3", 48);
    add_conv(&mut b, "ltm.grid.conv4", 48, 48, 3, true);
    add_gn(&mut b, "ltm.grid.gn4", 48);
    add_conv(&mut b, "ltm.grid.head", 18 * 5, 48, 1, true);

    // Chroma
    b.add(
        "chroma.base_lut",
        vec![1, 2, 24, 24],
        vec![0.0; 2 * 24 * 24],
    );
    add_conv(&mut b, "chroma.hist.conv0", 8, 1, 3, true);
    add_gn(&mut b, "chroma.hist.gn0", 8);
    add_conv(&mut b, "chroma.hist.conv1", 8, 8, 3, true);
    add_conv(&mut b, "chroma.hist.conv2", 4, 8, 1, true);
    add_conv(&mut b, "chroma.luma.conv0", 8, 1, 3, true);
    add_gn(&mut b, "chroma.luma.gn0", 8);
    add_ca(&mut b, "chroma.luma.ca", 8, 2);
    add_mb(&mut b, "chroma.luma.mbconv", 8);
    add_conv(&mut b, "chroma.luma.conv1", 8, 8, 3, true);
    add_fc(&mut b, "chroma.luma.fc", 28, 8);
    add_conv(&mut b, "chroma.enc.conv0", 28, 6, 3, true);
    add_gn(&mut b, "chroma.enc.gn0", 28);
    add_conv(&mut b, "chroma.enc.conv1", 28, 28, 3, true);
    add_mb(&mut b, "chroma.enc.mbconv", 28);
    add_conv(&mut b, "chroma.enc.conv2", 28, 28, 3, true);
    add_ca(&mut b, "chroma.enc.ca", 28, 4);
    add_conv(&mut b, "chroma.dec.conv0", 28, 28, 3, true);
    add_gn(&mut b, "chroma.dec.gn0", 28);
    add_conv(&mut b, "chroma.dec.conv1", 28, 28, 3, true);
    add_mb(&mut b, "chroma.dec.mbconv", 28);
    add_conv(&mut b, "chroma.dec.conv2", 28, 28, 3, true);
    add_conv(&mut b, "chroma.dec.head", 2, 28, 1, true);

    let store = b.build().unwrap();
    // Exact Style #0 parameter count check!
    assert_eq!(store.total_declared_f32s(), 207_224);

    let tmp_dir =
        std::env::temp_dir().join(format!("zentone_neural_pf_cli_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    store.save_dir(&tmp_dir).unwrap();
    std::fs::write(
        tmp_dir.join("metadata.tsv"),
        "key\tvalue\nltm_grid_input_size\t16\nltm_grid_size\t8\n",
    )
    .unwrap();

    let (w, h) = (9, 7);
    let lsrgb: Vec<f32> = (0..h * w * 3).map(|i| ((i % 29) as f32) / 28.0).collect();

    let cfg = ModelConfig::load_optional_from_dir(&tmp_dir).unwrap();
    let model = PhotofinishModel::bind(&store, cfg).unwrap();
    let mut ws = PhotofinishWorkspace::default();
    let expected = model.run(w, h, &lsrgb, &mut ws, &NoPulse).unwrap();
    assert!(
        expected
            .srgb()
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0)
    );
    assert!((0.25..=4.0).contains(&expected.gain_factor()));
    assert!((1.2..=3.0).contains(&expected.gamma_factor()));

    let mut child = Command::new(bin_path())
        .args([
            "photofinish",
            &w.to_string(),
            &h.to_string(),
            tmp_dir.to_str().unwrap(),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(&encode_f32s(&lsrgb))
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(out.stderr.is_empty());

    let got = decode_f32s(&out.stdout);
    assert_eq!(got, expected.srgb());

    // Also verify `--quality balanced` and `--quality fast` on an odd >=16 image.
    let (qw, qh) = (17, 19);
    let q_lsrgb: Vec<f32> = (0..qh * qw * 3)
        .map(|i| ((i * 13) % 37) as f32 / 36.0)
        .collect();
    for (q_name, quality) in [
        ("balanced", zentone_neural::LtmQuality::Balanced),
        ("fast", zentone_neural::LtmQuality::Fast),
    ] {
        let q_cfg = ModelConfig::load_optional_from_dir(&tmp_dir)
            .unwrap()
            .with_ltm_quality(quality);
        let q_model = PhotofinishModel::bind(&store, q_cfg).unwrap();
        let q_expected = q_model
            .run_into_with_threads(qw, qh, &q_lsrgb, &mut ws, 2, &NoPulse)
            .unwrap()
            .srgb()
            .to_vec();

        let mut q_child = Command::new(bin_path())
            .args([
                "photofinish",
                &qw.to_string(),
                &qh.to_string(),
                tmp_dir.to_str().unwrap(),
                "--quality",
                q_name,
                "--threads",
                "2",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        q_child
            .stdin
            .take()
            .unwrap()
            .write_all(&encode_f32s(&q_lsrgb))
            .unwrap();
        let q_out = q_child.wait_with_output().unwrap();
        assert!(
            q_out.status.success(),
            "quality {q_name} stderr: {}",
            String::from_utf8_lossy(&q_out.stderr)
        );
        assert!(q_out.stderr.is_empty());
        assert_eq!(decode_f32s(&q_out.stdout), q_expected);
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
