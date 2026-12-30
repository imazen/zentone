#![no_main]

use libfuzzer_sys::fuzz_target;
use zentone::ToneMap;
use zentone::hagc::Metadata;

fuzz_target!(|data: &[u8]| {
    // Parse both raw ST 2094-50 and ICC 'hagc' wrappers without panicking.
    let parsed = Metadata::from_st2094_50_bytes(data)
        .or_else(|_| Metadata::from_icc_hagc_tag(data));
    let Ok(meta) = parsed else {
        return;
    };

    for &target in &[0.0_f32, 0.5, 2.0, 6.0, f32::INFINITY, f32::NAN] {
        let tm = meta.compile(target);
        let tm_icc = meta.compile_icc(target);

        // Finite pixels must always produce finite output.
        for &px in &[
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.5],
            [32.0, 16.0, 0.0],
            [1e-30, 0.0, 1e30],
            [-1.0, 0.5, 2.0],
        ] {
            let out = tm.map_rgb(px);
            assert!(out.iter().all(|v| v.is_finite()));
            let out_icc = tm_icc.map_rgb(px);
            assert!(out_icc.iter().all(|v| v.is_finite()));
        }

        // Non-finite pixels must never panic.
        for &special in &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let _ = tm.map_rgb([special, 0.5, 0.5]);
            let _ = tm.map_rgb([0.5, special, 0.5]);
            let _ = tm.map_rgb([0.5, 0.5, special]);
            let _ = tm.map_rgb([special, special, special]);
        }
    }

    // Serialization round-trip must never panic.
    if let Ok(reencoded) = meta.to_st2094_50_bytes() {
        let _ = Metadata::from_st2094_50_bytes(&reencoded);
    }
    if let Ok(icc_tag) = meta.to_icc_hagc_tag() {
        assert_eq!(icc_tag.len() % 4, 0);
        let _ = Metadata::from_icc_hagc_tag(&icc_tag);
    }
});
