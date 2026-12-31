# Changelog

[![commits since latest release](https://img.shields.io/github/commits-since/imazen/zentone/latest?style=flat-square)](https://github.com/imazen/zentone/releases)

All notable changes to `zentone` are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project
adheres to semver.

## [Unreleased]

### Added

- **Headroom Adaptive Gain Curves & RWTMO (`hagc` feature, default off):** Added opt-in `zentone::hagc` implementing SMPTE ST 2094-50:2026 / ICC `'HAGC'` binary parsing & serialization (`Metadata`, `Alternate`, `GainCurve`, `ControlPoint`, `ComponentMixing`, `Chromaticities`, `Error`), PCHIP Clause C.3.9 slope derivation, ISO 22028-5 / Clause C.3.8 Reference White Tone Mapping Operator (`Rwtmo`, `RwtmoPipelineManaged`), `HagcToneMap` (with SMPTE identity via `compile` and ICC §0.1.2.6 zero-alternate clamp via `compile_icc`), and full `zenpixels_convert::ToneMapper` DI integration.
- **`Bt2408::for_headroom`:** Added headroom-parameterized BT.2390 / BT.2408 `MaxRgb` constructor accepting `(source_peak, DiffuseWhite, target_headroom_stops)`.
- **Constructors on `hagc::ControlPoint` and `hagc::Alternate`:** Marked `ControlPoint` and `Alternate` `#[non_exhaustive]` and added `const fn ControlPoint::new(x, y, m)` and `const fn Alternate::new(hdr_headroom, mixing, curve)` for forward-compatible construction.

### Fixed

- **HAGC `zenpixels-convert` DI SDR scaling & flag-0 fallback:** Fixed `out_scale` for `Rwtmo`, `RwtmoPipelineManaged`, `Metadata`, and `HagcToneMap` in `zenpixels_convert::ToneMapper` to use `1.0 / exp2(target_stops)` instead of `white / dst_peak_nits`, preventing 2.03×–2.54× over-brightening on 80-nit sRGB and 100-nit BT.1886 SDR targets. Flag-0 (`tone_map_enabled == false`) `Metadata` now falls back to `Rwtmo` in `ToneMapper::prepare` instead of emitting unmapped HDR.
- **HAGC RWTMO near-equal headroom & wire quantization validation:** `build_rwtmo_alternates` now computes knot geometry in `f64` and returns an empty alternate list when `baseline_hdr_headroom < 1e-4`, and `GainCurve::from_synthesized` deduplicates collapsed knots so near-equal headroom inputs cannot trigger debug assertions. `Metadata::to_st2094_50_bytes` now rejects control-point X collisions and degenerate custom chromaticities after 16-bit wire quantization (`Error::QuantizationCollision` / `Error::InvalidChromaticities`), normalizes custom mixing weights to full 16-bit range (`max_weight -> 50_000`), and compresses multi-alternate payloads with `has_common_mix_params_flag` and `has_common_curve_params_flag`.

### QUEUED BREAKING CHANGES

<!-- Breaking changes that will ship together in the next major (or minor for 0.x) release.
     Add items here as you discover them. Do NOT ship these piecemeal — batch them. -->

(None queued.)

## [0.3.0] - 2026-12-09

### Breaking (0.3.0 minimalism, typed APIs & unconditional `zenpixels-convert` DI)

- **Unconditional `zenpixels-convert` dependency & DI:** Made `zenpixels-convert` (`0.6.1`), `zenpixels` (`0.6.0`), `how-far` (`0.1.0`), and `whereat` (`0.1.5`) unconditional dependencies (removing the opt-in `zenpixels` and `zenpixels-convert` features, as well as the retired no-op `hdr-shootout` and `__polyfit-tools` features). Every core curve (`Bt2408` / `Bt2390`, `Bt2446B`, `Bt2446C`, `Mobius`, `FilmicSpline`, `ToneMapCurve`, `AnchoredCurve`) plus pipeline-managed descriptors (`Bt2408PipelineManaged`, `Bt2446BPipelineManaged`, `Bt2446CPipelineManaged`, `MobiusPipelineManaged`, `FilmicSplinePipelineManaged`) implements `zenpixels_convert::ToneMapper` (whose prepared executor implements `StripMapper`), composing with `RowPlan` / `PixelPlan` across `u8`/`u16`/`f16`/`f32`, `RGB`/`RGBA`/`BGRA`, CICP/ICC color spaces, PQ/HLG/sRGB, BT.2020/P3/BT.709/AdobeRGB, custom `DiffuseWhite`, OKLch gamut compression, and `how_far::Pulse` cancellation.
- **Typed `Nits`, `Primaries`, and `DiffuseWhite` APIs & clean naming:**
  - Re-exported `zenpixels::{DiffuseWhite, Nits, Primaries}` from the crate root and dropped the untyped `LUMA_BT709` / `LUMA_BT2020` / `LUMA_P3` constants.
  - Renamed `Bt2408Tonemapper` → `Bt2408` (with `pub type Bt2390 = Bt2408;`), `CompiledFilmicSpline` → `FilmicSpline`, and `ToneMap::map_strip_simd` → `ToneMap::map_strip` (adding `ToneMap::map_rgba_strip(&mut [[f32; 4]])`).
  - Extracted `Mobius` (and `MobiusPipelineManaged`) out of `ToneMapCurve` into its own typed struct with `DEFAULT_MOBIUS_KNEE = 0.30`; removed `ToneMapCurve::Bt2390` (use `Bt2390` / `Bt2408`), keeping `ToneMapCurve` strictly scene-referred with `.with_diffuse_white(DiffuseWhite) -> AnchoredCurve`.
  - Unified peak/luminance constructors & getters across `Bt2408`, `Bt2446B`, `Bt2446C`, `FilmicSpline`, and `curves::bt2390_tonemap{,_ext}` on typed `Nits` (`source_peak()`, `target_peak()`, `map_nits()`, `unmap_nits()`), replaced `Bt2446C::with_params(7 × f32)` with validated `.with_k1_k3(k1, k3)` and `.with_crosstalk(alpha)`, and added `with_*` builders on `FilmicSplineConfig` and `Bt2408PipelineManaged` (`.with_space()`, `.with_primaries()`, `.with_display_min()`).
  - Moved `Error` and `Result` into `zentone::experimental` (`Result<T> = core::result::Result<T, whereat::At<Error>>`), since no stable root API returns `zentone::Error`.
  - Namespaced `gainmap` types cleanly under `zentone::gainmap` (removing root re-exports and duplicate `Bt2408Yrgb` / `gainmap::HableFilmic` wrappers), added `LumaToneMap` directly on `Bt2408`, `Mobius`, and `ToneMapCurve`, made `SplitConfig` and `SplitStats` `#[non_exhaustive]` with private fields + validated builders (`with_primaries`, `with_offsets`, `with_gain_bounds`), dropped non-interoperable `SplitConfig::pre_desaturate`, and added typed `split_strip` / `apply_strip_weighted`.
- **Removed duplicated pipeline, gamut, HLG, SDR/HDR, and gain-map I/O helpers** (all superseded by `zenpixels-convert` and `linear-srgb`):
  - Deleted `pipeline` module and `TonemapScratch`.
  - Deleted `gamut` module (`BT2020_TO_BT709`, `apply_matrix*`, `soft_clip*`).
  - Deleted `hlg` module (`hlg_system_gamma`, `hlg_ootf*`, `hlg_to_display*`, `display_to_hlg`).
  - Deleted `sdr_hdr` module (`scale_100_to_203`, `scale_203_to_100`, `ootf_gamma_adjust*`).
  - Trimmed `gainmap` to linear-light ISO 21496-1 splitting, removing `ExtendedReinhardLuma`, `SplitConfig::hlg_ootf_mode`, `split_{pq,hlg}_row`, `apply_{pq,hlg}_row`, `{pq,hlg}_to_normalized_linear_row*`, and `normalized_linear_to_{pq,hlg}_{row*,buffer}`.
- **Removed deprecated Reinhard curve family:** Deleted `curves::{reinhard_simple, reinhard_extended, reinhard_jodie}` and `ToneMapCurve::{Reinhard, ExtendedReinhard, ReinhardJodie, TunedReinhard}` along with their SIMD kernels (superseded by `zenpixels_convert::Bt2446A` behind the `bt2446a` feature).

### Added

- **BT.2390-12 §5.4.1 / BT.2408-8 Annex 5 spec-correctness:** Upgraded `curves::bt2390_tonemap` / `bt2390_tonemap_ext` and `Bt2408` / `Bt2390` to the spec-correct ST.2084 PQ-domain Hermite EETF (parity-tested against `libplacebo`'s PQ `bt2390()` to `< 4.5e-5`, with `baked_peaks()` in `zenpixels-convert` DI). Added `EetfSpace::Rgb` (`Bt2408::rgb`), `with_display_min(Nits)`, vectorized `EetfSpace::Ictcp` and `EetfSpace::Rgb` SIMD strip kernels (`bt2408_ictcp_strip`, `bt2408_rgb_strip`), and exact `source_peak <= target_peak` physical-nit passthrough across all four EETF spaces.
- **BT.2408 `ICtCp` application space (#38):** Added `EetfSpace::Ictcp` and `Bt2408::ictcp(source_peak, target_peak)` implementing ITU-R BT.2100-3 Table 6 `RGB_BT2020 ↔ LMS ↔ PQ ↔ ICtCp` with BT.2390-12 §5.4.1 / BT.2408 Annex 5 chroma scaling `min(I_out / I_in, I_in / I_out)`.
- **Custom `DiffuseWhite` & CICP e2e support:** Added `ToneMapCurve::with_diffuse_white(DiffuseWhite) -> AnchoredCurve`, `FilmicSpline::with_diffuse_white(DiffuseWhite)`, `FilmicSpline::for_peaks(Nits, DiffuseWhite)`, and `FilmicSpline::pipeline_managed()` with `.with_primaries()` / `.with_diffuse_white()`, verified end-to-end with `zenpixels::Cicp` across BT.709 / Display P3 / BT.2020 / AdobeRGB and 80 / 150 / 203 cd/m² diffuse white.
- **Strided `zenpixels` view entry points:** Added `ToneMap::map_view_mut(&mut PixelViewMut<'_>)` (validates linear `f32` RGB/RGBA + non-premultiplied alpha, iterates strided/cropped rows zero-copy) and `gainmap::LumaGainMapSplitter::{split_view, apply_view, apply_view_weighted}` over `PixelView` / `PixelViewMut` / `PlaneView` / `PlaneViewMut` (auto-reading primaries from `PixelView::format()`).
- **Gain-map headroom weighting (#34):** Added defaulted `LumaToneMap::hdr_headroom_linear(&self) -> f32` and `LumaGainMapSplitter::apply_row_weighted` / `apply_strip_weighted` for ISO 21496-1 partial-HDR display adaptation (`weight ∈ [-1, 1]`).

### Fixed

- **Zero 1-bit pixel disagreements across all `ToneMap` paths:** Eliminated all scalar-vs-SIMD and tail-vs-chunk bit differences (previously up to 1,071 pixels on AgX, 174 on BT.2390, 106 on Hable, 18 on BT.2408 RGB) by padding `< 8` tails through the exact same `f32x8` SIMD body and routing `map_rgb`, `map_rgba_strip`, `map_row`, and `map_into` through `map_strip`, pinned with `to_bits()` assertions across all 15 curves.
- **Möbius `zenpixels-convert` DI coordinate fix:** Fixed `Mobius` / `MobiusPipelineManaged` strip rescaling to `ctx.source_peak_nits / ctx.target_peak_nits` (`1.0 = target_peak_nits`) instead of `ctx.source_peak_nits / 203.0`, fixing the 2× exposure error on 100-nit targets.
- **`FilmicSplineConfig::grey_point_target` & `Bt2446C` / `Bt2446B` calibration:** Wired `FilmicSplineConfig::grey_point_target` into `grey_display` (was previously ignored); fixed `Bt2446C` output normalization to its 100-nit BT.2446-1 §6.1.4 spec reference so 203-nit targets no longer dim peak white to 0.58; fixed `Bt2446B` passthrough (`source_peak <= target_peak`) to scale by `source_peak / target_peak` rather than stretching dim content to full display peak; eliminated float-equality `primaries_for_luma` guessing by storing typed `zenpixels::Primaries`.
- **BT.2408 SIMD PQ accuracy (#31, #38):** Replaced hand-rolled `pow_midp` PQ OETF/EOTF in `Bt2408::map_strip` with `linear_srgb::default::{linear_to_pq_slice, pq_to_linear_slice}` to eliminate a ~470× near-peak cancellation discontinuity, and defaulted `Bt2408::new` / `max_rgb` to `Primaries::Bt2020`.
- **ISO 21496-1 gain-map white anchor (#34):** `LumaGainMapSplitter` scales peak-normalized ITU curves (`Bt2408`, `Bt2446B`, `Bt2446C`) by `hdr_headroom_linear()` into ISO 21496-1's shared SDR-white coordinate system so emitted `log2` gains are positive across HDR scenes and round-trip identically under standard ISO 21496-1 decoders.
- **BT.2446 Method B & Method C spec compliance (#37):** Fixed `Bt2446B` breakpoint to `0.78^2.4 ≈ 0.55088` linear (78% non-linear BT.1886 per BT.2446-1 §5.2) with exact `C¹`-continuous log shoulder; raised `Bt2446C` linear output ceiling (scalar + SIMD) to `1.09^2.4 ≈ 1.22971` (109% non-linear BT.1886 per Table 1) and added the `alpha = 1/3` guard to SIMD.
- **AgX linear output & negative clamping (#39):** Fixed `AgX` negative-folding (`.max(0.0)` instead of `.abs()`), clamped contrast polynomial `>= 0.0` (re-centered around `u = x - 0.5` for `50×` lower `f32` rounding noise), and applied the `2.2` display EOTF so `AgX` outputs display-linear light consistent with the `ToneMap` contract.
- **Experimental ACES CDL/CAT, streaming seam, and DNG cubic spline (#41, #42):** Rejected invalid white points and zero destination cone responses in `chromatic_adaptation_matrix`; aligned `AscCdl` open-domain sign and `saturation == 0.0` with CLF/OCIO (unskipping all 44 extreme inverse golden rows); eliminated the post-`finish()` blur seam in `StreamingTonemapper` via consistent on-the-fly 3×3 neighborhood smoothing and fallible allocations; implemented textbook `C²` natural cubic spline interpolation in `ProfileToneCurve::from_xy_pairs` with input validation.

## [0.2.0] - 2026-12-09

### Fixed (2026-12-09 pre-release audit)

- **Gamut matrices (#33):** Replaced all six 4-decimal gamut conversion matrices in `gamut` (`BT2020_TO_BT709`, `BT709_TO_BT2020`, `P3_TO_BT709`, `BT709_TO_P3`, `BT2020_TO_P3`, `P3_TO_BT2020`) with full-precision `f32` matrices derived from ITU-T H.273 Table 2 primaries and D65 `(0.3127, 0.3290)`, fixing the sign flips on `BT2020_TO_P3[2][0]` / `P3_TO_BT2020[2][0]` and D65 white-point drift (`< 1e-6`). Tightened `reference_parity` BT.2020↔P3 checks into the strict tolerance tier.
- **Cross-arch SIMD NaN/subnormal parity (#33, #36):** Updated `soft_clip_row_simd` and `aces2_simd` `clamp_ap0_to_ap1` to use explicit `simd_gt(zero)` blends so `NaN` maps to `0.0` identically across x86, ARM NEON, and WASM128; aligned HLG OOTF / inverse OOTF scalar and SIMD paths on subnormal, `NaN`, and negative luminance inputs (`>= f32::MIN_POSITIVE`).
- **BT.2408 near-black cliff & knee clamp (#38):** Eliminated the `4.04e9×` jump at `luma_nits == 1e-6` in `Bt2408Tonemapper` (below cutoff now returns continuous `normalizer` scaling) and clamped `ks >= 0.0` for extreme content/display ratios.
- **Curve poles, overflows, and SIMD wiring (#34, #37, #38, #39, #40):** Guarded `hable_filmic` negative wide-gamut denominator poles and `1e20` overflow (scalar + SIMD), `Mobius` `2*knee*source_peak` overflow via `f64` coefficients, `TunedReinhard` `2e38` collapse, `CompiledFilmicSpline` `saturation <= 0` / `Inf` cross-arch parity, `gainmap` `0/0` NaN when both offsets are zero, and `bt2446c` / `gainmap` `alpha = 1/3` poles. Wired `ToneMapCurve::map_strip_simd` and `Bt2446B` / `Bt2446C` / `CompiledFilmicSpline::map_row` to SIMD, and promoted `ToneMap::map_into` length mismatch checks from `debug_assert_eq!` to `assert_eq!`.
- **`zenpixels 0.6.0` migration & HLG buffer labeling (#35):** Migrated `gainmap::normalized_linear_to_hlg_buffer` to `zenpixels 0.6.0` (`PixelView` / `PixelBuf`), streaming row-by-row instead of allocating three full-frame intermediates, and tagging the output `PixelFormat::RGB16_BT2100_HLG_SCENE` instead of `RGB16_SRGB`.
- **Experimental ACES 2.0, RGC, EOTFs, adaptive, streaming, detect, and profile (#41, #42):** Validated `Aces2Config::peak_luminance` (`47..=100_000` cd/m²), fixed `hue_linearity_search_range` off-by-one, fixed white-apex `j >= limit_j_max` scalar/SIMD divergence, sanitized `Aces2OutputTransform::inverse` hostile inputs, fixed `DisplayEotf::Hlg` negative jump and `St2084`/`Gamma26`/`Gamma22` negative/hostile NaNs, fixed `LOG2_HALF_MAX` digit transposition and `acescc(t)_decode(NaN)`, fixed ACES 1.3 RGC forward overflow and inverse poles, tightened `AscCdl::is_invertible`, fixed `AdaptiveTonemapper` `0 * +inf = NaN` and non-finite training samples while exposing `luminance_lut()` for `detect_standard`, fixed `detect_standard` BT.2408 `max_hdr` scaling, guarded `StreamingTonemapper` against overflow-pixel poisoning / invalid configs / double `finish()`, and guarded `ProfileToneCurve::from_lut` and `ProfileLuminance` against non-finite LUTs / overflow collapse / negative channel leaks.

### Changed (deps & tooling)

- Upgrade `linear-srgb` to `0.7.1` (migrating to `linear_srgb::default` in #48), `zenpixels` to `0.6.0`, `archmage`/`magetypes` to `0.9.33`, and `zenbench` dev-dependency to `0.1.12`.
- Drop `gainforge` and `moxcms` from `[dev-dependencies]` (removing the inline `gainforge_comparison` group from `benches/tonemap_bench.rs`; competitor benchmarks can live in a separate crate).
- Refresh `apidoc/Cargo.lock` (`zenutils-apidoc` `#bdcce1d7`) and `docs/public-api/` snapshots.
- Add `CROSS_CONTAINER_OPTS: --security-opt seccomp=unconfined` to the `cross-i686` CI job, switch macOS CI to ARM64 (`macos-latest`), configure Dependabot monthly rollups (#44), and add `dev/zentone-neural` clean-room neural photofinishing workspace (#47, unpublished).
- Refactor `dev/shootout` flicker report collector to run lock-free.
- Accept the archmage and magetypes 0.9.31+ stable releases (`1d0ad166`).
- Dependency floors raised to the tested versions (archmage/magetypes 0.9.29+, libm 0.2.16; dev: zensim 0.2.7, zenbench 0.1.12, image 0.25.10) (bd1e8cf).
- CI: `actions/checkout` v4 -> v7 (f57f2c2).

### Fixed
- **`dev/shootout` resolves again, and its AVIF decoder is pinned instead of
  floating.** Dev-only tooling; nothing in the published `zentone` crate is
  affected. The harness had rotted unnoticed because no CI job and no `just`
  recipe builds it, and its `Cargo.lock` is gitignored, so nothing held its
  graph.
  - **It did not resolve at all.** `cargo metadata` died on
    ``failed to select a version for the requirement `zenavif = "^0.1.7"` …
    version 0.1.7 is yanked`` — `zencodecs/avif-decode` requires `^0.1.7`,
    crates.io 0.1.7 is yanked, and 0.1.6 does not satisfy it. Fixed by adding
    the rev-pinned `zenavif` git patch the table was missing (it mirrors
    zenpipe's root table, which has had one).
  - Behind that, a second failure: ``failed to select a version for the
    requirement `zenjpeg = "^0.9.0"` … candidate versions found which didn't
    match: 0.8.7``. The `zenjpeg` patch was pinned at 9835cf5 (0.8.7) for a
    `^0.8.4` requirement that `zencodecs` has since moved to `^0.9.0`. Now
    e7c53d2e (0.9.0), the rev zenpipe's own `Cargo.lock` resolves.
  - **The `rav1d-safe` patch entry was DEAD and is removed, not pinned.** It
    was unpinned (`git` with no `rev`), so on paper it floated; in fact it
    selected nothing, because `[patch.crates-io]` substitutes registry sources
    only and the sole depender — zenavif — reaches rav1d-safe through a
    git-rev dep on its own dep line. Measured: pointing the entry at a
    *different* rev (140f9145) still resolved rav1d-safe at 66f58fa6 and cargo
    emitted ``warning: patch `rav1d-safe v0.6.0 (…?rev=140f9145…)` was not used
    in the crate graph`` plus a `[[patch.unused]]` block. The pin now has one
    owner — the `zenavif` rev — and this harness inherits it.
  - Net effect: the decoder resolves from a single source with no unused
    patches — **zenavif `11033c95` → rav1d-safe `140f9145`**. Previously the
    intent was "whatever `imazen/rav1d-safe` main is at resolve time". That
    range matters for a measurement harness: the aarch64 NEON conformance
    campaign of 2026-08-07/08 took rav1d-safe from **302/766 to 766/766**
    against dav1d's published MD5 vectors, and `140f9145` (2026-08-11) is on
    the correct side of it.
  - **Not `66f58fa6`, which zenavif / ravif / zenmetrics aligned on** — this
    harness follows zenpipe, which held back deliberately. AVIF decode was
    measured to panic at `66f58fa6`: rav1d-safe's own bounds-map guard fires on
    aarch64 (`filmgrain_arm.rs:1628` reserves 122880 B against a 3840 B
    ceiling under tile threading), then `Option::unwrap()` on `None` in
    `thread_task.rs` during unwind. Filed as **rav1d-safe#526**. Two reasons to
    follow zenpipe rather than the workspace: this harness decodes through the
    same stack and would meet the same panic on film-grain content; and it
    path-deps into `zenpipe/zencodecs`, whose `zenavif-parse` dep line carries
    its own rev — a *different* rev here puts two copies of the imazen/zenavif
    workspace in one graph, since cargo treats `git+URL` and `git+URL?rev=X` as
    different sources. Move both repos together when #526 closes.
  - **Verified**: `hdr_tone_map_shootout_audited` and
    `hdr_tone_map_shootout_full` `cargo check` clean through the pinned
    decoder, and the resolved graph holds exactly one zenavif and one
    zenavif-parse. Separately, pinning *forward* to the float target would not
    have moved the harness's numbers either: `66f58fa6 → main (01b1ad0)` is
    five commits whose entire non-comment diff is two clippy refactors in a
    diagnostic probe, a compile-time `align_of` assertion block, and a
    `#[cfg(test)]` helper with test-only call sites — no decode-path
    arithmetic.
  - Agreement is checkable: `python3 ../zenpipe/scripts/check-decoder-pins.py
    --root . --expect https://github.com/imazen/zenavif=11033c95…` passes.
  - Also added the `linear-srgb = "0.6.12"` dependency those two bins call but
    never declared (`error[E0433]: cannot find module or crate `linear_srgb``).

### Known Bugs
- **`dev/shootout`'s `fit_pow_inv_24` bin does not compile**, and not because
  of anything in this repo: polyfit upstream removed its entire `rational`
  module, and that bin imports seven types from it (`RationalFit`,
  `RationalFitOptions`, `Constraint`, `ConstraintMode`, `ErrorWeighting`,
  `F32ScoreMetric`, `F32SearchConfig`, `F32SearchResult`). `ChebyshevFit`
  survived as a crate-root alias; the rest are gone. polyfit is a path dep on a
  sibling checkout, so there is no rev to pin back to, and re-basing the fit
  would change what the tool computes. Left failing and documented rather than
  deleted or excluded; the other bins are checked directly by name.

- `Bt2446B` returned NaN (or a spurious 1.0) for huge finite input: the log
  branch computed `ln(y / breakpoint)`, and for `y > breakpoint * f32::MAX`
  (a 4e37 channel at the default 4000/100-nit breakpoint of 0.0195) the
  quotient overflowed to +Inf, the luminance ratio became Inf, and
  `0 * Inf` NaN — in both the scalar `map_rgb` and the eight-lane
  `map_row` kernel (`y * inv_bp` there). Both now take the log-domain
  difference `ln(y) - ln(breakpoint)`, and the luminance sum is capped at
  `f32::MAX` so three huge channels cannot reach Inf/Inf. Fuzz-farm piles
  zentone#25 (1,024 inputs) and #26 (17,344) replay clean; two seeds are
  committed (`fuzz/regression/fuzz_curves_bt2446b_log_overflow_*`), and
  `tests/fuzz_regression.rs` now tallies every failure in a
  `ZENTONE_FUZZ_CRASH_DIR` pile per entry point and curve variant instead
  of stopping at the first.

<!-- Earlier 0.2.0 additions/fixes merged into 0.2.0 above -->

### Added

- CI: a `Fuzz` workflow that compile-gates the `fuzz/` package on every push and
  PR. `fuzz/` is a standalone package with its own lockfile and the root
  manifest has no `[workspace]` table, so no root-level cargo invocation — not
  ci.yml's `cargo test`, not `cargo clippy --all-targets` — ever reached its
  five targets; they could rot against a `zentone` API change with CI still
  green. The gate runs `cargo check --all-targets` on stable rather than
  `cargo fuzz build` (nightly + per-target sanitizer codegen), because the rot
  this catches is plain type or resolution error. Seed replay is deliberately
  not duplicated here: `tests/fuzz_regression.rs` already runs under ci.yml's
  four-platform `cargo test`. The five targets did still compile when the gate
  was added.

- `experimental::Aces2OutputTransform` — the ACES 2.0 Output Transform ported
  from the Academy's reference CTL (`Lib.Academy.OutputTransform.ctl` /
  `Tonescale.ctl`): Hellwig 2022 JMh CAM, parametric tonescale, in-gamut
  chroma compression, and analytic-hull gamut compression with per-display
  tables built at construction, forward and inverse. `Aces2Config` picks the
  peak luminance and limiting primaries (`Chromaticities::{REC709, P3_D65,
  REC2020, AP0, AP1}`); ACES2065-1 in, display-linear RGB out (1.0 = 100
  cd/m²). Implements `ToneMap` (`map_rgb` = forward). Every stage is held to
  OpenColorIO 2.5.2's built-in ACES 2.0 fixed functions on 222–296-sample
  goldens (`reference-checks/golden/aces2_ocio_*.csv`, generated by
  `reference-checks/aces2_ocio_reference.py`): JMh to 2e-3, tonescale/chroma
  and gamut stages to 5e-3, the full forward transform to 1e-3 (+1e-3 rel),
  the inverse to 2e-2 of pixel magnitude at its ill-conditioned extremes.
  `map_strip_simd` dispatches an eight-lane kernel (`aces2_simd`, AVX2 /
  NEON / WASM SIMD / scalar tiers) that ports every stage lane-parallel
  with masks for the CTL branches and scalar per-lane hue-table gathers;
  measured 16× the per-pixel scalar path on Apple M4 Pro NEON (55 ns/px vs
  0.9 µs/px, `benchmarks/aces2_simd_kernel_2026-08-28.meta`), pinned to
  the scalar `forward` at 2e-4 (worst measured 1.1e-4) and to the
  OpenColorIO forward golden directly. `benches/pipeline_bench.rs` gains
  `aces2_sdr_rec709` / `aces2_hdr_rec2020` scalar-vs-SIMD groups.
- `experimental::Aces2DisplayTransform` + `Aces2DisplayEncoding` +
  `DisplayEotf` — the display-encoding half of the ACES 2.0 output presets
  (`Lib.Academy.DisplayEncoding.ctl` and the `aces-output` `Output.Academy.*`
  files): peak clamp, white scaling for D60-limited gamuts encoded on D65
  displays, limiting→encoding primaries, DCDM linear scale, and the sRGB /
  gamma 2.2 / gamma 2.6 / BT.1886 / ST 2084 / HLG (BT.2390 §7 at 1000 nits)
  inverse EOTFs, forward and inverse. Ready-made encodings (`SRGB`,
  `REC709_BT1886`, `REC2100_ST2084`, `REC2100_HLG`, `DCDM_GAMMA26`, …),
  `Chromaticities::{REC709_D60, P3_D60, REC2020_D60, XYZ_E}`, and
  `transform_id()` returning the preset's `urn:ampas:aces:transformId:…`
  for any of the 54 shipped presets (`ACES_OUTPUT_TRANSFORM_IDS`).
  Implements `ToneMap` with encoded code values out. Held to OpenColorIO
  2.5.2's `ACES-OUTPUT - … _2.0` + `DISPLAY - …` builtins on 9 presets ×
  25 samples, forward to 3e-3 code value and inverse to 2e-2 of pixel
  magnitude (`reference-checks/golden/aces2_ocio_display_encoding{,_inv}.csv`).
- `experimental::aces` — `acescct_encode/decode`, `acescc_encode/decode`
  (S-2016-001 / S-2014-003, with `ap0_to_ap1` / `ap1_to_ap0`), `AscCdl`
  (slope / offset / power / saturation, ASC-clamped and no-clamp styles,
  forward and inverse), and `ReferenceGamutCompression` (ACES 1.3 RGC with
  the spec parameters as `ACES_1_3`, forward / inverse, row helpers). All
  held to OpenColorIO 2.5.2 to 2e-5 (`reference-checks/golden/aces_ocio_*.csv`,
  generated by `reference-checks/aces_ocio_encodings_reference.py`). Also
  `bradford_matrix` / `chromatic_adaptation_matrix` (Bradford or CAT02 cone
  spaces) and `rgb_to_rgb_matrix` (primaries-to-primaries with Bradford
  white adaptation) from `Lib.Academy.ColorSpaces.ctl`, checked against the
  ACES 1.x `D60_2_D65_CAT` and `AP0_2_REC709_MAT` constants.

### Fixed

- CI is green again for the first time since 2026-06-20. The root `Cargo.toml`
  had grown `path = "../zenpixels/…"`, `../zenpipe/zencodecs` and `../../polyfit`
  dev-dependencies plus `[patch.crates-io]` path entries for the dev-only
  HDR→SDR shootout examples; those sibling checkouts do not exist on CI
  runners, so every `cargo` invocation (msrv, no_std, i686, macOS-Intel,
  Windows-ARM, lint) failed at manifest resolution. The ten shootout /
  fitting drivers now live in the standalone, unpublished
  `dev/shootout/` crate (`cargo run --manifest-path dev/shootout/Cargo.toml
  --bin <name>`) together with their sibling path deps and patches; the root
  manifest resolves from crates.io alone. `hdr-shootout` /
  `__polyfit-tools` remain as no-op features so old invocations still parse.
- `benches/tonemap_bench.rs` compiles again: the `moxcms` dev-dependency is
  back to `^0.8.1` so it unifies with gainforge 0.5.0's `moxcms ^0.8` (the
  bench hands `ColorProfile`s to gainforge; `>=0.9.0` from 9644089 split the
  graph into two `moxcms` versions). gainforge 0.5.1 would move to 0.9 but
  declares rust-version 1.93, above the crate's MSRV 1.89.
- `benches/pipeline_bench.rs` no longer imports `zentone::Bt2446A`, which
  moved to `zenpixels_convert::hdr` in c55bc67; `benches/tier_isolation.rs`
  defines `TIER_NAME` on every target and drops a dead `SimdToken` import.
- Clippy on Rust 1.98 (`chunks_exact_to_as_chunks`) is handled: tests,
  benches and the example use `as_chunks::<N>()`; the ~54 sites in the
  library's SIMD row kernels are `#![allow]`ed at the crate root pending a
  deliberate refactor of the `into_remainder()` loops. In-crate uses of the
  deprecated Reinhard curves (detect tests, the scalar bench baseline) carry
  an explicit `#[allow(deprecated)]`.

- `StreamingTonemapper::new` (experimental) now checks its size arithmetic:
  the adaptation-grid cell count (`u32`, which also bounds the grid's `u32`
  cell indexing) and `width * channels * lookahead_rows` (`usize`) return
  `Error::InvalidConfig` on overflow instead of a debug-assert panic or a
  silently wrapped allocation size on 32-bit / wasm32 targets (#20, first
  bullet). The `ToneMap::map_row` / `map_into` and gain-map `channels` /
  length `panic!`s from the second bullet are unchanged: turning them into
  `Result`s changes trait method signatures (a breaking change) or adds new
  public `try_*` entry points, either of which needs an explicit API decision
  — tracked in #20. The third bullet (stale `lib.rs` "0.2.0 strip-form only"
  note) is already accurate: `pipeline` exposes only the `*_row_simd` forms
  (0281b42).
- `CompiledFilmicSpline` returned NaN on every channel for a huge negative
  channel over the floored luminance norm (`rgb / norm` overflowed to -Inf and
  the chrominance-preserving shift computed `Inf - Inf`): the ratios are now
  capped at `±f32::MAX / 4` in the scalar `map_rgb` and both halves of the
  SIMD strip kernel, which is a no-op for any ratio a real image can produce.
  Fuzz-farm crash `fuzz_curves` #24, arm64 repro replayed locally on aarch64
  (b683d3b).
- `curves::aces_ap1` (and `ToneMapCurve::AcesAp1`) emitted -Inf when an AP1
  intermediate exceeded ≈1.84e19: the rational fit's `x²` term overflowed.
  Intermediates are now capped at 2⁶⁰, below f32 resolution of the fit's
  saturated tail, so output is bit-identical for every input that did not
  overflow before. Second root cause behind #24 (same fuzz assert as #21)
  (b683d3b).
- `fuzz/fuzz_targets/fuzz_curves.rs` no longer references `Bt2446A` (moved to
  `zenpixels-convert` in 0.2.0) and builds again; its slot in the variant
  table now holds `Bt2446B` so the committed seeds keep targeting the same
  curves. The body moved to `fuzz_curves_core.rs`, shared via `include!` with
  the new stable-toolchain replay harness `tests/fuzz_regression.rs`, which
  runs every `fuzz/regression/` seed on every `cargo test` (the #21 seed was
  previously not gated by anything). All 126,674 archived `fuzz_curves` farm
  crash inputs (arm64 + x86_64) replay clean through it on aarch64 (b683d3b).
- Dev-dependency graph resolves again: the `[patch.crates-io]` git entries for
  `zenjpeg`, `ultrahdr-core`, and `heic` are pinned to the revs zenpipe's own
  lockfile uses (their unpinned `main` branches had drifted past the version
  requirements of the `zencodecs` path dev-dep, so `cargo test` could not
  resolve at all on a fresh checkout) (b683d3b).

### Documentation

- README overhaul: linked badge row with the dual-license (AGPL-3.0 / Commercial) badge, `## Quick start` (version `0.2`) with current-API examples, corrected Reinhard wording (the `ToneMapCurve::Reinhard*` variants are queued-for-removal, not attribute-`#[deprecated]` — only the free functions are), a `crates.io:skip` Benchmarks section, and the crosslink footer; split the crates.io README into a generated badge-free `README.crates.md` and set `readme = "README.crates.md"`.

### Earlier 0.2.0 groundwork (2026-06-23)

This release relocates BT.2446 Method A — the production-best HDR→SDR curve per
the 2026-06-22 audited shootout — to `zenpixels-convert`, where it composes with
CLL measurement and primary conversion into a one-call `HdrToSdr` pipeline. The
Reinhard family is `#[deprecated]` (kept for one release) on the same evidence.
Downstream consumers swap the import from `zentone::Bt2446A` to
`zenpixels_convert::hdr::Bt2446A` and from `zentone::HdrToSdr` to
`zenpixels_convert::hdr::HdrToSdr`.

### Breaking changes

- `Bt2446A` (struct + `bt2446a_tier` SIMD strip kernel) moved to
  [`zenpixels_convert::hdr::Bt2446A`](https://docs.rs/zenpixels-convert)
  (gated on the existing `hdr-experimental` feature). See "Removed" below.
- `HdrToSdr` (the zentone one-call wrapper) removed; use
  [`zenpixels_convert::hdr::HdrToSdr`](https://docs.rs/zenpixels-convert)
  instead — same `HdrToSdr::new(source_peak_nits)` constructor signature
  and same `apply_strip` / `apply_rgb` API, plus a richer pipeline. See
  "Removed" below.
- `gamut::apply_matrix_row` now takes `channels: u8` (was `usize`), matching the `ToneMap` trait and every other `channels` parameter in the crate, so a single channel-count value chains through the gamut → tone-map seam without a per-call-site cast (closes #23). Call sites passing an integer literal are unaffected; only those passing a `usize` *variable* need to switch to `u8`.

### Deprecated

- **Reinhard family — `curves::reinhard_simple`, `curves::reinhard_extended`,
  `curves::reinhard_jodie`** are now `#[deprecated]` + `#[doc(hidden)]`. The
  2026-06-22 audited HDR→SDR shootout (76 imazen-26 gain-mapped samples × 20
  curves × 4 peak methods, scored with mean + per-image-percentile ΔE2000 +
  OKLab Euclidean ΔE against the producer SDR base) crowned `Bt2446A` as the
  production-best HDR→SDR curve, winning mean ΔE2000 by 2-5× over every other
  curve tested (next-best non-`Bt2446A` curve `bt2390` at mean ΔE2000 ≈ 8.16
  vs `Bt2446A`'s 3.77). The Reinhard family was not tested directly but is
  curve-class-equivalent — channel-independent global Reinhard variants are
  uniformly worse than the YCbCr-saturation-corrected `Bt2446A` on saturated
  content; the spec basis is the same ITU-R BT.2446-1 §4 reasoning that drove
  the `HdrToSdr` default switch in this release. Use
  [`zenpixels_convert::hdr::Bt2446A`](https://docs.rs/zenpixels-convert) for
  production HDR→SDR mapping. Findings:
  [`benchmarks/shootout_2026-06-22_findings_v2.md`](benchmarks/shootout_2026-06-22_findings_v2.md).
  Removal queued for the next breaking release. The matching
  `ToneMapCurve::Reinhard*` enum variants stay public for one release but
  dispatch through the deprecated kernels and are scheduled for removal at
  the same time.

  Other shootout participants surveyed for the same treatment: `Narkowicz`,
  `HableFilmic`, `aces_ap1`, `agx_tonemap`, `mobius_*` (every variant), and
  `bt2390`. Of these, only `bt2390` (rank-5 by mean ΔE2000 at 8.16, ~2.2×
  worse than `Bt2446A`) sits at the edge of the deprecation threshold; the
  per-curve loss-magnitudes for the rest are not directly enumerated in the
  findings (only top-5 combos are tabulated) so they stay public until a
  follow-up sweep quantifies them — conservatively avoiding API
  carpet-bombing per the brief.

### Removed

- **`Bt2446A` (curve struct + `bt2446a_tier` SIMD strip kernel)** moved to
  [`zenpixels_convert::hdr::Bt2446A`](https://docs.rs/zenpixels-convert)
  (gated on the existing `hdr-experimental` feature). The convert crate is
  now the canonical home for ITU-R BT.2446 Method A; it lives next to the
  CLL measurement primitives that feed the HDR → SDR pipeline, and composes
  into a one-call `zenpixels_convert::hdr::HdrToSdr` wrapper that pairs the
  curve with a BT.2020 → BT.709 primary conversion + OKLch soft chroma
  compression. The byte-identical algorithm, the POW24 polynomial EOTF
  coefficients, and the strip-vs-scalar parity test moved with the kernel.
- **`HdrToSdr` (the zentone one-call wrapper) removed.** Use
  [`zenpixels_convert::hdr::HdrToSdr`](https://docs.rs/zenpixels-convert)
  instead — same `HdrToSdr::new(source_peak_nits)` constructor signature,
  same `apply_strip` / `apply_rgb` API, plus a richer pipeline (it now
  applies a BT.2020 → BT.709 primary matrix before the curve and uses an
  OKLch soft-compress instead of zentone's `soft_clip_knee_strip` at the
  output). Existing call sites only need to swap the import line.
- Bt2446A-only examples (`examples/bt2446a_throughput.rs`,
  `examples/hdr_tone_map_reshoot_2446.rs`) removed; throughput / shootout
  work for that curve now belongs in the convert crate. Multi-curve
  shootout examples (`hdr_tone_map_shootout`, `hdr_tone_map_shootout_full`)
  were updated to import `Bt2446A` from `zenpixels_convert::hdr` and still
  build under `--features hdr-shootout`.

### Changed

- **deps: migrate to published `zencodec 0.1.24`; drop the git-rev patch.**
  Removed the `[patch.crates-io] zencodec = { git = … }` override now that
  `zencodec 0.1.24` is on crates.io. zencodec is not a direct dependency — it
  only enters the graph through the dev-only `zencodecs` pull behind the
  `hdr-shootout` example — and that transitive edge now resolves zencodec from
  the registry (`source = registry+…` in `Cargo.lock`). The remaining git
  overrides (`zenjpeg`, `zenpixels`, `zenpixels-convert`, `ultrahdr-core`,
  `heic`, `rav1d-safe`) are unchanged; their mains aren't published yet. No
  code changes — zentone reads no zencodec `estimate` / `ResourceEstimate` API.

- **`HdrToSdr::new(source_peak_nits)` now uses `Bt2446A` instead of `Möbius` as
  the internal tone-mapping curve**, based on the 76-sample HDR shootout
  ([commit `8737bdd`](../commit/8737bdd) — `benchmarks/hdr_tone_map_shootout_full_2026-06-20.md`).
  Median ΔE2000 to producer-graded SDR drops from ~16.65 to 3.17 — a ~5×
  improvement at the median under the production `measure_robust` peak
  method, across both UltraHDR JPEG and iPhone HEIC sources. The Möbius
  variant ([`ToneMapCurve::Mobius`](src/curves.rs)) stays selectable for
  callers who specifically need libplacebo-compatible HDR-playback
  behavior (mpv/VLC/FFmpeg parity); `HdrToSdr` targets the distinct
  "match what users see in their phone/camera gallery after the device
  ISP grades the SDR" intent. The `knee_tone` field is dropped because
  Bt2446A's EETF is fully parameterized by `(source_peak_nits,
  target_peak_nits)` and doesn't expose a Möbius-style knee. `knee_gamut`
  stays for the soft-clip-knee post-process.

### Performance

- **`dev/shootout/src/bin/hdr_tone_map_shootout_audited.rs`: SIMD-accelerated metric
  pipeline + 5 GB-capped streaming layout.** Memory peak drops from
  ~32 GB to ~4.9 GB (≈85% reduction) on the full 76-sample × 80-cell
  workload by streaming per-chunk Lab + OKLab + ΔE2000 + ΔE_OK + sRGB-u8
  PSNR through L2-resident scratch (~580 KB/worker) instead of materializing
  290-MB Lab/OKLab/sRGB buffers per cell. SIMD wins: `linear-srgb`'s
  AVX-512/AVX2 batched `linear_to_srgb_u8_slice` (PSNR encode), f32
  `oklab::fast_cbrt` (~22-bit precision) replacing f64 cbrt in the Lab D65
  transform, and the pre-batched Lab/OKLab strip kernels that vectorize
  the matrix-mul portion. Candidate + rotation buffers reused across the
  80 curves per sample (allocated once, not 80×). Rayon outer pool capped
  to 6 threads. Parity within the brief's gate (`mean_de2000` ±0.01,
  `de_ok_mean` ±0.001). Result CSV:
  [`benchmarks/hdr_tone_map_shootout_full_2026-06-22_v3_simd.csv`](benchmarks/hdr_tone_map_shootout_full_2026-06-22_v3_simd.csv).
  The v2 CSV at `..._v2.csv` is preserved alongside for diffing.

- **`Bt2446A::map_strip_simd` is ~2.3× faster** (111 → 258 Mpix/s
  measured on Zen 4 / AMD Ryzen 9 7950X w/ AVX-512; `RUSTFLAGS="-C target-cpu=native"`).
  The kernel now resolves to `f32x16` ops on AVX-512 hardware (was f32x8
  only), every transcendental switches to its `_unchecked` variant (inputs
  are pre-clamped to `pos_eps`), and the BT.1886 EOTF (`x^2.4`) uses a
  degree-7 monomial polynomial evaluated via Estrin's method in place of
  three serial `pow_midp` calls — critical-path latency drops from ~28 to
  ~12 cycles per channel. Approximation error 5.88e-5 vs `libm::powf`,
  10× inside the SIMD parity tolerance and ~3000× tighter than the
  perceptual delta the regression tests fence. Scalar `map_rgb` path
  keeps `libm::powf` for bit-exact reproducibility — only the SIMD strip
  kernel uses the polynomial. Bench harness:
  `examples/bt2446a_throughput.rs`, results:
  [`benchmarks/bt2446a_throughput_2026-06-20.md`](benchmarks/bt2446a_throughput_2026-06-20.md).
  Since `HdrToSdr` now defaults to `Bt2446A` on every web HDR→SDR
  conversion, this speedup is on the hot path for every served image.

### Investigation

- **Polyfit replacement for the last `pow_midp_unchecked(1/2.4)` in
  `Bt2446A::map_strip_simd`'s input transfer: tried, doesn't beat the
  baseline.** Investigation log: appended section to
  [`benchmarks/bt2446a_throughput_2026-06-20.md`](benchmarks/bt2446a_throughput_2026-06-20.md).
  Reproducible fitting tool at `dev/shootout/src/bin/fit_pow_inv_24.rs` (gated on the
  `__polyfit-tools` dev feature). Summary: a sqrt-substituted piecewise
  monomial of `√x` for `x^(1/2.4)` can hit 3.4e-4 max abs error on
  `[0, 12]` as a 2-piece (eps=0.07, deg 7 + deg 10), but the BT.2446-A
  kernel's downstream `(b_p - y_p)` Cb/Cr cancellation amplifies that to
  5.2e-4 in the output — just over the 5e-4 × magnitude SIMD parity
  tolerance. A 3-piece (eps=0.05/0.30, deg 7/9/11) fixes the precision
  (2.16e-4 max output error) but regresses throughput from 258 → 203
  Mpix/s (-21%) because the 3 parallel Horner chains create register
  pressure and the deepest chain still has 11 FMA latency vs
  `pow_midp_unchecked`'s shorter dependency-chain depth on Zen 4 V4.
  Decision: keep `pow_midp_unchecked(1/2.4)` for the input transfer.

### Added

- `filmic_narkowicz` input-domain documentation + `narkowicz_input_domain_pins`
  test. Documents the published Krzysztof Narkowicz curve's expectation that
  scene mid-grey land at `x ≈ 0.18` (output ≈ 0.267) and pins the curve
  output at canonical input points (0.05 / 0.18 / 0.50 / 1.0 / 2.0) so future
  investigators don't re-derive these by hand. Also explains why
  `dev/shootout/src/bin/hdr_tone_map_shootout_full.rs` scored Narkowicz at ΔE2000 ≈ 22.4
  on producer-graded SDR (the shootout's `* 2.03` input scale over-exposes
  the curve by 2x; and Narkowicz's filmic look — deep toe, saturated shoulder
  — diverges from camera-ISP-graded SDR even when correctly exposed). The
  curve itself is bit-exact per the published formula
  (`tests/cross_reference.rs::narkowicz_matches_reference`); no code change.
- `dev/shootout/src/bin/hdr_tone_map_shootout_full.rs` (dev-only, `hdr-shootout` feature) — extended HDR→SDR
  shootout running on the 76-sample imazen-26 corpus subset that carries gain maps (UltraHDR JPEG +
  iPhone HEIC), against 3 source-peak measurement methods (`measure_max` / `measure_robust` /
  `measure_max_smoothed`) × 20 curve cells. CSV + bench markdown at
  `benchmarks/hdr_tone_map_shootout_full_2026-06-20.{csv,md}`. Honours the post-`73891efc` HdrToSdr
  contract: source-normalized input fed straight into `apply_strip`. Dev-deps additions: `heic-decode`
  feature on the path-`zencodecs` dev-dep + `heic = { git = ".../heic" }` patch override (heic 0.2.0
  on crates.io is yanked).
- `ToneMapCurve::Mobius { source_peak, knee }` — port of libplacebo's
  `mobius()` (the production HDR-playback default across mpv, VLC,
  FFmpeg, and Plex). `M(x) = scale · (x + a) / (x + b)` for `x > knee`,
  identity below; coefficients solve `M(knee) = knee`, `M(source_peak) =
  1.0`, `M'(knee) = 1.0` — continuous and C¹-smooth. Default knee
  `0.30` matches libplacebo's `linear_knee`. Input is per-channel
  normalized so `1.0` is the SDR target peak; pass `source_peak =
  source_peak_nits / target_peak_nits`. Per-channel evaluation
  re-associates the rational form to stay finite at `f32::MAX`.
- `gamut::soft_clip_knee(rgb, knee)` + `gamut::soft_clip_knee_strip` —
  hue-preserving rational knee rolloff. Identity below `knee` on every
  channel; above, a single per-pixel scale on the max channel pulls all
  channels toward `1.0`, preserving channel ratios (so hue is held
  exactly). Negatives clamped to 0 first (same convention as
  `soft_clip`). C¹-smooth at the knee; output guaranteed in `[0, 1]` for
  any non-negative input when `knee < 1`. Cheap enough to ship without a
  dedicated SIMD tier — LLVM auto-vectorises the inner loop.
- `HdrToSdr { source_peak_nits, target_peak_nits, knee_tone, knee_gamut }`
  — one-call HDR→SDR wrapper: Möbius tone-map → `soft_clip_knee`.
  Production defaults are `target_peak_nits = 100`, `knee_tone = 0.30`,
  `knee_gamut = 0.95`. Source peak is **caller-provided** — `zentone`
  stays dep-free of `zenpixels-convert` per the workspace architecture
  (zentone owns HDR algorithms, CLL measurement lives in
  `zenpixels_convert::hdr::measure`). Skips tone mapping when
  `source_peak_nits <= target_peak_nits` (input already fits target).
  Gamut conversion (e.g. BT.2020 → BT.709) is the caller's
  responsibility before `apply_strip`; this struct only handles
  luminance compression + gamut-edge soft-clip in the target gamut.
  Exposes `apply_strip(&mut [[f32; 3]])` and `apply_rgb([f32; 3])`.

### Changed

- Unified the last two internal `channels: usize` parameters to `u8` (the private `CellGrid::add_row` and a gainmap test helper), so every `channels` count crate-wide is now `u8`. No public-API impact; completes the #23 unification.
- Exclude `tests/` and `.gitignore` from the published crate package to reduce crate download size (~234 KB saved); `benches/` retained due to explicit `[[bench]]` targets in Cargo.toml.
- Refreshed `README.md` and the `Cargo.toml` `description` to reflect the post-`Bt2446A`-graduation surface — the curve table now points BT.2446 Method A at `zenpixels-convert`, the in-development warning is dated to June 2026, and the deprecated Reinhard family is called out alongside the recommended `Bt2446A` replacement.
- Dev-dependencies `zenpixels-convert` + `zenpixels` switched from `version = "0.2.15"` to `path = "../zenpixels/..."` so `cargo package` resolves cleanly while the latest sibling APIs (e.g. the `hdr-experimental` feature) are still pre-publish on those crates. Removed the now-unnecessary `[patch.crates-io] zenpixels` / `zenpixels-convert` entries (path deps don't need them); the remaining `zenjpeg` / `ultrahdr-core` / `rav1d-safe` / `heic` patches stay for the transitive `zencodecs` graph the `hdr-shootout` example pulls.
- Fixed two broken intra-doc-links (`tests/cross_reference.rs::narkowicz_matches_reference` on `curves::filmic_narkowicz` was a path that rustdoc can't resolve, now plain text; the `HdrToSdr` link on `gamut::soft_clip_knee` pointed at the now-removed wrapper, redirected to `zenpixels_convert::hdr::HdrToSdr`). `cargo doc --no-deps --features experimental` is warning-free.

### Fixed

- **`HdrToSdr` input normalization now matches its docstring** — the
  wrapper previously passed source-normalized input (`1.0 = source_peak_nits`,
  max ≈ 1.0) straight to `ToneMapCurve::Mobius`, which expects
  target-normalized input (`1.0 = target_peak_nits`, max = `source/target`
  ratio). Result: Möbius's knee + rolloff branch was effectively dead,
  because the input range stayed inside `[0, 1]` instead of stretching to
  `[0, peak]` where the rolloff is supposed to act. Surfaced by the HDR
  cross-curve shootout on real UltraHDR samples (commit `1cb3d51` — the
  validation example pre-multiplied by `peak` to work around the bug).
  Fix: `apply_strip` / `apply_rgb` now rescale source-norm input to
  target-norm before feeding Möbius (`px *= peak`), so the caller side of
  the API matches the documented contract. Existing tests updated to use
  source-normalized inputs; new `mobius_knee_actually_fires` regression
  test pins the bug.

- **`Bt2446A` — output is now linear-light, not gamma-encoded** (third
  algorithm bug against ITU-R BT.2446-1 §4, caught on the 76-sample
  imazen-26 HDR shootout where `Bt2446A` ranked dead last out of 20
  curves with median ΔE2000 ≈ 23 vs producer-graded SDR). The spec's
  §4.1 pipeline gamma-encodes `R/G/B` with `^(1/2.4)` at step 1, runs
  the tone curve in gamma + Y'Cb'Cr' domain, and emits gamma-encoded
  `R'_TMO G'_TMO B'_TMO` (Table 3's "Colour space conversion" note: the
  outputs are R'G'B' per BT.2020 Table 4 — primed = gamma). The `ToneMap`
  trait contract is linear-light in / linear-light out (matching
  `Bt2446B` / `Bt2446C` / `Bt2408`, all of which operate end-to-end in
  linear-light). Pre-fix, the gamma-encoded output was treated as
  linear by the consumer and then double-gamma-encoded into sRGB,
  pushing every pixel far too bright. Fix: apply the BT.1886 EOTF
  (`^2.4`) to each output channel at the end of `map_rgb` and the SIMD
  `bt2446a_tier` kernel — the same closing step libplacebo applies via
  `bt1886_eotf` in `tone_mapping.c:525`. New regression test
  `output_is_linear_light_not_gamma_encoded` pins mid-grey HDR 0.18 →
  linear SDR ≈ 0.37 (was 0.66 gamma) and guards the pre-fix value.
- **`Bt2446A` — corrected two algorithm bugs against ITU-R BT.2446-1 §4
  and the libplacebo reference implementation.** Both silently
  miscalibrated the HDR→SDR mapping; the existing tests were loose
  enough not to catch them.
  - **`ρ_H` / `ρ_S` exponent**: `(L_peak / 10 000)^2.4` →
    `(L_peak / 10 000)^(1/2.4)`. Pre-fix `ρ_H` at 1000 nits was ~1.13
    (vs the correct ~13.26), which made the log-compression step a
    near-identity and let HDR-mid-grey land roughly half a stop too dark.
  - **G' channel YCbCr→RGB coefficients**:
    `(0.16455 / 0.6780) · Cb + (0.57135 / 0.6780) · Cr` →
    `0.16455 · Cb + 0.57135 · Cr`. The constants `0.16455` and `0.57135`
    are already `2·Kb·(1-Kb)/Kg` and `2·Kr·(1-Kr)/Kg` for BT.2020
    (already divided by `Kg = 0.6780`); dividing again made the green
    channel ~1.47× off and shifted hue on saturated content. Same bug
    in `simd::curves::bt2446a_tier` (SIMD splat and scalar tail both).
  - Added regression tests: `rho_hdr_matches_itu_reference_values`
    (pins `ρ_H ≈ 13.26` at 1000 nits and `33` at 10 000 nits per the
    spec), `libplacebo_parity_eetf_only` (compares the per-channel EETF
    against the published libplacebo formula across 12 sample points × 3
    peak configurations), `ycbcr_inverse_matrix_round_trips_at_y_tmo_passthrough`
    (pins the G' coefficient correctness independent of tone curve).
- Tone-map curves no longer emit non-finite (`NaN`/`±Inf`) output for finite input, and the scalar `map_rgb` now agrees with the SIMD `map_row` on extreme/negative inputs (found by the fuzz farm, zentone#21). `ExtendedReinhard` overflowed `l_in·(1 + l_in/l_max²)` to `+Inf` for large luminance (reassociated to keep intermediates finite); `ExtendedReinhard`/`ReinhardJodie`/`TunedReinhard` now clamp channels to non-negative linear light in both scalar and SIMD paths (the SIMD row path already clamped, so the two diverged on negatives). Regression: `tone_map::tests::all_curves_finite_and_parity_on_extreme_inputs` + `fuzz/regression/fuzz_curves_extreme_reinhard_zentone21`.

## [0.1.0] - 2026-04-26

First publish to crates.io.

### Changed

- Pipeline functions (`tonemap_pq_row_simd`, `tonemap_pq_rgba_row_simd`,
  `tonemap_hlg_row_simd`, `tonemap_hlg_rgba_row_simd`,
  `tonemap_pq_to_srgb8_row_simd`, `tonemap_pq_to_srgb8_rgba_row_simd`) take
  `&mut TonemapScratch` as the first argument and internally chunk the
  input by `scratch.chunk_size()`. Caps working-set memory regardless of
  input strip length and eliminates the remaining per-call `Vec`
  allocations in the RGBA + sRGB8 paths. Verified by
  `pipeline_memory_bounded_by_chunk_size` and
  `pipeline_chunk_size_invariance` in `tests/simd_parity.rs`.

### Added

- `TonemapScratch` (re-exported from crate root) — reusable scratch buffers
  + chunk-size policy for the SIMD pipelines. Default chunk size 4096
  pixels (~48 KiB working set, fits L2). `with_chunk_size(...)` for tuning.
- `gainmap` module: stable home for `LumaToneMap`, `LumaGainMapSplitter`,
  `SplitConfig`, `SplitStats`, `LumaFn`, `Bt2408Yrgb`, `ExtendedReinhardLuma`,
  and a built-in `HableFilmic` curve. Graduates from `experimental::gain_map`,
  no longer requires the `experimental` feature.
- `HableFilmic` — the GDC-2010 Uncharted 2 filmic curve. Useful zero-config
  default for HDR encoding without external content metadata.
- `simd::*` curve kernels migrated to `#[archmage::magetypes(...)]`. Lower
  LOC, broader arch coverage (V4/V3/NEON/WASM128/scalar where supported,
  V3+NEON+WASM128+scalar for transcendental-using curves) (7975f11).
- `gamut::apply_matrix_row_simd`, `gamut::apply_matrix_row_simd_rgba` —
  3x3 RGB matrix over an RGB or RGBA strip, vectorized (7576353).
- `gamut::soft_clip_row_simd` — vectorized hue-preserving soft clip
  (7576353).
- `gamut::is_out_of_gamut_mask_simd` — per-pixel 1.0/0.0 mask, vectorized
  (7576353).
- `hlg::hlg_ootf_row_simd`, `hlg::hlg_inverse_ootf_row_simd` —
  chromaticity-preserving HLG OOTF forward/inverse over a strip (7576353).
- `hlg::hlg_ootf_approx_row_simd`, `hlg::hlg_inverse_ootf_approx_row_simd`
  — per-channel libultrahdr-compat OOTF over a strip (7576353).
- `pipeline::tonemap_pq_row_simd`, `pipeline::tonemap_pq_rgba_row_simd`
  — fused PQ → tone-map → BT.709 → soft-clip kernel for `&[[f32; 3]]` /
  `&[[f32; 4]]` strips (206cf39).
- `pipeline::tonemap_hlg_row_simd`, `pipeline::tonemap_hlg_rgba_row_simd`
  — fused HLG → tone-map → BT.709 → soft-clip kernel for f32 strips
  (206cf39).
- `pipeline::tonemap_pq_to_srgb8_row_simd`,
  `pipeline::tonemap_pq_to_srgb8_rgba_row_simd` — fused PQ → tone-map →
  sRGB-encoded `u8` strip kernels (206cf39).
- `ToneMap::map_strip_simd` — provided trait method that operates on a
  `&mut [[f32; 3]]` strip; default implementation calls `map_rgb` per
  pixel (206cf39).
- `Bt2408Tonemapper::map_strip_simd`, `Bt2446A::map_strip_simd`,
  `Bt2446B::map_strip_simd`, `Bt2446C::map_strip_simd`,
  `CompiledFilmicSpline::map_strip_simd` — SIMD overrides that
  short-circuit the per-pixel default (b190c0e).
- API tier section in the crate-level rustdoc landing page distinguishing
  hot-path strip APIs, reference per-pixel functions, and experimental
  surface (this release).
- `benches/pipeline_bench.rs` — scalar-vs-SIMD bench harness covering
  PR1 curve kernels (regression gate), PR2 building blocks
  (`apply_matrix_row_simd`, `soft_clip_row_simd`, `hlg_ootf_*_row_simd`),
  PR4 stateful curve `map_strip_simd` overrides at three strip widths
  (256/1024/4096), and one end-to-end `tonemap_pq_to_srgb8_row_simd`
  pair. Results checked into `benchmarks/zentone_simd_*.csv`. SIMD wins
  every cell, range 1.21× (BT.2446B) – 26.97× (HLG OOTF approx),
  median 2.25×.

### Changed

- `LumaToneMap` and the splitter API moved from `zentone::experimental::gain_map::*`
  to `zentone::*` (re-exported from the new `gainmap` module). The
  `experimental::gain_map::*` paths are removed; users on `experimental`
  feature gating should update their imports.
- `ToneMap` trait now exposes `map_strip_simd` as a provided method.
  Default behavior is preserved (per-pixel loop over `map_rgb`); existing
  implementors do not need to override it (206cf39).

### Fixed

- `gamut::soft_clip` mishandled the `r == g == b > 1` branch — only `r`
  and `g` were clamped, leaving `b` over-range. The new SIMD kernel always
  clamped correctly; the per-pixel reference now matches (7576353).
- `gamut::soft_clip` also mishandled `r >= g == b` with `r > 1` (e.g.
  HDR-saturated red after BT.709 conversion): previously mapped all three
  channels to `min(r, 1)` (white). Now routes through `clip_sorted` like
  every other branch and produces the correct hue-preserving clipped red
  (206cf39).
- ARM NEON regression in `simd::reinhard_jodie_*_tier`,
  `simd::narkowicz_*_tier`, and `simd::hable_*_tier`: extreme inputs
  (negative for ReinhardJodie, near `f32::MAX` for Narkowicz/Hable)
  produced NaN on aarch64. The trailing `.min(one).max(zero)` masks NaN
  to a finite value on x86 SSE/AVX (`_mm_min_ps` returns the second
  operand on NaN) but ARM `vminq_f32` propagates NaN, exposing
  -1/0 → ±Inf and Inf/Inf → NaN paths the scalar reference avoids via
  early-out. SIMD kernels now pre-clamp inputs to a finite, in-domain
  range matching the scalar's effective domain so NaN never enters the
  arithmetic. Caught by `tests/bruteforce_robustness.rs`.

### Removed

- `pipeline::tonemap_pq_to_linear_srgb` — superseded by
  `pipeline::tonemap_pq_row_simd` in this release.
- `pipeline::tonemap_pq_to_srgb8` — superseded by
  `pipeline::tonemap_pq_to_srgb8_row_simd` in this release.
- `pipeline::tonemap_hlg_to_linear_srgb` — superseded by
  `pipeline::tonemap_hlg_row_simd` in this release.

The `&[f32]` + `channels: u8` forms are no longer present; migrate to the
SIMD strip-form siblings (`&[[f32; 3]]` / `&[[f32; 4]]`).
