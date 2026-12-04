//! Plain binary checkpoint ABI (`manifest.tsv` + `parameters.f32`) and
//! caller-supplied parameter store with strict validation.
//!
//! Directory layout:
//! - `manifest.tsv`: `name<TAB>shape<TAB>offset_f32<TAB>length_f32`
//!   (`shape` is comma-delimited positive integers, or empty for scalar).
//! - `parameters.f32`: one concatenated little-endian IEEE 754 `f32` buffer.

use core::fmt;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use whereat::prelude::*;

use crate::try_alloc_zeroed_f32;

/// One entry in `manifest.tsv`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ManifestEntry {
    pub(crate) name: String,
    pub(crate) shape: Vec<usize>,
    pub(crate) offset_f32: usize,
    pub(crate) length_f32: usize,
}

/// Errors returned while loading or binding model parameters.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum CheckpointError {
    /// Filesystem I/O failure.
    Io(String),
    /// Malformed `manifest.tsv` syntax or numbers.
    MalformedManifest {
        /// 1-based line number.
        line: usize,
        /// Description of the parse failure.
        message: String,
    },
    /// Duplicate tensor name in manifest.
    DuplicateTensor(String),
    /// Shape contains a zero dimension or overflows `usize`.
    InvalidShape {
        /// Offending tensor name.
        name: String,
        /// Shape dimensions.
        shape: Vec<usize>,
    },
    /// Manifest `length_f32` does not equal `product(shape)`.
    LengthShapeMismatch {
        /// Offending tensor name.
        name: String,
        /// Product of declared shape.
        expected: usize,
        /// Declared `length_f32`.
        declared: usize,
    },
    /// `parameters.f32` byte size is not a multiple of 4.
    UnalignedParameterBuffer(usize),
    /// Tensor slice `[offset_f32..offset_f32 + length_f32]` exceeds buffer bounds.
    OutOfBounds {
        /// Offending tensor name.
        name: String,
        /// Slice start.
        offset_f32: usize,
        /// Slice length.
        length_f32: usize,
        /// Available `f32` count.
        buffer_len: usize,
    },
    /// Two tensors occupy intersecting ranges in the parameter buffer.
    OverlappingTensors {
        /// Tensor with the earlier offset.
        first: String,
        /// Tensor with the later offset.
        second: String,
    },
    /// A parameter tensor contains `NaN` or `±Inf`.
    NonFiniteParameter {
        /// Offending tensor name.
        name: String,
        /// First non-finite element index within the tensor.
        index: usize,
    },
    /// A required tensor is missing from the parameter store.
    MissingTensor(String),
    /// Bound tensor has an unexpected shape.
    UnexpectedShape {
        /// Offending tensor name.
        name: String,
        /// Human-readable expected shape description.
        expected: String,
        /// Actual tensor shape.
        actual: Vec<usize>,
    },
    /// Fallible buffer allocation failed.
    OutOfMemory {
        /// Requested allocation size in bytes.
        requested_bytes: usize,
    },
}

impl fmt::Display for CheckpointError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "checkpoint I/O error: {msg}"),
            Self::MalformedManifest { line, message } => {
                write!(f, "manifest.tsv line {line}: {message}")
            }
            Self::DuplicateTensor(name) => write!(f, "duplicate tensor '{name}' in manifest"),
            Self::InvalidShape { name, shape } => {
                write!(f, "invalid shape {shape:?} for tensor '{name}'")
            }
            Self::LengthShapeMismatch {
                name,
                expected,
                declared,
            } => write!(
                f,
                "tensor '{name}': shape product {expected} != declared length_f32 {declared}"
            ),
            Self::UnalignedParameterBuffer(bytes) => {
                write!(
                    f,
                    "parameters.f32 length {bytes} bytes is not a multiple of 4"
                )
            }
            Self::OutOfBounds {
                name,
                offset_f32,
                length_f32,
                buffer_len,
            } => write!(
                f,
                "tensor '{name}' slice [{offset_f32}..+{length_f32}] exceeds buffer len {buffer_len}"
            ),
            Self::OverlappingTensors { first, second } => {
                write!(f, "tensor ranges for '{first}' and '{second}' overlap")
            }
            Self::NonFiniteParameter { name, index } => {
                write!(
                    f,
                    "tensor '{name}' contains non-finite value at index {index}"
                )
            }
            Self::MissingTensor(name) => write!(f, "missing required tensor '{name}'"),
            Self::UnexpectedShape {
                name,
                expected,
                actual,
            } => write!(
                f,
                "tensor '{name}': expected shape {expected}, got {actual:?}"
            ),
            Self::OutOfMemory { requested_bytes } => {
                write!(f, "out of memory allocating {requested_bytes} bytes")
            }
        }
    }
}

impl std::error::Error for CheckpointError {}

/// Immutable, validated collection of named `f32` parameter tensors.
///
/// Construct in memory via [`ParameterStoreBuilder`] or load from the directory ABI
/// via [`ParameterStore::load_dir`].
#[derive(Debug, Clone)]
pub struct ParameterStore {
    entries: BTreeMap<String, ManifestEntry>,
    data: Vec<f32>,
}

impl ParameterStore {
    /// Load and validate `manifest.tsv` and `parameters.f32` from `dir`.
    pub fn load_dir(dir: &Path) -> Result<Self, At<CheckpointError>> {
        let manifest_path = dir.join("manifest.tsv");
        let params_path = dir.join("parameters.f32");

        let manifest_text = fs::read_to_string(&manifest_path).map_err(|e| {
            at!(CheckpointError::Io(format!(
                "failed reading {}: {e}",
                manifest_path.display()
            )))
        })?;
        let param_bytes = fs::read(&params_path).map_err(|e| {
            at!(CheckpointError::Io(format!(
                "failed reading {}: {e}",
                params_path.display()
            )))
        })?;

        let entries = parse_manifest(&manifest_text).at()?;
        let (chunks, rem) = param_bytes.as_chunks::<4>();
        if !rem.is_empty() {
            return Err(at!(CheckpointError::UnalignedParameterBuffer(
                param_bytes.len()
            )));
        }
        let mut data = try_alloc_zeroed_f32(chunks.len())
            .map_err(|requested_bytes| at!(CheckpointError::OutOfMemory { requested_bytes }))?;
        for (dst, &c) in data.iter_mut().zip(chunks.iter()) {
            *dst = f32::from_le_bytes(c);
        }

        Self::from_parts(entries, data).at()
    }

    /// Construct a validated [`ParameterStore`] from manifest entries and parameter data.
    pub(crate) fn from_parts(
        entries: Vec<ManifestEntry>,
        data: Vec<f32>,
    ) -> Result<Self, At<CheckpointError>> {
        let mut map = BTreeMap::new();
        for entry in entries {
            if entry.name.is_empty() {
                return Err(at!(CheckpointError::MalformedManifest {
                    line: 0,
                    message: "empty tensor name".to_string(),
                }));
            }
            if map.contains_key(&entry.name) {
                return Err(at!(CheckpointError::DuplicateTensor(entry.name)));
            }
            let expected_len = shape_product(&entry.shape).ok_or_else(|| {
                at!(CheckpointError::InvalidShape {
                    name: entry.name.clone(),
                    shape: entry.shape.clone(),
                })
            })?;
            if expected_len != entry.length_f32 {
                return Err(at!(CheckpointError::LengthShapeMismatch {
                    name: entry.name,
                    expected: expected_len,
                    declared: entry.length_f32,
                }));
            }
            let end = entry
                .offset_f32
                .checked_add(entry.length_f32)
                .filter(|&e| e <= data.len())
                .ok_or_else(|| {
                    at!(CheckpointError::OutOfBounds {
                        name: entry.name.clone(),
                        offset_f32: entry.offset_f32,
                        length_f32: entry.length_f32,
                        buffer_len: data.len(),
                    })
                })?;

            let slice = &data[entry.offset_f32..end];
            for (idx, &v) in slice.iter().enumerate() {
                if !v.is_finite() {
                    return Err(at!(CheckpointError::NonFiniteParameter {
                        name: entry.name,
                        index: idx,
                    }));
                }
            }
            map.insert(entry.name.clone(), entry);
        }
        let mut by_offset: Vec<_> = map.values().collect();
        by_offset.sort_unstable_by_key(|entry| entry.offset_f32);
        for neighbors in by_offset.windows(2) {
            let first = neighbors[0];
            let second = neighbors[1];
            // from_parts checked both endpoints against the buffer above.
            if first.offset_f32 + first.length_f32 > second.offset_f32 {
                return Err(at!(CheckpointError::OverlappingTensors {
                    first: first.name.clone(),
                    second: second.name.clone(),
                }));
            }
        }
        Ok(Self { entries: map, data })
    }

    /// Check whether a tensor with `name` exists in the store.
    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    /// Look up a tensor's shape and slice by exact name.
    pub fn get(&self, name: &str) -> Option<(&[usize], &[f32])> {
        let e = self.entries.get(name)?;
        Some((
            &e.shape,
            &self.data[e.offset_f32..e.offset_f32 + e.length_f32],
        ))
    }

    /// Total number of named tensors in the store.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the store contains no tensors.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Total number of `f32` elements across all manifest entries.
    pub fn total_declared_f32s(&self) -> usize {
        self.entries.values().map(|e| e.length_f32).sum()
    }

    /// Iterate over all tensor names in deterministic order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    /// Write this store out in the directory ABI (`manifest.tsv` + `parameters.f32`).
    pub fn save_dir(&self, dir: &Path) -> Result<(), At<CheckpointError>> {
        fs::create_dir_all(dir).map_err(|e| {
            at!(CheckpointError::Io(format!(
                "failed creating {}: {e}",
                dir.display()
            )))
        })?;

        let mut manifest = String::from("name\tshape\toffset_f32\tlength_f32\n");
        let mut bytes = Vec::with_capacity(self.total_declared_f32s() * 4);
        let mut offset = 0usize;

        for (name, entry) in &self.entries {
            let shape_str = entry
                .shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            manifest.push_str(&format!(
                "{name}\t{shape_str}\t{offset}\t{}\n",
                entry.length_f32
            ));
            let slice = &self.data[entry.offset_f32..entry.offset_f32 + entry.length_f32];
            for &v in slice {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            offset += entry.length_f32;
        }

        fs::write(dir.join("manifest.tsv"), manifest).map_err(|e| {
            at!(CheckpointError::Io(format!(
                "failed writing manifest.tsv: {e}"
            )))
        })?;
        fs::write(dir.join("parameters.f32"), bytes).map_err(|e| {
            at!(CheckpointError::Io(format!(
                "failed writing parameters.f32: {e}"
            )))
        })?;
        Ok(())
    }
}

/// Helper for building in-memory [`ParameterStore`] instances cleanly (e.g. in tests).
#[derive(Debug, Default)]
pub struct ParameterStoreBuilder {
    entries: Vec<ManifestEntry>,
    data: Vec<f32>,
}

impl ParameterStoreBuilder {
    /// Create an empty builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a named tensor with `shape` and `values`.
    pub fn add(
        &mut self,
        name: impl Into<String>,
        shape: Vec<usize>,
        values: Vec<f32>,
    ) -> &mut Self {
        let offset_f32 = self.data.len();
        let length_f32 = values.len();
        self.data.extend_from_slice(&values);
        self.entries.push(ManifestEntry {
            name: name.into(),
            shape,
            offset_f32,
            length_f32,
        });
        self
    }

    /// Finalize and validate the [`ParameterStore`].
    pub fn build(self) -> Result<ParameterStore, At<CheckpointError>> {
        ParameterStore::from_parts(self.entries, self.data).at()
    }
}

/// Stateful binder that fetches tensors from a [`ParameterStore`] and records which
/// names were consumed, supporting strict validation of bound model graphs.
pub(crate) struct Binder<'a> {
    store: &'a ParameterStore,
    consumed: BTreeSet<String>,
}

impl<'a> Binder<'a> {
    /// Create a new binder backed by `store`.
    pub(crate) fn new(store: &'a ParameterStore) -> Self {
        Self {
            store,
            consumed: BTreeSet::new(),
        }
    }

    /// Check whether `name` is present in the underlying store.
    pub(crate) fn contains(&self, name: &str) -> bool {
        self.store.contains(name)
    }

    /// Fetch a required tensor and validate its exact `expected_shape`.
    pub(crate) fn require_exact(
        &mut self,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<Vec<f32>, At<CheckpointError>> {
        let (shape, data) = self
            .store
            .get(name)
            .ok_or_else(|| at!(CheckpointError::MissingTensor(name.to_string())))?;
        if shape != expected_shape {
            return Err(at!(CheckpointError::UnexpectedShape {
                name: name.to_string(),
                expected: format!("{expected_shape:?}"),
                actual: shape.to_vec(),
            }));
        }
        self.consumed.insert(name.to_string());
        Ok(data.to_vec())
    }

    /// Fetch an optional tensor (e.g., conv/dense bias) and validate its exact shape if present.
    pub(crate) fn optional_exact(
        &mut self,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<Option<Vec<f32>>, At<CheckpointError>> {
        let Some((shape, data)) = self.store.get(name) else {
            return Ok(None);
        };
        if shape != expected_shape {
            return Err(at!(CheckpointError::UnexpectedShape {
                name: name.to_string(),
                expected: format!("{expected_shape:?}"),
                actual: shape.to_vec(),
            }));
        }
        self.consumed.insert(name.to_string());
        Ok(Some(data.to_vec()))
    }

    /// Fetch a required 4D OIHW conv weight whose `c_out` is inferred from the checkpoint,
    /// validating `c_in_per_group`, `kh`, `kw`.
    pub(crate) fn require_conv4d_infer_cout(
        &mut self,
        name: &str,
        expected_cin_per_group: usize,
        expected_kh: usize,
        expected_kw: usize,
    ) -> Result<(usize, Vec<f32>), At<CheckpointError>> {
        let (shape, data) = self
            .store
            .get(name)
            .ok_or_else(|| at!(CheckpointError::MissingTensor(name.to_string())))?;
        if shape.len() != 4
            || shape[1] != expected_cin_per_group
            || shape[2] != expected_kh
            || shape[3] != expected_kw
        {
            return Err(at!(CheckpointError::UnexpectedShape {
                name: name.to_string(),
                expected: format!(
                    "[C_out, {expected_cin_per_group}, {expected_kh}, {expected_kw}]"
                ),
                actual: shape.to_vec(),
            }));
        }
        self.consumed.insert(name.to_string());
        Ok((shape[0], data.to_vec()))
    }

    /// Fetch a required tensor with arbitrary rank validation, returning `(shape, data)`.
    pub(crate) fn require_any(
        &mut self,
        name: &str,
    ) -> Result<(Vec<usize>, Vec<f32>), At<CheckpointError>> {
        let (shape, data) = self
            .store
            .get(name)
            .ok_or_else(|| at!(CheckpointError::MissingTensor(name.to_string())))?;
        self.consumed.insert(name.to_string());
        Ok((shape.to_vec(), data.to_vec()))
    }

    /// Return names of any tensors in `store` that match `prefix` and were NOT consumed.
    pub(crate) fn unconsumed_with_prefix(&self, prefix: &str) -> Vec<String> {
        self.store
            .names()
            .filter(|n| n.starts_with(prefix) && !self.consumed.contains(*n))
            .map(ToString::to_string)
            .collect()
    }
}

/// Parse `manifest.tsv` text into [`ManifestEntry`] records.
pub(crate) fn parse_manifest(text: &str) -> Result<Vec<ManifestEntry>, At<CheckpointError>> {
    let mut entries = Vec::new();
    for (idx, raw_line) in text.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.trim_end_matches(['\r', '\n']);
        if line.trim().is_empty() || line.trim_start().starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() != 4 {
            return Err(at!(CheckpointError::MalformedManifest {
                line: line_no,
                message: format!("expected 4 tab-separated columns, got {}", cols.len()),
            }));
        }
        // Skip optional header row.
        if entries.is_empty()
            && cols[0].trim() == "name"
            && cols[1].trim() == "shape"
            && cols[2].trim() == "offset_f32"
            && cols[3].trim() == "length_f32"
        {
            continue;
        }

        let name = cols[0].trim().to_string();
        if name.is_empty() {
            return Err(at!(CheckpointError::MalformedManifest {
                line: line_no,
                message: "empty tensor name".to_string(),
            }));
        }
        let shape_str = cols[1].trim();
        let shape = if shape_str.is_empty() {
            Vec::new()
        } else {
            let mut dims = Vec::new();
            for part in shape_str.split(',') {
                let d = part.trim().parse::<usize>().map_err(|e| {
                    at!(CheckpointError::MalformedManifest {
                        line: line_no,
                        message: format!("invalid shape dim '{part}': {e}"),
                    })
                })?;
                if d == 0 {
                    return Err(at!(CheckpointError::MalformedManifest {
                        line: line_no,
                        message: "shape dimension must be >= 1".to_string(),
                    }));
                }
                dims.push(d);
            }
            dims
        };
        let offset_f32 = cols[2].trim().parse::<usize>().map_err(|e| {
            at!(CheckpointError::MalformedManifest {
                line: line_no,
                message: format!("invalid offset_f32 '{}': {e}", cols[2]),
            })
        })?;
        let length_f32 = cols[3].trim().parse::<usize>().map_err(|e| {
            at!(CheckpointError::MalformedManifest {
                line: line_no,
                message: format!("invalid length_f32 '{}': {e}", cols[3]),
            })
        })?;

        entries.push(ManifestEntry {
            name,
            shape,
            offset_f32,
            length_f32,
        });
    }
    Ok(entries)
}

fn shape_product(shape: &[usize]) -> Option<usize> {
    let mut prod = 1usize;
    for &d in shape {
        if d == 0 {
            return None;
        }
        prod = prod.checked_mul(d)?;
    }
    Some(prod)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builder_and_manifest_roundtrip_including_scalar() {
        let mut b = ParameterStoreBuilder::new();
        b.add("scalar.x", vec![], vec![2.5]);
        b.add("conv.weight", vec![2, 1, 3, 3], vec![0.1; 18]);
        b.add("conv.bias", vec![2], vec![0.2, -0.2]);
        let store = b.build().unwrap();
        assert_eq!(store.len(), 3);
        assert_eq!(store.total_declared_f32s(), 21);

        let tmp =
            std::env::temp_dir().join(format!("zentone_neural_ckpt_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        store.save_dir(&tmp).unwrap();
        let reloaded = ParameterStore::load_dir(&tmp).unwrap();
        let _ = fs::remove_dir_all(&tmp);

        assert_eq!(reloaded.len(), 3);
        assert_eq!(reloaded.get("scalar.x").unwrap().0, &[] as &[usize]);
        assert_eq!(reloaded.get("scalar.x").unwrap().1, &[2.5]);
        assert_eq!(reloaded.get("conv.weight").unwrap().0, &[2, 1, 3, 3]);
    }

    #[test]
    fn rejects_overlapping_tensor_ranges_in_any_manifest_order() {
        let first = ManifestEntry {
            name: "z.first".into(),
            shape: vec![2],
            offset_f32: 0,
            length_f32: 2,
        };
        let mut second = ManifestEntry {
            name: "a.second".into(),
            shape: vec![2],
            offset_f32: 1,
            length_f32: 2,
        };
        let data = vec![1.0, 2.0, 3.0, 4.0];
        let overlap = ParameterStore::from_parts(vec![second.clone(), first.clone()], data.clone())
            .unwrap_err();
        assert!(matches!(
            overlap.error(),
            CheckpointError::OverlappingTensors { first, second }
                if first == "z.first" && second == "a.second"
        ));

        second.offset_f32 = 2;
        let disjoint = ParameterStore::from_parts(vec![second, first], data).unwrap();
        assert_eq!(disjoint.get("a.second").unwrap().1, &[3.0, 4.0]);
    }

    #[test]
    fn rejects_nonfinite_out_of_bounds_duplicate_and_shape_mismatch() {
        let mut b = ParameterStoreBuilder::new();
        b.add("a", vec![2], vec![1.0, f32::NAN]);
        let nf = b.build().unwrap_err();
        assert!(matches!(
            nf.error(),
            CheckpointError::NonFiniteParameter { name, index: 1 } if name == "a"
        ));

        let dup = ParameterStore::from_parts(
            vec![
                ManifestEntry {
                    name: "x".into(),
                    shape: vec![1],
                    offset_f32: 0,
                    length_f32: 1,
                },
                ManifestEntry {
                    name: "x".into(),
                    shape: vec![1],
                    offset_f32: 0,
                    length_f32: 1,
                },
            ],
            vec![1.0],
        )
        .unwrap_err();
        assert!(matches!(dup.error(), CheckpointError::DuplicateTensor(_)));

        let oob = ParameterStore::from_parts(
            vec![ManifestEntry {
                name: "x".into(),
                shape: vec![4],
                offset_f32: 2,
                length_f32: 4,
            }],
            vec![0.0; 5],
        )
        .unwrap_err();
        assert!(matches!(oob.error(), CheckpointError::OutOfBounds { .. }));

        let bad_len = ParameterStore::from_parts(
            vec![ManifestEntry {
                name: "x".into(),
                shape: vec![2, 3],
                offset_f32: 0,
                length_f32: 5,
            }],
            vec![0.0; 6],
        )
        .unwrap_err();
        assert!(matches!(
            bad_len.error(),
            CheckpointError::LengthShapeMismatch {
                expected: 6,
                declared: 5,
                ..
            }
        ));
    }
}
