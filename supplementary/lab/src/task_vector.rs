//! Task vectors: the difference between an edited model and the model it started from
//! (Ilharco et al., 2023, "Editing Models with Task Arithmetic").
//!
//! Once an edit is saved as a vector it can be scaled (a weaker or stronger version of the
//! edit), negated (the opposite of the edit), and added to other vectors (two edits at once).
//! Whether those combinations behave as hoped is an empirical question; `apply-delta` in
//! the CLI measures it.

use std::fs;
use std::io::{Read, Write};
use std::path::Path;

use loopmind_model::NamedTensor;
use loopmind_train::TrainError;

use crate::tensors::{add_scaled, difference, zeros_like, Weights};

/// `edited - base`.
pub fn task_vector(edited: &[NamedTensor], base: &[NamedTensor]) -> Weights {
    difference(edited, base)
}

/// `alpha * vector`.
pub fn scaled(vector: &[NamedTensor], alpha: f32) -> Weights {
    let mut out = zeros_like(vector);
    add_scaled(&mut out, vector, alpha);
    out
}

/// `-vector`: the edit undone, or its opposite when applied to the base.
pub fn negated(vector: &[NamedTensor]) -> Weights {
    scaled(vector, -1.0)
}

/// `left + right`.
pub fn sum(left: &[NamedTensor], right: &[NamedTensor]) -> Weights {
    let mut out = left.to_vec();
    add_scaled(&mut out, right, 1.0);
    out
}

/// `base + vector`.
pub fn applied(base: &[NamedTensor], vector: &[NamedTensor]) -> Weights {
    sum(base, vector)
}

const MAGIC: &[u8; 4] = b"LMTV";

/// Write a vector: magic `LMTV`, tensor count, then per tensor its name, shape, and
/// little-endian `f32` values. Counts and lengths are little-endian `u32`.
pub fn save(vector: &[NamedTensor], path: &Path) -> Result<(), TrainError> {
    let io = |error: std::io::Error| TrainError::new(format!("{}: {error}", path.display()));
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(io)?;
    }
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&(vector.len() as u32).to_le_bytes());
    for tensor in vector {
        out.extend_from_slice(&(tensor.name.len() as u32).to_le_bytes());
        out.extend_from_slice(tensor.name.as_bytes());
        out.extend_from_slice(&(tensor.shape.len() as u32).to_le_bytes());
        for dim in &tensor.shape {
            out.extend_from_slice(&(*dim as u32).to_le_bytes());
        }
        out.extend_from_slice(&(tensor.values.len() as u32).to_le_bytes());
        for value in &tensor.values {
            out.extend_from_slice(&value.to_le_bytes());
        }
    }
    fs::File::create(path)
        .and_then(|mut file| file.write_all(&out))
        .map_err(io)
}

/// Read a vector written by [`save`].
pub fn load(path: &Path) -> Result<Weights, TrainError> {
    let bad = |what: &str| TrainError::new(format!("{}: {what}", path.display()));
    let mut bytes = Vec::new();
    fs::File::open(path)
        .and_then(|mut file| file.read_to_end(&mut bytes))
        .map_err(|error| bad(&error.to_string()))?;
    let mut at = 0usize;
    let mut take = |count: usize| -> Result<&[u8], TrainError> {
        let slice = bytes
            .get(at..at + count)
            .ok_or_else(|| bad("file is cut short"))?;
        at += count;
        Ok(slice)
    };
    if take(4)? != MAGIC {
        return Err(bad("not a task-vector file"));
    }
    let number = |slice: &[u8]| u32::from_le_bytes(slice.try_into().expect("4 bytes")) as usize;
    let count = number(take(4)?);
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let name_len = number(take(4)?);
        let name =
            String::from_utf8(take(name_len)?.to_vec()).map_err(|_| bad("bad tensor name"))?;
        let dims = number(take(4)?);
        let mut shape = Vec::with_capacity(dims);
        for _ in 0..dims {
            shape.push(number(take(4)?));
        }
        let length = number(take(4)?);
        let values = take(4 * length)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect();
        out.push(NamedTensor {
            name,
            shape,
            values,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensors::tests::matrix;

    #[test]
    fn task_vector_arithmetic_round_trips() {
        let base = vec![matrix("a.weight", 2, &[1.0, 2.0, 3.0, 4.0])];
        let edited = vec![matrix("a.weight", 2, &[1.5, 2.0, 2.0, 4.25])];
        let vector = task_vector(&edited, &base);
        assert_eq!(vector[0].values, [0.5, 0.0, -1.0, 0.25]);
        assert_eq!(applied(&base, &vector), edited);
        // Adding the edit and its negation leaves the base.
        assert_eq!(applied(&base, &sum(&vector, &negated(&vector))), base);
        assert_eq!(scaled(&vector, 2.0)[0].values, [1.0, 0.0, -2.0, 0.5]);
        let path =
            std::env::temp_dir().join(format!("loopmind-lab-delta-{}.bin", std::process::id()));
        save(&vector, &path).unwrap();
        assert_eq!(load(&path).unwrap(), vector);
        fs::write(&path, b"nope").unwrap();
        assert!(load(&path).is_err());
        let _ = fs::remove_file(&path);
    }
}
