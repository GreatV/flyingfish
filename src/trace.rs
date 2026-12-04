use anyhow::{Result, ensure};
use safetensors::{
    Dtype, SafeTensors,
    tensor::{TensorView, serialize_to_file},
};
use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
};

#[derive(Default)]
pub struct Trace {
    tensors: BTreeMap<String, (Vec<usize>, Vec<u8>)>,
    device: Option<String>,
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub(crate) all_layers: bool,
}

impl Trace {
    /// Capture every Qwen mixer boundary for comparison with reference traces.
    pub fn all_layers() -> Self {
        Self {
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            all_layers: true,
            ..Self::default()
        }
    }

    pub fn set_device(&mut self, name: &str) -> Result<()> {
        ensure!(
            self.device.as_deref().is_none_or(|device| device == name),
            "trace contains tensors from different devices"
        );
        self.device = Some(name.to_owned());
        Ok(())
    }

    pub fn read(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        let (_, metadata) = SafeTensors::read_metadata(&bytes)?;
        let tensors = SafeTensors::deserialize(&bytes)?;
        let mut result = Self {
            device: metadata
                .metadata()
                .as_ref()
                .and_then(|m| m.get("device"))
                .cloned(),
            ..Self::default()
        };
        for (name, tensor) in tensors.tensors() {
            ensure!(tensor.dtype() == Dtype::F32, "trace {name} must be FP32");
            result
                .tensors
                .insert(name, (tensor.shape().to_vec(), tensor.data().to_vec()));
        }
        Ok(result)
    }

    pub fn prefill_parts(&self) -> Result<usize> {
        let mut parts = Vec::new();
        for name in self.tensors.keys() {
            if let Some(part) = name
                .strip_prefix("prefill.")
                .and_then(|s| s.strip_suffix(".embed"))
            {
                parts.push(part.parse::<usize>()?);
            }
        }
        parts.sort_unstable();
        ensure!(
            !parts.is_empty() && parts.iter().copied().eq(0..parts.len()),
            "trace prefill parts must be contiguous from 0"
        );
        Ok(parts.len())
    }

    /// The recorded tensor names, sorted.
    pub fn names(&self) -> Vec<&str> {
        self.tensors.keys().map(|s| s.as_str()).collect()
    }
    pub fn values(&self, name: &str) -> Result<Vec<f32>> {
        let (_, bytes) = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("missing trace tensor {name}"))?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from_le_bytes(*v))
            .collect())
    }

    pub fn add(&mut self, name: String, shape: Vec<usize>, data: Vec<f32>) -> Result<()> {
        ensure!(!self.tensors.contains_key(&name), "duplicate trace {name}");
        ensure!(
            data.iter().all(|v| v.is_finite()),
            "nonfinite tensor {name}"
        );
        let expected_len = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| anyhow::anyhow!("trace shape overflow {name}"))?;
        ensure!(expected_len == data.len(), "trace shape mismatch {name}");
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for v in &data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.tensors.insert(name, (shape, bytes));
        Ok(())
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let device = self
            .device
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("trace device metadata is missing"))?;
        let views = self
            .tensors
            .iter()
            .map(|(name, (shape, data))| {
                Ok((
                    name.as_str(),
                    TensorView::new(Dtype::F32, shape.clone(), data)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        serialize_to_file(
            views,
            Some(HashMap::from([("device".into(), device.clone())])),
            path,
        )?;
        Ok(())
    }
}

impl Trace {
    pub fn shape(&self, name: &str) -> Result<&[usize]> {
        Ok(&self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("missing trace tensor {name}"))?
            .0)
    }
}

#[cfg(test)]
#[path = "trace_tests.rs"]
mod tests;
