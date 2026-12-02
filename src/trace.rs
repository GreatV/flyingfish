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
mod tests {
    use super::Trace;
    use anyhow::Result;

    fn roundtrip(trace: &Trace, name: &str) -> Result<Trace> {
        let path = std::env::temp_dir().join(format!(
            "flyingfish-trace-{name}-{}.safetensors",
            std::process::id()
        ));
        trace.save(&path)?;
        let result = Trace::read(&path);
        std::fs::remove_file(path)?;
        result
    }

    #[test]
    fn device_survives_empty_and_populated_trace_roundtrips() -> Result<()> {
        let mut trace = Trace::default();
        trace.set_device("NVIDIA GeForce RTX 4090")?;
        let mut trace = roundtrip(&trace, "device")?;
        assert_eq!(trace.device.as_deref(), Some("NVIDIA GeForce RTX 4090"));
        trace.add("hidden".into(), vec![2], vec![1.0, -0.5])?;
        let trace = roundtrip(&trace, "device")?;
        assert_eq!(trace.device.as_deref(), Some("NVIDIA GeForce RTX 4090"));
        assert_eq!(trace.values("hidden")?, vec![1.0, -0.5]);
        Ok(())
    }

    #[test]
    fn read_trace_rejects_a_different_device() -> Result<()> {
        let mut trace = Trace::default();
        trace.set_device("NVIDIA GeForce RTX 4090")?;
        let mut trace = roundtrip(&trace, "mixed-device")?;
        assert!(trace.set_device("NVIDIA RTX A4000").is_err());
        assert_eq!(trace.device.as_deref(), Some("NVIDIA GeForce RTX 4090"));
        trace.set_device("NVIDIA GeForce RTX 4090")?;
        Ok(())
    }

    #[test]
    fn trace_values_preserve_ieee754_bits() {
        let bits = [
            0u32, 0x80000000, 1, 0x3f800000, 0xbf800000, 0x7f800000, 0xff800000, 0x7fc12345,
        ];
        let mut bytes: Vec<_> = bits.iter().flat_map(|v| v.to_le_bytes()).collect();
        bytes.extend([0xaa, 0xbb, 0xcc]);
        let mut trace = Trace::default();
        trace
            .tensors
            .insert("raw".into(), (vec![bits.len()], bytes));
        assert_eq!(
            trace
                .values("raw")
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            bits
        );
    }

    #[test]
    fn trace_add_rejects_duplicate_without_clobber_and_shape_overflow() -> Result<()> {
        let mut trace = Trace::default();
        trace.add("layer.0".into(), vec![2], vec![1.5, -2.5])?;
        assert!(
            trace
                .add("layer.0".into(), vec![2], vec![9.0, 9.0])
                .is_err()
        );
        assert_eq!(trace.values("layer.0")?, vec![1.5, -2.5]);
        let overflow_err = trace
            .add(
                "overflow".into(),
                vec![1usize << (usize::BITS - 1), 2],
                vec![],
            )
            .expect_err("shape product overflow must fail");
        assert!(
            overflow_err.to_string().contains("overflow"),
            "unexpected error: {overflow_err:#}"
        );
        assert!(!trace.names().contains(&"overflow"));
        Ok(())
    }
}
