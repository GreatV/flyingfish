#[cfg(feature = "cuda")]
use super::Context;
use super::{
    Arc, CudaSlice, CudaStream, DinoScalar, Result, VisionEncoderConfig, bail, bf16, ensure,
};

pub(super) struct SafetensorsLoader<'a> {
    pub(super) st: safetensors::SafeTensors<'a>,
    pub(super) remaining: std::collections::BTreeSet<String>,
    pub(super) loaded_tensors: usize,
    pub(super) loaded_elements: usize,
    pub(super) runtime_bytes: usize,
    #[cfg(feature = "cuda")]
    pub(super) f16_tensors: usize,
    #[cfg(feature = "cuda")]
    pub(super) f16_bytes: usize,
    pub(super) f32_tensors: usize,
    pub(super) f32_bytes: usize,
}

impl<'a> SafetensorsLoader<'a> {
    pub(super) fn new(bytes: &'a [u8]) -> Result<Self> {
        let st = safetensors::SafeTensors::deserialize(bytes)?;
        let remaining = st.names().into_iter().map(str::to_owned).collect();
        Ok(Self {
            st,
            remaining,
            loaded_tensors: 0,
            loaded_elements: 0,
            runtime_bytes: 0,
            #[cfg(feature = "cuda")]
            f16_tensors: 0,
            #[cfg(feature = "cuda")]
            f16_bytes: 0,
            f32_tensors: 0,
            f32_bytes: 0,
        })
    }

    pub(super) fn validate_absolute_vision(&mut self, cfg: &VisionEncoderConfig) -> Result<()> {
        let clip = cfg.model_type == "clip";
        let h = cfg.hidden_size as usize;
        let inter = cfg.intermediate_size as usize;
        let mut shapes = std::collections::BTreeMap::new();
        let mut add = |name: String, shape: Vec<usize>| {
            shapes.insert(name, shape);
        };
        if clip {
            let p = "vision_model.embeddings";
            add(format!("{p}.class_embedding"), vec![h]);
            add(format!("{p}.patch_embedding.weight"), vec![h, 3, 14, 14]);
            add(format!("{p}.position_embedding.weight"), vec![257, h]);
            add(format!("{p}.position_ids"), vec![1, 257]);
            for norm in ["pre_layrnorm", "post_layernorm"] {
                for suffix in ["weight", "bias"] {
                    add(format!("vision_model.{norm}.{suffix}"), vec![h]);
                }
            }
        } else {
            add("embeddings.cls_token".into(), vec![1, 1, h]);
            add("embeddings.mask_token".into(), vec![1, h]);
            add(
                "embeddings.patch_embeddings.projection.weight".into(),
                vec![h, 3, 14, 14],
            );
            add(
                "embeddings.patch_embeddings.projection.bias".into(),
                vec![h],
            );
            add("embeddings.position_embeddings".into(), vec![1, 1370, h]);
            for suffix in ["weight", "bias"] {
                add(format!("layernorm.{suffix}"), vec![h]);
            }
        }
        for (prefix, width, mlp, layers, is_clip) in if clip {
            vec![
                ("vision_model.encoder.layers", h, inter, 24, true),
                ("text_model.encoder.layers", 768, 3072, 12, true),
            ]
        } else {
            vec![("encoder.layer", h, inter, 24, false)]
        } {
            for i in 0..layers {
                let p = format!("{prefix}.{i}");
                for projection in if is_clip {
                    [
                        "self_attn.q_proj",
                        "self_attn.k_proj",
                        "self_attn.v_proj",
                        "self_attn.out_proj",
                    ]
                } else {
                    [
                        "attention.attention.query",
                        "attention.attention.key",
                        "attention.attention.value",
                        "attention.output.dense",
                    ]
                } {
                    add(format!("{p}.{projection}.weight"), vec![width, width]);
                    add(format!("{p}.{projection}.bias"), vec![width]);
                }
                for norm in if is_clip {
                    ["layer_norm1", "layer_norm2"]
                } else {
                    ["norm1", "norm2"]
                } {
                    for suffix in ["weight", "bias"] {
                        add(format!("{p}.{norm}.{suffix}"), vec![width]);
                    }
                }
                for (name, out, input) in [("fc1", mlp, width), ("fc2", width, mlp)] {
                    add(format!("{p}.mlp.{name}.weight"), vec![out, input]);
                    add(format!("{p}.mlp.{name}.bias"), vec![out]);
                }
                if !is_clip {
                    for scale in ["layer_scale1", "layer_scale2"] {
                        add(format!("{p}.{scale}.lambda1"), vec![width]);
                    }
                }
            }
        }
        if clip {
            add(
                "text_model.embeddings.token_embedding.weight".into(),
                vec![49408, 768],
            );
            add(
                "text_model.embeddings.position_embedding.weight".into(),
                vec![77, 768],
            );
            add("text_model.embeddings.position_ids".into(), vec![1, 77]);
            for suffix in ["weight", "bias"] {
                add(format!("text_model.final_layer_norm.{suffix}"), vec![768]);
            }
            add("text_projection.weight".into(), vec![768, 768]);
            add("visual_projection.weight".into(), vec![768, h]);
            add("logit_scale".into(), vec![]);
        }
        ensure!(
            self.remaining.len() == shapes.len(),
            "vision catalogue key count mismatch"
        );
        for (name, shape) in shapes {
            let tensor = self.st.tensor(&name)?;
            ensure!(
                tensor.shape() == shape,
                "vision catalogue shape mismatch for {name}"
            );
            if name.ends_with(".position_ids") {
                ensure!(
                    tensor.dtype() == safetensors::Dtype::I64,
                    "integer positions dtype mismatch"
                );
                ensure!(
                    tensor
                        .data()
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .enumerate()
                        .all(|(i, v)| i64::from_le_bytes(*v) == i as i64),
                    "integer positions value mismatch"
                );
            } else {
                ensure!(
                    tensor.dtype() == safetensors::Dtype::F32,
                    "vision catalogue requires F32 for {name}"
                );
            }
            if clip && (!name.starts_with("vision_model.") || name.ends_with(".position_ids")) {
                ensure!(
                    self.remaining.remove(&name),
                    "vision catalogue duplicate {name}"
                );
            }
        }
        Ok(())
    }

    pub(super) fn take_bf16(
        &mut self,
        s: &Arc<CudaStream>,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<CudaSlice<bf16>> {
        self.take_scalar(s, name, expected_shape)
    }
    pub(super) fn take_scalar<T: DinoScalar>(
        &mut self,
        s: &Arc<CudaStream>,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<CudaSlice<T>> {
        ensure!(
            self.remaining.remove(name),
            "tensor {name} missing or loaded twice"
        );
        let view = self.st.tensor(name)?;
        ensure!(
            view.shape() == expected_shape,
            "tensor {name} shape {:?} != expected {expected_shape:?}",
            view.shape()
        );
        let host: Vec<T> = match view.dtype() {
            safetensors::Dtype::BF16 => view
                .data()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| {
                    let f = bf16::from_le_bytes(*b).to_f32();
                    let v = T::from_float(f);
                    ensure!(
                        f.is_finite() && T::into_float(v).is_finite(),
                        "non-finite weight in tensor {name}"
                    );
                    Ok(v)
                })
                .collect::<Result<Vec<_>>>()?,
            safetensors::Dtype::F32 => view
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| {
                    let f = f32::from_le_bytes(*b);
                    let v = T::from_float(f);
                    ensure!(
                        f.is_finite() && T::into_float(v).is_finite(),
                        "non-finite weight in tensor {name}"
                    );
                    Ok(v)
                })
                .collect::<Result<Vec<_>>>()?,
            dt => bail!("unsupported dtype {dt:?} for {name}"),
        };
        self.loaded_tensors += 1;
        self.loaded_elements += host.len();
        self.runtime_bytes += host.len() * size_of::<T>();
        let dev = s.clone_htod(&host)?;
        Ok(dev)
    }

    #[cfg(feature = "cuda")]
    pub(super) fn take_f16(
        &mut self,
        s: &Arc<CudaStream>,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<CudaSlice<half::f16>> {
        ensure!(
            self.remaining.remove(name),
            "tensor {name} missing or loaded twice"
        );
        let view = self.st.tensor(name)?;
        ensure!(
            view.shape() == expected_shape,
            "tensor {name} shape {:?} != expected {expected_shape:?}",
            view.shape()
        );
        let host: Vec<half::f16> = match view.dtype() {
            safetensors::Dtype::F16 => view
                .data()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| {
                    let v = half::f16::from_le_bytes(*b);
                    ensure!(v.is_finite(), "non-finite F16 weight in tensor {name}");
                    Ok(v)
                })
                .collect::<Result<Vec<_>>>()?,
            safetensors::Dtype::F32 => view
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| {
                    let f = f32::from_le_bytes(*b);
                    let v = half::f16::from_f32(f);
                    ensure!(
                        f.is_finite() && v.is_finite(),
                        "weight {name} overflows F16 or is non-finite"
                    );
                    Ok(v)
                })
                .collect::<Result<Vec<_>>>()?,
            dt => bail!("unsupported dtype {dt:?} for {name}"),
        };
        let bytes = host.len() * size_of::<half::f16>();
        self.loaded_tensors += 1;
        self.loaded_elements += host.len();
        self.runtime_bytes += bytes;
        self.f16_tensors += 1;
        self.f16_bytes += bytes;
        let dev = s.clone_htod(&host)?;
        Ok(dev)
    }

    pub(super) fn take_f32_host(
        &mut self,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<Vec<f32>> {
        ensure!(
            self.remaining.remove(name),
            "tensor {name} missing or loaded twice"
        );
        let view = self.st.tensor(name)?;
        ensure!(
            view.shape() == expected_shape,
            "tensor {name} shape {:?} != expected {expected_shape:?}",
            view.shape()
        );
        ensure!(
            view.dtype() == safetensors::Dtype::F32,
            "expected F32 for {name}, got {:?}",
            view.dtype()
        );
        let host: Vec<f32> = view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| {
                let v = f32::from_le_bytes(*b);
                ensure!(v.is_finite(), "non-finite F32 weight in tensor {name}");
                Ok(v)
            })
            .collect::<Result<Vec<_>>>()?;
        let bytes = host.len() * size_of::<f32>();
        self.loaded_tensors += 1;
        self.loaded_elements += host.len();
        self.runtime_bytes += bytes;
        self.f32_tensors += 1;
        self.f32_bytes += bytes;
        Ok(host)
    }

    #[cfg(feature = "cuda")]
    pub(super) fn take_f32(
        &mut self,
        s: &Arc<CudaStream>,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<CudaSlice<f32>> {
        let host = self.take_f32_host(name, expected_shape)?;
        let dev = s.clone_htod(&host)?;
        Ok(dev)
    }

    #[cfg(feature = "cuda")]
    pub(super) fn take_f32_as_f16(
        &mut self,
        s: &Arc<CudaStream>,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<CudaSlice<half::f16>> {
        ensure!(
            self.remaining.remove(name),
            "missing or duplicate tensor {name}"
        );
        let view = self
            .st
            .tensor(name)
            .with_context(|| format!("missing tensor {name}"))?;
        ensure!(
            view.shape() == expected_shape,
            "tensor {name} shape {:?} != expected {expected_shape:?}",
            view.shape()
        );
        ensure!(
            view.dtype() == safetensors::Dtype::F32,
            "expected F32 for {name}, got {:?}",
            view.dtype()
        );
        let host = view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| {
                let v = f32::from_le_bytes(*b);
                ensure!(v.is_finite(), "non-finite F32 weight in tensor {name}");
                let h = half::f16::from_f32(v);
                ensure!(h.is_finite(), "F16 overflow in tensor {name}");
                Ok(h)
            })
            .collect::<Result<Vec<_>>>()?;
        let bytes = host.len() * size_of::<half::f16>();
        let dev = s.clone_htod(&host)?;
        self.loaded_tensors += 1;
        self.loaded_elements += host.len();
        self.runtime_bytes += bytes;
        self.f16_tensors += 1;
        self.f16_bytes += bytes;
        Ok(dev)
    }

    pub(super) fn remove_unused(&mut self, name: &str, expected_shape: &[usize]) -> Result<()> {
        ensure!(
            self.remaining.remove(name),
            "expected unused tensor {name} missing"
        );
        let view = self.st.tensor(name)?;
        ensure!(
            view.shape() == expected_shape,
            "unused tensor {name} shape {:?} != expected {expected_shape:?}",
            view.shape()
        );
        Ok(())
    }
}
