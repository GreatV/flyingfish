use super::{
    Arc, Architecture, Blas, Context, CudaFunction, CudaSlice, CudaStream, DinoScalar,
    LinearBiasMode, LinearWeightRef, PushKernelArg, Result, Tensor, TensorMut, VisionEncoderConfig,
    VisionGeometry, WeightCatalog, bail, bf16, dense, dino_tensor_cast, ensure, grid,
};
use crate::format::checkpoint::HeaderPolicy;
use crate::format::checkpoint::SafetensorsHeader;
use std::{collections::BTreeSet, mem::size_of};

pub(super) struct AffineWeights<T = bf16> {
    pub(super) weight: CudaSlice<T>,
    pub(super) bias: CudaSlice<T>,
}
impl AffineWeights {
    pub(super) fn take(catalog: &mut WeightCatalog, name: &str, width: u32) -> Result<Self> {
        Ok(Self {
            weight: catalog.take_bf16(&format!("{name}.weight"), &[width as usize])?,
            bias: catalog.take_bf16(&format!("{name}.bias"), &[width as usize])?,
        })
    }
}

pub(super) struct BiasedWeight<T = bf16> {
    pub(super) weight: CudaSlice<T>,
    pub(super) bias: CudaSlice<T>,
    pub(super) f32_bias: Option<CudaFunction>,
    pub(super) shape: [u32; 2],
    pub(super) bias_mode: LinearBiasMode,
}
impl BiasedWeight {
    pub(super) fn take(
        catalog: &mut WeightCatalog,
        name: &str,
        shape: [u32; 2],
        stored_shape: &[usize],
        bias_mode: LinearBiasMode,
    ) -> Result<Self> {
        Ok(Self {
            weight: catalog.take_bf16(&format!("{name}.weight"), stored_shape)?,
            bias: catalog.take_bf16(&format!("{name}.bias"), &[shape[0] as usize])?,
            shape,
            bias_mode,
            f32_bias: None,
        })
    }
    pub(super) fn patch(
        catalog: &mut WeightCatalog,
        name: &str,
        shape: [u32; 2],
        stored_shape: &[usize],
    ) -> Result<Self> {
        Self::take(
            catalog,
            name,
            shape,
            stored_shape,
            LinearBiasMode::AfterOutputRound,
        )
    }
}
impl<T: DinoScalar> BiasedWeight<T> {
    fn prepare_with(
        &self,
        stream: &Arc<CudaStream>,
        blas: &mut Blas,
        rows: u32,
        canonical_rows: Option<u32>,
    ) -> Result<()> {
        if T::F32 {
            return Ok(());
        }
        let bias = dino_tensor_cast(dense(&self.bias, stream, [self.shape[0]])?)?;
        match canonical_rows {
            Some(canonical) => blas.prepare_biased_invariant(
                (rows as usize, canonical as usize),
                self.shape,
                bias,
                self.bias_mode,
            ),
            None => blas.prepare_biased(rows, self.shape[0], self.shape[1], bias, self.bias_mode),
        }
    }
    pub(super) fn prepare(
        &self,
        stream: &Arc<CudaStream>,
        blas: &mut Blas,
        rows: u32,
    ) -> Result<()> {
        self.prepare_with(stream, blas, rows, None)
    }
    pub(super) fn prepare_invariant(
        &self,
        stream: &Arc<CudaStream>,
        blas: &mut Blas,
        rows: u32,
        canonical_rows: u32,
    ) -> Result<()> {
        self.prepare_with(stream, blas, rows, Some(canonical_rows))
    }
    pub(super) fn run(
        &self,
        stream: &Arc<CudaStream>,
        blas: &Blas,
        input: Tensor<T, 2>,
        output: &mut TensorMut<T, 2>,
    ) -> Result<()> {
        if T::F32 {
            blas.linear_f32(
                dino_tensor_cast(dense(&self.weight, stream, self.shape)?)?,
                dino_tensor_cast(input)?,
                &mut TensorMut(dino_tensor_cast(output.0)?),
            )?;
            let rows = input.shape[0];
            let width = self.shape[0];
            unsafe {
                stream
                    .launch_builder(self.f32_bias.as_ref().context("F32 bias binding missing")?)
                    .arg(&output.0.ptr)
                    .arg(&self.bias)
                    .arg(&output.0.ptr)
                    .arg(&rows)
                    .arg(&width)
                    .launch(grid(
                        (u64::from(rows) * u64::from(width))
                            .div_ceil(256)
                            .min(65535) as usize,
                        256,
                    ))?;
            }
            return Ok(());
        }
        blas.linear_biased(
            dino_tensor_cast(dense(&self.weight, stream, self.shape)?)?,
            dino_tensor_cast(dense(&self.bias, stream, [self.shape[0]])?)?,
            dino_tensor_cast(input)?,
            &mut TensorMut(dino_tensor_cast(output.0)?),
            self.bias_mode,
        )
    }
}

pub(super) enum QkvWeights {
    /// Fused `[3 * hidden, hidden]` projection of the shared Q38 block.
    Fused(BiasedWeight),
    /// Separate `[hidden, hidden]` Q, K and V projections.
    Split(Box<QkvSplit>),
}

pub(super) struct QkvSplit {
    pub(super) q: BiasedWeight,
    pub(super) k: BiasedWeight,
    pub(super) v: BiasedWeight,
}

pub(super) struct BlockWeights {
    pub(super) norm1: AffineWeights,
    pub(super) qkv: QkvWeights,
    pub(super) projection: BiasedWeight,
    pub(super) norm2: AffineWeights,
    pub(super) fc1: BiasedWeight,
    pub(super) fc2: BiasedWeight,
}

pub(super) struct MergerWeights {
    pub(super) norm: AffineWeights,
    pub(super) fc1: BiasedWeight,
    pub(super) fc2: BiasedWeight,
}

/// MiniCPM's window-attention merger inserted after encoder layer `insert_layer`.
pub(super) struct WindowMergerWeights {
    pub(super) q: BiasedWeight,
    pub(super) k: BiasedWeight,
    pub(super) v: BiasedWeight,
    pub(super) projection: BiasedWeight,
    pub(super) norm1: AffineWeights,
    pub(super) pre_norm: AffineWeights,
    pub(super) fc1: BiasedWeight,
    pub(super) fc2: BiasedWeight,
}

pub(super) struct VisionWeights {
    pub(super) patch: BiasedWeight,
    pub(super) position: CudaSlice<bf16>,
    pub(super) post_norm: Option<AffineWeights>,
    pub(super) blocks: Vec<BlockWeights>,
    pub(super) window: Option<WindowMergerWeights>,
    pub(super) merger: MergerWeights,
    /// One merger per deepstack tap, LayerNorm over the merged `merger_fc1` row.
    pub(super) deepstack: Vec<MergerWeights>,
}

impl VisionWeights {
    pub(super) fn take(
        catalog: &mut WeightCatalog,
        geometry: VisionGeometry,
        vision: &crate::model_spec::VisionConfig,
        architecture: crate::model_spec::Architecture,
    ) -> Result<Self> {
        let before = catalog.tensors.len();
        let hidden = geometry.hidden();
        let mlp = geometry.mlp;
        let depth = vision.depth;
        let merge = geometry.spec.merge;
        let hidden_usize = hidden as usize;
        let mlp_usize = mlp as usize;
        let fc1_usize = geometry.spec.merger_fc1 as usize;
        let output_usize = geometry.output() as usize;
        let position_rows = (vision.position_side as usize)
            .checked_mul(vision.position_side as usize)
            .context("vision position table rows overflow")?;
        let patch_shape: Vec<usize> = if vision.temporal_patch > 1 {
            vec![
                hidden_usize,
                vision.channels as usize,
                vision.temporal_patch as usize,
                vision.patch as usize,
                vision.patch as usize,
            ]
        } else {
            vec![
                hidden_usize,
                vision.channels as usize,
                vision.patch as usize,
                vision.patch as usize,
            ]
        };
        let window_width = (merge * merge) as usize * mlp_usize;
        let (patch, position, post_norm, blocks, window, merger, deepstack, expected) =
            match architecture {
                Architecture::Qwen35Text | Architecture::Qwen3Vl => {
                    let patch = BiasedWeight::patch(
                        catalog,
                        "model.visual.patch_embed.proj",
                        [hidden, geometry.patch],
                        &patch_shape,
                    )?;
                    let position = catalog.take_bf16(
                        "model.visual.pos_embed.weight",
                        &[position_rows, hidden_usize],
                    )?;
                    let mut blocks = Vec::with_capacity(depth as usize);
                    for i in 0..depth {
                        let p = format!("model.visual.blocks.{i}");
                        blocks.push(BlockWeights {
                            norm1: AffineWeights::take(catalog, &format!("{p}.norm1"), hidden)?,
                            qkv: QkvWeights::Fused(BiasedWeight::take(
                                catalog,
                                &format!("{p}.attn.qkv"),
                                [3 * hidden, hidden],
                                &[3 * hidden_usize, hidden_usize],
                                LinearBiasMode::BeforeOutputRound,
                            )?),
                            projection: BiasedWeight::take(
                                catalog,
                                &format!("{p}.attn.proj"),
                                [hidden, hidden],
                                &[hidden_usize, hidden_usize],
                                LinearBiasMode::BeforeOutputRound,
                            )?,
                            norm2: AffineWeights::take(catalog, &format!("{p}.norm2"), hidden)?,
                            fc1: BiasedWeight::take(
                                catalog,
                                &format!("{p}.mlp.linear_fc1"),
                                [mlp, hidden],
                                &[mlp_usize, hidden_usize],
                                LinearBiasMode::BeforeOutputRound,
                            )?,
                            fc2: BiasedWeight::take(
                                catalog,
                                &format!("{p}.mlp.linear_fc2"),
                                [hidden, mlp],
                                &[hidden_usize, mlp_usize],
                                LinearBiasMode::BeforeOutputRound,
                            )?,
                        });
                    }
                    let merger = MergerWeights {
                        norm: AffineWeights::take(catalog, "model.visual.merger.norm", hidden)?,
                        fc1: BiasedWeight::take(
                            catalog,
                            "model.visual.merger.linear_fc1",
                            [geometry.spec.merger_fc1, geometry.spec.merger_fc1],
                            &[fc1_usize, fc1_usize],
                            LinearBiasMode::BeforeOutputRound,
                        )?,
                        fc2: BiasedWeight::take(
                            catalog,
                            "model.visual.merger.linear_fc2",
                            [geometry.output(), geometry.spec.merger_fc1],
                            &[output_usize, fc1_usize],
                            LinearBiasMode::BeforeOutputRound,
                        )?,
                    };
                    let deepstack = (0..vision.deepstack.len())
                        .map(|k| {
                            let p = format!("model.visual.deepstack_merger_list.{k}");
                            Ok(MergerWeights {
                                norm: AffineWeights::take(
                                    catalog,
                                    &format!("{p}.norm"),
                                    geometry.spec.merger_fc1,
                                )?,
                                fc1: BiasedWeight::take(
                                    catalog,
                                    &format!("{p}.linear_fc1"),
                                    [geometry.spec.merger_fc1, geometry.spec.merger_fc1],
                                    &[fc1_usize, fc1_usize],
                                    LinearBiasMode::BeforeOutputRound,
                                )?,
                                fc2: BiasedWeight::take(
                                    catalog,
                                    &format!("{p}.linear_fc2"),
                                    [geometry.output(), geometry.spec.merger_fc1],
                                    &[output_usize, fc1_usize],
                                    LinearBiasMode::BeforeOutputRound,
                                )?,
                            })
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let expected = 2 + 1 + 6 + depth as usize * 12 + 6 * deepstack.len();
                    (
                        patch, position, None, blocks, None, merger, deepstack, expected,
                    )
                }
                Architecture::MiniCpmV47 => {
                    let patch = BiasedWeight::patch(
                        catalog,
                        "model.vision_tower.embeddings.patch_embedding",
                        [hidden, geometry.patch],
                        &patch_shape,
                    )?;
                    let position = catalog.take_bf16(
                        "model.vision_tower.embeddings.position_embedding.weight",
                        &[position_rows, hidden_usize],
                    )?;
                    let post_norm = Some(AffineWeights::take(
                        catalog,
                        "model.vision_tower.post_layernorm",
                        hidden,
                    )?);
                    let projection = |catalog: &mut WeightCatalog,
                                      prefix: &str,
                                      name: &str|
                     -> Result<BiasedWeight> {
                        BiasedWeight::take(
                            catalog,
                            &format!("{prefix}.self_attn.{name}_proj"),
                            [hidden, hidden],
                            &[hidden_usize, hidden_usize],
                            LinearBiasMode::BeforeOutputRound,
                        )
                    };
                    let mut blocks = Vec::with_capacity(depth as usize);
                    for i in 0..depth {
                        let p = format!("model.vision_tower.encoder.layers.{i}");
                        blocks.push(BlockWeights {
                            norm1: AffineWeights::take(
                                catalog,
                                &format!("{p}.layer_norm1"),
                                hidden,
                            )?,
                            qkv: QkvWeights::Split(Box::new(QkvSplit {
                                q: projection(catalog, &p, "q")?,
                                k: projection(catalog, &p, "k")?,
                                v: projection(catalog, &p, "v")?,
                            })),
                            projection: projection(catalog, &p, "out")?,
                            norm2: AffineWeights::take(
                                catalog,
                                &format!("{p}.layer_norm2"),
                                hidden,
                            )?,
                            fc1: BiasedWeight::take(
                                catalog,
                                &format!("{p}.mlp.fc1"),
                                [mlp, hidden],
                                &[mlp_usize, hidden_usize],
                                LinearBiasMode::BeforeOutputRound,
                            )?,
                            fc2: BiasedWeight::take(
                                catalog,
                                &format!("{p}.mlp.fc2"),
                                [hidden, mlp],
                                &[hidden_usize, mlp_usize],
                                LinearBiasMode::BeforeOutputRound,
                            )?,
                        });
                    }
                    let p = "model.vision_tower.vit_merger";
                    let window = WindowMergerWeights {
                        q: projection(catalog, p, "q")?,
                        k: projection(catalog, p, "k")?,
                        v: projection(catalog, p, "v")?,
                        projection: projection(catalog, p, "out")?,
                        norm1: AffineWeights::take(catalog, &format!("{p}.layer_norm1"), hidden)?,
                        pre_norm: AffineWeights::take(
                            catalog,
                            &format!("{p}.pre_norm"),
                            geometry.spec.merger_fc1,
                        )?,
                        fc1: BiasedWeight::take(
                            catalog,
                            &format!("{p}.linear_1"),
                            [merge * merge * mlp, geometry.spec.merger_fc1],
                            &[window_width, fc1_usize],
                            LinearBiasMode::BeforeOutputRound,
                        )?,
                        fc2: BiasedWeight::take(
                            catalog,
                            &format!("{p}.linear_2"),
                            [hidden, merge * merge * mlp],
                            &[hidden_usize, window_width],
                            LinearBiasMode::BeforeOutputRound,
                        )?,
                    };
                    let m = "model.merger.mlp.0";
                    let merger = MergerWeights {
                        norm: AffineWeights::take(
                            catalog,
                            &format!("{m}.pre_norm"),
                            geometry.spec.merger_fc1,
                        )?,
                        fc1: BiasedWeight::take(
                            catalog,
                            &format!("{m}.linear_1"),
                            [geometry.spec.merger_fc1, geometry.spec.merger_fc1],
                            &[fc1_usize, fc1_usize],
                            LinearBiasMode::BeforeOutputRound,
                        )?,
                        fc2: BiasedWeight::take(
                            catalog,
                            &format!("{m}.linear_2"),
                            [geometry.output(), geometry.spec.merger_fc1],
                            &[output_usize, fc1_usize],
                            LinearBiasMode::BeforeOutputRound,
                        )?,
                    };
                    let expected = 2 + 1 + 2 + depth as usize * 16 + 16 + 6;
                    (
                        patch,
                        position,
                        post_norm,
                        blocks,
                        Some(window),
                        merger,
                        Vec::new(),
                        expected,
                    )
                }
                Architecture::Llama
                | Architecture::Qwen3
                | Architecture::Flint
                | Architecture::Glm5Next
                | Architecture::LoopVl
                | Architecture::Gemma4
                | Architecture::EmbeddingGemma2
                | Architecture::Clover
                | Architecture::DiffusionGemma => {
                    bail!("vision configuration requires a multimodal architecture")
                }
                Architecture::DeepseekV41 => {
                    bail!("DeepSeek-V4.1 vision execution is not bound yet")
                }
            };
        ensure!(
            before.checked_sub(catalog.tensors.len()) == Some(expected),
            "incomplete vision weight binding"
        );
        Ok(Self {
            patch,
            position,
            post_norm,
            blocks,
            window,
            merger,
            deepstack,
        })
    }
}

pub(super) struct UnbiasedWeight<T = bf16> {
    weight: CudaSlice<T>,
    shape: [u32; 2],
}

impl<T: DinoScalar> UnbiasedWeight<T> {
    pub(super) fn load(
        loader: &mut SafetensorsLoader<'_>,
        s: &Arc<CudaStream>,
        name: &str,
        shape: [u32; 2],
    ) -> Result<Self> {
        Ok(Self {
            weight: loader.take_scalar(
                s,
                &format!("{name}.weight"),
                &[shape[0] as usize, shape[1] as usize],
            )?,
            shape,
        })
    }

    pub(super) fn prepare(&self, blas: &Blas, rows: u32) -> Result<()> {
        if T::F32 {
            return Ok(());
        }
        blas.prepare_request_fixed(rows, self.shape[0], self.shape[1])
    }

    pub(super) fn run(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        input: Tensor<T, 2>,
        output: &mut TensorMut<T, 2>,
    ) -> Result<()> {
        if T::F32 {
            return blas.linear_f32(
                dino_tensor_cast(dense(&self.weight, s, self.shape)?)?,
                dino_tensor_cast(input)?,
                &mut TensorMut(dino_tensor_cast(output.0)?),
            );
        }
        blas.linear_typed(
            crate::plan::op_contract::ExecutionPhase::Prefill,
            LinearWeightRef::Bf16(dino_tensor_cast(dense(&self.weight, s, self.shape)?)?),
            dino_tensor_cast(input)?,
            &mut TensorMut(dino_tensor_cast(output.0)?),
        )
    }
}

#[cfg(feature = "cuda")]
impl UnbiasedWeight<f32> {
    pub(super) fn load_f32(
        loader: &mut SafetensorsLoader<'_>,
        s: &Arc<CudaStream>,
        name: &str,
        shape: [u32; 2],
    ) -> Result<Self> {
        Ok(Self {
            weight: loader.take_f32(
                s,
                &format!("{name}.weight"),
                &[shape[0] as usize, shape[1] as usize],
            )?,
            shape,
        })
    }
}

#[cfg(feature = "cuda")]
impl BiasedWeight<half::f16> {
    pub(super) fn load_f16(
        loader: &mut SafetensorsLoader<'_>,
        s: &Arc<CudaStream>,
        name: &str,
        shape: [u32; 2],
    ) -> Result<Self> {
        Ok(Self {
            weight: loader.take_f16(
                s,
                &format!("{name}.weight"),
                &[shape[0] as usize, shape[1] as usize],
            )?,
            bias: loader.take_f16(s, &format!("{name}.bias"), &[shape[0] as usize])?,
            f32_bias: None,
            shape,
            bias_mode: LinearBiasMode::AfterOutputRound,
        })
    }

    pub(super) fn run_f16(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        bias_fn: &CudaFunction,
        input: Tensor<half::f16, 2>,
        output: &mut TensorMut<half::f16, 2>,
    ) -> Result<()> {
        blas.linear_f16(dense(&self.weight, s, self.shape)?, input, output, false)?;
        let rows = output.0.shape[0];
        let cols = self.shape[0];
        let count = u64::from(rows) * u64::from(cols);
        unsafe {
            s.launch_builder(bias_fn)
                .arg(&output.0.ptr)
                .arg(&self.bias)
                .arg(&count)
                .arg(&cols)
                .launch(grid(count.div_ceil(256).min(65535) as usize, 256))?;
        }
        Ok(())
    }
}

#[cfg(feature = "cuda")]
impl BiasedWeight<f32> {
    pub(super) fn load_f32(
        loader: &mut SafetensorsLoader<'_>,
        s: &Arc<CudaStream>,
        name: &str,
        shape: [u32; 2],
        f32_bias: &CudaFunction,
    ) -> Result<Self> {
        Ok(Self {
            weight: loader.take_f32(
                s,
                &format!("{name}.weight"),
                &[shape[0] as usize, shape[1] as usize],
            )?,
            bias: loader.take_f32(s, &format!("{name}.bias"), &[shape[0] as usize])?,
            f32_bias: Some(f32_bias.clone()),
            shape,
            bias_mode: LinearBiasMode::AfterOutputRound,
        })
    }
}

#[cfg(feature = "cuda")]
impl AffineWeights<f32> {
    pub(super) fn load_f32(
        loader: &mut SafetensorsLoader<'_>,
        s: &Arc<CudaStream>,
        name: &str,
        width: u32,
    ) -> Result<Self> {
        Ok(Self {
            weight: loader.take_f32(s, &format!("{name}.weight"), &[width as usize])?,
            bias: loader.take_f32(s, &format!("{name}.bias"), &[width as usize])?,
        })
    }
}

pub(super) fn load_biased_weight<T: DinoScalar>(
    loader: &mut SafetensorsLoader<'_>,
    s: &Arc<CudaStream>,
    name: &str,
    shape: [u32; 2],
    stored_shape: &[usize],
    bias_mode: LinearBiasMode,
    f32_bias: Option<&CudaFunction>,
) -> Result<BiasedWeight<T>> {
    let f32_bias = if T::F32 {
        Some(f32_bias.context("F32 bias kernel handle missing")?.clone())
    } else {
        None
    };
    Ok(BiasedWeight {
        weight: loader.take_scalar(s, &format!("{name}.weight"), stored_shape)?,
        bias: loader.take_scalar(s, &format!("{name}.bias"), &[shape[0] as usize])?,
        shape,
        bias_mode,
        f32_bias,
    })
}

pub(super) fn load_affine_weights<T: DinoScalar>(
    loader: &mut SafetensorsLoader<'_>,
    s: &Arc<CudaStream>,
    name: &str,
    width: u32,
) -> Result<AffineWeights<T>> {
    Ok(AffineWeights {
        weight: loader.take_scalar(s, &format!("{name}.weight"), &[width as usize])?,
        bias: loader.take_scalar(s, &format!("{name}.bias"), &[width as usize])?,
    })
}

#[cfg(any(feature = "cuda", test))]
fn f16_from_f32_weight(name: &str, value: f32) -> Result<half::f16> {
    let converted = half::f16::from_f32(value);
    ensure!(
        value.is_finite() && converted.is_finite(),
        "weight {name} overflows F16 or is non-finite"
    );
    Ok(converted)
}

pub(super) struct SafetensorsLoader<'a> {
    header: SafetensorsHeader,
    bytes: &'a [u8],
    pub(super) remaining: BTreeSet<String>,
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
        Self::from_header(
            SafetensorsHeader::parse_map(bytes, HeaderPolicy::Checkpoint)?,
            bytes,
        )
    }

    pub(super) fn from_header(header: SafetensorsHeader, bytes: &'a [u8]) -> Result<Self> {
        ensure!(
            header.file_len == bytes.len(),
            "checkpoint byte length {} != header {}",
            bytes.len(),
            header.file_len
        );
        ensure!(
            header.entries().all(|(_, dtype, _, _)| dtype.is_some()),
            "vision checkpoint contains C64"
        );
        let remaining = header
            .entries()
            .map(|(name, _, _, _)| name.to_owned())
            .collect();
        Ok(Self {
            header,
            bytes,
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

    pub(super) fn tensor(&self, name: &str) -> Result<safetensors::tensor::TensorView<'_>> {
        self.header.tensor(self.bytes, name)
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
            let tensor = self.tensor(&name)?;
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
        let view = self.tensor(name)?;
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

    #[cfg(any(feature = "cuda", test))]
    pub(super) fn take_f16_host(
        &mut self,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<Vec<half::f16>> {
        ensure!(
            self.remaining.remove(name),
            "tensor {name} missing or loaded twice"
        );
        let view = self.tensor(name)?;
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
                .map(|b| f16_from_f32_weight(name, f32::from_le_bytes(*b)))
                .collect::<Result<Vec<_>>>()?,
            dt => bail!("unsupported dtype {dt:?} for {name}"),
        };
        let bytes = host.len() * size_of::<half::f16>();
        self.loaded_tensors += 1;
        self.loaded_elements += host.len();
        self.runtime_bytes += bytes;
        #[cfg(feature = "cuda")]
        {
            self.f16_tensors += 1;
            self.f16_bytes += bytes;
        }
        Ok(host)
    }

    #[cfg(feature = "cuda")]
    pub(super) fn take_f16(
        &mut self,
        s: &Arc<CudaStream>,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<CudaSlice<half::f16>> {
        let host = self.take_f16_host(name, expected_shape)?;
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
        let view = self.tensor(name)?;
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
        let view = self.tensor(name)?;
        ensure!(
            view.shape() == expected_shape,
            "unused tensor {name} shape {:?} != expected {expected_shape:?}",
            view.shape()
        );
        Ok(())
    }
}
