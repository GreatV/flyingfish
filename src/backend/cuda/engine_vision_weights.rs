use super::{
    Arc, Architecture, Blas, Context, CudaFunction, CudaSlice, CudaStream, DinoScalar,
    LinearBiasMode, LinearWeightRef, PushKernelArg, Result, SafetensorsLoader, Tensor, TensorMut,
    VisionGeometry, WeightCatalog, bail, bf16, dense, dino_tensor_cast, ensure, grid,
};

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
    pub(super) fn prepare(
        &self,
        stream: &Arc<CudaStream>,
        blas: &mut Blas,
        rows: u32,
    ) -> Result<()> {
        if T::F32 {
            return Ok(());
        }
        blas.prepare_biased(
            rows,
            self.shape[0],
            self.shape[1],
            dino_tensor_cast(dense(&self.bias, stream, [self.shape[0]])?)?,
            self.bias_mode,
        )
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
            crate::op_contract::ExecutionPhase::Prefill,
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
