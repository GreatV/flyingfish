use super::*;

impl ParakeetEncoder {
    pub fn load(directory: &Path, device: &Device) -> Result<Self> {
        let spec = ParakeetSpec::read(directory)?;
        Self::load_conformer(directory, device, &spec.conformer())
    }

    pub fn load_canary(directory: &Path, device: &Device) -> Result<Self> {
        let spec = crate::models::canary::CanarySpec::read(directory)?;
        Self::load_conformer(directory, device, &spec.conformer())
    }

    pub fn load_nemotron(directory: &Path, device: &Device) -> Result<Self> {
        let spec = crate::models::nemotron::NemotronSpec::read(directory)?;
        Self::load_conformer(directory, device, &spec.conformer()?)
    }

    #[cfg(test)]
    pub(crate) fn reset_encode_counters() {
        ENCODE_CALLS.store(0, std::sync::atomic::Ordering::Relaxed);
        ENCODE_LAUNCHES.store(0, std::sync::atomic::Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(crate) fn encode_call_count() -> u64 {
        ENCODE_CALLS.load(std::sync::atomic::Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn encode_launches() -> u64 {
        ENCODE_LAUNCHES.load(std::sync::atomic::Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn reset_position_uploads() {
        POSITION_UPLOADS.store(0, std::sync::atomic::Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(crate) fn position_uploads() -> u64 {
        POSITION_UPLOADS.load(std::sync::atomic::Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn attention_query_rows() -> u64 {
        ATTENTION_QUERY_ROWS.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn load_conformer(
        directory: &Path,
        device: &Device,
        conformer: &FastConformer,
    ) -> Result<Self> {
        let checkpoint = MappedCheckpoint::open(directory)?;
        Self::load_conformer_checkpoint(checkpoint, device, conformer)
    }

    /// Loads the EOU encoder from the stored-ZIP member of a `.nemo` tar archive.
    pub fn load_eou(nemo: &Path, device: &Device) -> Result<Self> {
        let spec = crate::models::eou::EouSpec::read(nemo)?;
        let checkpoint = MappedCheckpoint::open_nemo(nemo)?;
        Self::load_conformer_checkpoint(checkpoint, device, &spec.conformer())
    }

    /// Loads the multitalker encoder from the stored-ZIP member of a `.nemo` tar archive.
    pub fn load_multitalker(nemo: &Path, device: &Device) -> Result<Self> {
        Self::load_multitalker_in(nemo, device, None)
    }

    pub(in crate::backend::cuda) fn load_multitalker_in(
        nemo: &Path,
        device: &Device,
        runtime: Option<&Path>,
    ) -> Result<Self> {
        let spec = crate::models::multitalker::MultitalkerSpec::read(nemo)?;
        let checkpoint = MappedCheckpoint::open_nemo(nemo)?;
        let mut encoder = Self::load_conformer_checkpoint(checkpoint, device, &spec.conformer())?;
        let weights = encoder
            .blocks
            .iter()
            .flat_map(|b| [&b.ff1.up.weight, &b.ff2.up.weight]);
        encoder.lane_up = super::super::super::super::ops::blas::fp32::Fp32Projection::bind(
            device,
            &encoder.blas,
            weights,
            nemo,
            runtime,
        )?;
        Ok(encoder)
    }

    fn load_conformer_checkpoint(
        checkpoint: MappedCheckpoint,
        device: &Device,
        conformer: &FastConformer,
    ) -> Result<Self> {
        let speech = cubin::module(&device.ctx, "speech_ops")?;
        let vision = cubin::module(&device.ctx, "vision_ops")?;
        Self::load_with_modules(checkpoint, device, conformer, &speech, &vision)
    }

    pub(super) fn load_with_modules(
        checkpoint: MappedCheckpoint,
        device: &Device,
        conformer: &FastConformer,
        speech: &Arc<CudaModule>,
        vision: &Arc<CudaModule>,
    ) -> Result<Self> {
        let root = conformer.prefix;
        let stream = Arc::clone(&device.stream);
        let blas = CudaBlas::new(Arc::clone(&stream))?;
        unsafe {
            cublas_sys::cublasSetMathMode(
                *blas.handle(),
                cublas_sys::cublasMath_t::CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION,
            )
            .result()?;
        }
        let common = cubin::module(&device.ctx, "q38_common")?;
        let sample = cubin::module(&device.ctx, "sample")?;
        let ops = Ops {
            conv2d: cubin::bind(speech, "speech_ops", "speech_conv2d_f32")?,
            mask_time: cubin::bind(speech, "speech_ops", "speech_mask_time_f32")?,
            pack: cubin::bind(speech, "speech_ops", "speech_pack_subsample_f32")?,
            depthwise: cubin::bind(speech, "speech_ops", "speech_depthwise_conv_f32")?,
            batch_norm: cubin::bind(speech, "speech_ops", "speech_batch_norm_f32")?,
            residual: cubin::bind(speech, "speech_ops", "speech_residual_f32")?,
            relative_attention: cubin::bind(speech, "speech_ops", "speech_relative_attention_f32")?,
            lstm: cubin::bind(speech, "speech_ops", "lstm_step_f32")?,
            activation: cubin::bind(vision, "vision_ops", "activation_f32")?,
            bias: cubin::bind(vision, "vision_ops", "vision_bias_f32")?,
            layer_norm: cubin::bind(&common, "q38_common", "q38_layer_norm_f32")?,
            argmax: cubin::bind(&sample, "sample", "argmax_f32")?,
            row_scale: cubin::bind(speech, "speech_ops", "speech_row_scale_f32")?,
        };
        let mut subsample_conv = Vec::new();
        for name in conformer.conv_names {
            subsample_conv.push(SubsampleConv {
                weight: tensor(
                    &checkpoint,
                    &stream,
                    &format!("{root}.{name}.weight"),
                    &[256, 1, 3, 3],
                )?,
                bias: tensor(&checkpoint, &stream, &format!("{root}.{name}.bias"), &[256])?,
            });
        }
        let mut subsample_pointwise = Vec::new();
        for name in conformer.pointwise_names {
            subsample_pointwise.push(linear_shaped(
                &checkpoint,
                &stream,
                &format!("{root}.{name}"),
                256,
                256,
                true,
                &[256, 256, 1, 1],
            )?);
        }
        let subsample_linear = linear(
            &checkpoint,
            &stream,
            &format!("{root}.{}", conformer.linear_name),
            conformer.hidden,
            conformer.linear_in,
            true,
        )?;
        let subsample = Subsample {
            conv: subsample_conv
                .try_into()
                .map_err(|_| anyhow::anyhow!("subsample convolution count"))?,
            pointwise: subsample_pointwise
                .try_into()
                .map_err(|_| anyhow::anyhow!("subsample pointwise count"))?,
        };
        let mut blocks = Vec::new();
        for index in 0..conformer.layers {
            let prefix = format!("{root}.layers.{index}");
            let attention_bias = conformer.attention_bias;
            let convolution_bias = conformer.convolution_bias;
            let feed_forward = |branch: &str| -> Result<FeedForward> {
                Ok(FeedForward {
                    norm: norm(
                        &checkpoint,
                        &stream,
                        &format!("{prefix}.norm_{branch}"),
                        conformer.hidden,
                    )?,
                    up: linear(
                        &checkpoint,
                        &stream,
                        &format!("{prefix}.{branch}.linear1"),
                        conformer.hidden * 4,
                        conformer.hidden,
                        attention_bias,
                    )?,
                    down: linear(
                        &checkpoint,
                        &stream,
                        &format!("{prefix}.{branch}.linear2"),
                        conformer.hidden,
                        conformer.hidden * 4,
                        attention_bias,
                    )?,
                })
            };
            let attention = |name: &str, bias: bool| -> Result<Linear> {
                linear(
                    &checkpoint,
                    &stream,
                    &format!("{prefix}.self_attn.{name}"),
                    conformer.hidden,
                    conformer.hidden,
                    bias,
                )
            };
            blocks.push(Block {
                ff1: feed_forward("feed_forward1")?,
                ff2: feed_forward("feed_forward2")?,
                attention: Attention {
                    q: attention(conformer.attention_names[0], attention_bias)?,
                    k: attention(conformer.attention_names[1], attention_bias)?,
                    v: attention(conformer.attention_names[2], attention_bias)?,
                    o: attention(conformer.attention_names[3], attention_bias)?,
                    relative: attention(conformer.attention_names[4], false)?,
                    bias_u: tensor(
                        &checkpoint,
                        &stream,
                        &format!("{}.self_attn.{}", prefix, conformer.attention_names[5]),
                        &[
                            conformer.heads as usize,
                            conformer.hidden as usize / conformer.heads as usize,
                        ],
                    )?,
                    bias_v: tensor(
                        &checkpoint,
                        &stream,
                        &format!("{}.self_attn.{}", prefix, conformer.attention_names[6]),
                        &[
                            conformer.heads as usize,
                            conformer.hidden as usize / conformer.heads as usize,
                        ],
                    )?,
                },
                convolution: Convolution {
                    norm: norm(
                        &checkpoint,
                        &stream,
                        &format!("{prefix}.norm_conv"),
                        conformer.hidden,
                    )?,
                    pointwise1: linear_shaped(
                        &checkpoint,
                        &stream,
                        &format!("{prefix}.conv.pointwise_conv1"),
                        conformer.hidden * 2,
                        conformer.hidden,
                        convolution_bias,
                        &[conformer.hidden as usize * 2, conformer.hidden as usize, 1],
                    )?,
                    depthwise: tensor(
                        &checkpoint,
                        &stream,
                        &format!("{prefix}.conv.depthwise_conv.weight"),
                        &[conformer.hidden as usize, 1, conformer.conv_kernel as usize],
                    )?,
                    depthwise_bias: if convolution_bias {
                        Some(tensor(
                            &checkpoint,
                            &stream,
                            &format!("{prefix}.conv.depthwise_conv.bias"),
                            &[conformer.hidden as usize],
                        )?)
                    } else {
                        None
                    },
                    conv_weight: tensor(
                        &checkpoint,
                        &stream,
                        &format!("{prefix}.conv.{}.weight", conformer.conv_norm_name),
                        &[conformer.hidden as usize],
                    )?,
                    conv_bias: tensor(
                        &checkpoint,
                        &stream,
                        &format!("{prefix}.conv.{}.bias", conformer.conv_norm_name),
                        &[conformer.hidden as usize],
                    )?,
                    running_mean: if conformer.conv_batch_norm {
                        Some(tensor(
                            &checkpoint,
                            &stream,
                            &format!("{prefix}.conv.{}.running_mean", conformer.conv_norm_name),
                            &[conformer.hidden as usize],
                        )?)
                    } else {
                        None
                    },
                    running_var: if conformer.conv_batch_norm {
                        Some(tensor(
                            &checkpoint,
                            &stream,
                            &format!("{prefix}.conv.{}.running_var", conformer.conv_norm_name),
                            &[conformer.hidden as usize],
                        )?)
                    } else {
                        None
                    },
                    pointwise2: linear_shaped(
                        &checkpoint,
                        &stream,
                        &format!("{prefix}.conv.pointwise_conv2"),
                        conformer.hidden,
                        conformer.hidden,
                        convolution_bias,
                        &[conformer.hidden as usize, conformer.hidden as usize, 1],
                    )?,
                },
                attention_norm: norm(
                    &checkpoint,
                    &stream,
                    &format!("{prefix}.norm_self_att"),
                    conformer.hidden,
                )?,
                output_norm: norm(
                    &checkpoint,
                    &stream,
                    &format!("{prefix}.norm_out"),
                    conformer.hidden,
                )?,
            });
        }
        stream.synchronize()?;
        Ok(Self {
            conformer: *conformer,
            stream,
            subsample,
            subsample_linear,
            blas,
            lane_up: None,
            blocks,
            position_slots: OnceLock::new(),
            ops,
            #[cfg(test)]
            encode_calls: AtomicU64::new(0),
        })
    }
}
