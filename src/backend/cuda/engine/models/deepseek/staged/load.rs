use super::*;

fn projection(loader: &mut Loader<'_>, name: &str, n: usize, k: usize) -> Result<Fp8Projection> {
    Ok(Fp8Projection {
        codes: loader.load_bytes(
            &format!("{name}.weight"),
            &[n, k],
            safetensors::Dtype::F8_E4M3,
        )?,
        scale: loader.load_bytes(
            &format!("{name}.scale"),
            &[n.div_ceil(32), k.div_ceil(32)],
            safetensors::Dtype::F8_E8M0,
        )?,
    })
}

pub(in super::super) fn load_layer(
    loader: &mut Loader<'_>,
    p: &str,
    mix: &MixerGeometry,
    ffn: &FfnGeometry,
    binding: HcBinding,
) -> Result<(
    HcSublayerWeights,
    HcSublayerWeights,
    MixerWeights,
    FfnWeights,
)> {
    let h = mix.hidden;
    let i = ffn.shared_intermediate;
    let hc = |loader: &mut Loader<'_>, role: &str| -> Result<HcSublayerWeights> {
        let basis = usize::try_from(super::super::super::super::super::ops::mhc::mix_rows(
            binding.params.mult,
        ))?;
        Ok(HcSublayerWeights {
            fn_w: loader.load_bytes(
                &format!("{p}.hc_{role}_fn"),
                &[basis, binding.params.mult as usize * h],
                safetensors::Dtype::F32,
            )?,
            base: loader.load_bytes(
                &format!("{p}.hc_{role}_base"),
                &[basis],
                safetensors::Dtype::F32,
            )?,
            scale: loader.load_bytes(
                &format!("{p}.hc_{role}_scale"),
                &[3],
                safetensors::Dtype::F32,
            )?,
        })
    };
    let attn_hc = hc(loader, "attn")?;
    let ffn_hc = hc(loader, "ffn")?;
    let mut bytes = |name: &str, shape: &[usize], dtype| {
        loader.load_bytes(&format!("{p}.{name}"), shape, dtype)
    };
    let q_norm = bytes(
        "attn.q_norm.weight",
        &[mix.q_lora],
        safetensors::Dtype::BF16,
    )?;
    let kv_norm = bytes(
        "attn.kv_norm.weight",
        &[mix.head_dim],
        safetensors::Dtype::BF16,
    )?;
    let attn_sink = bytes("attn.attn_sink", &[mix.heads], safetensors::Dtype::F32)?;
    let o_width = mix.o_groups * mix.o_rank;
    let wo_a = bytes(
        "attn.wo_a.weight",
        &[o_width, mix.o_in],
        safetensors::Dtype::F8_E4M3,
    )?;
    let wo_a_scale = bytes(
        "attn.wo_a.scale",
        &[o_width / 32, mix.o_in / 32],
        safetensors::Dtype::F8_E8M0,
    )?;
    let norm = bytes("attn_norm.weight", &[h], safetensors::Dtype::BF16)?;
    let post_norm = bytes("ffn_norm.weight", &[h], safetensors::Dtype::BF16)?;
    let gate_weight = bytes(
        "ffn.gate.weight",
        &[ffn.experts, h],
        safetensors::Dtype::BF16,
    )?;
    let gate_bias = bytes("ffn.gate.bias", &[ffn.experts], safetensors::Dtype::F32)?;
    let shared_gate_codes = bytes(
        "ffn.shared_experts.w1.weight",
        &[i, h],
        safetensors::Dtype::F8_E4M3,
    )?;
    let shared_gate_scales = bytes(
        "ffn.shared_experts.w1.scale",
        &[i.div_ceil(32), h / 32],
        safetensors::Dtype::F8_E8M0,
    )?;
    let shared_up_codes = bytes(
        "ffn.shared_experts.w3.weight",
        &[i, h],
        safetensors::Dtype::F8_E4M3,
    )?;
    let shared_up_scales = bytes(
        "ffn.shared_experts.w3.scale",
        &[i.div_ceil(32), h / 32],
        safetensors::Dtype::F8_E8M0,
    )?;
    let shared_down_codes = bytes(
        "ffn.shared_experts.w2.weight",
        &[h, i],
        safetensors::Dtype::F8_E4M3,
    )?;
    let shared_down_scales = bytes(
        "ffn.shared_experts.w2.scale",
        &[h.div_ceil(32), i / 32],
        safetensors::Dtype::F8_E8M0,
    )?;
    Ok((
        attn_hc,
        ffn_hc,
        MixerWeights {
            wq_a: projection(loader, &format!("{p}.attn.wq_a"), mix.q_lora, h)?,
            q_norm,
            wq_b: projection(
                loader,
                &format!("{p}.attn.wq_b"),
                mix.heads * mix.head_dim,
                mix.q_lora,
            )?,
            wkv: projection(loader, &format!("{p}.attn.wkv"), mix.head_dim, h)?,
            kv_norm,
            attn_sink,
            wo_a,
            wo_a_scale,
            wo_b: projection(loader, &format!("{p}.attn.wo_b"), h, o_width)?,
        },
        FfnWeights {
            gate_weight,
            gate_bias,
            norm,
            post_norm,
            shared_gate_codes,
            shared_gate_scales,
            shared_up_codes,
            shared_up_scales,
            shared_down_codes,
            shared_down_scales,
        },
    ))
}

pub(in super::super) fn routed(
    loader: &mut Loader<'_>,
    p: &str,
    h: usize,
    i: usize,
) -> Result<RoutedExpertWeights> {
    Ok(RoutedExpertWeights {
        gate_codes: loader.load_bytes(
            &format!("{p}.w1.weight"),
            &[i, h / 2],
            safetensors::Dtype::I8,
        )?,
        gate_scales: loader.load_bytes(
            &format!("{p}.w1.scale"),
            &[i, h / 32],
            safetensors::Dtype::F8_E8M0,
        )?,
        up_codes: loader.load_bytes(
            &format!("{p}.w3.weight"),
            &[i, h / 2],
            safetensors::Dtype::I8,
        )?,
        up_scales: loader.load_bytes(
            &format!("{p}.w3.scale"),
            &[i, h / 32],
            safetensors::Dtype::F8_E8M0,
        )?,
        down_codes: loader.load_bytes(
            &format!("{p}.w2.weight"),
            &[h, i / 2],
            safetensors::Dtype::I8,
        )?,
        down_scales: loader.load_bytes(
            &format!("{p}.w2.scale"),
            &[h, i / 32],
            safetensors::Dtype::F8_E8M0,
        )?,
    })
}

pub(super) fn copy_ring_rows(
    stream: &Arc<CudaStream>,
    source: &LatentRing,
    destination: &mut LatentRing,
    (mut src, mut dst): (usize, usize),
    mut count: usize,
    width: usize,
) -> Result<()> {
    ensure!(
        width > 0 && width.is_multiple_of(32),
        "invalid latent ring width"
    );
    let src_rows = source.codes.len() / width;
    let dst_rows = destination.codes.len() / width;
    ensure!(
        src_rows > 0
            && dst_rows > 0
            && source.codes.len().is_multiple_of(width)
            && destination.codes.len().is_multiple_of(width)
            && source.scales.len() == source.codes.len() / 32
            && destination.scales.len() == destination.codes.len() / 32,
        "invalid latent ring storage"
    );
    while count != 0 {
        src %= src_rows;
        dst %= dst_rows;
        let n = count.min(src_rows - src).min(dst_rows - dst);
        for (from, to, stride) in [
            (&source.codes, &mut destination.codes, width),
            (&source.scales, &mut destination.scales, width / 32),
        ] {
            stream.memcpy_dtod(
                &from.slice(src * stride..(src + n) * stride),
                &mut to.slice_mut(dst * stride..(dst + n) * stride),
            )?;
        }
        count -= n;
        src += n;
        dst += n;
    }
    Ok(())
}

pub(crate) struct StagedDraft {
    pub config: DraftConfig,
    pub(super) stream: Arc<CudaStream>,
    pub(super) capacity: usize,
    pub(super) rows: usize,
    pub(super) hc: HcRuntime,
    pub(super) mixer: DeepseekMixer,
    pub(super) ffn: DeepseekFfn,
    pub(super) router_weights: Vec<CudaSlice<f32>>,
    pub(super) router_input: CudaSlice<f32>,
    pub(super) router_cast: CudaFunction,
    pub(super) slots: Option<super::super::super::super::moe::Slots>,
    pub(super) main_projection: Fp8Projection,
    pub(super) main_norm: CudaSlice<bf16>,
    pub(super) final_norm: CudaSlice<bf16>,
    pub(super) markov_embed: CudaSlice<bf16>,
    pub(super) markov_head: CudaSlice<bf16>,
    pub(super) confidence: CudaSlice<bf16>,
    pub(super) rings: Vec<LatentRing>,
    pub(super) checkpoint: Vec<LatentRing>,
    pub(super) block: BlockWindow,
    pub(super) sequence: CudaSlice<i32>,
    pub(super) position: CudaSlice<i32>,
    pub(super) positions: CudaSlice<i32>,
    pub(super) prepare: CudaFunction,
    pub(super) ids: CudaSlice<u32>,
    pub(super) tokens: CudaSlice<u32>,
    pub(super) main: CudaSlice<bf16>,
    pub(super) main_codes: CudaSlice<u8>,
    pub(super) main_scales: CudaSlice<u8>,
    pub(super) kv: CudaSlice<bf16>,
    pub(super) x: CudaSlice<bf16>,
    pub(super) n: CudaSlice<bf16>,
    pub(super) qkv: CudaSlice<bf16>,
    pub(super) out: CudaSlice<bf16>,
    pub(super) base: CudaSlice<f32>,
    pub(super) bias: CudaSlice<f32>,
    pub(super) scores: CudaSlice<f32>,
    pub(super) parent: CudaSlice<bf16>,
    pub(super) confidences: CudaSlice<f32>,
    pub(super) host_confidence: Vec<f32>,
    pub(super) proposal_fault: CudaSlice<u32>,
    pub(super) validate_anchor: CudaFunction,
    pub(super) parent_embedding: CudaFunction,
    pub(super) sum: CudaFunction,
    pub(super) confidence_dot: CudaFunction,
    pub(super) head_projection: CudaFunction,
    pub(super) half_head: Option<StagedHalfHead>,
    #[cfg(feature = "cuda")]
    pub(super) graphs: Vec<(CudaGraph, CudaGraph)>,
    #[cfg(feature = "cuda")]
    pub(super) captured_depth: usize,
    #[cfg(all(test, feature = "cuda"))]
    pub(super) diagnostic_suffix: Option<CudaGraph>,
}

impl StagedDraft {
    #[cfg(all(test, feature = "cuda"))]
    pub(in crate::backend::cuda) fn test_bits(&self) -> Result<Vec<u8>> {
        let mut output = Vec::new();
        for values in [&self.x, &self.n, &self.hc.stream] {
            super::super::super::super::super::engine::copy::bits(
                &self.stream,
                values,
                &mut output,
            )?;
        }
        for values in [
            &self.base,
            &self.scores,
            &self.confidences,
            &self.hc.mix_pre,
            &self.hc.mix_post,
            &self.hc.mix_comb,
        ] {
            for value in self.stream.clone_dtoh(values)? {
                output.extend_from_slice(&value.to_bits().to_le_bytes());
            }
        }
        for token in self.stream.clone_dtoh(&self.tokens)? {
            output.extend_from_slice(&token.to_le_bytes());
        }
        self.state_bits(0, 128, &mut output)?;
        Ok(output)
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn resident(
        path: &Path,
        d: &Device,
        config: DraftConfig,
        capacity: usize,
        rows: usize,
        blas: &mut Blas,
    ) -> Result<Self> {
        blas.enable_fp8(&d.ctx)?;
        Self::new(path, d, config, capacity, rows, (false, blas))
    }

    pub(crate) fn load(
        path: &Path,
        d: &Device,
        config: DraftConfig,
        capacity: usize,
        rows: usize,
        blas: &Blas,
    ) -> Result<Self> {
        Self::new(path, d, config, capacity, rows, (true, blas))
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn capture(
        &mut self,
        depth: usize,
        target: (&CudaSlice<bf16>, &CudaSlice<bf16>),
        mut compute: Compute<'_>,
    ) -> Result<()> {
        ensure!(
            self.ffn.tiered && self.graphs.is_empty(),
            "staged graph binding is not empty/tiered"
        );
        let stream = self.stream.clone();
        let before = stream.context().mem_get_info()?.0;
        MarkovRows::Prefix(depth).count(self.config.block_size)?;
        let mut graphs = Vec::with_capacity(self.config.num_hidden_layers);
        for stage in 0..self.config.num_hidden_layers {
            let prefix = super::super::super::super::moe::graphs::record_stream(&stream, || {
                self.prefix(stage, 1, target.0, &mut compute, None)
            })?;
            let suffix = self.capture_suffix(stage, target.1, MarkovRows::Prefix(depth))?;
            #[cfg(test)]
            if stage + 1 == self.config.num_hidden_layers {
                let full = self.capture_suffix(stage, target.1, MarkovRows::Full(None))?;
                full.upload()?;
                self.diagnostic_suffix = Some(full);
            }
            prefix.upload()?;
            suffix.upload()?;
            stream.synchronize()?;
            graphs.push((prefix, suffix));
        }
        let after = stream.context().mem_get_info()?.0;
        eprintln!(
            "{}",
            serde_json::json!({"staged_graph_binding": {
                "segments": graphs.len() * 2 + usize::from(cfg!(test)), "free_before_bytes": before, "free_after_bytes": after,
                "allocation_bytes": before.saturating_sub(after)
            }})
        );
        self.graphs = graphs;
        self.captured_depth = depth;
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn capture_suffix(
        &mut self,
        stage: usize,
        head: &CudaSlice<bf16>,
        selection: MarkovRows<'_>,
    ) -> Result<CudaGraph> {
        let stream = self.stream.clone();
        super::super::super::super::moe::graphs::record_stream(&stream, || {
            self.ffn.contribute::<true, false>(
                &stream,
                self.config.block_size,
                (&self.n, &mut self.out),
                stage,
                Accumulator::Fp32,
                None,
            )?;
            self.suffix(stage, None)?;
            if stage + 1 == self.config.num_hidden_layers {
                self.heads(head, None, selection)?;
            }
            Ok(())
        })
    }

    #[cfg(feature = "cuda")]
    pub(in crate::backend::cuda) fn bind_slots(
        &mut self,
        slots: super::super::super::super::moe::Slots,
    ) -> Result<()> {
        ensure!(
            self.ffn.tiered && self.slots.is_none(),
            "staged expert service already bound or resident"
        );
        self.slots = Some(slots);
        Ok(())
    }

    fn new(
        path: &Path,
        d: &Device,
        config: DraftConfig,
        capacity: usize,
        rows: usize,
        execution: (bool, &Blas),
    ) -> Result<Self> {
        let (tiered, blas) = execution;
        let spec = ModelSpec::read(path)?;
        let staged = config
            .staged
            .as_ref()
            .context("staged draft config missing")?;
        let geometry = staged.catalogue.geometry();
        ensure!(
            rows >= config.block_size && capacity >= rows,
            "staged draft capacity"
        );
        let target_capacity = capacity;
        let capacity = target_capacity
            .checked_add(config.block_size)
            .filter(|&extent| i32::try_from(extent).is_ok())
            .context("staged draft scratch position extent exceeds i32")?;
        let mut binding = deepseek_hc_binding(&spec)?;
        binding.rounding = HcRounding::Fp32ResidualSum;
        let mix = MixerGeometry::new(&spec)?;
        let mut fg = FfnGeometry::new(&spec)?;
        fg.experts = geometry.experts as usize;
        fg.top_k = geometry.top_k as usize;
        let (h, b, rank, stages, window, width) = (
            config.hidden_size,
            config.block_size,
            config.markov_rank,
            config.num_hidden_layers,
            mix.window,
            mix.head_dim,
        );
        let s = &d.stream;
        let mut hc = HcRuntime::new(&d.ctx, s, binding, stages, b)?;
        let mut mixer = DeepseekMixer::new_range(
            &d.ctx,
            s,
            &spec,
            spec.layers.len()..spec.layers.len() + stages,
            rows,
        )?;
        let rotary = super::super::super::super::super::engine::cubin::module(&d.ctx, "rope")?
            .load_function("rope_inv_freq")?;
        for inverse in &mut mixer.inv_freq {
            unsafe {
                s.launch_builder(&rotary)
                    .arg(inverse)
                    .arg(&spec.rope_theta)
                    .arg(&(mix.rotary as i32))
                    .launch(super::super::super::super::super::ops::common::flat(
                        mix.rotary / 2,
                    ))?;
            }
        }
        let mut ffn = DeepseekFfn::new_scoped(&d.ctx, s, &spec, geometry, rows)?;
        let mapped = crate::format::checkpoint::MappedCheckpoint::open(path)?;
        let mut manifest =
            mapped.manifest(&spec, crate::format::checkpoint::LoadPolicy::TextOnly)?;
        for (name, entry) in &mut manifest.entries {
            entry.load = entry.scope == crate::format::checkpoint::TensorScope::Mtp
                && !name.ends_with(".ffn.gate.bias_vl")
                && (!tiered || !name.contains(".ffn.experts."));
        }
        let active_nonexpert = manifest
            .entries
            .iter()
            .filter(|(name, entry)| entry.load && !name.contains(".ffn.experts."))
            .count();
        let text_vl_deferred = manifest
            .entries
            .iter()
            .filter(|(name, entry)| {
                entry.scope == crate::format::checkpoint::TensorScope::Mtp
                    && name.ends_with(".ffn.gate.bias_vl")
                    && !entry.load
            })
            .count();
        ensure!(
            active_nonexpert == 94 && text_vl_deferred == 3,
            "staged text manifest tensor counts differ"
        );
        let expected = staged.resident_weight_bytes
            + if tiered {
                0
            } else {
                staged.catalogue.slot_bytes()
                    * u64::from(geometry.layers)
                    * u64::from(geometry.experts)
            };
        let mut weights = super::super::super::super::super::weights::checkpoint_mapped(
            &mapped,
            d,
            Some(&manifest),
            false,
            |l| {
                let mut ffns = Vec::new();
                let mut routed_layers = Vec::new();
                for stage in 0..stages {
                    let p = format!("mtp.{stage}");
                    let (a, f, m, w) = load_layer(l, &p, &mix, &fg, binding)?;
                    hc.bind_layer(stage, a, f)?;
                    mixer.bind_layer(stage, m)?;
                    ffns.push(w);
                    let mut experts = Vec::new();
                    if !tiered {
                        for expert in 0..fg.experts {
                            experts.push(routed(
                                l,
                                &format!("{p}.ffn.experts.{expert}"),
                                h,
                                fg.expert_intermediate,
                            )?);
                        }
                    }
                    routed_layers.push(experts);
                }
                let main = projection(l, "mtp.0.main_proj", h, config.capture_width())?;
                let mut bf = |name: &str, shape: Vec<usize>| l.load(&[(name.into(), shape)]);
                Ok((
                    ffns,
                    main,
                    bf("mtp.0.main_norm.weight", vec![h])?,
                    bf("mtp.2.norm.weight", vec![h])?,
                    bf(
                        "mtp.2.markov_head.embed.weight",
                        vec![config.vocab_size, rank],
                    )?,
                    bf(
                        "mtp.2.markov_head.head.weight",
                        vec![config.vocab_size, rank],
                    )?,
                    bf("mtp.2.confidence_head.proj.weight", vec![1, h + rank])?,
                    routed_layers,
                    l.bytes,
                ))
            },
        )?
        .0;
        ensure!(
            weights.8 as u64 == expected,
            "staged upload bytes={} expected={expected}",
            weights.8
        );
        let half_head = if d.info.arch.fp16_stored_half() {
            let shared = mapped.tensor("head.weight")?;
            ensure!(
                shared.dtype() == safetensors::Dtype::BF16
                    && shared.shape() == [config.vocab_size, h],
                "invalid head.weight for staged projection"
            );
            check_shared_head_words(shared.data())?;
            let mut half = StagedHalfHead {
                cast: super::super::super::super::super::engine::cubin::module(
                    &d.ctx,
                    "q38_common",
                )?
                .load_function("checked_bf16_to_f16_words")?,
                shared_projection: super::super::super::super::super::engine::cubin::module(
                    &d.ctx,
                    "gemm_skinny",
                )?
                .load_function("gemm_skinny_bf16_weight_f16_input_f32")?,
                input: s.alloc_zeros(b * h)?,
                fault: s.alloc_zeros(1)?,
            };
            half.weight(s, "mtp.2.markov_head.embed.weight", &mut weights.4)?;
            half.weight(s, "mtp.2.markov_head.head.weight", &mut weights.5)?;
            half.weight(s, "mtp.2.confidence_head.proj.weight", &mut weights.6)?;
            Some(half)
        } else {
            None
        };
        eprintln!(
            "PASS STAGED_NATIVE_BIND stages={stages} expert_catalogue={} active_nonexpert={active_nonexpert} text_vl_deferred={text_vl_deferred} uploaded_bytes={} tiered={tiered} target_capacity={target_capacity} draft_capacity={capacity} missing=0 unexpected=0 initialized=0",
            geometry.layers * geometry.experts,
            weights.8
        );
        let router_cast =
            super::super::super::super::super::engine::cubin::module(&d.ctx, "vision_ops")?
                .load_function("bf16_words_to_f32")?;
        let mut router_weights = Vec::with_capacity(stages);
        for (stage, w) in weights.0.into_iter().enumerate() {
            let count = fg.experts * h;
            ensure!(
                w.gate_weight.len() == count * 2,
                "staged router storage extent"
            );
            let mut promoted = s.alloc_zeros::<f32>(count)?;
            unsafe {
                s.launch_builder(&router_cast)
                    .arg(&w.gate_weight)
                    .arg(&mut promoted)
                    .arg(&u32::try_from(count)?)
                    .launch(super::super::super::super::super::ops::common::flat(count))?;
            }
            router_weights.push(promoted);
            ffn.bind_layer(s, stage, w)?;
        }
        for (stage, experts) in weights.7.into_iter().enumerate() {
            for (expert, weight) in experts.into_iter().enumerate() {
                ffn.bind_routed(stage, expert, weight)?;
            }
        }
        if tiered {
            ffn.bind_tier(s)?;
        } else {
            ffn.finish_routed(s)?;
        }
        d.finish_upload()?;
        hc.prepare_f32_blas(s, blas)?;
        let rings = (0..stages)
            .map(|_| {
                Ok(LatentRing {
                    codes: s.alloc_zeros(window * width)?,
                    scales: s.alloc_zeros(window * width / 32)?,
                })
            })
            .collect::<Result<_>>()?;
        let checkpoint = (0..stages)
            .map(|_| {
                Ok(LatentRing {
                    codes: s.alloc_zeros(4 * width)?,
                    scales: s.alloc_zeros(4 * width / 32)?,
                })
            })
            .collect::<Result<_>>()?;
        let module = super::super::super::super::super::engine::cubin::module(&d.ctx, "markov")?;
        let capture = config.capture_width();
        let noise = config.mask_token_id;
        Ok(Self {
            config,
            stream: s.clone(),
            capacity,
            rows,
            hc,
            mixer,
            ffn,
            router_weights,
            router_input: s.alloc_zeros(b * h)?,
            router_cast,
            slots: None,
            main_projection: weights.1,
            main_norm: weights.2,
            final_norm: weights.3,
            markov_embed: weights.4,
            markov_head: weights.5,
            confidence: weights.6,
            rings,
            checkpoint,
            block: BlockWindow::new(s, window, width, b)?,
            sequence: s.alloc_zeros(8)?,
            position: s.alloc_zeros(1)?,
            positions: s.alloc_zeros(rows * 3)?,
            prepare: super::super::super::super::super::engine::cubin::module(&d.ctx, "rope")?
                .load_function("sequence_positions_causal")?,
            ids: s.clone_htod(&vec![noise; b])?,
            tokens: s.alloc_zeros(b + 1)?,
            main: s.alloc_zeros(rows * h)?,
            main_codes: s.alloc_zeros(rows * capture)?,
            main_scales: s.alloc_zeros(rows * capture / 32)?,
            kv: s.alloc_zeros(rows * width)?,
            x: s.alloc_zeros(b * h)?,
            n: s.alloc_zeros(b * h)?,
            qkv: s.alloc_zeros(b * (mix.heads * width + width))?,
            out: s.alloc_zeros(b * h)?,
            base: s.alloc_zeros(b * spec.vocab as usize)?,
            bias: s.alloc_zeros(spec.vocab as usize)?,
            scores: s.alloc_zeros(b * spec.vocab as usize)?,
            parent: s.alloc_zeros(rank)?,
            confidences: s.alloc_zeros(b)?,
            host_confidence: vec![0.0; b],
            proposal_fault: s.alloc_zeros(1)?,
            validate_anchor: module.load_function("validate_draft_anchor")?,
            parent_embedding: module.load_function("guarded_parent_embedding")?,
            sum: module.load_function("sum_argmax_f32")?,
            confidence_dot: module.load_function("concat_dot")?,
            half_head,
            head_projection: super::super::super::super::super::engine::cubin::module(
                &d.ctx,
                "gemm_skinny",
            )?
            .load_function("gemm_skinny_bf16_f32")?,
            #[cfg(feature = "cuda")]
            graphs: Vec::new(),
            #[cfg(feature = "cuda")]
            captured_depth: 0,
            #[cfg(all(test, feature = "cuda"))]
            diagnostic_suffix: None,
        })
    }
}
