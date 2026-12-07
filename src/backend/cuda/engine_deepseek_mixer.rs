use super::*;

/// Cross-derived mixer geometry of one DeepSeek-V4.1 model, checked against
/// the config once at setup (stored layouts, model definition Attention).
pub(super) struct MixerGeometry {
    pub(super) hidden: usize,
    pub(super) heads: usize,
    pub(super) head_dim: usize,
    pub(super) window: usize,
    pub(super) rotary: usize,
    pub(super) q_lora: usize,
    pub(super) o_rank: usize,
    pub(super) o_groups: usize,
    /// Per-group wo_a input width: `heads * head_dim / o_groups`.
    pub(super) o_in: usize,
}

impl MixerGeometry {
    pub(super) fn new(spec: &ModelSpec) -> Result<Self> {
        let ds = spec
            .deepseek_v41
            .as_ref()
            .context("DeepSeek-V4.1 geometry missing")?;
        let geometry = Self {
            hidden: spec.hidden as usize,
            heads: spec.q_heads as usize,
            head_dim: spec.head_dim as usize,
            window: ds.window_size as usize,
            rotary: spec.rotary_dim as usize,
            q_lora: ds.q_lora_rank as usize,
            o_rank: ds.o_lora_rank as usize,
            o_groups: ds.o_groups as usize,
            o_in: (spec.q_heads * spec.head_dim / ds.o_groups) as usize,
        };
        ensure!(
            spec.q_width == spec.q_heads * spec.head_dim,
            "DeepSeek-V4.1 q_width {} != heads {} x head_dim {}",
            spec.q_width,
            spec.q_heads,
            spec.head_dim
        );
        ensure!(
            spec.q_width.is_multiple_of(ds.o_groups),
            "DeepSeek-V4.1 q_width {} is not a multiple of o_groups {}",
            spec.q_width,
            ds.o_groups
        );
        ensure!(
            spec.rotary_dim == ds.qk_rope_head_dim,
            "DeepSeek-V4.1 rotary_dim {} != qk_rope_head_dim {}",
            spec.rotary_dim,
            ds.qk_rope_head_dim
        );
        ensure!(
            geometry.rotary >= 2
                && geometry.rotary.is_multiple_of(2)
                && geometry.rotary <= geometry.head_dim,
            "DeepSeek-V4.1 rotary tail {} is odd, below 2, or exceeds head_dim {}",
            geometry.rotary,
            geometry.head_dim
        );
        ensure!(
            geometry.head_dim.is_multiple_of(32),
            "DeepSeek-V4.1 head_dim {} must be a multiple of 32 for the ring quantization",
            geometry.head_dim
        );
        ensure!(
            geometry.o_in.is_multiple_of(32),
            "DeepSeek-V4.1 group width {} must be a multiple of 32 for the output quantization",
            geometry.o_in
        );
        ensure!(
            geometry.o_rank.is_multiple_of(32),
            "DeepSeek-V4.1 o_lora_rank {} must be a multiple of 32 so one 32x32 weight scale block never spans two groups",
            geometry.o_rank
        );
        ensure!(
            geometry.window >= 1,
            "DeepSeek-V4.1 window {} is below 1",
            geometry.window
        );
        Ok(geometry)
    }
}

/// Inverse rotary frequencies of one layer kind, derived from the config
/// through the spec (model definition precompute_freqs_cis): ratio-0 layers
/// use plain rope_theta, the compressed kinds use compress_rope_theta with the
/// YaRN ramp over the original context.
pub(super) fn rotary_inv_freq(
    spec: &ModelSpec,
    ds: &DeepseekV41Config,
    ratio: u8,
) -> Result<Vec<f32>> {
    let dim = spec.rotary_dim;
    let half = dim / 2;
    ensure!(half >= 1, "DeepSeek-V4.1 rotary_dim {dim} is below 2");
    let base = if ratio != 0 {
        ds.compress_rope_theta
    } else {
        spec.rope_theta
    };
    let mut freqs: Vec<f32> = (0..half)
        .map(|i| 1.0f32 / base.powf(2.0 * i as f32 / dim as f32))
        .collect();
    if ratio != 0 {
        let original = f64::from(ds.original_max_position);
        let corrected = |rotations: f64| {
            f64::from(dim) * (original / (rotations * 2.0 * std::f64::consts::PI)).ln()
                / (2.0 * f64::from(base).ln())
        };
        let low = corrected(f64::from(ds.beta_fast)).floor().max(0.0) as usize;
        let high = (corrected(f64::from(ds.beta_slow)).ceil() as usize).min(dim as usize - 1);
        let span = (high as f32 - low as f32).max(1e-3);
        for (i, freq) in freqs.iter_mut().enumerate() {
            let ramp = ((i as f32 - low as f32) / span).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            *freq = *freq / ds.rope_factor * (1.0 - smooth) + *freq * smooth;
        }
    }
    Ok(freqs)
}

/// Owned device weight bytes of one layer's mixer (the audited manifest path
/// uploads them byte-exact). Stored layouts: wq_a `[q_lora, hidden]` bf16,
/// q_norm `[q_lora]` bf16, wq_b `[heads*head_dim, q_lora]` bf16, wkv
/// `[head_dim, hidden]` bf16, kv_norm `[head_dim]` bf16, attn_sink `[heads]`
/// f32, wo_a `[o_groups*o_rank, heads*head_dim/o_groups]` E4M3 codes, wo_a
/// scale `[(o_groups*o_rank)/32, (heads*head_dim/o_groups)/32]` E8M0, wo_b
/// `[hidden, o_groups*o_rank]` bf16.
/// One published FP8 projection: `[n, k]` E4M3 codes with
/// `[ceil(n/32), ceil(k/32)]` E8M0 scales, consumed natively.
pub struct Fp8Projection {
    pub codes: CudaSlice<u8>,
    pub scale: CudaSlice<u8>,
}

pub struct MixerWeights {
    pub wq_a: Fp8Projection,
    pub q_norm: CudaSlice<u8>,
    pub wq_b: Fp8Projection,
    pub wkv: Fp8Projection,
    pub kv_norm: CudaSlice<u8>,
    pub attn_sink: CudaSlice<u8>,
    pub wo_a: CudaSlice<u8>,
    pub wo_a_scale: CudaSlice<u8>,
    pub wo_b: Fp8Projection,
}

/// DeepSeek-V4.1 Mixer runtime (model definition Attention.forward, decode
/// path): wq_a/q_norm/wq_b and wkv/kv_norm, the adjacent-pair rotary on the
/// tail with per-layer-kind parameters from the spec, the ring write, the
/// latent window attention over the visible slots oldest first, and the
/// per-32 quantized attention output through the block-diagonal wo_a and wo_b.
/// The per-layer K ring lives in StateStore (`LatentRing`); the mixer holds
/// weights only.
pub struct DeepseekMixer {
    pub(super) dsa: Option<dsa::Runtime>,
    pub(super) compress_ratios: Vec<u8>,
    pub(super) ops: LatentWindowAttention,
    pub(super) common: CommonOpsRef,
    pub(super) geometry: MixerGeometry,
    pub(super) layout: crate::fp8::Fp8ScaleLayout,
    pub(super) weights: Vec<Option<MixerWeights>>,
    pub(super) inv_freq: Vec<CudaSlice<f32>>,
    pub(super) eps: f32,
    pub(super) slots: CudaSlice<i32>,
    #[cfg(test)]
    pub(super) query_stores: std::cell::RefCell<std::collections::BTreeMap<String, Vec<bf16>>>,
    pub(super) rotary_fwd: CudaSlice<f32>,
    pub(super) rotary_inv: CudaSlice<f32>,
    pub(super) q_lora: CudaSlice<bf16>,
    pub(super) o: CudaSlice<bf16>,
    pub(super) o_codes: CudaSlice<u8>,
    pub(super) o_scales: CudaSlice<u8>,
    pub(super) groups: CudaSlice<bf16>,
    /// Prepared activation codes/scales per projection K (hidden, q_lora,
    /// o_width): `[rows, k]` codes and `[rows, k/32]` E8M0 scales.
    pub(super) act_hidden_codes: CudaSlice<u8>,
    pub(super) act_hidden_scales: CudaSlice<u8>,
    pub(super) act_lora_codes: CudaSlice<u8>,
    pub(super) act_lora_scales: CudaSlice<u8>,
    pub(super) act_o_codes: CudaSlice<u8>,
    pub(super) act_o_scales: CudaSlice<u8>,
    pub(super) rows: usize,
}

#[cfg(test)]
impl DeepseekMixer {
    /// Host copy of the attention output before its quantization and of the
    /// post-wo_a groups, both for the first `rows` rows.
    pub(crate) fn attn_output_host(
        &self,
        s: &std::sync::Arc<crate::backend::gpu::CudaStream>,
        rows: usize,
    ) -> Result<(Vec<bf16>, Vec<bf16>)> {
        let q_width = self.geometry.heads * self.geometry.head_dim;
        let o_width = self.geometry.o_groups * self.geometry.o_rank;
        Ok((
            s.clone_dtoh(&self.o.slice(..rows * q_width))?,
            s.clone_dtoh(&self.groups.slice(..rows * o_width))?,
        ))
    }
}

#[cfg(test)]
impl DeepseekMixer {
    /// Host copy of the hidden activation codes and E8M0 scales the projections consume.
    pub(crate) fn activation_codes_host(
        &self,
        s: &std::sync::Arc<crate::backend::gpu::CudaStream>,
        rows: usize,
        width: usize,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        Ok((
            s.clone_dtoh(&self.act_hidden_codes.slice(..rows * width))?,
            s.clone_dtoh(&self.act_hidden_scales.slice(..rows * (width / 32)))?,
        ))
    }

    /// Host copy of the wo_b input codes and E8M0 scales of the first row, and
    /// of `wo_b` weight row `dim` with its per-32 block scales.
    pub(crate) fn wo_b_row_host(
        &self,
        s: &std::sync::Arc<crate::backend::gpu::CudaStream>,
        layer: usize,
        dim: usize,
    ) -> Result<WoBRow> {
        let weights = self
            .weights
            .get(layer)
            .with_context(|| {
                format!("DeepSeek-V4.1 mixer layer {layer} is outside the layer plan")
            })?
            .as_ref()
            .context("DeepSeek-V4.1 mixer layer has no bound weights")?;
        let width = self.geometry.o_groups * self.geometry.o_rank;
        ensure!(
            dim < self.geometry.hidden,
            "wo_b row {dim} is outside the {} hidden rows",
            self.geometry.hidden
        );
        let blocks = width / 32;
        Ok(WoBRow {
            act_codes: s.clone_dtoh(&self.act_o_codes.slice(..width))?,
            act_scales: s.clone_dtoh(&self.act_o_scales.slice(..blocks))?,
            w_codes: s.clone_dtoh(&weights.wo_b.codes.slice(dim * width..(dim + 1) * width))?,
            w_scales: s.clone_dtoh(
                &weights
                    .wo_b
                    .scale
                    .slice((dim / 32) * blocks..(dim / 32 + 1) * blocks),
            )?,
        })
    }

    /// Host copy of the visible ring slot ids the attention consumed.
    pub(crate) fn visible_slots_host(
        &self,
        s: &std::sync::Arc<crate::backend::gpu::CudaStream>,
        count: usize,
    ) -> Result<Vec<i32>> {
        s.clone_dtoh(&self.slots.slice(..count))
            .context("DeepSeek device readback")
    }

    pub(crate) fn replay_recorded_window(&self, input: RecordedWindowReplay<'_>) -> Result<()> {
        let RecordedWindowReplay {
            s,
            blas,
            ring,
            layer,
            position,
            q,
            codes,
            scales,
            out,
        } = input;
        let g = &self.geometry;
        let q_width = g.heads * g.head_dim;
        let o_width = g.o_groups * g.o_rank;
        let weights = self
            .weights
            .get(layer)
            .with_context(|| format!("DeepSeek-V4.1 mixer layer {layer} has no bound weights"))?
            .as_ref()
            .with_context(|| format!("DeepSeek-V4.1 mixer layer {layer} has no bound weights"))?;
        ensure!(
            q.len() >= q_width
                && out.len() >= g.hidden
                && codes.len() == g.window * g.head_dim
                && scales.len() == g.window * (g.head_dim / 32),
            "recorded window replay operand geometry"
        );
        s.memcpy_htod(codes, &mut ring.codes)?;
        s.memcpy_htod(scales, &mut ring.scales)?;
        let visible = (position + 1).min(g.window);
        self.ops
            .window_slots(
                s,
                &mut TensorMut(
                    view(&self.slots, s, 0, [visible as u32], [1])
                        .context("recorded window slot view")?,
                ),
                Position::Fixed(position as i32),
            )
            .context("recorded window slots")?;
        let sink = weight_view::<f32, 1>(&weights.attn_sink, s, [g.heads as u32], "attn_sink")?;
        self.ops
            .run::<false>(
                s,
                LwaInputs {
                    q: view(
                        q,
                        s,
                        0,
                        [g.heads as u32, g.head_dim as u32],
                        [g.head_dim as u64, 1],
                    )
                    .context("recorded window q view")?,
                    k_codes: view(
                        &ring.codes,
                        s,
                        0,
                        [g.window as u32, g.head_dim as u32],
                        [g.head_dim as u64, 1],
                    )
                    .context("recorded window code view")?,
                    k_scales: view(
                        &ring.scales,
                        s,
                        0,
                        [g.window as u32, (g.head_dim / 32) as u32],
                        [(g.head_dim / 32) as u64, 1],
                    )
                    .context("recorded window scale view")?,
                    slot_ids: view(&self.slots, s, 0, [visible as u32], [1])
                        .context("recorded window slot input view")?,
                    sink,
                    inv_rotary: view(&self.rotary_inv, s, 0, [g.rotary as u32], [1])
                        .context("recorded window rotary view")?,
                },
                &mut TensorMut(
                    view(
                        &self.o,
                        s,
                        0,
                        [g.heads as u32, g.head_dim as u32],
                        [g.head_dim as u64, 1],
                    )
                    .context("recorded window output view")?,
                ),
                0,
                Position::Fixed(position as i32),
            )
            .context("recorded window attention")?;
        self.ops
            .act_quant(
                s,
                view(&self.o, s, 0, [1, q_width as u32], [q_width as u64, 1])
                    .context("recorded replay o input view")?,
                &mut TensorMut(
                    view(
                        &self.o_codes,
                        s,
                        0,
                        [1, q_width as u32],
                        [q_width as u64, 1],
                    )
                    .context("recorded replay o code view")?,
                ),
                &mut TensorMut(
                    view(
                        &self.o_scales,
                        s,
                        0,
                        [1, (q_width / 32) as u32],
                        [(q_width / 32) as u64, 1],
                    )
                    .context("recorded replay o scale view")?,
                ),
            )
            .context("recorded replay o quantization")?;
        self.ops
            .group_project::<false>(
                s,
                view(
                    &self.o_codes,
                    s,
                    0,
                    [1, g.o_groups as u32, g.o_in as u32],
                    [q_width as u64, g.o_in as u64, 1],
                )
                .context("recorded replay wo_a code view")?,
                view(
                    &self.o_scales,
                    s,
                    0,
                    [1, g.o_groups as u32, (g.o_in / 32) as u32],
                    [(q_width / 32) as u64, (g.o_in / 32) as u64, 1],
                )
                .context("recorded replay wo_a scale view")?,
                weight_view::<u8, 2>(&weights.wo_a, s, [o_width as u32, g.o_in as u32], "wo_a")?,
                weight_view::<u8, 2>(
                    &weights.wo_a_scale,
                    s,
                    [(o_width / 32) as u32, (g.o_in / 32) as u32],
                    "wo_a_scale",
                )?,
                &mut TensorMut(
                    view(&self.groups, s, 0, [1, o_width as u32], [o_width as u64, 1])
                        .context("recorded replay group output view")?,
                ),
            )
            .context("recorded replay wo_a projection")?;
        self.ops
            .act_quant(
                s,
                view(&self.groups, s, 0, [1, o_width as u32], [o_width as u64, 1])
                    .context("recorded replay group input view")?,
                &mut TensorMut(
                    view(
                        &self.act_o_codes,
                        s,
                        0,
                        [1, o_width as u32],
                        [o_width as u64, 1],
                    )
                    .context("recorded replay wo_b code view")?,
                ),
                &mut TensorMut(
                    view(
                        &self.act_o_scales,
                        s,
                        0,
                        [1, (o_width / 32) as u32],
                        [(o_width / 32) as u64, 1],
                    )
                    .context("recorded replay wo_b scale view")?,
                ),
            )
            .context("recorded replay wo_b quantization")?;
        let fp8 = blas.fp8_ops()?;
        let weight_codes = weight_view::<u8, 2>(
            &weights.wo_b.codes,
            s,
            [g.hidden as u32, o_width as u32],
            "wo_b codes",
        )?;
        let weight_scales = weight_view::<u8, 2>(
            &weights.wo_b.scale,
            s,
            [g.hidden.div_ceil(32) as u32, o_width.div_ceil(32) as u32],
            "wo_b scales",
        )?;
        let act_codes = view(
            &self.act_o_codes,
            s,
            0,
            [1, o_width as u32],
            [o_width as u64, 1],
        )
        .context("recorded replay wo_b activation code view")?;
        let act_scales = view(
            &self.act_o_scales,
            s,
            0,
            [1, (o_width / 32) as u32],
            [(o_width / 32) as u64, 1],
        )
        .context("recorded replay wo_b activation scale view")?;
        let output = TensorMut(
            view(out, s, 0, [1, g.hidden as u32], [g.hidden as u64, 1])
                .context("recorded replay output view")?,
        );
        let plan = fp8.bind_block(
            crate::backend::cuda::linear::LinearWeightRef::Fp8 {
                codes: weight_codes,
                scale: crate::backend::cuda::linear::Fp8ScaleRef::E8m0(weight_scales),
                layout: self.layout,
            },
            act_codes,
            crate::backend::cuda::linear::Fp8ScaleRef::E8m0(act_scales),
            &output,
        )?;
        plan.run(s)
    }

    /// Host copy of the query latent after its norm, before the wq_b quantization.
    pub(crate) fn query_latent_host(
        &self,
        s: &std::sync::Arc<crate::backend::gpu::CudaStream>,
        rows: usize,
    ) -> Result<Vec<bf16>> {
        s.clone_dtoh(&self.q_lora.slice(..rows * self.geometry.q_lora))
            .context("DeepSeek device readback")
    }

    /// Host copy of the post-RoPE query rows and the post-RoPE K row of one step.
    pub(crate) fn query_key_host(
        &self,
        s: &std::sync::Arc<crate::backend::gpu::CudaStream>,
        qkv: &CudaSlice<bf16>,
        rows: usize,
    ) -> Result<(Vec<bf16>, Vec<bf16>)> {
        let q_width = self.geometry.heads * self.geometry.head_dim;
        let k0 = rows * q_width;
        Ok((
            s.clone_dtoh(&qkv.slice(..k0))?,
            s.clone_dtoh(&qkv.slice(k0..k0 + self.geometry.head_dim))?,
        ))
    }
}

/// One mixer call over the engine work buffers.
pub(crate) struct MixerStep<'a> {
    pub(crate) position: usize,
    pub(crate) rows: usize,
    pub(crate) x: &'a CudaSlice<bf16>,
    pub(crate) qkv: &'a mut CudaSlice<bf16>,
    pub(crate) out: &'a mut CudaSlice<bf16>,
    pub(crate) seq: SeqRef,
    pub(crate) block: Option<&'a mut super::super::super::latent_window_attention::BlockWindow>,
}

/// Dense view over owned mixer weight bytes.
pub(super) fn weight_view<T: Copy, const R: usize>(
    bytes: &CudaSlice<u8>,
    s: &Arc<CudaStream>,
    shape: [u32; R],
    name: &str,
) -> Result<Tensor<T, R>> {
    let (stride, count) = dense_layout(shape)?;
    let span = count
        .checked_mul(std::mem::size_of::<T>() as u64)
        .context("mixer weight byte count overflow")?;
    ensure!(
        u64::try_from(bytes.len())? == span,
        "DeepSeek-V4.1 mixer {name} allocation holds {} bytes; shape {shape:?} needs {span}",
        bytes.len()
    );
    let (ptr, _) = bytes.device_ptr(s);
    unsafe { Tensor::new(ptr, shape, stride, span) }
}

impl DeepseekMixer {
    pub(in super::super::super) fn check_decode_ready(&self) -> Result<()> {
        ensure!(
            self.dsa.is_some(),
            "DeepSeek-V4.1 decode native DSA runtime is not bound"
        );
        Ok(())
    }

    /// Allocates the runtime for `layers` layers and `rows` decode rows; the
    /// per-layer weights are bound separately.
    pub fn new(
        ctx: &Arc<CudaContext>,
        s: &Arc<CudaStream>,
        spec: &ModelSpec,
        layers: usize,
        rows: usize,
    ) -> Result<Self> {
        Self::new_range(ctx, s, spec, 0..layers, rows)
    }

    pub(super) fn new_range(
        ctx: &Arc<CudaContext>,
        s: &Arc<CudaStream>,
        spec: &ModelSpec,
        range: std::ops::Range<usize>,
        rows: usize,
    ) -> Result<Self> {
        let ds = spec
            .deepseek_v41
            .as_ref()
            .context("DeepSeek-V4.1 geometry missing")?;
        let geometry = MixerGeometry::new(spec)?;
        let layers = range.len();
        ensure!(
            layers > 0 && range.end <= ds.compress_ratios.len(),
            "DeepSeek-V4.1 mixer layer count {layers} is zero or exceeds the compress_ratios extent {}",
            ds.compress_ratios.len()
        );
        ensure!(
            rows > 0,
            "DeepSeek-V4.1 mixer needs at least one row (workspace capacity)"
        );
        let mut inv_freq = Vec::with_capacity(layers);
        for layer in range.clone() {
            let ratio = ds.compress_ratios[layer];
            let freqs = rotary_inv_freq(spec, ds, ratio)?;
            inv_freq.push(s.clone_htod(&freqs)?);
        }
        let q_width = geometry.heads * geometry.head_dim;
        let window = geometry.window;
        let rotary = geometry.rotary;
        let q_lora = geometry.q_lora;
        let o_groups = geometry.o_groups;
        let o_rank = geometry.o_rank;
        let layout = spec
            .linear_format
            .fp8_layout()
            .context("DeepSeek-V4.1 linear format has no FP8 block layout")?;
        ensure!(
            matches!(
                &layout,
                crate::fp8::Fp8ScaleLayout::Block(
                    block
                ) if block.dtype() == safetensors::Dtype::F8_E8M0 && block.block() == [32, 32]
            ),
            "DeepSeek-V4.1 projections require the published [32,32] E8M0 block layout, got {layout:?}"
        );
        let hidden = geometry.hidden;
        let o_width = o_groups * o_rank;
        Ok(Self {
            ops: LatentWindowAttention::new(ctx)?,
            dsa: None,
            compress_ratios: ds.compress_ratios[range].to_vec(),
            common: CommonOpsRef::new(ctx)?,
            geometry,
            layout,
            weights: (0..layers).map(|_| None).collect(),
            inv_freq,
            eps: spec.rms_eps,
            slots: s.alloc_zeros(window)?,
            #[cfg(test)]
            query_stores: std::cell::RefCell::default(),
            rotary_fwd: s.alloc_zeros(rows * rotary)?,
            rotary_inv: s.alloc_zeros(rows * rotary)?,
            q_lora: s.alloc_zeros(rows * q_lora)?,
            o: s.alloc_zeros(rows * q_width)?,
            o_codes: s.alloc_zeros(rows * q_width)?,
            o_scales: s.alloc_zeros(rows * (q_width / 32))?,
            groups: s.alloc_zeros(rows * o_groups * o_rank)?,
            act_hidden_codes: s.alloc_zeros(rows * hidden)?,
            act_hidden_scales: s.alloc_zeros(rows * (hidden / 32))?,
            act_lora_codes: s.alloc_zeros(rows * q_lora)?,
            act_lora_scales: s.alloc_zeros(rows * (q_lora / 32))?,
            act_o_codes: s.alloc_zeros(rows * o_width)?,
            act_o_scales: s.alloc_zeros(rows * (o_width / 32))?,
            rows,
        })
    }

    /// Binds the weight bytes of one layer.
    pub fn bind_layer(&mut self, layer: usize, weights: MixerWeights) -> Result<()> {
        ensure!(
            layer < self.weights.len(),
            "DeepSeek-V4.1 mixer layer {layer} is outside the bound {} layers",
            self.weights.len()
        );
        let g = &self.geometry;
        let q_width = g.heads * g.head_dim;
        for (name, bytes, expected) in [
            ("q_norm", &weights.q_norm, 2 * g.q_lora),
            ("kv_norm", &weights.kv_norm, 2 * g.head_dim),
            ("attn_sink", &weights.attn_sink, 4 * g.heads),
            ("wo_a", &weights.wo_a, g.o_groups * g.o_rank * g.o_in),
            (
                "wo_a_scale",
                &weights.wo_a_scale,
                g.o_groups * g.o_rank / 32 * g.o_in / 32,
            ),
        ] {
            ensure!(
                bytes.len() == expected,
                "DeepSeek-V4.1 mixer {name} holds {} bytes; the bound geometry needs {expected}",
                bytes.len()
            );
        }
        for (name, projection, n, k) in [
            ("wq_a", &weights.wq_a, g.q_lora, g.hidden),
            ("wq_b", &weights.wq_b, q_width, g.q_lora),
            ("wkv", &weights.wkv, g.head_dim, g.hidden),
            ("wo_b", &weights.wo_b, g.hidden, g.o_groups * g.o_rank),
        ] {
            ensure!(
                projection.codes.len() == n * k
                    && projection.scale.len() == n.div_ceil(32) * k.div_ceil(32),
                "DeepSeek-V4.1 mixer {name} holds {}+{} bytes; the bound geometry needs {}+{}",
                projection.codes.len(),
                projection.scale.len(),
                n * k,
                n.div_ceil(32) * k.div_ceil(32)
            );
        }
        self.weights[layer] = Some(weights);
        Ok(())
    }

    /// Reallocates the per-row scratch for a larger workspace; the weights,
    /// StateStore rings and rotary tables are retained.
    pub fn grow(&mut self, s: &Arc<CudaStream>, rows: usize) -> Result<()> {
        ensure!(rows >= self.rows, "DeepSeek-V4.1 mixer rows cannot shrink");
        if rows == self.rows {
            return Ok(());
        }
        ensure!(
            self.dsa.is_none(),
            "DSA workspace growth requires rebinding setup plans"
        );
        let g = &self.geometry;
        let q_width = g.heads * g.head_dim;
        self.rotary_fwd = s.alloc_zeros(rows * g.rotary)?;
        self.rotary_inv = s.alloc_zeros(rows * g.rotary)?;
        self.q_lora = s.alloc_zeros(rows * g.q_lora)?;
        self.o = s.alloc_zeros(rows * q_width)?;
        self.o_codes = s.alloc_zeros(rows * q_width)?;
        self.o_scales = s.alloc_zeros(rows * (q_width / 32))?;
        self.groups = s.alloc_zeros(rows * g.o_groups * g.o_rank)?;
        self.act_hidden_codes = s.alloc_zeros(rows * g.hidden)?;
        self.act_hidden_scales = s.alloc_zeros(rows * (g.hidden / 32))?;
        self.act_lora_codes = s.alloc_zeros(rows * g.q_lora)?;
        self.act_lora_scales = s.alloc_zeros(rows * (g.q_lora / 32))?;
        let o_width = g.o_groups * g.o_rank;
        self.act_o_codes = s.alloc_zeros(rows * o_width)?;
        self.act_o_scales = s.alloc_zeros(rows * (o_width / 32))?;
        self.rows = rows;
        Ok(())
    }

    pub(super) fn project<const ACCURATE: bool>(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        weight: &Fp8Projection,
        input: (Tensor<u8, 2>, Tensor<u8, 2>),
        output: TensorMut<bf16, 2>,
    ) -> Result<()> {
        let n = output.0.shape[1];
        let k = input.0.shape[1];
        let weight = super::super::super::linear::LinearWeightRef::Fp8 {
            codes: weight_view::<u8, 2>(&weight.codes, s, [n, k], "projection codes")?,
            scale: super::super::super::linear::Fp8ScaleRef::E8m0(weight_view::<u8, 2>(
                &weight.scale,
                s,
                [n.div_ceil(32), k.div_ceil(32)],
                "projection scales",
            )?),
            layout: self.layout,
        };
        let ops = blas.fp8_ops()?;
        let scale = super::super::super::linear::Fp8ScaleRef::E8m0(input.1);
        let plan = if ACCURATE {
            ops.bind_accurate_block(weight, input.0, scale, &output)?
        } else {
            ops.bind_block(weight, input.0, scale, &output)?
        };
        plan.run(s)
    }

    /// One decode step of `step.rows` rows at positions
    /// `step.position..step.position+step.rows` (model definition
    /// Attention.forward with start_pos = position): the projections run over
    /// the row batch, then each row writes its ring slot and attends over the
    /// visible window ending at its own position, oldest first.
    pub(crate) fn run<const ACCURATE: bool>(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        rope: &Ops,
        ring: &LatentRing,
        step: MixerStep<'_>,
        layer: usize,
    ) -> Result<()> {
        let MixerStep {
            position,
            rows,
            x,
            qkv,
            out,
            seq,
            block,
        } = step;
        let g = &self.geometry;
        let q_width = g.heads * g.head_dim;
        let o_width = g.o_groups * g.o_rank;
        let weights = self
            .weights
            .get(layer)
            .with_context(|| format!("DeepSeek-V4.1 mixer layer {layer} has no bound weights"))?
            .as_ref()
            .with_context(|| format!("DeepSeek-V4.1 mixer layer {layer} has no bound weights"))?;
        ensure!(
            ring.codes.len() == g.window * g.head_dim
                && ring.scales.len() == g.window * (g.head_dim / 32),
            "DeepSeek-V4.1 mixer layer {layer} ring holds {}+{} bytes; the geometry needs {}+{}",
            ring.codes.len(),
            ring.scales.len(),
            g.window * g.head_dim,
            g.window * (g.head_dim / 32)
        );
        ensure!(
            rows >= 1 && rows <= self.rows,
            "DeepSeek-V4.1 mixer rows {rows} are outside the runtime capacity {}",
            self.rows
        );
        ensure!(
            rows <= g.window,
            "DeepSeek-V4.1 mixer rows {rows} exceed the window {}",
            g.window
        );
        let end = position
            .checked_add(rows)
            .context("DeepSeek-V4.1 mixer position extent overflow")?;
        ensure!(
            end <= i32::MAX as usize,
            "DeepSeek-V4.1 mixer position {position} + {rows} exceeds the position extent"
        );
        ensure!(
            x.len() >= rows * g.hidden
                && qkv.len() >= rows * (q_width + g.head_dim)
                && out.len() >= rows * g.hidden,
            "DeepSeek-V4.1 mixer work buffers do not hold {rows} rows"
        );
        #[cfg(test)]
        let capture_query = |stage: &str, values: &CudaSlice<bf16>, width: usize| -> Result<()> {
            let staged = self.query_stores.borrow().contains_key("staged");
            if staged
                || (layer == 4
                    && position == 128
                    && rows == 1
                    && std::env::var_os("FF_DS41_LAYERS_FIXTURE").is_some())
            {
                let count = if staged { rows * width } else { width };
                self.query_stores
                    .borrow_mut()
                    .insert(stage.to_owned(), s.clone_dtoh(&values.slice(..count))?);
            }
            Ok(())
        };
        let proj = |name: &str,
                    weight: &Fp8Projection,
                    n: usize,
                    k: usize,
                    x_codes: &CudaSlice<u8>,
                    x_scales: &CudaSlice<u8>,
                    y: TensorMut<bf16, 2>|
         -> Result<()> {
            ensure!(
                y.0.shape == [rows as u32, n as u32],
                "projection output extent"
            );
            Self::project::<ACCURATE>(
                self,
                s,
                blas,
                weight,
                (
                    view(x_codes, s, 0, [rows as u32, k as u32], [k as u64, 1])?,
                    view(
                        x_scales,
                        s,
                        0,
                        [rows as u32, k.div_ceil(32) as u32],
                        [k.div_ceil(32) as u64, 1],
                    )?,
                ),
                y,
            )
            .with_context(|| format!("DeepSeek {name}"))
        };
        let x_view = view(
            x,
            s,
            0,
            [rows as u32, g.hidden as u32],
            [g.hidden as u64, 1],
        )?;
        let lora = view(
            &self.q_lora,
            s,
            0,
            [rows as u32, g.q_lora as u32],
            [g.q_lora as u64, 1],
        )?;
        let q = view(
            qkv,
            s,
            0,
            [rows as u32, q_width as u32],
            [q_width as u64, 1],
        )?;
        let kv = view(
            qkv,
            s,
            rows * q_width,
            [rows as u32, g.head_dim as u32],
            [g.head_dim as u64, 1],
        )?;
        // wq_a -> q_norm (in place) -> wq_b into the q block of qkv; the
        // activation quantizes per-32 K before the native FP8 block gemv.
        self.ops.act_quant(
            s,
            x_view,
            &mut TensorMut(view(
                &self.act_hidden_codes,
                s,
                0,
                [rows as u32, g.hidden as u32],
                [g.hidden as u64, 1],
            )?),
            &mut TensorMut(view(
                &self.act_hidden_scales,
                s,
                0,
                [rows as u32, (g.hidden / 32) as u32],
                [(g.hidden / 32) as u64, 1],
            )?),
        )?;
        proj(
            "wq_a",
            &weights.wq_a,
            g.q_lora,
            g.hidden,
            &self.act_hidden_codes,
            &self.act_hidden_scales,
            TensorMut(view(
                &self.q_lora,
                s,
                0,
                [rows as u32, g.q_lora as u32],
                [g.q_lora as u64, 1],
            )?),
        )?;
        let domain = RowDomain {
            meta: seq,
            row_base: 0,
            row_capacity: rows as u32,
        };
        #[cfg(test)]
        capture_query("q_a", &self.q_lora, g.q_lora)?;
        let options = RmsOptions {
            mode: RmsMode::Unrounded,
            eps: self.eps,
        };
        let lora3 = view(
            &self.q_lora,
            s,
            0,
            [rows as u32, 1, g.q_lora as u32],
            [g.q_lora as u64, g.q_lora as u64, 1],
        )?;
        self.common.norm.rms_with(
            s,
            domain,
            lora3,
            weight_view::<bf16, 1>(&weights.q_norm, s, [g.q_lora as u32], "q_norm")?,
            &mut TensorMut(lora3),
            options,
        )?;
        #[cfg(test)]
        capture_query("q_norm", &self.q_lora, g.q_lora)?;
        self.ops.act_quant(
            s,
            lora,
            &mut TensorMut(view(
                &self.act_lora_codes,
                s,
                0,
                [rows as u32, g.q_lora as u32],
                [g.q_lora as u64, 1],
            )?),
            &mut TensorMut(view(
                &self.act_lora_scales,
                s,
                0,
                [rows as u32, (g.q_lora / 32) as u32],
                [(g.q_lora / 32) as u64, 1],
            )?),
        )?;
        proj(
            "wq_b",
            &weights.wq_b,
            q_width,
            g.q_lora,
            &self.act_lora_codes,
            &self.act_lora_scales,
            TensorMut(q),
        )?;
        #[cfg(test)]
        capture_query("q_b", qkv, q_width)?;
        // wkv -> kv_norm (in place) into the kv block of qkv; the hidden
        // activation codes are reused from the wq_a quantization.
        proj(
            "wkv",
            &weights.wkv,
            g.head_dim,
            g.hidden,
            &self.act_hidden_codes,
            &self.act_hidden_scales,
            TensorMut(kv),
        )?;
        #[cfg(test)]
        if self.query_stores.borrow().contains_key("staged") {
            self.query_stores.borrow_mut().insert(
                "kv_a".into(),
                s.clone_dtoh(&qkv.slice(rows * q_width..rows * (q_width + g.head_dim)))?,
            );
        }
        let kv3 = view(
            qkv,
            s,
            rows * q_width,
            [rows as u32, 1, g.head_dim as u32],
            [g.head_dim as u64, g.head_dim as u64, 1],
        )?;
        self.common.norm.rms_with(
            s,
            domain,
            kv3,
            weight_view::<bf16, 1>(&weights.kv_norm, s, [g.head_dim as u32], "kv_norm")?,
            &mut TensorMut(kv3),
            options,
        )?;
        #[cfg(test)]
        if self.query_stores.borrow().contains_key("staged") {
            self.query_stores.borrow_mut().insert(
                "kv_norm".into(),
                s.clone_dtoh(&qkv.slice(rows * q_width..rows * (q_width + g.head_dim)))?,
            );
        }
        // Rotary rows for this step's positions, then the tail rotation on q
        // and kv (model definition apply_rotary_emb, adjacent pairs).
        let mut fwd = TensorMut(view(
            &self.rotary_fwd,
            s,
            0,
            [rows as u32, g.rotary as u32],
            [g.rotary as u64, 1],
        )?);
        let mut inv = TensorMut(view(
            &self.rotary_inv,
            s,
            0,
            [rows as u32, g.rotary as u32],
            [g.rotary as u64, 1],
        )?);
        rope.rope_pair_rows(
            s,
            view(&self.inv_freq[layer], s, 0, [(g.rotary / 2) as u32], [1])?,
            Position::Sequence { meta: seq, row: 0 },
            rows,
            &mut fwd,
            &mut inv,
        )?;
        let rotary = fwd.0;
        rope.rope_pair_tail(
            s,
            &mut TensorMut(view(
                qkv,
                s,
                0,
                [rows as u32, g.heads as u32, g.head_dim as u32],
                [q_width as u64, g.head_dim as u64, 1],
            )?),
            rotary,
        )?;
        rope.rope_pair_tail(s, &mut TensorMut(kv3), rotary)?;
        ensure!(
            block.is_none() || self.compress_ratios[layer] == 0,
            "block attention requires uncompressed KV"
        );
        let indexed = if self.compress_ratios[layer] != 0 {
            let runtime = self
                .dsa
                .as_ref()
                .context("DSA live-state runtime is unbound")?;
            runtime.run(self, s, blas, rope, layer, rows)?;
            Some(runtime)
        } else {
            None
        };
        if let Some(block) = block {
            let capacity = g.window + rows;
            ensure!(
                block.codes.len() == capacity * g.head_dim
                    && block.scales.len() == capacity * g.head_dim / 32
                    && block.slots.len() == capacity,
                "block attention workspace extent"
            );
            s.memcpy_dtod(
                &ring.codes,
                &mut block.codes.slice_mut(..g.window * g.head_dim),
            )?;
            s.memcpy_dtod(
                &ring.scales,
                &mut block.scales.slice_mut(..g.window * g.head_dim / 32),
            )?;
            self.ops.act_quant(
                s,
                kv,
                &mut TensorMut(view(
                    &block.codes,
                    s,
                    g.window * g.head_dim,
                    [rows as u32, g.head_dim as u32],
                    [g.head_dim as u64, 1],
                )?),
                &mut TensorMut(view(
                    &block.scales,
                    s,
                    g.window * g.head_dim / 32,
                    [rows as u32, (g.head_dim / 32) as u32],
                    [(g.head_dim / 32) as u64, 1],
                )?),
            )?;
            self.ops.block_slots(
                s,
                &mut TensorMut(view(&block.slots, s, 0, [capacity as u32], [1])?),
                seq,
                g.window,
                rows,
            )?;
            let codes = view(
                &block.codes,
                s,
                0,
                [capacity as u32, g.head_dim as u32],
                [g.head_dim as u64, 1],
            )?;
            let scales = view(
                &block.scales,
                s,
                0,
                [capacity as u32, (g.head_dim / 32) as u32],
                [(g.head_dim / 32) as u64, 1],
            )?;
            let slots = view(&block.slots, s, 0, [capacity as u32], [1])?;
            let sink = weight_view::<f32, 1>(&weights.attn_sink, s, [g.heads as u32], "attn_sink")?;
            for row in 0..rows {
                self.ops.run::<ACCURATE>(
                    s,
                    LwaInputs {
                        q: view(
                            qkv,
                            s,
                            row * q_width,
                            [g.heads as u32, g.head_dim as u32],
                            [g.head_dim as u64, 1],
                        )?,
                        k_codes: codes,
                        k_scales: scales,
                        slot_ids: slots,
                        sink,
                        inv_rotary: view(
                            &self.rotary_inv,
                            s,
                            row * g.rotary,
                            [g.rotary as u32],
                            [1],
                        )?,
                    },
                    &mut TensorMut(view(
                        &self.o,
                        s,
                        row * q_width,
                        [g.heads as u32, g.head_dim as u32],
                        [g.head_dim as u64, 1],
                    )?),
                    0,
                    Position::Sequence {
                        meta: seq,
                        row: (rows - 1) as u32,
                    },
                )?;
            }
        } else if !ACCURATE && indexed.is_none() && rows > 1 {
            let shape = [rows as u32, g.heads as u32, g.head_dim as u32];
            let stride = [q_width as u64, g.head_dim as u64, 1];
            let codes = |data: &CudaSlice<u8>, n: usize, width: usize| -> Result<_> {
                Ok(TensorMut(view(
                    data,
                    s,
                    0,
                    [n as u32, width as u32],
                    [width as u64, 1],
                )?))
            };
            self.ops.causal_window(
                s,
                crate::backend::cuda::latent_window_attention::CausalWindow {
                    q: view(qkv, s, 0, shape, stride)?,
                    kv,
                    seq,
                    sink: weight_view::<f32, 1>(
                        &weights.attn_sink,
                        s,
                        [g.heads as u32],
                        "attn_sink",
                    )?,
                    rotary: view(
                        &self.rotary_inv,
                        s,
                        0,
                        [rows as u32, g.rotary as u32],
                        [g.rotary as u64, 1],
                    )?,
                    ring: codes(&ring.codes, g.window, g.head_dim)?,
                    ring_scales: codes(&ring.scales, g.window, g.head_dim / 32)?,
                    chunk: codes(&self.o_codes, rows, g.head_dim)?,
                    scales: codes(&self.o_scales, rows, g.head_dim / 32)?,
                    out: TensorMut(view(&self.o, s, 0, shape, stride)?),
                },
            )?;
        } else {
            // Per row: write the ring slot, list the visible slots oldest first,
            // attend. Later rows see earlier rows' writes and never the reverse.
            let mut codes = TensorMut(view(
                &ring.codes,
                s,
                0,
                [g.window as u32, g.head_dim as u32],
                [g.head_dim as u64, 1],
            )?);
            let mut scales = TensorMut(view(
                &ring.scales,
                s,
                0,
                [g.window as u32, (g.head_dim / 32) as u32],
                [(g.head_dim / 32) as u64, 1],
            )?);
            let sink = weight_view::<f32, 1>(&weights.attn_sink, s, [g.heads as u32], "attn_sink")?;
            let p_mode: i32 = 0;
            for row in 0..rows {
                let position = Position::Sequence {
                    meta: seq,
                    row: row as u32,
                };
                self.ops.ring_write(
                    s,
                    view(
                        qkv,
                        s,
                        rows * q_width + row * g.head_dim,
                        [1, g.head_dim as u32],
                        [g.head_dim as u64, 1],
                    )?,
                    position,
                    &mut codes,
                    &mut scales,
                )?;
                if let Some(runtime) = indexed {
                    runtime.attention(s, layer, rows, row)?;
                    continue;
                }
                let visible = g.window;
                self.ops.window_slots(
                    s,
                    &mut TensorMut(view(&self.slots, s, 0, [visible as u32], [1])?),
                    position,
                )?;
                self.ops.run::<false>(
                    s,
                    LwaInputs {
                        q: view(
                            qkv,
                            s,
                            row * q_width,
                            [g.heads as u32, g.head_dim as u32],
                            [g.head_dim as u64, 1],
                        )?,
                        k_codes: codes.0,
                        k_scales: scales.0,
                        slot_ids: view(&self.slots, s, 0, [visible as u32], [1])?,
                        sink,
                        inv_rotary: view(
                            &self.rotary_inv,
                            s,
                            row * g.rotary,
                            [g.rotary as u32],
                            [1],
                        )?,
                    },
                    &mut TensorMut(view(
                        &self.o,
                        s,
                        row * q_width,
                        [g.heads as u32, g.head_dim as u32],
                        [g.head_dim as u64, 1],
                    )?),
                    p_mode,
                    position,
                )?;
            }
        }
        // Attention output: per-32 quantization before the einsum, then the
        // block-diagonal wo_a per group and wo_b (model definition :786-790).
        self.ops.act_quant(
            s,
            view(
                &self.o,
                s,
                0,
                [rows as u32, q_width as u32],
                [q_width as u64, 1],
            )?,
            &mut TensorMut(view(
                &self.o_codes,
                s,
                0,
                [rows as u32, q_width as u32],
                [q_width as u64, 1],
            )?),
            &mut TensorMut(view(
                &self.o_scales,
                s,
                0,
                [rows as u32, (q_width / 32) as u32],
                [(q_width / 32) as u64, 1],
            )?),
        )?;
        self.ops.group_project::<ACCURATE>(
            s,
            view(
                &self.o_codes,
                s,
                0,
                [rows as u32, g.o_groups as u32, g.o_in as u32],
                [q_width as u64, g.o_in as u64, 1],
            )?,
            view(
                &self.o_scales,
                s,
                0,
                [rows as u32, g.o_groups as u32, (g.o_in / 32) as u32],
                [(q_width / 32) as u64, (g.o_in / 32) as u64, 1],
            )?,
            weight_view::<u8, 2>(&weights.wo_a, s, [o_width as u32, g.o_in as u32], "wo_a")?,
            weight_view::<u8, 2>(
                &weights.wo_a_scale,
                s,
                [(o_width / 32) as u32, (g.o_in / 32) as u32],
                "wo_a_scale",
            )?,
            &mut TensorMut(view(
                &self.groups,
                s,
                0,
                [rows as u32, o_width as u32],
                [o_width as u64, 1],
            )?),
        )?;
        self.ops.act_quant(
            s,
            view(
                &self.groups,
                s,
                0,
                [rows as u32, o_width as u32],
                [o_width as u64, 1],
            )?,
            &mut TensorMut(view(
                &self.act_o_codes,
                s,
                0,
                [rows as u32, o_width as u32],
                [o_width as u64, 1],
            )?),
            &mut TensorMut(view(
                &self.act_o_scales,
                s,
                0,
                [rows as u32, (o_width / 32) as u32],
                [(o_width / 32) as u64, 1],
            )?),
        )?;
        proj(
            "wo_b",
            &weights.wo_b,
            g.hidden,
            o_width,
            &self.act_o_codes,
            &self.act_o_scales,
            TensorMut(view(
                out,
                s,
                0,
                [rows as u32, g.hidden as u32],
                [g.hidden as u64, 1],
            )?),
        )?;
        Ok(())
    }
}
