use super::*;

/// Roles of a Qwen3-VL decoder layer's matrices in manifest name order; `mlp.gate_proj` and `mlp.up_proj` are
/// adjacent, so one `[2 * ffn, hidden]` view projects both.
pub(in crate::backend::gpu::models::minimax_h3) const TEXT_ROLES: [&str; 7] = [
    "mlp.down_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.q_proj.weight",
    "self_attn.v_proj.weight",
];

/// One Qwen3-VL decoder layer: matrices as views into `storage` or a dense streaming slot, norms owned.
pub(crate) struct TextLayer {
    input_norm: CudaSlice<bf16>,
    post_norm: CudaSlice<bf16>,
    q_norm: CudaSlice<bf16>,
    k_norm: CudaSlice<bf16>,
    matrices: MatrixViews,
    storage: Option<CudaSlice<bf16>>,
}

/// The offset and shape of each matrix view of a layer, in `Matrix` order.
pub(in crate::backend::gpu::models::minimax_h3) type MatrixShapes = [(usize, [u32; 2]); 6];

/// The matrix views of a conditioner layer, in manifest name order within the streamed layer bytes.
#[derive(Clone, Copy)]
pub(in crate::backend::gpu::models::minimax_h3) enum Matrix {
    Q,
    K,
    V,
    O,
    GateUp,
    Down,
}

impl Matrix {
    pub(in crate::backend::gpu::models::minimax_h3) fn name(self) -> &'static str {
        match self {
            Self::Q => "q",
            Self::K => "k",
            Self::V => "v",
            Self::O => "o",
            Self::GateUp => "gate_up",
            Self::Down => "down",
        }
    }
}

/// The offset and shape of the layer's six views within its streamed bytes: `q`, `k`, `v`, `o`, the
/// adjacent `gate` and `up` projections as one view, and `down`.
pub(in crate::backend::gpu::models::minimax_h3) fn matrix_shapes(
    block: &str,
    layout: &MatrixLayout,
) -> Result<MatrixShapes> {
    let (gate, gate_shape) = layout["mlp.gate_proj.weight"];
    let (up, up_shape) = layout["mlp.up_proj.weight"];
    ensure!(
        gate_shape == up_shape && up == gate + gate_shape[0] as usize * gate_shape[1] as usize,
        "{block}: gate and up projections are not adjacent"
    );
    Ok([
        layout["self_attn.q_proj.weight"],
        layout["self_attn.k_proj.weight"],
        layout["self_attn.v_proj.weight"],
        layout["self_attn.o_proj.weight"],
        (gate, [2 * gate_shape[0], gate_shape[1]]),
        layout["mlp.down_proj.weight"],
    ])
}

/// The matrix views of one conditioner layer. A layer with a fixed address holds its views from its
/// construction. An in-place streamed layer builds them at every visit on the address its
/// `begin_in_place` returned, and holds none from its `unbind` to its next `bind`.
pub(in crate::backend::gpu::models::minimax_h3) struct MatrixViews {
    name: String,
    views: Option<[Tensor<bf16, 2>; 6]>,
    /// The offset and shape of each view of an in-place layer; `None` for a layer with a fixed address.
    in_place: Option<MatrixShapes>,
}

impl MatrixViews {
    /// One matrix view at `offset` elements of the layer whose bytes start at `at`.
    fn view(at: u64, offset: usize, shape: [u32; 2]) -> Result<Tensor<bf16, 2>> {
        // SAFETY: the offset is a multiple of the matrix element and the layer base is 16-byte aligned.
        unsafe {
            Tensor::new(
                at + 2 * offset as u64,
                shape,
                [u64::from(shape[1]), 1],
                2 * u64::from(shape[0]) * u64::from(shape[1]),
            )
        }
    }

    /// The six matrix views of a layer whose bytes start at `at`.
    fn views(at: u64, shapes: &MatrixShapes) -> Result<[Tensor<bf16, 2>; 6]> {
        Ok([
            Self::view(at, shapes[0].0, shapes[0].1)?,
            Self::view(at, shapes[1].0, shapes[1].1)?,
            Self::view(at, shapes[2].0, shapes[2].1)?,
            Self::view(at, shapes[3].0, shapes[3].1)?,
            Self::view(at, shapes[4].0, shapes[4].1)?,
            Self::view(at, shapes[5].0, shapes[5].1)?,
        ])
    }

    /// The views of a layer whose bytes start at the fixed address `at`.
    pub(in crate::backend::gpu::models::minimax_h3) fn fixed(
        name: &str,
        at: u64,
        shapes: &MatrixShapes,
    ) -> Result<Self> {
        Ok(Self {
            name: name.to_owned(),
            views: Some(Self::views(at, shapes)?),
            in_place: None,
        })
    }

    /// The view table of a layer read in place; it holds no view until its first `bind`.
    pub(in crate::backend::gpu::models::minimax_h3) fn in_place(
        name: &str,
        shapes: MatrixShapes,
    ) -> Self {
        Self {
            name: name.to_owned(),
            views: None,
            in_place: Some(shapes),
        }
    }

    /// The layer builds its views on a supply slot at every visit.
    pub(in crate::backend::gpu::models::minimax_h3) fn is_in_place(&self) -> bool {
        self.in_place.is_some()
    }

    /// Binds the matrix views to the supply slot at `at`.
    pub(in crate::backend::gpu::models::minimax_h3) fn bind(&mut self, at: u64) -> Result<()> {
        let shapes = self
            .in_place
            .as_ref()
            .context("a layer that is not read in place has a fixed address")?;
        self.views = Some(Self::views(at, shapes)?);
        Ok(())
    }

    /// Drops the matrix views: the supply slot they read is no longer held.
    pub(in crate::backend::gpu::models::minimax_h3) fn unbind(&mut self) {
        self.views = None;
    }

    /// The layer's view of `matrix`; an error naming the layer while it is not bound.
    pub(in crate::backend::gpu::models::minimax_h3) fn matrix(
        &self,
        matrix: Matrix,
    ) -> Result<Tensor<bf16, 2>> {
        let views = self.views.as_ref().with_context(|| {
            format!(
                "{}: {} is read while the layer is not bound to a supply slot",
                self.name,
                matrix.name()
            )
        })?;
        Ok(views[matrix as usize])
    }
}

impl TextLayer {
    fn new(
        s: &Arc<CudaStream>,
        block: &str,
        (hidden, head_dim): (usize, usize),
        (slot, in_place): (Option<u64>, bool),
        preloaded: Option<(MatrixLayout, CudaSlice<bf16>)>,
        base: &mut Source<'_>,
    ) -> Result<Self> {
        // A resident layer has neither a slot address nor the in-place flag; a streamed layer has one.
        ensure!(
            !(in_place && slot.is_some()),
            "{block}: a layer is read in place and through a slot address"
        );
        let layout_of =
            || matrix_layout(base.manifest, block, &TEXT_ROLES).map(|(layout, _)| layout);
        // An in-place layer owns no storage and holds no address until its first `bind`.
        let (layout, at, storage) = if in_place {
            ensure!(
                preloaded.is_none(),
                "{block}: a layer read in place has resident storage"
            );
            (layout_of()?, 0, None)
        } else {
            match (slot, preloaded) {
                (Some(at), None) => (layout_of()?, at, None),
                (Some(_), Some(_)) => bail!("{block}: streamed layer has resident storage"),
                (None, Some((layout, owned))) => (layout, pointer(&owned, s), Some(owned)),
                (None, None) => {
                    let (layout, elements) = matrix_layout(base.manifest, block, &TEXT_ROLES)?;
                    let mut owned = s.alloc_zeros::<bf16>(elements)?;
                    for (role, (offset, shape)) in &layout {
                        let count = shape[0] as usize * shape[1] as usize;
                        base.fill(
                            s,
                            &format!("{block}.{role}"),
                            &mut owned.slice_mut(*offset..offset + count),
                        )?;
                    }
                    (layout, pointer(&owned, s), Some(owned))
                }
            }
        };
        let shapes = matrix_shapes(block, &layout)?;
        let matrices = if in_place {
            MatrixViews::in_place(block, shapes)
        } else {
            MatrixViews::fixed(block, at, &shapes)?
        };
        let norm = |base: &mut Source<'_>, name: &str, n: usize| {
            base.tensor::<bf16>(s, &format!("{block}.{name}.weight"), n)
        };
        let mut layer = Self {
            input_norm: norm(base, "input_layernorm", hidden)?,
            post_norm: norm(base, "post_attention_layernorm", hidden)?,
            q_norm: norm(base, "self_attn.q_norm", head_dim)?,
            k_norm: norm(base, "self_attn.k_norm", head_dim)?,
            matrices,
            storage: None,
        };
        layer.storage = storage;
        Ok(layer)
    }
}

/// Conditioner input over `rows` prompt rows: the BF16 input embeddings `[rows, hidden]` with the image rows already
/// spliced, the deepstack features added to the image rows after decoder layers `0..deepstack.len()`
/// (`[image rows, hidden]` each, image runs in order), the image runs as `(first row, rows)`, and the BF16 mRoPE
/// table `[rows, head_dim]` (cosines, then sines).
pub(crate) struct ConditionerInput<'a> {
    pub embeds: &'a [bf16],
    pub deepstack: &'a [CudaSlice<bf16>],
    pub runs: &'a [(usize, usize)],
    pub rope: &'a [bf16],
}

/// The Qwen3-VL conditioner text decoder: layers `0..layers.len()` of the published checkpoint, placed through
/// dense streaming; the output is the residual after the last layer (`hidden_states[layers]`). Activations are
/// allocated before the placement is derived; `media` bytes stay unplaced for the vision request.
pub(crate) struct Conditioner {
    #[cfg(test)]
    pub(crate) forwards: usize,
    #[cfg(test)]
    pub(crate) computations: usize,
    #[cfg(test)]
    pub(crate) vision_calls: usize,
    #[cfg(test)]
    pub(crate) swap_deepstack: bool,
    hidden: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    ffn: usize,
    eps: f32,
    capacity: usize,
    layers: Vec<TextLayer>,
    pub(in crate::backend::gpu::models::minimax_h3) tier: Option<DenseTier>,
    kernels: BlockKernels,
    flash: Flash,
    x: CudaSlice<bf16>,
    normed: CudaSlice<bf16>,
    q: CudaSlice<bf16>,
    k: CudaSlice<bf16>,
    v: CudaSlice<bf16>,
    keys: CudaSlice<bf16>,
    values: CudaSlice<bf16>,
    attention: CudaSlice<bf16>,
    gate_up: CudaSlice<bf16>,
    gated: CudaSlice<bf16>,
    rope: CudaSlice<bf16>,
    fp16_rope: bool,
}

impl Conditioner {
    pub(in crate::backend::gpu::models) fn layer_sizes(
        manifest: &TensorManifest,
        layers: usize,
    ) -> Result<(Vec<usize>, usize)> {
        let mut bytes = vec![0usize; layers];
        let mut largest = 0usize;
        for entry in manifest.entries.values() {
            if let Some(layer) = entry.layer
                && entry.load
                && entry.shape.len() == 2
            {
                let layer = layer as usize;
                ensure!(layer < layers, "manifest loads decoder layer {layer}");
                bytes[layer] += entry.bytes;
                largest = largest.max(entry.bytes);
            }
        }
        Ok((bytes, largest))
    }

    pub(in crate::backend::gpu::models) fn resident_fixed_bytes(
        device: &Device,
        spec: &crate::model_spec::ModelSpec,
        (layers, capacity): (usize, usize),
    ) -> Result<usize> {
        let (hidden, d, ffn) = (
            spec.hidden as usize,
            spec.head_dim as usize,
            spec.intermediate as usize,
        );
        let heads = spec.q_heads as usize;
        let kv = spec.kv_heads as usize;
        let widths = 2 * hidden + d + 2 * heads * d + 4 * kv * d + 3 * ffn;
        let norm = layers * 2 * (2 * hidden + 2 * d);
        let flash = Flash::workspace(&device.stream, capacity, heads, d, capacity)?;
        capacity
            .checked_mul(2 * widths)
            .and_then(|n| n.checked_add(norm))
            .and_then(|n| n.checked_add(flash))
            .context("conditioner fixed device extent overflow")
    }

    pub(crate) fn new(
        (d, budget): (&Device, &mut H3Budget),
        spec: &crate::model_spec::ModelSpec,
        (layers, capacity, media): (usize, usize, usize),
        base: Source<'_>,
        placement: Placement,
        requests: usize,
        supply: (usize, bool),
    ) -> Result<Self> {
        Self::with_plan(
            (d, budget),
            spec,
            (layers, capacity, media),
            base,
            (placement, None),
            (requests, 1, None),
            supply,
        )
    }

    /// `supply` is the calibrated worker count and upload slot eligibility for unplanned reads.
    pub(in crate::backend::gpu::models) fn with_plan(
        (d, budget): (&Device, &mut H3Budget),
        spec: &crate::model_spec::ModelSpec,
        (layers, capacity, media): (usize, usize, usize),
        mut base: Source<'_>,
        (placement, plan): (
            Placement,
            Option<(crate::generate::prefill::DensePlacement, usize, bool)>,
        ),
        (requests, width, shared): (
            usize,
            usize,
            Option<&mut crate::backend::gpu::weights::SharedSlots>,
        ),
        supply: (usize, bool),
    ) -> Result<Self> {
        ensure!(
            spec.architecture == crate::model_spec::Architecture::Qwen3Vl
                && layers <= spec.layers.len(),
            "conditioner needs Qwen3-VL with at least {layers} decoder layers"
        );
        let s = &d.stream;
        let (hidden, head_dim, ffn) = (
            spec.hidden as usize,
            spec.head_dim as usize,
            spec.intermediate as usize,
        );
        let (q_heads, kv_heads) = (spec.q_heads as usize, spec.kv_heads as usize);
        let name = |layer: usize| format!("model.language_model.layers.{layer}");
        let (bytes, largest) = Self::layer_sizes(base.manifest, layers)?;
        let rows = |width: usize| s.alloc_zeros::<bf16>(capacity * width);
        let residuals = capacity
            .checked_mul(hidden)
            .and_then(|n| n.checked_mul(width))
            .context("conditioner residual extent overflow")?;
        let x = s.alloc_zeros::<bf16>(residuals)?;
        let (normed, rope) = (rows(hidden)?, rows(head_dim)?);
        let (q, attention) = (rows(q_heads * head_dim)?, rows(q_heads * head_dim)?);
        let (k, v) = (rows(kv_heads * head_dim)?, rows(kv_heads * head_dim)?);
        let (keys, values) = (rows(kv_heads * head_dim)?, rows(kv_heads * head_dim)?);
        let (gate_up, gated) = (rows(2 * ffn)?, rows(ffn)?);
        let flash = Flash::new(s.clone(), capacity, q_heads, kv_heads, head_dim)?;
        let owned = layers * 2 * (2 * hidden + 2 * head_dim);
        let visits = crate::generate::prefill::placement_visits(1, requests)?;
        let one_shot = plan.is_none() && requests == 1;
        let mut tier = if let Some((plan, workers, deferred_host)) = plan {
            bind_layers(
                StageLayers {
                    component: "conditioner",
                    source_layers: &bytes,
                    roles: &TEXT_ROLES,
                    visits: Some(visits),
                    workers,
                    upload_slot: false,
                    in_place: true,
                    deferred_host,
                },
                (d, budget),
                &mut base,
                plan,
                shared,
                name,
            )?
        } else {
            let activations = (x.len()
                + normed.len()
                + rope.len()
                + q.len()
                + attention.len()
                + k.len()
                + v.len()
                + keys.len()
                + values.len()
                + gate_up.len()
                + gated.len())
                * 2
                + flash.allocated_bytes();
            budget.charge_device("conditioner_activations", activations)?;
            place_layers(
                "conditioner",
                (d, budget),
                &mut base,
                (&bytes, &bytes, largest, owned, media),
                (placement, visits, supply, true),
                name,
                &TEXT_ROLES,
            )?
        };
        let in_place: Vec<usize> = tier
            .as_ref()
            .map_or_else(Vec::new, |tier| tier.dense.in_place_layers());
        let mut preloaded = if one_shot {
            let resident =
                resident_block_names(layers, tier.as_ref().map(|tier| &tier.dense.plan), name);
            let storage = preload_resident_dense_storage(
                (d, budget),
                &base,
                &resident,
                &TEXT_ROLES,
                "conditioner-resident",
            )?;
            if let Some(tier) = &mut tier {
                tier.dense.pump_disk();
            }
            storage
        } else {
            BTreeMap::new()
        };
        let mut text_layers = Vec::with_capacity(layers);
        for (layer, &layer_bytes) in bytes.iter().enumerate() {
            let (slot, in_place_layer) = match tier.as_ref().map(|tier| &tier.dense) {
                _ if in_place.contains(&layer) => (None, true),
                Some(streaming) if streaming.plan.slots[layer].is_some() => {
                    (Some(streaming.pointer(layer, 0, layer_bytes)?), false)
                }
                _ => (None, false),
            };
            text_layers.push(TextLayer::new(
                s,
                &name(layer),
                (hidden, head_dim),
                (slot, in_place_layer),
                preloaded.remove(&layer),
                &mut base,
            )?);
        }
        Ok(Self {
            hidden,
            q_heads,
            kv_heads,
            head_dim,
            ffn,
            eps: spec.rms_eps,
            capacity,
            layers: text_layers,
            #[cfg(test)]
            forwards: 0,
            #[cfg(test)]
            computations: 0,
            #[cfg(test)]
            vision_calls: 0,
            #[cfg(test)]
            swap_deepstack: false,
            tier,
            kernels: BlockKernels::new(d)?,
            flash,
            x,
            normed,
            q,
            k,
            v,
            keys,
            values,
            attention,
            gate_up,
            gated,
            rope,
            fp16_rope: d.info.arch.fp16_stored_half(),
        })
    }

    /// Binds the fixed GEMM plans of every decoder-layer shape at `rows`.
    pub(crate) fn prepare(&self, blas: &Blas, rows: usize) -> Result<()> {
        let (h, q, kv, f) = (
            self.hidden,
            self.q_heads * self.head_dim,
            self.kv_heads * self.head_dim,
            self.ffn,
        );
        for (output, input) in [(q, h), (kv, h), (h, q), (2 * f, h), (h, f)] {
            blas.prepare_fixed(
                u32::try_from(rows)?,
                u32::try_from(output)?,
                u32::try_from(input)?,
            )?;
        }
        Ok(())
    }

    /// Runs every decoder layer on `input` and returns the residual after layer `tap - 1` for each `tap`, in order.
    pub(crate) fn forward(
        &mut self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        input: &ConditionerInput<'_>,
        taps: &[usize],
    ) -> Result<Vec<Vec<bf16>>> {
        let rows = self.upload_embeds(s, 0, input.embeds)?;
        self.forward_loaded(
            (s, blas),
            &[(1, rows)],
            &[input.deepstack],
            input.runs,
            input.rope,
            taps,
        )
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn upload_embeds(
        &mut self,
        s: &Arc<CudaStream>,
        slot: usize,
        embeds: &[bf16],
    ) -> Result<usize> {
        ensure!(
            !embeds.is_empty() && embeds.len().is_multiple_of(self.hidden),
            "embedding extent"
        );
        let rows = embeds.len() / self.hidden;
        let stride = self.capacity * self.hidden;
        ensure!(
            rows <= self.capacity && slot < self.x.len() / stride,
            "conditioner slot {slot} or {rows} rows exceed capacity"
        );
        let start = slot * stride;
        s.memcpy_htod(embeds, &mut self.x.slice_mut(start..start + embeds.len()))?;
        Ok(rows)
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn forward_loaded(
        &mut self,
        (s, blas): (&Arc<CudaStream>, &Blas),
        requests: &[(usize, usize)],
        deepstack: &[impl AsRef<[CudaSlice<bf16>]>],
        runs: &[(usize, usize)],
        rope: &[bf16],
        taps: &[usize],
    ) -> Result<Vec<Vec<bf16>>> {
        #[cfg(test)]
        {
            self.forwards += 1;
        }
        if let Some(tier) = self.tier.as_mut() {
            tier.ready()?;
        }
        let (h, d) = (self.hidden, self.head_dim);
        let (qw, kvw) = (self.q_heads * d, self.kv_heads * d);
        let stride = self.capacity * h;
        let rows = requests
            .iter()
            .map(|&(_, n)| n)
            .max()
            .context("empty conditioner group")?;
        ensure!(
            requests.iter().all(|&(_, n)| n > 0 && n <= self.capacity)
                && requests.len() <= self.x.len() / stride
                && (requests.len() == 1 || taps.len() == 1)
                && ((deepstack.is_empty() && runs.is_empty()) || deepstack.len() == requests.len()),
            "conditioner group extent"
        );
        ensure!(rope.len() == rows * d, "mRoPE table extent");
        let image_rows: usize = runs.iter().map(|&(_, n)| n).sum();
        ensure!(
            runs.iter().all(|&(first, n)| first + n <= rows)
                && deepstack.iter().all(|stack| {
                    let stack = stack.as_ref();
                    stack.len() <= self.layers.len()
                        && stack.iter().all(|f| f.len() == image_rows * h)
                }),
            "image runs or deepstack features differ from the prompt"
        );
        ensure!(
            taps.iter()
                .all(|&tap| (1..=self.layers.len()).contains(&tap)),
            "taps outside 1..={}",
            self.layers.len()
        );
        let mut converted_rope = Vec::new();
        let rope = if self.fp16_rope {
            converted_rope.extend_from_slice(rope);
            crate::format::tensors::bf16_table_to_runtime_half(
                "conditioner_rope",
                &mut converted_rope,
            )?;
            converted_rope.as_slice()
        } else {
            rope
        };
        s.memcpy_htod(rope, &mut self.rope.slice_mut(..rows * d))?;
        let kernels = &self.kernels;
        let norm = |input: u64,
                    weight: &CudaSlice<bf16>,
                    output: &CudaSlice<bf16>,
                    (rows, dim, threads): (usize, usize, u32)|
         -> Result<()> {
            kernels.rms_norm(
                s,
                NormRows {
                    input,
                    weight: pointer(weight, s),
                    output: pointer(output, s),
                    rows,
                    dim,
                    threads,
                    eps: self.eps,
                },
            )
        };
        let residual = |residual: u64, update: u64, count: usize| -> Result<()> {
            kernels.prepare_fp16_store(s, &kernels.norm_module, "norm")?;
            unsafe {
                s.launch_builder(&kernels.residual)
                    .arg(&residual)
                    .arg(&update)
                    .arg(&i32::try_from(count)?)
                    .launch(flat(count / 8))?;
            }
            kernels.finish_fp16_store(s, &kernels.norm_module, "residual")
        };
        let mut tapped = Vec::with_capacity(taps.len());
        let fp16_batch = Fp16StoreBatch::begin(kernels.fp16_store, s, "text_encoder")?;
        fp16_batch.arm(
            s,
            &[(&kernels.norm_module, "norm"), (&kernels.act_module, "act")],
        )?;
        let base = pointer(&self.x, s);
        let normed = pointer(&self.normed, s);
        let mut compute = |layer: &TextLayer,
                           index: usize,
                           slot: usize,
                           rows: usize|
         -> Result<()> {
            let x = base + (2 * slot * stride) as u64;
            let rows_i = i32::try_from(rows)?;
            let linear = |weight: Tensor<bf16, 2>,
                          x: &CudaSlice<bf16>,
                          k: usize,
                          y: &CudaSlice<bf16>,
                          n: usize|
             -> Result<()> {
                blas.linear_typed(
                    crate::plan::op_contract::ExecutionPhase::Prefill,
                    crate::backend::gpu::ops::linear::LinearWeightRef::Bf16(weight),
                    rows_view(x, s, 0, rows, k, k)?,
                    &mut TensorMut(rows_view(y, s, 0, rows, n, n)?),
                )
            };

            let (q, k, v, o, gate_up, down) = (
                layer.matrices.matrix(Matrix::Q)?,
                layer.matrices.matrix(Matrix::K)?,
                layer.matrices.matrix(Matrix::V)?,
                layer.matrices.matrix(Matrix::O)?,
                layer.matrices.matrix(Matrix::GateUp)?,
                layer.matrices.matrix(Matrix::Down)?,
            );
            norm(
                x,
                &layer.input_norm,
                &self.normed,
                (rows, h, HIDDEN_NORM_THREADS),
            )?;
            linear(q, &self.normed, h, &self.attention, qw)?;
            linear(k, &self.normed, h, &self.keys, kvw)?;
            linear(v, &self.normed, h, &self.v, kvw)?;
            kernels.conditioner_qk(
                s,
                [
                    pointer(&self.attention, s),
                    pointer(&self.keys, s),
                    pointer(&self.v, s),
                ],
                [
                    pointer(&layer.q_norm, s),
                    pointer(&layer.k_norm, s),
                    pointer(&self.rope, s),
                ],
                [
                    pointer(&self.q, s),
                    pointer(&self.k, s),
                    pointer(&self.values, s),
                ],
                [rows, self.q_heads, self.kv_heads, d],
                self.eps,
            )?;
            self.flash.run(
                &self.q,
                qw,
                &self.k,
                &self.values,
                &mut self.attention,
                Shape {
                    rows,
                    start: 0,
                    q_heads: self.q_heads,
                    kv_heads: self.kv_heads,
                    capacity: rows,
                    head_dim: d,
                    causal: true,
                    window_left: None,
                },
            )?;
            linear(o, &self.attention, qw, &self.normed, h)?;
            residual(x, normed, rows * h)?;
            norm(
                x,
                &layer.post_norm,
                &self.normed,
                (rows, h, HIDDEN_NORM_THREADS),
            )?;
            linear(gate_up, &self.normed, h, &self.gate_up, 2 * self.ffn)?;
            let (gate_up, gated) = (pointer(&self.gate_up, s), pointer(&self.gated, s));
            let cfg = ops::silu_mul_grid(rows, self.ffn, gate_up, gated)?;
            kernels.prepare_fp16_store(s, &kernels.act_module, "act")?;
            unsafe {
                s.launch_builder(&kernels.swiglu)
                    .arg(&gate_up)
                    .arg(&gated)
                    .arg(&rows_i)
                    .arg(&i32::try_from(self.ffn)?)
                    .arg(&0i32)
                    .launch(cfg)?;
            }
            kernels.finish_fp16_store(s, &kernels.act_module, "ffn")?;
            linear(down, &self.gated, self.ffn, &self.normed, h)?;
            #[cfg(test)]
            if index == 43 && rows > 20 && h > 731 {
                let coordinate = s.clone_dtoh(&self.normed.slice(20 * h + 731..20 * h + 732))?[0];
                println!(
                    "H3_CONDITIONER_MLP layer=43 row=20 column=731 value={coordinate} finite={} utc={}",
                    coordinate.is_finite(),
                    pipeline::composition_stamp()?
                );
            }
            residual(x, normed, rows * h)?;
            if let Some(features) = deepstack
                .get(slot)
                .and_then(|stack| stack.as_ref().get(index))
            {
                let mut feature = 0usize;
                for &(first, n) in runs {
                    residual(
                        x + (2 * first * h) as u64,
                        pointer(features, s) + (2 * feature * h) as u64,
                        n * h,
                    )?;
                    feature += n;
                }
            }
            Ok(())
        };
        for index in 0..self.layers.len() {
            // An in-place layer's weight views follow its supply slot, which differs every visit.
            let in_place = self.layers[index].matrices.is_in_place();
            if let Some(tier) = self.tier.as_mut() {
                if in_place {
                    let at = tier.ready()?.begin_in_place(index)?;
                    self.layers[index].matrices.bind(at)?;
                } else {
                    tier.ready()?.begin(index, s)?;
                }
            }
            for (slot, &(request, rows)) in requests.iter().enumerate() {
                compute(&self.layers[index], index, slot, rows).with_context(|| {
                    format!("conditioner layer {index}, group request {request}")
                })?;
                #[cfg(test)]
                if index + 1 == self.layers.len() {
                    self.computations += 1;
                }
            }
            if let Some(tier) = self.tier.as_mut() {
                if in_place {
                    tier.ready()?.end_in_place(index, s)?;
                    self.layers[index].matrices.unbind();
                } else {
                    tier.ready()?.end(index, s)?;
                }
            }
            if taps.contains(&(index + 1)) {
                for (slot, &(request, rows)) in requests.iter().enumerate() {
                    let start = slot * stride;
                    let tap = s
                        .clone_dtoh(&self.x.slice(start..start + rows * h))
                        .with_context(|| {
                            format!("read conditioner tap for group request {request}")
                        })?;
                    tapped.push((index + 1, tap));
                }
            }
        }
        fp16_batch.finish(s)?;
        if taps.len() == 1 {
            return Ok(tapped.into_iter().map(|(_, v)| v).collect());
        }
        Ok(taps
            .iter()
            .map(|tap| {
                tapped
                    .iter()
                    .find(|(t, _)| t == tap)
                    .map(|(_, v)| v.clone())
                    .unwrap_or_default()
            })
            .collect())
    }
}

/// `[ids.len(), hidden]` BF16 rows of the published embedding table `embed`, read row by row.
pub(crate) fn embedding_rows(
    base: &mut Source<'_>,
    embed: &str,
    hidden: usize,
    ids: &[u32],
    fp16: bool,
) -> Result<Vec<bf16>> {
    let entry = base
        .manifest
        .entries
        .get(embed)
        .with_context(|| format!("manifest lacks {embed}"))?;
    ensure!(
        entry.dtype == Dtype::BF16 && entry.shape.len() == 2 && entry.shape[1] == hidden,
        "{embed}: {:?} {:?}",
        entry.dtype,
        entry.shape
    );
    let row = 2 * hidden;
    let mut out = Vec::with_capacity(ids.len() * hidden);
    let mut flushed = 0u64;
    for &id in ids {
        ensure!((id as usize) < entry.shape[0], "token {id} outside {embed}");
        let bytes = base
            .reader
            .read_range(embed, entry, id as usize * row, row)?;
        ensure!(
            <bf16 as Element>::finite(bytes),
            "{embed}: nonfinite row {id}"
        );
        let mut row_bytes = bytes.to_vec();
        if fp16 {
            flushed += crate::format::tensors::bf16_weight_to_fp16(embed, &mut row_bytes, false)?;
        }
        out.extend(
            row_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| bf16::from_le_bytes(*b)),
        );
    }
    if flushed > 0 {
        eprintln!("{embed}: BF16 to FP16 flushed {flushed} values to +0");
    }
    Ok(out)
}

/// Fills `out` with `count` standard normals from one documented `(seed, stream)` Philox counter range.
/// `block` selects the launch geometry; the counter-based output is identical for every geometry.
pub(crate) fn draw_normals(
    s: &Arc<CudaStream>,
    normal: &CudaFunction,
    (seed, stream): (u64, u64),
    count: usize,
    block: u32,
) -> Result<CudaSlice<f32>> {
    // The kernel writes every one of the `count` outputs.
    let out = unsafe { s.alloc::<f32>(count) }?;
    let threads = count.div_ceil(4);
    unsafe {
        s.launch_builder(normal)
            .arg(&seed)
            .arg(&stream)
            .arg(&out)
            .arg(&(count as i64))
            .launch(ops::grid(threads.div_ceil(block as usize), block))?;
    }
    Ok(out)
}

/// Runs one MiniMax-H3 i2va request on GPU `device` with the transformer LoRA at `lora` (cuBLAS calibration under
/// `runtime`) and returns its u8 frames and stereo PCM. The four noise draws are generated natively on device from
/// `request.seed`; there is no recorded-draw path. `gguf` replaces the transformer safetensors with one
/// community GGUF file.
pub fn generate(
    model: &Path,
    lora: &Path,
    request: &crate::models::minimax_h3::H3Request,
    (device, runtime): (usize, &Path),
    gguf: Option<&Path>,
    low_precision_attention: bool,
) -> Result<crate::models::minimax_h3::H3Output> {
    Ok(pipeline::run(
        model,
        lora,
        request,
        (device, runtime),
        gguf,
        low_precision_attention,
    )?
    .output)
}

pub(crate) fn generate_hyperflow(
    model: &Path,
    transformer: &Path,
    request: &crate::models::minimax_h3::H3Request,
    device: (usize, &Path),
    low_precision_attention: bool,
) -> Result<crate::models::minimax_h3::H3Output> {
    Ok(pipeline::run_hyperflow(
        (model, transformer),
        request,
        device,
        low_precision_attention,
    )?
    .output)
}

pub(crate) struct ImageSampleTrace<'a> {
    pub(in crate::backend::gpu::models::minimax_h3) trace: Option<&'a mut Vec<Vec<f32>>>,
    pub(in crate::backend::gpu::models::minimax_h3) entering: Option<&'a [Vec<f32>]>,
}

/// Six published image evaluations. `rows` is `[image rows, 96]`, references first. The returned buffer is those
/// image rows after the six Euler updates. Reference rows stay at their input values. Placement is derived.
pub fn image_sample(
    model: &Path,
    layout: &ImageLayout,
    (device, runtime): (usize, &Path),
    rows: &[f32],
    text: &[bf16],
    low_precision_attention: bool,
) -> Result<Vec<f32>> {
    image_sample_trace(
        model,
        layout,
        (device, runtime),
        rows,
        text,
        ImageSampleTrace {
            trace: None,
            entering: None,
        },
        low_precision_attention,
    )
}

pub(in crate::backend::gpu::models) fn image_sample_with_device(
    (device, blas, budget): (&Device, &mut Blas, &mut H3Budget),
    model: &Path,
    layout: &ImageLayout,
    (rows, text): (&[f32], &[bf16]),
    (trace, entering): ImageCaptured<'_>,
    low_precision_attention: bool,
) -> Result<Vec<f32>> {
    let image = ImageSpec::read(model)?;
    let spec = image.to_h3_spec();
    let schedule = ImageSchedule::published()?;
    let width = image.row_width();
    ensure!(
        rows.len() == layout.image_indices.len() * width
            && text.len() == layout.text_indices.len() * spec.text_dim
            && !rows.is_empty()
            && rows.iter().all(|v| v.is_finite())
            && crate::format::tensors::bf16_finite(text),
        "image sample extents"
    );
    let dir = model.join("transformer_diffusers");
    let manifest = MappedCheckpoint::open_component(&dir, "diffusion_pytorch_model")?
        .minimax_h3_image_manifest(&image)?;
    let plan = image_row_plan(layout, &schedule)?;
    let adaln = AdalnPlan::from_tags(&layout.token_tags, &plan)?;
    let table =
        AdalnTable::build_with_budget(device, blas, &dir, &manifest, &spec, &adaln, Some(budget))?;
    budget.charge_device("adaln_table", table.device_bytes())?;
    let mut dit = ImageDit::new(
        (device, blas, budget),
        (&spec, &image),
        layout,
        (&dir, &manifest),
        (
            Placement::Derived,
            crate::generate::prefill::placement_visits(plan.len(), 1)?,
            low_precision_attention,
        ),
    )?;
    let mut kernels = BlockKernels::new(device)?;
    if low_precision_attention {
        bind_low_precision(
            device,
            &mut kernels,
            &mut dit.work,
            &mut dit.text_work,
            &spec,
        )?;
    }
    let s = &device.stream;
    let context = BlockContext {
        s,
        blas,
        kernels: &kernels,
        spec: &spec,
        lora_scale: 1.0,
    };
    dit.sample_host(
        &context,
        (&table, &adaln),
        &schedule,
        (rows, text),
        (trace, entering),
    )
}

/// Same evaluations as [`image_sample`]. `trace` receives the generated rows after each Euler update.
/// `entering`, when present, replaces the image rows before evaluation k.
pub(crate) fn image_sample_trace(
    model: &Path,
    layout: &ImageLayout,
    (device, runtime): (usize, &Path),
    rows: &[f32],
    text: &[bf16],
    ImageSampleTrace { trace, entering }: ImageSampleTrace<'_>,
    low_precision_attention: bool,
) -> Result<Vec<f32>> {
    let device = Device::new(device)?;
    let ops = ops::Ops::new(&device.ctx)?;
    device.finish_upload()?;
    let mut blas = open_blas(
        &device,
        &ops,
        runtime,
        Rc::new(Closure::new(true, "MiniMax-H3-Image".into())),
    )?;
    let mut budget = H3Budget::sample(&device)?;
    image_sample_with_device(
        (&device, &mut blas, &mut budget),
        model,
        layout,
        (rows, text),
        (trace, entering),
        low_precision_attention,
    )
}

/// One Qwen3-VL conditioner prompt: prompt tokens with their image grids and packed `pixel_values`.
pub(crate) struct ConditionerPrompt {
    pub tokens: Vec<u32>,
    pub modality: Vec<u8>,
    pub grids: Vec<crate::media::vision_input::ImageGrid>,
    pub pixels: Vec<f32>,
}

/// Image-token runs of a prompt as `(first row, rows)`.
pub(crate) fn image_runs(tokens: &[u32], image_token: u32) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (row, &id) in tokens.iter().enumerate() {
        if id != image_token {
            continue;
        }
        match runs.last_mut() {
            Some((first, n)) if *first + *n == row => *n += 1,
            _ => runs.push((row, 1)),
        }
    }
    runs
}

/// BF16 mRoPE table `[rows, head_dim]` of a conditioner cell from its validated position plan.
pub(crate) fn conditioner_rope(
    spec: &crate::model_spec::ModelSpec,
    cell: &ConditionerPrompt,
) -> Result<Vec<bf16>> {
    let vision = spec.vision.as_ref().context("vision missing")?;
    let section = vision.mrope_section.context("mRoPE section missing")?;
    let plan = crate::media::vision_input::MultimodalInput {
        input_ids: &cell.tokens,
        modality_ids: &cell.modality,
        pixel_values: &cell.pixels,
        grids: &cell.grids,
        audio: &[],
    }
    .validate(spec, cell.tokens.len())?;
    Ok(
        crate::models::minimax_h3::mrope_table(&plan, section, spec.rope_theta, spec.head_dim)?
            .into_iter()
            .map(bf16::from_f32)
            .collect(),
    )
}

/// Conditioner input of one cell: table rows for text tokens, `merged` for the image rows in order.
pub(crate) fn conditioner_embeds(
    cell: &ConditionerPrompt,
    image_token: u32,
    table: &BTreeMap<u32, Vec<bf16>>,
    merged: &[bf16],
    hidden: usize,
) -> Result<Vec<bf16>> {
    let mut embeds = Vec::with_capacity(cell.tokens.len() * hidden);
    let mut feature = 0usize;
    for &id in &cell.tokens {
        if id == image_token {
            embeds.extend_from_slice(
                merged
                    .get(feature * hidden..(feature + 1) * hidden)
                    .context("fewer image features than image tokens")?,
            );
            feature += 1;
        } else {
            embeds.extend_from_slice(table.get(&id).context("embedding row missing")?);
        }
    }
    ensure!(
        feature * hidden == merged.len(),
        "more image features than image tokens"
    );
    Ok(embeds)
}
