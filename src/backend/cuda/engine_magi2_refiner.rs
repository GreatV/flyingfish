//! MAGI-2-preview refiner transformer layer (inference/model/magi2_refiner.py `TransformerLayer` at
//! f68a0f9b, model definition): plain residual (no mHC), dense swiglu7 FFN, GQA attention with a
//! scalar per-head output gate, no sinks and no time input. Linear products are BF16 GEMMs whose
//! BF16 outputs feed F32 norms, RoPE, gate and swiglu7; the residual stream is F32 except layer 0's
//! attention add, which rounds to BF16 (R:2045-2053, 2250).
use super::*;

/// Gathered `[kv_heads, count, head_dim]` K and V, or `None` for the head-major planes.
type GatheredKv<'a> = Option<(&'a CudaSlice<bf16>, &'a CudaSlice<bf16>)>;

/// `magi2_refiner_arch_config` keys of the publisher's refiner config.
const REFINER_KEYS: [&str; 14] = [
    "num_layers",
    "hidden_size",
    "head_dim",
    "num_query_groups",
    "video_in_channels",
    "audio_in_channels",
    "text_in_channels",
    "checkpoint_qk_layernorm_rope",
    "params_dtype",
    "mm_layers",
    "local_attn_layers",
    "enable_attn_gating",
    "post_norm_layers",
    "activation_type",
];

/// Refiner geometry from `configs/magi2_refiner.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct RefinerSpec {
    pub layers: usize,
    pub hidden: usize,
    pub head_dim: usize,
    /// `hidden / head_dim`.
    pub heads: usize,
    /// `num_query_groups`.
    pub kv_heads: usize,
    /// `int(hidden * 8 / 3) // 4 * 4` (R:1979-1984).
    pub ffn: usize,
    pub mm_layers: Vec<usize>,
}

impl RefinerSpec {
    pub fn read(config: &Path) -> Result<Self> {
        let root: serde_json::Value = serde_json::from_slice(&std::fs::read(config)?)?;
        let arch = root
            .get("magi2_refiner_arch_config")
            .ok_or_else(|| anyhow::anyhow!("missing magi2_refiner_arch_config"))?;
        crate::model_spec::exact_keys(arch, &REFINER_KEYS, "MAGI-2 refiner arch config")?;
        let number = |key: &str| -> Result<usize> {
            arch.get(key)
                .and_then(serde_json::Value::as_u64)
                .map(|n| n as usize)
                .ok_or_else(|| anyhow::anyhow!("refiner {key} missing"))
        };
        for (key, expected) in [
            ("params_dtype", serde_json::Value::from("bfloat16")),
            ("activation_type", "swiglu7".into()),
            ("enable_attn_gating", true.into()),
            ("post_norm_layers", serde_json::Value::Array(Vec::new())),
        ] {
            ensure!(
                arch.get(key) == Some(&expected),
                "refiner {key} is not {expected}"
            );
        }
        let (hidden, head_dim) = (number("hidden_size")?, number("head_dim")?);
        ensure!(
            hidden.is_multiple_of(head_dim),
            "refiner hidden {hidden} over head_dim {head_dim}"
        );
        let mm_layers = crate::model_spec::u32_list(arch, "mm_layers")?
            .into_iter()
            .map(|n| n as usize)
            .collect();
        Ok(Self {
            layers: number("num_layers")?,
            hidden,
            head_dim,
            heads: hidden / head_dim,
            kv_heads: number("num_query_groups")?,
            ffn: hidden * 8 / 3 / 4 * 4,
            mm_layers,
        })
    }
}

struct RefinerWeights {
    attention_norm: CudaSlice<f32>,
    linear_qkv: CudaSlice<bf16>,
    linear_g: CudaSlice<bf16>,
    linear_proj: CudaSlice<bf16>,
    q_norm: CudaSlice<f32>,
    k_norm: CudaSlice<f32>,
    mlp_norm: CudaSlice<f32>,
    up_gate: CudaSlice<bf16>,
    down: CudaSlice<bf16>,
}

/// One refiner layer resident on one device.
pub struct RefinerLayer {
    rt: Rc<Runtime>,
    weights: RefinerWeights,
    index: usize,
    sets: usize,
    spec: RefinerSpec,
}

/// Activation buffers of one refiner layer step over `rows` tokens; `k`, `v` carry
/// `rows * head_dim` tail values like `Work`.
struct RefinerWork {
    normed: CudaSlice<bf16>,
    qkv: CudaSlice<bf16>,
    gate: CudaSlice<bf16>,
    q: CudaSlice<bf16>,
    k: CudaSlice<bf16>,
    v: CudaSlice<bf16>,
    attention: CudaSlice<bf16>,
    out: CudaSlice<bf16>,
    up: CudaSlice<bf16>,
    act: CudaSlice<bf16>,
    /// The block-window gather index and its K/V buffers, built at the first window step.
    window: Option<WindowGather>,
}

/// Row indices `[block keys..., text]` of every video block of a window plan, each block's
/// `(first index, count)`, and K/V buffers of the widest block's gathered rows.
struct WindowGather {
    index: CudaSlice<i32>,
    spans: Vec<(usize, usize)>,
    keys: CudaSlice<bf16>,
    values: CudaSlice<bf16>,
}

impl RefinerLayer {
    /// Loads layer `layer` of the refiner checkpoint directory `refiner` with the publisher's
    /// `configs/magi2_refiner.json` at `config` onto device `ordinal`.
    pub fn open(
        refiner: &Path,
        config: &Path,
        layer: usize,
        ordinal: usize,
        runtime: &Path,
    ) -> Result<Self> {
        let spec = RefinerSpec::read(config)?;
        let checkpoint = MappedCheckpoint::open(refiner)?;
        Self::load(Runtime::new(ordinal, runtime)?, &spec, &checkpoint, layer)
    }

    fn load(
        rt: Rc<Runtime>,
        spec: &RefinerSpec,
        checkpoint: &MappedCheckpoint,
        layer: usize,
    ) -> Result<Self> {
        ensure!(
            layer < spec.layers,
            "refiner layer {layer} outside {}",
            spec.layers
        );
        let sets = if spec.mm_layers.contains(&layer) {
            MODALITIES
        } else {
            1
        };
        let s = &rt.device.stream;
        let p = format!("block.layers.{layer}");
        let half = rt.half;
        let bytes = |name: &str, elements: usize, width: usize| -> Result<Vec<u8>> {
            let data = checkpoint.tensor(&format!("{p}.{name}"))?.data().to_vec();
            ensure!(
                data.len() == elements * width,
                "{p}.{name} holds {} bytes, expected {elements} values of {width} bytes",
                data.len()
            );
            Ok(data)
        };
        let f32_of = |name: &str, elements: usize| -> Result<CudaSlice<f32>> {
            Ok(s.clone_htod(&f32s(&bytes(name, elements, 4)?))?)
        };
        let bf16_of = |name: &str, elements: usize| -> Result<CudaSlice<bf16>> {
            let mut table = bf16s(&bytes(name, elements, 2)?);
            if half {
                crate::tensors::bf16_table_to_runtime_half(&format!("{p}.{name}"), &mut table)?;
            }
            Ok(s.clone_htod(&table)?)
        };
        let (h, d) = (spec.hidden, spec.head_dim);
        let (q, kv) = (spec.heads * d, spec.kv_heads * d);
        let weights = RefinerWeights {
            attention_norm: f32_of("attention.pre_norm.weight", sets * h)?,
            linear_qkv: bf16_of("attention.linear_qkv.weight", sets * (q + 2 * kv) * h)?,
            linear_g: bf16_of("attention.linear_g.weight", sets * spec.heads * h)?,
            linear_proj: bf16_of("attention.linear_proj.weight", sets * h * q)?,
            q_norm: f32_of("attention.q_norm.weight", sets * d)?,
            k_norm: f32_of("attention.k_norm.weight", sets * d)?,
            mlp_norm: f32_of("mlp.pre_norm.weight", sets * h)?,
            up_gate: bf16_of("mlp.up_gate_proj.weight", sets * 2 * spec.ffn * h)?,
            down: bf16_of("mlp.down_proj.weight", sets * h * spec.ffn)?,
        };
        Ok(Self {
            rt,
            weights,
            index: layer,
            sets,
            spec: spec.clone(),
        })
    }

    /// One layer step on the residual `hidden` (`[rows, hidden]` F32, BF16 values at layer 0) with
    /// `rope` `[rows, 96]` F32. `ranges` lists `(first row, rows, modality)` covering every row;
    /// attention is dense within each `(first row, rows)` sequence, or the block window of `window`.
    pub fn forward(
        &self,
        hidden: &[f32],
        rope: &[f32],
        (ranges, sequences): RowRuns<'_>,
        window: Option<&Window>,
    ) -> Result<Vec<f32>> {
        let h = self.spec.hidden;
        ensure!(
            !hidden.is_empty() && hidden.len().is_multiple_of(h),
            "refiner residual holds {} values",
            hidden.len()
        );
        let rows = hidden.len() / h;
        ensure!(
            rope.len() == rows * self.table_width(),
            "refiner RoPE table holds {} values for {rows} rows",
            rope.len()
        );
        let covered: usize = ranges.iter().map(|r| r.1).sum();
        ensure!(
            covered == rows && sequences.iter().map(|q| q.1).sum::<usize>() == rows,
            "refiner ranges cover {covered} of {rows} rows"
        );
        let s = self.rt.device.stream.clone();
        self.rt.prepare_faults(&s)?;
        let mut state = s.clone_htod(hidden)?;
        let table = s.clone_htod(rope)?;
        let mut work = self.work(&s, rows)?;
        ensure!(
            window.is_none() || sequences.len() == 1,
            "window attention runs on one sequence"
        );
        self.step(
            &s,
            &mut state,
            &table,
            (ranges, sequences),
            window,
            &mut work,
        )?;
        self.rt.finish_faults(&s, "MAGI-2 refiner layer")?;
        Ok(s.clone_dtoh(&state)?)
    }

    /// RoPE table width: `[sin | cos]` of 3 axes with `head_dim / 8` bands each.
    fn table_width(&self) -> usize {
        3 * (self.spec.head_dim / 8) * 2
    }

    fn work(&self, s: &Arc<CudaStream>, rows: usize) -> Result<RefinerWork> {
        let spec = &self.spec;
        let (h, d) = (spec.hidden, spec.head_dim);
        let (q, kv) = (spec.heads * d, spec.kv_heads * d);
        Ok(RefinerWork {
            normed: s.alloc_zeros(rows.min(MLP_ROWS) * h)?,
            qkv: s.alloc_zeros(rows.min(MLP_ROWS) * (q + 2 * kv))?,
            gate: s.alloc_zeros(rows * spec.heads)?,
            q: s.alloc_zeros(rows * q)?,
            k: s.alloc_zeros(rows * kv + rows * d)?,
            v: s.alloc_zeros(rows * kv + rows * d)?,
            attention: s.alloc_zeros(rows * q)?,
            out: s.alloc_zeros(rows * h)?,
            up: s.alloc_zeros(rows.min(MLP_ROWS) * 2 * spec.ffn)?,
            act: s.alloc_zeros(rows.min(MLP_ROWS) * spec.ffn)?,
            window: None,
        })
    }

    /// Attention half then MLP half on the device residual `state`.
    fn step(
        &self,
        s: &Arc<CudaStream>,
        state: &mut CudaSlice<f32>,
        table: &CudaSlice<f32>,
        (ranges, sequences): RowRuns<'_>,
        window: Option<&Window>,
        w: &mut RefinerWork,
    ) -> Result<()> {
        let spec = &self.spec;
        let (h, d) = (spec.hidden, spec.head_dim);
        let (q, kv) = (spec.heads * d, spec.kv_heads * d);
        let rows: usize = sequences.iter().map(|q| q.1).sum();
        let ranges: Vec<_> = ranges.iter().map(|&r| in_sets(r, self.sets)).collect();
        let mut c0 = 0;
        while c0 < rows {
            let c1 = (c0 + MLP_ROWS).min(rows);
            for &(start, len, set) in &ranges {
                let (a, b) = (start.max(c0), (start + len).min(c1));
                if a >= b {
                    continue;
                }
                let attention_norm = &self.weights.attention_norm;
                self.norm(
                    s,
                    state,
                    attention_norm,
                    (&mut w.normed, a - c0),
                    (a, b - a, set),
                )?;
                self.gemm(
                    s,
                    (&self.weights.linear_qkv, set),
                    (&w.normed, h, a - c0),
                    (&mut w.qkv, q + 2 * kv, a - c0),
                    b - a,
                )?;
                self.gemm(
                    s,
                    (&self.weights.linear_g, set),
                    (&w.normed, h, a - c0),
                    (&mut w.gate, spec.heads, a),
                    b - a,
                )?;
                self.rotary(s, table, w, (a, b - a, set), (rows, c0))?;
            }
            c0 = c1;
        }
        let mut flash = Flash::new(s.clone(), rows, spec.heads, spec.kv_heads, d)?;
        match window {
            Some(window) => self.window_attention(s, &mut flash, w, window, rows)?,
            None => {
                for &(start, len) in sequences {
                    self.attend(&mut flash, w, (start, len), (None, start, len), rows)?;
                }
            }
        }
        unsafe {
            s.launch_builder(&self.rt.kernels.gate)
                .arg(&ptr_mut(&mut w.attention, s))
                .arg(&ptr(&w.gate, s))
                .arg(&(rows as i64))
                .arg(&i32::try_from(spec.heads)?)
                .arg(&i32::try_from(d)?)
                .launch(grid(rows * q)?)?;
        }
        for &range in &ranges {
            self.linear(
                s,
                &self.weights.linear_proj,
                (&w.attention, q),
                (&mut w.out, h),
                range,
            )?;
        }
        self.residual(s, state, &w.out, rows * h, self.index == 0)?;
        for &(start, len, set) in &ranges {
            let mut at = start;
            while at < start + len {
                let n = MLP_ROWS.min(start + len - at);
                self.norm(
                    s,
                    state,
                    &self.weights.mlp_norm,
                    (&mut w.normed, 0),
                    (at, n, set),
                )?;
                self.gemm(
                    s,
                    (&self.weights.up_gate, set),
                    (&w.normed, h, 0),
                    (&mut w.up, 2 * spec.ffn, 0),
                    n,
                )?;
                unsafe {
                    s.launch_builder(&self.rt.kernels.swiglu)
                        .arg(&ptr(&w.up, s))
                        .arg(&ptr_mut(&mut w.act, s))
                        .arg(&(n as i64))
                        .arg(&i32::try_from(spec.ffn)?)
                        .arg(&SWIGLU_ALPHA)
                        .arg(&SWIGLU_LIMIT)
                        .arg(&SWIGLU_OFFSET)
                        .launch(grid(n * spec.ffn)?)?;
                }
                self.gemm(
                    s,
                    (&self.weights.down, set),
                    (&w.act, spec.ffn, 0),
                    (&mut w.out, h, at),
                    n,
                )?;
                at += n;
            }
        }
        self.residual(s, state, &w.out, rows * h, false)
    }

    /// `y[rows] = bf16(norm(state[rows]) * (weight[set] + 1))` from the F32 residual.
    fn norm(
        &self,
        s: &Arc<CudaStream>,
        state: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        (y, y_row): (&mut CudaSlice<bf16>, usize),
        (start, len, set): (usize, usize, usize),
    ) -> Result<()> {
        let h = self.spec.hidden;
        unsafe {
            s.launch_builder(&self.rt.kernels.norm_f32x)
                .arg(&(ptr(state, s) + (start * h * 4) as u64))
                .arg(&(h as i64))
                .arg(&(ptr(weight, s) + (set * h * 4) as u64))
                .arg(&(ptr_mut(y, s) + (y_row * h * 2) as u64))
                .arg(&(h as i64))
                .arg(&i32::try_from(h)?)
                .arg(&NORM_EPS)
                .arg(&0i32)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(len)?, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// `y[rows] = x[rows] @ weight[set]^T`, weight set `set` of `[sets * output, input]`.
    fn linear(
        &self,
        s: &Arc<CudaStream>,
        weight: &CudaSlice<bf16>,
        (x, input): (&CudaSlice<bf16>, usize),
        (y, output): (&mut CudaSlice<bf16>, usize),
        (start, len, set): (usize, usize, usize),
    ) -> Result<()> {
        self.gemm(s, (weight, set), (x, input, start), (y, output, start), len)
    }

    /// `y[y_row..] = x[x_row..] @ weight[set]^T` over `len` rows.
    fn gemm(
        &self,
        s: &Arc<CudaStream>,
        (weight, set): (&CudaSlice<bf16>, usize),
        (x, input, x_row): (&CudaSlice<bf16>, usize, usize),
        (y, output, y_row): (&mut CudaSlice<bf16>, usize, usize),
        len: usize,
    ) -> Result<()> {
        let (rows, out32, in32) = (
            u32::try_from(len)?,
            u32::try_from(output)?,
            u32::try_from(input)?,
        );
        let w = view(
            weight,
            s,
            set * output * input,
            [out32, in32],
            [u64::from(in32), 1],
        )?;
        let x = view(x, s, x_row * input, [rows, in32], [u64::from(in32), 1])?;
        let y = view(y, s, y_row * output, [rows, out32], [u64::from(out32), 1])?;
        if self.rt.half {
            self.rt
                .blas
                .linear_f16(as_f16(w)?, as_f16(x)?, &mut TensorMut(as_f16(y)?), false)
        } else {
            self.rt.blas.linear_bf16(w, x, &mut TensorMut(y))
        }
    }

    /// Per-head q/k norm with weight set `set`, RoPE, q token-major, k and v head-major.
    fn rotary(
        &self,
        s: &Arc<CudaStream>,
        table: &CudaSlice<f32>,
        w: &mut RefinerWork,
        (start, len, set): (usize, usize, usize),
        (capacity, qkv_row0): (usize, usize),
    ) -> Result<()> {
        let spec = &self.spec;
        let d = spec.head_dim;
        let (q, kv) = (spec.heads * d, spec.kv_heads * d);
        let stride = (q + 2 * kv) as i64;
        let qkv_row0 = i32::try_from(qkv_row0)?;
        let qkv = ptr(&w.qkv, s);
        let table = ptr(table, s);
        let (row0, rows) = (i32::try_from(start)?, i32::try_from(len)?);
        let (d32, rotary) = (i32::try_from(d)?, i32::try_from(self.table_width())?);
        let q_norm = ptr(&self.weights.q_norm, s) + (set * d * 4) as u64;
        let k_norm = ptr(&self.weights.k_norm, s) + (set * d * 4) as u64;
        let config = |heads: usize| -> Result<LaunchConfig> {
            Ok(LaunchConfig {
                grid_dim: (u32::try_from((len * heads).div_ceil(8))?, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        };
        let (q_out, k_out, v_out) = (
            ptr_mut(&mut w.q, s),
            ptr_mut(&mut w.k, s),
            ptr_mut(&mut w.v, s),
        );
        unsafe {
            s.launch_builder(&self.rt.kernels.rotary_q)
                .arg(&qkv)
                .arg(&stride)
                .arg(&q_norm)
                .arg(&table)
                .arg(&rotary)
                .arg(&row0)
                .arg(&qkv_row0)
                .arg(&rows)
                .arg(&i32::try_from(spec.heads)?)
                .arg(&d32)
                .arg(&NORM_EPS)
                .arg(&q_out)
                .launch(config(spec.heads)?)?;
            s.launch_builder(&self.rt.kernels.rotary_kv)
                .arg(&(qkv + (q * 2) as u64))
                .arg(&stride)
                .arg(&k_norm)
                .arg(&table)
                .arg(&rotary)
                .arg(&row0)
                .arg(&qkv_row0)
                .arg(&rows)
                .arg(&i32::try_from(spec.kv_heads)?)
                .arg(&d32)
                .arg(&NORM_EPS)
                .arg(&k_out)
                .arg(&i32::try_from(capacity)?)
                .arg(&(qkv + ((q + kv) * 2) as u64))
                .arg(&stride)
                .arg(&v_out)
                .launch(config(spec.kv_heads)?)?;
        }
        Ok(())
    }

    /// `state += y` in F32; `round` stores the 16-bit rounding of the sum (layer 0's attention add).
    fn residual(
        &self,
        s: &Arc<CudaStream>,
        state: &mut CudaSlice<f32>,
        y: &CudaSlice<bf16>,
        count: usize,
        round: bool,
    ) -> Result<()> {
        unsafe {
            s.launch_builder(&self.rt.kernels.residual)
                .arg(&ptr_mut(state, s))
                .arg(&ptr(y, s))
                .arg(&(count as i64))
                .arg(&i32::from(round))
                .launch(grid(count)?)?;
        }
        Ok(())
    }
}

/// The refiner's video block window (refiner_data_proxy.py `BlockGridLocalAttn`, `_build_block_order`):
/// video tokens of a `[t, h, w]` latent grouped into blocks of `block` (edge blocks partial), blocks
/// in raster order and tokens raster within a block; a block's queries attend the blocks within
/// `radius` per axis (clipped at the grid edges) and every text token.
#[derive(Clone, Debug, PartialEq)]
pub struct WindowPlan {
    /// Block-major position -> raster video index.
    pub order: Vec<usize>,
    /// `(first row, rows)` of each block in block-major order.
    pub blocks: Vec<(usize, usize)>,
    /// Per block, contiguous block-major video row ranges `(first row, rows)` of its keys.
    pub keys: Vec<Vec<(usize, usize)>>,
}

impl WindowPlan {
    pub fn new(latent: [usize; 3], block: [usize; 3], radius: [usize; 3]) -> Result<Self> {
        ensure!(
            latent.iter().all(|&n| n > 0) && block.iter().all(|&n| n > 0),
            "window latent {latent:?} blocks {block:?}"
        );
        let grid: Vec<usize> = (0..3).map(|a| latent[a].div_ceil(block[a])).collect();
        let span = |a: usize, b: usize| (b * block[a], ((b + 1) * block[a]).min(latent[a]));
        let (mut order, mut blocks) = (Vec::new(), Vec::new());
        for bt in 0..grid[0] {
            for bh in 0..grid[1] {
                for bw in 0..grid[2] {
                    let start = order.len();
                    let (t0, t1) = span(0, bt);
                    let (h0, h1) = span(1, bh);
                    let (w0, w1) = span(2, bw);
                    for t in t0..t1 {
                        for h in h0..h1 {
                            for w in w0..w1 {
                                order.push((t * latent[1] + h) * latent[2] + w);
                            }
                        }
                    }
                    blocks.push((start, order.len() - start));
                }
            }
        }
        let id = |bt: usize, bh: usize, bw: usize| (bt * grid[1] + bh) * grid[2] + bw;
        let around = |b: usize, a: usize| {
            (
                b.saturating_sub(radius[a]),
                (b + radius[a]).min(grid[a] - 1),
            )
        };
        let mut keys = Vec::with_capacity(blocks.len());
        for bt in 0..grid[0] {
            for bh in 0..grid[1] {
                for bw in 0..grid[2] {
                    let (t0, t1) = around(bt, 0);
                    let (h0, h1) = around(bh, 1);
                    let (w0, w1) = around(bw, 2);
                    let mut ranges = Vec::new();
                    for nt in t0..=t1 {
                        for nh in h0..=h1 {
                            let (first, last) = (blocks[id(nt, nh, w0)], blocks[id(nt, nh, w1)]);
                            ranges.push((first.0, last.0 + last.1 - first.0));
                        }
                    }
                    keys.push(ranges);
                }
            }
        }
        Ok(Self {
            order,
            blocks,
            keys,
        })
    }
}

/// A sequence's block-window attention: the plan, the sequence's first video row (block-major
/// order) and its text rows `(first row, rows)`.
pub struct Window<'a> {
    pub plan: &'a WindowPlan,
    pub video: usize,
    pub text: (usize, usize),
}

impl RefinerLayer {
    /// Attention of query rows `(first, rows)` over key rows `(first, count)` of the layer's
    /// head-major K/V, or over gathered `[kv_heads, count, head_dim]` K/V, into `w.attention`.
    fn attend(
        &self,
        flash: &mut Flash,
        w: &mut RefinerWork,
        (q_start, q_len): (usize, usize),
        (gathered, k_start, count): (GatheredKv<'_>, usize, usize),
        capacity: usize,
    ) -> Result<()> {
        let spec = &self.spec;
        let (d, q) = (spec.head_dim, spec.heads * spec.head_dim);
        let shape = |capacity: usize| Shape {
            rows: q_len,
            start: 0,
            q_heads: spec.heads,
            kv_heads: spec.kv_heads,
            capacity,
            head_dim: d,
            causal: false,
            window_left: None,
        };
        let (k, v, capacity, offset) = match gathered {
            Some((k, v)) => (k, v, count, 0),
            None => (&w.k, &w.v, capacity, k_start * d),
        };
        flash.run_masked_with_offsets(
            Query {
                q: &w.q,
                q_row_stride: q,
                k,
                v,
                out: &mut w.attention,
                shape: shape(capacity),
                keys: count,
                prefix: None,
                image_blocks: None,
            },
            [q_start * q, offset, offset, q_start * q],
        )
    }

    /// Each video block attends the gathered rows of its window plus the text; text rows attend
    /// every row of the sequence.
    fn window_attention(
        &self,
        s: &Arc<CudaStream>,
        flash: &mut Flash,
        w: &mut RefinerWork,
        window: &Window,
        rows: usize,
    ) -> Result<()> {
        let spec = &self.spec;
        let d = spec.head_dim;
        let gather = match w.window.take() {
            Some(gather) => gather,
            None => {
                let (mut index, mut spans) = (Vec::new(), Vec::new());
                for keys in &window.plan.keys {
                    let start = index.len();
                    for &(first, len) in keys {
                        index.extend(
                            (window.video + first..window.video + first + len).map(|r| r as i32),
                        );
                    }
                    index.extend((window.text.0..window.text.0 + window.text.1).map(|r| r as i32));
                    spans.push((start, index.len() - start));
                }
                let widest = spans.iter().map(|s| s.1).max().unwrap_or(0);
                ensure!(widest > 0, "window plan without blocks");
                WindowGather {
                    index: s.clone_htod(&index)?,
                    spans,
                    keys: s.alloc_zeros::<bf16>(spec.kv_heads * widest * d)?,
                    values: s.alloc_zeros::<bf16>(spec.kv_heads * widest * d)?,
                }
            }
        };
        let (index, ks, vs) = (&gather.index, &gather.keys, &gather.values);
        for (&(first, len), &(at, count)) in window.plan.blocks.iter().zip(&gather.spans) {
            for (src, dst) in [(&w.k, ks), (&w.v, vs)] {
                unsafe {
                    s.launch_builder(&self.rt.kernels.gather)
                        .arg(&ptr(src, s))
                        .arg(&(ptr(index, s) + (at * 4) as u64))
                        .arg(&ptr(dst, s))
                        .arg(&u32::try_from(spec.kv_heads)?)
                        .arg(&u32::try_from(rows)?)
                        .arg(&u32::try_from(d)?)
                        .arg(&u32::try_from(count)?)
                        .launch(grid(spec.kv_heads * count * d)?)?;
                }
            }
            self.attend(
                flash,
                w,
                (window.video + first, len),
                (Some((ks, vs)), 0, count),
                rows,
            )?;
        }
        w.window = Some(gather);
        if window.text.1 > 0 {
            self.attend(flash, w, window.text, (None, 0, rows), rows)?;
        }
        Ok(())
    }
}

/// The refiner `Transformer` (magi2_refiner.py:2190-2260): F32 video and text embedders with bias,
/// the BF16 rounding at block entry, every layer loaded in turn from the checkpoint with the video
/// block window, and the F32 video norm and linear. One sequence `[video (block-major) | text]`.
pub struct Refiner {
    rt: Rc<Runtime>,
    spec: RefinerSpec,
    checkpoint: MappedCheckpoint,
    /// `(weight [hidden, in], bias [hidden])` of the video and text embedders.
    embed: Vec<(CudaSlice<f32>, CudaSlice<f32>)>,
    /// `final_norm_video` and `final_linear_video` `[video_in, hidden]`.
    head: (CudaSlice<f32>, CudaSlice<f32>),
    bands: Vec<f32>,
    ins: [usize; 2],
}

impl Refiner {
    /// Opens the refiner checkpoint directory `refiner` with the publisher's refiner config.
    pub fn open(refiner: &Path, config: &Path, ordinal: usize, runtime: &Path) -> Result<Self> {
        let spec = RefinerSpec::read(config)?;
        let checkpoint = MappedCheckpoint::open(refiner)?;
        let rt = Runtime::new(ordinal, runtime)?;
        let s = &rt.device.stream;
        let values = |name: &str| -> Result<Vec<f32>> { Ok(f32s(checkpoint.tensor(name)?.data())) };
        let upload = |name: &str| -> Result<CudaSlice<f32>> { Ok(s.clone_htod(&values(name)?)?) };
        let embed = vec![
            (
                upload("pre_adapter.video_embedder.weight")?,
                upload("pre_adapter.video_embedder.bias")?,
            ),
            (
                upload("pre_adapter.text_embedder.weight")?,
                upload("pre_adapter.text_embedder.bias")?,
            ),
        ];
        let head = (
            upload("post_adapter.final_norm_video.weight")?,
            upload("post_adapter.final_linear_video.weight")?,
        );
        let bands = values("pre_adapter.rope.bands")?;
        let ins = [
            embed[0].0.len() / spec.hidden,
            embed[1].0.len() / spec.hidden,
        ];
        ensure!(
            bands.len() * 6 == 3 * (spec.head_dim / 8) * 2 && head.1.len() == ins[0] * spec.hidden,
            "refiner adapters: {} bands, video head {}",
            bands.len(),
            head.1.len()
        );
        Ok(Self {
            rt,
            spec,
            checkpoint,
            embed,
            head,
            bands,
            ins,
        })
    }

    /// Every layer on the device when all of them fit beside two work sets of a `rows`-token
    /// forward (its own and the states and tables it allocates), measured from the first layer
    /// and one work set; `None` when they do not.
    pub fn resident(&self, rows: usize) -> Result<Option<Vec<RefinerLayer>>> {
        let s = self.rt.device.stream.clone();
        let (before, _) = self.rt.device.ctx.mem_get_info()?;
        let first = RefinerLayer::load(self.rt.clone(), &self.spec, &self.checkpoint, 0)?;
        let (loaded, _) = self.rt.device.ctx.mem_get_info()?;
        let work = first.work(&s, rows)?;
        let (worked, _) = self.rt.device.ctx.mem_get_info()?;
        drop(work);
        let layer_bytes = before.saturating_sub(loaded);
        let work_bytes = loaded.saturating_sub(worked);
        let rest = (self.spec.layers - 1) * layer_bytes;
        if loaded < rest + 2 * work_bytes {
            return Ok(None);
        }
        let mut layers = vec![first];
        for layer in 1..self.spec.layers {
            layers.push(RefinerLayer::load(
                self.rt.clone(),
                &self.spec,
                &self.checkpoint,
                layer,
            )?);
        }
        Ok(Some(layers))
    }

    /// Velocity `[t*h*w, video_in]` (raster) of video rows `video` (raster, the latent `[t, h, w]`
    /// per position) and `text` `[rows, text_in]`, attending through `plan`; `layers` are the resident layers, or every
    /// layer is loaded for its step.
    pub fn forward(
        &self,
        video: &[f32],
        latent: [usize; 3],
        text: &[f32],
        plan: &WindowPlan,
        layers: Option<&[RefinerLayer]>,
    ) -> Result<Vec<f32>> {
        let h = self.spec.hidden;
        let [vin, tin] = self.ins;
        let n = latent.iter().product::<usize>();
        ensure!(
            video.len() == n * vin && text.len().is_multiple_of(tin) && plan.order.len() == n,
            "refiner input {} video values, {} text values, plan of {}",
            video.len(),
            text.len(),
            plan.order.len()
        );
        let l = text.len() / tin;
        let rows = n + l;
        let raster = crate::magi2::grid_coords(latent, latent, [0; 3]);
        let mut coords = Vec::with_capacity(rows * 9);
        let mut ordered = Vec::with_capacity(video.len());
        for &r in &plan.order {
            coords.extend_from_slice(&raster[r * 9..r * 9 + 9]);
            ordered.extend_from_slice(&video[r * vin..r * vin + vin]);
        }
        coords.extend(crate::magi2::grid_coords(
            [l, 1, 1],
            [1, 1, 1],
            [-(l as i64), 0, 0],
        ));
        let rope = crate::magi2::rope_table(&coords, &self.bands)?;
        let s = self.rt.device.stream.clone();
        self.rt.prepare_faults(&s)?;
        let table = s.clone_htod(&rope)?;
        let adapted = s.alloc_zeros::<f32>(rows * h)?;
        let entry = s.alloc_zeros::<bf16>(rows * h)?;
        let h32 = u32::try_from(h)?;
        for (i, (features, first, count)) in [(&ordered, 0, n), (&text.to_vec(), n, l)]
            .into_iter()
            .enumerate()
        {
            if count == 0 {
                continue;
            }
            let input = u32::try_from(self.ins[i])?;
            let x = s.clone_htod(features)?;
            self.rt.blas.linear_f32(
                view(&self.embed[i].0, &s, 0, [h32, input], [u64::from(input), 1])?,
                view(
                    &x,
                    &s,
                    0,
                    [u32::try_from(count)?, input],
                    [u64::from(input), 1],
                )?,
                &mut TensorMut(view(
                    &adapted,
                    &s,
                    first * h,
                    [u32::try_from(count)?, h32],
                    [u64::from(h32), 1],
                )?),
            )?;
            unsafe {
                s.launch_builder(&self.rt.kernels.adapter)
                    .arg(&(ptr(&adapted, &s) + (first * h * 4) as u64))
                    .arg(&ptr(&self.embed[i].1, &s))
                    .arg(&ptr(&adapted, &s))
                    .arg(&(ptr(&entry, &s) + (first * h * 2) as u64))
                    .arg(&(count as i64))
                    .arg(&i32::try_from(h)?)
                    .arg(&0i32)
                    .launch(grid(count * h)?)?;
            }
        }
        let mut state = s.alloc_zeros::<f32>(rows * h)?;
        unsafe {
            s.launch_builder(&self.rt.kernels.residual)
                .arg(&ptr_mut(&mut state, &s))
                .arg(&ptr(&entry, &s))
                .arg(&((rows * h) as i64))
                .arg(&0i32)
                .launch(grid(rows * h)?)?;
        }
        drop((adapted, entry));
        let ranges = [(0, n, 0), (n, l, 2)];
        let ranges: Vec<_> = ranges.into_iter().filter(|r| r.1 > 0).collect();
        let window = Window {
            plan,
            video: 0,
            text: (n, l),
        };
        let mut work = None;
        for index in 0..self.spec.layers {
            let loaded;
            let layer = match layers {
                Some(all) => all.get(index).ok_or_else(|| {
                    anyhow::anyhow!("refiner layer missing from the resident set")
                })?,
                None => {
                    loaded =
                        RefinerLayer::load(self.rt.clone(), &self.spec, &self.checkpoint, index)?;
                    &loaded
                }
            };
            if work.is_none() {
                work = Some(layer.work(&s, rows)?);
            }
            let w = work
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("refiner work buffers"))?;
            layer.step(
                &s,
                &mut state,
                &table,
                (&ranges, &[(0, rows)]),
                Some(&window),
                w,
            )?;
        }
        drop(work);
        let normed = s.alloc_zeros::<f32>(n * h)?;
        unsafe {
            s.launch_builder(&self.rt.kernels.norm_f32x)
                .arg(&ptr(&state, &s))
                .arg(&(h as i64))
                .arg(&ptr(&self.head.0, &s))
                .arg(&ptr(&normed, &s))
                .arg(&(h as i64))
                .arg(&i32::try_from(h)?)
                .arg(&NORM_EPS)
                .arg(&1i32)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(n)?, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        let y = s.alloc_zeros::<f32>(n * vin)?;
        let v32 = u32::try_from(vin)?;
        self.rt.blas.linear_f32(
            view(&self.head.1, &s, 0, [v32, h32], [u64::from(h32), 1])?,
            view(
                &normed,
                &s,
                0,
                [u32::try_from(n)?, h32],
                [u64::from(h32), 1],
            )?,
            &mut TensorMut(view(
                &y,
                &s,
                0,
                [u32::try_from(n)?, v32],
                [u64::from(v32), 1],
            )?),
        )?;
        self.rt.finish_faults(&s, "MAGI-2 refiner")?;
        let host: Vec<f32> = s.clone_dtoh(&y)?;
        let mut out = vec![0f32; n * vin];
        for (i, &r) in plan.order.iter().enumerate() {
            out[r * vin..r * vin + vin].copy_from_slice(&host[i * vin..i * vin + vin]);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod window_tests {
    use super::*;

    /// `rel_l2` limits of refiner layers 0 and 2: 2 × the publisher layer's BF16-vs-F32 floor
    /// (2.2609e-3 and 4.1742e-3) on a 9x16x16 latent with 7 text rows.
    const REFINER_LIMITS: [(usize, f64); 2] = [(0, 4.52e-3), (2, 8.4e-3)];

    /// `(metadata, layer input, layer output, rope, token order, block ranges)` of one fixture.
    type RefinerFixture = (
        std::collections::HashMap<String, String>,
        Vec<f32>,
        Vec<f64>,
        Vec<f32>,
        Vec<usize>,
        Vec<(usize, usize)>,
    );

    fn refiner_fixture(path: &std::path::Path) -> Result<RefinerFixture> {
        let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
        let (_, header) = safetensors::SafeTensors::read_metadata(&bytes)?;
        let metadata = header
            .metadata()
            .clone()
            .context("refiner fixture without metadata")?;
        let tensors = safetensors::SafeTensors::deserialize(&bytes)?;
        let floats = |name: &str| -> Result<Vec<f64>> {
            let t = tensors.tensor(name)?;
            Ok(match t.dtype() {
                safetensors::Dtype::F32 => t
                    .data()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f64::from(f32::from_le_bytes(*b)))
                    .collect(),
                safetensors::Dtype::BF16 => t
                    .data()
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| f64::from(bf16::from_le_bytes(*b)))
                    .collect(),
                other => anyhow::bail!("refiner fixture tensor {name} has dtype {other:?}"),
            })
        };
        let ints = |name: &str| -> Result<Vec<usize>> {
            let t = tensors.tensor(name)?;
            ensure!(
                t.dtype() == safetensors::Dtype::I32,
                "{name} is {:?}",
                t.dtype()
            );
            t.data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| Ok(usize::try_from(i32::from_le_bytes(*b))?))
                .collect()
        };
        let input = floats("layer_input")?.iter().map(|&v| v as f32).collect();
        let rope = floats("rope")?.iter().map(|&v| v as f32).collect();
        let ranges = ints("block_ranges")?;
        let blocks = ranges
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[start, end]| (start, end - start))
            .collect();
        Ok((
            metadata,
            input,
            floats("layer_output")?,
            rope,
            ints("token_order")?,
            blocks,
        ))
    }

    fn triple(
        metadata: &std::collections::HashMap<String, String>,
        key: &str,
    ) -> Result<[usize; 3]> {
        let parts: Vec<usize> = metadata
            .get(key)
            .with_context(|| format!("metadata {key} missing"))?
            .split(',')
            .map(str::parse)
            .collect::<std::result::Result<_, _>>()?;
        parts
            .try_into()
            .map_err(|p| anyhow::anyhow!("metadata {key} is {p:?}, not three values"))
    }

    fn rel_l2(candidate: &[f32], reference: &[f64]) -> f64 {
        let (diff, norm) = candidate
            .iter()
            .zip(reference)
            .fold((0.0, 0.0), |(d, n), (&c, &r)| {
                let e = f64::from(c) - r;
                (d + e * e, n + r * r)
            });
        (diff / norm).sqrt()
    }

    /// Refiner layers 0 and 2 on the publisher's BF16 layer input: the block window of radius 2
    /// and the dense window of radius 3 (covering the 2x4x4 block grid) stay within the limit of
    /// the publisher's BF16 outputs. Control: the radius-2 output against the publisher's radius-1
    /// output exceeds it.
    #[test]
    #[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MAGI2_REFINER (refiner dir), FF_MAGI2_REFINER_CONFIG (magi2_refiner.json), FF_MAGI2_REFINER_LAYERS (fixture dir)"]
    fn refiner_layers_match_the_publisher_layers() -> Result<()> {
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window not acknowledged"
        );
        let var = |key: &str| -> Result<std::path::PathBuf> {
            Ok(std::env::var_os(key)
                .with_context(|| format!("{key} missing"))?
                .into())
        };
        let (refiner, config, dir) = (
            var("FF_MAGI2_REFINER")?,
            var("FF_MAGI2_REFINER_CONFIG")?,
            var("FF_MAGI2_REFINER_LAYERS")?,
        );
        let runtime = std::env::temp_dir().join(format!("ff-magi2-refiner-{}", std::process::id()));
        std::fs::create_dir(&runtime)?;
        let result = (|| -> Result<bool> {
            let mut pass = true;
            for (index, limit) in REFINER_LIMITS {
                let layer = RefinerLayer::open(&refiner, &config, index, 0, &runtime)?;
                let mut outputs = Vec::new();
                for radius in ["222", "333"] {
                    let (metadata, input, reference, rope, order, blocks) = refiner_fixture(
                        &dir.join(format!("layer{index}-bf16-r{radius}.safetensors")),
                    )?;
                    let latent = triple(&metadata, "latent")?;
                    let plan = WindowPlan::new(
                        latent,
                        triple(&metadata, "block_sizes")?,
                        triple(&metadata, "radius")?,
                    )?;
                    let n = plan.order.len();
                    let rows = order.len();
                    ensure!(
                        order[..n] == plan.order[..]
                            && order[n..].iter().copied().eq(n..rows)
                            && blocks == plan.blocks,
                        "RUNNER_FAIL the publisher's token order or blocks differ from the window plan"
                    );
                    let out = layer.forward(
                        &input,
                        &rope,
                        (&[(0, n, 0), (n, rows - n, 2)], &[(0, rows)]),
                        Some(&Window {
                            plan: &plan,
                            video: 0,
                            text: (n, rows - n),
                        }),
                    )?;
                    let rel = rel_l2(&out, &reference);
                    let ok = rel <= limit;
                    pass &= ok;
                    println!(
                        "MAGI2_REFINER_LAYER layer={index} radius={radius} rel_l2={rel:.4e} limit={limit:.4e} {}",
                        if ok { "PASS" } else { "FAIL" }
                    );
                    outputs.push(out);
                }
                let (_, _, radius1, ..) =
                    refiner_fixture(&dir.join(format!("layer{index}-bf16-r111.safetensors")))?;
                let control = rel_l2(&outputs[0], &radius1);
                println!(
                    "MAGI2_REFINER_LAYER_CONTROL layer={index} radius2_vs_publisher_radius1 rel_l2={control:.4e} limit={limit:.4e}"
                );
                ensure!(
                    control > limit,
                    "layer {index}: the radius-1 control stays within the limit"
                );
            }
            Ok(pass)
        })();
        std::fs::remove_dir_all(&runtime)?;
        let pass = result?;
        println!(
            "MAGI2_REFINER_LAYERS {}",
            if pass { "PASS" } else { "FAIL" }
        );
        ensure!(pass, "a refiner layer exceeds its limit");
        Ok(())
    }

    #[test]
    fn window_plan_groups_blocks_and_clips_neighbourhoods() -> Result<()> {
        let plan = WindowPlan::new([9, 8, 8], [8, 4, 4], [1, 1, 1])?;
        ensure!(plan.blocks.len() == 8 && plan.order.len() == 9 * 64);
        ensure!(
            plan.blocks[0] == (0, 128) && plan.blocks[4] == (512, 16),
            "{:?}",
            plan.blocks
        );
        ensure!(
            plan.order[1] == 1 && plan.order[4] == 8 && plan.order[16] == 64,
            "{:?}",
            &plan.order[..20]
        );
        ensure!(
            plan.order[512] == 8 * 64,
            "block (1, 0, 0) starts at frame 8"
        );
        ensure!(
            plan.keys[0] == [(0, 256), (256, 256), (512, 32), (544, 32)],
            "{:?}",
            plan.keys[0]
        );
        let far = WindowPlan::new([1, 16, 16], [1, 4, 4], [1, 1, 1])?;
        ensure!(
            far.keys[0] == [(0, 32), (64, 32)],
            "corner block keys {:?}",
            far.keys[0]
        );
        ensure!(
            far.keys[5] == [(0, 48), (64, 48), (128, 48)],
            "inner block keys {:?}",
            far.keys[5]
        );
        let mut sorted = plan.order.clone();
        sorted.sort_unstable();
        ensure!(
            sorted == (0..9 * 64).collect::<Vec<_>>(),
            "order is not a permutation"
        );
        Ok(())
    }
}
